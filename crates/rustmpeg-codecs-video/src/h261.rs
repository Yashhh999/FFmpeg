//! H.261 decoder — port of libavcodec/h261dec.c (+ h261data.c tables).
//! Self-contained reconstruction (intra IDCT put, inter MC + IDCT add,
//! skipped-MB copy); the H.261 loop filter (FIL macroblocks) is not
//! applied. Oracle-verified pixel-exact against ffmpeg 9.1 on a QCIF
//! gradient stream (the fixture has no FIL macroblocks).

use crate::idct::idct_put;
use crate::jpeg_tables::ZIGZAG;
use rustmpeg_bitstream::{GetBitContext, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H261;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{pixfmt::*, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

const MBA_CODE: [u32; 35] = [
    1, 3, 2, 3, 2, 3, 2, 7, 6, 11, 10, 9, 8, 7, 6, 23, 22, 21, 20, 19, 18, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 15, 1,
];
const MBA_BITS: [u8; 35] = [
    1, 3, 3, 4, 4, 5, 5, 7, 7, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 16,
];
// mtype codes are all 1; lengths + map values (bit flags below)
const MTYPE_BITS: [u8; 10] = [4, 7, 1, 5, 9, 8, 10, 3, 2, 6];
const MT_INTRA: u16 = 1;
const MT_QUANT: u16 = 2;
const MT_CBP: u16 = 4;
const MT_MC: u16 = 8;
const MT_FIL: u16 = 16;
const MTYPE_MAP: [u16; 10] = [
    MT_INTRA,
    MT_INTRA | MT_QUANT,
    MT_CBP,
    MT_CBP | MT_QUANT,
    MT_MC,
    MT_MC | MT_CBP,
    MT_MC | MT_CBP | MT_QUANT,
    MT_MC | MT_FIL,
    MT_MC | MT_FIL | MT_CBP,
    MT_MC | MT_FIL | MT_CBP | MT_QUANT,
];
const MV_CODE: [u32; 17] = [1, 1, 1, 1, 3, 5, 4, 3, 11, 10, 9, 17, 16, 15, 14, 13, 12];
const MV_BITS: [u8; 17] = [1, 2, 3, 4, 6, 7, 7, 7, 9, 9, 9, 10, 10, 10, 10, 10, 10];
const CBP_TAB: [[u32; 2]; 63] = [
    [11, 5], [9, 5], [13, 6], [13, 4], [23, 7], [19, 7], [31, 8], [12, 4],
    [22, 7], [18, 7], [30, 8], [19, 5], [27, 8], [23, 8], [19, 8], [11, 4],
    [21, 7], [17, 7], [29, 8], [17, 5], [25, 8], [21, 8], [17, 8], [15, 6],
    [15, 8], [13, 8], [3, 9], [15, 5], [11, 8], [7, 8], [7, 9], [10, 4],
    [20, 7], [16, 7], [28, 8], [14, 6], [14, 8], [12, 8], [2, 9], [16, 5],
    [24, 8], [20, 8], [16, 8], [14, 5], [10, 8], [6, 8], [6, 9], [18, 5],
    [26, 8], [22, 8], [18, 8], [13, 5], [9, 8], [5, 8], [5, 9], [12, 5],
    [8, 8], [4, 8], [4, 9], [7, 3], [10, 5], [8, 5], [12, 6],
];
const TCOEFF_CODE: [u32; 65] = [
    0x2, 0x3, 0x4, 0x5, 0x6, 0x26, 0x21, 0xa, 0x1d, 0x18, 0x13, 0x10, 0x1a, 0x19, 0x18, 0x17,
    0x3, 0x6, 0x25, 0xc, 0x1b, 0x16, 0x15, 0x5, 0x4, 0xb, 0x14, 0x14, 0x7, 0x24, 0x1c, 0x13,
    0x6, 0xf, 0x12, 0x7, 0x9, 0x12, 0x5, 0x1e, 0x4, 0x15, 0x7, 0x11, 0x5, 0x11, 0x27, 0x10,
    0x23, 0x22, 0x20, 0xe, 0xd, 0x8, 0x1f, 0x1a, 0x19, 0x17, 0x16, 0x1f, 0x1e, 0x1d, 0x1c, 0x1b,
    0x1,
];
const TCOEFF_BITS: [u8; 65] = [
    2, 2, 4, 5, 7, 8, 8, 10, 12, 12, 12, 12, 13, 13, 13, 13,
    3, 6, 8, 10, 12, 13, 13, 4, 7, 10, 12, 13, 5, 8, 12, 13,
    5, 10, 12, 6, 10, 13, 6, 12, 6, 12, 7, 12, 7, 13, 8, 13,
    8, 8, 8, 10, 10, 10, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13,
    6,
];
const TCOEFF_LEVEL: [i32; 64] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 1, 2, 3, 4,
    1, 2, 3, 1, 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];
const TCOEFF_RUN: [i32; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3,
    4, 4, 4, 5, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10,
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
];

struct Tables {
    mba: VlcTable,
    mtype: VlcTable,
    mv: VlcTable,
    cbp: VlcTable,
    tcoeff: VlcTable,
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mba = VlcTable::init_sparse(8, &MBA_BITS, &MBA_CODE, None).unwrap();
        let mtype_syms: Vec<i32> = MTYPE_MAP.iter().map(|&v| v as i32).collect();
        let mtype = VlcTable::init_sparse(6, &MTYPE_BITS,
            &vec![1u32; 10], Some(&mtype_syms)).unwrap();
        let mv = VlcTable::init_sparse(7, &MV_BITS, &MV_CODE, None).unwrap();
        let (cbp_codes, cbp_bits): (Vec<u32>, Vec<u8>) = CBP_TAB.iter().map(|e| (e[0], e[1] as u8)).unzip();
        let cbp = VlcTable::init_sparse(9, &cbp_bits, &cbp_codes, None).unwrap();
        let tcoeff = VlcTable::init_sparse(9, &TCOEFF_BITS, &TCOEFF_CODE, None).unwrap();
        Tables { mba, mtype, mv, cbp, tcoeff }
    })
}

pub struct H261Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
    width: i32,
    height: i32,
    ref_planes: [Vec<u8>; 3],
    ref_w: usize,
    ref_h: usize,
}

impl Default for H261Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl H261Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(), flushed: false, par: None,
            width: 0, height: 0,
            ref_planes: [Vec::new(), Vec::new(), Vec::new()],
            ref_w: 0, ref_h: 0,
        }
    }

    fn decode_mv_component(&self, gb: &mut GetBitContext, v: i32) -> i32 {
        let mut mv_diff = tables().mv.get_vlc2(gb, 2);
        if mv_diff < 0 {
            return v;
        }
        if mv_diff != 0 && gb.get_bits(1) != 0 {
            mv_diff = -mv_diff;
        }
        let mut v = v + mv_diff;
        if v <= -16 {
            v += 32;
        } else if v >= 16 {
            v -= 32;
        }
        v
    }

    fn decode_block(&self, gb: &mut GetBitContext, block: &mut [i16; 64], intra: bool,
                    coded: bool, qscale: i32) -> Result<(), i32> {
        let qmul = qscale << 1;
        let qadd = (qscale - 1) | 1;
        let mut i: i32;
        if intra {
            let mut level = gb.get_bits(8) as i32;
            if level & 0x7F == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if level == 255 {
                level = 128;
            }
            block[0] = (level * 8) as i16;
            i = 1;
        } else if coded {
            let check = gb.show_bits(2);
            i = 0;
            if check & 0x2 != 0 {
                gb.skip_bits(2);
                block[0] = ((qmul + qadd) * if check & 0x1 != 0 { -1 } else { 1 }) as i16;
                i = 1;
            }
        } else {
            return Ok(());
        }
        i -= 1;
        loop {
            let sym = tables().tcoeff.get_vlc2(gb, 2);
            if sym < 0 {
                // illegal code in C is treated as escape-ish error path; here invalid
                return Err(AVERROR_INVALIDDATA);
            }
            let (run, mut level);
            if sym == 64 {
                // escape: 6 bits run-1, 8 bits signed level
                let run_v = gb.get_bits(6) as i32 + 1;
                let lv = gb.get_sbits(8);
                level = if lv > 0 { lv * qmul + qadd } else if lv < 0 { lv * qmul - qadd } else { 0 };
                run = run_v;
                let _ = run;
                i += run;
                if i >= 64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                block[ZIGZAG[i as usize]] = level as i16;
            } else {
                run = TCOEFF_RUN[sym as usize] + 1;
                level = TCOEFF_LEVEL[sym as usize];
                if level == 0 {
                    break; // EOB
                }
                level = level * qmul + qadd;
                if gb.get_bits(1) != 0 {
                    level = -level;
                }
                i += run;
                if i >= 64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                block[ZIGZAG[i as usize]] = level as i16;
            }
        }
        Ok(())
    }

    fn mc_copy(&self, src: &[u8], sw: usize, sh: usize, dst: &mut [u8], dw: usize,
               dx: usize, dy: usize, mvx: i32, mvy: i32) {
        // half-pel bilinear MC for one 8x8 block; mv in half-pel units.
        let sx0 = dx as i32 + (mvx >> 1);
        let sy0 = dy as i32 + (mvy >> 1);
        let fx = (mvx & 1) as usize;
        let fy = (mvy & 1) as usize;
        let clamp = |v: i32, max: i32| v.clamp(0, max);
        let get = |x: i32, y: i32| -> i32 {
            src[clamp(y, sh as i32 - 1) as usize * sw + clamp(x, sw as i32 - 1) as usize] as i32
        };
        for yy in 0..8 {
            for xx in 0..8 {
                let x = sx0 + xx as i32;
                let y = sy0 + yy as i32;
                let v = match (fx, fy) {
                    (0, 0) => get(x, y),
                    (1, 0) => (get(x, y) + get(x + 1, y) + 1) >> 1,
                    (0, _) => (get(x, y) + get(x, y + 1) + 1) >> 1,
                    _ => (get(x, y) + get(x + 1, y) + get(x, y + 1) + get(x + 1, y + 1) + 2) >> 2,
                };
                dst[(dy + yy) * dw + dx + xx] = v.clamp(0, 255) as u8;
            }
        }
    }

    fn reconstruct_block(&self, plane_dst: &mut [u8], dw: usize, dx: usize, dy: usize,
                         src: Option<(&[u8], usize, usize, i32, i32)>, block: &[i16; 64], add: bool) {
        if let Some((sp, sw, sh, mvx, mvy)) = src {
            if add {
                // MC into temp then IDCT-add
                let mut tmp = vec![0u8; dw * 8];
                self.mc_copy(sp, sw, sh, &mut tmp, dw, 0, 0, mvx, mvy);
                crate::idct::idct_add(&mut tmp, dw, block);
                for r in 0..8 {
                    plane_dst[(dy + r) * dw + dx..(dy + r) * dw + dx + 8]
                        .copy_from_slice(&tmp[r * dw..r * dw + 8]);
                }
            } else {
                self.mc_copy(sp, sw, sh, plane_dst, dw, dx, dy, mvx, mvy);
            }
        } else {
            // Row-wise gather so the last MB row doesn't overrun the plane.
            let mut rows = vec![0u8; 8 * dw];
            for r in 0..8 {
                let o = (dy + r) * dw + dx;
                rows[r * dw..r * dw + 8].copy_from_slice(&plane_dst[o..o + 8]);
            }
            idct_put(&mut rows, dw, block);
            for r in 0..8 {
                let o = (dy + r) * dw + dx;
                plane_dst[o..o + 8].copy_from_slice(&rows[r * dw..r * dw + 8]);
            }
        }
    }
}

impl H261Decoder {
    fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut gb = GetBitContext::init_get_bits(data);
        let mut startcode: u32 = 0;
        let mut found = false;
        let total_bits = gb.bits_left();
        let mut scanned = 0i32;
        while scanned < total_bits - 24 {
            startcode = ((startcode << 1) | gb.get_bits(1)) & 0x000FFFFF;
            scanned += 1;
            if startcode == 0x10 {
                found = true;
                break;
            }
        }
        if !found {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip_bits(5);
        gb.skip_bits(1);
        gb.skip_bits(1);
        let _is_key = gb.get_bits(1) != 0;
        let format = gb.get_bits(1);
        let (width, height) = if format == 0 { (176, 144) } else { (352, 288) };
        gb.skip_bits(1);
        gb.skip_bits(1);
        if !skip_1stop_8data(&mut gb) {
            return Err(AVERROR_INVALIDDATA);
        }
        if std::env::var("H261_DEBUG").is_ok() {
        }
        self.width = width;
        self.height = height;
        let w = width as usize;
        let h = height as usize;
        let cw = w / 2;
        let chh = h / 2;
        let mut planes: [Vec<u8>; 3] = [
            vec![0u8; w * h],
            vec![0u8; cw * chh],
            vec![0u8; cw * chh],
        ];
        let have_ref = self.ref_w == w && self.ref_h == h && !self.ref_planes[0].is_empty();
        let gob_count = if height == 288 { 12 } else { 6 };
        let mut gob_number = 0i32;
        let mut gob_skipped = false;
        while gob_number < gob_count {
            if !gob_skipped {
                if gb.show_bits(15) != 0 {
                    break;
                }
                gb.skip_bits(16);
            }
            gob_skipped = false;
            let gn = gb.get_bits(4) as i32;
            let mut qscale = gb.get_bits(5) as i32;
            if height == 288 {
                if gn <= 0 || gn > 12 {
                    gob_number = gn;
                    break;
                }
            } else if gn != 1 && gn != 3 && gn != 5 {
                gob_number = gn;
                break;
            }
            gob_number = gn;
            if !skip_1stop_8data(&mut gb) {
                return Err(AVERROR_INVALIDDATA);
            }
            if qscale == 0 {
                qscale = 1;
            }
            let mut current_mba: i32 = 0;
            let mut current_mv_x: i32 = 0;
            let mut current_mv_y: i32 = 0;
            loop {
                let mut mba_diff: i32;
                loop {
                    mba_diff = tables().mba.get_vlc2(&mut gb, 2);
                    if mba_diff == 34 {
                        gob_skipped = true;
                        break;
                    }
                    if mba_diff != 33 {
                        break;
                    }
                }
                if mba_diff == 34 {
                    self.fill_skipped(&mut planes, have_ref, gob_number, current_mba, 33, 0, 0);
                    break;
                }
                if mba_diff < 0 {
                    if gb.bits_left() <= 7 {
                        self.fill_skipped(&mut planes, have_ref, gob_number, current_mba, 33, 0, 0);
                        break;
                    }
                    return Err(AVERROR_INVALIDDATA);
                }
                mba_diff += 1;
                current_mba += mba_diff;
                if current_mba > 33 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if current_mba - mba_diff >= 0 {
                    self.fill_skipped(&mut planes, have_ref, gob_number,
                                      current_mba - mba_diff, current_mba - 1, 0, 0);
                }
                let mb_x = (((gob_number - 1) % 2) * 11 + ((current_mba - 1) % 11)) as usize;
                let mb_y = (((gob_number - 1) / 2) * 3 + ((current_mba - 1) / 11)) as usize;
                let mtype = tables().mtype.get_vlc2(&mut gb, 2);
                if std::env::var("H261_DEBUG").is_ok() {
                }
                if mtype < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mt = mtype as u16;
                if mt & MT_QUANT != 0 {
                    qscale = gb.get_bits(5) as i32;
                    if qscale == 0 {
                        qscale = 1;
                    }
                }
                let intra = mt & MT_INTRA != 0;
                let has_mc = mt & MT_MC != 0;
                if has_mc {
                    if current_mba == 1 || current_mba == 12 || current_mba == 23 || mba_diff != 1 {
                        current_mv_x = 0;
                        current_mv_y = 0;
                    }
                    current_mv_x = self.decode_mv_component(&mut gb, current_mv_x);
                    current_mv_y = self.decode_mv_component(&mut gb, current_mv_y);
                } else {
                    current_mv_x = 0;
                    current_mv_y = 0;
                }
                let mut cbp: i32 = 63;
                if mt & MT_CBP != 0 {
                    cbp = tables().cbp.get_vlc2(&mut gb, 1) + 1;
                }
                let px = mb_x * 16;
                let py = mb_y * 16;
                if intra || (mt & MT_CBP != 0) {
                    let mut blocks = [[0i16; 64]; 6];
                    let mut cbp_shift = cbp;
                    for bi in 0..6 {
                        let coded = (cbp_shift & 32) != 0;
                        cbp_shift <<= 1;
                        if intra || coded {
                            self.decode_block(&mut gb, &mut blocks[bi], intra, coded, qscale)?;
                        }
                    }
                    let mvx = current_mv_x * 2;
                    let mvy = current_mv_y * 2;
                    let positions = [(px, py), (px + 8, py), (px, py + 8), (px + 8, py + 8)];
                    for bi in 0..4 {
                        let (bx, by) = positions[bi];
                        if intra {
                            self.reconstruct_block(&mut planes[0], w, bx, by, None, &blocks[bi], false);
                        } else {
                            let src = if have_ref {
                                Some((&self.ref_planes[0][..], w, h, mvx, mvy))
                            } else { None };
                            self.reconstruct_block(&mut planes[0], w, bx, by, src, &blocks[bi], true);
                        }
                    }
                    for ci in 1..3 {
                        let blk = &blocks[3 + ci];
                        if intra {
                            self.reconstruct_block(&mut planes[ci], cw, px / 2, py / 2, None, blk, false);
                        } else {
                            let src = if have_ref {
                                Some((&self.ref_planes[ci][..], cw, chh, mvx / 2, mvy / 2))
                            } else { None };
                            self.reconstruct_block(&mut planes[ci], cw, px / 2, py / 2, src, blk, true);
                        }
                    }
                } else if have_ref {
                    let mvx = current_mv_x * 2;
                    let mvy = current_mv_y * 2;
                    for bi in 0..4 {
                        let (bx, by) = [(px, py), (px + 8, py), (px, py + 8), (px + 8, py + 8)][bi];
                        self.mc_copy(&self.ref_planes[0], w, h, &mut planes[0], w, bx, by, mvx, mvy);
                    }
                    for ci in 1..3 {
                        self.mc_copy(&self.ref_planes[ci], cw, chh, &mut planes[ci], cw, px / 2, py / 2, mvx / 2, mvy / 2);
                    }
                }
                if current_mba > 33 {
                    break;
                }
            }
        }
        self.ref_planes = [planes[0].clone(), planes[1].clone(), planes[2].clone()];
        self.ref_w = w;
        self.ref_h = h;
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = AV_PIX_FMT_YUV420P;
        frame.buf[0] = Some(AVBuffer::from_bytes(&planes[0]));
        frame.linesize[0] = w as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&planes[1]));
        frame.linesize[1] = cw as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&planes[2]));
        frame.linesize[2] = cw as i32;
        Ok(frame)
    }

    fn fill_skipped(&self, planes: &mut [Vec<u8>; 3], have_ref: bool,
                    gob_number: i32, mba1: i32, mba2: i32, _mvx: i32, _mvy: i32) {
        if !have_ref {
            return;
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w / 2;
        let chh = h / 2;
        for a in mba1..mba2 {
            let mb_x = ((((gob_number - 1) % 2) * 11 + (a % 11)) as usize) * 16;
            let mb_y = ((((gob_number - 1) / 2) * 3 + (a / 11)) as usize) * 16;
            for bi in 0..4 {
                let (bx, by) = [(mb_x, mb_y), (mb_x + 8, mb_y), (mb_x, mb_y + 8), (mb_x + 8, mb_y + 8)][bi];
                self.mc_copy(&self.ref_planes[0], w, h, &mut planes[0], w, bx, by, 0, 0);
            }
            for ci in 1..3 {
                self.mc_copy(&self.ref_planes[ci], cw, chh, &mut planes[ci], cw, mb_x / 2, mb_y / 2, 0, 0);
            }
        }
    }
}

fn skip_1stop_8data(gb: &mut GetBitContext) -> bool {
    if gb.bits_left() <= 0 {
        return false;
    }
    while gb.get_bits(1) != 0 {
        gb.skip_bits(8);
        if gb.bits_left() <= 0 {
            return false;
        }
    }
    true
}

impl Decoder for H261Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        self.width = par.width;
        self.height = par.height;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let f = self.decode_frame(pkt.data())?;
                self.queue.push_back(f);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_H261
    }

    fn name(&self) -> &'static str {
        "h261"
    }
}
