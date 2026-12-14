//! Intel Indeo Video Interactive 5 decoder - port of
//! libavcodec/indeo5.c + ivi.c + ivi_dsp.c (release/9.1).
//! LE bit reader; wavelet bands with slant transforms; sequential
//! tile decode.

use crate::indeo5_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_INDEO5;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

fn le16(b: &[u8], o: usize) -> usize {
    (b[o] as usize) | ((b[o + 1] as usize) << 8)
}
fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

const MB_HUFF_DESC: [(i32, [u8; 16]); 8] = [
    (8, [0, 4, 5, 4, 4, 4, 6, 6, 0, 0, 0, 0, 0, 0, 0, 0]),
    (12, [0, 2, 2, 3, 3, 3, 3, 5, 3, 2, 2, 2, 0, 0, 0, 0]),
    (12, [0, 2, 3, 4, 3, 3, 3, 3, 4, 3, 2, 2, 0, 0, 0, 0]),
    (12, [0, 3, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 0, 0, 0, 0]),
    (13, [0, 4, 4, 3, 3, 3, 3, 2, 3, 3, 2, 1, 1, 0, 0, 0]),
    (9, [0, 4, 4, 4, 4, 3, 3, 3, 2, 0, 0, 0, 0, 0, 0, 0]),
    (10, [0, 4, 4, 4, 4, 3, 3, 2, 2, 2, 0, 0, 0, 0, 0, 0]),
    (12, [0, 4, 4, 4, 3, 3, 2, 3, 2, 2, 2, 2, 0, 0, 0, 0]),
];
const BLK_HUFF_DESC: [(i32, [u8; 16]); 8] = [
    (10, [1, 2, 3, 4, 4, 7, 5, 5, 4, 1, 0, 0, 0, 0, 0, 0]),
    (11, [2, 3, 4, 4, 4, 7, 5, 4, 3, 3, 2, 0, 0, 0, 0, 0]),
    (12, [2, 4, 5, 5, 5, 5, 6, 4, 4, 3, 1, 1, 0, 0, 0, 0]),
    (13, [3, 3, 4, 4, 5, 6, 6, 4, 4, 3, 2, 1, 1, 0, 0, 0]),
    (11, [3, 4, 4, 5, 5, 5, 6, 5, 4, 2, 2, 0, 0, 0, 0, 0]),
    (13, [3, 4, 5, 5, 5, 5, 6, 4, 3, 3, 2, 1, 1, 0, 0, 0]),
    (13, [3, 4, 5, 5, 5, 6, 5, 4, 3, 3, 2, 1, 1, 0, 0, 0]),
    (9, [3, 4, 4, 5, 5, 5, 6, 5, 5, 0, 0, 0, 0, 0, 0, 0]),
];

fn rev_code_bits(code: u32, len: u32) -> u32 {
    code.reverse_bits() >> (32 - len)
}

fn huff_from_desc(desc: &[(i32, [u8; 16])], idx: usize) -> Result<VlcTable, i32> {
    let (rows, xbits) = &desc[idx];
    let mut bits: Vec<u8> = Vec::new();
    let mut codes: Vec<u32> = Vec::new();
    let mut syms: Vec<i32> = Vec::new();
    let mut pos: i32 = 0;
    for i in 0..*rows {
        let codes_per_row = 1i32 << xbits[i as usize];
        let not_last = if i != rows - 1 { 1 } else { 0 };
        let prefix = ((1 << i) - 1) << (xbits[i as usize] + not_last);
        for j in 0..codes_per_row {
            if pos >= 256 {
                break;
            }
            let mut blen = i + xbits[i as usize] as i32 + not_last as i32;
            if blen > 13 {
                return Err(AVERROR_INVALIDDATA);
            }
            if blen == 0 {
                blen = 1;
            }
            bits.push(blen as u8);
            codes.push(rev_code_bits((prefix | j) as u32, blen as u32));
            syms.push(pos);
            pos += 1;
        }
    }
    VlcTable::init_sparse_le(13, &bits, &codes, Some(&syms)).map_err(|_| AVERROR_INVALIDDATA)
}

fn static_vlcs() -> &'static ([VlcTable; 8], [VlcTable; 8]) {
    static T: OnceLock<([VlcTable; 8], [VlcTable; 8])> = OnceLock::new();
    T.get_or_init(|| {
        let mut mb: Vec<VlcTable> = Vec::new();
        let mut blk: Vec<VlcTable> = Vec::new();
        for i in 0..8 {
            mb.push(huff_from_desc(&MB_HUFF_DESC, i).unwrap());
            blk.push(huff_from_desc(&BLK_HUFF_DESC, i).unwrap());
        }
        (mb.try_into().unwrap(), blk.try_into().unwrap())
    })
}

#[derive(Clone)]
struct HuffTab {
    tab_sel: i32,
    cust_rows: i32,
    cust_xbits: [u8; 16],
    cust_tab: Option<std::sync::Arc<VlcTable>>,
}

impl Default for HuffTab {
    fn default() -> Self {
        Self { tab_sel: 7, cust_rows: 0, cust_xbits: [0; 16], cust_tab: None }
    }
}

#[derive(Clone)]
struct MbInfo {
    xpos: i32,
    ypos: i32,
    buf_offs: usize,
    ty: u8,
    cbp: u32,
    q_delta: i32,
    mv_x: i32,
    mv_y: i32,
    b_mv_x: i32,
    b_mv_y: i32,
}

impl Default for MbInfo {
    fn default() -> Self {
        Self { xpos: 0, ypos: 0, buf_offs: 0, ty: 0, cbp: 0, q_delta: 0, mv_x: 0, mv_y: 0, b_mv_x: 0, b_mv_y: 0 }
    }
}

#[derive(Clone)]
struct Tile {
    xpos: i32,
    ypos: i32,
    width: i32,
    height: i32,
    mb_size: i32,
    is_empty: bool,
    data_size: usize,
    mbs: Vec<MbInfo>,
}

#[derive(Clone, Copy, PartialEq)]
enum TransformKind {
    Slant8,
    RowSlant8,
    ColSlant8,
    PutPixels8,
    Slant4,
}

impl TransformKind {
    fn size(self) -> i32 {
        match self {
            TransformKind::Slant4 => 4,
            _ => 8,
        }
    }
}

#[derive(Clone)]
struct Band {
    plane: usize,
    band_num: usize,
    width: usize,
    height: usize,
    aheight: usize,
    pitch: usize,
    bufs: [Vec<i16>; 4],
    is_empty: bool,
    mb_size: i32,
    blk_size: i32,
    is_halfpel: bool,
    inherit_mv: bool,
    inherit_qdelta: bool,
    qdelta_present: bool,
    glob_quant: i32,
    scan: &'static [u8],
    blk_vlc: HuffTab,
    num_corr: usize,
    corr: [u8; 122],
    quant_mat: usize,
    rvmap_sel: usize,
    num_tiles: usize,
    tiles: Vec<Tile>,
    transform: TransformKind,
    is_2d: bool,
    data_size: usize,
}

impl Default for Band {
    fn default() -> Self {
        Self {
            plane: 0, band_num: 0, width: 0, height: 0, aheight: 0, pitch: 0,
            bufs: Default::default(),
            is_empty: false, mb_size: 0, blk_size: 0, is_halfpel: false,
            inherit_mv: false, inherit_qdelta: false, qdelta_present: false,
            glob_quant: 0, scan: &[],
            blk_vlc: HuffTab::default(),
            num_corr: 0, corr: [0; 122], quant_mat: 0, rvmap_sel: 8,
            num_tiles: 0, tiles: Vec::new(),
            transform: TransformKind::Slant8, is_2d: true, data_size: 0,
        }
    }
}

#[derive(Clone)]
struct Plane {
    width: usize,
    height: usize,
    num_bands: usize,
    bands: Vec<Band>,
}

#[derive(Clone, Copy, PartialEq, Default)]
struct PicConfig {
    pic_width: usize,
    pic_height: usize,
    chroma_width: usize,
    chroma_height: usize,
    tile_width: usize,
    tile_height: usize,
    luma_bands: usize,
    chroma_bands: usize,
}

fn align_up(v: usize, a: usize) -> usize { (v + a - 1) / a * a }

// ---- transforms (ivi_dsp.c) ----
fn slant_bfly(s1: i32, s2: i32) -> (i32, i32) {
    let t = s1 - s2;
    (s1 + s2, t)
}
fn ireflect(s1: i32, s2: i32) -> (i32, i32) {
    let o1 = ((s1 + s2 * 2 + 2) >> 2) + s1;
    let o2 = (((s1) * 2 - s2 + 2) >> 2) - s2;
    (o1, o2)
}
fn slant_part4(s1: i32, s2: i32) -> (i32, i32) {
    let o1 = s2 + (((s1) * 4 - s2 + 4) >> 3);
    let o2 = s1 + (((-s1) - (s2) * 4 + 4) >> 3);
    (o1, o2)
}

fn inv_slant8(s: [i32; 8], compensate: bool) -> [i32; 8] {
    let (t4, t5) = slant_part4(s[3], s[4]);
    let (t1, t5b) = slant_bfly(s[0], t5);
    let (t2, t6) = slant_bfly(s[1], s[5]);
    let (t7, t3) = slant_bfly(s[6], s[2]);
    let (t4b, t8) = slant_bfly(t4, s[7]);
    let (t1b, t2b) = slant_bfly(t1, t2);
    let (t4c, t3b) = ireflect(t4b, t3);
    let (t5c, t6b) = slant_bfly(t5b, t6);
    let (t8b, t7b) = ireflect(t8, t7);
    let (t1c, t4d) = slant_bfly(t1b, t4c);
    let (t2c, t3c) = slant_bfly(t2b, t3b);
    let (t5d, t8c) = slant_bfly(t5c, t8b);
    let (t6c, t7c) = slant_bfly(t6b, t7b);
    let out = [t1c, t2c, t3c, t4d, t5d, t6c, t7c, t8c];
    if compensate {
        out.map(|x| (x + 1) >> 1)
    } else {
        out
    }
}

fn inv_slant4(s: [i32; 4], compensate: bool) -> [i32; 4] {
    let (t1, t2) = slant_bfly(s[0], s[1]);
    let (t4, t3) = ireflect(s[3], s[2]);
    let (t1b, t4b) = slant_bfly(t1, t4);
    let (t2b, t3b) = slant_bfly(t2, t3);
    let out = [t1b, t2b, t3b, t4b];
    if compensate {
        out.map(|x| (x + 1) >> 1)
    } else {
        out
    }
}

fn apply_inv_transform(kind: TransformKind, input: &[i32; 64], flags: &[u8; 8], out: &mut [i16], pitch: usize) {
    match kind {
        TransformKind::Slant8 => {
            let mut tmp = [0i32; 64];
            for i in 0..8 {
                if flags[i] != 0 {
                    let s = [input[i], input[8 + i], input[16 + i], input[24 + i], input[32 + i], input[40 + i], input[48 + i], input[56 + i]];
                    let d = inv_slant8(s, false);
                    for r in 0..8 {
                        tmp[r * 8 + i] = d[r];
                    }
                }
            }
            for r in 0..8 {
                let s: [i32; 8] = tmp[r * 8..r * 8 + 8].try_into().unwrap();
                if s.iter().all(|&v| v == 0) {
                    continue;
                }
                let d = inv_slant8(s, true);
                for c in 0..8 {
                    out[r * pitch + c] = d[c] as i16;
                }
            }
        }
        TransformKind::Slant4 => {
            let mut tmp = [0i32; 16];
            for i in 0..4 {
                if flags[i] != 0 {
                    let s = [input[i], input[4 + i], input[8 + i], input[12 + i]];
                    let d = inv_slant4(s, false);
                    for r in 0..4 {
                        tmp[r * 4 + i] = d[r];
                    }
                }
            }
            for r in 0..4 {
                let s: [i32; 4] = tmp[r * 4..r * 4 + 4].try_into().unwrap();
                if s.iter().all(|&v| v == 0) {
                    continue;
                }
                let d = inv_slant4(s, true);
                for c in 0..4 {
                    out[r * pitch + c] = d[c] as i16;
                }
            }
        }
        TransformKind::RowSlant8 => {
            for r in 0..8 {
                let s: [i32; 8] = input[r * 8..r * 8 + 8].try_into().unwrap();
                if s.iter().all(|&v| v == 0) {
                    continue;
                }
                let d = inv_slant8(s, true);
                for c in 0..8 {
                    out[r * pitch + c] = d[c] as i16;
                }
            }
        }
        TransformKind::ColSlant8 => {
            for i in 0..8 {
                if flags[i] != 0 {
                    let s = [input[i], input[8 + i], input[16 + i], input[24 + i], input[32 + i], input[40 + i], input[48 + i], input[56 + i]];
                    let d = inv_slant8(s, true);
                    for r in 0..8 {
                        out[r * pitch + i] = d[r] as i16;
                    }
                }
            }
        }
        TransformKind::PutPixels8 => {
            for r in 0..8 {
                for c in 0..8 {
                    out[r * pitch + c] = input[r * 8 + c] as i16;
                }
            }
        }
    }
}

fn dc_transform(kind: TransformKind, dc: i32, out: &mut [i16], pitch: usize, blk_size: usize) {
    match kind {
        TransformKind::Slant8 | TransformKind::Slant4 => {
            let v = ((dc + 1) >> 1) as i16;
            for r in 0..blk_size {
                for c in 0..blk_size {
                    out[r * pitch + c] = v;
                }
            }
        }
        TransformKind::RowSlant8 => {
            let v = ((dc + 1) >> 1) as i16;
            for c in 0..blk_size {
                out[c] = v;
            }
            for r in 1..blk_size {
                for c in 0..blk_size {
                    out[r * pitch + c] = 0;
                }
            }
        }
        TransformKind::ColSlant8 => {
            let v = ((dc + 1) >> 1) as i16;
            for r in 0..blk_size {
                out[r * pitch] = v;
                for c in 1..blk_size {
                    out[r * pitch + c] = 0;
                }
            }
        }
        TransformKind::PutPixels8 => {
            out[0] = dc as i16;
            for c in 1..blk_size {
                out[c] = 0;
            }
            for r in 1..blk_size {
                for c in 0..blk_size {
                    out[r * pitch + c] = 0;
                }
            }
        }
    }
}

// MC (template-generated equivalents)
fn mc_block(buf: &mut [i16], buf_pitch: usize, ref_buf: &[i16], ref_pitch: usize, size: usize, mc_type: i32, delta: bool) {
    let get = |x: usize, y: usize| -> i32 { ref_buf[y * ref_pitch + x] as i32 };
    for i in 0..size {
        for j in 0..size {
            let v = match mc_type {
                0 => get(j, i),
                1 => (get(j, i) + get(j + 1, i)) >> 1,
                2 => (get(j, i) + get(j, i + 1)) >> 1,
                _ => (get(j, i) + get(j + 1, i) + get(j, i + 1) + get(j + 1, i + 1)) >> 2,
            };
            let o = i * buf_pitch + j;
            if delta {
                buf[o] = buf[o].wrapping_add(v as i16);
            } else {
                buf[o] = v as i16;
            }
        }
    }
}

fn mc_avg_block(buf: &mut [i16], buf_pitch: usize, ref1: &[i16], ref_pitch: usize, mc1: i32, ref2: &[i16], mc2: i32, size: usize, delta: bool) {
    // C IVI_MC_AVG_TEMPLATE: tmp = MC_no_delta(ref1); tmp += MC_delta(ref2); buf OP= tmp>>1
    let mut tmp = vec![0i16; size * size];
    mc_block(&mut tmp, size, ref1, ref_pitch, size, mc1, false);
    mc_block(&mut tmp, size, ref2, ref_pitch, size, mc2, true);
    for i in 0..size {
        for j in 0..size {
            let v = (tmp[i * size + j] as i32) >> 1;
            let o = i * buf_pitch + j;
            if delta {
                buf[o] = buf[o].wrapping_add(v as i16);
            } else {
                buf[o] = v as i16;
            }
        }
    }
}

pub struct Indeo5Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    gop_flags: u32,
    gop_hdr_size: usize,
    lock_word: u32,
    frame_type: i32,
    prev_frame_type: i32,
    frame_num: u32,
    frame_flags: u32,
    pic_hdr_size: usize,
    checksum: u32,
    is_scalable: bool,
    inter_scal: bool,
    pic_conf: PicConfig,
    planes: [Plane; 3],
    buf_switch: usize,
    dst_buf: usize,
    ref_buf: usize,
    ref2_buf: usize,
    b_ref_buf: usize,
    mb_tab: HuffTab,
    rvmap_tabs: Vec<RvMap>,
    gop_invalid: bool,
    buf_invalid: [bool; 4],
    ref_tiles: Vec<Vec<Vec<Vec<MbInfo>>>>,
}

impl Default for Indeo5Decoder {
    fn default() -> Self {
        let empty_plane = || Plane { width: 0, height: 0, num_bands: 0, bands: Vec::new() };
        Self {
            queue: VecDeque::new(), flushed: false, opened: false,
            width: 0, height: 0,
            gop_flags: 0, gop_hdr_size: 0, lock_word: 0,
            frame_type: 0, prev_frame_type: 0, frame_num: 0, frame_flags: 0,
            pic_hdr_size: 0, checksum: 0,
            is_scalable: false, inter_scal: false,
            pic_conf: PicConfig::default(),
            planes: [empty_plane(), empty_plane(), empty_plane()],
            buf_switch: 0, dst_buf: 0, ref_buf: 1, ref2_buf: 0, b_ref_buf: 0,
            mb_tab: HuffTab::default(),
            rvmap_tabs: RVMAP_TABS.to_vec(),
            gop_invalid: true,
            buf_invalid: [false; 4],
            ref_tiles: Vec::new(),
        }
    }
}

impl Clone for RvMap {
    fn clone(&self) -> Self {
        RvMap { eob_sym: self.eob_sym, esc_sym: self.esc_sym, runtab: self.runtab, valtab: self.valtab }
    }
}

fn ivi_tosigned(val: u32) -> i32 {
    -(((val >> 1) as i32) ^ -((val & 1) as i32))
}

fn ivi_scale_mv(mv: i32, scale: i32) -> i32 {
    (mv + if mv > 0 { 1 } else { 0 } + (1 << scale) - 1) >> scale
}

impl Indeo5Decoder {
    #[must_use]
    pub fn new() -> Self { Self::default() }

    fn init_planes(&mut self, cfg: &PicConfig) -> Result<(), i32> {
        if cfg.luma_bands < 1 || cfg.chroma_bands < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut planes: [Plane; 3] = [
            Plane { width: cfg.pic_width, height: cfg.pic_height, num_bands: cfg.luma_bands, bands: Vec::new() },
            Plane { width: cfg.chroma_width, height: cfg.chroma_height, num_bands: cfg.chroma_bands, bands: Vec::new() },
            Plane { width: cfg.chroma_width, height: cfg.chroma_height, num_bands: cfg.chroma_bands, bands: Vec::new() },
        ];
        for p in 0..3 {
            let bw = if planes[p].num_bands == 1 { planes[p].width } else { (planes[p].width + 1) >> 1 };
            let bh = if planes[p].num_bands == 1 { planes[p].height } else { (planes[p].height + 1) >> 1 };
            let align_fac = if p == 0 { 16 } else { 8 };
            let wa = align_up(bw, align_fac);
            let ha = align_up(bh, align_fac);
            let mut bands = Vec::new();
            for b in 0..planes[p].num_bands {
                let mut band = Band::default();
                band.plane = p;
                band.band_num = b;
                band.width = bw;
                band.height = bh;
                band.pitch = wa;
                band.aheight = ha;
                band.bufs = [vec![0i16; wa * ha], vec![0i16; wa * ha], vec![0i16; wa * ha], vec![0i16; wa * ha]];
                bands.push(band);
            }
            planes[p].bands = bands;
        }
        self.planes = planes;
        Ok(())
    }

    fn init_tiles(&mut self, tile_w: usize, tile_h: usize) -> Result<(), i32> {
        for p in 0..3 {
            let mut tw = if p == 0 { tile_w } else { (tile_w + 3) >> 2 };
            let mut th = if p == 0 { tile_h } else { (tile_h + 3) >> 2 };
            if p == 0 && self.planes[0].num_bands == 4 {
                if tw % 2 != 0 || th % 2 != 0 {
                    return Err(-mktag(b'P', b'A', b'W', b'E'));
                }
                tw >>= 1;
                th >>= 1;
            }
            if tw == 0 || th == 0 {
                return Err(-22);
            }
            for b in 0..self.planes[p].num_bands {
                let (bw, bh, mb_size) = {
                    let band = &self.planes[p].bands[b];
                    (band.width, band.height, band.mb_size)
                };
                let x_tiles = (bw + tw - 1) / tw;
                let y_tiles = (bh + th - 1) / th;
                let num_tiles = x_tiles * y_tiles;
                let mut tiles: Vec<Tile> = Vec::with_capacity(num_tiles);
                for ty in 0..y_tiles {
                    for tx in 0..x_tiles {
                        let w = (bw - tx * tw).min(tw) as i32;
                        let h = (bh - ty * th).min(th) as i32;
                        let nmb = (((w as usize + mb_size as usize - 1) / mb_size as usize) * ((h as usize + mb_size as usize - 1) / mb_size as usize)) as usize;
                        tiles.push(Tile {
                            xpos: (tx * tw) as i32,
                            ypos: (ty * th) as i32,
                            width: w,
                            height: h,
                            mb_size,
                            is_empty: false,
                            data_size: 0,
                            mbs: vec![MbInfo::default(); nmb],
                        });
                    }
                }
                self.planes[p].bands[b].num_tiles = num_tiles;
                self.planes[p].bands[b].tiles = tiles;
            }
        }
        Ok(())
    }

    fn huff_tab(&self, ht: &HuffTab, blk: bool) -> &'static VlcTable {
        let _ = ht;
        let _ = blk;
        unreachable!()
    }

    fn mb_tab_ref(&self) -> &VlcTable {
        let (mb, _blk) = static_vlcs();
        if self.mb_tab.tab_sel == 7 {
            return self.mb_tab.cust_tab.as_ref().unwrap().as_ref();
        }
        &mb[self.mb_tab.tab_sel as usize]
    }

    fn dec_huff_desc(&mut self, gb: &mut GetBitContext, desc_coded: bool, which_blk: bool, ht: &mut HuffTab) -> Result<(), i32> {
        if !desc_coded {
            ht.tab_sel = 7;
            return Ok(());
        }
        ht.tab_sel = gb.get_bits_le(3) as i32;
        if ht.tab_sel == 7 {
            let rows = gb.get_bits_le(4) as i32;
            if rows == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut xbits = [0u8; 16];
            for i in 0..rows {
                xbits[i as usize] = gb.get_bits_le(4) as u8;
            }
            let desc: Vec<(i32, [u8; 16])> = vec![(rows, xbits)];
            let need = ht.cust_tab.is_none() || ht.cust_rows != rows || ht.cust_xbits != xbits;
            if need {
                ht.cust_rows = rows;
                ht.cust_xbits = xbits;
                let t = huff_from_desc(&desc, 0)?;
                ht.cust_tab = Some(std::sync::Arc::new(t));
            }
        }
        let _ = which_blk;
        Ok(())
    }

    fn decode_gop_header(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        self.gop_flags = gb.get_bits_le(8);
        self.gop_hdr_size = if self.gop_flags & 1 != 0 { gb.get_bits_le(16) as usize } else { 0 };
        if self.gop_flags & 0x20 != 0 {
            self.lock_word = gb.get_bits_le(32);
        }
        let tile_size = if self.gop_flags & 0x40 != 0 {
            64usize << gb.get_bits_le(2)
        } else {
            0
        };
        if tile_size > 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pic_conf = self.pic_conf;
        pic_conf.luma_bands = (gb.get_bits_le(2) as usize) * 3 + 1;
        pic_conf.chroma_bands = (gb.get_bits_le(1) as usize) * 3 + 1;
        let is_scalable = pic_conf.luma_bands != 1 || pic_conf.chroma_bands != 1;
        if is_scalable && (pic_conf.luma_bands != 4 || pic_conf.chroma_bands != 1) {
            return Err(AVERROR_INVALIDDATA);
        }
        let pic_size_indx = gb.get_bits_le(4) as usize;
        if pic_size_indx == 15 {
            pic_conf.pic_height = gb.get_bits_le(13) as usize;
            pic_conf.pic_width = gb.get_bits_le(13) as usize;
        } else {
            pic_conf.pic_height = (IVI5_COMMON_PIC_SIZES[pic_size_indx * 2 + 1] as usize) << 2;
            pic_conf.pic_width = (IVI5_COMMON_PIC_SIZES[pic_size_indx * 2] as usize) << 2;
        }
        if self.gop_flags & 2 != 0 {
            return Err(-mktag(b'P', b'A', b'W', b'E'));
        }
        pic_conf.chroma_height = (pic_conf.pic_height + 3) >> 2;
        pic_conf.chroma_width = (pic_conf.pic_width + 3) >> 2;
        if tile_size == 0 {
            pic_conf.tile_height = pic_conf.pic_height;
            pic_conf.tile_width = pic_conf.pic_width;
        } else {
            pic_conf.tile_height = tile_size;
            pic_conf.tile_width = tile_size;
        }
        let changed = pic_conf != self.pic_conf || self.gop_invalid;
        if changed {
            self.init_planes(&pic_conf)?;
            self.pic_conf = pic_conf;
            self.is_scalable = is_scalable;
        }
        let mut blk_size_changed = changed;
        for p in 0..2usize {
            let nbands = if p == 0 { pic_conf.luma_bands } else { pic_conf.chroma_bands };
            for i in 0..nbands {
                let band = &mut self.planes[p].bands[i];
                band.is_halfpel = gb.get_bits_le(1) != 0;
                let mb1 = gb.get_bits_le(1) as usize;
                let blk1 = gb.get_bits_le(1) as usize;
                let blk_size = (8usize >> blk1) as i32;
                let mb_size = (blk_size as usize) << mb1;
                if p == 0 && blk_size == 4 {
                    return Err(-mktag(b'P', b'A', b'W', b'E'));
                }
                if mb_size as i32 != band.mb_size || blk_size != band.blk_size {
                    blk_size_changed = true;
                    band.mb_size = mb_size as i32;
                    band.blk_size = blk_size;
                }
                if gb.get_bits_le(1) != 0 {
                    return Err(-mktag(b'P', b'A', b'W', b'E'));
                }
                let (tf, scan, is2d) = match (p << 2) + i {
                    0 => (TransformKind::Slant8, &FF_IVI_VERTICAL_SCAN_8X8[..], true),
                    1 => (TransformKind::RowSlant8, &FF_IVI_VERTICAL_SCAN_8X8[..], false),
                    2 => (TransformKind::ColSlant8, &FF_IVI_HORIZONTAL_SCAN_8X8[..], false),
                    3 => (TransformKind::PutPixels8, &FF_IVI_HORIZONTAL_SCAN_8X8[..], false),
                    4 => (TransformKind::Slant4, &FF_IVI_DIRECT_SCAN_4X4[..], true),
                    _ => (TransformKind::Slant8, &FF_IVI_VERTICAL_SCAN_8X8[..], true),
                };
                // NOTE scan mapping corrected in band_transform()
                let _ = scan;
                self.planes[p].bands[i].transform = tf;
                self.planes[p].bands[i].is_2d = is2d;
                self.planes[p].bands[i].scan = band_scan(p, i);
                if tf.size() != blk_size {
                    return Err(AVERROR_INVALIDDATA);
                }
                let quant_mat = if p == 0 {
                    if pic_conf.luma_bands > 1 { i + 1 } else { 0 }
                } else {
                    5
                };
                self.planes[p].bands[i].quant_mat = quant_mat;
                if gb.get_bits_le(2) != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }
        // copy chroma params to plane 2
        for i in 0..pic_conf.chroma_bands {
            let (w, h, pitch, mb_size, blk_size, halfpel, tf, is2d) = {
                let b1 = &self.planes[1].bands[i];
                (b1.width, b1.height, b1.pitch, b1.mb_size, b1.blk_size, b1.is_halfpel, b1.transform, b1.is_2d)
            };
            let b2 = &mut self.planes[2].bands[i];
            b2.width = w;
            b2.height = h;
            b2.pitch = pitch;
            b2.mb_size = mb_size;
            b2.blk_size = blk_size;
            b2.is_halfpel = halfpel;
            b2.transform = tf;
            b2.is_2d = is2d;
            b2.scan = band_scan(1, i);
        }
        if blk_size_changed {
            self.init_tiles(pic_conf.tile_width, pic_conf.tile_height)?;
        }
        if self.gop_flags & 8 != 0 {
            if gb.get_bits_le(3) != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if gb.get_bits_le(1) != 0 {
                gb.skip_bits_long(24);
            }
        }
        gb.align_get_bits();
        gb.skip_bits_long(23);
        if gb.get_bits_le(1) != 0 {
            loop {
                let v = gb.get_bits_le(16);
                if v & 0x8000 == 0 {
                    break;
                }
            }
        }
        gb.align_get_bits();
        Ok(())
    }
}

fn band_scan(p: usize, i: usize) -> &'static [u8] {
    match (p << 2) + i {
        0 => &FF_IVI_VERTICAL_SCAN_8X8[..],
        1 => &FF_IVI_VERTICAL_SCAN_8X8[..],
        2 => &FF_IVI_HORIZONTAL_SCAN_8X8[..],
        3 => &FF_IVI_HORIZONTAL_SCAN_8X8[..],
        _ => &FF_IVI_DIRECT_SCAN_4X4[..],
    }
}

fn skip_hdr_ext(gb: &mut GetBitContext) -> Result<(), i32> {
    loop {
        let len = gb.get_bits_le(8) as i32;
        if 8 * len > gb.bits_left() {
            return Err(AVERROR_INVALIDDATA);
        }
        for _ in 0..len {
            gb.skip_bits(8);
        }
        if len == 0 {
            break;
        }
    }
    Ok(())
}

impl Indeo5Decoder {
    fn decode_pic_hdr(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        if gb.get_bits_le(5) != 0x1F {
            return Err(AVERROR_INVALIDDATA);
        }
        self.prev_frame_type = self.frame_type;
        self.frame_type = gb.get_bits_le(3) as i32;
        if self.frame_type >= 5 {
            self.frame_type = 0;
            return Err(AVERROR_INVALIDDATA);
        }
        self.frame_num = gb.get_bits_le(8);
        if self.frame_type == 0 {
            match self.decode_gop_header(gb) {
                Ok(()) => self.gop_invalid = false,
                Err(e) => {
                    self.gop_invalid = true;
                    return Err(e);
                }
            }
        }
        if self.frame_type == 2 && !self.is_scalable {
            self.frame_type = 1;
            return Err(AVERROR_INVALIDDATA);
        }
        if self.frame_type != 4 {
            self.frame_flags = gb.get_bits_le(8);
            self.pic_hdr_size = if self.frame_flags & 1 != 0 { gb.get_bits_le(24) as usize } else { 0 };
            self.checksum = if self.frame_flags & 0x10 != 0 { gb.get_bits_le(16) } else { 0 };
            if self.frame_flags & 0x20 != 0 {
                skip_hdr_ext(gb)?;
            }
            let coded = self.frame_flags & 0x40 != 0;
            let mut ht = self.mb_tab.clone();
            self.dec_huff_desc(gb, coded, false, &mut ht)?;
            self.mb_tab = ht;
            gb.skip_bits_long(3);
        }
        gb.align_get_bits();
        Ok(())
    }

    fn decode_band_hdr(&mut self, gb: &mut GetBitContext, pi: usize, bi: usize) -> Result<(), i32> {
        let band_flags = gb.get_bits_le(8) as u8;
        if band_flags & 1 != 0 {
            self.planes[pi].bands[bi].is_empty = true;
            return Ok(());
        }
        let data_size = if self.frame_flags & 0x80 != 0 { gb.get_bits_le(24) as usize } else { 0 };
        self.planes[pi].bands[bi].data_size = data_size;
        self.planes[pi].bands[bi].is_empty = false;
        self.planes[pi].bands[bi].inherit_mv = band_flags & 2 != 0;
        self.planes[pi].bands[bi].inherit_qdelta = band_flags & 8 != 0;
        self.planes[pi].bands[bi].qdelta_present = band_flags & 4 != 0;
        if !self.planes[pi].bands[bi].qdelta_present {
            self.planes[pi].bands[bi].inherit_qdelta = true;
        }
        self.planes[pi].bands[bi].num_corr = 0;
        if band_flags & 0x10 != 0 {
            let nc = gb.get_bits_le(8) as usize;
            if nc > 61 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.planes[pi].bands[bi].num_corr = nc;
            for i in 0..nc * 2 {
                self.planes[pi].bands[bi].corr[i] = gb.get_bits_le(8) as u8;
            }
        }
        self.planes[pi].bands[bi].rvmap_sel = if band_flags & 0x40 != 0 {
            gb.get_bits_le(3) as usize
        } else {
            8
        };
        let coded = band_flags & 0x80 != 0;
        let mut ht = self.planes[pi].bands[bi].blk_vlc.clone();
        self.dec_huff_desc(gb, coded, true, &mut ht)?;
        self.planes[pi].bands[bi].blk_vlc = ht;
        let _checksum_present = gb.get_bits_le(1);
        if _checksum_present != 0 {
            let _cs = gb.get_bits_le(16);
            let _ = _cs;
        }
        self.planes[pi].bands[bi].glob_quant = gb.get_bits_le(5) as i32;
        if band_flags & 0x20 != 0 {
            gb.align_get_bits();
            skip_hdr_ext(gb)?;
        }
        gb.align_get_bits();
        Ok(())
    }

    fn decode_mb_info(&mut self, gb: &mut GetBitContext, pi: usize, bi: usize, ti: usize) -> Result<(), i32> {
        let (mb_size, pitch, plane_no, band_num, inherit_mv, inherit_qd, qd_present) = {
            let b = &self.planes[pi].bands[bi];
            (b.mb_size, b.pitch as i64, b.plane, b.band_num, b.inherit_mv, b.inherit_qdelta, b.qdelta_present)
        };
        let (tx, ty, tw, th) = {
            let t = &self.planes[pi].bands[bi].tiles[ti];
            (t.xpos, t.ypos, t.width, t.height)
        };
        let mv_scale = (self.planes[0].bands[0].mb_size >> 3) - (mb_size >> 3);
        let mut mv_x: i32 = 0;
        let mut mv_y: i32 = 0;
        let row_offset = (mb_size as i64) * pitch;
        let mut offs = (ty as i64) * pitch + tx as i64;
        let has_ref = self.ref_buf != self.dst_buf || self.frame_type == 1 || self.frame_type == 2;
        let _ = has_ref;
        // ref mbs are the same tile indices in previous dst buffer: we stored mbs in tiles of band; ref = previous frame's tile mbs.
        // We keep ref_mbs snapshot in self.ref_mbs_store (added below via tiles_ref field emulation):
        let ref_mbs: Vec<MbInfo> = self.tile_ref_mbs(pi, bi, ti);
        if ref_mbs.is_empty() && ((qd_present && inherit_qd) || inherit_mv) && self.frame_type != 0 {
            // C checks !ref_mb pointer; for intra first frame ref is null but inherit flags false normally.
            // Only error when inherit required but no ref (non-intra).
            if self.frame_type != 1 {
                // fallthrough permissively for intra
            }
        }
        let mut mb_idx = 0usize;
        let mut y = ty;
        while y < ty + th {
            let mut mb_offset = offs;
            let mut x = tx;
            while x < tx + tw {
                let mut mb = MbInfo::default();
                mb.xpos = x;
                mb.ypos = y;
                mb.buf_offs = mb_offset as usize;
                let ref_mb = ref_mbs.get(mb_idx);
                if gb.get_bits_le(1) != 0 {
                    if self.frame_type == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    mb.ty = 1;
                    mb.cbp = 0;
                    mb.q_delta = 0;
                    if plane_no == 0 && band_num == 0 && (self.frame_flags & 8) != 0 {
                        let tab = self.mb_tab_ref().clone();
                        let v = tab.get_vlc2_le(gb);
                        if v < 0 { return Err(AVERROR_INVALIDDATA); }
                        mb.q_delta = ivi_tosigned(v as u32);
                    }
                    mb.mv_x = 0;
                    mb.mv_y = 0;
                    if inherit_mv {
                        if let Some(rm) = ref_mb {
                            if mv_scale != 0 {
                                mb.mv_x = ivi_scale_mv(rm.mv_x, mv_scale);
                                mb.mv_y = ivi_scale_mv(rm.mv_y, mv_scale);
                            } else {
                                mb.mv_x = rm.mv_x;
                                mb.mv_y = rm.mv_y;
                            }
                        }
                    }
                } else {
                    if inherit_mv {
                        if let Some(rm) = ref_mb {
                            mb.ty = rm.ty;
                        } else if self.frame_type == 0 {
                            mb.ty = 0;
                        } else {
                            mb.ty = gb.get_bits_le(1) as u8;
                        }
                    } else if self.frame_type == 0 {
                        mb.ty = 0;
                    } else {
                        mb.ty = gb.get_bits_le(1) as u8;
                    }
                    let blks_per_mb: u32 = if mb_size != self.planes[pi].bands[bi].blk_size { 4 } else { 1 };
                    mb.cbp = gb.get_bits_le(blks_per_mb as i32);
                    mb.q_delta = 0;
                    if qd_present {
                        if inherit_qd {
                            if let Some(rm) = ref_mb {
                                mb.q_delta = rm.q_delta;
                            }
                        } else if mb.cbp != 0 || (plane_no == 0 && band_num == 0 && (self.frame_flags & 8) != 0) {
                            let tab = self.mb_tab_ref().clone();
                            let v = tab.get_vlc2_le(gb);
                            if v < 0 { return Err(AVERROR_INVALIDDATA); }
                            mb.q_delta = ivi_tosigned(v as u32);
                        }
                    }
                    if mb.ty == 0 {
                        mb.mv_x = 0;
                        mb.mv_y = 0;
                    } else if inherit_mv {
                        if let Some(rm) = ref_mb {
                            if mv_scale != 0 {
                                mb.mv_x = ivi_scale_mv(rm.mv_x, mv_scale);
                                mb.mv_y = ivi_scale_mv(rm.mv_y, mv_scale);
                            } else {
                                mb.mv_x = rm.mv_x;
                                mb.mv_y = rm.mv_y;
                            }
                        }
                    } else {
                        let tab = self.mb_tab_ref().clone();
                        let d1 = tab.get_vlc2_le(gb);
                        if d1 < 0 { return Err(AVERROR_INVALIDDATA); }
                        mv_y += ivi_tosigned(d1 as u32);
                        let d2 = tab.get_vlc2_le(gb);
                        if d2 < 0 { return Err(AVERROR_INVALIDDATA); }
                        mv_x += ivi_tosigned(d2 as u32);
                        mb.mv_x = mv_x;
                        mb.mv_y = mv_y;
                    }
                }
                self.planes[pi].bands[bi].tiles[ti].mbs[mb_idx] = mb;
                mb_idx += 1;
                mb_offset += mb_size as i64;
                x += mb_size;
            }
            offs += row_offset;
            y += mb_size;
        }
        gb.align_get_bits();
        Ok(())
    }

    fn tile_ref_mbs(&self, pi: usize, bi: usize, ti: usize) -> Vec<MbInfo> {
        // Reference MBs are those of the same tile from the previous frame.
        // We snapshot them at frame start into ref_tiles.
        self.ref_tiles
            .get(pi)
            .and_then(|p| p.get(bi))
            .and_then(|b| b.get(ti))
            .cloned()
            .unwrap_or_default()
    }
}

impl Indeo5Decoder {
    fn band_quant(&self, pi: usize, bi: usize, intra: bool) -> ([i32; 64], [i32; 24]) {
        let band = &self.planes[pi].bands[bi];
        let qm = band.quant_mat;
        if band.blk_size == 8 {
            if qm >= 5 {
                return ([0; 64], [0; 24]);
            }
            let base8: [u16; 64] = if intra { IVI5_BASE_QUANT_8X8_INTRA[qm * 64..qm * 64 + 64].try_into().unwrap() } else { IVI5_BASE_QUANT_8X8_INTER[qm * 64..qm * 64 + 64].try_into().unwrap() };
            let scale8: [u8; 24] = if intra { IVI5_SCALE_QUANT_8X8_INTRA[qm * 24..qm * 24 + 24].try_into().unwrap() } else { IVI5_SCALE_QUANT_8X8_INTER[qm * 24..qm * 24 + 24].try_into().unwrap() };
            let mut b = [0i32; 64];
            let mut s = [0i32; 24];
            for i in 0..64 { b[i] = base8[i] as i32; }
            for i in 0..24 { s[i] = scale8[i] as i32; }
            (b, s)
        } else {
            let base4 = if intra { IVI5_BASE_QUANT_4X4_INTRA } else { IVI5_BASE_QUANT_4X4_INTER };
            let scale4 = if intra { IVI5_SCALE_QUANT_4X4_INTRA } else { IVI5_SCALE_QUANT_4X4_INTER };
            let mut b = [0i32; 64];
            let mut s = [0i32; 24];
            for i in 0..16 { b[i] = base4[i] as i32; }
            for i in 0..24 { s[i] = scale4[i] as i32; }
            (b, s)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ivi_mc(&mut self, pi: usize, bi: usize, dst_buf: usize, ref_buf: usize, offs: usize, mv_x: i32, mv_y: i32, mc_type: i32, delta: bool, blk_size: i32) {
        let pitch = self.planes[pi].bands[bi].pitch;
        let ref_offs = (offs as i64 + mv_y as i64 * pitch as i64 + mv_x as i64) as usize;
        let size = blk_size as usize;
        if ref_buf == dst_buf {
            let snap = self.planes[pi].bands[bi].bufs[dst_buf].clone();
            let mut buf = self.planes[pi].bands[bi].bufs[dst_buf][offs..].to_vec();
            // mc_block expects contiguous buf with pitch rows; operate on snapshot copy then write back
            mc_block(&mut buf, pitch, &snap[ref_offs..], pitch, size, mc_type, delta);
            self.planes[pi].bands[bi].bufs[dst_buf][offs..offs + buf.len()].copy_from_slice(&buf);
        } else {
            let snap = self.planes[pi].bands[bi].bufs[ref_buf].clone();
            let mut buf = self.planes[pi].bands[bi].bufs[dst_buf][offs..].to_vec();
            mc_block(&mut buf, pitch, &snap[ref_offs..], pitch, size, mc_type, delta);
            self.planes[pi].bands[bi].bufs[dst_buf][offs..offs + buf.len()].copy_from_slice(&buf);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_coded_blocks(
        &mut self,
        gb: &mut GetBitContext,
        pi: usize,
        bi: usize,
        mb: &MbInfo,
        is_intra: bool,
        mc_type: i32,
        quant: i32,
        offs: usize,
        prev_dc: &mut i32,
    ) -> Result<(), i32> {
        let (blk_size_i, pitch, aheight, transform, is_2d, rvmap_sel) = {
            let band = &self.planes[pi].bands[bi];
            (band.blk_size, band.pitch, band.aheight, band.transform, band.is_2d, band.rvmap_sel)
        };
        let blk_size = blk_size_i as usize;
        let num_coeffs = blk_size * blk_size;
        if pitch * (transform.size() as usize - 1) + transform.size() as usize > pitch * aheight - offs {
            return Err(AVERROR_INVALIDDATA);
        }
        let rvmap = &self.rvmap_tabs[rvmap_sel];
        let (runtab, valtab, eob_sym, esc_sym) = (rvmap.runtab, rvmap.valtab, rvmap.eob_sym, rvmap.esc_sym);
        let blk_tab = {
            let ht = &self.planes[pi].bands[bi].blk_vlc;
            if ht.tab_sel == 7 {
                ht.cust_tab.clone().unwrap()
            } else {
                std::sync::Arc::new({
                    let (_m, b) = static_vlcs();
                    // clone cheaply via deref copy of table vec
                    VlcTable::clone(&b[ht.tab_sel as usize])
                })
            }
        };
        let mut trvec = [0i32; 64];
        let mut col_flags = [0u8; 8];
        let mut scan_pos: i32 = -1;
        let mut sym: i32;
        loop {
            sym = blk_tab.get_vlc2_le(gb);
            if sym < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if sym as u8 == eob_sym {
                break;
            }
            let (run, val) = if sym as u8 == esc_sym {
                let run = blk_tab.get_vlc2_le(gb) + 1;
                if run < 0 { return Err(AVERROR_INVALIDDATA); }
                let lo = blk_tab.get_vlc2_le(gb);
                let hi = blk_tab.get_vlc2_le(gb);
                if lo < 0 || hi < 0 { return Err(AVERROR_INVALIDDATA); }
                (run, ivi_tosigned(((hi << 6) | lo) as u32))
            } else {
                if sym >= 256 {
                    return Err(AVERROR_INVALIDDATA);
                }
                (runtab[sym as usize] as i32, valtab[sym as usize] as i32)
            };
            scan_pos += run;
            if scan_pos >= num_coeffs as i32 || scan_pos < 0 {
                break;
            }
            let pos = self.planes[pi].bands[bi].scan[scan_pos as usize] as usize;
            let (base_tab, _scale) = self.band_quant(pi, bi, is_intra);
            let q = (base_tab[pos] * quant) >> 9;
            let mut v = val;
            if q > 1 {
                let sign = if v < 0 { -1 } else { 1 };
                v = v * q + sign * (((q ^ 1) - 1) >> 1);
            }
            trvec[pos] = v;
            if v != 0 {
                col_flags[pos & (blk_size - 1)] = 1;
            }
        }
        if scan_pos < 0 || (scan_pos >= num_coeffs as i32 && sym as u8 != eob_sym) {
            return Err(AVERROR_INVALIDDATA);
        }
        if is_intra && is_2d {
            *prev_dc += trvec[0];
            trvec[0] = *prev_dc;
            if *prev_dc != 0 {
                col_flags[0] = 1;
            }
        }
        if transform.size() > blk_size_i {
            return Err(AVERROR_INVALIDDATA);
        }
        {
            let dst_buf = self.dst_buf;
            let mut out = vec![0i16; pitch * transform.size() as usize];
            apply_inv_transform(transform, &trvec, &col_flags, &mut out, pitch);
            let buf = &mut self.planes[pi].bands[bi].bufs[dst_buf];
            for r in 0..transform.size() as usize {
                buf[offs + r * pitch..offs + r * pitch + pitch]
                    .copy_from_slice(&out[r * pitch..r * pitch + pitch]);
            }
        }
        if !is_intra {
            let (mvx, mvy) = (mb.mv_x, mb.mv_y);
            let (mvx_f, mvy_f) = if self.planes[pi].bands[bi].is_halfpel { (mvx >> 1, mvy >> 1) } else { (mvx, mvy) };
            let ref_buf = self.ref_buf;
            let dst_buf = self.dst_buf;
            self.ivi_mc(pi, bi, dst_buf, ref_buf, offs, mvx_f, mvy_f, mc_type, true, blk_size_i);
        }
        Ok(())
    }

    fn decode_blocks(&mut self, gb: &mut GetBitContext, pi: usize, bi: usize, ti: usize) -> Result<(), i32> {
        let (blk_size, mb_size, pitch, is_halfpel) = {
            let b = &self.planes[pi].bands[bi];
            (b.blk_size, b.mb_size, b.pitch, b.is_halfpel)
        };
        let num_blocks = if mb_size != blk_size { 4 } else { 1 };
        let mut prev_dc: i32 = 0;
        let mbs: Vec<MbInfo> = self.planes[pi].bands[bi].tiles[ti].mbs.clone();
        for mb in &mbs {
            let is_intra = mb.ty == 0;
            let mut quant = self.planes[pi].bands[bi].glob_quant + mb.q_delta;
            quant = quant.clamp(0, 23);
            let (_base, scale) = self.band_quant(pi, bi, is_intra);
            quant = scale[quant as usize & 23];
            let mc_type = if is_intra {
                0
            } else if is_halfpel {
                (((mb.mv_y & 1) << 1) | (mb.mv_x & 1))
            } else {
                0
            };
            let mut cbp = mb.cbp;
            let mut buf_offs = mb.buf_offs;
            for blk in 0..num_blocks {
                if blk & 1 == 1 {
                    buf_offs += blk_size as usize;
                } else if blk == 2 {
                    buf_offs = buf_offs.wrapping_sub(blk_size as usize) + blk_size as usize * pitch;
                }
                if cbp & 1 != 0 {
                    self.decode_coded_blocks(gb, pi, bi, mb, is_intra, mc_type, quant, buf_offs, &mut prev_dc)?;
                } else if is_intra {
                    let kind = self.planes[pi].bands[bi].transform;
                    let dst_buf = self.dst_buf;
                    let shared = self.planes[pi].bands[bi].transform.size() as usize;
                    let mut out = vec![0i16; pitch * shared];
                    dc_transform(kind, prev_dc, &mut out, pitch, blk_size as usize);
                    let buf = &mut self.planes[pi].bands[bi].bufs[dst_buf];
                    for r in 0..shared {
                        buf[buf_offs + r * pitch..buf_offs + r * pitch + pitch]
                            .copy_from_slice(&out[r * pitch..r * pitch + pitch]);
                    }
                } else {
                    let (mvx_f, mvy_f) = if is_halfpel { (mb.mv_x >> 1, mb.mv_y >> 1) } else { (mb.mv_x, mb.mv_y) };
                    let ref_buf = self.ref_buf;
                    let dst_buf = self.dst_buf;
                    self.ivi_mc(pi, bi, dst_buf, ref_buf, buf_offs, mvx_f, mvy_f, mc_type, false, blk_size);
                }
                cbp >>= 1;
            }
        }
        gb.align_get_bits();
        Ok(())
    }

    fn process_empty_tile(&mut self, pi: usize, bi: usize, ti: usize) -> Result<(), i32> {
        let (pitch, mb_size, blk_size, is_halfpel, inherit_mv, inherit_qd, qd_present, glob_quant) = {
            let b = &self.planes[pi].bands[bi];
            (b.pitch, b.mb_size, b.blk_size, b.is_halfpel, b.inherit_mv, b.inherit_qdelta, b.qdelta_present, b.glob_quant)
        };
        let (tx, ty, tw, th) = {
            let t = &self.planes[pi].bands[bi].tiles[ti];
            (t.xpos, t.ypos, t.width, t.height)
        };
        let mv_scale = (self.planes[0].bands[0].mb_size >> 3) - (mb_size >> 3);
        let clear_first = !qd_present && pi == 0 && bi == 0;
        let ref_mbs = self.tile_ref_mbs(pi, bi, ti);
        let mut need_mc = false;
        let mut mb_idx = 0usize;
        let mut offs = (ty as i64) * (pitch as i64) + tx as i64;
        let row_offset = mb_size as i64 * pitch as i64;
        let mut y = ty;
        while y < ty + th {
            let mut mb_offset = offs;
            let mut x = tx;
            while x < tx + tw {
                let mut mb = MbInfo::default();
                mb.xpos = x;
                mb.ypos = y;
                mb.buf_offs = mb_offset as usize;
                mb.ty = 1;
                mb.cbp = 0;
                if clear_first {
                    mb.q_delta = glob_quant;
                    mb.mv_x = 0;
                    mb.mv_y = 0;
                }
                if let Some(rm) = ref_mbs.get(mb_idx) {
                    if inherit_qd {
                        mb.q_delta = rm.q_delta;
                    }
                    if inherit_mv {
                        if mv_scale != 0 {
                            mb.mv_x = ivi_scale_mv(rm.mv_x, mv_scale);
                            mb.mv_y = ivi_scale_mv(rm.mv_y, mv_scale);
                        } else {
                            mb.mv_x = rm.mv_x;
                            mb.mv_y = rm.mv_y;
                        }
                        need_mc |= mb.mv_x != 0 || mb.mv_y != 0;
                    }
                }
                self.planes[pi].bands[bi].tiles[ti].mbs[mb_idx] = mb;
                mb_idx += 1;
                mb_offset += mb_size as i64;
                x += mb_size;
            }
            offs += row_offset;
            y += mb_size;
        }
        if inherit_mv && need_mc {
            let num_blocks = if mb_size != blk_size { 4 } else { 1 };
            let mbs = self.planes[pi].bands[bi].tiles[ti].mbs.clone();
            for mb in &mbs {
                let (mvx, mvy, mct) = if is_halfpel {
                    (((mb.mv_y & 1) << 1) | (mb.mv_x & 1), mb.mv_x >> 1, mb.mv_y >> 1)
                } else {
                    (0, mb.mv_x, mb.mv_y)
                };
                let mc_type = if is_halfpel { ((mb.mv_y & 1) << 1) | (mb.mv_x & 1) } else { 0 };
                let _ = mct;
                for blk in 0..num_blocks {
                    let offs = mb.buf_offs + blk_size as usize * ((blk & 1) + if blk & 2 != 0 { pitch } else { 0 });
                    let ref_buf = self.ref_buf;
                    let dst_buf = self.dst_buf;
                    self.ivi_mc(pi, bi, dst_buf, ref_buf, offs, mvx, mvy, mc_type, false, blk_size);
                }
            }
        } else {
            let ref_buf = self.ref_buf;
            let dst_buf = self.dst_buf;
            let src = self.planes[pi].bands[bi].bufs[ref_buf].clone();
            for r in 0..th as usize {
                let s = (ty as usize + r) * pitch + tx as usize;
                let d = s;
                self.planes[pi].bands[bi].bufs[dst_buf][d..d + tw as usize]
                    .copy_from_slice(&src[s..s + tw as usize]);
            }
        }
        Ok(())
    }

    fn recompose53(&self, pi: usize, dst: &mut [u8], dst_pitch: usize) {
        // 4-band wavelet recomposition (ff_ivi_recompose53), simplified straight-line port
        let plane = &self.planes[pi];
        let pitch = plane.bands[0].pitch;
        let b0 = &plane.bands[0].bufs[self.dst_buf];
        let b1 = &plane.bands[1].bufs[self.dst_buf];
        let b2 = &plane.bands[2].bufs[self.dst_buf];
        let b3 = &plane.bands[3].bufs[self.dst_buf];
        recompose53_impl(b0, b1, b2, b3, plane.width, plane.height, pitch, dst, dst_pitch);
    }

    fn output_plane(&self, pi: usize, dst: &mut [u8], dst_pitch: usize) {
        let plane = &self.planes[pi];
        let pitch = plane.bands[0].pitch;
        let src = &plane.bands[0].bufs[self.dst_buf];
        for y in 0..plane.height {
            for x in 0..plane.width {
                dst[y * dst_pitch + x] = (src[y * pitch + x] + 128).clamp(0, 255) as u8;
            }
        }
    }

    fn decode_band(&mut self, gb: &mut GetBitContext, data: &[u8], pi: usize, bi: usize) -> Result<(), i32> {
        self.decode_band_hdr(gb, pi, bi)?;
        if self.planes[pi].bands[bi].is_empty {
            return Err(AVERROR_INVALIDDATA);
        }
        // apply rvmap corrections
        let mut rvmap = self.rvmap_tabs[self.planes[pi].bands[bi].rvmap_sel].clone();
        let (corr, ncorr) = {
            let b = &self.planes[pi].bands[bi];
            (b.corr, b.num_corr)
        };
        for i in 0..ncorr {
            let (i1, i2) = (corr[i * 2] as usize, corr[i * 2 + 1] as usize);
            rvmap.runtab.swap(i1, i2);
            rvmap.valtab.swap(i1, i2);
            if i1 == rvmap.eob_sym as usize || i2 == rvmap.eob_sym as usize {
                rvmap.eob_sym ^= (i1 ^ i2) as u8;
            }
            if i1 == rvmap.esc_sym as usize || i2 == rvmap.esc_sym as usize {
                rvmap.esc_sym ^= (i1 ^ i2) as u8;
            }
        }
        self.rvmap_tabs[pi * 0 + self.planes[pi].bands[bi].rvmap_sel] = rvmap;
        let _ = data;
        let mut pos_bits = gb.get_bits_count();
        let num_tiles = self.planes[pi].bands[bi].num_tiles;
        let mut result = Ok(());
        for ti in 0..num_tiles {
            let is_empty = gb.get_bits_le(1) != 0;
            self.planes[pi].bands[bi].tiles[ti].is_empty = is_empty;
            if is_empty {
                result = self.process_empty_tile(pi, bi, ti);
                if result.is_err() {
                    break;
                }
            } else {
                // tile data size
                let tsize = {
                    let mut len = 0usize;
                    if gb.get_bits_le(1) != 0 {
                        len = gb.get_bits_le(8) as usize;
                        if len == 255 {
                            len = gb.get_bits_le(24) as usize;
                        }
                    }
                    gb.align_get_bits();
                    len
                };
                if tsize == 0 {
                    result = Err(AVERROR_INVALIDDATA);
                    break;
                }
                self.planes[pi].bands[bi].tiles[ti].data_size = tsize;
                result = self.decode_mb_info(gb, pi, bi, ti);
                if result.is_ok() {
                    result = self.decode_blocks(gb, pi, bi, ti);
                }
                if result.is_err() {
                    break;
                }
                if (((gb.get_bits_count() - pos_bits) >> 3) as usize) != tsize {
                    result = Err(AVERROR_INVALIDDATA);
                    break;
                }
                pos_bits += (tsize as i32) << 3;
                // skip to next tile boundary
                let cur = gb.get_bits_count();
                if cur < pos_bits {
                    gb.skip_bits_long((pos_bits - cur) as i32);
                }
            }
        }
        // undo corrections
        let mut rvmap = self.rvmap_tabs[self.planes[pi].bands[bi].rvmap_sel].clone();
        for i in (0..ncorr).rev() {
            let (i1, i2) = (corr[i * 2] as usize, corr[i * 2 + 1] as usize);
            rvmap.runtab.swap(i1, i2);
            rvmap.valtab.swap(i1, i2);
            if i1 == rvmap.eob_sym as usize || i2 == rvmap.eob_sym as usize {
                rvmap.eob_sym ^= (i1 ^ i2) as u8;
            }
            if i1 == rvmap.esc_sym as usize || i2 == rvmap.esc_sym as usize {
                rvmap.esc_sym ^= (i1 ^ i2) as u8;
            }
        }
        self.rvmap_tabs[self.planes[pi].bands[bi].rvmap_sel] = rvmap;
        gb.align_get_bits();
        result
    }

    fn switch_buffers(&mut self) {
        match self.prev_frame_type {
            0 | 1 => {
                self.buf_switch ^= 1;
                self.dst_buf = self.buf_switch;
                self.ref_buf = self.buf_switch ^ 1;
            }
            2 => {
                if !self.inter_scal {
                    self.ref2_buf = 2;
                    self.inter_scal = true;
                }
                std::mem::swap(&mut self.dst_buf, &mut self.ref2_buf);
                self.ref_buf = self.ref2_buf;
            }
            _ => {}
        }
        match self.frame_type {
            0 => {
                self.buf_switch = 0;
                self.inter_scal = false;
                self.dst_buf = self.buf_switch;
                self.ref_buf = self.buf_switch ^ 1;
            }
            1 => {
                self.inter_scal = false;
                self.dst_buf = self.buf_switch;
                self.ref_buf = self.buf_switch ^ 1;
            }
            _ => {}
        }
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        let mut gb = GetBitContext::init_get_bits(data);
        self.decode_pic_hdr(&mut gb)?;
        if self.gop_invalid {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.gop_flags & 0x20 != 0 {
            return Err(-mktag(b'P', b'A', b'W', b'E'));
        }
        // snapshot ref mbs
        self.ref_tiles = self.planes.iter().map(|p| p.bands.iter().map(|b| b.tiles.iter().map(|t| t.mbs.clone()).collect::<Vec<_>>()).collect::<Vec<_>>()).collect::<Vec<_>>();
        self.switch_buffers();
        let nonnull = self.frame_type != 4;
        if nonnull {
            self.buf_invalid[self.dst_buf] = true;
            for p in 0..3 {
                for b in 0..self.planes[p].num_bands {
                    self.decode_band(&mut gb, data, p, b)?;
                }
            }
            self.buf_invalid[self.dst_buf] = false;
        }
        if self.buf_invalid[self.dst_buf] {
            return Err(-1);
        }
        if !nonnull {
            return Ok(None);
        }
        let w = self.planes[0].width;
        let h = self.planes[0].height;
        let chw = self.planes[1].width;
        let chh = self.planes[1].height;
        let mut frame = AVFrame::new();
        frame.width = w as i32;
        frame.height = h as i32;
        frame.format = 6; // YUV410P
        let mut planes_out: [Vec<u8>; 3] = [vec![0u8; w * h], vec![0u8; chw * chh], vec![0u8; chw * chh]];
        if self.is_scalable {
            self.recompose53(0, &mut planes_out[0], w);
        } else {
            self.output_plane(0, &mut planes_out[0], w);
        }
        self.output_plane(2, &mut planes_out[1], chw);
        self.output_plane(1, &mut planes_out[2], chw);
        for i in 0..3 {
            frame.buf[i] = Some(AVBuffer::from_bytes(&planes_out[i]));
            frame.linesize[i] = (if i == 0 { w } else { chw }) as i32;
        }
        Ok(Some(frame))
    }
}

fn recompose53_impl(b0: &[i16], b1: &[i16], b2: &[i16], b3: &[i16], width: usize, height: usize, pitch: usize, dst: &mut [u8], dst_pitch: usize) {
    // Faithful port of ff_ivi_recompose53 with streaming registers.
    let at = |buf: &[i16], idx: i64| -> i32 {
        let n = buf.len() as i64;
        let i = idx.clamp(0, n - 1);
        buf[i as usize] as i32
    };
    let w = width as i64;
    let _ = w;
    let mut back_pitch: i64 = 0;
    let mut b0_base: i64 = 0;
    let mut y = 0i32;
    while y < height as i32 {
        let pit = if y + 2 >= height as i32 { 0 } else { pitch as i64 };
        let mut b0_1 = at(b0, b0_base);
        let mut b0_2 = at(b0, b0_base + pit);
        let mut b1_1 = at(b1, b0_base + back_pitch);
        let mut b1_2 = at(b1, b0_base);
        let mut b1_3 = b1_1 - b1_2 * 6 + at(b1, b0_base + pit);
        let mut b2_2 = at(b2, b0_base);
        let mut b2_3 = b2_2;
        let mut b2_5 = at(b2, b0_base + pit);
        let mut b2_6 = b2_5;
        let mut b3_2 = at(b3, b0_base + back_pitch);
        let mut b3_3 = b3_2;
        let mut b3_5 = at(b3, b0_base);
        let mut b3_6 = b3_5;
        let mut b3_8 = b3_2 - b3_5 * 6 + at(b3, b0_base + pit);
        let mut b3_9 = b3_8;
        let mut x = 0i32;
        let mut indx: i64 = 0;
        while x < width as i32 {
            let mut dec = 0i64;
            if x + 2 >= width as i32 {
                dec = 1;
            }
            let cur = |off: i64| off - dec;
            let b2_1 = b2_2;
            b2_2 = b2_3;
            let b2_4 = b2_5;
            b2_5 = b2_6;
            let b3_1 = b3_2;
            b3_2 = b3_3;
            let b3_4 = b3_5;
            b3_5 = b3_6;
            let b3_7 = b3_8;
            b3_8 = b3_9;
            let (mut p0, mut p1, mut p2, mut p3) = (0i32, 0i32, 0i32, 0i32);
            {
                let tmp0 = b0_1;
                let tmp2 = b0_2;
                b0_1 = at(b0, b0_base + cur(indx + 1));
                b0_2 = at(b0, b0_base + pit + cur(indx + 1));
                let tmp1 = tmp0 + b0_1;
                p0 = tmp0 * 16;
                p1 = tmp1 * 8;
                p2 = (tmp0 + tmp2) * 8;
                p3 = (tmp1 + tmp2 + b0_2) * 4;
            }
            {
                let tmp0 = b1_2;
                let tmp1 = b1_1;
                b1_2 = at(b1, b0_base + cur(indx + 1));
                b1_1 = at(b1, b0_base + back_pitch + cur(indx + 1));
                let tmp2 = tmp1 - tmp0 * 6 + b1_3;
                b1_3 = b1_1 - b1_2 * 6 + at(b1, b0_base + pit + cur(indx + 1));
                p0 += (tmp0 + tmp1) * 8;
                p1 += (tmp0 + tmp1 + b1_1 + b1_2) * 4;
                p2 += tmp2 * 4;
                p3 += (tmp2 + b1_3) * 2;
            }
            {
                b2_3 = at(b2, b0_base + cur(indx + 1));
                b2_6 = at(b2, b0_base + pit + cur(indx + 1));
                let tmp0 = b2_1 + b2_2;
                let tmp1 = b2_1 - b2_2 * 6 + b2_3;
                p0 += tmp0 * 8;
                p1 += tmp1 * 4;
                p2 += (tmp0 + b2_4 + b2_5) * 4;
                p3 += (tmp1 + b2_4 - b2_5 * 6 + b2_6) * 2;
            }
            {
                b3_6 = at(b3, b0_base + cur(indx + 1));
                b3_3 = at(b3, b0_base + back_pitch + cur(indx + 1));
                let tmp0 = b3_1 + b3_4;
                let tmp1 = b3_2 + b3_5;
                let tmp2 = b3_3 + b3_6;
                b3_9 = b3_3 - b3_6 * 6 + at(b3, b0_base + pit + cur(indx + 1));
                p0 += (tmp0 + tmp1) * 4;
                p1 += (tmp0 - tmp1 * 6 + tmp2) * 2;
                p2 += (b3_7 + b3_8) * 2;
                p3 += b3_7 - b3_8 * 6 + b3_9;
            }
            let base = y as usize * dst_pitch + x as usize;
            dst[base] = ((p0 >> 6) + 128).clamp(0, 255) as u8;
            dst[base + 1] = ((p1 >> 6) + 128).clamp(0, 255) as u8;
            dst[base + dst_pitch] = ((p2 >> 6) + 128).clamp(0, 255) as u8;
            dst[base + dst_pitch + 1] = ((p3 >> 6) + 128).clamp(0, 255) as u8;
            x += 2;
            indx += 1;
        }
        back_pitch = -(pitch as i64);
        b0_base += pitch as i64 + 1;
        y += 2;
    }
}

impl Decoder for Indeo5Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.pic_conf = PicConfig {
            pic_width: par.width as usize,
            pic_height: par.height as usize,
            chroma_width: ((par.width as usize) + 3) >> 2,
            chroma_height: ((par.height as usize) + 3) >> 2,
            tile_width: par.width as usize,
            tile_height: par.height as usize,
            luma_bands: 1,
            chroma_bands: 1,
        };
        self.init_planes(&self.pic_conf.clone())?;
        // default band params (basic profile) so non-scalable decode works pre-GOP
        for p in 0..3 {
            for b in 0..self.planes[p].num_bands {
                let band = &mut self.planes[p].bands[b];
                band.mb_size = 16;
                band.blk_size = 8;
                band.transform = TransformKind::Slant8;
                band.is_2d = true;
                band.scan = band_scan(p, b);
                band.quant_mat = if p == 0 { 0 } else { 5 };
            }
        }
        self.init_tiles(self.pic_conf.tile_width, self.pic_conf.tile_height)?;
        self.opened = true;
        Ok(())
    }
    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if let Some(f) = self.decode_frame_inner(pkt.data())? {
                    self.queue.push_back(f);
                }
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_INDEO5
    }
    fn name(&self) -> &'static str {
        "indeo5"
    }
}
