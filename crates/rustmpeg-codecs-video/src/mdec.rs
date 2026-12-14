//! Sony PlayStation MDEC decoder — port of `libavcodec/mdec.c`
//! (MPEG-1-style intra blocks, bswap16 bitstream, simple IDCT).

use crate::idct::idct_put;
use crate::jpeg_tables::ZIGZAG;
use crate::mpeg12_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MDEC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUVJ420P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

struct Tables {
    dc_lum: VlcTable,
    dc_chr: VlcTable,
    rl: VlcTable,
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let lum_codes: Vec<u32> = MPEG12_DC_LUM_CODE.iter().map(|&v| v as u32).collect();
        let dc_lum = VlcTable::init_from_codes(9, &MPEG12_DC_LUM_BITS, &lum_codes).unwrap();
        let chr_codes: Vec<u32> = MPEG12_DC_CHR_CODE.iter().map(|&v| v as u32).collect();
        let dc_chr = VlcTable::init_from_codes(10, &MPEG12_DC_CHR_BITS, &chr_codes).unwrap();
        // RL symbols: index 0..110 normal, 111 = escape, 112 = EOB(127 sentinel handled by caller via sym check)
        let mut bits = Vec::with_capacity(MPEG1_RL_CODEBITS.len() / 2 + 2);
        let mut codes = Vec::with_capacity(MPEG1_RL_CODEBITS.len() / 2 + 2);
        let mut syms = Vec::with_capacity(MPEG1_RL_CODEBITS.len() / 2 + 2);
        for i in 0..MPEG12_LEVEL.len() {
            bits.push(MPEG1_RL_CODEBITS[2 * i + 1] as u8);
            codes.push(MPEG1_RL_CODEBITS[2 * i] as u32);
            syms.push(i as i32);
        }
        bits.push(MPEG1_RL_ESC.1);
        codes.push(MPEG1_RL_ESC.0 as u32);
        syms.push(111);
        bits.push(MPEG1_RL_EOB.1);
        codes.push(MPEG1_RL_EOB.0 as u32);
        syms.push(112);
        let rl = VlcTable::init_sparse(9, &bits, &codes, Some(&syms)).unwrap();
        Tables { dc_lum, dc_chr, rl }
    })
}

fn decode_dc(gb: &mut GetBitContext, component: usize, t: &Tables) -> i32 {
    let (tab, maxbits) = if component == 0 {
        (&t.dc_lum, 9)
    } else {
        (&t.dc_chr, 10)
    };
    let size = tab.get_vlc2(gb, 3);
    if size <= 0 {
        return 0;
    }
    let _ = maxbits;
    let diff = gb.get_sbits(size);
    diff
}

/// MDEC decoder.
#[derive(Debug)]
pub struct MdecDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    coded_width: i32,
    coded_height: i32,
    quant_matrix: [u16; 64],
}

impl Default for MdecDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            coded_width: 0,
            coded_height: 0,
            quant_matrix: [0; 64],
        }
    }
}

impl MdecDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_block(
        &self,
        gb: &mut GetBitContext,
        block: &mut [i16; 64],
        n: usize,
        version: i32,
        qscale: i32,
        last_dc: &mut [i32; 3],
        t: &Tables,
    ) -> Result<(), i32> {
        block.fill(0);
        if version <= 2 {
            block[0] = (2 * gb.get_sbits(10) + 1024) as i16;
        } else {
            let component = if n <= 3 { 0 } else { n - 4 + 1 };
            let diff = decode_dc(gb, component, t);
            last_dc[component] += diff;
            block[0] = (last_dc[component] * 8) as i16;
        }
        let mut i = 0usize;
        loop {
            let sym = t.rl.get_vlc2(gb, 2);
            if sym < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if sym == 112 {
                break; // EOB
            }
            if sym == 111 {
                // escape: 6-bit run-1, then 10-bit signed level
                let run = gb.get_bits(6) as usize + 1;
                let level = gb.get_sbits(10);
                i += run;
                if i > 63 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let j = ZIGZAG[i];
                let mut lv = level;
                if lv < 0 {
                    lv = -lv;
                    lv = ((lv as u32 * qscale as u32 * self.quant_matrix[j] as u32) >> 3) as i32;
                    lv = (lv - 1) | 1;
                    lv = -lv;
                } else {
                    lv = ((lv as u32 * qscale as u32 * self.quant_matrix[j] as u32) >> 3) as i32;
                    lv = (lv - 1) | 1;
                }
                block[j] = lv as i16;
            } else {
                let run = MPEG12_RUN[sym as usize] as usize + 1;
                let level_abs = MPEG12_LEVEL[sym as usize] as i32;
                i += run;
                if i > 63 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let j = ZIGZAG[i];
                let mut lv = (level_abs * qscale * self.quant_matrix[j] as i32) >> 3;
                // sign bit: level = (level ^ signbit) - signbit
                let sign = gb.get_sbits(1);
                lv = (lv ^ sign) - sign;
                block[j] = lv as i16;
            }
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mb_w = ((self.coded_width.max(self.width) + 15) / 16) as usize;
        let mb_h = ((self.coded_height.max(self.height) + 15) / 16) as usize;
        let (w, h) = (self.width as usize, self.height as usize);
        if mb_w * mb_h * 3 > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let t = tables();
        // bswap16 the whole packet
        let mut bsw = data.to_vec();
        for c in bsw.chunks_exact_mut(2) {
            c.swap(0, 1);
        }
        let mut gb = GetBitContext::init_get_bits(&bsw);
        gb.skip_bits(32);
        let qscale = gb.get_bits(16) as i32;
        let version = gb.get_bits(16) as i32;
        let mut last_dc = [128i32; 3];
        let mut planes: Vec<Vec<u8>> = vec![vec![0u8; w * h], vec![0u8; (w / 2) * (h / 2)], vec![0u8; (w / 2) * (h / 2)]];
        let block_index = [5usize, 4, 0, 1, 2, 3];
        let mut blocks: [[i16; 64]; 6] = [[0; 64]; 6];
        for mb_x in 0..mb_w {
            for mb_y in 0..mb_h {
                for b in blocks.iter_mut() {
                    b.fill(0);
                }
                for &bi in &block_index {
                    self.decode_block(&mut gb, &mut blocks[bi], bi, version, qscale, &mut last_dc, t)?;
                }
                // idct_put (upstream dest offsets)
                let puts: [(usize, usize, usize, usize, usize); 6] = [
                    // (block, plane, xoff, yoff, chroma?) in full-res units
                    (0, 0, 0, 0, 0),
                    (1, 0, 8, 0, 0),
                    (2, 0, 0, 8, 0),
                    (3, 0, 8, 8, 0),
                    (4, 1, 0, 0, 1),
                    (5, 2, 0, 0, 1),
                ];
                for &(bi, plane, dx, dy, chroma) in &puts {
                    let (pw2, ph2) = if plane == 0 { (w, h) } else { (w / 2, h / 2) };
                    let (bx, by) = if chroma == 0 {
                        (mb_x * 16 + dx, mb_y * 16 + dy)
                    } else {
                        (mb_x * 8, mb_y * 8)
                    };
                    let mut tmp = [0u8; 64];
                    idct_put(&mut tmp, 8, &blocks[bi]);
                    for r in 0..8 {
                        for c in 0..8 {
                            let (xx, yy) = (bx + c, by + r);
                            if xx < pw2 && yy < ph2 {
                                planes[plane][yy * pw2 + xx] = tmp[r * 8 + c];
                            }
                        }
                    }
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUVJ420P;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = w as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&planes[0]));
        frame.linesize[1] = (w / 2) as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&planes[1]));
        frame.linesize[2] = (w / 2) as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&planes[2]));
        Ok(frame)
    }
}

impl Decoder for MdecDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.coded_width = par.width;
        self.coded_height = par.height;
        // quant_matrix[j] = intra_matrix[i] where j = permutation[i] (identity here)
        for (i, &v) in MPEG1_INTRA_MATRIX.iter().enumerate() {
            self.quant_matrix[ZIGZAG_INV[i]] = v;
        }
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
                let frame = self.decode_frame_inner(pkt.data())?;
                self.queue.push_back(frame);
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
        AV_CODEC_ID_MDEC
    }

    fn name(&self) -> &'static str {
        "mdec"
    }
}

static ZIGZAG_INV: [usize; 64] = {
    let mut inv = [0usize; 64];
    let mut i = 0;
    while i < 64 {
        inv[ZIGZAG[i]] = i;
        i += 1;
    }
    inv
};
