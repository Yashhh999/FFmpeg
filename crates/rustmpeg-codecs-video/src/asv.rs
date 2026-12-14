//! ASUS V1/V2 decoder — port of `libavcodec/asvdec.c` (simple IDCT).

use crate::idct::idct_put;
use crate::mpeg12_tables::MPEG1_INTRA_MATRIX;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ASV1, AV_CODEC_ID_ASV2};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

const ASV_SCANTAB: [u8; 64] = [
    0x00, 0x08, 0x01, 0x09, 0x10, 0x18, 0x11, 0x19,
    0x02, 0x0A, 0x03, 0x0B, 0x12, 0x1A, 0x13, 0x1B,
    0x04, 0x0C, 0x05, 0x0D, 0x20, 0x28, 0x21, 0x29,
    0x06, 0x0E, 0x07, 0x0F, 0x14, 0x1C, 0x15, 0x1D,
    0x22, 0x2A, 0x23, 0x2B, 0x30, 0x38, 0x31, 0x39,
    0x16, 0x1E, 0x17, 0x1F, 0x24, 0x2C, 0x25, 0x2D,
    0x32, 0x3A, 0x33, 0x3B, 0x26, 0x2E, 0x27, 0x2F,
    0x34, 0x3C, 0x35, 0x3D, 0x36, 0x3E, 0x37, 0x3F,
];

const CCP_TAB: [(u16, u8); 17] = [
    (0x2, 2), (0x7, 5), (0xB, 5), (0x3, 5), (0xD, 5), (0x5, 5), (0x9, 5), (0x1, 5),
    (0xE, 5), (0x6, 5), (0xA, 5), (0x2, 5), (0xC, 5), (0x4, 5), (0x8, 5), (0x3, 2), (0xF, 5),
];
const LEVEL_TAB: [(u16, u8); 7] = [
    (3, 4), (3, 3), (3, 2), (0, 3), (2, 2), (2, 3), (2, 4),
];
const DC_CCP_TAB: [(u16, u8); 8] = [
    (0x2, 2), (0xB, 4), (0xF, 4), (0x3, 4), (0x5, 3), (0x7, 4), (0x1, 3), (0x0, 2),
];
const AC_CCP_TAB: [(u16, u8); 16] = [
    (0x00, 2), (0x37, 6), (0x05, 4), (0x17, 6), (0x02, 3), (0x27, 6), (0x0F, 6), (0x07, 6),
    (0x06, 3), (0x2F, 6), (0x01, 4), (0x1F, 5), (0x09, 4), (0x0D, 4), (0x0B, 4), (0x03, 4),
];
const ASV2_LEVEL_TAB: [(u16, u8); 63] = [
    (0x3F0, 10), (0x3D0, 10), (0x3B0, 10), (0x390, 10), (0x370, 10),
    (0x350, 10), (0x330, 10), (0x310, 10), (0x2F0, 10), (0x2D0, 10),
    (0x2B0, 10), (0x290, 10), (0x270, 10), (0x250, 10), (0x230, 10),
    (0x210, 10),
    (0x0F8, 8), (0x0E8, 8), (0x0D8, 8), (0x0C8, 8), (0x0B8, 8),
    (0x0A8, 8), (0x098, 8), (0x088, 8),
    (0x03C, 6), (0x034, 6), (0x02C, 6), (0x024, 6),
    (0x00E, 4), (0x00A, 4),
    (0x003, 2),
    (0x000, 5),
    (0x001, 2),
    (0x002, 4), (0x006, 4),
    (0x004, 6), (0x00C, 6), (0x014, 6), (0x01C, 6),
    (0x008, 8), (0x018, 8), (0x028, 8), (0x038, 8), (0x048, 8),
    (0x058, 8), (0x068, 8), (0x078, 8),
    (0x010, 10), (0x030, 10), (0x050, 10), (0x070, 10), (0x090, 10),
    (0x0B0, 10), (0x0D0, 10), (0x0F0, 10), (0x110, 10), (0x130, 10),
    (0x150, 10), (0x170, 10), (0x190, 10), (0x1B0, 10), (0x1D0, 10),
    (0x1F0, 10),
];

struct Tables {
    ccp: VlcTable,
    level: VlcTable,
    dc_ccp: VlcTable,
    ac_ccp: VlcTable,
    asv2_level: VlcTable,
    permutated: [u8; 64],
}

fn mk(tab: &[(u16, u8)], nb_bits: i32) -> VlcTable {
    let bits: Vec<u8> = tab.iter().map(|&(_, b)| b).collect();
    let codes: Vec<u32> = tab.iter().map(|&(c, _)| c as u32).collect();
    VlcTable::init_from_codes(nb_bits, &bits, &codes).unwrap()
}

fn mk_le(tab: &[(u16, u8)], nb_bits: i32) -> VlcTable {
    let bits: Vec<u8> = tab.iter().map(|&(_, b)| b).collect();
    let codes: Vec<u32> = tab.iter().map(|&(c, _)| c as u32).collect();
    VlcTable::init_sparse_le(nb_bits, &bits, &codes, None).unwrap()
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        // PERM_NONE: permutated_scantable[i] = ff_asv_scantab[i]
        Tables {
            ccp: mk(&CCP_TAB, 5),
            level: mk(&LEVEL_TAB, 4),
            dc_ccp: mk_le(&DC_CCP_TAB, 4),
            ac_ccp: mk_le(&AC_CCP_TAB, 6),
            asv2_level: mk_le(&ASV2_LEVEL_TAB, 10),
            permutated: ASV_SCANTAB,
        }
    })
}

/// ASV1/ASV2 decoder.
#[derive(Debug)]
pub struct AsvDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    codec_id: i32,
    width: i32,
    height: i32,
    intra_matrix: [i32; 64],
}

impl Default for AsvDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            codec_id: 0,
            width: 0,
            height: 0,
            intra_matrix: [0; 64],
        }
    }
}

impl AsvDecoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        let mut d = Self::default();
        d.codec_id = codec_id;
        d
    }

    fn asv1_get_level(&self, gb: &mut GetBitContext, t: &Tables) -> i32 {
        let code = t.level.get_vlc2(gb, 1);
        if code == 3 {
            gb.get_sbits(8)
        } else {
            code - 3
        }
    }

    fn asv2_get_level(&self, gb: &mut GetBitContext, t: &Tables) -> i32 {
        let code = t.asv2_level.get_vlc2_le(gb);
        if code == 31 {
            gb.get_sbits_le(8)
        } else {
            code - 31
        }
    }

    fn decode_block_asv1(&self, gb: &mut GetBitContext, block: &mut [i16; 64], t: &Tables) -> Result<(), i32> {
        block.fill(0);
        block[0] = (8 * gb.get_bits(8)) as i16;
        for i in 0..11usize {
            let ccp = t.ccp.get_vlc2(gb, 1);
            if ccp != 0 {
                if ccp == 16 {
                    break;
                }
                if ccp < 0 || i >= 10 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if ccp & 8 != 0 {
                    block[t.permutated[4 * i] as usize] =
                        ((self.asv1_get_level(gb, t) * self.intra_matrix[4 * i]) >> 4) as i16;
                }
                if ccp & 4 != 0 {
                    block[t.permutated[4 * i + 1] as usize] =
                        ((self.asv1_get_level(gb, t) * self.intra_matrix[4 * i + 1]) >> 4) as i16;
                }
                if ccp & 2 != 0 {
                    block[t.permutated[4 * i + 2] as usize] =
                        ((self.asv1_get_level(gb, t) * self.intra_matrix[4 * i + 2]) >> 4) as i16;
                }
                if ccp & 1 != 0 {
                    block[t.permutated[4 * i + 3] as usize] =
                        ((self.asv1_get_level(gb, t) * self.intra_matrix[4 * i + 3]) >> 4) as i16;
                }
            }
        }
        Ok(())
    }

    fn decode_block_asv2(&self, gb: &mut GetBitContext, block: &mut [i16; 64], t: &Tables) -> Result<(), i32> {
        block.fill(0);
        let count = gb.get_bits_le(4) as usize;
        block[0] = (8 * gb.get_bits_le(8)) as i16;
        let ccp = t.dc_ccp.get_vlc2_le(gb);
        if ccp & 4 != 0 {
            block[t.permutated[1] as usize] =
                ((self.asv2_get_level(gb, t) * self.intra_matrix[1]) >> 4) as i16;
        }
        if ccp & 2 != 0 {
            block[t.permutated[2] as usize] =
                ((self.asv2_get_level(gb, t) * self.intra_matrix[2]) >> 4) as i16;
        }
        if ccp & 1 != 0 {
            block[t.permutated[3] as usize] =
                ((self.asv2_get_level(gb, t) * self.intra_matrix[3]) >> 4) as i16;
        }
        for i in 1..=count {
            let ccp = t.ac_ccp.get_vlc2_le(gb);
            if ccp != 0 {
                if ccp & 8 != 0 {
                    block[t.permutated[4 * i] as usize] =
                        ((self.asv2_get_level(gb, t) * self.intra_matrix[4 * i]) >> 4) as i16;
                }
                if ccp & 4 != 0 {
                    block[t.permutated[4 * i + 1] as usize] =
                        ((self.asv2_get_level(gb, t) * self.intra_matrix[4 * i + 1]) >> 4) as i16;
                }
                if ccp & 2 != 0 {
                    block[t.permutated[4 * i + 2] as usize] =
                        ((self.asv2_get_level(gb, t) * self.intra_matrix[4 * i + 2]) >> 4) as i16;
                }
                if ccp & 1 != 0 {
                    block[t.permutated[4 * i + 3] as usize] =
                        ((self.asv2_get_level(gb, t) * self.intra_matrix[4 * i + 3]) >> 4) as i16;
                }
            }
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let t = tables();
        let mb_w = ((self.width + 15) / 16) as usize;
        let mb_h = ((self.height + 15) / 16) as usize;
        let mb_w2 = (self.width / 16) as usize;
        let mb_h2 = (self.height / 16) as usize;
        if (data.len() * 8) as i64 <= (mb_h * mb_w * 13) as i64 {
            // upstream: buf_size*8 < mb_height*mb_width*13 -> invalid
            if (data.len() as i64) * 8 < (mb_h * mb_w * 13) as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let mut planes: Vec<Vec<u8>> = vec![
            vec![0u8; w * h],
            vec![0u8; (w / 2) * (h / 2)],
            vec![0u8; (w / 2) * (h / 2)],
        ];
        let mut gb: GetBitContext;
        let bswapped: Vec<u8>;
        if self.codec_id == AV_CODEC_ID_ASV1 {
            bswapped = {
                let mut b = data.to_vec();
                for c in b.chunks_exact_mut(4) {
                    c.reverse();
                }
                b
            };
            gb = GetBitContext::init_get_bits(&bswapped);
        } else {
            // upstream init_get_bits8_le: same context, LE reads via
            // get_bits_le/show_bits_le (our reader is mode-free)
            gb = GetBitContext::init_get_bits(data);
        }
        let mut blocks: [[i16; 64]; 6] = [[0; 64]; 6];
        let mut put_mb = |planes: &mut Vec<Vec<u8>>, mb_x: usize, mb_y: usize, blocks: &[[i16; 64]; 6]| {
            let puts = [
                (0usize, 0usize, 0usize, 0usize),
                (1, 0, 8, 0),
                (2, 0, 0, 8),
                (3, 0, 8, 8),
                (4, 1, 0, 0),
                (5, 2, 0, 0),
            ];
            for &(bi, plane, dx, dy) in &puts {
                let (pw, ph) = if plane == 0 { (w, h) } else { (w / 2, h / 2) };
                let (bx, by) = if plane == 0 {
                    (mb_x * 16 + dx, mb_y * 16 + dy)
                } else {
                    (mb_x * 8, mb_y * 8)
                };
                let mut tmp = [0u8; 64];
                idct_put(&mut tmp, 8, &blocks[bi]);
                for r in 0..8 {
                    for c in 0..8 {
                        let (xx, yy) = (bx + c, by + r);
                        if xx < pw && yy < ph {
                            planes[plane][yy * pw + xx] = tmp[r * 8 + c];
                        }
                    }
                }
            }
        };
        for mb_y in 0..mb_h2 {
            for mb_x in 0..mb_w2 {
                for b in blocks.iter_mut() {
                    if self.codec_id == AV_CODEC_ID_ASV1 {
                        self.decode_block_asv1(&mut gb, b, t)?;
                    } else {
                        self.decode_block_asv2(&mut gb, b, t)?;
                    }
                }
                put_mb(&mut planes, mb_x, mb_y, &blocks);
            }
        }
        if mb_w2 != mb_w {
            for mb_y in 0..mb_h2 {
                for b in blocks.iter_mut() {
                    if self.codec_id == AV_CODEC_ID_ASV1 {
                        self.decode_block_asv1(&mut gb, b, t)?;
                    } else {
                        self.decode_block_asv2(&mut gb, b, t)?;
                    }
                }
                put_mb(&mut planes, mb_w2, mb_y, &blocks);
            }
        }
        if mb_h2 != mb_h {
            for mb_x in 0..mb_w {
                for b in blocks.iter_mut() {
                    if self.codec_id == AV_CODEC_ID_ASV1 {
                        self.decode_block_asv1(&mut gb, b, t)?;
                    } else {
                        self.decode_block_asv2(&mut gb, b, t)?;
                    }
                }
                put_mb(&mut planes, mb_x, mb_h2, &blocks);
            }
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV420P;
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

impl Decoder for AsvDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        if self.codec_id == 0 {
            self.codec_id = par.codec_id;
        }
        let scale = if self.codec_id == AV_CODEC_ID_ASV1 { 1 } else { 2 };
        let mut inv_qscale = if !par.extradata.is_empty() { par.extradata[0] as i32 } else { 0 };
        if inv_qscale == 0 {
            inv_qscale = if self.codec_id == AV_CODEC_ID_ASV1 { 6 } else { 10 };
        }
        for i in 0..64 {
            let index = ASV_SCANTAB[i] as usize;
            self.intra_matrix[i] = 64 * scale * MPEG1_INTRA_MATRIX[index] as i32 / inv_qscale;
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
        self.codec_id
    }

    fn name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_ASV2 { "asv2" } else { "asv1" }
    }
}
