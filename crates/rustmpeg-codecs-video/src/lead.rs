//! LEAD MCMP decoder — port of `libavcodec/leaddec.c` (JPEG-style
//! VLC blocks over de-escaped XOR bitstream, simple IDCT).

use crate::idct::idct_put;
use crate::jpeg_tables::{AC_CHR_VAL, AC_LUM_VAL, STD_CHR_Q, STD_LUM_Q, ZIGZAG};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_LEAD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

const LUMA_DC_LEN: [i8; 12] = [2, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9];
const CHROMA_DC_LEN: [i8; 12] = [2, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const LUMA_AC_LEN: [i8; 162] = [
    2, 2, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7, 7, 7, 7, 8,
    8, 8, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 11, 11, 11, 11,
    12, 12, 12, 12, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16,
];
const CHROMA_AC_LEN: [i8; 162] = [
    2, 2, 3, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7,
    8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10,
    11, 11, 11, 11, 12, 12, 12, 12, 14, 15, 15, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16,
];

struct Tables {
    luma_dc: VlcTable,
    chroma_dc: VlcTable,
    luma_ac: VlcTable,
    chroma_ac: VlcTable,
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let luma_dc = VlcTable::init_from_lengths(9, &LUMA_DC_LEN, None, 0).unwrap();
        let chroma_dc = VlcTable::init_from_lengths(11, &CHROMA_DC_LEN, None, 0).unwrap();
        let luma_syms: Vec<i32> = AC_LUM_VAL.iter().map(|&v| v as i32).collect();
        let chroma_syms: Vec<i32> = AC_CHR_VAL.iter().map(|&v| v as i32).collect();
        let luma_ac = VlcTable::init_from_lengths(10, &LUMA_AC_LEN, Some(&luma_syms), 0).unwrap();
        let chroma_ac = VlcTable::init_from_lengths(10, &CHROMA_AC_LEN, Some(&chroma_syms), 0).unwrap();
        Tables { luma_dc, chroma_dc, luma_ac, chroma_ac }
    })
}

fn calc_dequant(out: &mut [u16; 64], quant_tbl: &[u16; 64], q: i32) {
    for i in 0..64 {
        out[i] = ((q * quant_tbl[ZIGZAG[i]] as i32) / 50).clamp(2, 32767) as u16;
    }
}

/// LEAD decoder.
#[derive(Debug)]
pub struct LeadDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Default for LeadDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
        }
    }
}

impl LeadDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_block(
        &self,
        gb: &mut GetBitContext,
        dc_table: &VlcTable,
        ac_table: &VlcTable,
        dc_pred: &mut i32,
        dequant: &[u16; 64],
        tmp: &mut [u8; 64],
    ) -> Result<(), i32> {
        let mut block = [0i16; 64];
        if gb.bits_left() <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let size = dc_table.get_vlc2(gb, 1);
        if size < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if size > 0 {
            *dc_pred += gb.get_sbits(size);
        }
        block[0] = (1024 + *dc_pred * dequant[0] as i32) as i16;
        let mut i = 1usize;
        while i < 64 {
            let symbol = ac_table.get_vlc2(gb, 2);
            if symbol < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if symbol == 0 {
                break;
            }
            i += (symbol >> 4) as usize;
            if i >= 64 {
                return Err(AVERROR_INVALIDDATA);
            }
            let sz = symbol & 0xF;
            if sz != 0 {
                block[ZIGZAG[i]] = (gb.get_sbits(sz) * dequant[i] as i32) as i16;
            }
            i += 1;
        }
        idct_put(tmp, 8, &block);
        Ok(())
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let format = u16::from_le_bytes([data[4], data[5]]);
        let (pix_fmt, zero, yuv20p_half, fields) = match format {
            0x0 => (AV_PIX_FMT_YUV420P, true, false, 1usize),
            0x6 | 0x8000 => (AV_PIX_FMT_YUV420P, false, true, 1),
            0x1000 => (AV_PIX_FMT_YUV420P, false, false, 1),
            0x1006 => (AV_PIX_FMT_YUV420P, false, false, 2),
            0x2000 => (AV_PIX_FMT_YUV444P, false, false, 1),
            0x2006 => (AV_PIX_FMT_YUV444P, false, false, 2),
            _ => return Err(rustmpeg_util::AVERROR_PATCHWELCOME),
        };
        let q = i16::from_le_bytes([data[6], data[7]]) as i32;
        let mut dequant = [[0u16; 64]; 2];
        calc_dequant(&mut dequant[0], &STD_LUM_Q, q);
        calc_dequant(&mut dequant[1], &STD_CHR_Q, q);

        let (w, h) = (self.width as usize, self.height as usize);
        let mb_log2 = if pix_fmt == AV_PIX_FMT_YUV444P { 3 } else { 4 };
        let blocks_per_mb = 2 + (1usize << mb_log2) * (1usize << mb_log2) / 64
            - 2 * yuv20p_half as usize;
        let lhs = (data.len().saturating_sub(8)) as u64 * 8;
        let rhs = ((w + (1 << mb_log2) - 1) >> mb_log2)
            * ((h + (1 << mb_log2) - 1) >> mb_log2)
            * blocks_per_mb
            * 4;
        if lhs < rhs as u64 {
            return Err(AVERROR_INVALIDDATA);
        }

        // de-escape: XOR 0x80, drop 0x00 after 0xFF
        let mut stream: Vec<u8> = Vec::with_capacity(data.len() - 8);
        let mut i = 8usize;
        while i < data.len() {
            let src = data[i] ^ 0x80;
            stream.push(src);
            if src == 0xFF && i + 1 < data.len() && (data[i + 1] ^ 0x80) == 0x00 {
                i += 1;
            }
            i += 1;
        }
        let t = tables();
        let mut gb = GetBitContext::init_get_bits(&stream);
        let mut dc_pred = [0i32; 3];

        let plane_dims = |plane: usize| -> (usize, usize) {
            if pix_fmt == AV_PIX_FMT_YUV444P {
                (w, h)
            } else if plane == 0 {
                (w, h)
            } else {
                (w / 2, h / 2)
            }
        };
        let nplanes = 3;
        let mut planes: Vec<Vec<u8>> = (0..nplanes)
            .map(|p| {
                let (pw, ph) = plane_dims(p);
                vec![0u8; pw * ph]
            })
            .collect();

        let mut put_block = |planes: &mut Vec<Vec<u8>>, plane: usize, bx: usize, by: usize, tmp: &[u8; 64]| {
            let (pw, ph) = plane_dims(plane);
            for r in 0..8 {
                for c in 0..8 {
                    let (xx, yy) = (bx + c, by + r);
                    if xx < pw && yy < ph {
                        planes[plane][yy * pw + xx] = tmp[r * 8 + c];
                    }
                }
            }
        };

        if pix_fmt == AV_PIX_FMT_YUV420P && zero {
            for mb_y in 0..h / 8 {
                for mb_x in 0..w / 16 {
                    for b in 0..4 {
                        let luma_block = b < 2;
                        let (dcv, acv) = if luma_block {
                            (&t.luma_dc, &t.luma_ac)
                        } else {
                            (&t.chroma_dc, &t.chroma_ac)
                        };
                        let plane = if luma_block { 0 } else { b - 1 };
                        let (x, y) = if luma_block {
                            (16 * mb_x + 8 * (b & 1), 8 * mb_y + 8 * (b >> 1))
                        } else {
                            (8 * mb_x, 4 * mb_y)
                        };
                        let mut tmp = [0u8; 64];
                        self.decode_block(&mut gb, dcv, acv, &mut dc_pred[plane], &dequant[if b < 4 { 1 } else { 0 }], &mut tmp)?;
                        let yclip = !luma_block && (y + 8 >= h / 2);
                        if yclip {
                            for yy in 0..8 {
                                if y + yy < h / 2 {
                                    put_block(&mut planes, plane, x, y + yy, &{
                                        let mut row_tmp = [0u8; 64];
                                        row_tmp[yy * 8..yy * 8 + 8].copy_from_slice(&tmp[yy * 8..yy * 8 + 8]);
                                        row_tmp
                                    });
                                }
                            }
                        } else {
                            put_block(&mut planes, plane, x, y, &tmp);
                        }
                    }
                }
            }
        } else if pix_fmt == AV_PIX_FMT_YUV420P {
            let luma_block_n = if yuv20p_half { 2 } else { 4 };
            let blocks_n = if yuv20p_half { 4 } else { 6 };
            for f in 0..fields {
                for mb_y in 0..((h + 15) / 16 / fields) {
                    for mb_x in 0..((w + 15) / 16) {
                        for b in 0..blocks_n {
                            let luma_block = b < luma_block_n;
                            let (dcv, acv) = if luma_block {
                                (&t.luma_dc, &t.luma_ac)
                            } else {
                                (&t.chroma_dc, &t.chroma_ac)
                            };
                            let plane = if luma_block {
                                0
                            } else if yuv20p_half {
                                b - 1
                            } else {
                                b - 3
                            };
                            let (x, y) = if luma_block {
                                (16 * mb_x + 8 * (b & 1), 16 * mb_y + 8 * (b >> 1))
                            } else {
                                (8 * mb_x, 8 * mb_y)
                            };
                            let mut tmp = [0u8; 64];
                            self.decode_block(&mut gb, dcv, acv, &mut dc_pred[plane], &dequant[if b < 4 { 1 } else { 0 }], &mut tmp)?;
                            // upstream writes with stride fields*linesize and
                            // duplicates luma rows for yuv20p_half (2x stride
                            // writes every other row, then copy_block8 fills).
                            let (pw, _ph) = plane_dims(plane);
                            let _ = pw;
                            let yy = f + y * fields;
                            if yuv20p_half && luma_block {
                                let (pw2, ph2) = plane_dims(plane);
                                for r in 0..8 {
                                    let dst_row = yy + r * fields;
                                    if dst_row < ph2 {
                                        for c in 0..8 {
                                            if x + c < pw2 {
                                                planes[plane][dst_row * pw2 + x + c] = tmp[r * 8 + c];
                                            }
                                        }
                                    }
                                }
                                // duplicate odd rows from even rows
                                for r in 0..8 {
                                    let src_row = yy + r * fields;
                                    let dst_row = src_row + fields;
                                    if dst_row < plane_dims(plane).1 {
                                        for c in 0..8 {
                                            let (pw2, _) = plane_dims(plane);
                                            planes[plane][dst_row * pw2 + x + c] = planes[plane][src_row * pw2 + x + c];
                                        }
                                    }
                                }
                            } else {
                                put_block(&mut planes, plane, x, yy, &tmp);
                            }
                        }
                    }
                }
            }
        } else {
            for f in 0..fields {
                for j in 0..((h + 7) / fields / 8) {
                    for i in 0..((w + 7) / 8) {
                        for plane in 0..3 {
                            let (dcv, acv) = if plane == 0 {
                                (&t.luma_dc, &t.luma_ac)
                            } else {
                                (&t.chroma_dc, &t.chroma_ac)
                            };
                            let mut tmp = [0u8; 64];
                            self.decode_block(&mut gb, dcv, acv, &mut dc_pred[plane], &dequant[(plane != 0) as usize], &mut tmp)?;
                            put_block(&mut planes, plane, 8 * i, f + 8 * j * fields, &tmp);
                        }
                    }
                }
            }
        }

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = self.width;
        frame.height = self.height;
        for p in 0..3 {
            let (pw, _ph) = plane_dims(p);
            frame.linesize[p] = pw as i32;
            frame.buf[p] = Some(AVBuffer::from_bytes(&planes[p]));
        }
        Ok(frame)
    }
}

impl Decoder for LeadDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.len() < 20 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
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
        AV_CODEC_ID_LEAD
    }

    fn name(&self) -> &'static str {
        "lead"
    }
}
