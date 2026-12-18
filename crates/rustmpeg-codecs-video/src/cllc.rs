//! Canopus Lossless Codec decoder - port of `libavcodec/cllc.c`
//! (release/9.1).
//!
//! The packet payload is byte-swapped into 16-bit words and read MSB-first.
//! Each frame starts with a 16-bit skip, then one canonical VLC table per
//! component (luma/chroma or R/G/B or A/R/G/B), followed by per-line
//! prediction residuals.  Coding types: 0 = YUY2 (YUV422P), 1/2 = BGR24
//! (RGB24), 3 = BGRA (ARGB).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CLLC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_ARGB, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV422P};
use rustmpeg_util::{
    AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket,
};
use std::collections::VecDeque;

const VLC_BITS: i32 = 7;

/// `read_code_table`: decode one canonical VLC table description.
fn read_code_table(gb: &mut GetBitContext) -> Result<VlcTable, i32> {
    let num_lens = gb.get_bits(5);
    if num_lens > (VLC_BITS as u32) * 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut symbols: Vec<i32> = Vec::new();
    let mut bits: Vec<i8> = Vec::new();
    let mut num_codes_sum = 0u32;
    for i in 0..num_lens {
        let num_codes = gb.get_bits(9);
        num_codes_sum += num_codes;
        if num_codes_sum > 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        for _ in 0..num_codes {
            symbols.push(gb.get_bits(8) as i32);
            bits.push((i + 1) as i8);
        }
    }
    VlcTable::init_from_lengths(VLC_BITS, &bits, Some(&symbols), 0)
}

/// Core VLC fetch (`GET_VLC(..., VLC_BITS, VLC_DEPTH)`).
fn get_vlc_code(gb: &mut GetBitContext, vlc: &VlcTable) -> i32 {
    vlc.get_vlc2(gb, 2)
}

/// `read_argb_line`: ARGB quads, alpha predicted always, RGB only when the
/// reconstructed alpha is non-zero.
fn read_argb_line(
    gb: &mut GetBitContext,
    top_left: &mut [i32; 4],
    vlc: &[VlcTable],
    outbuf: &mut [u8],
    width: usize,
) {
    let mut pred = *top_left;
    for i in 0..width {
        let code = get_vlc_code(gb, &vlc[0]);
        pred[0] += code;
        outbuf[i * 4] = pred[0] as u8;
        if outbuf[i * 4] != 0 {
            let code = get_vlc_code(gb, &vlc[1]);
            pred[1] += code;
            outbuf[i * 4 + 1] = pred[1] as u8;
            let code = get_vlc_code(gb, &vlc[2]);
            pred[2] += code;
            outbuf[i * 4 + 2] = pred[2] as u8;
            let code = get_vlc_code(gb, &vlc[3]);
            pred[3] += code;
            outbuf[i * 4 + 3] = pred[3] as u8;
        } else {
            outbuf[i * 4 + 1] = 0;
            outbuf[i * 4 + 2] = 0;
            outbuf[i * 4 + 3] = 0;
        }
    }
    top_left[0] = i32::from(outbuf[0]);
    if top_left[0] != 0 {
        top_left[1] = i32::from(outbuf[1]);
        top_left[2] = i32::from(outbuf[2]);
        top_left[3] = i32::from(outbuf[3]);
    }
}

/// `read_rgb24_component_line`: one interleaved component (`outbuf[0]`
/// every three bytes).
fn read_rgb24_component_line(
    gb: &mut GetBitContext,
    top_left: &mut i32,
    vlc: &VlcTable,
    outbuf: &mut [u8],
    width: usize,
) {
    let mut pred = *top_left;
    for i in 0..width {
        let code = get_vlc_code(gb, vlc);
        pred += code;
        outbuf[i * 3] = pred as u8;
    }
    *top_left = i32::from(outbuf[0]);
}

/// `read_yuv_component_line`.
fn read_yuv_component_line(
    gb: &mut GetBitContext,
    top_left: &mut i32,
    vlc: &VlcTable,
    outbuf: &mut [u8],
    count: usize,
) {
    let mut pred = *top_left;
    for i in 0..count {
        let code = get_vlc_code(gb, vlc);
        pred += code;
        outbuf[i] = pred as u8;
    }
    *top_left = i32::from(outbuf[0]);
}

/// Swap the bytes of every 16-bit word (`bswap16_buf`).
fn bswap16(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() & !1);
    for pair in data.chunks_exact(2) {
        out.push(pair[1]);
        out.push(pair[0]);
    }
    out
}

/// Canopus Lossless decoder.
#[derive(Debug)]
pub struct CllcDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Default for CllcDecoder {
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

impl CllcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut info_offset = 0usize;
        let info_tag = u32::from_le_bytes(data[0..4].try_into().unwrap());
        if info_tag == u32::from_le_bytes(*b"INFO") {
            info_offset = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
            if info_offset > u32::MAX as usize - 8 || info_offset + 8 > data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            // ff_canopus_parse_info_tag only fills sample aspect ratio and
            // field order, which do not affect the decoded pixels.
            info_offset += 8;
        }
        let data_size = (data.len() - info_offset) & !1;
        let src = &data[info_offset..];
        let swapped = bswap16(&src[..data_size]);
        let mut gb = GetBitContext::init_get_bits(&swapped[..data_size]);

        let coding_type = (u32::from_le_bytes([
            *src.first().unwrap_or(&0),
            *src.get(1).unwrap_or(&0),
            *src.get(2).unwrap_or(&0),
            *src.get(3).unwrap_or(&0),
        ]) >> 8)
            & 0xFF;

        if gb.bits_left() < (self.height * self.width) as i32 {
            return Err(AVERROR_INVALIDDATA);
        }

        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w >> 1;
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        match coding_type {
            0 => {
                frame.format = AV_PIX_FMT_YUV422P;
                let _ = gb.get_bits(8);
                if gb.get_bits(8) != 0 {
                    return Err(AVERROR_PATCHWELCOME);
                }
                let mut y = vec![0u8; w * h];
                let mut u = vec![0u8; cw * h];
                let mut v = vec![0u8; cw * h];
                let vlc0 = read_code_table(&mut gb)?;
                let vlc1 = read_code_table(&mut gb)?;
                let (mut py, mut pu, mut pv) = (0x80i32, 0x80i32, 0x80i32);
                for i in 0..h {
                    read_yuv_component_line(&mut gb, &mut py, &vlc0, &mut y[i * w..(i + 1) * w], w);
                    read_yuv_component_line(
                        &mut gb,
                        &mut pu,
                        &vlc1,
                        &mut u[i * cw..(i + 1) * cw],
                        cw,
                    );
                    read_yuv_component_line(
                        &mut gb,
                        &mut pv,
                        &vlc1,
                        &mut v[i * cw..(i + 1) * cw],
                        cw,
                    );
                }
                frame.linesize[0] = self.width;
                frame.linesize[1] = self.width >> 1;
                frame.linesize[2] = self.width >> 1;
                frame.buf[0] = Some(AVBuffer::from_bytes(&y));
                frame.buf[1] = Some(AVBuffer::from_bytes(&u));
                frame.buf[2] = Some(AVBuffer::from_bytes(&v));
            }
            1 | 2 => {
                frame.format = AV_PIX_FMT_RGB24;
                gb.skip_bits(16);
                let mut vlc = Vec::new();
                for _ in 0..3 {
                    vlc.push(read_code_table(&mut gb)?);
                }
                let stride = w * 3;
                let mut pic = vec![0u8; stride * h];
                let mut pred = [0x80i32; 3];
                for i in 0..h {
                    for j in 0..3 {
                        let row = &mut pic[i * stride..(i + 1) * stride];
                        read_rgb24_component_line(&mut gb, &mut pred[j], &vlc[j], &mut row[j..], w);
                    }
                }
                frame.linesize[0] = stride as i32;
                frame.buf[0] = Some(AVBuffer::from_bytes(&pic));
            }
            3 => {
                frame.format = AV_PIX_FMT_ARGB;
                gb.skip_bits(16);
                let mut vlc = Vec::new();
                for _ in 0..4 {
                    vlc.push(read_code_table(&mut gb)?);
                }
                let stride = w * 4;
                let mut pic = vec![0u8; stride * h];
                let mut pred = [0i32, 0x80, 0x80, 0x80];
                for i in 0..h {
                    read_argb_line(
                        &mut gb,
                        &mut pred,
                        &vlc,
                        &mut pic[i * stride..(i + 1) * stride],
                        w,
                    );
                }
                frame.linesize[0] = stride as i32;
                frame.buf[0] = Some(AVBuffer::from_bytes(&pic));
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        Ok(frame)
    }
}

impl Decoder for CllcDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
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
                let frame = self.decode(pkt.data())?;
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
        AV_CODEC_ID_CLLC
    }

    fn name(&self) -> &'static str {
        "cllc"
    }
}
