//! Flash Screen Video v1/v2 decoder - port of libavcodec/flashsv.c
//! (release/9.1), color-depth-0 blocks and v2 hybrid/palette paths.

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_FLASHSV, AV_CODEC_ID_FLASHSV2};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

pub static FLASHSV2_DEFAULT_PALETTE: [u32; 128] = [
    0x000000, 0x333333, 0x666666, 0x999999, 0xCCCCCC, 0xFFFFFF,
    0x330000, 0x660000, 0x990000, 0xCC0000, 0xFF0000, 0x003300,
    0x006600, 0x009900, 0x00CC00, 0x00FF00, 0x000033, 0x000066,
    0x000099, 0x0000CC, 0x0000FF, 0x333300, 0x666600, 0x999900,
    0xCCCC00, 0xFFFF00, 0x003333, 0x006666, 0x009999, 0x00CCCC,
    0x00FFFF, 0x330033, 0x660066, 0x990099, 0xCC00CC, 0xFF00FF,
    0xFFFF33, 0xFFFF66, 0xFFFF99, 0xFFFFCC, 0xFF33FF, 0xFF66FF,
    0xFF99FF, 0xFFCCFF, 0x33FFFF, 0x66FFFF, 0x99FFFF, 0xCCFFFF,
    0xCCCC33, 0xCCCC66, 0xCCCC99, 0xCCCCFF, 0xCC33CC, 0xCC66CC,
    0xCC99CC, 0xCCFFCC, 0x33CCCC, 0x66CCCC, 0x99CCCC, 0xFFCCCC,
    0x999933, 0x999966, 0x9999CC, 0x9999FF, 0x993399, 0x996699,
    0x99CC99, 0x99FF99, 0x339999, 0x669999, 0xCC9999, 0xFF9999,
    0x666633, 0x666699, 0x6666CC, 0x6666FF, 0x663366, 0x669966,
    0x66CC66, 0x66FF66, 0x336666, 0x996666, 0xCC6666, 0xFF6666,
    0x333366, 0x333399, 0x3333CC, 0x3333FF, 0x336633, 0x339933,
    0x33CC33, 0x33FF33, 0x663333, 0x993333, 0xCC3333, 0xFF3333,
    0x003366, 0x336600, 0x660033, 0x006633, 0x330066, 0x663300,
    0x336699, 0x669933, 0x993366, 0x339966, 0x663399, 0x996633,
    0x6699CC, 0x99CC66, 0xCC6699, 0x66CC99, 0x9966CC, 0xCC9966,
    0x99CCFF, 0xCCFF99, 0xFF99CC, 0x99FFCC, 0xCC99FF, 0xFFCC99,
    0x111111, 0x222222, 0x444444, 0x555555, 0xAAAAAA, 0xBBBBBB,
    0xDDDDDD, 0xEEEEEE,
];

#[derive(Debug, Default)]
pub struct FlashSvDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    ver: i32,
    width: i32,
    height: i32,
    prev_frame: Vec<u8>,
    keyframe: Vec<u8>,
    keyframe_valid: bool,
}

impl FlashSvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn new_v2() -> Self {
        Self { ver: 2, ..Self::default() }
    }

    fn decode_hybrid(src: &[u8], dst: &mut [u8], dx: i32, dy: i32, h: i32, w: i32, stride: i32, pal: &[u32; 128]) -> Result<(), i32> {
        let mut sptr = 0usize;
        let mut y = dx + h;
        while y > dx {
            let mut doff = (y * stride + dy * 3) as usize;
            for _ in 0..w {
                if sptr >= src.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                if src[sptr] & 0x80 != 0 {
                    if sptr + 2 > src.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let c = (u16::from_be_bytes([src[sptr], src[sptr + 1]]) & !0x8000) as u32;
                    let b = c & 0x1F;
                    let g = (c >> 5) & 0x1F;
                    let r = c >> 10;
                    dst[doff] = ((b << 3) | (b >> 2)) as u8;
                    dst[doff + 1] = ((g << 3) | (g >> 2)) as u8;
                    dst[doff + 2] = ((r << 3) | (r >> 2)) as u8;
                    doff += 3;
                    sptr += 2;
                } else {
                    let c = pal[src[sptr] as usize];
                    sptr += 1;
                    dst[doff] = (c & 0xFF) as u8;
                    dst[doff + 1] = ((c >> 8) & 0xFF) as u8;
                    dst[doff + 2] = ((c >> 16) & 0xFF) as u8;
                    doff += 3;
                }
            }
            y -= 1;
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, data: &[u8], is_key: bool) -> Result<AVFrame, i32> {
        if data.len() < 4 {
            return Err(-1);
        }
        let mut gb = GetBitContext::init_get_bits(data);
        let block_width = 16 * (gb.get_bits(4) as i32 + 1);
        let image_width = gb.get_bits(12) as i32;
        let block_height = 16 * (gb.get_bits(4) as i32 + 1);
        let image_height = gb.get_bits(12) as i32;
        if self.ver == 2 {
            gb.skip_bits(6);
            if gb.get_bits(1) != 0 || gb.get_bits(1) != 0 {
                return Err(-1105392692); // AVERROR_PATCHWELCOME
            }
        }
        let h_blocks = image_width / block_width;
        let h_part = image_width % block_width;
        let v_blocks = image_height / block_height;
        let v_part = image_height % block_height;
        if h_blocks * v_blocks * 16 > gb.bits_left() {
            return Err(AVERROR_INVALIDDATA);
        }
        if image_width <= 0 || image_height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.width != 0 && (self.width != image_width || self.height != image_height) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = image_width;
        self.height = image_height;
        let lw = image_width * 3;
        let mut frame_data = vec![0u8; (image_width * 3 * image_height) as usize];
        if is_key && self.ver == 2 {
            self.keyframe_valid = false;
        }
        let ncols = h_blocks + if h_part > 0 { 1 } else { 0 };
        let nrows = v_blocks + if v_part > 0 { 1 } else { 0 };
        for j in 0..nrows {
            let y_pos = j * block_height;
            let cur_blk_height = if j < v_blocks { block_height } else { v_part };
            for i in 0..ncols {
                let x_pos = i * block_width;
                let cur_blk_width = if i < h_blocks { block_width } else { h_part };
                let mut size = gb.get_bits(16) as i32;
                let mut color_depth: u32 = 0;
                let mut has_diff = false;
                let mut diff_start: i32 = 0;
                let mut diff_height = cur_blk_height;
                if 8 * size > gb.bits_left() {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.ver == 2 && size != 0 {
                    gb.skip_bits(3);
                    color_depth = gb.get_bits(2);
                    has_diff = gb.get_bits(1) != 0;
                    let zlibprime_curr = gb.get_bits(1) != 0;
                    let zlibprime_prev = gb.get_bits(1) != 0;
                    if color_depth != 0 && color_depth != 2 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if has_diff {
                        if size < 3 || !self.keyframe_valid {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        diff_start = gb.get_bits(8) as i32;
                        diff_height = gb.get_bits(8) as i32;
                        if diff_start + diff_height > cur_blk_height {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        size -= 2;
                    }
                    if zlibprime_curr {
                        let _col = gb.get_bits(8);
                        let _row = gb.get_bits(8);
                        return Err(-1105392692);
                    }
                    let _ = zlibprime_prev;
                    size -= 1;
                }
                if has_diff {
                    for k in 0..cur_blk_height {
                        let off = ((image_height - y_pos - 1 - k) * lw + x_pos * 3) as usize;
                        let wlen = (cur_blk_width * 3) as usize;
                        frame_data[off..off + wlen].copy_from_slice(&self.keyframe[off..off + wlen]);
                    }
                }
                if size != 0 {
                    let byte_pos = (gb.get_bits_count() / 8) as usize;
                    let chunk = &data[byte_pos..byte_pos + size as usize];
                    let inflated = inflate_zlib(chunk).map_err(|_| AVERROR_INVALIDDATA)?;
                    let y2 = y_pos + diff_start;
                    if color_depth == 0 {
                        if (inflated.len() as i32) < cur_blk_width * 3 * diff_height {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        for k in 1..=diff_height {
                            let dst_off = (x_pos * 3 + (image_height - y2 - k) * lw) as usize;
                            let src_off = ((k - 1) * cur_blk_width * 3) as usize;
                            frame_data[dst_off..dst_off + (cur_blk_width * 3) as usize]
                                .copy_from_slice(&inflated[src_off..src_off + (cur_blk_width * 3) as usize]);
                        }
                    } else {
                        let dx = image_height - (y2 + 1 + diff_height);
                        Self::decode_hybrid(&inflated, &mut frame_data, dx, x_pos, diff_height, cur_blk_width, lw, &FLASHSV2_DEFAULT_PALETTE)?;
                    }
                    gb.skip_bits_long(8 * size);
                }
            }
        }
        if is_key && self.ver == 2 {
            self.keyframe = frame_data.clone();
            self.keyframe_valid = true;
        }
        self.prev_frame = frame_data.clone();
        let mut frame = AVFrame::new();
        frame.width = image_width;
        frame.height = image_height;
        frame.format = 4; // BGR24 (AV_PIX_FMT_BGR24 = 4? verify via pixfmt table; set below by name lookup fallback)
        frame.format = rustmpeg_util::av_pix_fmt_from_name("bgr24").unwrap_or(4);
        frame.buf[0] = Some(AVBuffer::from_bytes(&frame_data));
        frame.linesize[0] = lw;
        Ok(frame)
    }
}

impl Decoder for FlashSvDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id == AV_CODEC_ID_FLASHSV2 {
            self.ver = 2;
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
                let is_key = pkt.flags & 1 != 0;
                let f = self.decode_frame_inner(pkt.data(), is_key)?;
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
    fn codec_id(&self) -> i32 {
        if self.ver == 2 {
            AV_CODEC_ID_FLASHSV2
        } else {
            AV_CODEC_ID_FLASHSV
        }
    }
    fn name(&self) -> &'static str {
        if self.ver == 2 {
            "flashsv2"
        } else {
            "flashsv"
        }
    }
}
