//! `remove_extra` bitstream filter
//! (`libavcodec/bsf/remove_extradata.c`, release/9.1).
//!
//! Strips the leading parameter sets / extradata prefix from packet payloads
//! for a set of video codecs. The amount stripped is decided by the codec
//! specific splitter:
//!
//! * AV1: first frame header/frame OBU;
//! * H.264: after SPS/PPS, at the first slice-ish NAL (with the exact
//!   SEI/AUD/SPS-EXT/0x0f exclusions of upstream);
//! * HEVC: after VPS/SPS/PPS, at the first non-SEI/AUD NAL;
//! * MPEG-4/AVS2/AVS3/CAVS: start code `0x1B3` (VOS/VOP) or `0x1B6`;
//! * MPEG-1/2: after the sequence header `0x1B3`, at the next non-`0x1B5`
//!   user-data start code below 0x200;
//! * VC-1: after the sequence header / entry point, at the next marker.
//!
//! The `freq` option chooses which packets are processed: `keyframe`
//! (default, only `AV_PKT_FLAG_KEY`), `all`, or `nonkeyframe`.
//! `avpriv_find_start_code` (`libavcodec/utils.c`) is ported literally,
//! including the 32-bit sliding state and the `end - 4` rewind.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AV1, AV_CODEC_ID_AVS2, AV_CODEC_ID_AVS3, AV_CODEC_ID_CAVS, AV_CODEC_ID_H264,
    AV_CODEC_ID_HEVC, AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_MPEG4,
    AV_CODEC_ID_VC1,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    AVPacket,
    error::AVERROR_INVALIDDATA,
    pkt_flag,
};

use crate::rb32;

/// `REMOVE_FREQ_KEYFRAME`.
pub const REMOVE_FREQ_KEYFRAME: i32 = 0;
/// `REMOVE_FREQ_ALL`.
pub const REMOVE_FREQ_ALL: i32 = 1;
/// `REMOVE_FREQ_NONKEYFRAME`.
pub const REMOVE_FREQ_NONKEYFRAME: i32 = 2;

/// `START_CODE` (`0x000001`).
const START_CODE: u32 = 0x000001;

/// `avpriv_find_start_code` (`libavcodec/utils.c`) over a slice.
///
/// `pos` is the current offset (`p`), `end` the buffer length; returns the
/// new offset and updates the 32-bit sliding `state`.
fn find_start_code(buf: &[u8], mut pos: usize, end: usize, state: &mut u32) -> usize {
    // av_assert0(p <= end); if (p >= end) return end;
    if pos >= end {
        return end;
    }

    for _ in 0..3 {
        let tmp = state.wrapping_shl(8);
        // *state = tmp + *(p++);
        *state = tmp.wrapping_add(buf[pos] as u32);
        pos += 1;
        if tmp == 0x100 || pos == end {
            return pos;
        }
    }

    while pos < end {
        if buf[pos - 1] > 1 {
            pos += 3;
        } else if buf[pos - 2] != 0 {
            pos += 2;
        } else if (buf[pos - 3] as u32) | (buf[pos - 1].wrapping_sub(1) as u32) != 0 {
            pos += 1;
        } else {
            pos += 1;
            break;
        }
    }

    // p = FFMIN(p, end) - 4; *state = AV_RB32(p); return p + 4;
    let p = pos.min(end) - 4;
    *state = rb32(&buf[p..]);
    p + 4
}

// ------------------------------------------------------------------ AV1

/// AV1 OBU types used here (`AV1_OBU_*`).
const AV1_OBU_FRAME_HEADER: i32 = 3;
const AV1_OBU_FRAME: i32 = 6;

/// `MAX_OBU_HEADER_SIZE` (av1_parse.h).
const MAX_OBU_HEADER_SIZE: usize = 10;

/// `get_leb128` (`libavcodec/leb.h`).
fn get_leb128(gb: &mut GetBitContext<'_>) -> i64 {
    let mut ret: i64 = 0;
    for i in 0..8 {
        let byte = gb.get_bits(8);
        ret |= ((byte & 0x7f) as i64) << (i * 7);
        if byte & 0x80 == 0 {
            break;
        }
    }
    ret
}

/// `parse_obu_header` (av1_parse.h, static inline): returns
/// `(obu_size, start_pos, obu_type)` or `AVERROR_INVALIDDATA`.
fn parse_obu_header(buf: &[u8]) -> Result<(i64, usize, i32), i32> {
    let buf_size = buf.len();
    let mut gb = GetBitContext::init_get_bits(&buf[..buf_size.min(MAX_OBU_HEADER_SIZE)]);

    if gb.get_bits1() != 0 {
        // obu_forbidden_bit
        return Err(AVERROR_INVALIDDATA);
    }
    let obu_type = gb.get_bits(4) as i32;
    let extension_flag = gb.get_bits1();
    let has_size_flag = gb.get_bits1();
    gb.skip_bits1(); // obu_reserved_1bit

    if extension_flag != 0 {
        let _temporal_id = gb.get_bits(3);
        let _spatial_id = gb.get_bits(2);
        gb.skip_bits(3); // extension_header_reserved_3bits
    }

    let obu_size: i64 = if has_size_flag != 0 {
        get_leb128(&mut gb)
    } else {
        buf_size as i64 - 1 - extension_flag as i64
    };

    if gb.bits_left() < 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    let start_pos = (gb.get_bits_count() / 8) as usize;
    let size = obu_size + start_pos as i64;
    if size > buf_size as i64 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok((obu_size, start_pos, obu_type))
}

/// `ff_av1_extract_obu`: OBU type and whole-OBU length.
fn av1_extract_obu(buf: &[u8]) -> Result<(i32, i64), i32> {
    let (obu_size, start_pos, obu_type) = parse_obu_header(buf)?;
    Ok((obu_type, obu_size + start_pos as i64))
}

/// `av1_split`: offset of the first frame header/frame OBU (0 if none).
fn av1_split(buf: &[u8]) -> usize {
    let mut ptr = 0usize;
    let mut buf_size = buf.len();
    while ptr < buf.len() {
        // ff_av1_extract_obu(&obu, ptr, buf_size): buf_size is the remaining
        // length, so the slice from ptr has exactly that length.
        let Ok((obu_type, len)) = av1_extract_obu(&buf[ptr..]) else {
            break;
        };
        if obu_type == AV1_OBU_FRAME_HEADER || obu_type == AV1_OBU_FRAME {
            return ptr;
        }
        ptr += len as usize;
        buf_size = buf_size.saturating_sub(len as usize);
    }
    0
}

// ---------------------------------------------------------------- H.264

const H264_NAL_SEI: u32 = 6;
const H264_NAL_SPS: u32 = 7;
const H264_NAL_PPS: u32 = 8;
const H264_NAL_AUD: u32 = 9;
const H264_NAL_SPS_EXT: u32 = 13;

/// `h264_split`.
fn h264_split(buf: &[u8]) -> usize {
    let end = buf.len();
    let mut ptr = 0usize;
    let mut state: u32 = u32::MAX;
    let mut has_sps = false;
    let mut has_pps = false;

    while ptr < end {
        ptr = find_start_code(buf, ptr, end, &mut state);
        if (state & 0xFFFF_FF00) != 0x100 {
            break;
        }
        let nalu_type = state & 0x1F;
        if nalu_type == H264_NAL_SPS {
            has_sps = true;
        } else if nalu_type == H264_NAL_PPS {
            has_pps = true;
        } else if (nalu_type != H264_NAL_SEI || has_pps)
            && nalu_type != H264_NAL_AUD
            && nalu_type != H264_NAL_SPS_EXT
            && nalu_type != 0x0f
        {
            if has_sps {
                while ptr - 4 > 0 && buf[ptr - 5] == 0 {
                    ptr -= 1;
                }
                return ptr - 4;
            }
        }
    }
    0
}

// ----------------------------------------------------------------- HEVC

const HEVC_NAL_VPS: u32 = 32;
const HEVC_NAL_SPS: u32 = 33;
const HEVC_NAL_PPS: u32 = 34;
const HEVC_NAL_AUD: u32 = 35;
const HEVC_NAL_SEI_PREFIX: u32 = 39;

/// `hevc_split`.
fn hevc_split(buf: &[u8]) -> usize {
    let end = buf.len();
    let mut ptr = 0usize;
    let mut state: u32 = u32::MAX;
    let mut has_vps = false;
    let mut has_sps = false;
    let mut has_pps = false;

    while ptr < end {
        ptr = find_start_code(buf, ptr, end, &mut state);
        if (state >> 8) != START_CODE {
            break;
        }
        let nut = (state >> 1) & 0x3F;
        if nut == HEVC_NAL_VPS {
            has_vps = true;
        } else if nut == HEVC_NAL_SPS {
            has_sps = true;
        } else if nut == HEVC_NAL_PPS {
            has_pps = true;
        } else if (nut != HEVC_NAL_SEI_PREFIX || has_pps) && nut != HEVC_NAL_AUD {
            if has_vps && has_sps {
                while ptr - 4 > 0 && buf[ptr - 5] == 0 {
                    ptr -= 1;
                }
                return ptr - 4;
            }
        }
    }
    0
}

// ------------------------------------------------------------- MPEG-1/2

/// `mpegvideo_split`.
fn mpegvideo_split(buf: &[u8]) -> usize {
    let mut state: u32 = u32::MAX;
    let mut found = false;
    for (i, &b) in buf.iter().enumerate() {
        state = state.wrapping_shl(8) | b as u32;
        if state == 0x1B3 {
            found = true;
        } else if found && state != 0x1B5 && state < 0x200 && state >= 0x100 {
            return i.saturating_sub(3);
        }
    }
    0
}

// -------------------------------------------------------------- MPEG-4

/// `mpeg4video_split`.
fn mpeg4video_split(buf: &[u8]) -> usize {
    let end = buf.len();
    let mut ptr = 0usize;
    let mut state: u32 = u32::MAX;
    while ptr < end {
        ptr = find_start_code(buf, ptr, end, &mut state);
        if state == 0x1B3 || state == 0x1B6 {
            return ptr.saturating_sub(4);
        }
    }
    0
}

// ----------------------------------------------------------------- VC-1

const VC1_CODE_ENTRYPOINT: u32 = 0x0000_010E;
const VC1_CODE_SEQHDR: u32 = 0x0000_010F;

fn is_marker(x: u32) -> bool {
    (x & !0xFF) == 0x100
}

/// `vc1_split`.
fn vc1_split(buf: &[u8]) -> usize {
    let end = buf.len();
    let mut ptr = 0usize;
    let mut state: u32 = u32::MAX;
    let mut charged = false;
    while ptr < end {
        ptr = find_start_code(buf, ptr, end, &mut state);
        if state == VC1_CODE_SEQHDR || state == VC1_CODE_ENTRYPOINT {
            charged = true;
        } else if charged && is_marker(state) {
            return ptr.saturating_sub(4);
        }
    }
    0
}

/// The `remove_extra` bitstream filter.
#[derive(Debug, Clone)]
pub struct RemoveExtradataBsf {
    freq: i32,
    codec_id: i32,
}

impl Default for RemoveExtradataBsf {
    fn default() -> Self {
        Self {
            freq: REMOVE_FREQ_KEYFRAME,
            codec_id: 0,
        }
    }
}

impl RemoveExtradataBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the `freq` option (`keyframe` / `all` / `nonkeyframe`).
    #[must_use]
    pub fn freq(mut self, freq: i32) -> Self {
        self.freq = freq;
        self
    }

    /// Splitter dispatch of `remove_extradata()` for the input codec.
    fn split(&self, data: &[u8]) -> usize {
        match self.codec_id {
            AV_CODEC_ID_AV1 => av1_split(data),
            AV_CODEC_ID_AVS2 | AV_CODEC_ID_AVS3 | AV_CODEC_ID_CAVS | AV_CODEC_ID_MPEG4 => {
                mpeg4video_split(data)
            }
            AV_CODEC_ID_H264 => h264_split(data),
            AV_CODEC_ID_HEVC => hevc_split(data),
            AV_CODEC_ID_MPEG1VIDEO | AV_CODEC_ID_MPEG2VIDEO => mpegvideo_split(data),
            AV_CODEC_ID_VC1 => vc1_split(data),
            _ => 0,
        }
    }
}

impl BitstreamFilter for RemoveExtradataBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.codec_id = par.codec_id;
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut pkt = packet.clone();
        if self.freq == REMOVE_FREQ_ALL
            || (self.freq == REMOVE_FREQ_NONKEYFRAME
                && pkt.flags & pkt_flag::KEY == 0)
            || (self.freq == REMOVE_FREQ_KEYFRAME && pkt.flags & pkt_flag::KEY != 0)
        {
            let i = self.split(pkt.data());
            // pkt->data += i; pkt->size -= i;
            let data = pkt.data()[i..].to_vec();
            pkt = crate::packet_with_data(&pkt, data);
        }
        Ok(Some(pkt))
    }

    fn name(&self) -> &'static str {
        "remove_extra"
    }
}
