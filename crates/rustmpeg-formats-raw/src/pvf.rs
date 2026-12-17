//! PVF (Portable Voice Format) demuxer - port of `libavformat/pvfdec.c`
//! (`ff_pvf_demuxer`, FFmpeg release/9.1). The file was `pvf.c` in older
//! trees; release/9.1 only ships `pvfdec.c`.
//!
//! Layout: the 5-byte magic `PVF1\n`, then one text line
//! `channels sample_rate bits_per_sample` (read with `ff_get_line` into a
//! 32-byte buffer), then raw PCM. There is no PVF muxer/encoder in FFmpeg
//! 9.1, so fixtures are crafted from the header logic.
//!
//! Packets come from `ff_pcm_read_packet` (see [`crate::pcm`]).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{av_reduce, AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::pcm::{pcm_read_packet, pcm_read_seek, PcmState};

/// `FF_SANE_NB_CHANNELS` (libavcodec/internal.h).
const FF_SANE_NB_CHANNELS: i32 = 512;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_skip`: seek when possible, otherwise read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

/// `ff_get_line` (libavformat/aviobuf.c): read until `\n`, `\r`, NUL or EOF,
/// storing at most `maxlen - 1` characters; a lone `\r` is pushed back.
fn ff_get_line(io: &mut dyn AvioRead, buf: &mut [u8]) -> usize {
    let maxlen = buf.len();
    let mut i = 0usize;
    let mut c: u8;
    loop {
        c = avio_r8(io) as u8;
        if c != 0 && i < maxlen - 1 {
            buf[i] = c;
            i += 1;
        }
        if c == b'\n' || c == b'\r' || c == 0 {
            break;
        }
    }
    if c == b'\r' {
        let next = avio_r8(io) as u8;
        if next != b'\n' && !io.avio_eof() {
            avio_skip(io, -1);
        }
    }
    buf[i] = 0;
    i
}

/// One `%d` conversion of C `sscanf`: skip whitespace, optional sign, digits.
/// glibc accumulates through `strtol` (saturating at the long range) and the
/// result is truncated to `int` on assignment.
fn scan_int(buf: &[u8], pos: &mut usize) -> Option<i32> {
    let is_space = |b: u8| matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r');
    while *pos < buf.len() && is_space(buf[*pos]) {
        *pos += 1;
    }
    let mut neg = false;
    if *pos < buf.len() && (buf[*pos] == b'+' || buf[*pos] == b'-') {
        neg = buf[*pos] == b'-';
        *pos += 1;
    }
    let digits_start = *pos;
    let mut val: i64 = 0;
    while *pos < buf.len() && buf[*pos].is_ascii_digit() {
        val = val
            .saturating_mul(10)
            .saturating_add(i64::from(buf[*pos] - b'0'));
        *pos += 1;
    }
    if *pos == digits_start {
        return None;
    }
    if neg {
        val = val.saturating_neg();
    }
    Some(val as i32)
}

/// `sscanf(buffer, "%d %d %d", ...) == 3`.
fn sscanf_three(buf: &[u8]) -> Option<(i32, i32, i32)> {
    let mut pos = 0usize;
    let a = scan_int(buf, &mut pos)?;
    let b = scan_int(buf, &mut pos)?;
    let c = scan_int(buf, &mut pos)?;
    Some((a, b, c))
}

/// `ff_get_pcm_codec_id(bps, flt, be, sflags)` (libavformat/utils.c), the
/// flags values used by the caller: `flt = 0`, `be = 1`, `sflags = 0xFFFF`.
fn get_pcm_codec_id(bps: i32, flt: bool, be: bool, sflags: i32) -> i32 {
    if bps <= 0 || bps > 64 {
        return AV_CODEC_ID_NONE;
    }
    if flt {
        return match bps {
            32 => {
                if be {
                    AV_CODEC_ID_PCM_F32BE
                } else {
                    AV_CODEC_ID_PCM_F32LE
                }
            }
            64 => {
                if be {
                    AV_CODEC_ID_PCM_F64BE
                } else {
                    AV_CODEC_ID_PCM_F64LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        };
    }
    let bps = (bps + 7) >> 3;
    if sflags & (1 << (bps - 1)) != 0 {
        match bps {
            1 => AV_CODEC_ID_PCM_S8,
            2 => {
                if be {
                    AV_CODEC_ID_PCM_S16BE
                } else {
                    AV_CODEC_ID_PCM_S16LE
                }
            }
            3 => {
                if be {
                    AV_CODEC_ID_PCM_S24BE
                } else {
                    AV_CODEC_ID_PCM_S24LE
                }
            }
            4 => {
                if be {
                    AV_CODEC_ID_PCM_S32BE
                } else {
                    AV_CODEC_ID_PCM_S32LE
                }
            }
            8 => {
                if be {
                    AV_CODEC_ID_PCM_S64BE
                } else {
                    AV_CODEC_ID_PCM_S64LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        }
    } else {
        match bps {
            1 => AV_CODEC_ID_PCM_U8,
            2 => {
                if be {
                    AV_CODEC_ID_PCM_U16BE
                } else {
                    AV_CODEC_ID_PCM_U16LE
                }
            }
            3 => {
                if be {
                    AV_CODEC_ID_PCM_U24BE
                } else {
                    AV_CODEC_ID_PCM_U24LE
                }
            }
            4 => {
                if be {
                    AV_CODEC_ID_PCM_U32BE
                } else {
                    AV_CODEC_ID_PCM_U32LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        }
    }
}

/// PVF demuxer (`ff_pvf_demuxer`).
#[derive(Debug, Default)]
pub struct PvfDemuxer {
    state: PcmState,
}

impl PvfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for PvfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        let b = |i: usize| data.get(i).copied().unwrap_or(0);
        if b(0) == b'P' && b(1) == b'V' && b(2) == b'F' && b(3) == b'1' && b(4) == b'\n' {
            100
        } else {
            0
        }
    }

    fn name(&self) -> &'static str {
        "pvf"
    }

    fn long_name(&self) -> &'static str {
        "PVF (Portable Voice Format)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 5);
        let mut buffer = [0u8; 32];
        ff_get_line(io, &mut buffer);
        let Some((channels, sample_rate, bps)) = sscanf_three(&buffer) else {
            return Err(AVERROR_INVALIDDATA);
        };

        if channels <= 0
            || channels > FF_SANE_NB_CHANNELS
            || bps <= 0
            || bps > i32::MAX / FF_SANE_NB_CHANNELS
            || sample_rate <= 0
        {
            return Err(AVERROR_INVALIDDATA);
        }

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.ch_layout.nb_channels = channels;
        st.codecpar.sample_rate = sample_rate;
        st.codecpar.codec_id = get_pcm_codec_id(bps, false, true, 0xFFFF);
        st.codecpar.bits_per_coded_sample = bps;
        st.codecpar.block_align = bps * st.codecpar.ch_layout.nb_channels / 8;

        // avpriv_set_pts_info(st, 64, 1, sample_rate)
        let (num, den, _exact) = av_reduce(1, i64::from(sample_rate), i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }

        // demux.c: data_offset = avio_tell() after read_header.
        self.state.data_offset = io.avio_tell();
        self.state.pts = 0;

        ctx.format_name = "pvf".to_string();
        ctx.format_long_name = "PVF (Portable Voice Format)".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        pcm_read_packet(ctx, io)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        pcm_read_seek(&mut self.state, ctx, io, ts, by_bytes)
    }
}
