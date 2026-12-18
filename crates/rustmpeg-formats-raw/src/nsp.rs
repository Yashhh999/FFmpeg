//! Computerized Speech Lab NSP demuxer - port of `libavformat/nspdec.c`
//! (`ff_nsp_demuxer`, FFmpeg release/9.1).
//!
//! IFF-style chunk layout. The probe is quirky: it compares the form type at
//! offset 4 (where a real IFF file stores the form size) against "DS16", so a
//! standards-compliant `FORM <size> DS16` file scores 0 and needs `-f nsp`.
//!
//! Chunks are `[4-byte big-endian tag][4-byte little-endian size][data]`:
//!
//! * `HEDR`/`HDR8`: size must be >= 32, sample rate is a little-endian word
//!   at offset 20.
//! * `NOTE`: a NUL-terminated comment string (stored as metadata, which this
//!   crate's `AVFormatContext` does not model) followed by a pad byte when
//!   the size is odd.
//! * `SDAB`: stereo; `SD_A`/`SD_2`..`SD_8`: mono. The chunk data is *not*
//!   skipped - the audio payload starts right after this chunk header.
//!
//! The payload is read by `ff_pcm_read_packet` as PCM signed 16-bit LE.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::AVERROR_INVALIDDATA;

use crate::pcm::{PcmState, pcm_read_packet, pcm_read_seek};

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
}

/// `avio_skip`: seek forward when possible, else read and discard.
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

/// `avio_get_str` (aviobuf.c): read up to `maxlen` bytes, stopping after the
/// NUL terminator; the remainder of `maxlen` is still consumed. Returns the
/// C value (length read incl. NUL, or `maxlen`).
fn avio_get_str(io: &mut dyn AvioRead, maxlen: i32, buflen: usize) -> i32 {
    if buflen == 0 {
        return -22; // AVERROR(EINVAL)
    }
    let maxlen = maxlen.max(0) as usize;
    let limit = (buflen - 1).min(maxlen);
    for i in 0..limit {
        if avio_r8(io) == 0 {
            return (i + 1) as i32;
        }
    }
    for i in limit..maxlen {
        if avio_r8(io) == 0 {
            return (i + 1) as i32;
        }
    }
    maxlen as i32
}

/// `nsp_probe`: `FORM` at 0 and `DS16` at 4 (the IFF size slot - upstream
/// compares the wrong offset).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb32 = |off: usize| u32::from_be_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)]);
    if rb32(0) == u32::from_be_bytes(*b"FORM") && rb32(4) == u32::from_be_bytes(*b"DS16") {
        rustmpeg_format_core::context::probe_score::MAX
    } else {
        0
    }
}

/// Computerized Speech Lab NSP demuxer (`ff_nsp_demuxer`).
#[derive(Debug, Default)]
pub struct NspDemuxer {
    /// `ff_pcm_read_seek` cursor state (`data_offset` stays 0 for NSP).
    state: PcmState,
}

impl NspDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

const MKBETAG_HEDR: u32 = u32::from_be_bytes(*b"HEDR");
const MKBETAG_HDR8: u32 = u32::from_be_bytes(*b"HDR8");
const MKBETAG_NOTE: u32 = u32::from_be_bytes(*b"NOTE");
const MKBETAG_SDAB: u32 = u32::from_be_bytes(*b"SDAB");
const MKBETAG_SD_A: u32 = u32::from_be_bytes(*b"SD_A");
const MKBETAG_SDA_: u32 = u32::from_be_bytes(*b"SDA_");

impl InputFormat for NspDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "nsp"
    }

    fn long_name(&self) -> &'static str {
        "Computerized Speech Lab NSP"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 12);
        let st = ctx.new_stream();

        let mut channels = 0i32;
        let mut rate = 0i32;
        while !io.avio_eof() {
            let chunk = avio_rb32(io);
            let size = avio_rl32(io);
            let pos = io.avio_tell();

            match chunk {
                MKBETAG_HEDR | MKBETAG_HDR8 => {
                    if size < 32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    avio_skip(io, 20);
                    rate = avio_rl32(io) as i32;
                    let consumed = io.avio_tell() - pos;
                    avio_skip(io, i64::from(size) - consumed);
                }
                MKBETAG_NOTE => {
                    // av_dict_set(&s->metadata, "Comment", value, 0) has no
                    // local representation; the string is consumed exactly.
                    avio_get_str(io, size as i32, 1024);
                    avio_skip(io, i64::from(size & 1));
                }
                MKBETAG_SDAB => channels = 2,
                // SD_2..SD_8 log "Unsupported chunk!" then fall through to
                // the mono case.
                c if (u32::from_be_bytes(*b"SD_2")..=u32::from_be_bytes(*b"SD_8")).contains(&c) => {
                    channels = 1;
                }
                MKBETAG_SD_A | MKBETAG_SDA_ => channels = 1,
                _ => {}
            }

            if channels != 0 {
                break;
            }
        }

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        // The C code assigns nb_channels on a zeroed layout (mask stays 0).
        st.codecpar.ch_layout.nb_channels = channels;
        st.codecpar.sample_rate = rate;
        st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
        st.codecpar.block_align = 2 * channels;

        ctx.format_name = "nsp".to_string();
        ctx.format_long_name = "Computerized Speech Lab NSP".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<rustmpeg_util::AVPacket, i32> {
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
