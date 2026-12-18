//! 3DO STR demuxer - port of `libavformat/3dostr.c` (`ff_threedostr_demuxer`,
//! FFmpeg release/9.1).
//!
//! Chunked big/little-endian container: each chunk is a little-endian fourcc
//! followed by a big-endian u32 size (including the 8-byte header). The
//! header scan looks for an `SDNS` chunk carrying an `SHDR` sub-chunk with the
//! sample rate, channel count and codec (only `SDX2` DPCM is supported), then
//! packet reads consume `SDNS` chunks whose sub-chunk is `SSMP`.
//!
//! There is no 3DO STR muxer in FFmpeg 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, av_reduce, mktag,
};

use crate::pcm::av_get_packet;

const CTRL_TAG: u32 = mktag(b'C', b'T', b'R', b'L') as u32;
const SDNS_TAG: u32 = mktag(b'S', b'N', b'D', b'S') as u32;
const SHDR_TAG: u32 = mktag(b'S', b'H', b'D', b'R') as u32;
const SSMP_TAG: u32 = mktag(b'S', b'S', b'M', b'P') as u32;
const SDX2_TAG: u32 = mktag(b'S', b'D', b'X', b'2') as u32;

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

/// `avpriv_set_pts_info(st, 64, num, den)`.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `threedostr_probe`.
///
/// The C probe buffer is zero-padded: reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |i: usize| u32::from_le_bytes([b(i), b(i + 1), b(i + 2), b(i + 3)]);
    let rb32 = |i: usize| u32::from_be_bytes([b(i), b(i + 1), b(i + 2), b(i + 3)]);
    let mut i = 0usize;
    while i < data.len() {
        let chunk = rl32(i);
        let mut size = rb32(i + 4);
        // `p->buf_size - i < size` compares an int against an unsigned size.
        if size < 8 || ((data.len() - i) as u32) < size {
            return 0;
        }
        i += 8;
        size -= 8;
        match chunk {
            CTRL_TAG => {}
            SDNS_TAG => {
                if size < 56 {
                    return 0;
                }
                i += 8;
                if rl32(i) != SHDR_TAG {
                    return 0;
                }
                i += 28;
                if rb32(i) == 0 {
                    return 0;
                }
                i += 4;
                if rb32(i) == 0 {
                    return 0;
                }
                i += 4;
                return if rl32(i) == SDX2_TAG { 100 } else { 0 };
            }
            SHDR_TAG => {
                if size > 0x78 {
                    i += 0x78;
                    size -= 0x78;
                }
            }
            _ => {}
        }
        i += size as usize;
    }
    0
}

/// 3DO STR demuxer (`ff_threedostr_demuxer`).
#[derive(Debug, Default)]
pub struct ThreeDoStrDemuxer {}

impl ThreeDoStrDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {}
    }
}

impl InputFormat for ThreeDoStrDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "3dostr"
    }

    fn long_name(&self) -> &'static str {
        "3DO STR"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut codec = 0u32;
        // C: `unsigned ctrl_size = -1`.
        let mut ctrl_size: u32 = u32::MAX;
        let mut found_shdr = false;

        // The C loop condition also checks avio_feof(); at EOF every avio read
        // returns 0, so the `size < 8` check below terminates identically.
        while !found_shdr {
            let chunk = avio_rl32(io);
            let mut size = avio_rb32(io);

            if size < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            size -= 8;

            match chunk {
                CTRL_TAG => ctrl_size = size,
                SDNS_TAG => {
                    if size < 56 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    avio_skip(io, 8);
                    if avio_rl32(io) != SHDR_TAG {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    avio_skip(io, 24);

                    let st = ctx.new_stream();
                    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                    // Upstream assigns both fields before validating them.
                    st.codecpar.sample_rate = avio_rb32(io) as i32;
                    st.codecpar.ch_layout.nb_channels = avio_rb32(io) as i32;
                    if st.codecpar.ch_layout.nb_channels <= 0 || st.codecpar.sample_rate <= 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    codec = avio_rl32(io);
                    avio_skip(io, 4);
                    // `duration` is computed in unsigned 32-bit arithmetic.
                    let dur_field = avio_rb32(io);
                    let channels = st.codecpar.ch_layout.nb_channels as u32;
                    st.duration =
                        if ctrl_size == 20 || ctrl_size == 3 || ctrl_size == u32::MAX {
                            i64::from(dur_field.wrapping_sub(1) / channels)
                        } else {
                            i64::from(dur_field.wrapping_mul(16) / channels)
                        };
                    size -= 56;
                    found_shdr = true;
                }
                SHDR_TAG => {
                    if size > 0x78 {
                        avio_skip(io, 0x74);
                        size -= 0x78;
                        if avio_rl32(io) == CTRL_TAG && size > 4 {
                            ctrl_size = avio_rb32(io);
                            size -= 4;
                        }
                    }
                }
                _ => {}
            }

            avio_skip(io, i64::from(size));
        }

        if codec != SDX2_TAG {
            return Err(AVERROR_PATCHWELCOME);
        }
        let st = ctx.streams.last_mut().expect("SDNS created a stream");
        st.codecpar.codec_id = AV_CODEC_ID_SDX2_DPCM;
        st.codecpar.block_align = st.codecpar.ch_layout.nb_channels;
        let rate = st.codecpar.sample_rate;
        st.time_base = set_pts_info(1, rate);

        ctx.format_name = "3dostr".to_string();
        ctx.format_long_name = "3DO STR".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let channels = ctx
            .streams
            .first()
            .map_or(1, |st| st.codecpar.ch_layout.nb_channels);
        while !io.avio_eof() {
            let pos = io.avio_tell();
            let chunk = avio_rl32(io);
            let mut size = avio_rb32(io);

            if size == 0 {
                continue;
            }
            if size < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            size -= 8;

            match chunk {
                SDNS_TAG => {
                    if size <= 16 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    avio_skip(io, 8);
                    if avio_rl32(io) != SSMP_TAG {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    avio_skip(io, 4);
                    size -= 16;
                    let mut pkt = av_get_packet(io, size as i32)?;
                    pkt.pos = pos;
                    pkt.stream_index = 0;
                    pkt.duration = i64::from(size / channels as u32);
                    return Ok(pkt);
                }
                _ => {}
            }

            avio_skip(io, i64::from(size));
        }
        Err(AVERROR_EOF)
    }
}
