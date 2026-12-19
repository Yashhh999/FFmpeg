//! Sony PS2 VPK demuxer - port of `libavformat/vpk.c` (`ff_vpk_demuxer`),
//! FFmpeg release/9.1.
//!
//! Header (all little-endian):
//!
//! ```text
//! [0..4)   magic (see the probe trap below)
//! [4..8)   duration in "28/16 samples" units (u32, 32-bit arithmetic)
//! [8..12)  data offset
//! [12..16) block align
//! [16..20) sample rate
//! [20..24) channels
//! ```
//!
//! The stream is ADPCM PSX: `samples_per_block =
//! (block_align / channels * 28) / 16`, `block_count` blocks of
//! `block_align` bytes, and a final partial block assembled per channel with
//! the unused tail skipped.
//!
//! Probe trap (upstream, ported literally): the probe compares
//! `AV_RL32(buf)` with `MKBETAG('V','P','K',' ')`, i.e. a little-endian read
//! against a big-endian tag. Bytes `"VPK "` therefore score 0; only the
//! byte-swapped `" KP V"` scores 66. Real files are still detected by their
//! `.vpk` extension.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{av_reduce, AVERROR_INVALIDDATA, AVERROR_EOF, AVPacket, AVRational};

/// `AVPROBE_SCORE_MAX / 3 * 2`.
const VPK_PROBE_SCORE: i32 = 66;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let mut v = 0u32;
    for shift in [0, 8, 16, 24] {
        v |= avio_r8(io) << shift;
    }
    v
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

/// `avpriv_set_pts_info(st, 64, 1, rate)`.
fn set_pts_info(rate: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(1, i64::from(rate), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `av_get_audio_frame_duration2(par, block_align)` for ADPCM PSX
/// (libavcodec/utils.c): 28 samples per 16-byte block per channel.
fn adpcm_psx_frame_duration(block_align: i32, channels: i32) -> i32 {
    if channels <= 0 {
        // C divides by zero here; the demuxer only seeks after read_header
        // rejected non-positive channel counts.
        return 0;
    }
    let frame_bytes = block_align / (16 * channels);
    if frame_bytes > i32::MAX / 28 {
        return 0;
    }
    frame_bytes * 28
}

/// Sony PS2 VPK demuxer (`ff_vpk_demuxer`).
#[derive(Debug, Default)]
pub struct VpkDemuxer {
    data_start: u32,
    block_count: u32,
    current_block: u32,
    last_block_size: u32,
}

impl VpkDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for VpkDemuxer {
    /// `vpk_probe`: `AV_RL32(buf) == MKBETAG('V','P','K',' ')`.
    fn probe(&self, data: &[u8]) -> i32 {
        if data.len() < 4 {
            return 0;
        }
        let le = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        let be_tag = u32::from_be_bytes(*b"VPK ");
        if le != be_tag {
            return 0;
        }
        VPK_PROBE_SCORE
    }

    fn name(&self) -> &'static str {
        "vpk"
    }

    fn long_name(&self) -> &'static str {
        "Sony PS2 VPK"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.current_block = 0;
        let st = ctx.new_stream();

        avio_skip(io, 4);
        // u32 arithmetic in C: the multiply wraps before the division.
        st.duration = i64::from(avio_rl32(io).wrapping_mul(28) / 16);
        let offset = avio_rl32(io);
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX;
        st.codecpar.block_align = avio_rl32(io) as i32;
        st.codecpar.sample_rate = avio_rl32(io) as i32;
        if st.codecpar.sample_rate <= 0 || st.codecpar.block_align <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.ch_layout.nb_channels = avio_rl32(io) as i32;
        if st.codecpar.ch_layout.nb_channels <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let samples_per_block = i64::from(st.codecpar.block_align)
            .wrapping_div(i64::from(st.codecpar.ch_layout.nb_channels))
            .wrapping_mul(28)
            / 16;
        if samples_per_block <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // block_count is unsigned in C: the i64 division truncates to u32.
        self.block_count = ((st.duration + (samples_per_block - 1)) / samples_per_block) as u32;
        // last_block_size is unsigned in C too: i64 math truncated to u32.
        self.last_block_size = ((st.duration - (i64::from(self.block_count) - 1) * samples_per_block)
            * 16
            / 28
            * i64::from(st.codecpar.ch_layout.nb_channels)) as u32;

        if i64::from(offset) < io.avio_tell() {
            return Err(AVERROR_INVALIDDATA);
        }
        // avio_skip(pb, offset - avio_tell(pb)): seek result ignored.
        let tell = io.avio_tell();
        let _ = io.avio_seek(i64::from(offset) - tell, 1);
        self.data_start = offset;
        st.time_base = set_pts_info(st.codecpar.sample_rate);

        ctx.format_name = "vpk".to_string();
        ctx.format_long_name = "Sony PS2 VPK".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.current_block = self.current_block.wrapping_add(1);
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let par = &st.codecpar;
        let time_base = st.time_base;

        if self.current_block == self.block_count {
            let channels = par.ch_layout.nb_channels as u32;
            if par.ch_layout.nb_channels <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = self.last_block_size / channels;
            let skip = (par.block_align as u32)
                .wrapping_sub(self.last_block_size)
                / channels;
            let pos = io.avio_tell();

            let pkt_size = self.last_block_size as i32;
            if pkt_size < 0 {
                // av_new_packet() rejects a negative int size.
                return Err(-22);
            }
            let mut data = vec![0u8; pkt_size as usize];
            let mut ret: i32 = 0;
            for i in 0..channels {
                let off = (i * size) as usize;
                let end = off + size as usize;
                let r = io.avio_read(&mut data[off..end]);
                let _ = io.avio_seek(i64::from(skip), 1);
                match r {
                    Ok(n) if n == size as usize => ret = n as i32,
                    Ok(_) => {
                        ret = AVERROR_INVALIDDATA;
                        break;
                    }
                    Err(e) => {
                        ret = e;
                        break;
                    }
                }
            }
            if ret < 0 {
                return Err(ret);
            }
            let mut pkt = AVPacket::new(&data);
            pkt.pos = pos;
            pkt.stream_index = 0;
            pkt.time_base = time_base;
            Ok(pkt)
        } else if self.current_block < self.block_count {
            let mut pkt = crate::pcm::av_get_packet(io, par.block_align)?;
            pkt.stream_index = 0;
            pkt.time_base = time_base;
            Ok(pkt)
        } else {
            Err(AVERROR_EOF)
        }
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-1);
        };
        let par = &st.codecpar;
        let samples_per_block =
            adpcm_psx_frame_duration(par.block_align, par.ch_layout.nb_channels);
        if samples_per_block <= 0 {
            return Err(-1);
        }
        let timestamp = ts / i64::from(samples_per_block);
        let target = i64::from(self.data_start) + timestamp * i64::from(par.block_align);
        io.avio_seek(target, 0)?;
        self.current_block = timestamp as u32;
        // avpriv_update_cur_dts(s, st, timestamp * samples_per_block): the
        // local AVStream has no cur_dts field (harness limit, like MTAF).
        Ok(())
    }
}
