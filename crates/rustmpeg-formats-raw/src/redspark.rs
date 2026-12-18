//! RedSpark demuxer - port of `libavformat/redspark.c`
//! (`ff_redspark_demuxer`, FFmpeg release/9.1).
//!
//! The whole 4096-byte header is XOR-encrypted with a rolling key derived from
//! the first big-endian word:
//!
//! ```text
//! key = data ^ 0x52656453          (data = first ciphertext word)
//! plain[0..4) = data ^ key         => always "RedS"
//! key = rol(key, 11)
//! for each following word:
//!     key += rol(key, 3)          (32-bit wrap)
//!     plain = cipher ^ key
//! ```
//!
//! Decrypted fields: sample rate at 0x3c, `duration / 14` at 0x40, channels at
//! 0x4e and a loop flag at 0x4f (moves the coefficient table by 16 bytes).
//! The coefficient table (32 bytes per channel, 14 bytes skipped) becomes the
//! ADPCM-THP extradata. Packets are `8 * channels` bytes with a fixed
//! duration of 14, read until the header duration is reached or EOF.
//!
//! There is no RedSpark muxer in FFmpeg 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, probe_score};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::pcm::av_get_packet;

/// `HEADER_SIZE`.
const HEADER_SIZE: usize = 4096;

/// `rol(value, bits)` on 32-bit unsigned words.
fn rol(value: u32, bits: u32) -> u32 {
    value.rotate_left(bits)
}

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let b0 = avio_r8(io);
    let b1 = avio_r8(io);
    let b2 = avio_r8(io);
    let b3 = avio_r8(io);
    (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
}

/// `avpriv_set_pts_info(st, wrap, num, den)` with a 64-bit wrap: reduced time
/// base, kept at 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `AVIOContext` wrapper reproducing C's sticky `eof_reached` flag: the local
/// `MemoryIo::avio_eof` instead reports `pos >= size`, which would report EOF
/// one iteration early at an exact end of file. A successful seek clears it.
struct EofTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
}

impl AvioRead for EofTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read(buf);
        // C's fill_buffer sets eof_reached on a short read as well.
        if matches!(ret, Ok(n) if n < buf.len()) {
            *self.eof = true;
        }
        ret
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read_line(buf);
        if matches!(ret, Ok(0)) {
            *self.eof = true;
        }
        ret
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let ret = self.io.avio_seek(offset, whence);
        if ret.is_ok() {
            *self.eof = false;
        }
        ret
    }

    fn avio_tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    fn avio_size(&self) -> i64 {
        self.io.avio_size()
    }

    fn avio_eof(&self) -> bool {
        *self.eof
    }
}

/// `redspark_probe`: decrypt the first 8 bytes and look for "RedSpark".
///
/// The C probe buffer is zero-padded, so short inputs read as 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb32 = |off: usize| {
        (u32::from(b(off)) << 24)
            | (u32::from(b(off + 1)) << 16)
            | (u32::from(b(off + 2)) << 8)
            | u32::from(b(off + 3))
    };

    let mut data = rb32(0);
    let mut key = data ^ 0x5265_6453;
    data ^= key;
    let mut header = [0u8; 8];
    header[0..4].copy_from_slice(&data.to_be_bytes());
    key = rol(key, 11);

    key = key.wrapping_add(rol(key, 3));
    data = rb32(4) ^ key;
    header[4..8].copy_from_slice(&data.to_be_bytes());

    if &header == b"RedSpark" {
        probe_score::MAX
    } else {
        0
    }
}

/// RedSpark demuxer (`ff_redspark_demuxer`).
#[derive(Debug, Default)]
pub struct RedSparkDemuxer {
    /// `RedSparkContext.samples_count` (packet durations accumulated).
    samples_count: i32,
    /// Stream 0 duration (`count * 14`, 32-bit wrapped like the C expression).
    duration: i64,
    /// `codecpar.ch_layout.nb_channels`, cached for packet sizing.
    channels: i32,
    /// Stream 0 time base.
    time_base: AVRational,
    /// C `AVIOContext.eof_reached` state.
    eof: bool,
}

impl RedSparkDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for RedSparkDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "redspark"
    }

    fn long_name(&self) -> &'static str {
        "RedSpark"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut header = [0u8; HEADER_SIZE];
        {
            let mut tracked = EofTracked {
                io,
                eof: &mut self.eof,
            };

            // Decrypt header.
            let mut data = avio_rb32(&mut tracked);
            let mut key = data ^ 0x5265_6453;
            data ^= key;
            header[0..4].copy_from_slice(&data.to_be_bytes());
            key = rol(key, 11);

            let mut i = 4;
            while i < HEADER_SIZE {
                key = key.wrapping_add(rol(key, 3));
                data = avio_rb32(&mut tracked) ^ key;
                header[i..i + 4].copy_from_slice(&data.to_be_bytes());
                i += 4;
            }
        }

        let be32 = |off: usize| {
            u32::from_be_bytes([
                header[off],
                header[off + 1],
                header[off + 2],
                header[off + 3],
            ])
        };

        // Upstream creates the stream before validating anything.
        let st = ctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_THP;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;

        // bytestream2_seek(&gbc, 0x3c, SEEK_SET)
        st.codecpar.sample_rate = be32(0x3c) as i32;
        if st.codecpar.sample_rate <= 0 || st.codecpar.sample_rate > 96000 {
            return Err(AVERROR_INVALIDDATA);
        }

        // st->duration = bytestream2_get_be32u(&gbc) * 14;
        // The product is unsigned 32-bit arithmetic, then widened to int64_t.
        st.duration = i64::from(be32(0x40).wrapping_mul(14));
        self.duration = st.duration;

        // bytestream2_skipu(&gbc, 10); channels; loop flag.
        st.codecpar.ch_layout.nb_channels = i32::from(header[0x4e]);
        if st.codecpar.ch_layout.nb_channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let channels = st.codecpar.ch_layout.nb_channels;
        let mut coef_off = 0x54 + channels * 8;
        if header[0x4f] != 0 {
            // Loop flag
            coef_off += 16;
        }

        if coef_off + channels * (32 + 14) > HEADER_SIZE as i32 {
            return Err(AVERROR_INVALIDDATA);
        }

        // Get the ADPCM table: 32 bytes per channel, 14 skipped.
        let mut extradata = Vec::with_capacity(32 * channels as usize);
        for i in 0..channels as usize {
            let off = coef_off as usize + i * (32 + 14);
            extradata.extend_from_slice(&header[off..off + 32]);
        }
        st.codecpar.extradata = extradata;

        st.time_base = set_pts_info(1, i64::from(st.codecpar.sample_rate));
        self.channels = channels;
        self.time_base = st.time_base;
        self.samples_count = 0;

        ctx.format_name = "redspark".to_string();
        ctx.format_long_name = "RedSpark".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut tracked = EofTracked {
            io,
            eof: &mut self.eof,
        };

        if tracked.avio_eof() || i64::from(self.samples_count) == self.duration {
            return Err(AVERROR_EOF);
        }

        let size = 8 * self.channels;
        let mut pkt = match av_get_packet(&mut tracked, size) {
            Ok(pkt) if pkt.size() == size as usize => pkt,
            // `ret != size`: negative errors and short reads alike.
            _ => return Err(AVERROR_INVALIDDATA),
        };
        pkt.duration = 14;
        self.samples_count = self.samples_count.wrapping_add(pkt.duration as i32);
        pkt.stream_index = 0;
        pkt.time_base = self.time_base;
        Ok(pkt)
    }
}
