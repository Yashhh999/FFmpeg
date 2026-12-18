//! MIDI Sample Dump Standard (SDS) demuxer - port of
//! `libavformat/sdsdec.c` (`ff_sds_demuxer`, FFmpeg release/9.1).
//!
//! Header (21 bytes):
//!
//! ```text
//! [0..4)   0xF0 0x7E 0x00 0x01 (sample dump header, probe checks this)
//! [4..6)   skipped
//! [6]      bit depth (8..=28, probe checks the range)
//! [7..10)  sample period, 3 x 7-bit bytes (0 -> 16000 Hz)
//! [10..21) skipped (the last byte is the 0xF7 end-of-exclusive that the
//!          probe looks at, offset 20)
//! ```
//!
//! Every data packet is 127 bytes: `F0 7E`, 3 skipped bytes, 120 payload
//! bytes, checksum, `F7`. The payload is expanded to little-endian u32
//! samples (2, 3 or 4 source bytes per sample depending on the bit depth)
//! and emitted as `PCM_U32LE` packets of 240/160/120 bytes.
//!
//! No SDS muxer exists in FFmpeg 9.1: fixtures are crafted from the header
//! logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, av_rescale, pkt_flag,
};

/// `AVPROBE_SCORE_EXTENSION`.
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// Bytes staged per data packet (`SDSContext.data`).
const SDS_BLOCK: usize = 120;

/// `byte2_read` / `byte3_read` / `byte4_read`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockMode {
    Byte2,
    Byte3,
    Byte4,
}

/// `SDS_3BYTE_TO_INT_DECODE`.
fn sds_3byte_to_int_decode(x: u32) -> u32 {
    (x & 0x7F) | ((x & 0x7F00) >> 1) | ((x & 0x7F_0000) >> 2)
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

/// `sds_probe`: sample dump header, end-of-exclusive at offset 20 and a
/// plausible bit depth.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb32 =
        u32::from(b(0)) << 24 | u32::from(b(1)) << 16 | u32::from(b(2)) << 8 | u32::from(b(3));
    if rb32 == 0xF07E_0001 && b(20) == 0xF7 && (8..=28).contains(&b(6)) {
        AVPROBE_SCORE_EXTENSION
    } else {
        0
    }
}

/// MIDI Sample Dump Standard demuxer (`ff_sds_demuxer`).
#[derive(Debug)]
pub struct SdsDemuxer {
    /// `SDSContext.data`: persistent 120-byte staging buffer (stale bytes are
    /// observable when a packet payload is truncated).
    data: [u8; SDS_BLOCK],
    bit_depth: i32,
    size: i32,
    mode: BlockMode,
    /// `AVIOContext.eof_reached` analogue: set once a read hit EOF and only
    /// cleared by a successful seek, like `avio_seek()`.
    eof_reached: bool,
}

impl Default for SdsDemuxer {
    fn default() -> Self {
        Self {
            data: [0u8; SDS_BLOCK],
            bit_depth: 0,
            size: 0,
            mode: BlockMode::Byte2,
            eof_reached: false,
        }
    }
}

impl SdsDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `avio_r8`: returns 0 at EOF/error and latches `eof_reached`.
    fn read_u8(&mut self, io: &mut dyn AvioRead) -> u32 {
        let mut b = [0u8; 1];
        match io.avio_read(&mut b) {
            Ok(1) => u32::from(b[0]),
            _ => {
                self.eof_reached = true;
                0
            }
        }
    }

    /// `avio_rb16`.
    fn read_rb16(&mut self, io: &mut dyn AvioRead) -> u32 {
        let hi = self.read_u8(io);
        let lo = self.read_u8(io);
        (hi << 8) | lo
    }

    /// `avio_skip`: `avio_seek()` clears `eof_reached` on success.
    fn skip(&mut self, io: &mut dyn AvioRead, offset: i64) {
        if io.avio_seek(offset, 1).is_ok() {
            self.eof_reached = false;
            return;
        }
        let mut left = offset;
        while left > 0 && !self.eof_reached {
            let _ = self.read_u8(io);
            left -= 1;
        }
    }

    /// `avio_read(pb, s->data, 120)` with AVIO's EOF semantics: a read that
    /// delivers nothing at EOF returns `AVERROR_EOF`, a short read returns
    /// the byte count.
    fn read_payload(&mut self, io: &mut dyn AvioRead) -> i32 {
        let mut got = 0usize;
        while got < SDS_BLOCK {
            match io.avio_read(&mut self.data[got..]) {
                Ok(0) => {
                    self.eof_reached = true;
                    break;
                }
                Ok(n) => got += n,
                Err(e) => {
                    self.eof_reached = true;
                    // avio_read() returns the error only when nothing was
                    // read; otherwise it returns the partial byte count.
                    return if got == 0 { e } else { got as i32 };
                }
            }
        }
        if got == 0 { AVERROR_EOF } else { got as i32 }
    }

    /// Expand the staged 120 bytes into the packet payload.
    fn decode_block(&self, dst: &mut [u8]) {
        let src = &self.data;
        match self.mode {
            BlockMode::Byte2 => {
                for i in (0..SDS_BLOCK).step_by(2) {
                    // C unsigned arithmetic wraps.
                    let sample = u32::from(src[i])
                        .wrapping_shl(25)
                        .wrapping_add(u32::from(src[i + 1]).wrapping_shl(18));
                    dst[(i / 2) * 4..(i / 2) * 4 + 4].copy_from_slice(&sample.to_ne_bytes());
                }
            }
            BlockMode::Byte3 => {
                for i in (0..SDS_BLOCK).step_by(3) {
                    let sample = u32::from(src[i]).wrapping_shl(25)
                        | u32::from(src[i + 1]).wrapping_shl(18)
                        | u32::from(src[i + 2]).wrapping_shl(11);
                    dst[(i / 3) * 4..(i / 3) * 4 + 4].copy_from_slice(&sample.to_ne_bytes());
                }
            }
            BlockMode::Byte4 => {
                for i in (0..SDS_BLOCK).step_by(4) {
                    let sample = u32::from(src[i]).wrapping_shl(25)
                        | u32::from(src[i + 1]).wrapping_shl(18)
                        | u32::from(src[i + 2]).wrapping_shl(11)
                        | u32::from(src[i + 3]).wrapping_shl(4);
                    dst[(i / 4) * 4..(i / 4) * 4 + 4].copy_from_slice(&sample.to_ne_bytes());
                }
            }
        }
    }
}

impl InputFormat for SdsDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "sds"
    }

    fn long_name(&self) -> &'static str {
        "MIDI Sample Dump Standard"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();

        // avio_skip(pb, 4); avio_skip(pb, 2);
        let _ = io.avio_seek(6, 0);

        let mut one = [0u8; 1];
        self.bit_depth = match io.avio_read(&mut one) {
            Ok(1) => i32::from(one[0]),
            _ => 0,
        };
        if !(8..=28).contains(&self.bit_depth) {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.bit_depth < 14 {
            self.mode = BlockMode::Byte2;
            self.size = 60 * 4;
        } else if self.bit_depth < 21 {
            self.mode = BlockMode::Byte3;
            self.size = 40 * 4;
        } else {
            self.mode = BlockMode::Byte4;
            self.size = 30 * 4;
        }
        st.codecpar.codec_id = AV_CODEC_ID_PCM_U32LE;

        let mut period_bytes = [0u8; 3];
        if io.avio_read(&mut period_bytes).unwrap_or(0) != 3 {
            // avio_rl24() returns 0 at EOF.
            period_bytes = [0; 3];
        }
        let sample_period = sds_3byte_to_int_decode(
            u32::from(period_bytes[0])
                | (u32::from(period_bytes[1]) << 8)
                | (u32::from(period_bytes[2]) << 16),
        );
        // avio_skip(pb, 11);
        self.skip(io, 11);

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.ch_layout.nb_channels = 1;
        st.codecpar.sample_rate = if sample_period != 0 {
            (1_000_000_000 / sample_period) as i32
        } else {
            16000
        };
        st.duration = av_rescale((io.avio_size() - 21) / 127, i64::from(self.size), 4);
        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        ctx.format_name = "sds".to_string();
        ctx.format_long_name = "MIDI Sample Dump Standard".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // avio_feof(): on an immutable input, clearing and refilling keeps
        // the flag set, so a latched EOF is a plain EOF return.
        if self.eof_reached {
            return Err(AVERROR_EOF);
        }

        let pos = io.avio_tell();
        if self.read_rb16(io) != 0xF07E {
            return Err(AVERROR_INVALIDDATA);
        }
        self.skip(io, 3);

        let ret = self.read_payload(io);

        let mut payload = vec![0u8; self.size as usize];
        self.decode_block(&mut payload);

        self.skip(io, 1); // checksum
        if self.read_u8(io) != 0xF7 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut pkt = AVPacket::new(&payload);
        pkt.flags &= !pkt_flag::CORRUPT;
        pkt.stream_index = 0;
        pkt.pos = pos;
        if ret < 0 {
            return Err(ret);
        }
        Ok(pkt)
    }
}
