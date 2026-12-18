//! QCP (.qcp) demuxer - port of `libavformat/qcp.c` (`ff_qcp_demuxer`),
//! FFmpeg release/9.1.
//!
//! QCP is a RIFF container for speech codecs (RFC 3625):
//!
//! ```text
//! "RIFF" u32le size "QLCM" "fmt " u32le fmt_size
//!   u8 major, u8 minor, 16-byte codec GUID, u16le codec_version,
//!   char codec_name[80], u16le bit_rate, u16le packet_size,
//!   u16le block_size, u16le sample_rate, u16le sample_size,
//!   u32le nb_rates, {u8 size, u8 mode}[nb_rates],
//!   zero padding to 8 table entries, 20 reserved bytes
//! ["vrat" u32le 8, u32le var_rate_flag, u32le size_in_packets]
//! ["data" u32le data_size, payload ...]
//! ```
//!
//! Each payload entry is a mode byte followed by the codec frame. With a
//! nonzero `packet_size` the frame is `packet_size - 1` bytes whatever the
//! mode; otherwise the rate-map-table entry for the mode gives the size and
//! unknown modes are skipped. The demuxer never sets timestamps or a time
//! base (the stream keeps the input default 1/90000).
//!
//! There is no QCP muxer in FFmpeg 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_4GV, AV_CODEC_ID_EVRC, AV_CODEC_ID_QCELP, AV_CODEC_ID_SMV, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, probe_score};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::pcm::av_get_packet;

/// `QCP_MAX_MODE`.
const QCP_MAX_MODE: usize = 4;

/// Last 15 bytes of the QCELP-13K GUID (the first byte is 0x41 or 0x42).
const GUID_QCELP_13K_PART: [u8; 15] = [
    0x6d, 0x7f, 0x5e, 0x15, 0xb1, 0xd0, 0x11, 0xba, 0x91, 0x00, 0x80, 0x5f, 0xb4, 0xb9, 0x7e,
];
/// EVRC GUID.
const GUID_EVRC: [u8; 16] = [
    0x8d, 0xd4, 0x89, 0xe6, 0x76, 0x90, 0xb5, 0x46, 0x91, 0xef, 0x73, 0x6a, 0x51, 0x00, 0xce, 0xb4,
];
/// SMV GUID.
const GUID_SMV: [u8; 16] = [
    0x75, 0x2b, 0x7c, 0x8d, 0x97, 0xa7, 0x49, 0xed, 0x98, 0x5e, 0xd5, 0x3c, 0x8c, 0xc7, 0x5f, 0x84,
];
/// 4GV GUID.
const GUID_4GV: [u8; 16] = [
    0xca, 0x29, 0xfd, 0x3c, 0x53, 0xf6, 0xf5, 0x4e, 0x90, 0xe9, 0xf4, 0x23, 0x6d, 0x59, 0x9b, 0x61,
];

/// `qcp_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| {
        u32::from(b(off))
            | (u32::from(b(off + 1)) << 8)
            | (u32::from(b(off + 2)) << 16)
            | (u32::from(b(off + 3)) << 24)
    };
    let rl64 = |off: usize| u64::from(rl32(off)) | (u64::from(rl32(off + 4)) << 32);
    if rl32(0) == u32::from_le_bytes(*b"RIFF") && rl64(8) == u64::from_le_bytes(*b"QLCMfmt ") {
        probe_score::MAX
    } else {
        0
    }
}

/// `is_qcelp_13k_guid`.
fn is_qcelp_13k_guid(guid: &[u8]) -> bool {
    (guid[0] == 0x41 || guid[0] == 0x42) && guid[1..16] == GUID_QCELP_13K_PART
}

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
    let b0 = avio_r8(io);
    let b1 = avio_r8(io);
    let b2 = avio_r8(io);
    let b3 = avio_r8(io);
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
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

/// `ffio_read_size`: fill the buffer or fail with INVALIDDATA on a short read.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => return Err(AVERROR_INVALIDDATA),
            Ok(n) => filled += n,
            Err(e) if e != AVERROR_EOF => return Err(e),
            Err(_) => return Err(AVERROR_INVALIDDATA),
        }
    }
    Ok(())
}

/// QCP demuxer (`ff_qcp_demuxer`).
#[derive(Debug)]
pub struct QcpDemuxer {
    /// `QCPContext.data_size` (uint32_t, wraps).
    data_size: u32,
    /// `QCPContext.rates_per_mode` (-1 = no size).
    rates_per_mode: [i16; QCP_MAX_MODE + 1],
    /// `AVFormatContext.packet_size` (set from the fmt chunk / vrat).
    packet_size: u32,
}

impl Default for QcpDemuxer {
    fn default() -> Self {
        Self {
            data_size: 0,
            rates_per_mode: [-1; QCP_MAX_MODE + 1],
            packet_size: 0,
        }
    }
}

impl QcpDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `avio_feof` for the local IO: true once the cursor reached the end.
    /// (C latches `eof_reached` on the first zero read; the loop outcome is
    /// identical because a read at the end returns zeros.)
    fn avio_feof(io: &mut dyn AvioRead) -> bool {
        io.avio_eof()
    }
}

impl InputFormat for QcpDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "qcp"
    }

    fn long_name(&self) -> &'static str {
        "QCP"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // AVStream is created before any validation: errors keep it.
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.ch_layout = ChannelLayout {
            mask: 0x4, // AV_CHANNEL_LAYOUT_MONO
            nb_channels: 1,
        };
        // qcp.c never calls avpriv_set_pts_info: default input time base.
        st.time_base = AVRational::new(1, 90000);

        let _ = avio_rl32(io); // "RIFF"
        avio_skip(io, 4 + 8 + 4 + 1 + 1); // filesize + "QLCMfmt " + chunk-size + versions

        let mut buf = [0u8; 16];
        ffio_read_size(io, &mut buf)?;
        st.codecpar.codec_id = if is_qcelp_13k_guid(&buf) {
            AV_CODEC_ID_QCELP
        } else if buf == GUID_EVRC {
            AV_CODEC_ID_EVRC
        } else if buf == GUID_SMV {
            AV_CODEC_ID_SMV
        } else if buf == GUID_4GV {
            AV_CODEC_ID_4GV
        } else {
            return Err(AVERROR_INVALIDDATA);
        };
        avio_skip(io, 2 + 80); // codec-version + codec-name
        st.codecpar.bit_rate = i64::from(avio_rl16(io));

        self.packet_size = avio_rl16(io);
        avio_skip(io, 2); // block-size
        st.codecpar.sample_rate = avio_rl16(io) as i32;
        avio_skip(io, 2); // sample-size

        self.rates_per_mode = [-1; QCP_MAX_MODE + 1];
        let nb_rates = avio_rl32(io).min(8);
        for _ in 0..nb_rates {
            let size = avio_r8(io) as i16;
            let mode = avio_r8(io) as usize;
            if mode > QCP_MAX_MODE {
                // av_log warning only
            } else {
                self.rates_per_mode[mode] = size;
            }
        }
        avio_skip(io, i64::from(16 - 2 * nb_rates + 20)); // empty entries + reserved

        ctx.format_name = "qcp".to_string();
        ctx.format_long_name = "QCP".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        while !Self::avio_feof(io) {
            if self.data_size != 0 {
                let mode = avio_r8(io) as usize;
                let pkt_size: i32;
                if self.packet_size != 0 {
                    pkt_size = self.packet_size as i32 - 1;
                } else if mode > QCP_MAX_MODE || {
                    pkt_size = i32::from(self.rates_per_mode[mode]);
                    pkt_size < 0
                } {
                    self.data_size = self.data_size.wrapping_sub(1);
                    continue;
                }

                let mut pkt_size = pkt_size;
                if self.data_size <= pkt_size as u32 {
                    // Data chunk is too small (warning in C).
                    pkt_size = self.data_size as i32 - 1;
                }

                let mut pkt = av_get_packet(io, pkt_size)?;
                // pkt_size != ret: "Packet size is too small." warning.
                self.data_size = self
                    .data_size
                    .wrapping_sub((pkt_size as u32).wrapping_add(1));
                pkt.stream_index = 0;
                return Ok(pkt);
            }

            if io.avio_tell() & 1 != 0 && avio_r8(io) != 0 {
                // "Padding should be 0." warning.
            }

            let tag = avio_rl32(io);
            let chunk_size = avio_rl32(io);
            match tag {
                t if t == u32::from_le_bytes(*b"vrat") => {
                    if avio_rl32(io) != 0 {
                        // var-rate-flag
                        self.packet_size = 0;
                    }
                    avio_skip(io, 4); // size-in-packets
                }
                t if t == u32::from_le_bytes(*b"data") => {
                    self.data_size = chunk_size;
                }
                _ => avio_skip(io, i64::from(chunk_size)),
            }
        }
        Err(AVERROR_EOF)
    }
}
