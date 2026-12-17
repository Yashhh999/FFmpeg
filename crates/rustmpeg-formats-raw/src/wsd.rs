//! Wideband Single-bit Data (WSD) demuxer - port of
//! `libavformat/wsddec.c` (`ff_wsd_demuxer`), FFmpeg release/9.1.
//!
//! Layout (big-endian fields):
//!
//! ```text
//! 0    8 bytes  ("1bit" + 4 unknown bytes)
//! 8    u8       version (major << 4 | minor)
//! 9    11 bytes unknown
//! 20   u32      text offset   \  only when version >= 0x10; older files
//! 24   u32      data offset   /  use the fixed 0x80 / 0x800
//! 28   u32      unknown
//! 32   u32      SMPTE timecode (24 bits used)
//! 36   u32      sample rate in bits/s (divided by 8 for the DSD rate)
//! 40   u32      unknown
//! 44   u8       channel count (low nibble)
//! 45   3 bytes  unknown
//! 48   u32      channel assignment bitmask
//! 52   16 bytes unknown
//! 68   u32      emphasis
//! 0x80/...      metadata: title, composer, song_writer, artist, album,
//!               genre, date, location, comment, user (fixed length strings)
//! data_offset    raw DSD payload, read in 1024-byte partial packets
//! ```
//!
//! The channel assignment maps WSD speaker bits to `AVChannel` values
//! (bit 0 disables the map and keeps the plain channel count).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket};

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;
/// `RAW_PACKET_SIZE` (rawdec.c): the `raw_packet_size` option default.
const RAW_PACKET_SIZE: i32 = 1024;

/// `AV_CH_*` speaker bits used by `wsd_to_av_channel_layoyt`.
mod ch {
    pub const FRONT_LEFT: u64 = 0x1;
    pub const FRONT_RIGHT: u64 = 0x2;
    pub const FRONT_CENTER: u64 = 0x4;
    pub const LOW_FREQUENCY: u64 = 0x8;
    pub const BACK_LEFT: u64 = 0x10;
    pub const BACK_RIGHT: u64 = 0x20;
    pub const FRONT_LEFT_OF_CENTER: u64 = 0x40;
    pub const FRONT_RIGHT_OF_CENTER: u64 = 0x80;
    pub const BACK_CENTER: u64 = 0x100;
}

/// `wsd_probe` (wsddec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb32 = |off: usize| {
        (u32::from(b(off)) << 24)
            | (u32::from(b(off + 1)) << 16)
            | (u32::from(b(off + 2)) << 8)
            | u32::from(b(off + 3))
    };
    if data.len() < 45
        || &data[..4] != b"1bit"
        || rb32(36) == 0
        || b(44) == 0
        || (b(0) >= 0x10 && (rb32(20) < 0x80 || rb32(24) < 0x80))
    {
        return 0;
    }
    AVPROBE_SCORE_MAX
}

/// `wsd_to_av_channel_layoyt`: returns 0 for reserved assignments.
fn wsd_to_av_channel_layout(bit: i32) -> u64 {
    match bit {
        2 => ch::BACK_RIGHT,
        4 => ch::BACK_CENTER,
        6 => ch::BACK_LEFT,
        24 => ch::LOW_FREQUENCY,
        26 => ch::FRONT_RIGHT,
        27 => ch::FRONT_RIGHT_OF_CENTER,
        28 => ch::FRONT_CENTER,
        29 => ch::FRONT_LEFT_OF_CENTER,
        30 => ch::FRONT_LEFT,
        // 3 (Rr-middle), 5 (Lr-middle) and reserved bits: request_sample /
        // warning only, the bit is simply dropped.
        _ => 0,
    }
}

/// `av_channel_layout_from_mask`: EINVAL (leaving `layout` untouched) for 0.
fn channel_layout_from_mask(layout: &mut ChannelLayout, mask: u64) -> Result<(), i32> {
    if mask == 0 {
        return Err(-22);
    }
    layout.mask = mask;
    layout.nb_channels = mask.count_ones() as i32;
    Ok(())
}

/// `av_dict_set` on a `Vec`-backed dictionary.
fn dict_set(dict: &mut Vec<(String, String)>, key: &str, value: &str) {
    if let Some(entry) = dict.iter_mut().find(|(k, _)| k == key) {
        entry.1 = value.to_string();
    } else {
        dict.push((key.to_string(), value.to_string()));
    }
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
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e != AVERROR_EOF => return Err(e),
            Err(_) => break,
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// C string view of a byte buffer (stops at the first NUL).
fn c_string(buf: &[u8]) -> String {
    let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..len]).into_owned()
}

/// `bcd2uint` (timecode_internal.c).
fn bcd2uint(bcd: u8) -> u32 {
    let low = u32::from(bcd & 0xf);
    let high = u32::from(bcd >> 4);
    if low > 9 || high > 9 {
        return 0;
    }
    low + 10 * high
}

/// `av_timecode_make_smpte_tc_string2(buf, rate, tcsmpte, prevent_df,
/// skip_field)` for the only arguments the WSD demuxer passes: rate 1/1,
/// prevent_df = 1, skip_field = 1.
#[must_use]
pub fn smpte_tc_string(tcsmpte: u32) -> String {
    // ff_timecode_set_smpte (timecode_internal.c)
    let hh = bcd2uint((tcsmpte & 0x3f) as u8);
    let mm = bcd2uint(((tcsmpte >> 8) & 0x7f) as u8);
    let ss = bcd2uint(((tcsmpte >> 16) & 0x7f) as u8);
    let ff = bcd2uint(((tcsmpte >> 24) & 0x3f) as u8);
    // drop = tcsmpte & (1 << 30) && !prevent_df; prevent_df is 1 here.
    let drop = false;
    // av_cmp_q(rate, 30/1) > 0 is false for 1/1, so no field handling.
    format!(
        "{hh:02}:{mm:02}:{ss:02}{}{ff:02}",
        if drop { ';' } else { ':' }
    )
}

/// `get_metadata` (wsddec.c).
fn get_metadata(
    io: &mut dyn AvioRead,
    dict: &mut Vec<(String, String)>,
    tag: &str,
    size: u32,
) -> Result<(), i32> {
    if size.wrapping_add(1) == 0 {
        return Err(-12); // AVERROR(ENOMEM)
    }
    let mut buf = vec![0u8; size as usize + 1];
    ffio_read_size(io, &mut buf[..size as usize])?;
    if buf[..size as usize].iter().all(|&b| b == b' ') {
        return Ok(());
    }
    let value = c_string(&buf[..size as usize]);
    dict_set(dict, tag, &value);
    Ok(())
}

/// WSD demuxer (`ff_wsd_demuxer`).
#[derive(Debug)]
pub struct WsdDemuxer {
    /// The `raw_packet_size` AVOption (default 1024).
    pub raw_packet_size: i32,
    /// Format metadata (the local `AVFormatContext` has no metadata dict).
    pub metadata: Vec<(String, String)>,
}

impl Default for WsdDemuxer {
    fn default() -> Self {
        Self {
            raw_packet_size: RAW_PACKET_SIZE,
            metadata: Vec::new(),
        }
    }
}

impl WsdDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for WsdDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "wsd"
    }

    fn long_name(&self) -> &'static str {
        "Wideband Single-bit Data (WSD)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 8);
        let version = avio_r8(io);
        avio_skip(io, 11);

        let (text_offset, data_offset) = if version < 0x10 {
            avio_skip(io, 8);
            (0x80u32, 0x800u32)
        } else {
            let text_offset = avio_rb32(io);
            let data_offset = avio_rb32(io);
            (text_offset, data_offset)
        };

        avio_skip(io, 4);
        let timecode = avio_rb32(io) & 0x00ff_ffff;
        dict_set(
            &mut self.metadata,
            "playback_time",
            &smpte_tc_string(timecode),
        );

        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_DSD_MSBF;
            // wsddec.c never calls avpriv_set_pts_info: the stream keeps the
            // MPEG-like default avformat_new_stream installs for inputs.
            st.time_base = rustmpeg_util::AVRational::new(1, 90000);
            st.codecpar.sample_rate = (avio_rb32(io) / 8) as i32;
            avio_skip(io, 4);
            st.codecpar.ch_layout.nb_channels = (avio_r8(io) & 0xF) as i32;
            st.codecpar.bit_rate = i64::from(st.codecpar.ch_layout.nb_channels)
                * i64::from(st.codecpar.sample_rate)
                * 8;
            if st.codecpar.ch_layout.nb_channels == 0 {
                return Err(AVERROR_INVALIDDATA);
            }

            avio_skip(io, 3);
            let channel_assign = avio_rb32(io);
            if channel_assign & 1 == 0 {
                let mut ch_mask = 0u64;
                for i in 1..32 {
                    if (channel_assign >> i) & 1 != 0 {
                        ch_mask |= wsd_to_av_channel_layout(i);
                    }
                }
                // Failure (mask 0) leaves the layout as the plain count.
                let _ = channel_layout_from_mask(&mut st.codecpar.ch_layout, ch_mask);
            }

            avio_skip(io, 16);
            if avio_rb32(io) != 0 {
                // avpriv_request_sample(s, "emphasis"): logged, not fatal.
            }
        }

        if io.avio_seek(i64::from(text_offset), 0).is_ok() {
            for (tag, size) in [
                ("title", 128u32),
                ("composer", 128),
                ("song_writer", 128),
                ("artist", 128),
                ("album", 128),
                ("genre", 32),
                ("date", 32),
                ("location", 32),
                ("comment", 512),
                ("user", 512),
            ] {
                // Errors (short metadata area) are ignored by the C caller.
                let _ = get_metadata(io, &mut self.metadata, tag, size);
            }
        }

        match io.avio_seek(i64::from(data_offset), 0) {
            Ok(pos) => {
                // C returns the int64 position from an int function: large
                // offsets (> INT_MAX) truncate to a negative error value.
                let ret = pos as i32;
                if ret < 0 {
                    return Err(ret);
                }
                ctx.format_name = "wsd".to_string();
                ctx.format_long_name = "Wideband Single-bit Data (WSD)".to_string();
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let size = self.raw_packet_size;
        if size < 0 {
            // av_new_packet() / avio_read_partial() reject negative sizes.
            return Err(-22);
        }
        let mut data = vec![0u8; size as usize];
        let pos = io.avio_tell();
        let ret = io.avio_read(&mut data)?;
        data.truncate(ret);
        if data.is_empty() {
            // At EOF the file protocol returns AVERROR_EOF; the memory IO
            // reports a short read of 0, mapped to the same error here.
            return Err(AVERROR_EOF);
        }
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(rustmpeg_util::AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
