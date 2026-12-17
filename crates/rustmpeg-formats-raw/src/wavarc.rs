//! WavArc ("Waveform Archiver") demuxer - port of `libavformat/wavarc.c`
//! (`ff_wavarc_demuxer`, FFmpeg release/9.1).
//!
//! Container layout (all integers little-endian):
//!
//! ```text
//! u8   filename_len            (0 = invalid)
//! u8   filename[filename_len]  (skipped)
//! u8   0                       (must be zero)
//! u32  codec_tag               '0CPY'|'1DIF'|'2SLP'|'3NLP'|'4ALP'|'5ELP'
//! ---- 36-byte "data" block ----
//! [0..16)   opaque prefix; [4..8) is a u32 used as:
//!           data_end = tell_after_tag + 16 + value
//! [16..20)  'RIFF'
//! [20..24)  RIFF size (ignored by the demuxer)
//! [24..28)  'WAVE'
//! [28..32)  'fmt '
//! [32..36)  fmt chunk size (fmt_len, must be >= 12)
//! ---- fmt body (fmt_len bytes), appended to extradata after the 36 bytes:
//! [36..38)  wFormatTag
//! [38..40)  channels           <- read by the demuxer
//! [40..44)  sample rate        <- read by the demuxer
//! [44..48)  byte rate
//! [48..50)  block align
//! [50..52)  bits per sample    <- read by the decoder
//! then chunks: (u32 id, u32 size, size bytes)* until 'data', then u32 size,
//! then payload.
//! ```
//!
//! The demuxer does not parse the fmt body itself: the complete `fmt_len + 36`
//! bytes become `AVCodecParameters.extradata` and the WavArc decoder
//! (`libavcodec/wavarc.c`) interprets the format version / block size / codec
//! variant fields. This port therefore covers exactly the demuxer surface:
//! probe magic, header parse, codecpar mapping (codec id/tag, channel layout,
//! sample rate, time base), 1024-byte block packets with pos, EOF and error
//! handling.
//!
//! Upstream format flags `AVFMT_NOBINSEARCH | AVFMT_NOGENSEARCH |
//! AVFMT_NO_BYTE_SEEK | AVFMT_NOTIMESTAMPS`, extension `wa` and
//! `raw_codec_id = AV_CODEC_ID_WAVARC` have no field in the local
//! `InputFormat` trait; `read_seek` is absent upstream and the default trait
//! implementation rejects seeking with `-22`.
//!
//! Packets are raw reads (`av_get_packet`, `FFMIN(left, 1024)`), so the
//! demuxer sets no pts/dts/duration; ffprobe's timestamps for this format are
//! `N/A`. `pos` is the byte position before the read, and a short read (only
//! when the stored `data_end` points past the real end of file) marks the
//! packet `AV_PKT_FLAG_CORRUPT`, exactly like `append_packet_chunked()`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag, pkt_flag,
};

/// Read block size: `FFMIN(left, 1024)` in `wavarc_read_packet`.
const PACKET_SIZE: i64 = 1024;

/// `MKTAG('d','a','t','a')`.
const DATA_TAG: i32 = mktag(b'd', b'a', b't', b'a');
/// `MKTAG('R','I','F','F')`.
const RIFF_TAG: i32 = mktag(b'R', b'I', b'F', b'F');
/// `MKTAG('W','A','V','E')`.
const WAVE_TAG: i32 = mktag(b'W', b'A', b'V', b'E');
/// `MKTAG('f','m','t',' ')`.
const FMT_TAG: i32 = mktag(b'f', b'm', b't', b' ');

/// The six codec tags accepted by `wavarc_probe` (codec variants
/// 0CPY/1DIF/2SLP/3NLP/4ALP/5ELP).
pub const WAVARC_CODEC_TAGS: [i32; 6] = [
    mktag(b'0', b'C', b'P', b'Y'),
    mktag(b'1', b'D', b'I', b'F'),
    mktag(b'2', b'S', b'L', b'P'),
    mktag(b'3', b'N', b'L', b'P'),
    mktag(b'4', b'A', b'L', b'P'),
    mktag(b'5', b'E', b'L', b'P'),
];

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

/// `ffio_read_size`: fill `buf` completely or fail. A short read (including
/// EOF) becomes `AVERROR_INVALIDDATA`; real IO errors are propagated.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// Little-endian u32 from an in-memory buffer (`AV_RL32`).
fn rl32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// Little-endian u16 from an in-memory buffer (`AV_RL16`).
fn rl16(buf: &[u8], off: usize) -> u32 {
    u32::from(buf[off]) | (u32::from(buf[off + 1]) << 8)
}

/// `av_channel_layout_default` mask view for the channel counts with a
/// standard layout (first matching entry of `channel_layout_map`); anything
/// else is an unspecified layout with mask 0.
fn channel_layout_default(nb_channels: i32) -> ChannelLayout {
    // 1 mono 0x4, 2 stereo 0x3, 3 "2.1" 0xB, 4 "4.0" 0x107,
    // 5 "5.0" 0x37, 6 "5.1" 0x3F, 7 "6.1" 0x70F, 8 "7.1" 0x63F.
    let mask = match nb_channels {
        1 => 0x4,
        2 => 0x3,
        3 => 0xB,
        4 => 0x107,
        5 => 0x37,
        6 => 0x3F,
        7 => 0x70F,
        8 => 0x63F,
        _ => 0,
    };
    if mask != 0 {
        ChannelLayout::from_mask(mask)
    } else {
        ChannelLayout {
            mask: 0,
            nb_channels,
        }
    }
}

/// `wavarc_probe`: filename length byte, a zero separator, then one of the
/// six codec tags. Score `AVPROBE_SCORE_MAX / 3 * 2` = 66.
///
/// The C probe buffer is zero-padded, so reads past the end of `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let len = usize::from(b(0));
    if len == 0 || len + 6 >= data.len() {
        return 0;
    }
    if b(len + 1) != 0 {
        return 0;
    }
    let id = u32::from_le_bytes([b(len + 2), b(len + 3), b(len + 4), b(len + 5)]) as i32;
    if !WAVARC_CODEC_TAGS.contains(&id) {
        return 0;
    }
    100 / 3 * 2
}

/// WavArc demuxer (`ff_wavarc_demuxer`).
#[derive(Debug, Default)]
pub struct WavArcDemuxer {
    /// End of the payload range tracked by `WavArcContext.data_end`.
    data_end: i64,
    /// `AVIOContext.eof_reached` analogue (the local `AvioRead` trait is
    /// stateless): set by a failed short forward seek, cleared by a
    /// successful seek.
    eof_reached: bool,
}

impl WavArcDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `avio_skip` = `avio_seek(offset, SEEK_CUR)` plus the `AVIOContext` EOF
    /// state.
    ///
    /// The C AVIO layer satisfies short forward seeks by reading through its
    /// buffer (`SHORT_SEEK_THRESHOLD` = 32768 in aviobuf.c). When that read
    /// hits EOF the seek fails, sets `eof_reached` and leaves the buffer
    /// position untouched - the demuxer then keeps reading from where it was,
    /// and `avio_feof()` reports EOF until a later seek succeeds. Longer seeks
    /// go to the protocol, which may move past EOF. The local `AvioRead` is
    /// unbuffered, so reproduce the observable outcome with `avio_size()`
    /// (buffer assumed to start at 0, as it does for this sequential demuxer).
    fn avio_skip(&mut self, io: &mut dyn AvioRead, offset: i64) {
        const SHORT_SEEK_THRESHOLD: i64 = 32768;
        if offset == 0 {
            return;
        }
        let cur = io.avio_tell();
        let size = io.avio_size();
        if offset > 0 && size >= 0 {
            let target = cur.saturating_add(offset);
            if target > size && target <= size.saturating_add(SHORT_SEEK_THRESHOLD) {
                // avio_seek() read-forward path failed at EOF without
                // advancing; eof_reached stays set until a successful seek.
                self.eof_reached = true;
                return;
            }
        }
        if io.avio_seek(offset, 1).is_ok() {
            self.eof_reached = false;
            return;
        }
        // Non-seekable fallback: read and discard.
        let mut left = offset;
        let mut buf = [0u8; 64];
        while left > 0 {
            let n = buf.len().min(left as usize);
            match io.avio_read(&mut buf[..n]) {
                Ok(0) | Err(_) => break,
                Ok(read) => left -= read as i64,
            }
        }
        if left > 0 {
            // avio_seek()'s read-forward path sets eof_reached when it cannot
            // reach the target.
            self.eof_reached = true;
        }
    }

    /// `avio_feof`: returns the sticky EOF state of the AVIO layer (or the
    /// raw position at/after EOF). A buffered source can still have unread
    /// bytes when this is true - that is how trailing bytes after an
    /// oversized chunk size become a packet in the upstream demuxer.
    fn avio_feof(&self, io: &dyn AvioRead) -> bool {
        self.eof_reached || io.avio_eof()
    }
}

impl InputFormat for WavArcDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "wavarc"
    }

    fn long_name(&self) -> &'static str {
        "Waveform Archiver"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.data_end = 0;
        self.eof_reached = false;

        let filename_len = avio_r8(io);
        if filename_len == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.avio_skip(io, i64::from(filename_len));
        if avio_r8(io) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let id = avio_rl32(io);
        self.data_end = io.avio_tell();

        let mut data = [0u8; 36];
        ffio_read_size(io, &mut data)?;
        self.data_end += 16 + i64::from(rl32(&data, 4));
        let fmt_len = rl32(&data, 32) as i32;
        if fmt_len < 12 {
            return Err(AVERROR_INVALIDDATA);
        }

        let st = ctx.new_stream();

        // ff_alloc_extradata(fmt_len + sizeof(data)): the size is an int, so
        // oversized values are rejected exactly like upstream (EINVAL), and a
        // genuine allocation failure surfaces as ENOMEM.
        let extradata_size = i64::from(fmt_len) + data.len() as i64;
        if extradata_size >= i64::from(i32::MAX) - 64 {
            return Err(-22); // AVERROR(EINVAL)
        }
        let mut extradata = Vec::new();
        extradata
            .try_reserve_exact(extradata_size as usize)
            .map_err(|_| -12)?; // AVERROR(ENOMEM)
        extradata.resize(extradata_size as usize, 0);
        extradata[..data.len()].copy_from_slice(&data);
        ffio_read_size(io, &mut extradata[data.len()..])?;

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_WAVARC;
        st.codecpar.codec_tag = id;
        st.codecpar.extradata = extradata;

        // Skip chunks until the 'data' chunk id (or EOF).
        loop {
            let id = avio_rl32(io);
            if id != DATA_TAG as u32 {
                let size = avio_rl32(io);
                self.avio_skip(io, i64::from(size));
            }
            if id == DATA_TAG as u32 || self.avio_feof(io) {
                break;
            }
        }
        self.avio_skip(io, 4);

        let extradata = &st.codecpar.extradata;
        if rl32(extradata, 16) != RIFF_TAG as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if rl32(extradata, 24) != WAVE_TAG as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if rl32(extradata, 28) != FMT_TAG as u32 {
            return Err(AVERROR_INVALIDDATA);
        }

        let channels = rl16(extradata, 38);
        let sample_rate = rl32(extradata, 40) as i32;
        st.codecpar.ch_layout = channel_layout_default(channels as i32);
        st.codecpar.sample_rate = sample_rate;
        // avpriv_set_pts_info(st, 64, 1, sample_rate): an invalid (0) time
        // base is ignored, leaving the default 0/1.
        let (num, den, _exact) = av_reduce(1, i64::from(sample_rate as u32), i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }
        st.start_time = 0;

        ctx.format_name = "wavarc".to_string();
        ctx.format_long_name = "Waveform Archiver".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let left = self.data_end - io.avio_tell();
        let size = left.min(PACKET_SIZE);
        if size <= 0 {
            return Err(AVERROR_EOF);
        }

        // av_get_packet(): pos is recorded before the read; a short read
        // leaves the requested remainder and marks the packet corrupt.
        let pos = io.avio_tell();
        let requested = size as usize;
        let mut data = vec![0u8; requested];
        let mut got = 0usize;
        while got < requested {
            match io.avio_read(&mut data[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) => {
                    if got == 0 {
                        return Err(e);
                    }
                    break;
                }
            }
        }
        if got == 0 {
            return Err(AVERROR_EOF);
        }
        let short = got < requested;
        data.truncate(got);

        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        if short {
            pkt.flags |= pkt_flag::CORRUPT;
        }
        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
