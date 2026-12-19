//! Raw TAK demuxer - port of `libavformat/takdec.c` (`ff_tak_demuxer`),
//! FFmpeg release/9.1, including the TAK streaminfo parser from
//! `libavcodec/tak.c` (`avpriv_tak_parse_streaminfo`) and the APE tag reader
//! used at the end-of-metadata marker.
//!
//! File layout:
//!
//! ```text
//! "tBaK"
//! repeated metadata blocks: u8 type (bit 7 = last), u24le size, payload
//!   payload size covers `size`, of which the last 3 bytes are a CRC24
//!   (checksum seeded with 0x00CE_04B7) for the first `size - 3` bytes
//!   type 0 END, 1 STREAMINFO, 2 SEEKTABLE, 3 SIMPLE_WAVE_DATA,
//!   4 ENCODER, 5 PADDING, 6 MD5 (size 19), 7 LAST_FRAME (size 11)
//! audio frames
//! ```
//!
//! The STREAMINFO payload is little-endian bit packed:
//!
//! ```text
//! 6  codec          4  profile
//! 4  frame duration type
//! 35 samples
//! 3  data type      18 sample rate - 6000
//! 5  bps - 8        4  channels - 1
//! 1  has-valid-format
//!    5 valid bits, 1 has-layout, 6 channel-layout id per channel
//! ```
//!
//! The LAST_FRAME payload stores the 40-bit position and 24-bit size of the
//! last frame (LE bits); with it the demuxer switches from raw 1024-byte
//! chunks to `min(bytes-left, 1024)` packets bounded by that end offset.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_TAK, AVMEDIA_TYPE_AUDIO};
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::crc::{AvCrcId, av_crc_with};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce,
};

use crate::pcm::av_get_packet;

// TAK metadata block types (libavcodec/tak.h).
pub const TAK_METADATA_END: u32 = 0;
pub const TAK_METADATA_STREAMINFO: u32 = 1;
pub const TAK_METADATA_SEEKTABLE: u32 = 2;
pub const TAK_METADATA_SIMPLE_WAVE_DATA: u32 = 3;
pub const TAK_METADATA_ENCODER: u32 = 4;
pub const TAK_METADATA_PADDING: u32 = 5;
pub const TAK_METADATA_MD5: u32 = 6;
pub const TAK_METADATA_LAST_FRAME: u32 = 7;

// Streaminfo field widths (libavcodec/tak.h).
const TAK_ENCODER_CODEC_BITS: u32 = 6;
const TAK_ENCODER_PROFILE_BITS: u32 = 4;
const TAK_SIZE_FRAME_DURATION_BITS: u32 = 4;
const TAK_SIZE_SAMPLES_NUM_BITS: u32 = 35;
const TAK_FORMAT_DATA_TYPE_BITS: u32 = 3;
const TAK_FORMAT_SAMPLE_RATE_BITS: u32 = 18;
const TAK_FORMAT_BPS_BITS: u32 = 5;
const TAK_FORMAT_CHANNEL_BITS: u32 = 4;
const TAK_FORMAT_VALID_BITS: u32 = 5;
const TAK_FORMAT_CH_LAYOUT_BITS: u32 = 6;
const TAK_SAMPLE_RATE_MIN: u32 = 6000;
const TAK_CHANNELS_MIN: u32 = 1;
const TAK_BPS_MIN: u32 = 8;
const TAK_LAST_FRAME_POS_BITS: u32 = 40;
const TAK_LAST_FRAME_SIZE_BITS: u32 = 24;
const TAK_FRAME_DURATION_QUANT_SHIFT: i32 = 5;
const TAK_FST_250MS: usize = 3;

/// `frame_duration_type_quants` (tak.c).
const FRAME_DURATION_TYPE_QUANTS: [i32; 10] = [3, 4, 6, 8, 4096, 8192, 16384, 512, 1024, 2048];

/// `tak_channel_layouts` (tak.c): AV_CH_* masks indexed by the 6-bit id.
const TAK_CHANNEL_LAYOUTS: [u64; 19] = [
    0,
    0x1,      // FRONT_LEFT
    0x2,      // FRONT_RIGHT
    0x4,      // FRONT_CENTER
    0x8,      // LOW_FREQUENCY
    0x10,     // BACK_LEFT
    0x20,     // BACK_RIGHT
    0x40,     // FRONT_LEFT_OF_CENTER
    0x80,     // FRONT_RIGHT_OF_CENTER
    0x100,    // BACK_CENTER
    0x200,    // SIDE_LEFT
    0x400,    // SIDE_RIGHT
    0x800,    // TOP_CENTER
    0x1000,   // TOP_FRONT_LEFT
    0x2000,   // TOP_FRONT_CENTER
    0x4000,   // TOP_FRONT_RIGHT
    0x8000,   // TOP_BACK_LEFT
    0x10000,  // TOP_BACK_CENTER
    0x20000,  // TOP_BACK_RIGHT
];

/// `AV_EF_*` (libavutil/error.h / avformat.h).
pub mod error_flags {
    pub const CRCCHECK: i32 = 1 << 0;
    pub const EXPLODE: i32 = 1 << 3;
}

/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `TAKStreamInfo` (libavcodec/tak.h): stream parameters parsed from the
/// STREAMINFO metadata block.
#[derive(Debug, Default, Clone, Copy)]
pub struct TakStreamInfo {
    pub codec: u32,
    pub channels: i32,
    pub sample_rate: i32,
    pub bps: i32,
    pub frame_samples: i32,
    pub samples: u64,
    pub ch_layout: u64,
    pub data_type: u32,
}

/// Little-endian bit reader matching `GetBitContext` with
/// `BITSTREAM_READER_LE` (bits are consumed LSB-first within each byte).
#[derive(Debug)]
struct LeBits<'a> {
    buf: &'a [u8],
    bit: usize,
}

impl<'a> LeBits<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, bit: 0 }
    }

    fn get_bits(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for i in 0..n {
            let byte = self.buf.get(self.bit >> 3).copied().unwrap_or(0);
            let b = (byte >> (self.bit & 7)) & 1;
            v |= u32::from(b) << i;
            self.bit += 1;
        }
        v
    }

    fn get_bits1(&mut self) -> u32 {
        self.get_bits(1)
    }

    /// `get_bits64`: low 32 bits first, then the remaining high bits.
    fn get_bits64(&mut self, n: u32) -> u64 {
        if n <= 32 {
            u64::from(self.get_bits(n))
        } else {
            let lo = self.get_bits(32);
            let hi = self.get_bits(n - 32);
            (u64::from(hi) << 32) | u64::from(lo)
        }
    }

    fn skip_bits(&mut self, n: u32) {
        self.bit += n as usize;
    }
}

/// `tak_get_nb_samples` (tak.c).
fn tak_get_nb_samples(sample_rate: i32, frame_type: u32) -> Result<i32, i32> {
    let ty = frame_type as usize;
    let (nb_samples, max_nb_samples) = if ty <= TAK_FST_250MS {
        (
            sample_rate.wrapping_mul(FRAME_DURATION_TYPE_QUANTS[ty]) >> TAK_FRAME_DURATION_QUANT_SHIFT,
            16384,
        )
    } else if ty < FRAME_DURATION_TYPE_QUANTS.len() {
        (
            FRAME_DURATION_TYPE_QUANTS[ty],
            sample_rate.wrapping_mul(FRAME_DURATION_TYPE_QUANTS[TAK_FST_250MS])
                >> TAK_FRAME_DURATION_QUANT_SHIFT,
        )
    } else {
        return Err(AVERROR_INVALIDDATA);
    };
    if nb_samples <= 0 || nb_samples > max_nb_samples {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(nb_samples)
}

/// `tak_parse_streaminfo` (tak.c).
fn tak_parse_streaminfo(ti: &mut TakStreamInfo, buf: &[u8]) -> Result<(), i32> {
    let mut gb = LeBits::new(buf);
    ti.codec = gb.get_bits(TAK_ENCODER_CODEC_BITS);
    gb.skip_bits(TAK_ENCODER_PROFILE_BITS);

    let frame_type = gb.get_bits(TAK_SIZE_FRAME_DURATION_BITS);
    ti.samples = gb.get_bits64(TAK_SIZE_SAMPLES_NUM_BITS);

    ti.data_type = gb.get_bits(TAK_FORMAT_DATA_TYPE_BITS);
    ti.sample_rate =
        (gb.get_bits(TAK_FORMAT_SAMPLE_RATE_BITS) + TAK_SAMPLE_RATE_MIN) as i32;
    ti.bps = (gb.get_bits(TAK_FORMAT_BPS_BITS) + TAK_BPS_MIN) as i32;
    ti.channels = (gb.get_bits(TAK_FORMAT_CHANNEL_BITS) + TAK_CHANNELS_MIN) as i32;

    let mut channel_mask = 0u64;
    if gb.get_bits1() != 0 {
        gb.skip_bits(TAK_FORMAT_VALID_BITS);
        if gb.get_bits1() != 0 {
            for _ in 0..ti.channels {
                let value = gb.get_bits(TAK_FORMAT_CH_LAYOUT_BITS) as usize;
                if value < TAK_CHANNEL_LAYOUTS.len() {
                    channel_mask |= TAK_CHANNEL_LAYOUTS[value];
                }
            }
        }
    }
    ti.ch_layout = channel_mask;

    ti.frame_samples = tak_get_nb_samples(ti.sample_rate, frame_type)?;
    Ok(())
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

/// `AVIOContext` wrapper reproducing C's sticky `eof_reached` flag: it is set
/// when a read comes back short (avio_read keeps refilling until the source
/// returns 0) and cleared by a successful seek.
struct EofTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
}

impl AvioRead for EofTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read(buf);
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

/// `avio_r8`.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl24`.
fn avio_rl24(io: &mut dyn AvioRead) -> u32 {
    let b0 = avio_r8(io);
    let b1 = avio_r8(io);
    let b2 = avio_r8(io);
    b0 | (b1 << 8) | (b2 << 16)
}

/// `avio_rb24`.
fn avio_rb24(io: &mut dyn AvioRead) -> u32 {
    let b0 = avio_r8(io);
    let b1 = avio_r8(io);
    let b2 = avio_r8(io);
    (b0 << 16) | (b1 << 8) | b2
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let b0 = avio_r8(io);
    let b1 = avio_r8(io);
    let b2 = avio_r8(io);
    let b3 = avio_r8(io);
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

/// `avio_skip` returning the C result (new position or negative error).
fn avio_skip(io: &mut dyn AvioRead, offset: i64) -> i64 {
    match io.avio_seek(offset, 1) {
        Ok(pos) => pos,
        Err(e) => i64::from(e),
    }
}

/// `ffio_read_size`: exactly `size` bytes or INVALIDDATA.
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

// ---------------------------------------------------------------- APE tag
// Port of `libavformat/apetag.c` (`ff_ape_parse_tag`) as used by takdec.c.
// Text tags land in the demuxer's metadata vector (the local
// AVFormatContext has no format-level metadata dictionary).

const APE_TAG_PREAMBLE: &[u8; 8] = b"APETAGEX";
const APE_TAG_VERSION: u32 = 2000;
const APE_TAG_FOOTER_BYTES: i64 = 32;
const APE_TAG_HEADER_BYTES: i64 = 32;
const APE_TAG_FLAG_CONTAINS_HEADER: u32 = 1 << 31;
const APE_TAG_FLAG_IS_HEADER: u32 = 1 << 29;
const APE_TAG_FLAG_IS_BINARY: u32 = 1 << 1;
const APE_TAG_MAX_SIZE: u32 = 1024 * 1024 * 16;
const APE_TAG_MAX_FIELDS: u32 = 65536;
const APE_TAG_KEY_MAX: usize = 1024;

fn read_exact(io: &mut dyn AvioRead, buf: &mut [u8]) -> usize {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => filled += n,
        }
    }
    filled
}

/// `ape_tag_read_field`: returns a negative value on the same conditions as
/// upstream (-1 for a non-terminated key, INVALIDDATA for overlong fields).
fn ape_tag_read_field(io: &mut dyn AvioRead, tags: &mut Vec<(String, String)>) -> i32 {
    let size = avio_rl32(io);
    let flags = avio_rl32(io);
    let mut key = String::new();
    let mut c = 0u32;
    for _ in 0..APE_TAG_KEY_MAX - 1 {
        c = avio_r8(io);
        if !(0x20..=0x7e).contains(&c) {
            break;
        }
        key.push(c as u8 as char);
    }
    if c != 0 {
        return -1;
    }
    if size > i32::MAX as u32 - 64 {
        return AVERROR_INVALIDDATA;
    }
    if flags & APE_TAG_FLAG_IS_BINARY != 0 {
        // Binary fields (cover art) are consumed without creating streams.
        let mut left = size as usize;
        let mut tmp = [0u8; 1024];
        while left > 0 {
            let chunk = left.min(tmp.len());
            let got = read_exact(io, &mut tmp[..chunk]);
            left -= got;
            if got == 0 {
                break;
            }
        }
    } else {
        let mut value = vec![0u8; size as usize];
        let n = read_exact(io, &mut value);
        let end = value[..n].iter().position(|&b| b == 0).unwrap_or(n);
        let value = String::from_utf8_lossy(&value[..end]).into_owned();
        if let Some(entry) = tags.iter_mut().find(|(k, _)| *k == key) {
            entry.1 = value;
        } else {
            tags.push((key, value));
        }
    }
    0
}

/// `ff_ape_parse_tag`: returns the tag start offset (0 = no tag).
///
/// `pub(crate)` so the RKA demuxer can call the same literal port.
pub(crate) fn ape_parse_tag(io: &mut dyn AvioRead, tags: &mut Vec<(String, String)>) -> i64 {
    let file_size = io.avio_size();
    if file_size < APE_TAG_FOOTER_BYTES {
        return 0;
    }
    if io.avio_seek(file_size - APE_TAG_FOOTER_BYTES, 0).is_err() {
        return 0;
    }
    let mut buf = [0u8; 8];
    if read_exact(io, &mut buf) != 8 || &buf != APE_TAG_PREAMBLE {
        return 0;
    }
    let val = avio_rl32(io);
    if val > APE_TAG_VERSION {
        return 0;
    }
    let mut tag_bytes = avio_rl32(io);
    if tag_bytes.wrapping_sub(APE_TAG_FOOTER_BYTES as u32) > APE_TAG_MAX_SIZE {
        return 0;
    }
    if i64::from(tag_bytes) > file_size - APE_TAG_FOOTER_BYTES {
        return 0;
    }
    let fields = avio_rl32(io);
    if fields > APE_TAG_MAX_FIELDS {
        return 0;
    }
    let val = avio_rl32(io);
    if val & APE_TAG_FLAG_IS_HEADER != 0 {
        return 0;
    }
    if io.avio_seek(file_size - i64::from(tag_bytes), 0).is_err() {
        return 0;
    }
    if val & APE_TAG_FLAG_CONTAINS_HEADER != 0 {
        tag_bytes = tag_bytes.wrapping_add(APE_TAG_HEADER_BYTES as u32);
    }
    let tag_start = file_size - i64::from(tag_bytes);
    for _ in 0..fields {
        if ape_tag_read_field(io, tags) < 0 {
            break;
        }
    }
    tag_start
}

// ---------------------------------------------------------------- demuxer

/// Raw TAK demuxer (`ff_tak_demuxer`).
#[derive(Debug)]
pub struct TakDemuxer {
    /// The `raw_packet_size` AVOption (rawdec.c, default 1024).
    pub raw_packet_size: i32,
    /// `AVFormatContext.error_recognition` (default AV_EF_CRCCHECK).
    pub error_recognition: i32,
    /// APE tag items found at the end of the file.
    pub metadata: Vec<(String, String)>,
    /// `TAKDemuxContext.mlast_frame`.
    mlast_frame: i32,
    /// `TAKDemuxContext.data_end`.
    data_end: i64,
}

impl Default for TakDemuxer {
    fn default() -> Self {
        Self {
            raw_packet_size: 1024,
            error_recognition: error_flags::CRCCHECK,
            metadata: Vec::new(),
            mlast_frame: 0,
            data_end: 0,
        }
    }
}

impl TakDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `tak_probe`.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() >= 4 && &data[..4] == b"tBaK" {
            AVPROBE_SCORE_EXTENSION
        } else {
            0
        }
    }
}

impl InputFormat for TakDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "tak"
    }

    fn long_name(&self) -> &'static str {
        "raw TAK"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_TAK;

        self.mlast_frame = 0;

        let mut eof = false;
        let mut tracked = EofTracked {
            io,
            eof: &mut eof,
        };

        if avio_rl32(&mut tracked) != u32::from_le_bytes(*b"tBaK") {
            let _ = tracked.avio_seek(-4, 1);
            ctx.format_name = "tak".to_string();
            ctx.format_long_name = "raw TAK".to_string();
            return Ok(());
        }

        while !tracked.avio_eof() {
            let type_ = avio_r8(&mut tracked) & 0x7f;
            let size = avio_rl24(&mut tracked);

            match type_ {
                TAK_METADATA_STREAMINFO | TAK_METADATA_LAST_FRAME | TAK_METADATA_ENCODER => {
                    if type_ == TAK_METADATA_STREAMINFO && !st.codecpar.extradata.is_empty() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if size <= 3 {
                        return Err(AVERROR_INVALIDDATA);
                    }

                    let mut buffer = vec![0u8; (size - 3) as usize];
                    ffio_read_size(&mut tracked, &mut buffer)?;
                    let checksum = av_crc_with(AvCrcId::Crc24Ieee, 0x00CE_04B7, &buffer);
                    if checksum != avio_rb24(&mut tracked)
                        && self.error_recognition & error_flags::EXPLODE != 0
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }

                    if type_ == TAK_METADATA_STREAMINFO {
                        let mut ti = TakStreamInfo::default();
                        tak_parse_streaminfo(&mut ti, &buffer)?;
                        if ti.samples > 0 {
                            st.duration = ti.samples as i64;
                        }
                        st.codecpar.bits_per_coded_sample = ti.bps;
                        if ti.ch_layout != 0 {
                            st.codecpar.ch_layout = ChannelLayout::from_mask(ti.ch_layout);
                        } else {
                            st.codecpar.ch_layout = ChannelLayout {
                                mask: 0,
                                nb_channels: ti.channels,
                            };
                        }
                        st.codecpar.sample_rate = ti.sample_rate;
                        st.start_time = 0;
                        st.time_base = set_pts_info(1, ti.sample_rate);
                        st.codecpar.extradata = buffer;
                    } else if type_ == TAK_METADATA_LAST_FRAME {
                        if size != 11 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let mut gb = LeBits::new(&buffer);
                        self.mlast_frame = 1;
                        self.data_end = (gb.get_bits64(TAK_LAST_FRAME_POS_BITS)
                            + u64::from(gb.get_bits(TAK_LAST_FRAME_SIZE_BITS)))
                            as i64;
                    }
                    // ENCODER: verbose log only.
                }
                TAK_METADATA_MD5 => {
                    if size != 19 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut md5 = [0u8; 16];
                    ffio_read_size(&mut tracked, &mut md5)?;
                    let checksum = av_crc_with(AvCrcId::Crc24Ieee, 0x00CE_04B7, &md5);
                    if checksum != avio_rb24(&mut tracked)
                        && self.error_recognition & error_flags::EXPLODE != 0
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                TAK_METADATA_END => {
                    let curpos = tracked.avio_tell();
                    // pb->seekable & AVIO_SEEKABLE_NORMAL: the local IO is
                    // seekable, so parse the APE tag and restore the position.
                    let _ = ape_parse_tag(&mut tracked, &mut self.metadata);
                    let _ = tracked.avio_seek(curpos, 0);
                    self.data_end += curpos;
                    ctx.format_name = "tak".to_string();
                    ctx.format_long_name = "raw TAK".to_string();
                    return Ok(());
                }
                _ => {
                    let ret64 = avio_skip(&mut tracked, i64::from(size));
                    if ret64 < 0 {
                        return Err(ret64 as i32);
                    }
                }
            }
        }

        Err(AVERROR_EOF)
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.mlast_frame != 0 {
            let left = self.data_end - io.avio_tell();
            let size = left.min(1024);
            if size <= 0 {
                return Err(AVERROR_EOF);
            }
            let mut pkt = av_get_packet(io, size as i32)?;
            pkt.stream_index = 0;
            pkt.time_base = ctx
                .streams
                .first()
                .map_or(AVRational::new(0, 1), |st| st.time_base);
            Ok(pkt)
        } else {
            // ff_raw_read_partial_packet
            let size = self.raw_packet_size;
            if size < 0 {
                return Err(-22); // AVERROR(EINVAL)
            }
            let pos = io.avio_tell();
            let mut data = vec![0u8; size as usize];
            let ret = io.avio_read(&mut data)?;
            if ret == 0 {
                return Err(AVERROR_EOF);
            }
            data.truncate(ret);
            let mut pkt = AVPacket::new(&data);
            pkt.pos = pos;
            pkt.stream_index = 0;
            pkt.time_base = ctx
                .streams
                .first()
                .map_or(AVRational::new(0, 1), |st| st.time_base);
            Ok(pkt)
        }
    }
}
