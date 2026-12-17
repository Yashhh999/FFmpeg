//! VQF (TwinVQ) demuxer - port of `libavformat/vqf.c` (`ff_vqf_demuxer`),
//! FFmpeg release/9.1.
//!
//! Layout:
//!
//! ```text
//! 0    "TWIN"
//! 4    version string, 8 bytes ("97012000", "00052200", ...)
//! 12   u32be header size
//! 16   chunks:  u32le tag, u32be length, payload
//!      ...
//!      "DATA" tag followed by the compressed TwinVQ bitstream
//! ```
//!
//! `COMM` carries `(channels-1)`, the per-channel bitrate in kb/s and the
//! rate flag; the remaining chunks are metadata (four-character keys,
//! converted to their generic names at the end of `read_header`).
//!
//! The packet reader is a bit-carrying splitter: each packet starts with a
//! two-byte prefix (`8 - remaining_bits`, last byte of the previous packet)
//! followed by the bytes that complete one coded frame. `pts`/`duration`
//! bookkeeping is left to `demux.c`, so packets only carry `pos`,
//! `stream_index`, `duration = 1` and the stream time base.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag};

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;
/// `AVPROBE_SCORE_EXTENSION`.
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `vqf_metadata_conv` (vqf.c): native chunk key -> generic metadata name.
pub const VQF_METADATA_CONV: [(&str, &str); 18] = [
    ("(c) ", "copyright"),
    ("ARNG", "arranger"),
    ("AUTH", "author"),
    ("BAND", "band"),
    ("CDCT", "conductor"),
    ("COMT", "comment"),
    ("FILE", "filename"),
    ("GENR", "genre"),
    ("LABL", "publisher"),
    ("MUSC", "composer"),
    ("NAME", "title"),
    ("NOTE", "note"),
    ("PROD", "producer"),
    ("PRSN", "personnel"),
    ("REMX", "remixer"),
    ("SING", "singer"),
    ("TRCK", "track"),
    ("WORD", "words"),
];

/// Byte at `off`, zero past the end (the C probe buffer is zero padded).
fn byte(data: &[u8], off: usize) -> u8 {
    data.get(off).copied().unwrap_or(0)
}

/// `AV_RL32` on the zero-padded probe buffer.
fn rl32(data: &[u8], off: usize) -> u32 {
    u32::from(byte(data, off))
        | (u32::from(byte(data, off + 1)) << 8)
        | (u32::from(byte(data, off + 2)) << 16)
        | (u32::from(byte(data, off + 3)) << 24)
}

/// `vqf_probe` (vqf.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if rl32(data, 0) != mktag(b'T', b'W', b'I', b'N') as u32 {
        return 0;
    }
    if data.len() >= 12 && &data[4..12] == b"97012000" {
        return AVPROBE_SCORE_MAX;
    }
    if data.len() >= 12 && &data[4..12] == b"00052200" {
        return AVPROBE_SCORE_MAX;
    }
    if rl32(data, 12) > (1 << 27) {
        return AVPROBE_SCORE_EXTENSION / 2;
    }
    AVPROBE_SCORE_EXTENSION
}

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
    let b0 = avio_r8(io);
    let b1 = avio_r8(io);
    let b2 = avio_r8(io);
    let b3 = avio_r8(io);
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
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

/// `ffio_read_size`: fill the buffer or fail. A short read (including EOF)
/// maps to `AVERROR_INVALIDDATA`; real IO errors are propagated.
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

/// `av_dict_set` on a `Vec`-backed dictionary: an existing key is updated in
/// place, a new one is appended.
fn dict_set(dict: &mut Vec<(String, String)>, key: &str, value: &str) {
    if let Some(entry) = dict.iter_mut().find(|(k, _)| k == key) {
        entry.1 = value.to_string();
    } else {
        dict.push((key.to_string(), value.to_string()));
    }
}

/// `av_dict_set_int` (the decimal string used by ffprobe for `size`).
fn dict_set_int(dict: &mut Vec<(String, String)>, key: &str, value: i64) {
    dict_set(dict, key, &value.to_string());
}

/// `av_strcasecmp` for ASCII.
fn strcasecmp(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .all(|(x, y)| x.eq_ignore_ascii_case(&y))
}

/// `ff_metadata_conv(&ctx->metadata, NULL, vqf_metadata_conv)`.
///
/// The C dictionary is rebuilt with `AV_DICT_MULTIKEY | AV_DICT_DEDUP`:
/// duplicate keys are allowed but identical key/value pairs are dropped.
/// AVDictionary iteration order is unspecified, so entries are compared as
/// a multiset by the tests; the vector keeps conversion order.
fn metadata_conv(dict: &mut Vec<(String, String)>) {
    let mut dst: Vec<(String, String)> = Vec::new();
    for (key, value) in std::mem::take(dict) {
        let mut key = key;
        for (native, generic) in VQF_METADATA_CONV {
            if strcasecmp(&key, native) {
                key = generic.to_string();
                break;
            }
        }
        if dst.iter().any(|(k, v)| *k == key && *v == value) {
            continue;
        }
        dst.push((key, value));
    }
    *dict = dst;
}

/// VQF demuxer (`ff_vqf_demuxer`).
#[derive(Debug)]
pub struct VqfDemuxer {
    frame_bit_len: i32,
    last_frame_bits: u8,
    remaining_bits: i32,
    /// `AVFormatContext.data_offset` captured after the header.
    data_offset: i64,
    /// `ffstream(st)->cur_dts` updated by the seek function.
    cur_dts: i64,
    /// Format metadata (the local `AVFormatContext` has no metadata dict).
    pub metadata: Vec<(String, String)>,
}

impl Default for VqfDemuxer {
    fn default() -> Self {
        Self {
            frame_bit_len: 0,
            last_frame_bits: 0,
            remaining_bits: 0,
            data_offset: 0,
            cur_dts: 0,
            metadata: Vec::new(),
        }
    }
}

impl VqfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `AVFormatContext.data_offset` captured after the header (position of
    /// the first TwinVQ bitstream byte).
    #[must_use]
    pub fn data_offset(&self) -> i64 {
        self.data_offset
    }

    /// `add_metadata` (vqf.c).
    fn add_metadata(
        &mut self,
        io: &mut dyn AvioRead,
        tag: u32,
        tag_len: u32,
        remaining: u32,
    ) -> Result<(), i32> {
        let len = tag_len.min(remaining);
        if len == u32::MAX {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut buf = vec![0u8; len as usize + 1];
        ffio_read_size(io, &mut buf[..len as usize])?;
        // av_dict_set() copies C strings: stop at the first NUL. Non-UTF-8
        // bytes go through the lossy String conversion used by the workspace
        // metadata model.
        let value = c_string(&buf);
        // AV_WL32(key, tag) keeps the four tag bytes in file order.
        let key = c_string(&tag.to_le_bytes());
        dict_set(&mut self.metadata, &key, &value);
        Ok(())
    }
}

impl InputFormat for VqfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "vqf"
    }

    fn long_name(&self) -> &'static str {
        "Nippon Telegraph and Telephone Corporation (NTT) TwinVQ"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut rate_flag: i32 = -1;
        let mut read_bitrate: i32 = 0;
        let mut comm_chunk = [0u8; 12];

        avio_skip(io, 12);
        let mut header_size = avio_rb32(io) as i32;
        if header_size < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_TWINVQ;
            st.start_time = 0;
        }

        loop {
            let chunk_tag = avio_rl32(io);
            if chunk_tag == mktag(b'D', b'A', b'T', b'A') as u32 {
                break;
            }
            let len = avio_rb32(io) as i32;
            if (len as u32) > i32::MAX as u32 / 2 || header_size < 8 {
                // "Malformed header": return -1 (AVERROR(EPERM)).
                return Err(-1);
            }
            header_size = header_size.wrapping_sub(8);
            match chunk_tag {
                t if t == mktag(b'C', b'O', b'M', b'M') as u32 => {
                    if len < 12 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    ffio_read_size(io, &mut comm_chunk)?;
                    let st = &mut ctx.streams[0];
                    let channels = rb32_slice(&comm_chunk, 0).wrapping_add(1) as i32;
                    read_bitrate = rb32_slice(&comm_chunk, 4) as i32;
                    rate_flag = rb32_slice(&comm_chunk, 8) as i32;
                    avio_skip(io, i64::from(len) - 12);
                    st.codecpar.ch_layout.nb_channels = channels;
                    if channels <= 0 || channels > 2 {
                        // "Invalid number of channels"
                        return Err(AVERROR_INVALIDDATA);
                    }
                    st.codecpar.bit_rate = i64::from(read_bitrate) * 1000;
                }
                t if t == mktag(b'D', b'S', b'I', b'Z') as u32 => {
                    // size of compressed data
                    let v = avio_rb32(io);
                    dict_set_int(&mut self.metadata, "size", i64::from(v));
                }
                t if t == mktag(b'Y', b'E', b'A', b'R') as u32
                    || t == mktag(b'E', b'N', b'C', b'D') as u32
                    || t == mktag(b'E', b'X', b'T', b'R') as u32
                    || t == mktag(b'_', b'Y', b'M', b'H') as u32
                    || t == mktag(b'_', b'N', b'T', b'T') as u32
                    || t == mktag(b'_', b'I', b'D', b'3') as u32 =>
                {
                    // recording date / compression date / reserved / ID3
                    let skip = if len < header_size { len } else { header_size };
                    avio_skip(io, i64::from(skip));
                }
                _ => {
                    self.add_metadata(io, chunk_tag, len as u32, header_size as u32)?;
                }
            }
            header_size = header_size.wrapping_sub(len);
            if !(header_size >= 0) || io.avio_eof() {
                break;
            }
        }

        let st = &mut ctx.streams[0];
        let sample_rate = match rate_flag {
            -1 => {
                // "COMM tag not found!"
                return Err(-1);
            }
            44 => 44100,
            22 => 22050,
            11 => 11025,
            other => {
                if !(8..=44).contains(&other) {
                    // "Invalid rate flag"
                    return Err(AVERROR_INVALIDDATA);
                }
                other * 1000
            }
        };
        st.codecpar.sample_rate = sample_rate;

        let channels = st.codecpar.ch_layout.nb_channels;
        if read_bitrate / channels < 8 || read_bitrate / channels > 48 {
            // "Invalid bitrate per channel"
            return Err(AVERROR_INVALIDDATA);
        }

        let size: i32 = match ((sample_rate / 1000) << 8) + read_bitrate / channels {
            x if x == (11 << 8) + 8
                || x == (8 << 8) + 8
                || x == (11 << 8) + 10
                || x == (22 << 8) + 32 =>
            {
                512
            }
            x if x == (16 << 8) + 16 || x == (22 << 8) + 20 || x == (22 << 8) + 24 => 1024,
            x if x == (44 << 8) + 40 || x == (44 << 8) + 48 => 2048,
            _ => {
                // "Mode not supported": return -1 (AVERROR(EPERM)).
                return Err(-1);
            }
        };
        self.frame_bit_len =
            (st.codecpar.bit_rate * i64::from(size) / i64::from(sample_rate)) as i32;
        // avpriv_set_pts_info(st, 64, size, sample_rate)
        let (num, den, _exact) =
            av_reduce(i64::from(size), i64::from(sample_rate), i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        } else {
            // "Ignoring invalid time base": time_base stays 0/1.
        }

        st.codecpar.extradata = comm_chunk.to_vec();
        metadata_conv(&mut self.metadata);
        self.data_offset = io.avio_tell();
        self.remaining_bits = 0;
        self.last_frame_bits = 0;
        self.cur_dts = 0;

        ctx.format_name = "vqf".to_string();
        ctx.format_long_name =
            "Nippon Telegraph and Telephone Corporation (NTT) TwinVQ".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let size = (self.frame_bit_len - self.remaining_bits + 7) >> 3;
        if size < 0 {
            // av_new_packet() rejects a negative size with AVERROR(EINVAL).
            return Err(-22);
        }
        let mut data = vec![0u8; size as usize + 2];
        let pos = io.avio_tell();
        data[0] = (8 - self.remaining_bits) as u8;
        data[1] = self.last_frame_bits;
        ffio_read_size(io, &mut data[2..])?;
        self.last_frame_bits = data[size as usize + 1];
        self.remaining_bits = (size << 3)
            .wrapping_sub(self.frame_bit_len)
            .wrapping_add(self.remaining_bits);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        pkt.duration = 1;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // vqf_read_seek: pos = av_rescale_rnd(timestamp * bit_rate, tb.num,
        // tb.den * frame_bit_len, BACKWARD ? DOWN : UP); the local trait has
        // no flags argument, so the forward (UP) rounding is used.
        let Some(st) = ctx.streams.first() else {
            return Err(-1);
        };
        let tb = st.time_base;
        let bit_rate = st.codecpar.bit_rate;
        let mut pos = rustmpeg_util::av_rescale_rnd(
            ts.wrapping_mul(bit_rate),
            i64::from(tb.num),
            i64::from(tb.den).wrapping_mul(i64::from(self.frame_bit_len)),
            rustmpeg_util::AvRounding::Up,
        );
        pos = pos.wrapping_mul(i64::from(self.frame_bit_len));
        self.cur_dts = rustmpeg_util::av_rescale(
            pos,
            i64::from(tb.den),
            bit_rate.wrapping_mul(i64::from(tb.num)),
        );
        io.avio_seek(((pos - 7) >> 3) + self.data_offset, 0)?;
        self.remaining_bits = (-7 - ((pos - 7) & 7)) as i32;
        Ok(())
    }
}

/// `AV_RB32(p)` on a byte slice.
fn rb32_slice(data: &[u8], off: usize) -> u32 {
    (u32::from(byte(data, off)) << 24)
        | (u32::from(byte(data, off + 1)) << 16)
        | (u32::from(byte(data, off + 2)) << 8)
        | u32::from(byte(data, off + 3))
}
