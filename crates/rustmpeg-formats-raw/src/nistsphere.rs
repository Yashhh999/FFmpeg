//! NIST Sphere demuxer - port of `libavformat/nistspheredec.c`
//! (`ff_nistsphere_demuxer`, FFmpeg release/9.1).
//!
//! Layout: the 8-byte magic `NIST_1A\n`, one text line with the total header
//! size, then `key type value` text lines up to and including `end_head`.
//! After the header the payload is read by `ff_pcm_read_packet`.
//!
//! Known keys parsed by the demuxer: `channel_count`, `sample_byte_format`,
//! `sample_coding`, `sample_count`, `sample_n_bytes`, `sample_rate`,
//! `sample_sig_bits`. Every other `key type value` line is stored in the
//! format metadata dictionary (`self.metadata`: the local
//! `AVFormatContext` has no metadata map, like the other ports in this
//! crate).
//!
//! There is no NIST Sphere muxer in FFmpeg 9.1, so fixtures are crafted
//! from the header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    av_reduce, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational,
};

use crate::pcm::{pcm_read_packet, pcm_read_seek, PcmState};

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

/// `avio_r8` plus whether a byte was actually read (distinguishes a NUL byte
/// from EOF, which the C `eof_reached` flag cares about).
fn avio_r8_ex(io: &mut dyn AvioRead) -> (u8, bool) {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => (b[0], true),
        _ => (0, false),
    }
}

/// `ff_get_line` (libavformat/aviobuf.c): read until `\n`, `\r`, NUL or EOF,
/// storing at most `maxlen - 1` characters; a lone `\r` is pushed back.
///
/// Returns `(stored, hit_eof)`. `hit_eof` mirrors the sticky
/// `AVIOContext.eof_reached` flag the C caller polls with `avio_feof()`
/// (our `AvioRead::avio_eof` is a position test, so a read that stops exactly
/// at the end of the file must not count as EOF yet).
fn ff_get_line(io: &mut dyn AvioRead, buf: &mut [u8]) -> (usize, bool) {
    let maxlen = buf.len();
    let mut i = 0usize;
    let mut c: u8;
    let mut hit_eof = false;
    loop {
        let (byte, got) = avio_r8_ex(io);
        c = byte;
        if !got {
            hit_eof = true;
        }
        if c != 0 && i < maxlen - 1 {
            buf[i] = c;
            i += 1;
        }
        if c == b'\n' || c == b'\r' || c == 0 {
            break;
        }
    }
    if c == b'\r' {
        let (next, got) = avio_r8_ex(io);
        if !got {
            hit_eof = true;
        }
        if next != b'\n' && !io.avio_eof() {
            avio_skip(io, -1);
        }
    }
    buf[i] = 0;
    (i, hit_eof)
}

/// `memcmp(buf, prefix, prefix.len())` against a NUL-terminated C string:
/// bytes past the line's terminator read as NUL.
fn c_prefix(line: &[u8], prefix: &[u8]) -> bool {
    prefix
        .iter()
        .enumerate()
        .all(|(i, &p)| line.get(i).copied().unwrap_or(0) == p)
}

/// `av_strcasecmp` on NUL-terminated byte strings.
fn strcasecmp(a: &[u8], b: &[u8]) -> bool {
    a.eq_ignore_ascii_case(b)
}

/// `av_strncasecmp(a, b, n)` on NUL-terminated C strings.
fn strncasecmp(a: &[u8], b: &[u8], n: usize) -> bool {
    let lim = a.len().min(b.len()).min(n);
    if !a[..lim].eq_ignore_ascii_case(&b[..lim]) {
        return false;
    }
    if lim == n {
        return true;
    }
    // One string hit its NUL before n: C compares it against the other byte.
    a.len() == b.len()
}

fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// Skip one `%s`-like token: leading whitespace, then non-whitespace bytes.
fn skip_token(buf: &[u8], pos: &mut usize) {
    while *pos < buf.len() && is_space(buf[*pos]) {
        *pos += 1;
    }
    while *pos < buf.len() && !is_space(buf[*pos]) {
        *pos += 1;
    }
}

/// One `%31s`-style conversion: skip whitespace, then copy up to `max` bytes
/// of the token (the rest of the token is still consumed).
fn scan_token(buf: &[u8], pos: &mut usize, max: usize) -> Option<Vec<u8>> {
    while *pos < buf.len() && is_space(buf[*pos]) {
        *pos += 1;
    }
    let start = *pos;
    while *pos < buf.len() && !is_space(buf[*pos]) {
        *pos += 1;
    }
    if *pos == start {
        return None;
    }
    Some(buf[start..start + (max.min(*pos - start))].to_vec())
}

/// One `%d` conversion of C `sscanf`: skip whitespace, optional sign, digits.
/// glibc accumulates through `strtol` (saturating at the long range) and the
/// result is truncated to `int` on assignment.
fn scan_int(buf: &[u8], pos: &mut usize) -> Option<i32> {
    while *pos < buf.len() && is_space(buf[*pos]) {
        *pos += 1;
    }
    let mut neg = false;
    if *pos < buf.len() && (buf[*pos] == b'+' || buf[*pos] == b'-') {
        neg = buf[*pos] == b'-';
        *pos += 1;
    }
    let digits_start = *pos;
    let mut val: i64 = 0;
    while *pos < buf.len() && buf[*pos].is_ascii_digit() {
        val = val
            .saturating_mul(10)
            .saturating_add(i64::from(buf[*pos] - b'0'));
        *pos += 1;
    }
    if *pos == digits_start {
        return None;
    }
    if neg {
        val = val.saturating_neg();
    }
    Some(val as i32)
}

/// One `%lld` conversion (`SCNd64`), saturating like `strtoll`.
fn scan_i64(buf: &[u8], pos: &mut usize) -> Option<i64> {
    while *pos < buf.len() && is_space(buf[*pos]) {
        *pos += 1;
    }
    let mut neg = false;
    if *pos < buf.len() && (buf[*pos] == b'+' || buf[*pos] == b'-') {
        neg = buf[*pos] == b'-';
        *pos += 1;
    }
    let digits_start = *pos;
    let mut val: i64 = 0;
    while *pos < buf.len() && buf[*pos].is_ascii_digit() {
        val = val
            .saturating_mul(10)
            .saturating_add(i64::from(buf[*pos] - b'0'));
        *pos += 1;
    }
    if *pos == digits_start {
        return None;
    }
    if neg {
        val = val.saturating_neg();
    }
    Some(val)
}

/// `ff_get_pcm_codec_id(bps, flt, be, sflags)` (libavformat/utils.c).
fn get_pcm_codec_id(bps: i32, flt: bool, be: bool, sflags: i32) -> i32 {
    if bps <= 0 || bps > 64 {
        return AV_CODEC_ID_NONE;
    }
    if flt {
        return match bps {
            32 => {
                if be {
                    AV_CODEC_ID_PCM_F32BE
                } else {
                    AV_CODEC_ID_PCM_F32LE
                }
            }
            64 => {
                if be {
                    AV_CODEC_ID_PCM_F64BE
                } else {
                    AV_CODEC_ID_PCM_F64LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        };
    }
    let bps = (bps + 7) >> 3;
    if sflags & (1 << (bps - 1)) != 0 {
        match bps {
            1 => AV_CODEC_ID_PCM_S8,
            2 => {
                if be {
                    AV_CODEC_ID_PCM_S16BE
                } else {
                    AV_CODEC_ID_PCM_S16LE
                }
            }
            3 => {
                if be {
                    AV_CODEC_ID_PCM_S24BE
                } else {
                    AV_CODEC_ID_PCM_S24LE
                }
            }
            4 => {
                if be {
                    AV_CODEC_ID_PCM_S32BE
                } else {
                    AV_CODEC_ID_PCM_S32LE
                }
            }
            8 => {
                if be {
                    AV_CODEC_ID_PCM_S64BE
                } else {
                    AV_CODEC_ID_PCM_S64LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        }
    } else {
        match bps {
            1 => AV_CODEC_ID_PCM_U8,
            2 => {
                if be {
                    AV_CODEC_ID_PCM_U16BE
                } else {
                    AV_CODEC_ID_PCM_U16LE
                }
            }
            3 => {
                if be {
                    AV_CODEC_ID_PCM_U24BE
                } else {
                    AV_CODEC_ID_PCM_U24LE
                }
            }
            4 => {
                if be {
                    AV_CODEC_ID_PCM_U32BE
                } else {
                    AV_CODEC_ID_PCM_U32LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        }
    }
}

/// `av_dict_set(&dict, key, value, AV_DICT_APPEND)`: an existing entry is
/// updated and moved to the end (AVDictionary stores entries in an array and
/// av_dict_set re-appends the updated tag); a new key is appended.
fn dict_set_append(dict: &mut Vec<(String, String)>, key: &[u8], value: &[u8]) {
    let key = String::from_utf8_lossy(key).into_owned();
    let value = String::from_utf8_lossy(value).into_owned();
    if let Some(idx) = dict.iter().position(|(k, _)| *k == key) {
        let (_, old) = dict.remove(idx);
        dict.push((key, old + &value));
    } else {
        dict.push((key, value));
    }
}

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 1/90000 (`avformat_new_stream`) when the reduction is not a
/// valid rational. `den` is an unsigned int in the C prototype.
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, num: i32, den: i32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den as u32), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// NIST Sphere demuxer.
#[derive(Debug, Default)]
pub struct NistsphereDemuxer {
    state: PcmState,
    /// Format metadata (`AVFormatContext.metadata` upstream).
    pub metadata: Vec<(String, String)>,
}

impl NistsphereDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `av_dict_set(..., AV_DICT_APPEND)` equivalent for tests.
    #[must_use]
    pub fn metadata_get(&self, key: &str) -> Option<&str> {
        self.metadata
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

impl InputFormat for NistsphereDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        // AV_RL64(buf) == AV_RL64("NIST_1A\n") is a plain 8-byte compare.
        if c_prefix(data, b"NIST_1A\n") {
            100
        } else {
            0
        }
    }

    fn name(&self) -> &'static str {
        "nistsphere"
    }

    fn long_name(&self) -> &'static str {
        "NIST SPeech HEader REsources"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        // avformat_new_stream() installs the MPEG-like default; a failed
        // avpriv_set_pts_info() leaves it in place.
        st.time_base = AVRational::new(1, 90000);

        let mut buffer = [0u8; 256];
        let mut coding: Vec<u8> = b"pcm".to_vec();
        let mut format: Vec<u8> = b"01".to_vec();
        let mut bps: i32 = 0;
        let mut be = false;
        let mut header_size: i32 = -1;

        ff_get_line(io, &mut buffer);
        let (len, mut eof) = ff_get_line(io, &mut buffer);
        let mut pos = 0usize;
        if let Some(v) = scan_int(&buffer[..len], &mut pos) {
            header_size = v;
        }
        if header_size <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        while !eof {
            let (len, hit_eof) = ff_get_line(io, &mut buffer);
            eof |= hit_eof;
            let line = &buffer[..len];

            if io.avio_tell() >= i64::from(header_size) {
                return Err(AVERROR_INVALIDDATA);
            }

            if c_prefix(line, b"end_head") {
                if st.codecpar.bits_per_coded_sample == 0 {
                    st.codecpar.bits_per_coded_sample = bps.wrapping_shl(3);
                }

                if strcasecmp(&coding, b"pcm") {
                    if st.codecpar.codec_id == AV_CODEC_ID_NONE {
                        st.codecpar.codec_id = get_pcm_codec_id(
                            st.codecpar.bits_per_coded_sample,
                            false,
                            be,
                            0xFFFF,
                        );
                    }
                } else if strcasecmp(&coding, b"alaw") {
                    st.codecpar.codec_id = AV_CODEC_ID_PCM_ALAW;
                } else if strcasecmp(&coding, b"ulaw") || strcasecmp(&coding, b"mu-law") {
                    st.codecpar.codec_id = AV_CODEC_ID_PCM_MULAW;
                } else if strncasecmp(&coding, b"pcm,embedded-shorten", 20) {
                    st.codecpar.codec_id = AV_CODEC_ID_SHORTEN;
                    st.codecpar.extradata = vec![1];
                }
                // else avpriv_request_sample(s, "coding %s", coding)

                set_pts_info(st, 1, st.codecpar.sample_rate);

                st.codecpar.block_align = st
                    .codecpar
                    .bits_per_coded_sample
                    .wrapping_mul(st.codecpar.ch_layout.nb_channels)
                    / 8;

                let tell = io.avio_tell();
                if tell > i64::from(header_size) {
                    return Err(AVERROR_INVALIDDATA);
                }
                avio_skip(io, i64::from(header_size) - tell);

                self.state.data_offset = io.avio_tell();
                self.state.pts = 0;

                ctx.format_name = "nistsphere".to_string();
                ctx.format_long_name = "NIST SPeech HEader REsources".to_string();
                return Ok(());
            } else if c_prefix(line, b"channel_count") {
                let mut p = 0usize;
                skip_token(line, &mut p);
                skip_token(line, &mut p);
                if let Some(v) = scan_int(line, &mut p) {
                    st.codecpar.ch_layout.nb_channels = v;
                }
                if st.codecpar.ch_layout.nb_channels <= 0
                    || st.codecpar.ch_layout.nb_channels > i32::from(i16::MAX)
                {
                    return Err(AVERROR_INVALIDDATA);
                }
            } else if c_prefix(line, b"sample_byte_format") {
                let mut p = 0usize;
                skip_token(line, &mut p);
                skip_token(line, &mut p);
                if let Some(tok) = scan_token(line, &mut p, 31) {
                    format = tok;
                }
                if strcasecmp(&format, b"01") {
                    be = false;
                } else if strcasecmp(&format, b"10") {
                    be = true;
                } else if strcasecmp(&format, b"mu-law") {
                    st.codecpar.codec_id = AV_CODEC_ID_PCM_MULAW;
                } else if !strcasecmp(&format, b"1") {
                    return Err(AVERROR_PATCHWELCOME);
                }
            } else if c_prefix(line, b"sample_coding") {
                let mut p = 0usize;
                skip_token(line, &mut p);
                skip_token(line, &mut p);
                if let Some(tok) = scan_token(line, &mut p, 31) {
                    coding = tok;
                }
            } else if c_prefix(line, b"sample_count") {
                let mut p = 0usize;
                skip_token(line, &mut p);
                skip_token(line, &mut p);
                if let Some(v) = scan_i64(line, &mut p) {
                    st.duration = v;
                }
            } else if c_prefix(line, b"sample_n_bytes") {
                let mut p = 0usize;
                skip_token(line, &mut p);
                skip_token(line, &mut p);
                if let Some(v) = scan_int(line, &mut p) {
                    bps = v;
                }
                if bps > i32::from(i16::MAX) / 8 {
                    return Err(AVERROR_INVALIDDATA);
                }
            } else if c_prefix(line, b"sample_rate") {
                let mut p = 0usize;
                skip_token(line, &mut p);
                skip_token(line, &mut p);
                if let Some(v) = scan_int(line, &mut p) {
                    st.codecpar.sample_rate = v;
                }
            } else if c_prefix(line, b"sample_sig_bits") {
                let mut p = 0usize;
                skip_token(line, &mut p);
                skip_token(line, &mut p);
                if let Some(v) = scan_int(line, &mut p) {
                    st.codecpar.bits_per_coded_sample = v;
                }
                if st.codecpar.bits_per_coded_sample <= 0
                    || st.codecpar.bits_per_coded_sample > i32::from(i16::MAX)
                {
                    return Err(AVERROR_INVALIDDATA);
                }
            } else {
                let mut p = 0usize;
                let key = scan_token(line, &mut p, 31);
                skip_token(line, &mut p);
                let value = scan_token(line, &mut p, 31);
                if let (Some(key), Some(value)) = (key, value) {
                    dict_set_append(&mut self.metadata, &key, &value);
                }
                // else av_log(s, AV_LOG_ERROR, "Failed to parse '%s' as metadata\n", buffer);
            }
        }

        Err(AVERROR_EOF)
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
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
