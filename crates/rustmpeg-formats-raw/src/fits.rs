//! FITS demuxer and muxer - ports of `libavformat/fitsdec.c`
//! (`ff_fits_demuxer`) and `libavformat/fitsenc.c` (`ff_fits_muxer`), plus the
//! FITS header parser from `libavcodec/fits.c` / `fits.h`, FFmpeg release/9.1.
//!
//! A FITS file is a sequence of HDUs: an 80-byte-per-line ASCII header padded
//! to 2880 bytes, followed by the data section (also 2880-padded). The first
//! HDU starts with `SIMPLE  = T`, later ones with `XTENSION= 'IMAGE   '` (or
//! another extension type). The demuxer emits one packet per image HDU:
//! the whole header (minus the first 80-byte line) followed by the padded
//! data section; the muxer writes the header for a single image and then the
//! packet payload verbatim.
//!
//! The demuxer's `framerate` option has no local equivalent; use
//! [`FitsDemuxer::with_framerate`] (default 1/1). Upstream's
//! `AVFMT_NOTIMESTAMPS` flag and the muxer's codec restrictions have no field
//! in the local traits.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, pkt_flag,
};

use crate::pcm::av_append_packet;

/// `FITS_BLOCK_SIZE`.
const FITS_BLOCK_SIZE: usize = 2880;
/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;
/// `AV_INPUT_BUFFER_PADDING_SIZE`.
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;
/// `AV_PIX_FMT_GBRP16BE` (not exported by `rustmpeg_util::pixfmt`).
const PIX_FMT_GBRP16BE: i32 = 76;
/// `AV_PIX_FMT_GBRAP16BE` (not exported by `rustmpeg_util::pixfmt`).
const PIX_FMT_GBRAP16BE: i32 = 112;

// ---------------------------------------------------------------- header

/// `FITSHeaderState`. `Pcount`/`Gcount` exist upstream but are never
/// assigned by the parser (PCOUNT/GCOUNT are handled in `Rest`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum FitsHeaderState {
    Simple,
    Xtension,
    Bitpix,
    Naxis,
    NaxisN,
    Pcount,
    Gcount,
    Rest,
}

/// `FITSHeader`.
#[derive(Debug, Clone)]
struct FitsHeader {
    state: FitsHeaderState,
    naxis_index: usize,
    bitpix: i32,
    blank: i64,
    blank_found: bool,
    naxis: i32,
    naxisn: [i32; 999],
    pcount: i32,
    gcount: i32,
    groups: bool,
    rgb: bool,
    image_extension: bool,
    bscale: f64,
    bzero: f64,
    data_min_found: bool,
    data_min: f64,
    data_max_found: bool,
    data_max: f64,
}

impl FitsHeader {
    /// `avpriv_fits_header_init`.
    fn init(state: FitsHeaderState) -> Self {
        Self {
            state,
            naxis_index: 0,
            bitpix: 0,
            blank: 0,
            blank_found: false,
            naxis: 0,
            naxisn: [0; 999],
            pcount: 0,
            gcount: 1,
            groups: false,
            rgb: false,
            image_extension: false,
            bscale: 1.0,
            bzero: 0.0,
            data_min_found: false,
            data_min: 0.0,
            data_max_found: false,
            data_max: 0.0,
        }
    }

    /// `avpriv_fits_header_parse_line`: 0 = continue, 1 = END found,
    /// negative = error.
    fn parse_line(&mut self, line: &[u8; 80]) -> i32 {
        let (keyword, value) = read_keyword_value(line);
        let check_keyword = |expected: &[u8]| -> Result<(), i32> {
            if keyword != expected {
                Err(AVERROR_INVALIDDATA)
            } else {
                Ok(())
            }
        };
        match self.state {
            FitsHeaderState::Simple => {
                if check_keyword(b"SIMPLE").is_err() {
                    return AVERROR_INVALIDDATA;
                }
                match value.first() {
                    Some(b'F') => {} // "not a standard FITS file" warning
                    Some(b'T') => {}
                    _ => return AVERROR_INVALIDDATA,
                }
                self.state = FitsHeaderState::Bitpix;
            }
            FitsHeaderState::Xtension => {
                if check_keyword(b"XTENSION").is_err() {
                    return AVERROR_INVALIDDATA;
                }
                if value == b"'IMAGE   '" {
                    self.image_extension = true;
                }
                self.state = FitsHeaderState::Bitpix;
            }
            FitsHeaderState::Bitpix => {
                if check_keyword(b"BITPIX").is_err() {
                    return AVERROR_INVALIDDATA;
                }
                match sscanf_int(&value) {
                    Some(v) => self.bitpix = v,
                    None => return AVERROR_INVALIDDATA,
                }
                match self.bitpix {
                    8 | 16 | 32 | -32 | 64 | -64 => {}
                    _ => return AVERROR_INVALIDDATA,
                }
                self.state = FitsHeaderState::Naxis;
            }
            FitsHeaderState::Naxis => {
                if check_keyword(b"NAXIS").is_err() {
                    return AVERROR_INVALIDDATA;
                }
                match sscanf_int(&value) {
                    Some(v) => self.naxis = v,
                    None => return AVERROR_INVALIDDATA,
                }
                if self.naxis != 0 {
                    self.state = FitsHeaderState::NaxisN;
                } else {
                    self.state = FitsHeaderState::Rest;
                }
            }
            FitsHeaderState::NaxisN => {
                let dim_no = match keyword.strip_prefix(b"NAXIS") {
                    Some(rest) => sscanf_int(rest),
                    None => None,
                };
                match dim_no {
                    Some(d) if d == self.naxis_index as i32 + 1 => {}
                    _ => return AVERROR_INVALIDDATA,
                }
                match sscanf_int(&value) {
                    Some(v) => {
                        if self.naxis_index >= self.naxisn.len() {
                            // C writes past naxisn[999]; refuse instead of
                            // corrupting memory.
                            return AVERROR_INVALIDDATA;
                        }
                        self.naxisn[self.naxis_index] = v;
                    }
                    None => return AVERROR_INVALIDDATA,
                }
                self.naxis_index += 1;
                if self.naxis_index == self.naxis as usize {
                    self.state = FitsHeaderState::Rest;
                }
            }
            FitsHeaderState::Pcount | FitsHeaderState::Gcount => {
                self.state = FitsHeaderState::Rest;
            }
            FitsHeaderState::Rest => {
                if keyword == b"BLANK" {
                    if let Some(t) = sscanf_i64(&value) {
                        self.blank = t;
                        self.blank_found = true;
                    }
                } else if keyword == b"BSCALE" {
                    if let Some(d) = sscanf_f64(&value) {
                        if d <= 0.0 {
                            return AVERROR_INVALIDDATA;
                        }
                        self.bscale = d;
                    }
                } else if keyword == b"BZERO" {
                    if let Some(d) = sscanf_f64(&value) {
                        self.bzero = d;
                    }
                } else if keyword == b"CTYPE3" && value.starts_with(b"'RGB") {
                    self.rgb = true;
                } else if keyword == b"DATAMAX" {
                    if let Some(d) = sscanf_f64(&value) {
                        self.data_max_found = true;
                        self.data_max = d;
                    }
                } else if keyword == b"DATAMIN" {
                    if let Some(d) = sscanf_f64(&value) {
                        self.data_min_found = true;
                        self.data_min = d;
                    }
                } else if keyword == b"END" {
                    return 1;
                } else if keyword == b"GROUPS" {
                    if let Some(c) = sscanf_char(&value) {
                        self.groups = c == b'T';
                    }
                } else if keyword == b"GCOUNT" {
                    if let Some(t) = sscanf_i64(&value) {
                        if t < 0 || t > i64::from(i32::MAX) {
                            return AVERROR_INVALIDDATA;
                        }
                        self.gcount = t as i32;
                    }
                } else if keyword == b"PCOUNT" {
                    if let Some(t) = sscanf_i64(&value) {
                        if t < 0 || t > i64::from(i32::MAX) {
                            return AVERROR_INVALIDDATA;
                        }
                        self.pcount = t as i32;
                    }
                }
            }
        }
        0
    }
}

/// `read_keyword_value` (fits.c): split an 80-byte header line.
fn read_keyword_value(ptr8: &[u8; 80]) -> (Vec<u8>, Vec<u8>) {
    let mut keyword = Vec::new();
    let mut i = 0;
    while i < 8 && ptr8[i] != b' ' {
        keyword.push(ptr8[i]);
        i += 1;
    }
    let mut value = Vec::new();
    if ptr8[8] == b'=' {
        let mut i = 10;
        while i < 80 && ptr8[i] == b' ' {
            i += 1;
        }
        if i < 80 {
            value.push(ptr8[i]);
            i += 1;
            if ptr8[i - 1] == b'\'' {
                while i < 80 && ptr8[i] != b'\'' {
                    value.push(ptr8[i]);
                    i += 1;
                }
                value.push(b'\'');
            } else if ptr8[i - 1] == b'(' {
                while i < 80 && ptr8[i] != b')' {
                    value.push(ptr8[i]);
                    i += 1;
                }
                value.push(b')');
            } else {
                while i < 80 && ptr8[i] != b' ' && ptr8[i] != b'/' {
                    value.push(ptr8[i]);
                    i += 1;
                }
            }
        }
    }
    (keyword, value)
}

fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// `sscanf(value, "%d", &v) == 1`.
fn sscanf_int(v: &[u8]) -> Option<i32> {
    let mut i = 0;
    while i < v.len() && is_space(v[i]) {
        i += 1;
    }
    let start = i;
    if i < v.len() && (v[i] == b'+' || v[i] == b'-') {
        i += 1;
    }
    let digits = i;
    while i < v.len() && v[i].is_ascii_digit() {
        i += 1;
    }
    if i == digits {
        return None;
    }
    std::str::from_utf8(&v[start..i])
        .ok()?
        .parse::<i64>()
        .ok()
        .map(|x| x as i32)
}

/// `sscanf(value, "%" SCNd64, &v) == 1`.
fn sscanf_i64(v: &[u8]) -> Option<i64> {
    let mut i = 0;
    while i < v.len() && is_space(v[i]) {
        i += 1;
    }
    let start = i;
    if i < v.len() && (v[i] == b'+' || v[i] == b'-') {
        i += 1;
    }
    let digits = i;
    while i < v.len() && v[i].is_ascii_digit() {
        i += 1;
    }
    if i == digits {
        return None;
    }
    std::str::from_utf8(&v[start..i]).ok()?.parse::<i64>().ok()
}

/// `sscanf(value, "%lf", &d) == 1` for the decimal forms FITS headers use.
fn sscanf_f64(v: &[u8]) -> Option<f64> {
    let mut i = 0;
    while i < v.len() && is_space(v[i]) {
        i += 1;
    }
    let start = i;
    // inf / infinity / nan (case insensitive).
    let rest = &v[i..];
    let lower: Vec<u8> = rest.iter().take(9).map(|c| c.to_ascii_lowercase()).collect();
    for word in [&b"infinity"[..], b"inf", b"nan"] {
        if lower.starts_with(word) {
            let text = std::str::from_utf8(&rest[..word.len()]).ok()?;
            return text.parse::<f64>().ok();
        }
    }
    if i < v.len() && (v[i] == b'+' || v[i] == b'-') {
        i += 1;
    }
    let mut saw_digit = false;
    while i < v.len() && v[i].is_ascii_digit() {
        i += 1;
        saw_digit = true;
    }
    if i < v.len() && v[i] == b'.' {
        i += 1;
        while i < v.len() && v[i].is_ascii_digit() {
            i += 1;
            saw_digit = true;
        }
    }
    if !saw_digit {
        return None;
    }
    if i < v.len() && (v[i] == b'e' || v[i] == b'E') {
        i += 1;
        if i < v.len() && (v[i] == b'+' || v[i] == b'-') {
            i += 1;
        }
        while i < v.len() && v[i].is_ascii_digit() {
            i += 1;
        }
    }
    std::str::from_utf8(&v[start..i]).ok()?.parse::<f64>().ok()
}

/// `sscanf(value, "%c", &c) == 1` (no whitespace skipping).
fn sscanf_char(v: &[u8]) -> Option<u8> {
    v.first().copied()
}

// ---------------------------------------------------------------- demuxer

/// FITS demuxer (`ff_fits_demuxer`).
#[derive(Debug, Clone)]
pub struct FitsDemuxer {
    framerate: AVRational,
    first_image: bool,
}

impl Default for FitsDemuxer {
    fn default() -> Self {
        Self {
            framerate: AVRational::new(1, 1),
            first_image: true,
        }
    }
}

impl FitsDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The upstream `framerate` option (`AV_OPT_TYPE_VIDEO_RATE`, default 1).
    #[must_use]
    pub fn with_framerate(num: i32, den: i32) -> Self {
        Self {
            framerate: AVRational::new(num, den),
            first_image: true,
        }
    }

    /// `is_image`: parse HDUs until an image one is found; returns whether it
    /// is an image and the data-section size (already 2880-padded).
    fn is_image(
        &mut self,
        io: &mut dyn AvioRead,
        header: &mut FitsHeader,
        pkt: &mut AVPacket,
        data_size: &mut u64,
    ) -> Result<bool, i32> {
        let mut image;
        let mut size: i64 = 0;
        loop {
            let r = av_append_packet(io, pkt, FITS_BLOCK_SIZE as i32)?;
            if r < FITS_BLOCK_SIZE as i32 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut ret = 0;
            let buf_end = pkt.size();
            let mut buf = buf_end - FITS_BLOCK_SIZE;
            while ret == 0 && buf < buf_end {
                let mut line = [0u8; 80];
                line.copy_from_slice(&pkt.data()[buf..buf + 80]);
                ret = header.parse_line(&line);
                buf += 80;
            }
            if ret != 0 {
                // The last parsed line's result escapes the loop.
                if ret < 0 {
                    return Err(ret);
                }
                break;
            }
        }

        image = self.first_image || header.image_extension;
        self.first_image = false;

        if header.groups {
            image = false;
            if header.naxis > 1 {
                size = 1;
            }
        } else if header.naxis != 0 {
            size = i64::from(header.naxisn[0]);
        } else {
            image = false;
        }

        for i in 1..header.naxis as usize {
            if size != 0 && (header.naxisn[i] as i64 as u64) > u64::MAX / (size as u64) {
                return Err(AVERROR_INVALIDDATA);
            }
            size = size.wrapping_mul(i64::from(header.naxisn[i]));
        }

        if (header.pcount as i64 as u64) > u64::MAX - (size as u64) {
            return Err(AVERROR_INVALIDDATA);
        }
        size = size.wrapping_add(i64::from(header.pcount));

        let t = i64::from(header.bitpix.wrapping_abs() >> 3) * i64::from(header.gcount);
        if size != 0 && t > i64::MAX / size {
            return Err(AVERROR_INVALIDDATA);
        }
        size = size.wrapping_mul(t);

        if size == 0 {
            image = false;
        } else {
            if FITS_BLOCK_SIZE as i64 - 1 > i64::MAX - size {
                return Err(AVERROR_INVALIDDATA);
            }
            size = ((size + FITS_BLOCK_SIZE as i64 - 1) / FITS_BLOCK_SIZE as i64)
                * FITS_BLOCK_SIZE as i64;
        }
        *data_size = size as u64;
        Ok(image)
    }
}

/// `avio_skip` returning the new position or a negative error, like
/// `avio_seek(pb, size, SEEK_CUR)`.
fn avio_skip_pos(io: &mut dyn AvioRead, offset: i64) -> i64 {
    match io.avio_seek(offset, 1) {
        Ok(p) => p,
        Err(e) => i64::from(e),
    }
}

/// `avpriv_set_pts_info`: reduced `num/den`, unchanged when invalid.
fn set_pts_info(ctx_tb: &mut AVRational, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        *ctx_tb = AVRational::new(n as i32, d as i32);
    }
}

impl InputFormat for FitsDemuxer {
    /// `fits_probe`: the canonical SIMPLE line (zero padded).
    fn probe(&self, data: &[u8]) -> i32 {
        const MAGIC: &[u8] = b"SIMPLE  =                    T";
        let mut ok = true;
        for (i, m) in MAGIC.iter().enumerate() {
            if data.get(i).copied().unwrap_or(0) != *m {
                ok = false;
                break;
            }
        }
        if ok {
            AVPROBE_SCORE_MAX - 1
        } else {
            0
        }
    }

    fn name(&self) -> &'static str {
        "fits"
    }

    fn long_name(&self) -> &'static str {
        "Flexible Image Transport System"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_FITS;
        set_pts_info(
            &mut st.time_base,
            self.framerate.den as u32,
            self.framerate.num as u32,
        );
        self.first_image = true;
        ctx.format_name = "fits".to_string();
        ctx.format_long_name = "Flexible Image Transport System".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = AVPacket::new(&[]);
        let mut header = FitsHeader::init(if self.first_image {
            FitsHeaderState::Simple
        } else {
            FitsHeaderState::Xtension
        });
        let size;
        loop {
            let mut data_size = 0u64;
            match self.is_image(io, &mut header, &mut pkt, &mut data_size) {
                Ok(true) => {
                    size = data_size;
                    break;
                }
                Ok(false) => {
                    let pos = avio_skip_pos(io, data_size as i64);
                    if pos < 0 {
                        return Err(pos as i32);
                    }
                    header = FitsHeader::init(FitsHeaderState::Xtension);
                    pkt = AVPacket::new(&[]);
                }
                Err(e) => return Err(e),
            }
        }

        pkt.stream_index = 0;
        pkt.flags |= pkt_flag::KEY;
        pkt.duration = 1;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        // Header is sent with the first line removed...
        // pkt->data += 80; pkt->size -= 80;
        pkt.offset += 80;

        let size = size as i64;
        let limit = i32::MAX
            .wrapping_sub(AV_INPUT_BUFFER_PADDING_SIZE as i32)
            .wrapping_sub(pkt.size() as i32);
        // C compares uint64_t size with the int limit (converted to uint64_t).
        if size as u64 > limit as i64 as u64 {
            return Err(-34); // AVERROR(ERANGE)
        }
        av_append_packet(io, &mut pkt, size as i32)?;
        Ok(pkt)
    }
}

// ---------------------------------------------------------------- muxer

/// FITS muxer (`ff_fits_muxer`).
#[derive(Debug, Clone)]
pub struct FitsMuxer {
    first_image: bool,
}

impl Default for FitsMuxer {
    fn default() -> Self {
        Self { first_image: true }
    }
}

impl FitsMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `write_keyword_value`: one 80-byte header line.
    fn write_keyword_value(
        io: &mut dyn AvioWrite,
        is_int: bool,
        keyword: &str,
        int_value: i32,
        float_value: f32,
    ) -> Result<(), i32> {
        let mut header = [b' '; 80];
        let kw = keyword.as_bytes();
        let n = kw.len().min(8);
        header[..n].copy_from_slice(&kw[..n]);
        header[8] = b'=';
        header[9] = b' ';
        let text = if is_int {
            int_value.to_string()
        } else {
            format_g(float_value)
        };
        let bytes = text.as_bytes();
        let n = bytes.len().min(70);
        header[10..10 + n].copy_from_slice(&bytes[..n]);
        io.avio_write(&header).map(|_| ())
    }

    /// `write_image_header`.
    fn write_image_header(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        use rustmpeg_util::pixfmt::*;
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        let encctx = &st.codecpar;
        let (bitpix, naxis, naxis3, bzero, rgb, datamin, datamax) = match encctx.format {
            AV_PIX_FMT_GRAY8 => (8, 2, 1, 0, false, 0.0f32, 255.0f32),
            AV_PIX_FMT_GRAY16BE => (16, 2, 1, 32768, false, 0.0, 65535.0),
            AV_PIX_FMT_GBRP => (8, 3, 3, 0, true, 0.0, 255.0),
            AV_PIX_FMT_GBRAP => (8, 3, 4, 0, true, 0.0, 255.0),
            PIX_FMT_GBRP16BE => (16, 3, 3, 32768, true, 0.0, 65535.0),
            PIX_FMT_GBRAP16BE => (16, 3, 4, 32768, true, 0.0, 65535.0),
            _ => return Err(-22), // AVERROR(EINVAL)
        };
        let pcount = 0;
        let gcount = 1;
        let mut lines_written = 0usize;

        let mut buffer = [b' '; 80];
        if self.first_image {
            buffer[..10].copy_from_slice(b"SIMPLE  = ");
            buffer[29] = b'T';
        } else {
            buffer[..20].copy_from_slice(b"XTENSION= 'IMAGE   '");
        }
        io.avio_write(&buffer)?;
        lines_written += 1;

        Self::write_keyword_value(io, true, "BITPIX", bitpix, 0.0)?;
        lines_written += 1;
        Self::write_keyword_value(io, true, "NAXIS", naxis, 0.0)?;
        lines_written += 1;
        Self::write_keyword_value(io, true, "NAXIS1", encctx.width, 0.0)?;
        lines_written += 1;
        Self::write_keyword_value(io, true, "NAXIS2", encctx.height, 0.0)?;
        lines_written += 1;
        if rgb {
            Self::write_keyword_value(io, true, "NAXIS3", naxis3, 0.0)?;
            lines_written += 1;
        }
        if !self.first_image {
            Self::write_keyword_value(io, true, "PCOUNT", pcount, 0.0)?;
            Self::write_keyword_value(io, true, "GCOUNT", gcount, 0.0)?;
            lines_written += 2;
        } else {
            self.first_image = false;
        }
        Self::write_keyword_value(io, false, "DATAMIN", 0, datamin)?;
        lines_written += 1;
        Self::write_keyword_value(io, false, "DATAMAX", 0, datamax)?;
        lines_written += 1;
        // FITS has no unsigned 16-bit integers: BZERO makes them signed.
        if bitpix == 16 {
            Self::write_keyword_value(io, true, "BZERO", bzero, 0.0)?;
            lines_written += 1;
        }
        if rgb {
            buffer = [b' '; 80];
            buffer[..20].copy_from_slice(b"CTYPE3  = 'RGB     '");
            io.avio_write(&buffer)?;
            lines_written += 1;
        }

        buffer = [b' '; 80];
        buffer[..3].copy_from_slice(b"END");
        io.avio_write(&buffer)?;
        lines_written += 1;

        let lines_left = ((lines_written + 35) / 36) * 36 - lines_written;
        let spaces = vec![b' '; 80 * lines_left];
        io.avio_write(&spaces)?;
        Ok(())
    }
}

/// C `%g` for the values the FITS muxer writes (DATAMIN/DATAMAX).
fn format_g(v: f32) -> String {
    if v == v.trunc() && v.abs() < 1e6 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

impl OutputFormat for FitsMuxer {
    fn name(&self) -> &'static str {
        "fits"
    }

    fn long_name(&self) -> &'static str {
        "Flexible Image Transport System"
    }

    fn write_header(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite) -> Result<(), i32> {
        self.first_image = true;
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        self.write_image_header(ctx, io)?;
        io.avio_write(pkt.data()).map(|_| ())
    }

    fn write_trailer(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite) -> Result<(), i32> {
        Ok(())
    }
}
