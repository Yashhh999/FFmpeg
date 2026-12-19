//! MJPEG/LJPEG encoder common parts - literal port of
//! `libavcodec/mjpegenc_common.c`.
//!
//! The gain-map helpers that file calls are included here as well:
//! `libavcodec/gain_map.c` (`check_xmp` / `to_xmp`) and the serialization
//! half of `libavutil/gain_map.c` (`validate`, `to/from_iso21496`,
//! `channels_identical`), because `rustmpeg-util` does not provide
//! `AVGainMapParams` yet.
//!
//! Interface notes (the C code patches the output buffer through raw
//! pointers, which the safe `PutBitContext` cannot do):
//! * length fields that C back-patches are computed up front here - the
//!   emitted bytes are identical;
//! * `ff_mjpeg_escape_FF` takes the writer by value and returns the escaped
//!   one (callers in C mutate `pb` in place).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::manual_range_contains,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use rustmpeg_bitstream::writer::ff_put_string;
use rustmpeg_bitstream::PutBitContext;

use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get;
use rustmpeg_util::pixfmt::*;

/// AV_PIX_FMT_BGR0 (not exported by rustmpeg-util yet; value from pixdesc).
const AV_PIX_FMT_BGR0: i32 = 121;
use rustmpeg_util::rational::{av_cmp_q, AVRational};

use crate::jpegtables::{
    FF_MJPEG_BITS_AC_CHROMINANCE, FF_MJPEG_BITS_AC_LUMINANCE, FF_MJPEG_BITS_DC_CHROMINANCE,
    FF_MJPEG_BITS_DC_LUMINANCE, FF_MJPEG_VAL_AC_CHROMINANCE, FF_MJPEG_VAL_AC_LUMINANCE,
    FF_MJPEG_VAL_DC,
};

// JPEG markers (mjpeg.h).
pub const SOI: u8 = 0xd8;
pub const SOF0: u8 = 0xc0;
pub const SOF3: u8 = 0xc3;
pub const DHT: u8 = 0xc4;
pub const DQT: u8 = 0xdb;
pub const DRI: u8 = 0xdd;
pub const SOS: u8 = 0xda;
pub const EOI: u8 = 0xd9;
pub const APP0: u8 = 0xe0;
pub const APP1: u8 = 0xe1;
pub const APP2: u8 = 0xe2;
pub const COM: u8 = 0xfe;

pub const AV_CODEC_ID_MJPEG: i32 = 7;
pub const AV_CODEC_ID_LJPEG: i32 = 8;
pub const AV_CODEC_ID_AMV: i32 = 109;

pub const AVCOL_RANGE_MPEG: i32 = 1;
pub const AVCOL_RANGE_JPEG: i32 = 2;
pub const FF_COMPLIANCE_UNOFFICIAL: i32 = -1;

const LIBAVCODEC_IDENT: &str = "Lavc63.24.100";

/// `HUFFMAN_TABLE_DEFAULT` / `HUFFMAN_TABLE_OPTIMAL`.
pub const HUFFMAN_TABLE_DEFAULT: i32 = 0;
pub const HUFFMAN_TABLE_OPTIMAL: i32 = 1;

// ---------------------------------------------------------------------------
// Gain map parameters (libavutil/gain_map.h)
// ---------------------------------------------------------------------------

pub const AV_ISO21496_VERSION: i32 = 0;
pub const AV_ISO21496_IDENTIFIER: &str = "urn:iso:std:iso:ts:21496:-1";
pub const AV_GAIN_MAP_MAX_PAYLOAD_SIZE: usize = 141;

pub const FF_GAIN_MAP_VERSION: i32 = 0;
pub const FF_GAIN_MAP_XMP_IDENT: &str = "http://ns.adobe.com/xap/1.0/";
pub const FF_GAIN_MAP_XMP_NAMESPACE: &str = "http://ns.adobe.com/hdr-gain-map/1.0/";
pub const FF_GAIN_MAP_XMP_MAX_LEN: usize = 1024;

/// `AVGainMapChannel`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GainMapChannel {
    pub gain_map_min: AVRational,
    pub gain_map_max: AVRational,
    pub gamma: AVRational,
    pub base_offset: AVRational,
    pub alternate_offset: AVRational,
}

/// `AVGainMapParams`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GainMapParams {
    pub version: i32,
    pub use_base_color_space: i32,
    pub base_hdr_headroom: AVRational,
    pub alternate_hdr_headroom: AVRational,
    pub channels: [GainMapChannel; 3],
    pub nb_channels: i32,
}

impl GainMapParams {
    /// `gain_map_params_default` / `av_gain_map_params_alloc` defaults.
    #[must_use]
    pub fn new_default() -> Self {
        let ch = GainMapChannel {
            gain_map_min: AVRational::new(0, 1),
            gain_map_max: AVRational::new(0, 1),
            gamma: AVRational::new(1, 1),
            base_offset: AVRational::new(1, 64),
            alternate_offset: AVRational::new(1, 64),
        };
        Self {
            version: 0,
            use_base_color_space: 0,
            base_hdr_headroom: AVRational::new(0, 1),
            alternate_hdr_headroom: AVRational::new(0, 1),
            channels: [ch; 3],
            nb_channels: 1,
        }
    }

    fn unsigned(q: AVRational) -> bool {
        q.num >= 0 && q.den > 0
    }

    fn signed(q: AVRational) -> bool {
        q.den > 0
    }

    /// `av_gain_map_params_validate`.
    pub fn validate(&self) -> i32 {
        if !(0 <= self.version && self.version <= AV_ISO21496_VERSION) {
            return AVERROR_INVALIDDATA;
        }
        if self.nb_channels != 1 && self.nb_channels != 3 {
            return AVERROR_INVALIDDATA;
        }
        if !Self::unsigned(self.base_hdr_headroom) || !Self::unsigned(self.alternate_hdr_headroom) {
            return AVERROR_INVALIDDATA;
        }
        for c in 0..self.nb_channels.max(0) as usize {
            let Some(ch) = self.channels.get(c) else {
                return AVERROR_INVALIDDATA;
            };
            if !Self::signed(ch.gain_map_min)
                || !Self::signed(ch.gain_map_max)
                || !Self::unsigned(ch.gamma)
                || ch.gamma.num == 0
                || !Self::unsigned(ch.base_offset)
                || !Self::unsigned(ch.alternate_offset)
                || av_cmp_q(ch.gain_map_min, ch.gain_map_max) > 0
            {
                return AVERROR_INVALIDDATA;
            }
        }
        0
    }

    /// `av_gain_map_channels_identical`.
    #[must_use]
    pub fn channels_identical(&self) -> bool {
        self.channels[0] == self.channels[1] && self.channels[0] == self.channels[2]
    }

    /// `av_gain_map_params_to_iso21496` into a fixed payload buffer.
    pub fn to_iso21496(&self, buf: &mut [u8]) -> i32 {
        if self.validate() < 0 {
            return AVERROR_INVALIDDATA;
        }
        let channels = if self.channels_identical() { 1 } else { self.nb_channels };
        let mut flags = 0u8;
        if channels == 3 {
            flags |= 1 << 7;
        }
        if self.use_base_color_space != 0 {
            flags |= 1 << 6;
        }
        let mut pb = ByteWriter::new(buf);
        pb.put_be16(self.version as u16); // minimum_version
        pb.put_be16(self.version as u16); // writer_version
        pb.put_byte(flags);
        pb.put_q(self.base_hdr_headroom);
        pb.put_q(self.alternate_hdr_headroom);
        for c in 0..channels.max(0) as usize {
            let Some(ch) = self.channels.get(c) else { break };
            pb.put_q(ch.gain_map_min);
            pb.put_q(ch.gain_map_max);
            pb.put_q(ch.gamma);
            pb.put_q(ch.base_offset);
            pb.put_q(ch.alternate_offset);
        }
        pb.pos as i32
    }

    /// `av_gain_map_params_from_iso21496`.
    pub fn from_iso21496(data: &[u8]) -> Result<Self, i32> {
        if data.len() < 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = ByteReader::new(data);
        let minimum_version = gb.get_be16();
        let writer_version = gb.get_be16();
        if i32::from(minimum_version) > AV_ISO21496_VERSION
            || writer_version < minimum_version
        {
            return Err(-(0x5041_5745)); // AVERROR_PATCHWELCOME
        }
        let flags = gb.get_u8();
        if writer_version == 0 && flags & 0x3f != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut p = Self {
            version: AV_ISO21496_VERSION,
            nb_channels: if flags & (1 << 7) != 0 { 3 } else { 1 },
            use_base_color_space: i32::from(flags & (1 << 6) != 0),
            ..Self::default()
        };
        let channels = p.nb_channels as usize;
        let payload = 4 * 4 + channels * 10 * 4;
        if gb.bytes_left() < payload {
            return Err(AVERROR_INVALIDDATA);
        }
        p.base_hdr_headroom = gb.get_uq()?;
        p.alternate_hdr_headroom = gb.get_uq()?;
        for c in 0..channels {
            let ch = GainMapChannel {
                gain_map_min: gb.get_sq()?,
                gain_map_max: gb.get_sq()?,
                gamma: gb.get_uq()?,
                base_offset: gb.get_sq()?,
                alternate_offset: gb.get_sq()?,
            };
            p.channels[c] = ch;
        }
        for c in channels..3 {
            p.channels[c] = p.channels[0];
        }
        p.validate();
        Ok(p)
    }
}

/// `ff_gain_map_params_check_xmp`.
#[must_use]
pub fn ff_gain_map_params_check_xmp(p: &GainMapParams) -> bool {
    if p.validate() < 0 {
        return false;
    }
    if p.version > FF_GAIN_MAP_VERSION {
        return false;
    }
    (p.nb_channels == 1 || p.channels_identical())
        && p.use_base_color_space != 0
        && av_cmp_q(p.alternate_hdr_headroom, p.base_hdr_headroom) != 0
}

/// `ff_gain_map_params_to_xmp`.
pub fn ff_gain_map_params_to_xmp(p: &GainMapParams, buf: &mut String) -> i32 {
    if !ff_gain_map_params_check_xmp(p) {
        return -(0x5041_5745); // AVERROR(ENOTSUP)-ish; C uses ENOTSUP
    }
    let ch = &p.channels[0];
    let mut offset_sdr = ch.base_offset;
    let mut offset_hdr = ch.alternate_offset;
    let mut hdr_cap_min = p.base_hdr_headroom;
    let mut hdr_cap_max = p.alternate_hdr_headroom;

    let base_is_hdr = av_cmp_q(p.base_hdr_headroom, p.alternate_hdr_headroom) > 0;
    if base_is_hdr {
        std::mem::swap(&mut offset_sdr, &mut offset_hdr);
        std::mem::swap(&mut hdr_cap_min, &mut hdr_cap_max);
    }

    let xmp = format!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"XMP Core 5.5.0\">\n\
         \x20 <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
         \x20   <rdf:Description rdf:about=\"\"\n\
         \x20    xmlns:hdrgm=\"http://ns.adobe.com/hdr-gain-map/1.0/\"\n\
         \x20    hdrgm:Version=\"1.0\"\n\
         \x20    hdrgm:GainMapMin=\"{}\"\n\
         \x20    hdrgm:GainMapMax=\"{}\"\n\
         \x20    hdrgm:Gamma=\"{}\"\n\
         \x20    hdrgm:OffsetSDR=\"{}\"\n\
         \x20    hdrgm:OffsetHDR=\"{}\"\n\
         \x20    hdrgm:HDRCapacityMin=\"{}\"\n\
         \x20    hdrgm:HDRCapacityMax=\"{}\"\n\
         \x20    hdrgm:BaseRenditionIsHDR=\"{}\"/>\n\
         \x20 </rdf:RDF>\n\
         </x:xmpmeta>",
        format_g(ch.gain_map_min.q2d()),
        format_g(ch.gain_map_max.q2d()),
        format_g(ch.gamma.q2d()),
        format_g(offset_sdr.q2d()),
        format_g(offset_hdr.q2d()),
        format_g(hdr_cap_min.q2d()),
        format_g(hdr_cap_max.q2d()),
        if base_is_hdr { "True" } else { "False" }
    );
    buf.push_str(&xmp);
    if xmp.len() >= FF_GAIN_MAP_XMP_MAX_LEN {
        return AVERROR_INVALIDDATA;
    }
    xmp.len() as i32
}

/// C `printf("%g")` with the default precision 6, used by the XMP writer.
fn format_g(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    const P: i32 = 6;
    let sci = format!("{v:e}");
    let x: i32 = sci.split('e').nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let s = if x < -4 || x >= P {
        format!("{:.*e}", (P - 1) as usize, v)
    } else {
        format!("{:.*}", (P - 1 - x).max(0) as usize, v)
    };
    // Rust's `{:e}` writes `1.5e3`; C writes `1.5e+03`.
    if let Some(epos) = s.find('e') {
        let (mant, exp) = s.split_at(epos);
        let exp_val: i32 = exp[1..].parse().unwrap_or(0);
        let mant = trim_g(mant);
        format!("{mant}e{}{:02}", if exp_val < 0 { '-' } else { '+' }, exp_val.abs())
    } else {
        trim_g(&s)
    }
}

fn trim_g(s: &str) -> String {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s.to_string()
    }
}

struct ByteWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl ByteWriter<'_> {
    fn new(buf: &mut [u8]) -> ByteWriter<'_> {
        ByteWriter { buf, pos: 0 }
    }
    fn put_byte(&mut self, v: u8) {
        if let Some(slot) = self.buf.get_mut(self.pos) {
            *slot = v;
        }
        self.pos += 1;
    }
    fn put_be16(&mut self, v: u16) {
        self.put_byte((v >> 8) as u8);
        self.put_byte(v as u8);
    }
    fn put_be32(&mut self, v: u32) {
        self.put_byte((v >> 24) as u8);
        self.put_byte((v >> 16) as u8);
        self.put_byte((v >> 8) as u8);
        self.put_byte(v as u8);
    }
    fn put_q(&mut self, q: AVRational) {
        self.put_be32(q.num as u32);
        self.put_be32(q.den as u32);
    }
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn bytes_left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn get_u8(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn get_be16(&mut self) -> u16 {
        let hi = self.get_u8();
        let lo = self.get_u8();
        (u16::from(hi) << 8) | u16::from(lo)
    }
    fn get_be32(&mut self) -> u32 {
        let a = self.get_be16();
        let b = self.get_be16();
        (u32::from(a) << 16) | u32::from(b)
    }
    fn make_q(num: i64, den: u32) -> Result<AVRational, i32> {
        if den == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let (n, d, _exact) = rustmpeg_util::av_reduce(num, i64::from(den), i64::from(i32::MAX));
        Ok(AVRational::new(n, d))
    }
    fn get_sq(&mut self) -> Result<AVRational, i32> {
        let num = self.get_be32() as i32;
        let den = self.get_be32();
        Self::make_q(i64::from(num), den)
    }
    fn get_uq(&mut self) -> Result<AVRational, i32> {
        let num = self.get_be32();
        let den = self.get_be32();
        Self::make_q(i64::from(num), den)
    }
}

// ---------------------------------------------------------------------------
// MJpegContext (mjpegenc.h)
// ---------------------------------------------------------------------------

/// `struct MJpegContext` (only the fields the common code reads).
#[derive(Clone)]
pub struct MJpegContext {
    pub huffman: i32,
    pub force_duplicated_matrix: i32,
    pub xmp_gain_map: i32,
    pub xmp_warned: i32,
    pub bits_dc_luminance: [u8; 17],
    pub val_dc_luminance: [u8; 12],
    pub bits_dc_chrominance: [u8; 17],
    pub val_dc_chrominance: [u8; 12],
    pub bits_ac_luminance: [u8; 17],
    pub val_ac_luminance: [u8; 256],
    pub bits_ac_chrominance: [u8; 17],
    pub val_ac_chrominance: [u8; 256],
}

impl Default for MJpegContext {
    fn default() -> Self {
        let mut val_ac_luminance = [0u8; 256];
        val_ac_luminance[..FF_MJPEG_VAL_AC_LUMINANCE.len()]
            .copy_from_slice(&FF_MJPEG_VAL_AC_LUMINANCE);
        let mut val_ac_chrominance = [0u8; 256];
        val_ac_chrominance[..FF_MJPEG_VAL_AC_CHROMINANCE.len()]
            .copy_from_slice(&FF_MJPEG_VAL_AC_CHROMINANCE);
        Self {
            huffman: HUFFMAN_TABLE_DEFAULT,
            force_duplicated_matrix: 0,
            xmp_gain_map: 0,
            xmp_warned: 0,
            bits_dc_luminance: FF_MJPEG_BITS_DC_LUMINANCE,
            val_dc_luminance: FF_MJPEG_VAL_DC,
            bits_dc_chrominance: FF_MJPEG_BITS_DC_CHROMINANCE,
            val_dc_chrominance: FF_MJPEG_VAL_DC,
            bits_ac_luminance: FF_MJPEG_BITS_AC_LUMINANCE,
            val_ac_luminance,
            bits_ac_chrominance: FF_MJPEG_BITS_AC_CHROMINANCE,
            val_ac_chrominance,
        }
    }
}

/// The `AVCodecContext` fields `mjpegenc_common.c` reads.
#[derive(Clone, Debug)]
pub struct MjpegEncParams {
    pub codec_id: i32,
    pub pix_fmt: i32,
    pub width: i32,
    pub height: i32,
    pub sample_aspect_ratio: AVRational,
    pub color_range: i32,
    pub bitexact: bool,
    pub strict_std_compliance: i32,
}

impl Default for MjpegEncParams {
    fn default() -> Self {
        Self {
            codec_id: AV_CODEC_ID_MJPEG,
            pix_fmt: AV_PIX_FMT_YUVJ420P,
            width: 16,
            height: 16,
            sample_aspect_ratio: AVRational::new(0, 1),
            color_range: AVCOL_RANGE_JPEG,
            bitexact: false,
            strict_std_compliance: 0,
        }
    }
}

/// The `AVFrame` side data the common code reads.
#[derive(Clone, Default)]
pub struct MjpegFrame {
    pub icc_profile: Option<Vec<u8>>,
    pub gain_map: Option<GainMapParams>,
}

fn chroma_sub_sample(pix_fmt: i32) -> (i32, i32) {
    av_pix_fmt_desc_get(pix_fmt).map_or((0, 0), |d| (d.log2_chroma_w, d.log2_chroma_h))
}

/// `put_marker`.
pub fn put_marker(pb: &mut PutBitContext, code: u8) {
    pb.put_bits(8, 0xff);
    pb.put_bits(8, u64::from(code));
}

/// `put_huffman_table`; returns the number of bytes written (`n + 17`).
fn put_huffman_table(
    pb: &mut PutBitContext,
    table_class: u32,
    table_id: u32,
    bits_table: &[u8; 17],
    value_table: &[u8],
) -> usize {
    pb.put_bits(4, u64::from(table_class));
    pb.put_bits(4, u64::from(table_id));

    let mut n = 0usize;
    for i in 1..=16 {
        n += bits_table[i] as usize;
        pb.put_bits(8, u64::from(bits_table[i]));
    }
    for i in 0..n {
        pb.put_bits(8, u64::from(value_table.get(i).copied().unwrap_or(0)));
    }
    n + 17
}

/// `jpeg_table_header`.
#[allow(clippy::too_many_arguments)]
fn jpeg_table_header(
    params: &MjpegEncParams,
    pb: &mut PutBitContext,
    m: Option<&MJpegContext>,
    intra_matrix_permutation: &[u8; 64],
    luma_intra_matrix: &[u16; 64],
    chroma_intra_matrix: &[u16; 64],
    hsample: &[i32; 3],
    use_slices: bool,
    matrices_differ: bool,
) {
    if let Some(m) = m {
        let matrix_count = if m.force_duplicated_matrix != 0 {
            2
        } else {
            1 + i32::from(matrices_differ)
        };
        // quant matrices
        put_marker(pb, DQT);
        pb.put_bits(16, (2 + matrix_count * (1 + 64)) as u64);
        pb.put_bits(4, 0); // 8 bit precision
        pb.put_bits(4, 0); // table 0
        for i in 0..64 {
            let j = intra_matrix_permutation[i] as usize;
            pb.put_bits(8, u64::from(luma_intra_matrix.get(j).copied().unwrap_or(0)));
        }
        if matrix_count > 1 {
            pb.put_bits(4, 0); // 8 bit precision
            pb.put_bits(4, 1); // table 1
            for i in 0..64 {
                let j = intra_matrix_permutation[i] as usize;
                pb.put_bits(8, u64::from(chroma_intra_matrix.get(j).copied().unwrap_or(0)));
            }
        }
    }

    if use_slices {
        put_marker(pb, DRI);
        pb.put_bits(16, 4);
        pb.put_bits(16, ((params.width - 1) / (8 * hsample[0]) + 1) as u32 as u64);
    }

    // huffman table (C patches the 16-bit length afterwards; precomputed here)
    put_marker(pb, DHT);
    let mut size = 2usize;
    let optimal = m.map_or(false, |m| m.huffman == HUFFMAN_TABLE_OPTIMAL);
    if optimal {
        let m = m.unwrap();
        // Each table writes 17 bytes of header plus one byte per value, and
        // the number of values is the sum of the code-length counts.
        let count = |bits: &[u8; 17]| bits[1..=16].iter().map(|&v| v as usize).sum::<usize>();
        size += 17 + count(&m.bits_dc_luminance);
        size += 17 + count(&m.bits_dc_chrominance);
        size += 17 + count(&m.bits_ac_luminance);
        size += 17 + count(&m.bits_ac_chrominance);
    } else {
        size += 17 + FF_MJPEG_VAL_DC.len();
        size += 17 + FF_MJPEG_VAL_DC.len();
        size += 17 + FF_MJPEG_VAL_AC_LUMINANCE.len();
        size += 17 + FF_MJPEG_VAL_AC_CHROMINANCE.len();
    }
    pb.put_bits(16, size as u64);

    if optimal {
        let m = m.unwrap();
        put_huffman_table(pb, 0, 0, &m.bits_dc_luminance, &m.val_dc_luminance);
        put_huffman_table(pb, 0, 1, &m.bits_dc_chrominance, &m.val_dc_chrominance);
        put_huffman_table(pb, 1, 0, &m.bits_ac_luminance, &m.val_ac_luminance);
        put_huffman_table(pb, 1, 1, &m.bits_ac_chrominance, &m.val_ac_chrominance);
    } else {
        put_huffman_table(pb, 0, 0, &FF_MJPEG_BITS_DC_LUMINANCE, &FF_MJPEG_VAL_DC);
        put_huffman_table(pb, 0, 1, &FF_MJPEG_BITS_DC_CHROMINANCE, &FF_MJPEG_VAL_DC);
        put_huffman_table(pb, 1, 0, &FF_MJPEG_BITS_AC_LUMINANCE, &FF_MJPEG_VAL_AC_LUMINANCE);
        put_huffman_table(pb, 1, 1, &FF_MJPEG_BITS_AC_CHROMINANCE, &FF_MJPEG_VAL_AC_CHROMINANCE);
    }
}

const ICC_HDR_SIZE: usize = 16; // ICC_PROFILE\0 tag + 4 bytes
const ICC_CHUNK_SIZE: usize = u16::MAX as usize - ICC_HDR_SIZE;
const ICC_MAX_CHUNKS: usize = u8::MAX as usize;

/// `ff_mjpeg_add_icc_profile_size`: adds the APP2 overhead to `max_pkt_size`.
pub fn ff_mjpeg_add_icc_profile_size(frame: &MjpegFrame, max_pkt_size: &mut usize) -> i32 {
    let Some(icc) = frame.icc_profile.as_deref() else {
        return 0;
    };
    if icc.is_empty() {
        return 0;
    }
    if icc.len() > ICC_MAX_CHUNKS * ICC_CHUNK_SIZE {
        return AVERROR_INVALIDDATA;
    }
    let nb_chunks = (icc.len() + ICC_CHUNK_SIZE - 1) / ICC_CHUNK_SIZE;
    let new_pkt_size = max_pkt_size.saturating_add(nb_chunks * (u16::MAX as usize + 2));
    if new_pkt_size < *max_pkt_size {
        return AVERROR_INVALIDDATA;
    }
    *max_pkt_size = new_pkt_size;
    0
}

fn want_gain_map_xmp(m: Option<&MJpegContext>, p: &GainMapParams) -> bool {
    m.map_or(false, |m| m.xmp_gain_map != 0) && ff_gain_map_params_check_xmp(p)
}

/// `ff_mjpeg_add_gain_map_size`.
pub fn ff_mjpeg_add_gain_map_size(
    params: &MjpegEncParams,
    m: Option<&MJpegContext>,
    frame: &MjpegFrame,
    max_pkt_size: &mut usize,
) -> i32 {
    if params.codec_id != AV_CODEC_ID_MJPEG {
        return 0;
    }
    let Some(gmp) = frame.gain_map.as_ref() else {
        return 0;
    };
    let ret = gmp.validate();
    if ret < 0 {
        return ret;
    }
    let mut extra_size =
        4 + AV_ISO21496_IDENTIFIER.len() + 1 + AV_GAIN_MAP_MAX_PAYLOAD_SIZE;
    if let Some(m) = m {
        if m.xmp_gain_map != 0 {
            if !ff_gain_map_params_check_xmp(gmp) {
                if m.xmp_gain_map > 0 {
                    return -129; // AVERROR(ENOTSUP) on win32
                }
            } else {
                extra_size += 4 + FF_GAIN_MAP_XMP_IDENT.len() + 1 + FF_GAIN_MAP_XMP_MAX_LEN;
            }
        }
    }
    let new_pkt_size = max_pkt_size.saturating_add(extra_size);
    if new_pkt_size < *max_pkt_size {
        return AVERROR_INVALIDDATA;
    }
    *max_pkt_size = new_pkt_size;
    0
}

/// `jpeg_put_comments`.
fn jpeg_put_comments(
    params: &MjpegEncParams,
    pb: &mut PutBitContext,
    frame: &MjpegFrame,
    m: Option<&MJpegContext>,
) {
    if params.sample_aspect_ratio.num > 0 && params.sample_aspect_ratio.den > 0 {
        let mut sar = params.sample_aspect_ratio;
        if sar.num > 65535 || sar.den > 65535 {
            let (n, d, _exact) = rustmpeg_util::av_reduce(
                i64::from(params.sample_aspect_ratio.num),
                i64::from(params.sample_aspect_ratio.den),
                65535,
            );
            sar = AVRational::new(n, d);
        }
        // JFIF header
        put_marker(pb, APP0);
        pb.put_bits(16, 16);
        ff_put_string(pb, b"JFIF", true);
        pb.put_bits(16, 0x0102);
        pb.put_bits(8, 0); // units type: 0 - aspect ratio
        pb.put_bits(16, sar.num as u16 as u64);
        pb.put_bits(16, sar.den as u16 as u64);
        pb.put_bits(8, 0); // thumbnail width
        pb.put_bits(8, 0); // thumbnail height
    }

    // ICC profile
    if let Some(icc) = frame.icc_profile.as_deref().filter(|p| !p.is_empty()) {
        let nb_chunks = (icc.len() + ICC_CHUNK_SIZE - 1) / ICC_CHUNK_SIZE;
        let mut remaining = icc.len();
        let mut data = icc;
        for i in 0..nb_chunks {
            let size = remaining.min(ICC_CHUNK_SIZE);
            pb.put_bits(16, 0xffe2); // chunk marker + APP2
            pb.put_bits(16, (size + ICC_HDR_SIZE) as u64);
            pb.put_bits(32, u32::from_le_bytes(*b"ICC_") as u64);
            pb.put_bits(32, u32::from_le_bytes(*b"PROF") as u64);
            pb.put_bits(32, u32::from_le_bytes(*b"ILE\0") as u64);
            pb.put_bits(8, (i + 1) as u64);
            pb.put_bits(8, nb_chunks as u64);
            pb.put_bytes(&data[..size]);
            remaining -= size;
            data = &data[size..];
        }
    }

    // Gain map metadata: the ISO 21496-1 blob follows the XMP packet.
    let gmp = if params.codec_id == AV_CODEC_ID_MJPEG {
        frame.gain_map
    } else {
        None
    };
    if let Some(gmp) = gmp {
        if want_gain_map_xmp(m, &gmp) {
            let mut xmp = String::new();
            let size = ff_gain_map_params_to_xmp(&gmp, &mut xmp);
            if size >= 0 {
                put_marker(pb, APP1);
                pb.put_bits(16, (2 + FF_GAIN_MAP_XMP_IDENT.len() + 1 + size as usize) as u64);
                ff_put_string(pb, FF_GAIN_MAP_XMP_IDENT.as_bytes(), true);
                pb.put_bytes(xmp.as_bytes());
            }
        }

        let mut payload = [0u8; AV_GAIN_MAP_MAX_PAYLOAD_SIZE];
        let size = gmp.to_iso21496(&mut payload);
        if size >= 0 {
            put_marker(pb, APP2);
            pb.put_bits(
                16,
                (2 + AV_ISO21496_IDENTIFIER.len() + 1 + size as usize) as u64,
            );
            ff_put_string(pb, AV_ISO21496_IDENTIFIER.as_bytes(), true);
            pb.put_bytes(&payload[..size as usize]);
        }
    }

    // comment
    if !params.bitexact {
        put_marker(pb, COM);
        pb.put_bits(16, (LIBAVCODEC_IDENT.len() + 3) as u64);
        ff_put_string(pb, LIBAVCODEC_IDENT.as_bytes(), true);
    }

    let non_full_range_yuv = (params.pix_fmt == AV_PIX_FMT_YUV420P
        || params.pix_fmt == AV_PIX_FMT_YUV422P
        || params.pix_fmt == AV_PIX_FMT_YUV444P)
        && params.color_range != AVCOL_RANGE_JPEG;
    if non_full_range_yuv || params.color_range == AVCOL_RANGE_MPEG {
        put_marker(pb, COM);
        pb.put_bits(16, ("CS=ITU601".len() + 3) as u64);
        ff_put_string(pb, b"CS=ITU601", true);
    }
}

/// `ff_mjpeg_init_hvsample`.
pub fn ff_mjpeg_init_hvsample(params: &MjpegEncParams, hsample: &mut [i32; 4], vsample: &mut [i32; 4]) {
    if params.codec_id == AV_CODEC_ID_LJPEG
        && (params.pix_fmt == AV_PIX_FMT_BGR0
            || params.pix_fmt == AV_PIX_FMT_BGRA
            || params.pix_fmt == AV_PIX_FMT_BGR24)
    {
        hsample[0] = 1;
        hsample[1] = 1;
        hsample[2] = 1;
        hsample[3] = 1;
        vsample[0] = 1;
        vsample[1] = 1;
        vsample[2] = 1;
        vsample[3] = 1;
    } else if params.pix_fmt == AV_PIX_FMT_YUV444P || params.pix_fmt == AV_PIX_FMT_YUVJ444P {
        vsample[0] = 2;
        vsample[1] = 2;
        vsample[2] = 2;
        hsample[0] = 1;
        hsample[1] = 1;
        hsample[2] = 1;
    } else {
        let (chroma_h_shift, chroma_v_shift) = chroma_sub_sample(params.pix_fmt);
        vsample[0] = 2;
        vsample[1] = 2 >> chroma_v_shift;
        vsample[2] = 2 >> chroma_v_shift;
        hsample[0] = 2;
        hsample[1] = 2 >> chroma_h_shift;
        hsample[2] = 2 >> chroma_h_shift;
    }
}

/// `ff_mjpeg_encode_picture_header`.
#[allow(clippy::too_many_arguments)]
pub fn ff_mjpeg_encode_picture_header(
    params: &MjpegEncParams,
    pb: &mut PutBitContext,
    frame: &MjpegFrame,
    m: Option<&MJpegContext>,
    intra_matrix_permutation: &[u8; 64],
    pred: i32,
    luma_intra_matrix: &[u16; 64],
    chroma_intra_matrix: &[u16; 64],
    use_slices: bool,
) {
    let lossless = m.is_none();
    let mut hsample = [0i32; 4];
    let mut vsample = [0i32; 4];
    ff_mjpeg_init_hvsample(params, &mut hsample, &mut vsample);
    let components = 3 + i32::from(params.pix_fmt == AV_PIX_FMT_BGRA);

    put_marker(pb, SOI);

    // hack for AMV mjpeg format
    if params.codec_id == AV_CODEC_ID_AMV {
        return;
    }

    jpeg_put_comments(params, pb, frame, m);

    let chroma_matrix = !lossless && luma_intra_matrix != chroma_intra_matrix;
    jpeg_table_header(
        params,
        pb,
        m,
        intra_matrix_permutation,
        luma_intra_matrix,
        chroma_intra_matrix,
        &[hsample[0], hsample[1], hsample[2]],
        use_slices,
        chroma_matrix,
    );

    match params.codec_id {
        AV_CODEC_ID_MJPEG => put_marker(pb, SOF0),
        AV_CODEC_ID_LJPEG => put_marker(pb, SOF3),
        _ => put_marker(pb, SOF0),
    }

    pb.put_bits(16, (8 + 3 * components) as u64);
    let is_bgr = params.pix_fmt == AV_PIX_FMT_BGR0
        || params.pix_fmt == AV_PIX_FMT_BGRA
        || params.pix_fmt == AV_PIX_FMT_BGR24;
    if lossless && is_bgr {
        pb.put_bits(8, 9); // 9 bits/component RCT
    } else {
        pb.put_bits(8, 8); // 8 bits/component
    }
    pb.put_bits(16, params.height as u16 as u64);
    pb.put_bits(16, params.width as u16 as u64);
    pb.put_bits(8, components as u64); // 3 or 4 components

    // Y component
    pb.put_bits(8, 1);
    pb.put_bits(4, hsample[0] as u64);
    pb.put_bits(4, vsample[0] as u64);
    pb.put_bits(8, 0);
    // Cb component
    pb.put_bits(8, 2);
    pb.put_bits(4, hsample[1] as u64);
    pb.put_bits(4, vsample[1] as u64);
    pb.put_bits(8, if lossless { 0 } else { u64::from(chroma_matrix) });
    // Cr component
    pb.put_bits(8, 3);
    pb.put_bits(4, hsample[2] as u64);
    pb.put_bits(4, vsample[2] as u64);
    pb.put_bits(8, if lossless { 0 } else { u64::from(chroma_matrix) });

    if components == 4 {
        pb.put_bits(8, 4);
        pb.put_bits(4, hsample[3] as u64);
        pb.put_bits(4, vsample[3] as u64);
        pb.put_bits(8, 0);
    }

    // scan header
    put_marker(pb, SOS);
    pb.put_bits(16, (6 + 2 * components) as u64); // length
    pb.put_bits(8, components as u64); // 3 components

    // Y
    pb.put_bits(8, 1);
    pb.put_bits(4, 0);
    pb.put_bits(4, 0);
    // Cb
    pb.put_bits(8, 2);
    pb.put_bits(4, 1);
    pb.put_bits(4, if lossless { 0 } else { 1 });
    // Cr
    pb.put_bits(8, 3);
    pb.put_bits(4, 1);
    pb.put_bits(4, if lossless { 0 } else { 1 });

    if components == 4 {
        pb.put_bits(8, 4);
        pb.put_bits(4, 0);
        pb.put_bits(4, 0);
    }

    pb.put_bits(8, pred as u64); // Ss (not used); pred only nonzero for LJPEG
    match params.codec_id {
        AV_CODEC_ID_MJPEG => pb.put_bits(8, 63), // Se (not used)
        _ => pb.put_bits(8, 0),
    }
    pb.put_bits(8, 0); // Ah/Al (not used)
}

/// `ff_mjpeg_escape_FF`.
///
/// The C version mutates the writer's buffer in place; the safe port pads,
/// flushes, escapes the bytes and returns a new writer holding the escaped
/// stream. `align` (a pointer-alignment optimization in C) only selects which
/// counting loop runs, so it does not affect the result and is 0 here.
pub fn ff_mjpeg_escape_ff(mut pb: PutBitContext, start: usize) -> PutBitContext {
    let pad = (-pb.put_bits_count()) & 7;
    if pad != 0 {
        pb.put_bits(pad, (1u64 << pad) - 1);
    }
    pb.flush_put_bits();
    let mut data = pb.output().to_vec();
    let size = data.len().saturating_sub(start);

    let mut ff_count = 0usize;
    for i in 0..size {
        if data[start + i] == 0xFF {
            ff_count += 1;
        }
    }
    if ff_count == 0 {
        return rebuild(&data);
    }

    let old_len = data.len();
    data.resize(old_len + ff_count, 0);
    let mut ff = ff_count;
    let mut i = size as i64 - 1;
    while ff > 0 && i >= 0 {
        let v = data[start + i as usize];
        if v == 0xFF {
            data[start + i as usize + ff] = 0;
            ff -= 1;
        }
        data[start + i as usize + ff] = v;
        i -= 1;
    }
    rebuild(&data)
}

fn rebuild(data: &[u8]) -> PutBitContext {
    let mut pb = PutBitContext::with_capacity(data.len());
    for &b in data {
        pb.put_bits(8, u64::from(b));
    }
    pb
}

/// `ff_mjpeg_build_huffman_codes`.
pub fn ff_mjpeg_build_huffman_codes(
    huff_size: &mut [u8],
    huff_code: &mut [u16],
    bits_table: &[u8; 17],
    val_table: &[u8],
) {
    let mut k = 0usize;
    let mut code = 0u32;
    for i in 1..=16 {
        let nb = bits_table[i];
        for _ in 0..nb {
            let sym = val_table.get(k).copied().unwrap_or(0) as usize;
            k += 1;
            if let Some(s) = huff_size.get_mut(sym) {
                *s = i as u8;
            }
            if let Some(c) = huff_code.get_mut(sym) {
                *c = code as u16;
            }
            code += 1;
        }
        code <<= 1;
    }
}

/// `ff_mjpeg_encode_picture_trailer`.
pub fn ff_mjpeg_encode_picture_trailer(pb: &mut PutBitContext, header_bits: usize) {
    assert_eq!(header_bits & 7, 0);
    put_marker(pb, EOI);
}

/// `ff_mjpeg_encode_dc`.
pub fn ff_mjpeg_encode_dc(
    pb: &mut PutBitContext,
    val: i32,
    huff_size: &[u8],
    huff_code: &[u16],
) {
    if val == 0 {
        pb.put_bits(huff_size[0] as i32, u64::from(huff_code[0]));
    } else {
        let mant = val;
        let mut val = val;
        if val < 0 {
            val = -val;
        }
        let nbits = av_log2_16bit(val) + 1;
        pb.put_bits(huff_size[nbits as usize] as i32, u64::from(huff_code[nbits as usize]));
        pb.put_bits(nbits, (mant as u32 & ((1u32 << nbits) - 1)) as u64);
    }
}

fn av_log2_16bit(v: i32) -> i32 {
    if v <= 0 {
        0
    } else {
        31 - (v as u32).leading_zeros() as i32
    }
}

/// `ff_mjpeg_encode_check_pix_fmt`.
pub fn ff_mjpeg_encode_check_pix_fmt(params: &MjpegEncParams) -> i32 {
    if params.strict_std_compliance > FF_COMPLIANCE_UNOFFICIAL
        && params.color_range != AVCOL_RANGE_JPEG
        && (params.pix_fmt == AV_PIX_FMT_YUV420P
            || params.pix_fmt == AV_PIX_FMT_YUV422P
            || params.pix_fmt == AV_PIX_FMT_YUV444P
            || params.color_range == AVCOL_RANGE_MPEG)
    {
        // Non full-range YUV is non-standard.
        return -22; // AVERROR(EINVAL)
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_huffman_codes_matches_libjpeg() {
        let mut size = [0u8; 12];
        let mut code = [0u16; 12];
        ff_mjpeg_build_huffman_codes(
            &mut size,
            &mut code,
            &FF_MJPEG_BITS_DC_LUMINANCE,
            &FF_MJPEG_VAL_DC,
        );
        assert_eq!(size, [2, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(code, [0, 2, 3, 4, 5, 6, 14, 30, 62, 126, 254, 510]);
    }

    #[test]
    fn gain_map_iso21496_roundtrip() {
        let p = GainMapParams::new_default();
        assert_eq!(p.validate(), 0);
        let mut buf = [0u8; AV_GAIN_MAP_MAX_PAYLOAD_SIZE];
        let n = p.to_iso21496(&mut buf);
        assert_eq!(n, 4 * 4 + 10 * 4 + 5);
        let q = GainMapParams::from_iso21496(&buf[..n as usize]).expect("parse");
        assert_eq!(p.channels[0], q.channels[0]);
        assert_eq!(p.nb_channels, q.nb_channels);
    }
}
