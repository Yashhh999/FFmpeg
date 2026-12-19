//! EXIF metadata parser â€” port of `libavcodec/exif.c` (+ the TIFF helpers
//! from `libavcodec/tiff_common.c` it uses).
//!
//! The C data model maps as follows:
//! * `AVExifMetadata` keeps a growable array of [`AvExifEntry`] (no `size`
//!   field; Rust `Vec` handles growth).
//! * `AVExifEntry.value` union â†’ the [`ExifValue`] enum. Element types are
//!   the C storage types (`uint64_t`/`int64_t`), not the TIFF width: upstream
//!   stores every SHORT/LONG in a `uint64_t` array and truncates when
//!   printing, which is preserved here.
//! * `AVDictionary **metadata` â†’ [`AvDictionary`] (byte-string keys/values,
//!   the same linked-list overwrite semantics).
//! * `AVBufferRef **buffer` â†’ [`Option<AVBuffer>`] (the buffer type used by
//!   `AVFrameSideData` in `rustmpeg-util`).
//! * `GetByteContext`/`PutByteContext` are the checked, clamped
//!   `bytestream2_*` readers/writers.
//!
//! Strings stay raw bytes (C strings, NUL-terminated by the parser) so that
//! non-UTF-8 payloads round-trip exactly.

// The C code freely casts between TIFF widths and storage widths and indexes
// arrays from literal loops; the port keeps that shape.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::manual_let_else,
    clippy::match_same_arms,
    clippy::missing_panics_doc,
    clippy::needless_continue,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

use rustmpeg_util::display::{
    av_display_matrix_flip, av_display_rotation_get, av_display_rotation_set,
};
use rustmpeg_util::frame::{av_frame_get_side_data, frame_side_data, AVFrame, AVFrameSideData};
use rustmpeg_util::AVBuffer;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

const BASE_TAG_SIZE: usize = 12;
const IFD_EXTRA_SIZE: usize = 6;

const EXIF_II_LONG: u32 = 0x4949_2a00;
const EXIF_MM_LONG: u32 = 0x4d4d_002a;

const MAKERNOTE_TAG: u16 = 0x927c;
const ORIENTATION_TAG: u16 = 0x0112;
const EXIFIFD_TAG: u16 = 0x8769;
const IMAGE_WIDTH_TAG: u16 = 0x0100;
const IMAGE_LENGTH_TAG: u16 = 0x0101;
const PIXEL_X_TAG: u16 = 0xa002;
const PIXEL_Y_TAG: u16 = 0xa003;

// --------------------------------------------------------------------------
// TIFF data types (libavcodec/exif.h `enum AVTiffDataType`)

pub const AV_TIFF_BYTE: u8 = 1;
pub const AV_TIFF_STRING: u8 = 2;
pub const AV_TIFF_SHORT: u8 = 3;
pub const AV_TIFF_LONG: u8 = 4;
pub const AV_TIFF_RATIONAL: u8 = 5;
pub const AV_TIFF_SBYTE: u8 = 6;
pub const AV_TIFF_UNDEFINED: u8 = 7;
pub const AV_TIFF_SSHORT: u8 = 8;
pub const AV_TIFF_SLONG: u8 = 9;
pub const AV_TIFF_SRATIONAL: u8 = 10;
pub const AV_TIFF_FLOAT: u8 = 11;
pub const AV_TIFF_DOUBLE: u8 = 12;
pub const AV_TIFF_IFD: u8 = 13;

/// `exif_sizes[]` (`exif.c`): like `type_sizes[]` but STRING counts 1.
const EXIF_SIZES: [u8; 14] = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4];

/// `AV_EXIF_FLAG_RECURSIVE` (`exif.h`).
pub const AV_EXIF_FLAG_RECURSIVE: i32 = 1 << 0;

/// `enum AVExifHeaderMode` (`exif.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExifHeaderMode {
    /// TIFF header (`II*\0` / `MM\0*`), used internally by FFmpeg.
    TiffHeader = 0,
    /// Skip the TIFF header, assume little endian.
    AssumeLe = 1,
    /// Skip the TIFF header, assume big endian.
    AssumeBe = 2,
    /// The first four bytes point to the actual start.
    TOff = 3,
    /// The first six bytes are `Exif\0\0`.
    Exif00 = 4,
}

// --------------------------------------------------------------------------
// Entry / metadata model

/// `AVRational`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AVRational {
    pub num: i32,
    pub den: i32,
}

/// Value payload of an [`AvExifEntry`] (the C `value` union).
#[derive(Debug, Clone, PartialEq, Default)]
pub enum ExifValue {
    /// No value (C: all-zero union / entry not filled in).
    #[default]
    None,
    /// `uint64_t *uint` (SHORT, LONG).
    Uint(Vec<u64>),
    /// `int64_t *sint` (SSHORT, SLONG).
    Sint(Vec<i64>),
    /// `double *dbl` (DOUBLE, FLOAT).
    Dbl(Vec<f64>),
    /// `AVRational *rat` (RATIONAL, SRATIONAL).
    Rat(Vec<AVRational>),
    /// `uint8_t *ubytes` (UNDEFINED, BYTE).
    Ubytes(Vec<u8>),
    /// `int8_t *sbytes` (SBYTE).
    Sbytes(Vec<i8>),
    /// `char *str` (STRING): `count + 1` bytes, last one NUL.
    Str(Vec<u8>),
    /// `AVExifMetadata ifd` (IFD).
    Ifd(AvExifMetadata),
}

/// `AVExifEntry` (`exif.h`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AvExifEntry {
    pub id: u16,
    /// `enum AVTiffDataType`.
    pub type_: u8,
    pub count: u32,
    /// For IFD-style MakerNote entries: offset of the IFD inside the entry.
    pub ifd_offset: u32,
    /// Leading bytes identifying the MakerNote flavour.
    pub ifd_lead: Vec<u8>,
    pub value: ExifValue,
}

/// `AVExifMetadata` (`exif.h`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AvExifMetadata {
    pub entries: Vec<AvExifEntry>,
}

impl AvExifMetadata {
    /// `av_exif_free`: drops every entry (the Rust value owns them).
    pub fn free(&mut self) {
        self.entries.clear();
    }

    /// C `ifd->count`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.entries.len()
    }
}

/// `av_exif_free()` (exif.c): clears the metadata; the struct itself is
/// caller-owned.
pub fn av_exif_free(ifd: &mut AvExifMetadata) {
    ifd.free();
}

// --------------------------------------------------------------------------
// bytestream2_* equivalents (libavcodec/bytestream.h)

const SEEK_SET: i32 = 0;
const SEEK_CUR: i32 = 1;
const SEEK_END: i32 = 2;

/// `GetByteContext`: checked, clamped reads. Reads past the end return 0 and
/// move the position to the end (bytestream2 behaviour).
#[derive(Debug, Clone, Copy)]
pub struct GetByteContext<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> GetByteContext<'a> {
    #[must_use]
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[must_use]
    pub fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    #[must_use]
    pub fn tell(&self) -> usize {
        self.pos
    }

    #[must_use]
    pub fn remaining(&self) -> &'a [u8] {
        &self.buf[self.pos..]
    }

    /// `bytestream2_seek`; returns the new position (or `AVERROR(EINVAL)`).
    pub fn seek(&mut self, offset: i64, whence: i32) -> i32 {
        match whence {
            SEEK_CUR => {
                let o = offset.clamp(-(self.pos as i64), self.bytes_left() as i64);
                self.pos = (self.pos as i64 + o) as usize;
            }
            SEEK_END => {
                let o = offset.clamp(-(self.buf.len() as i64), 0);
                self.pos = (self.buf.len() as i64 + o) as usize;
            }
            SEEK_SET => {
                let o = offset.clamp(0, self.buf.len() as i64);
                self.pos = o as usize;
            }
            _ => return AVERROR_EINVAL,
        }
        self.pos as i32
    }

    fn take(&mut self, n: usize) -> &'a [u8] {
        let n = n.min(self.bytes_left());
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        s
    }

    /// `bytestream2_get_byte`.
    pub fn get_byte(&mut self) -> u32 {
        let s = self.take(1);
        u32::from(s.first().copied().unwrap_or(0))
    }

    fn get_checked<const N: usize>(&mut self) -> Option<[u8; N]> {
        if self.bytes_left() < N {
            self.pos = self.buf.len();
            return None;
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.buf[self.pos..self.pos + N]);
        self.pos += N;
        Some(out)
    }

    /// `bytestream2_get_le16`.
    pub fn get_le16(&mut self) -> u32 {
        u32::from(u16::from_le_bytes(self.get_checked::<2>().unwrap_or([0; 2])))
    }

    /// `bytestream2_get_be16`.
    pub fn get_be16(&mut self) -> u32 {
        u32::from(u16::from_be_bytes(self.get_checked::<2>().unwrap_or([0; 2])))
    }

    /// `bytestream2_get_le32`.
    pub fn get_le32(&mut self) -> u32 {
        u32::from_le_bytes(self.get_checked::<4>().unwrap_or([0; 4]))
    }

    /// `bytestream2_get_be32`.
    pub fn get_be32(&mut self) -> u32 {
        u32::from_be_bytes(self.get_checked::<4>().unwrap_or([0; 4]))
    }

    /// `bytestream2_get_le64`.
    pub fn get_le64(&mut self) -> u64 {
        u64::from_le_bytes(self.get_checked::<8>().unwrap_or([0; 8]))
    }

    /// `bytestream2_get_be64`.
    pub fn get_be64(&mut self) -> u64 {
        u64::from_be_bytes(self.get_checked::<8>().unwrap_or([0; 8]))
    }

    /// `bytestream2_get_buffer`: copies up to `dst.len()` bytes, returns the
    /// number copied.
    pub fn get_buffer(&mut self, dst: &mut [u8]) -> usize {
        let s = self.take(dst.len());
        dst[..s.len()].copy_from_slice(s);
        s.len()
    }
}

/// `PutByteContext`: checked writer; once a write does not fit, `eof` latches
/// and all subsequent writes are dropped (bytestream2 semantics).
#[derive(Debug)]
pub struct PutByteContext<'a> {
    buf: &'a mut [u8],
    pos: usize,
    eof: bool,
}

impl<'a> PutByteContext<'a> {
    #[must_use]
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            eof: false,
        }
    }

    #[must_use]
    pub fn tell(&self) -> usize {
        self.pos
    }

    #[must_use]
    pub fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    #[must_use]
    pub fn eof(&self) -> bool {
        self.eof
    }

    /// `bytestream2_seek_p`.
    pub fn seek(&mut self, offset: i64, whence: i32) -> i32 {
        self.eof = false;
        match whence {
            SEEK_CUR => {
                if (self.bytes_left() as i64) < offset {
                    self.eof = true;
                }
                let o = offset.clamp(-(self.pos as i64), self.bytes_left() as i64);
                self.pos = (self.pos as i64 + o) as usize;
            }
            SEEK_END => {
                if offset > 0 {
                    self.eof = true;
                }
                let o = offset.clamp(-(self.buf.len() as i64), 0);
                self.pos = (self.buf.len() as i64 + o) as usize;
            }
            SEEK_SET => {
                let o = offset.clamp(0, self.buf.len() as i64);
                self.pos = o as usize;
            }
            _ => return AVERROR_EINVAL,
        }
        self.pos as i32
    }

    /// `bytestream2_put_byte`.
    pub fn put_byte(&mut self, v: u8) {
        if self.eof {
            return;
        }
        if self.pos >= self.buf.len() {
            self.eof = true;
            return;
        }
        self.buf[self.pos] = v;
        self.pos += 1;
    }

    /// `bytestream2_put_le16`.
    pub fn put_le16(&mut self, v: u16) {
        for b in v.to_le_bytes() {
            self.put_byte(b);
        }
    }

    /// `bytestream2_put_be16`.
    pub fn put_be16(&mut self, v: u16) {
        for b in v.to_be_bytes() {
            self.put_byte(b);
        }
    }

    /// `bytestream2_put_le32`.
    pub fn put_le32(&mut self, v: u32) {
        for b in v.to_le_bytes() {
            self.put_byte(b);
        }
    }

    /// `bytestream2_put_be32`.
    pub fn put_be32(&mut self, v: u32) {
        for b in v.to_be_bytes() {
            self.put_byte(b);
        }
    }

    /// `bytestream2_put_le64`.
    pub fn put_le64(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.put_byte(b);
        }
    }

    /// `bytestream2_put_be64`.
    pub fn put_be64(&mut self, v: u64) {
        for b in v.to_be_bytes() {
            self.put_byte(b);
        }
    }

    /// `bytestream2_put_buffer`.
    pub fn put_buffer(&mut self, data: &[u8]) {
        for &b in data {
            self.put_byte(b);
        }
    }

    /// `bytestream2_skip_p`.
    pub fn skip(&mut self, size: usize) {
        if self.eof {
            return;
        }
        let n = self.bytes_left().min(size);
        if n != size {
            self.eof = true;
        }
        self.pos += n;
    }

    /// `AV_WN32(pb->buffer, 0)` in `exif_write_ifd`: zero the next four bytes
    /// without advancing.
    pub fn zero_next4(&mut self) {
        if self.eof {
            return;
        }
        let end = (self.pos + 4).min(self.buf.len());
        for b in &mut self.buf[self.pos..end] {
            *b = 0;
        }
    }
}

// --------------------------------------------------------------------------
// tiff_common.c helpers

fn ff_tget_short(gb: &mut GetByteContext, le: bool) -> u32 {
    if le {
        gb.get_le16()
    } else {
        gb.get_be16()
    }
}

fn ff_tget_long(gb: &mut GetByteContext, le: bool) -> u32 {
    if le {
        gb.get_le32()
    } else {
        gb.get_be32()
    }
}

fn ff_tget_double(gb: &mut GetByteContext, le: bool) -> f64 {
    let u = if le { gb.get_le64() } else { gb.get_be64() };
    f64::from_bits(u)
}

/// `ifd_tags[]` (`tiff_common.c`).
const IFD_TAGS: [u16; 3] = [0x8769, 0x8825, 0xA005];

/// `ff_tis_ifd`.
fn ff_tis_ifd(tag: u32) -> usize {
    for (i, &t) in IFD_TAGS.iter().enumerate() {
        if u32::from(t) == tag {
            return i + 1;
        }
    }
    0
}

/// `ff_tdecode_header`.
fn ff_tdecode_header(gb: &mut GetByteContext, le: &mut bool, ifd_offset: &mut i32) -> i32 {
    if gb.bytes_left() < 8 {
        return rustmpeg_util::AVERROR_INVALIDDATA;
    }
    let v = gb.get_le16();
    if v == u32::from(u16::from_be_bytes(*b"II")) {
        *le = true;
    } else if v == u32::from(u16::from_be_bytes(*b"MM")) {
        *le = false;
    } else {
        return rustmpeg_util::AVERROR_INVALIDDATA;
    }
    if ff_tget_short(gb, *le) != 42 {
        return rustmpeg_util::AVERROR_INVALIDDATA;
    }
    // C stores the unsigned offset in an int.
    *ifd_offset = ff_tget_long(gb, *le) as i32;
    0
}

// --------------------------------------------------------------------------
// Tag names

/// `tag_list[]` (`exif.c`), in lookup order.
pub const TAG_LIST: &[(&str, u16)] = &[
    ("GPSVersionID", 0x00),
    ("GPSLatitudeRef", 0x01),
    ("GPSLatitude", 0x02),
    ("GPSLongitudeRef", 0x03),
    ("GPSLongitude", 0x04),
    ("GPSAltitudeRef", 0x05),
    ("GPSAltitude", 0x06),
    ("GPSTimeStamp", 0x07),
    ("GPSSatellites", 0x08),
    ("GPSStatus", 0x09),
    ("GPSMeasureMode", 0x0A),
    ("GPSDOP", 0x0B),
    ("GPSSpeedRef", 0x0C),
    ("GPSSpeed", 0x0D),
    ("GPSTrackRef", 0x0E),
    ("GPSTrack", 0x0F),
    ("GPSImgDirectionRef", 0x10),
    ("GPSImgDirection", 0x11),
    ("GPSMapDatum", 0x12),
    ("GPSDestLatitudeRef", 0x13),
    ("GPSDestLatitude", 0x14),
    ("GPSDestLongitudeRef", 0x15),
    ("GPSDestLongitude", 0x16),
    ("GPSDestBearingRef", 0x17),
    ("GPSDestBearing", 0x18),
    ("GPSDestDistanceRef", 0x19),
    ("GPSDestDistance", 0x1A),
    ("GPSProcessingMethod", 0x1B),
    ("GPSAreaInformation", 0x1C),
    ("GPSDateStamp", 0x1D),
    ("GPSDifferential", 0x1E),
    ("ImageWidth", 0x100),
    ("ImageLength", 0x101),
    ("BitsPerSample", 0x102),
    ("Compression", 0x103),
    ("PhotometricInterpretation", 0x106),
    ("Orientation", 0x112),
    ("SamplesPerPixel", 0x115),
    ("PlanarConfiguration", 0x11C),
    ("YCbCrSubSampling", 0x212),
    ("YCbCrPositioning", 0x213),
    ("XResolution", 0x11A),
    ("YResolution", 0x11B),
    ("ResolutionUnit", 0x128),
    ("StripOffsets", 0x111),
    ("RowsPerStrip", 0x116),
    ("StripByteCounts", 0x117),
    ("JPEGInterchangeFormat", 0x201),
    ("JPEGInterchangeFormatLength", 0x202),
    ("TransferFunction", 0x12D),
    ("WhitePoint", 0x13E),
    ("PrimaryChromaticities", 0x13F),
    ("YCbCrCoefficients", 0x211),
    ("ReferenceBlackWhite", 0x214),
    ("DateTime", 0x132),
    ("ImageDescription", 0x10E),
    ("Make", 0x10F),
    ("Model", 0x110),
    ("Software", 0x131),
    ("Artist", 0x13B),
    ("Copyright", 0x8298),
    ("InterColorProfile", 0x8773),
    ("ExifVersion", 0x9000),
    ("FlashpixVersion", 0xA000),
    ("ColorSpace", 0xA001),
    ("ComponentsConfiguration", 0x9101),
    ("CompressedBitsPerPixel", 0x9102),
    ("PixelXDimension", 0xA002),
    ("PixelYDimension", 0xA003),
    ("MakerNote", 0x927C),
    ("UserComment", 0x9286),
    ("RelatedSoundFile", 0xA004),
    ("DateTimeOriginal", 0x9003),
    ("DateTimeDigitized", 0x9004),
    ("SubSecTime", 0x9290),
    ("SubSecTimeOriginal", 0x9291),
    ("SubSecTimeDigitized", 0x9292),
    ("ImageUniqueID", 0xA420),
    ("ExposureTime", 0x829A),
    ("FNumber", 0x829D),
    ("ExposureProgram", 0x8822),
    ("SpectralSensitivity", 0x8824),
    ("ISOSpeedRatings", 0x8827),
    ("OECF", 0x8828),
    ("ShutterSpeedValue", 0x9201),
    ("ApertureValue", 0x9202),
    ("BrightnessValue", 0x9203),
    ("ExposureBiasValue", 0x9204),
    ("MaxApertureValue", 0x9205),
    ("SubjectDistance", 0x9206),
    ("MeteringMode", 0x9207),
    ("LightSource", 0x9208),
    ("Flash", 0x9209),
    ("FocalLength", 0x920A),
    ("SubjectArea", 0x9214),
    ("FlashEnergy", 0xA20B),
    ("SpatialFrequencyResponse", 0xA20C),
    ("FocalPlaneXResolution", 0xA20E),
    ("FocalPlaneYResolution", 0xA20F),
    ("FocalPlaneResolutionUnit", 0xA210),
    ("SubjectLocation", 0xA214),
    ("ExposureIndex", 0xA215),
    ("SensingMethod", 0xA217),
    ("FileSource", 0xA300),
    ("SceneType", 0xA301),
    ("CFAPattern", 0xA302),
    ("CustomRendered", 0xA401),
    ("ExposureMode", 0xA402),
    ("WhiteBalance", 0xA403),
    ("DigitalZoomRatio", 0xA404),
    ("FocalLengthIn35mmFilm", 0xA405),
    ("SceneCaptureType", 0xA406),
    ("GainControl", 0xA407),
    ("Contrast", 0xA408),
    ("Saturation", 0xA409),
    ("Sharpness", 0xA40A),
    ("DeviceSettingDescription", 0xA40B),
    ("SubjectDistanceRange", 0xA40C),
    ("RelatedImageFileFormat", 0x1000),
    ("RelatedImageWidth", 0x1001),
    ("RelatedImageLength", 0x1002),
    ("PrintImageMatching", 0xC4A5),
    ("ExifIFD", 0x8769),
    ("GPSInfo", 0x8825),
    ("InteropIFD", 0xA005),
    ("GlobalParametersIFD", 0x0190),
    ("ProfileIFD", 0xc6f5),
    ("IFD1", 0xFFFC),
    ("IFD2", 0xFFFB),
    ("IFD3", 0xFFFA),
    ("IFD4", 0xFFF9),
    ("IFD5", 0xFFF8),
    ("IFD6", 0xFFF7),
    ("IFD7", 0xFFF6),
    ("IFD8", 0xFFF5),
    ("IFD9", 0xFFF4),
    ("IFD10", 0xFFF3),
    ("IFD11", 0xFFF2),
    ("IFD12", 0xFFF1),
    ("IFD13", 0xFFF0),
    ("IFD14", 0xFFEF),
    ("IFD15", 0xFFEE),
    ("IFD16", 0xFFED),
];

/// `av_exif_get_tag_name`.
#[must_use]
pub fn av_exif_get_tag_name(id: u16) -> Option<&'static str> {
    TAG_LIST.iter().find(|&&(_, i)| i == id).map(|&(n, _)| n)
}

/// `av_exif_get_tag_id`.
#[must_use]
pub fn av_exif_get_tag_id(name: &str) -> i32 {
    for &(n, i) in TAG_LIST {
        if n == name {
            return i as i32;
        }
    }
    -1
}

// --------------------------------------------------------------------------
// Small formatting helpers (C printf/AVBPrint equivalents)

fn c_str(bytes: &[u8]) -> &[u8] {
    match bytes.iter().position(|&b| b == 0) {
        Some(n) => &bytes[..n],
        None => bytes,
    }
}

fn column_sep(i: usize, columns: usize) -> &'static str {
    if i == 0 {
        ""
    } else if i % columns != 0 {
        ", "
    } else {
        "\n"
    }
}

/// C `printf("%.15g", x)`.
#[must_use]
pub fn format_g15(x: f64) -> String {
    format_g(x, 15)
}

/// C `printf("%.*g", prec, x)` for `prec >= 1`.
fn format_g(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan" } else { "nan" }.to_string();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    let p = prec.max(1);
    let sci = format!("{:.*e}", p - 1, x);
    let (mant, exp) = sci.split_once('e').expect("Rust e-format has an exponent");
    let exp: i32 = exp.parse().expect("valid exponent");
    if exp < -4 || exp >= p as i32 {
        let mut mant = mant.to_string();
        if mant.contains('.') {
            while mant.ends_with('0') {
                mant.pop();
            }
            if mant.ends_with('.') {
                mant.pop();
            }
        }
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{mant}e{sign}{:02}", exp.abs())
    } else {
        let prec_f = (p as i32 - 1 - exp).max(0) as usize;
        let mut f = format!("{x:.prec_f$}");
        if f.contains('.') {
            while f.ends_with('0') {
                f.pop();
            }
            if f.ends_with('.') {
                f.pop();
            }
        }
        f
    }
}

// --------------------------------------------------------------------------
// AVDictionary analogue

/// Minimal `AVDictionary`: ordered byte-string key/value pairs. `set`
/// replaces an existing key in place (like `av_dict_set` without
/// `AV_DICT_MULTIKEY`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AVDictionary {
    entries: Vec<(Vec<u8>, Vec<u8>)>,
}

impl AVDictionary {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(&mut self, key: &[u8], value: &[u8]) {
        if let Some(e) = self.entries.iter_mut().find(|e| e.0 == key) {
            e.1 = value.to_vec();
        } else {
            self.entries.push((key.to_vec(), value.to_vec()));
        }
    }

    #[must_use]
    pub fn get(&self, key: &[u8]) -> Option<&[u8]> {
        self.entries
            .iter()
            .find(|e| e.0 == key)
            .map(|e| e.1.as_slice())
    }

    #[must_use]
    pub fn entries(&self) -> &[(Vec<u8>, Vec<u8>)] {
        &self.entries
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// --------------------------------------------------------------------------
// exif.c: value (de)serialisation

fn tput16(pb: &mut PutByteContext, le: bool, value: u16) {
    if le {
        pb.put_le16(value);
    } else {
        pb.put_be16(value);
    }
}

fn tput32(pb: &mut PutByteContext, le: bool, value: u32) {
    if le {
        pb.put_le32(value);
    } else {
        pb.put_be32(value);
    }
}

fn tput64(pb: &mut PutByteContext, le: bool, value: u64) {
    if le {
        pb.put_le64(value);
    } else {
        pb.put_be64(value);
    }
}

/// `exif_read_values`.
fn exif_read_values(
    gb: &mut GetByteContext,
    le: bool,
    bytes_left: &mut usize,
    entry: &mut AvExifEntry,
) -> i32 {
    let type_ = entry.type_ as usize;
    let payload_size = (EXIF_SIZES.get(type_).copied().unwrap_or(0) as usize)
        .wrapping_mul(entry.count as usize);

    if payload_size > gb.bytes_left() || payload_size > *bytes_left {
        return rustmpeg_util::AVERROR_INVALIDDATA;
    }
    *bytes_left -= payload_size;

    let count = entry.count as usize;
    entry.value = match entry.type_ {
        AV_TIFF_SHORT => ExifValue::Uint((0..count).map(|_| u64::from(ff_tget_short(gb, le))).collect()),
        AV_TIFF_LONG => ExifValue::Uint((0..count).map(|_| u64::from(ff_tget_long(gb, le))).collect()),
        AV_TIFF_SSHORT => {
            ExifValue::Sint((0..count).map(|_| i64::from(ff_tget_short(gb, le) as u16 as i16)).collect())
        }
        AV_TIFF_SLONG => ExifValue::Sint((0..count).map(|_| i64::from(ff_tget_long(gb, le) as i32)).collect()),
        AV_TIFF_DOUBLE => ExifValue::Dbl((0..count).map(|_| ff_tget_double(gb, le)).collect()),
        AV_TIFF_FLOAT => {
            ExifValue::Dbl((0..count).map(|_| f64::from(f32::from_bits(ff_tget_long(gb, le)))).collect())
        }
        AV_TIFF_RATIONAL | AV_TIFF_SRATIONAL => ExifValue::Rat(
            (0..count)
                .map(|_| {
                    let num = ff_tget_long(gb, le) as i32;
                    let den = ff_tget_long(gb, le) as i32;
                    AVRational { num, den }
                })
                .collect(),
        ),
        AV_TIFF_UNDEFINED | AV_TIFF_BYTE => {
            let mut tmp = vec![0u8; count];
            gb.get_buffer(&mut tmp);
            ExifValue::Ubytes(tmp)
        }
        AV_TIFF_SBYTE => {
            let mut tmp = vec![0u8; count];
            gb.get_buffer(&mut tmp);
            ExifValue::Sbytes(tmp.into_iter().map(|b| b as i8).collect())
        }
        AV_TIFF_STRING => {
            let mut tmp = vec![0u8; count + 1];
            gb.get_buffer(&mut tmp[..count]);
            ExifValue::Str(tmp)
        }
        AV_TIFF_IFD => return rustmpeg_util::AVERROR_INVALIDDATA,
        _ => ExifValue::None,
    };

    0
}

/// `exif_write_values`.
fn exif_write_values(pb: &mut PutByteContext, le: bool, entry: &AvExifEntry) {
    match &entry.value {
        ExifValue::Uint(v) if entry.type_ == AV_TIFF_SHORT => {
            for &x in v.iter().take(entry.count as usize) {
                tput16(pb, le, x as u16);
            }
        }
        ExifValue::Uint(v) if entry.type_ == AV_TIFF_LONG => {
            for &x in v.iter().take(entry.count as usize) {
                tput32(pb, le, x as u32);
            }
        }
        ExifValue::Sint(v) if entry.type_ == AV_TIFF_SSHORT => {
            for &x in v.iter().take(entry.count as usize) {
                tput16(pb, le, x as i16 as u16);
            }
        }
        ExifValue::Sint(v) if entry.type_ == AV_TIFF_SLONG => {
            for &x in v.iter().take(entry.count as usize) {
                tput32(pb, le, x as i32 as u32);
            }
        }
        ExifValue::Dbl(v) if entry.type_ == AV_TIFF_DOUBLE => {
            for &x in v.iter().take(entry.count as usize) {
                tput64(pb, le, x.to_bits());
            }
        }
        ExifValue::Dbl(v) if entry.type_ == AV_TIFF_FLOAT => {
            for &x in v.iter().take(entry.count as usize) {
                tput32(pb, le, (x as f32).to_bits());
            }
        }
        ExifValue::Rat(v) if entry.type_ == AV_TIFF_RATIONAL || entry.type_ == AV_TIFF_SRATIONAL => {
            for r in v.iter().take(entry.count as usize) {
                tput32(pb, le, r.num as u32);
                tput32(pb, le, r.den as u32);
            }
        }
        ExifValue::Ubytes(v) if entry.type_ == AV_TIFF_UNDEFINED || entry.type_ == AV_TIFF_BYTE => {
            pb.put_buffer(&v[..v.len().min(entry.count as usize)]);
        }
        ExifValue::Sbytes(v) if entry.type_ == AV_TIFF_SBYTE => {
            let bytes: Vec<u8> = v.iter().map(|&b| b as u8).collect();
            pb.put_buffer(&bytes[..bytes.len().min(entry.count as usize)]);
        }
        ExifValue::Str(v) if entry.type_ == AV_TIFF_STRING => {
            pb.put_buffer(&v[..v.len().min(entry.count as usize)]);
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// exif.c: MakerNote handling

const AOC_HEADER: &[u8] = &[b'A', b'O', b'C', 0];
const APPLE_HEADER: &[u8] = &[
    b'A', b'p', b'p', b'l', b'e', b' ', b'i', b'O', b'S', 0, 0, 1, b'M', b'M',
];
const CASIO_HEADER: &[u8] = &[b'Q', b'V', b'C', 0, 0, 0];
const FOVEON_HEADER: &[u8] = &[b'F', b'O', b'V', b'E', b'O', b'N', 0, 0];
const FUJI_HEADER: &[u8] = b"FUJI";
const NIKON_HEADER: &[u8] = &[b'N', b'i', b'k', b'o', b'n', 0];
const OLYMPUS1_HEADER: &[u8] = &[b'O', b'L', b'Y', b'M', b'P', 0];
const OLYMPUS2_HEADER: &[u8] = &[b'O', b'L', b'Y', b'M', b'P', b'U', b'S', 0, b'I', b'I'];
const PANASONIC_HEADER: &[u8] = &[b'P', b'a', b'n', b'a', b's', b'o', b'n', b'i', b'c', 0, 0, 0];
const SIGMA_HEADER: &[u8] = &[b'S', b'I', b'G', b'M', b'A', 0, 0, 0];
const SONY_HEADER: &[u8] = &[b'S', b'O', b'N', b'Y', b' ', b'D', b'S', b'C', b' ', 0, 0, 0];

/// `makernote_data[]` (`exif.c`): (header, result).
const MAKERNOTE_DATA: [(&[u8], i32); 10] = [
    (AOC_HEADER, 6),
    (APPLE_HEADER, 14),
    (CASIO_HEADER, -1),
    (FOVEON_HEADER, 10),
    (FUJI_HEADER, -1),
    (OLYMPUS1_HEADER, 8),
    (OLYMPUS2_HEADER, -1),
    (PANASONIC_HEADER, 12),
    (SIGMA_HEADER, 10),
    (SONY_HEADER, 12),
];

/// `exif_get_makernote_offset`.
fn exif_get_makernote_offset(gb: &GetByteContext) -> i32 {
    let rem = gb.remaining();
    if rem.len() < BASE_TAG_SIZE {
        return -1;
    }

    for &(header, result) in &MAKERNOTE_DATA {
        if rem.len() >= header.len() && &rem[..header.len()] == header {
            return result;
        }
    }

    if rem.len() >= NIKON_HEADER.len() && &rem[..NIKON_HEADER.len()] == NIKON_HEADER {
        if rem.len() < 14 {
            return -1;
        }
        // AV_RB32(gb->buffer + 10)
        let v = u32::from_be_bytes([rem[10], rem[11], rem[12], rem[13]]);
        if v == EXIF_MM_LONG || v == EXIF_II_LONG {
            return -1;
        }
        return 8;
    }

    0
}

// ---------------------------------------------------------------------------
// exif.c: IFD parsing

fn exif_parse_ifd_list(
    gb: &mut GetByteContext,
    le: bool,
    depth: i32,
    entries_left: &mut [i32; 2],
    bytes_left: &mut [usize; 2],
    ifd: &mut AvExifMetadata,
    guess: bool,
) -> i32 {
    let gi = usize::from(guess);

    if gb.bytes_left() < 2 {
        return rustmpeg_util::AVERROR_INVALIDDATA;
    }

    let entries = ff_tget_short(gb, le);
    if entries.wrapping_mul(BASE_TAG_SIZE as u32) > gb.bytes_left() as u32 {
        return rustmpeg_util::AVERROR_INVALIDDATA;
    }
    if entries > 4096 {
        return rustmpeg_util::AVERROR_INVALIDDATA;
    }
    if entries > entries_left[gi] as u32 {
        return rustmpeg_util::AVERROR_INVALIDDATA;
    }
    entries_left[gi] -= entries as i32;

    ifd.entries = vec![AvExifEntry::default(); entries as usize];

    if entries != 0 {
        for i in 0..entries as usize {
            let ret = exif_decode_tag(
                gb,
                le,
                depth,
                entries_left,
                bytes_left,
                guess,
                &mut ifd.entries[i],
            );
            if ret < 0 {
                ifd.free();
                return ret;
            }
        }
    }

    // At the end of an IFD is a pointer to the next IFD, or zero.
    let ret = ff_tget_long(gb, le) as i32;
    if ret < 0 {
        ifd.free();
        return rustmpeg_util::AVERROR_INVALIDDATA;
    }
    ret
}

fn exif_decode_tag(
    gb: &mut GetByteContext,
    le: bool,
    depth: i32,
    entries_left: &mut [i32; 2],
    bytes_left: &mut [usize; 2],
    guess: bool,
    entry: &mut AvExifEntry,
) -> i32 {
    // Safety check to prevent infinite recursion on malicious IFDs.
    if depth > 3 {
        return rustmpeg_util::AVERROR_INVALIDDATA;
    }

    let tell = gb.tell() as i32;

    entry.id = ff_tget_short(gb, le) as u16;
    let type_ = ff_tget_short(gb, le) as i32;
    let count = ff_tget_long(gb, le) as i32;
    let payload = ff_tget_long(gb, le);

    let end = |gb: &mut GetByteContext| {
        gb.seek(tell as i64 + BASE_TAG_SIZE as i64, SEEK_SET);
    };

    if type_ == 0 {
        end(gb);
        return 0;
    }

    if type_ > i32::from(AV_TIFF_IFD) || (count as u32) >= (i32::MAX as u32) / 8 {
        return rustmpeg_util::AVERROR_INVALIDDATA;
    }

    let mut is_ifd =
        type_ == i32::from(AV_TIFF_IFD) || ff_tis_ifd(u32::from(entry.id)) > 0 || entry.id == MAKERNOTE_TAG;
    let mut ret;
    let mut makernote_offset: i32 = -1;

    if is_ifd {
        if payload == 0 {
            end(gb);
            return 0;
        }
        // payload is uint32_t, the C seek takes int.
        gb.seek(payload as i32 as i64, SEEK_SET);
    }

    if entry.id == MAKERNOTE_TAG {
        makernote_offset = exif_get_makernote_offset(gb);
        if makernote_offset < 0 {
            is_ifd = false;
        }
    }

    if is_ifd {
        entry.type_ = AV_TIFF_IFD;
        entry.count = 1;
        entry.ifd_offset = if makernote_offset > 0 {
            makernote_offset as u32
        } else {
            0
        };
        if entry.ifd_offset != 0 {
            let mut lead = vec![0u8; entry.ifd_offset as usize];
            gb.get_buffer(&mut lead);
            entry.ifd_lead = lead;
        }
        let mut sub = AvExifMetadata::default();
        ret = exif_parse_ifd_list(
            gb,
            le,
            depth + 1,
            entries_left,
            bytes_left,
            &mut sub,
            guess || entry.id == MAKERNOTE_TAG,
        );
        entry.value = ExifValue::Ifd(sub);
        if ret < 0 && entry.id == MAKERNOTE_TAG {
            // We guessed that MakerNote was an IFD but it probably is not;
            // retry as a binary blob.
            is_ifd = false;
        }
    } else {
        ret = 0;
    }

    if !is_ifd {
        entry.type_ = if type_ == i32::from(AV_TIFF_IFD) {
            AV_TIFF_UNDEFINED
        } else {
            type_ as u8
        };
        entry.count = count as u32;
        let sz = (count as i64 as usize).wrapping_mul(
            EXIF_SIZES
                .get(type_ as usize)
                .copied()
                .unwrap_or(0) as usize,
        );
        let pos = if sz > 4 {
            payload as i32 as i64
        } else {
            tell as i64 + 8
        };
        gb.seek(pos, SEEK_SET);
        ret = exif_read_values(gb, le, &mut bytes_left[usize::from(guess)], entry);
    }

    end(gb);
    ret
}

// ---------------------------------------------------------------------------
// exif.c: writing

fn exif_get_ifd_size(ifd: &AvExifMetadata) -> usize {
    // 6 == 4 + 2; 2-byte entry-count at the beginning plus 4-byte next-IFD
    // pointer at the end.
    let mut total_size = IFD_EXTRA_SIZE;
    for entry in &ifd.entries {
        if entry.type_ == AV_TIFF_IFD {
            if let ExifValue::Ifd(sub) = &entry.value {
                total_size = total_size
                    .wrapping_add(BASE_TAG_SIZE)
                    .wrapping_add(exif_get_ifd_size(sub))
                    .wrapping_add(entry.ifd_offset as usize);
            } else {
                total_size = total_size
                    .wrapping_add(BASE_TAG_SIZE)
                    .wrapping_add(entry.ifd_offset as usize);
            }
        } else {
            let esize = EXIF_SIZES.get(entry.type_ as usize).copied().unwrap_or(0) as usize;
            let payload_size = (entry.count as usize).wrapping_mul(esize);
            total_size = total_size
                .wrapping_add(BASE_TAG_SIZE)
                .wrapping_add(if payload_size > 4 { payload_size } else { 0 });
        }
    }
    total_size
}

fn exif_write_ifd(
    pb: &mut PutByteContext,
    le: bool,
    depth: i32,
    ifd: &AvExifMetadata,
) -> i32 {
    let tell = pb.tell() as i32;
    tput16(pb, le, ifd.entries.len() as u16);
    let mut offset: i32 = tell
        .wrapping_add(IFD_EXTRA_SIZE as i32)
        .wrapping_add((BASE_TAG_SIZE as i32).wrapping_mul(ifd.entries.len() as i32));

    for entry in &ifd.entries {
        tput16(pb, le, entry.id);
        if entry.id == MAKERNOTE_TAG && entry.type_ == AV_TIFF_IFD {
            let ifd_size = match &entry.value {
                ExifValue::Ifd(sub) => exif_get_ifd_size(sub),
                _ => 0,
            };
            tput16(pb, le, u16::from(AV_TIFF_UNDEFINED));
            tput32(pb, le, ifd_size as u32);
        } else {
            tput16(pb, le, u16::from(entry.type_));
            tput32(pb, le, entry.count);
        }
        if entry.type_ == AV_TIFF_IFD {
            tput32(pb, le, offset as u32);
            let tell2 = pb.tell() as i32;
            pb.seek(offset as i64, SEEK_SET);
            if entry.ifd_offset != 0 {
                pb.put_buffer(&entry.ifd_lead);
            }
            let ret = match &entry.value {
                ExifValue::Ifd(sub) => exif_write_ifd(pb, le, depth + 1, sub),
                _ => 0,
            };
            if ret < 0 {
                return ret;
            }
            offset = offset.wrapping_add(ret).wrapping_add(entry.ifd_offset as i32);
            pb.seek(tell2 as i64, SEEK_SET);
        } else {
            let esize = EXIF_SIZES.get(entry.type_ as usize).copied().unwrap_or(0) as usize;
            let payload_size = (entry.count as usize).wrapping_mul(esize);
            if payload_size > 4 {
                tput32(pb, le, offset as u32);
                let tell2 = pb.tell() as i32;
                pb.seek(offset as i64, SEEK_SET);
                exif_write_values(pb, le, entry);
                offset = offset.wrapping_add(payload_size as i32);
                pb.seek(tell2 as i64, SEEK_SET);
            } else {
                // Zero uninitialized excess payload values.
                pb.zero_next4();
                exif_write_values(pb, le, entry);
                pb.skip(4 - payload_size);
            }
        }
    }

    // We write 0 if this is the top-level exif IFD, indicating that there
    // are no more IFD pointers.
    tput32(pb, le, if depth != 0 { offset as u32 } else { 0 });
    offset.wrapping_sub(tell)
}

/// `av_exif_write`: serialise `ifd` into a new buffer.
pub fn av_exif_write(
    ifd: &AvExifMetadata,
    buffer: &mut Option<AVBuffer>,
    header_mode: ExifHeaderMode,
) -> i32 {
    if buffer.is_some() {
        return AVERROR_EINVAL;
    }

    let size = exif_get_ifd_size(ifd);
    let mut off = 0usize;
    let mut headsize = 8usize;
    let mut le = true;

    match header_mode {
        ExifHeaderMode::Exif00 => off = 6,
        ExifHeaderMode::TOff => off = 4,
        ExifHeaderMode::AssumeBe => {
            le = false;
            headsize = 0;
        }
        ExifHeaderMode::AssumeLe => {
            le = true;
            headsize = 0;
        }
        ExifHeaderMode::TiffHeader => {}
    }

    let total = size + off + headsize;
    let mut data = vec![0u8; total];

    if header_mode == ExifHeaderMode::Exif00 {
        data[..4].copy_from_slice(b"Exif");
        data[4] = 0;
        data[5] = 0;
    } else if header_mode == ExifHeaderMode::TOff {
        data[..4].fill(0);
    }

    let mut ifd_cur = ifd.clone();
    let mut extra_ifds: Vec<AvExifMetadata> = Vec::new();
    let mut extras = 0usize;

    {
        let mut pb = PutByteContext::new(&mut data[off..]);

        if header_mode != ExifHeaderMode::AssumeBe && header_mode != ExifHeaderMode::AssumeLe {
            // These constants are be32 in both cases.
            pb.put_be32(EXIF_II_LONG);
            tput32(&mut pb, le, 8);
        }

        let mut ret = 0;
        for i in 0..16u16 {
            let extra_tag = 0xFFFCu16 - i;
            let (r, entry) = exif_get_entry(&mut ifd_cur, extra_tag, i32::MAX);
            ret = r;
            if ret < 0 {
                break;
            }
            if ret == 0 {
                continue;
            }
            let entry = entry.expect("get_entry returned positive without an entry");
            if let ExifValue::Ifd(sub) = &entry.value {
                extra_ifds.push(sub.clone());
                extras += 1;
                ret = av_exif_remove_entry(&mut ifd_cur, extra_tag, 0);
                if ret < 0 {
                    break;
                }
            }
        }

        if ret < 0 {
            return ret;
        }

        let mut next = pb.tell() as i32;
        let ret = exif_write_ifd(&mut pb, le, 0, &ifd_cur);
        if ret < 0 {
            return ret;
        }
        next = next.wrapping_add(ret);

        for extra in &extra_ifds {
            // exif_write_ifd always writes 0 for the last IFD; overwrite it.
            pb.seek(-4, SEEK_CUR);
            tput32(&mut pb, le, next as u32);
            pb.seek(next as i64, SEEK_SET);
            let ret = exif_write_ifd(&mut pb, le, 0, extra);
            if ret < 0 {
                return ret;
            }
            next = next.wrapping_add(ret);
        }
    }

    // Extras do not contribute the initial BASE_TAG_SIZE each.
    let final_len = total.saturating_sub(BASE_TAG_SIZE * extras);
    *buffer = Some(AVBuffer::from_bytes(&data[..final_len]));
    0
}

// ---------------------------------------------------------------------------
// exif.c: parse entry point

/// `av_exif_parse_buffer`.
pub fn av_exif_parse_buffer(buf: &[u8], ifd: &mut AvExifMetadata, header_mode: ExifHeaderMode) -> i32 {
    let size = buf.len();
    if size > i32::MAX as usize {
        return AVERROR_EINVAL;
    }

    let off: usize = match header_mode {
        ExifHeaderMode::Exif00 => {
            if size < 6 {
                return rustmpeg_util::AVERROR_INVALIDDATA;
            }
            6
        }
        ExifHeaderMode::TOff => {
            if size < 4 {
                return rustmpeg_util::AVERROR_INVALIDDATA;
            }
            (u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]])).wrapping_add(4) as usize
        }
        ExifHeaderMode::TiffHeader => 0,
        ExifHeaderMode::AssumeLe | ExifHeaderMode::AssumeBe => 0,
    };

    let mut gbytes;
    let le;
    match header_mode {
        ExifHeaderMode::TiffHeader | ExifHeaderMode::TOff | ExifHeaderMode::Exif00 => {
            if size <= off {
                return rustmpeg_util::AVERROR_INVALIDDATA;
            }
            gbytes = GetByteContext::new(&buf[off..]);
            let mut ifd_offset = 0i32;
            let mut le_mut = true;
            let ret = ff_tdecode_header(&mut gbytes, &mut le_mut, &mut ifd_offset);
            if ret < 0 {
                return ret;
            }
            le = le_mut;
            gbytes.seek(ifd_offset as i64, SEEK_SET);
        }
        ExifHeaderMode::AssumeLe => {
            le = true;
            gbytes = GetByteContext::new(buf);
        }
        ExifHeaderMode::AssumeBe => {
            le = false;
            gbytes = GetByteContext::new(buf);
        }
    }

    let mut ifd_offsets = [0i32; 17];
    ifd_offsets[0] = gbytes.tell() as i32;
    let mut nb_ifds = 1usize;
    let mut entries_left = [(size / BASE_TAG_SIZE) as i32; 2];
    let mut bytes_left = [size; 2];

    let ret = exif_parse_ifd_list(
        &mut gbytes,
        le,
        0,
        &mut entries_left,
        &mut bytes_left,
        ifd,
        false,
    );
    if ret < 0 {
        return ret;
    }
    if ret == 0 {
        return gbytes.tell() as i32 + off as i32;
    }

    let mut next = ret;
    gbytes.seek(next as i64, SEEK_SET);

    let mut extra_tag = 0xFFFCu32;
    while extra_tag > 0xFFECu32 {
        let mut loops_back = false;
        for i in 0..nb_ifds {
            if ifd_offsets[i] == next {
                loops_back = true;
                break;
            }
        }
        if loops_back {
            break;
        }
        ifd_offsets[nb_ifds] = next;
        nb_ifds += 1;

        let mut extra_ifd = AvExifMetadata::default();
        let ret = exif_parse_ifd_list(
            &mut gbytes,
            le,
            0,
            &mut entries_left,
            &mut bytes_left,
            &mut extra_ifd,
            true,
        );
        if ret < 0 {
            break;
        }
        next = ret;
        gbytes.seek(next as i64, SEEK_SET);
        let ret = av_exif_set_entry(
            ifd,
            extra_tag as u16,
            AV_TIFF_IFD,
            1,
            None,
            0,
            ExifValue::Ifd(extra_ifd),
        );
        if ret < 0 || next == 0 || gbytes.bytes_left() == 0 {
            break;
        }
        extra_tag -= 1;
    }

    gbytes.tell() as i32 + off as i32
}

// ---------------------------------------------------------------------------
// exif.c: metadata dictionary

fn exif_ifd_to_dict(prefix: &[u8], ifd: &AvExifMetadata, metadata: &mut AVDictionary) -> i32 {
    for entry in &ifd.entries {
        let name = av_exif_get_tag_name(entry.id);
        let mut key: Vec<u8> = Vec::new();
        if !prefix.is_empty() {
            key.extend_from_slice(prefix);
            key.push(b'/');
        }
        match name {
            Some(n) => key.extend_from_slice(n.as_bytes()),
            None => key.extend_from_slice(format!("0x{:04X}", entry.id).as_bytes()),
        }

        let mut bp: Vec<u8> = Vec::new();
        match &entry.value {
            ExifValue::Ifd(sub) => {
                let ret = exif_ifd_to_dict(&key, sub, metadata);
                if ret < 0 {
                    return ret;
                }
                continue;
            }
            ExifValue::Uint(v) => {
                for (j, &x) in v.iter().enumerate().take(entry.count as usize) {
                    bp.extend_from_slice(column_sep(j, 8).as_bytes());
                    bp.extend_from_slice(format!("{:>7}", x as u32).as_bytes());
                }
            }
            ExifValue::Sint(v) => {
                for (j, &x) in v.iter().enumerate().take(entry.count as usize) {
                    bp.extend_from_slice(column_sep(j, 8).as_bytes());
                    bp.extend_from_slice(format!("{:>7}", x as i32).as_bytes());
                }
            }
            ExifValue::Rat(v) => {
                for (j, r) in v.iter().enumerate().take(entry.count as usize) {
                    bp.extend_from_slice(column_sep(j, 4).as_bytes());
                    bp.extend_from_slice(format!("{:>7}:{:<7}", r.num, r.den).as_bytes());
                }
            }
            ExifValue::Dbl(v) => {
                for (j, &x) in v.iter().enumerate().take(entry.count as usize) {
                    bp.extend_from_slice(column_sep(j, 4).as_bytes());
                    bp.extend_from_slice(format_g15(x).as_bytes());
                }
            }
            ExifValue::Str(v) => {
                bp.extend_from_slice(c_str(v));
            }
            ExifValue::Ubytes(v) => {
                for (j, &x) in v.iter().enumerate().take(entry.count as usize) {
                    bp.extend_from_slice(column_sep(j, 16).as_bytes());
                    bp.extend_from_slice(format!("{x:>3}").as_bytes());
                }
            }
            ExifValue::Sbytes(v) => {
                for (j, &x) in v.iter().enumerate().take(entry.count as usize) {
                    bp.extend_from_slice(column_sep(j, 16).as_bytes());
                    bp.extend_from_slice(format!("{:>3}", i32::from(x)).as_bytes());
                }
            }
            ExifValue::None => {}
        }

        metadata.set(&key, &bp);
    }

    0
}

/// `av_exif_ifd_to_dict`.
pub fn av_exif_ifd_to_dict(ifd: &AvExifMetadata, metadata: &mut AVDictionary) -> i32 {
    exif_ifd_to_dict(&[], ifd, metadata)
}

// ---------------------------------------------------------------------------
// exif.c: clone / get / set / remove

/// `av_exif_clone_ifd` (the C allocation-failure path cannot happen in Rust).
#[must_use]
pub fn av_exif_clone_ifd(ifd: &AvExifMetadata) -> AvExifMetadata {
    ifd.clone()
}

/// Path of entry indices from the top-level IFD to `id` (`None` if absent).
/// Mirrors the traversal of `exif_get_entry` (depth limiting included).
fn exif_find_path(ifd: &AvExifMetadata, id: u16, depth: i32) -> (i32, Option<Vec<usize>>) {
    let mut offset = 1i32;

    for (i, e) in ifd.entries.iter().enumerate() {
        if e.id == id {
            return (i as i32 + offset, Some(vec![i]));
        }
        if e.type_ == AV_TIFF_IFD && depth < 3 {
            if let ExifValue::Ifd(sub) = &e.value {
                let (ret, path) = exif_find_path(sub, id, depth + 1);
                if ret != 0 {
                    let code = if ret < 0 { ret } else { ret + offset };
                    let path = path.map(|mut p| {
                        p.insert(0, i);
                        p
                    });
                    return (code, path);
                }
                offset += sub.entries.len() as i32;
            }
        }
    }

    (0, None)
}

fn exif_entry_at_path<'a>(
    ifd: &'a mut AvExifMetadata,
    path: &[usize],
) -> Option<&'a mut AvExifEntry> {
    let (first, rest) = path.split_first()?;
    if rest.is_empty() {
        ifd.entries.get_mut(*first)
    } else {
        match &mut ifd.entries.get_mut(*first)?.value {
            ExifValue::Ifd(sub) => exif_entry_at_path(sub, rest),
            _ => None,
        }
    }
}

fn exif_get_entry(
    ifd: &mut AvExifMetadata,
    id: u16,
    depth: i32,
) -> (i32, Option<&mut AvExifEntry>) {
    let (code, path) = exif_find_path(ifd, id, depth);
    match path {
        Some(path) => (code, exif_entry_at_path(ifd, &path)),
        None => (code, None),
    }
}

/// `av_exif_get_entry`.
pub fn av_exif_get_entry(
    ifd: &mut AvExifMetadata,
    id: u16,
    flags: i32,
) -> (i32, Option<&mut AvExifEntry>) {
    exif_get_entry(
        ifd,
        id,
        if flags & AV_EXIF_FLAG_RECURSIVE != 0 {
            0
        } else {
            i32::MAX
        },
    )
}

/// `av_exif_set_entry`.
pub fn av_exif_set_entry(
    ifd: &mut AvExifMetadata,
    id: u16,
    type_: u8,
    count: u32,
    ifd_lead: Option<&[u8]>,
    ifd_offset: u32,
    value: ExifValue,
) -> i32 {
    if (ifd_lead.is_some() && ifd_offset == 0)
        || (ifd_lead.is_none() && ifd_offset != 0)
        || matches!(value, ExifValue::None)
        || ifd.entries.len() == 0xFFFF
    {
        return AVERROR_EINVAL;
    }

    let (ret, entry) = exif_get_entry(ifd, id, i32::MAX);
    if ret < 0 {
        return ret;
    }

    let src = AvExifEntry {
        id,
        type_,
        count,
        ifd_offset,
        ifd_lead: ifd_lead.map(<[u8]>::to_vec).unwrap_or_default(),
        value,
    };

    match entry {
        Some(entry) => *entry = src,
        None => ifd.entries.push(src),
    }
    0
}

fn exif_remove_entry(ifd: &mut AvExifMetadata, id: u16, depth: i32) -> i32 {
    let mut index: i32 = -1;
    let mut ret;

    for i in 0..ifd.entries.len() {
        if ifd.entries[i].id == id {
            index = i as i32;
            break;
        }
        if ifd.entries[i].type_ == AV_TIFF_IFD && depth < 3 {
            ret = match &mut ifd.entries[i].value {
                ExifValue::Ifd(sub) => exif_remove_entry(sub, id, depth + 1),
                _ => 0,
            };
            if ret != 0 {
                return ret;
            }
        }
    }

    if index < 0 {
        return 0;
    }
    ifd.entries.remove(index as usize);

    let count = ifd.entries.len() as i32;
    if index == count {
        return 1;
    }
    1 + (count - index)
}

/// `av_exif_remove_entry`.
pub fn av_exif_remove_entry(ifd: &mut AvExifMetadata, id: u16, flags: i32) -> i32 {
    exif_remove_entry(
        ifd,
        id,
        if flags & AV_EXIF_FLAG_RECURSIVE != 0 {
            0
        } else {
            i32::MAX
        },
    )
}

// ---------------------------------------------------------------------------
// exif.c: orientation / display matrix

const ROTATION_LUT: [[i32; 4]; 2] = [[1, 8, 3, 6], [4, 7, 2, 5]];

/// `av_exif_matrix_to_orientation`.
#[must_use]
pub fn av_exif_matrix_to_orientation(matrix: &[i32; 9]) -> i32 {
    let rotation = av_display_rotation_get(matrix);
    // Determinant.
    let vflip = (i64::from(matrix[0]) * i64::from(matrix[4])
        - i64::from(matrix[1]) * i64::from(matrix[3]))
        < 0;
    if !rotation.is_finite() {
        return 0;
    }
    let mut rot = (rotation + 0.5) as i32;
    rot = (((rot % 360) + 360) % 360) / 90;
    ROTATION_LUT[usize::from(vflip)][rot as usize]
}

/// `av_exif_orientation_to_matrix`.
pub fn av_exif_orientation_to_matrix(matrix: &mut [i32; 9], orientation: i32) -> i32 {
    match orientation {
        1 => av_display_rotation_set(matrix, 0.0),
        2 => {
            av_display_rotation_set(matrix, 0.0);
            av_display_matrix_flip(matrix, 1, 0);
        }
        3 => av_display_rotation_set(matrix, 180.0),
        4 => {
            av_display_rotation_set(matrix, 180.0);
            av_display_matrix_flip(matrix, 1, 0);
        }
        5 => {
            av_display_rotation_set(matrix, 90.0);
            av_display_matrix_flip(matrix, 1, 0);
        }
        6 => av_display_rotation_set(matrix, 90.0),
        7 => {
            av_display_rotation_set(matrix, -90.0);
            av_display_matrix_flip(matrix, 1, 0);
        }
        8 => av_display_rotation_set(matrix, -90.0),
        _ => return AVERROR_EINVAL,
    }
    0
}

fn matrix_from_bytes(data: &[u8]) -> [i32; 9] {
    let mut m = [0i32; 9];
    for (i, slot) in m.iter_mut().enumerate() {
        let o = i * 4;
        if o + 4 <= data.len() {
            *slot = i32::from_ne_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
        }
    }
    m
}

fn side_data_matrix(sd: &AVFrameSideData) -> [i32; 9] {
    matrix_from_bytes(sd.data())
}

/// `ff_exif_sanitize_ifd`.
pub fn ff_exif_sanitize_ifd(frame: &AVFrame, ifd: &mut AvExifMetadata) -> i32 {
    let sd_orient = av_frame_get_side_data(frame, frame_side_data::DISPLAYMATRIX);

    let mut orientation: u64 = 1;
    if let Some(sd) = sd_orient {
        orientation = av_exif_matrix_to_orientation(&side_data_matrix(sd)) as u64;
    }
    if orientation == 0 {
        orientation = 1;
    }

    let w = frame.width as u64;
    let h = frame.height as u64;

    let mut or_i = None;
    let mut iw_i = None;
    let mut ih_i = None;
    let mut pw_i: Option<(usize, usize)> = None;
    let mut ph_i: Option<(usize, usize)> = None;

    for i in 0..ifd.entries.len() {
        let entry = &ifd.entries[i];
        if entry.id == ORIENTATION_TAG && entry.count > 0 && entry.type_ == AV_TIFF_SHORT {
            or_i = Some(i);
            continue;
        }
        if entry.id == IMAGE_WIDTH_TAG && entry.count > 0 && entry.type_ == AV_TIFF_LONG {
            iw_i = Some(i);
            continue;
        }
        if entry.id == IMAGE_LENGTH_TAG && entry.count > 0 && entry.type_ == AV_TIFF_LONG {
            ih_i = Some(i);
            continue;
        }
        if entry.id == EXIFIFD_TAG && entry.type_ == AV_TIFF_IFD {
            if let ExifValue::Ifd(exif) = &entry.value {
                for (j, exifentry) in exif.entries.iter().enumerate() {
                    if exifentry.id == PIXEL_X_TAG
                        && exifentry.count > 0
                        && exifentry.type_ == AV_TIFF_SHORT
                    {
                        pw_i = Some((i, j));
                        continue;
                    }
                    if exifentry.id == PIXEL_Y_TAG
                        && exifentry.count > 0
                        && exifentry.type_ == AV_TIFF_SHORT
                    {
                        ph_i = Some((i, j));
                        continue;
                    }
                }
            }
        }
    }

    let mut rewrite = 0i32;

    let mut check_uint = |slot: Option<usize>, want: u64| -> bool {
        if let Some(i) = slot {
            if let ExifValue::Uint(v) = &mut ifd.entries[i].value {
                if let Some(first) = v.first_mut() {
                    if *first != want {
                        *first = want;
                        return true;
                    }
                }
            }
        }
        false
    };
    rewrite |= i32::from(check_uint(or_i, orientation));
    rewrite |= i32::from(check_uint(iw_i, w));
    rewrite |= i32::from(check_uint(ih_i, h));

    let mut check_nested = |slot: Option<(usize, usize)>, want: u64| -> bool {
        if let Some((i, j)) = slot {
            if let ExifValue::Ifd(exif) = &mut ifd.entries[i].value {
                if let ExifValue::Uint(v) = &mut exif.entries[j].value {
                    if let Some(first) = v.first_mut() {
                        if *first != want {
                            *first = want;
                            return true;
                        }
                    }
                }
            }
        }
        false
    };
    rewrite |= i32::from(check_nested(pw_i, w));
    rewrite |= i32::from(check_nested(ph_i, h));

    if or_i.is_none() && orientation != 1 {
        rewrite = 1;
        let ret = av_exif_set_entry(
            ifd,
            ORIENTATION_TAG,
            AV_TIFF_SHORT,
            1,
            None,
            0,
            ExifValue::Uint(vec![orientation]),
        );
        if ret < 0 {
            return ret;
        }
    }
    if iw_i.is_none() && w != 0 {
        rewrite = 1;
        let ret = av_exif_set_entry(
            ifd,
            IMAGE_WIDTH_TAG,
            AV_TIFF_LONG,
            1,
            None,
            0,
            ExifValue::Uint(vec![w]),
        );
        if ret < 0 {
            return ret;
        }
    }
    if ih_i.is_none() && h != 0 {
        rewrite = 1;
        let ret = av_exif_set_entry(
            ifd,
            IMAGE_LENGTH_TAG,
            AV_TIFF_LONG,
            1,
            None,
            0,
            ExifValue::Uint(vec![h]),
        );
        if ret < 0 {
            return ret;
        }
    }
    if (pw_i.is_none() && w != 0 && w <= 0xFFFF) || (ph_i.is_none() && h != 0 && h <= 0xFFFF) {
        rewrite = 1;
        let mut exif_idx = ifd.entries.iter().position(|e| e.id == EXIFIFD_TAG);
        if exif_idx.is_none() {
            let ret = av_exif_set_entry(
                ifd,
                EXIFIFD_TAG,
                AV_TIFF_IFD,
                1,
                None,
                0,
                ExifValue::Ifd(AvExifMetadata::default()),
            );
            if ret < 0 {
                return ret;
            }
            exif_idx = Some(ifd.entries.len() - 1);
        }
        let exif = match &mut ifd.entries[exif_idx.unwrap()].value {
            ExifValue::Ifd(sub) => sub,
            _ => return 0,
        };
        if pw_i.is_none() && w != 0 && w <= 0xFFFF {
            let ret = av_exif_set_entry(
                exif,
                PIXEL_X_TAG,
                AV_TIFF_SHORT,
                1,
                None,
                0,
                ExifValue::Uint(vec![w]),
            );
            if ret < 0 {
                return ret;
            }
        }
        if ph_i.is_none() && h != 0 && h <= 0xFFFF {
            let ret = av_exif_set_entry(
                exif,
                PIXEL_Y_TAG,
                AV_TIFF_SHORT,
                1,
                None,
                0,
                ExifValue::Uint(vec![h]),
            );
            if ret < 0 {
                return ret;
            }
        }
    }

    rewrite
}

/// `ff_exif_get_buffer`.
pub fn ff_exif_get_buffer(
    frame: &AVFrame,
    buffer_ptr: &mut Option<AVBuffer>,
    header_mode: ExifHeaderMode,
) -> i32 {
    if buffer_ptr.is_some() {
        return AVERROR_EINVAL;
    }

    let sd_exif = av_frame_get_side_data(frame, frame_side_data::EXIF).cloned();
    if sd_exif.is_none()
        && av_frame_get_side_data(frame, frame_side_data::DISPLAYMATRIX).is_none()
    {
        return 0;
    }

    let mut ifd = AvExifMetadata::default();
    if let Some(sd) = &sd_exif {
        let ret = av_exif_parse_buffer(sd.data(), &mut ifd, ExifHeaderMode::TiffHeader);
        if ret < 0 {
            return ret;
        }
    }

    let rewrite = ff_exif_sanitize_ifd(frame, &mut ifd);
    if rewrite < 0 {
        return rewrite;
    }

    let rewrite = i32::from(
        (rewrite != 0 || header_mode != ExifHeaderMode::TiffHeader) && !ifd.entries.is_empty(),
    );

    if rewrite != 0 {
        let ret = av_exif_write(&ifd, buffer_ptr, header_mode);
        if ret < 0 {
            return ret;
        }
    } else if let Some(sd) = &sd_exif {
        *buffer_ptr = Some(sd.buf.clone());
    }

    i32::from(rewrite != 0 || sd_exif.is_some())
}

