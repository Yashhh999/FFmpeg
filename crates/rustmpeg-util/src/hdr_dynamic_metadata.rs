//! `libavutil/hdr_dynamic_metadata.c` (release/9.1) port: HDR10+
//! (SMPTE ST 2094-40) and SMPTE ST 2094-50 Application 5 dynamic metadata,
//! including their ITU-T T.35 serializers/parsers.
//!
//! API mapping vs the C header:
//! * `AVHDRPlusPercentile`, `AVHDRPlusColorTransformParams`,
//!   `AVDynamicHDRPlus` and `AVDynamicHDRSmpte2094App5` are `#[repr(C)]`
//!   with the exact C field order and types; their `SIZE` constants are the
//!   C `sizeof` values on the oracle.
//! * `av_dynamic_hdr_plus_alloc(size_t *size)` /
//!   `av_dynamic_hdr_smpte2094_app5_alloc(size_t *size)` keep the `size`
//!   out-parameter as `Option<&mut usize>` (set to 0 when the modelled
//!   `av_mallocz` fails).
//! * `s` parameters of the `*_from_t35`/`*_to_t35` functions are
//!   `Option<&mut ...>` / `Option<&...>` because C documents and tests a
//!   NULL pointer as `AVERROR(EINVAL)`.
//! * `to_t35`'s `uint8_t **data` becomes `Option<&mut Option<Vec<u8>>>`,
//!   keeping the three C modes: `None` (size query), `Some(&mut None)`
//!   (allocate), `Some(&mut Some(buf))` (fill a caller buffer; the `size`
//!   value is the capacity). `size_t *size` is `Option<&mut usize>`.
//! * `create_side_data()` returns the newly-created [`AVFrameSideData`]
//!   (the C function returns a pointer to its payload; the payload bytes are
//!   reached through `side_data.buf`).
//!
//! The bit reader/writer follow `libavcodec/get_bits.h` / `put_bits.h`
//! (MSB-first; the padded input buffer supplies zero bits past the end, and
//! `flush_put_bits()` zero-pads to a byte boundary). All structs also have
//! `from_bytes` / `write_to` codecs for the exact native-endian C layout.
//!
//! Limits: `to_t35()` divides by the rational denominators exactly like C.
//! A zero denominator is undefined behavior in C (usually SIGFPE) and
//! panics in Rust; `put_bits()` uses `wrapping_shl` where C's shift could
//! exceed the word width (UB). `to_t35()` asserts the computed payload fits
//! `AV_HDR_PLUS_MAX_PAYLOAD_SIZE`, matching the C `av_assert0()`.

use crate::error::{averror, AVERROR_BUFFER_TOO_SMALL, AVERROR_INVALIDDATA};
use crate::frame::{av_frame_new_side_data, frame_side_data, AVFrame, AVFrameSideData};
use crate::mem::{av_malloc, av_max_alloc_get};
use crate::rational::AVRational;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h): zero padding the
/// bitstream reader may overread.
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `AV_HDR_PLUS_MAX_PAYLOAD_SIZE` (hdr_dynamic_metadata.h).
pub const AV_HDR_PLUS_MAX_PAYLOAD_SIZE: usize = 907;

/// `enum AVHDRPlusOverlapProcessOption` (hdr_dynamic_metadata.h).
pub mod hdr_plus_overlap {
    /// `AV_HDR_PLUS_OVERLAP_PROCESS_WEIGHTED_AVERAGING`.
    pub const WEIGHTED_AVERAGING: i32 = 0;
    /// `AV_HDR_PLUS_OVERLAP_PROCESS_LAYERING`.
    pub const LAYERING: i32 = 1;
}

// ------------------------------------------------------ bit reader/writer

/// `GetBitContext` (get_bits.h), MSB-first, index in bits.
struct GetBitContext<'a> {
    buffer: &'a [u8],
    size_in_bits: i64,
    index: i64,
}

impl<'a> GetBitContext<'a> {
    /// `init_get_bits8()`: `AVERROR(EINVAL)` when `byte_size` is too large.
    fn init(buffer: &'a [u8], byte_size: usize) -> Result<Self, i32> {
        if byte_size > i32::MAX as usize / 8 {
            return Err(averror(22));
        }
        Ok(Self {
            buffer,
            size_in_bits: byte_size as i64 * 8,
            index: 0,
        })
    }

    /// `get_bits_left()`.
    fn get_bits_left(&self) -> i64 {
        self.size_in_bits - self.index
    }

    /// One raw bit; reads a zero past the end like the padded input buffer.
    fn bit(&mut self) -> u32 {
        let byte = self.index >> 3;
        let v = if (byte as usize) < self.buffer.len() {
            (self.buffer[byte as usize] >> (7 - (self.index & 7))) & 1
        } else {
            0
        };
        self.index += 1;
        u32::from(v)
    }

    /// `get_bits()` (classic MSB-first reader).
    fn get_bits(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.bit();
        }
        v
    }

    /// `get_bits1()`.
    fn get_bits1(&mut self) -> u32 {
        self.bit()
    }

    /// `get_bits_long()` (`MIN_CACHE_BITS` = 25).
    fn get_bits_long(&mut self, n: u32) -> u32 {
        if n == 0 {
            0
        } else if n <= 25 {
            self.get_bits(n)
        } else {
            let ret = self.get_bits(16) << (n - 16);
            ret | self.get_bits(n - 16)
        }
    }
}

/// `PutBitContext` (put_bits.h): the classic 32-bit cache writer.
struct PutBitContext {
    buf: Vec<u8>,
    bit_buf: u32,
    bit_left: i32,
    ptr: usize,
}

impl PutBitContext {
    /// `init_put_bits()`.
    fn init(size: usize) -> Self {
        Self {
            buf: vec![0u8; size],
            bit_buf: 0,
            bit_left: 32,
            ptr: 0,
        }
    }

    /// `put_bits()`: write the low `n` bits of `value`, MSB first.
    fn put_bits(&mut self, n: i32, value: u32) {
        let n = n as u32;
        let mut bit_buf = self.bit_buf;
        let mut bit_left = self.bit_left;
        if (n as i32) < bit_left {
            bit_buf = bit_buf.wrapping_shl(n) | value;
            bit_left -= n as i32;
        } else {
            bit_buf = bit_buf.wrapping_shl(bit_left as u32);
            bit_buf |= value >> (n as i32 - bit_left);
            self.buf[self.ptr..self.ptr + 4].copy_from_slice(&bit_buf.to_be_bytes());
            self.ptr += 4;
            bit_left += 32 - n as i32;
            bit_buf = value;
        }
        self.bit_buf = bit_buf;
        self.bit_left = bit_left;
    }

    /// `flush_put_bits()`: zero-pad the last byte and return the payload.
    fn flush_put_bits(&mut self) {
        while self.bit_left < 32 {
            self.bit_buf = self.bit_buf.wrapping_shl(self.bit_left as u32);
            while self.bit_left < 32 {
                self.buf[self.ptr] = (self.bit_buf >> 24) as u8;
                self.ptr += 1;
                self.bit_buf = self.bit_buf.wrapping_shl(8);
                self.bit_left += 8;
            }
            self.bit_left = 32;
            self.bit_buf = 0;
        }
    }
}

// ---------------------------------------------------------------- structs

/// `AVHDRPlusPercentile` (hdr_dynamic_metadata.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVHDRPlusPercentile {
    /// Percentage value in the range 0..100.
    pub percentage: u8,
    /// Linearized maxRGB value at the percentile.
    pub percentile: AVRational,
}

/// `AVHDRPlusColorTransformParams` (hdr_dynamic_metadata.h): color
/// transform parameters at one processing window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVHDRPlusColorTransformParams {
    /// Relative x coordinate of the top-left pixel of the window.
    pub window_upper_left_corner_x: AVRational,
    /// Relative y coordinate of the top-left pixel of the window.
    pub window_upper_left_corner_y: AVRational,
    /// Relative x coordinate of the bottom-right pixel of the window.
    pub window_lower_right_corner_x: AVRational,
    /// Relative y coordinate of the bottom-right pixel of the window.
    pub window_lower_right_corner_y: AVRational,
    /// x coordinate of the ellipse center.
    pub center_of_ellipse_x: u16,
    /// y coordinate of the ellipse center.
    pub center_of_ellipse_y: u16,
    /// Clockwise rotation angle of the ellipses.
    pub rotation_angle: u8,
    /// Semi-major axis of the internal ellipse.
    pub semimajor_axis_internal_ellipse: u16,
    /// Semi-major axis of the external ellipse.
    pub semimajor_axis_external_ellipse: u16,
    /// Semi-minor axis of the external ellipse.
    pub semiminor_axis_external_ellipse: u16,
    /// `enum AVHDRPlusOverlapProcessOption`.
    pub overlap_process_option: i32,
    /// Maximum of the linearized RGB components (r, g, b).
    pub maxscl: [AVRational; 3],
    /// Average of the linearized maxRGB values.
    pub average_maxrgb: AVRational,
    /// Number of distribution maxRGB percentiles (max 15).
    pub num_distribution_maxrgb_percentiles: u8,
    /// Linearized maxRGB values at given percentiles.
    pub distribution_maxrgb: [AVHDRPlusPercentile; 15],
    /// Fraction of selected pixels containing the brightest pixel.
    pub fraction_bright_pixels: AVRational,
    /// Tone mapping metadata present.
    pub tone_mapping_flag: u8,
    /// x coordinate of the knee point (multiples of 1/4095).
    pub knee_point_x: AVRational,
    /// y coordinate of the knee point (multiples of 1/4095).
    pub knee_point_y: AVRational,
    /// Number of intermediate bezier anchors (max 15).
    pub num_bezier_curve_anchors: u8,
    /// The bezier anchors (multiples of 1/1023).
    pub bezier_curve_anchors: [AVRational; 15],
    /// Color saturation metadata present.
    pub color_saturation_mapping_flag: u8,
    /// Color saturation gain (multiples of 1/8).
    pub color_saturation_weight: AVRational,
}

/// `AVDynamicHDRPlus` (hdr_dynamic_metadata.h): SMPTE ST 2094-40
/// application 4 metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDynamicHDRPlus {
    /// Country code (0xB5).
    pub itu_t_t35_country_code: u8,
    /// Application version.
    pub application_version: u8,
    /// Number of processing windows (1..3).
    pub num_windows: u8,
    /// Color transform parameters per processing window.
    pub params: [AVHDRPlusColorTransformParams; 3],
    /// Nominal maximum display luminance (0.0001 cd/m^2).
    pub targeted_system_display_maximum_luminance: AVRational,
    /// Reserved flag.
    pub targeted_system_display_actual_peak_luminance_flag: u8,
    /// Rows of the targeted peak-luminance matrix (2..25).
    pub num_rows_targeted_system_display_actual_peak_luminance: u8,
    /// Columns of the targeted peak-luminance matrix (2..25).
    pub num_cols_targeted_system_display_actual_peak_luminance: u8,
    /// Normalized targeted display peak luminance.
    pub targeted_system_display_actual_peak_luminance: [[AVRational; 25]; 25],
    /// Reserved flag.
    pub mastering_display_actual_peak_luminance_flag: u8,
    /// Rows of the mastering peak-luminance matrix (2..25).
    pub num_rows_mastering_display_actual_peak_luminance: u8,
    /// Columns of the mastering peak-luminance matrix (2..25).
    pub num_cols_mastering_display_actual_peak_luminance: u8,
    /// Normalized mastering display peak luminance.
    pub mastering_display_actual_peak_luminance: [[AVRational; 25]; 25],
}

/// `AVDynamicHDRSmpte2094App5` (hdr_dynamic_metadata.h): SMPTE ST 2094-50
/// Application 5 metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVDynamicHDRSmpte2094App5 {
    /// Application version (3 bits).
    pub application_version: u8,
    /// Minimum application version (3 bits).
    pub minimum_application_version: u8,
    /// Custom HDR reference white present.
    pub has_custom_hdr_reference_white_flag: u8,
    /// Adaptive tone mapping present.
    pub has_adaptive_tone_map_flag: u8,
    /// HDR reference white.
    pub hdr_reference_white: u16,
    /// Baseline HDR headroom.
    pub baseline_hdr_headroom: u16,
    /// Use reference white tone mapping.
    pub use_reference_white_tone_mapping_flag: u8,
    /// Number of alternate images (max 4).
    pub num_alternate_images: u8,
    /// Gain application space chromaticities flag.
    pub gain_application_space_chromaticities_flag: u8,
    /// Common component mixing parameters.
    pub has_common_component_mix_params_flag: u8,
    /// Common curve parameters.
    pub has_common_curve_params_flag: u8,
    /// Gain application space chromaticities (8 x 16 bits).
    pub gain_application_space_chromaticities: [u16; 8],
    /// Alternate HDR headrooms.
    pub alternate_hdr_headrooms: [u16; 4],
    /// Component mixing type per alternate image.
    pub component_mixing_type: [u8; 4],
    /// Component mixing coefficient present per image/coefficient.
    pub has_component_mixing_coefficient_flag: [[u8; 6]; 4],
    /// Component mixing coefficients.
    pub component_mixing_coefficient: [[u16; 6]; 4],
    /// Number of gain curve control points minus one.
    pub gain_curve_num_control_points_minus_1: [u8; 4],
    /// Gain curve uses pchip slope.
    pub gain_curve_use_pchip_slope_flag: [u8; 4],
    /// Gain curve control point x coordinates.
    pub gain_curve_control_points_x: [[u16; 32]; 4],
    /// Gain curve control point y coordinates.
    pub gain_curve_control_points_y: [[u16; 32]; 4],
    /// Gain curve control point theta values.
    pub gain_curve_control_points_theta: [[u16; 32]; 4],
}

/// `sizeof(AVHDRPlusPercentile)`.
pub const AVHDRPLUSPERCENTILE_SIZE: usize = std::mem::size_of::<AVHDRPlusPercentile>();
/// `sizeof(AVHDRPlusColorTransformParams)`.
pub const AVHDRPLUSCOLORTRANSFORMPARAMS_SIZE: usize =
    std::mem::size_of::<AVHDRPlusColorTransformParams>();
/// `sizeof(AVDynamicHDRPlus)`.
pub const AVDYNAMICHDRPLUS_SIZE: usize = std::mem::size_of::<AVDynamicHDRPlus>();
/// `sizeof(AVDynamicHDRSmpte2094App5)`.
pub const AVDYNAMICHDRSMPTE2094APP5_SIZE: usize = std::mem::size_of::<AVDynamicHDRSmpte2094App5>();

// ------------------------------------------------------- byte layout codec
//
// Side data payloads are byte buffers in this crate. The cursor keeps the
// native alignment of every C field type, reproducing the exact
// `#[repr(C)]` offsets.

struct Reader<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0 }
    }
    fn align(&mut self, a: usize) {
        self.pos = (self.pos + a - 1) & !(a - 1);
    }
    fn u8(&mut self) -> u8 {
        let v = self.src[self.pos];
        self.pos += 1;
        v
    }
    fn u16(&mut self) -> u16 {
        self.align(2);
        let v = u16::from_ne_bytes(self.src[self.pos..self.pos + 2].try_into().expect("2 bytes"));
        self.pos += 2;
        v
    }
    fn i32(&mut self) -> i32 {
        self.align(4);
        let v = i32::from_ne_bytes(self.src[self.pos..self.pos + 4].try_into().expect("4 bytes"));
        self.pos += 4;
        v
    }
    fn q(&mut self) -> AVRational {
        self.align(4);
        let num = i32::from_ne_bytes(self.src[self.pos..self.pos + 4].try_into().expect("4 bytes"));
        let den =
            i32::from_ne_bytes(self.src[self.pos + 4..self.pos + 8].try_into().expect("4 bytes"));
        self.pos += 8;
        AVRational::new(num, den)
    }
}

struct Writer<'a> {
    dst: &'a mut [u8],
    pos: usize,
}

impl<'a> Writer<'a> {
    fn new(dst: &'a mut [u8]) -> Self {
        Self { dst, pos: 0 }
    }
    fn align(&mut self, a: usize) {
        self.pos = (self.pos + a - 1) & !(a - 1);
    }
    fn u8(&mut self, v: u8) {
        self.dst[self.pos] = v;
        self.pos += 1;
    }
    fn u16(&mut self, v: u16) {
        self.align(2);
        self.dst[self.pos..self.pos + 2].copy_from_slice(&v.to_ne_bytes());
        self.pos += 2;
    }
    fn i32(&mut self, v: i32) {
        self.align(4);
        self.dst[self.pos..self.pos + 4].copy_from_slice(&v.to_ne_bytes());
        self.pos += 4;
    }
    fn q(&mut self, v: AVRational) {
        self.align(4);
        self.dst[self.pos..self.pos + 4].copy_from_slice(&v.num.to_ne_bytes());
        self.dst[self.pos + 4..self.pos + 8].copy_from_slice(&v.den.to_ne_bytes());
        self.pos += 8;
    }
}

impl AVHDRPlusPercentile {
    /// `sizeof(AVHDRPlusPercentile)`.
    pub const SIZE: usize = AVHDRPLUSPERCENTILE_SIZE;

    fn read(r: &mut Reader) -> Self {
        Self {
            percentage: r.u8(),
            percentile: r.q(),
        }
    }

    fn write(&self, w: &mut Writer) {
        w.u8(self.percentage);
        w.q(self.percentile);
    }

    /// Decode from a payload (native endian, exact C layout).
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let mut r = Reader::new(src);
        let v = Self::read(&mut r);
        debug_assert_eq!(r.pos, Self::SIZE);
        Some(v)
    }

    /// Encode into a payload (native endian, exact C layout).
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        let mut w = Writer::new(dst);
        self.write(&mut w);
        debug_assert_eq!(w.pos, Self::SIZE);
        true
    }

    /// [`Self::write_to`] into a fresh buffer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; Self::SIZE];
        assert!(self.write_to(&mut out));
        out
    }
}

impl AVHDRPlusColorTransformParams {
    /// `sizeof(AVHDRPlusColorTransformParams)`.
    pub const SIZE: usize = AVHDRPLUSCOLORTRANSFORMPARAMS_SIZE;

    fn read(r: &mut Reader) -> Self {
        let mut s = Self {
            window_upper_left_corner_x: r.q(),
            window_upper_left_corner_y: r.q(),
            window_lower_right_corner_x: r.q(),
            window_lower_right_corner_y: r.q(),
            center_of_ellipse_x: r.u16(),
            center_of_ellipse_y: r.u16(),
            rotation_angle: r.u8(),
            semimajor_axis_internal_ellipse: r.u16(),
            semimajor_axis_external_ellipse: r.u16(),
            semiminor_axis_external_ellipse: r.u16(),
            overlap_process_option: r.i32(),
            maxscl: [AVRational::default(); 3],
            average_maxrgb: AVRational::default(),
            num_distribution_maxrgb_percentiles: 0,
            distribution_maxrgb: [AVHDRPlusPercentile::default(); 15],
            fraction_bright_pixels: AVRational::default(),
            tone_mapping_flag: 0,
            knee_point_x: AVRational::default(),
            knee_point_y: AVRational::default(),
            num_bezier_curve_anchors: 0,
            bezier_curve_anchors: [AVRational::default(); 15],
            color_saturation_mapping_flag: 0,
            color_saturation_weight: AVRational::default(),
        };
        for v in &mut s.maxscl {
            *v = r.q();
        }
        s.average_maxrgb = r.q();
        s.num_distribution_maxrgb_percentiles = r.u8();
        // The C array member is 4-byte aligned; the preceding uint8_t is not
        // the start of the array.
        r.align(4);
        for p in &mut s.distribution_maxrgb {
            *p = AVHDRPlusPercentile::read(r);
        }
        s.fraction_bright_pixels = r.q();
        s.tone_mapping_flag = r.u8();
        s.knee_point_x = r.q();
        s.knee_point_y = r.q();
        s.num_bezier_curve_anchors = r.u8();
        for a in &mut s.bezier_curve_anchors {
            *a = r.q();
        }
        s.color_saturation_mapping_flag = r.u8();
        s.color_saturation_weight = r.q();
        s
    }

    fn write(&self, w: &mut Writer) {
        w.q(self.window_upper_left_corner_x);
        w.q(self.window_upper_left_corner_y);
        w.q(self.window_lower_right_corner_x);
        w.q(self.window_lower_right_corner_y);
        w.u16(self.center_of_ellipse_x);
        w.u16(self.center_of_ellipse_y);
        w.u8(self.rotation_angle);
        w.u16(self.semimajor_axis_internal_ellipse);
        w.u16(self.semimajor_axis_external_ellipse);
        w.u16(self.semiminor_axis_external_ellipse);
        w.i32(self.overlap_process_option);
        for v in &self.maxscl {
            w.q(*v);
        }
        w.q(self.average_maxrgb);
        w.u8(self.num_distribution_maxrgb_percentiles);
        w.align(4);
        for p in &self.distribution_maxrgb {
            p.write(w);
        }
        w.q(self.fraction_bright_pixels);
        w.u8(self.tone_mapping_flag);
        w.q(self.knee_point_x);
        w.q(self.knee_point_y);
        w.u8(self.num_bezier_curve_anchors);
        for a in &self.bezier_curve_anchors {
            w.q(*a);
        }
        w.u8(self.color_saturation_mapping_flag);
        w.q(self.color_saturation_weight);
    }

    /// Decode from a payload (native endian, exact C layout).
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let mut r = Reader::new(src);
        let v = Self::read(&mut r);
        debug_assert_eq!(r.pos, Self::SIZE);
        Some(v)
    }

    /// Encode into a payload (native endian, exact C layout).
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        let mut w = Writer::new(dst);
        self.write(&mut w);
        debug_assert_eq!(w.pos, Self::SIZE);
        true
    }

    /// [`Self::write_to`] into a fresh buffer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; Self::SIZE];
        assert!(self.write_to(&mut out));
        out
    }
}

impl AVDynamicHDRPlus {
    /// `sizeof(AVDynamicHDRPlus)`.
    pub const SIZE: usize = AVDYNAMICHDRPLUS_SIZE;

    fn read(r: &mut Reader) -> Self {
        let mut s = Self {
            itu_t_t35_country_code: r.u8(),
            application_version: r.u8(),
            num_windows: r.u8(),
            params: [AVHDRPlusColorTransformParams::default(); 3],
            targeted_system_display_maximum_luminance: AVRational::default(),
            targeted_system_display_actual_peak_luminance_flag: 0,
            num_rows_targeted_system_display_actual_peak_luminance: 0,
            num_cols_targeted_system_display_actual_peak_luminance: 0,
            targeted_system_display_actual_peak_luminance: [[AVRational::default(); 25]; 25],
            mastering_display_actual_peak_luminance_flag: 0,
            num_rows_mastering_display_actual_peak_luminance: 0,
            num_cols_mastering_display_actual_peak_luminance: 0,
            mastering_display_actual_peak_luminance: [[AVRational::default(); 25]; 25],
        };
        for p in &mut s.params {
            *p = AVHDRPlusColorTransformParams::read(r);
        }
        s.targeted_system_display_maximum_luminance = r.q();
        s.targeted_system_display_actual_peak_luminance_flag = r.u8();
        s.num_rows_targeted_system_display_actual_peak_luminance = r.u8();
        s.num_cols_targeted_system_display_actual_peak_luminance = r.u8();
        r.align(4);
        for row in &mut s.targeted_system_display_actual_peak_luminance {
            for v in row {
                *v = r.q();
            }
        }
        s.mastering_display_actual_peak_luminance_flag = r.u8();
        s.num_rows_mastering_display_actual_peak_luminance = r.u8();
        s.num_cols_mastering_display_actual_peak_luminance = r.u8();
        r.align(4);
        for row in &mut s.mastering_display_actual_peak_luminance {
            for v in row {
                *v = r.q();
            }
        }
        s
    }

    fn write(&self, w: &mut Writer) {
        w.u8(self.itu_t_t35_country_code);
        w.u8(self.application_version);
        w.u8(self.num_windows);
        for p in &self.params {
            p.write(w);
        }
        w.q(self.targeted_system_display_maximum_luminance);
        w.u8(self.targeted_system_display_actual_peak_luminance_flag);
        w.u8(self.num_rows_targeted_system_display_actual_peak_luminance);
        w.u8(self.num_cols_targeted_system_display_actual_peak_luminance);
        w.align(4);
        for row in &self.targeted_system_display_actual_peak_luminance {
            for v in row {
                w.q(*v);
            }
        }
        w.u8(self.mastering_display_actual_peak_luminance_flag);
        w.u8(self.num_rows_mastering_display_actual_peak_luminance);
        w.u8(self.num_cols_mastering_display_actual_peak_luminance);
        w.align(4);
        for row in &self.mastering_display_actual_peak_luminance {
            for v in row {
                w.q(*v);
            }
        }
    }

    /// Decode from a payload (native endian, exact C layout).
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let mut r = Reader::new(src);
        let v = Self::read(&mut r);
        debug_assert_eq!(r.pos, Self::SIZE);
        Some(v)
    }

    /// Encode into a payload (native endian, exact C layout).
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        let mut w = Writer::new(dst);
        self.write(&mut w);
        debug_assert_eq!(w.pos, Self::SIZE);
        true
    }

    /// [`Self::write_to`] into a fresh buffer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; Self::SIZE];
        assert!(self.write_to(&mut out));
        out
    }
}

impl AVDynamicHDRSmpte2094App5 {
    /// `sizeof(AVDynamicHDRSmpte2094App5)`.
    pub const SIZE: usize = AVDYNAMICHDRSMPTE2094APP5_SIZE;

    fn read(r: &mut Reader) -> Self {
        let mut s = Self {
            application_version: r.u8(),
            minimum_application_version: r.u8(),
            has_custom_hdr_reference_white_flag: r.u8(),
            has_adaptive_tone_map_flag: r.u8(),
            hdr_reference_white: r.u16(),
            baseline_hdr_headroom: r.u16(),
            use_reference_white_tone_mapping_flag: r.u8(),
            num_alternate_images: r.u8(),
            gain_application_space_chromaticities_flag: r.u8(),
            has_common_component_mix_params_flag: r.u8(),
            has_common_curve_params_flag: r.u8(),
            gain_application_space_chromaticities: [0; 8],
            alternate_hdr_headrooms: [0; 4],
            component_mixing_type: [0; 4],
            has_component_mixing_coefficient_flag: [[0; 6]; 4],
            component_mixing_coefficient: [[0; 6]; 4],
            gain_curve_num_control_points_minus_1: [0; 4],
            gain_curve_use_pchip_slope_flag: [0; 4],
            gain_curve_control_points_x: [[0; 32]; 4],
            gain_curve_control_points_y: [[0; 32]; 4],
            gain_curve_control_points_theta: [[0; 32]; 4],
        };
        for v in &mut s.gain_application_space_chromaticities {
            *v = r.u16();
        }
        for v in &mut s.alternate_hdr_headrooms {
            *v = r.u16();
        }
        for v in &mut s.component_mixing_type {
            *v = r.u8();
        }
        for row in &mut s.has_component_mixing_coefficient_flag {
            for v in row {
                *v = r.u8();
            }
        }
        for row in &mut s.component_mixing_coefficient {
            for v in row {
                *v = r.u16();
            }
        }
        for v in &mut s.gain_curve_num_control_points_minus_1 {
            *v = r.u8();
        }
        for v in &mut s.gain_curve_use_pchip_slope_flag {
            *v = r.u8();
        }
        for row in &mut s.gain_curve_control_points_x {
            for v in row {
                *v = r.u16();
            }
        }
        for row in &mut s.gain_curve_control_points_y {
            for v in row {
                *v = r.u16();
            }
        }
        for row in &mut s.gain_curve_control_points_theta {
            for v in row {
                *v = r.u16();
            }
        }
        s
    }

    fn write(&self, w: &mut Writer) {
        w.u8(self.application_version);
        w.u8(self.minimum_application_version);
        w.u8(self.has_custom_hdr_reference_white_flag);
        w.u8(self.has_adaptive_tone_map_flag);
        w.u16(self.hdr_reference_white);
        w.u16(self.baseline_hdr_headroom);
        w.u8(self.use_reference_white_tone_mapping_flag);
        w.u8(self.num_alternate_images);
        w.u8(self.gain_application_space_chromaticities_flag);
        w.u8(self.has_common_component_mix_params_flag);
        w.u8(self.has_common_curve_params_flag);
        for v in &self.gain_application_space_chromaticities {
            w.u16(*v);
        }
        for v in &self.alternate_hdr_headrooms {
            w.u16(*v);
        }
        for v in &self.component_mixing_type {
            w.u8(*v);
        }
        for row in &self.has_component_mixing_coefficient_flag {
            for v in row {
                w.u8(*v);
            }
        }
        for row in &self.component_mixing_coefficient {
            for v in row {
                w.u16(*v);
            }
        }
        for v in &self.gain_curve_num_control_points_minus_1 {
            w.u8(*v);
        }
        for v in &self.gain_curve_use_pchip_slope_flag {
            w.u8(*v);
        }
        for row in &self.gain_curve_control_points_x {
            for v in row {
                w.u16(*v);
            }
        }
        for row in &self.gain_curve_control_points_y {
            for v in row {
                w.u16(*v);
            }
        }
        for row in &self.gain_curve_control_points_theta {
            for v in row {
                w.u16(*v);
            }
        }
    }

    /// Decode from a payload (native endian, exact C layout).
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let mut r = Reader::new(src);
        let v = Self::read(&mut r);
        debug_assert_eq!(r.pos, Self::SIZE);
        Some(v)
    }

    /// Encode into a payload (native endian, exact C layout).
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        let mut w = Writer::new(dst);
        self.write(&mut w);
        debug_assert_eq!(w.pos, Self::SIZE);
        true
    }

    /// [`Self::write_to`] into a fresh buffer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; Self::SIZE];
        assert!(self.write_to(&mut out));
        out
    }
}

// ------------------------------------------------------- HDR10+ functions

/// `luminance_den` (hdr_dynamic_metadata.c: `static const int64_t`).
const LUMINANCE_DEN: i64 = 1;
/// `peak_luminance_den` (`static const int32_t`).
const PEAK_LUMINANCE_DEN: i32 = 15;
/// `rgb_den` (`static const int64_t`).
const RGB_DEN: i64 = 100_000;
/// `fraction_pixel_den`.
const FRACTION_PIXEL_DEN: i32 = 1000;
/// `knee_point_den`.
const KNEE_POINT_DEN: i32 = 4095;
/// `bezier_anchor_den`.
const BEZIER_ANCHOR_DEN: i32 = 1023;
/// `saturation_weight_den`.
const SATURATION_WEIGHT_DEN: i32 = 8;

/// `av_dynamic_hdr_plus_alloc()`.
pub fn av_dynamic_hdr_plus_alloc(size: Option<&mut usize>) -> Option<AVDynamicHDRPlus> {
    let ok = av_max_alloc_get() >= AVDYNAMICHDRPLUS_SIZE;
    if let Some(size) = size {
        *size = if ok { AVDYNAMICHDRPLUS_SIZE } else { 0 };
    }
    if !ok {
        return None;
    }
    Some(AVDynamicHDRPlus::default())
}

/// `av_dynamic_hdr_plus_create_side_data()`.
pub fn av_dynamic_hdr_plus_create_side_data(frame: &mut AVFrame) -> Option<&mut AVFrameSideData> {
    if av_max_alloc_get() < AVDYNAMICHDRPLUS_SIZE {
        return None;
    }
    let side_data = av_frame_new_side_data(
        frame,
        frame_side_data::DYNAMIC_HDR_PLUS,
        AVDYNAMICHDRPLUS_SIZE,
    )?;
    // C: memset(side_data->data, 0, sizeof(AVDynamicHDRPlus)).
    side_data.buf.make_mut().fill(0);
    Some(side_data)
}

/// `av_dynamic_hdr_plus_from_t35()`: parse a T.35 payload (application mode
/// first) into `s`. Returns 0 or an `AVERROR`.
pub fn av_dynamic_hdr_plus_from_t35(s: Option<&mut AVDynamicHDRPlus>, data: &[u8]) -> i32 {
    let Some(s) = s else {
        return averror(22); // EINVAL
    };
    let size = data.len();
    if size > AV_HDR_PLUS_MAX_PAYLOAD_SIZE {
        return averror(22); // EINVAL
    }

    // padded_buf[907 + 64], zero padding after the payload.
    let mut padded_buf = [0u8; AV_HDR_PLUS_MAX_PAYLOAD_SIZE + AV_INPUT_BUFFER_PADDING_SIZE];
    padded_buf[..size].copy_from_slice(data);

    let mut gb = match GetBitContext::init(&padded_buf[..], size) {
        Ok(gb) => gb,
        Err(ret) => return ret,
    };

    if gb.get_bits_left() < 10 {
        return AVERROR_INVALIDDATA;
    }

    s.application_version = gb.get_bits(8) as u8;
    s.num_windows = gb.get_bits(2) as u8;

    if !(1..=3).contains(&s.num_windows) {
        return AVERROR_INVALIDDATA;
    }

    if gb.get_bits_left() < ((19 * 8 + 1) * (s.num_windows as i64 - 1)) {
        return AVERROR_INVALIDDATA;
    }

    for w in 1..s.num_windows as usize {
        // The corners are set to absolute coordinates here. They should be
        // converted to the relative coordinates (in [0, 1]) in the decoder.
        let params = &mut s.params[w];
        params.window_upper_left_corner_x = AVRational::new(gb.get_bits(16) as i32, 1);
        params.window_upper_left_corner_y = AVRational::new(gb.get_bits(16) as i32, 1);
        params.window_lower_right_corner_x = AVRational::new(gb.get_bits(16) as i32, 1);
        params.window_lower_right_corner_y = AVRational::new(gb.get_bits(16) as i32, 1);

        params.center_of_ellipse_x = gb.get_bits(16) as u16;
        params.center_of_ellipse_y = gb.get_bits(16) as u16;
        params.rotation_angle = gb.get_bits(8) as u8;
        params.semimajor_axis_internal_ellipse = gb.get_bits(16) as u16;
        params.semimajor_axis_external_ellipse = gb.get_bits(16) as u16;
        params.semiminor_axis_external_ellipse = gb.get_bits(16) as u16;
        params.overlap_process_option = gb.get_bits1() as i32;
    }

    if gb.get_bits_left() < 28 {
        return AVERROR_INVALIDDATA;
    }

    s.targeted_system_display_maximum_luminance =
        AVRational::new(gb.get_bits_long(27) as i32, LUMINANCE_DEN as i32);
    s.targeted_system_display_actual_peak_luminance_flag = gb.get_bits1() as u8;

    if s.targeted_system_display_actual_peak_luminance_flag != 0 {
        if gb.get_bits_left() < 10 {
            return AVERROR_INVALIDDATA;
        }
        let rows = gb.get_bits(5);
        let cols = gb.get_bits(5);
        if !(2..=25).contains(&rows) || !(2..=25).contains(&cols) {
            return AVERROR_INVALIDDATA;
        }
        s.num_rows_targeted_system_display_actual_peak_luminance = rows as u8;
        s.num_cols_targeted_system_display_actual_peak_luminance = cols as u8;

        if gb.get_bits_left() < i64::from(rows * cols * 4) {
            return AVERROR_INVALIDDATA;
        }

        for i in 0..rows as usize {
            for j in 0..cols as usize {
                s.targeted_system_display_actual_peak_luminance[i][j] =
                    AVRational::new(gb.get_bits(4) as i32, PEAK_LUMINANCE_DEN);
            }
        }
    }
    for w in 0..s.num_windows as usize {
        let params = &mut s.params[w];
        if gb.get_bits_left() < (3 * 17 + 17 + 4) {
            return AVERROR_INVALIDDATA;
        }

        for i in 0..3 {
            params.maxscl[i] = AVRational::new(gb.get_bits(17) as i32, RGB_DEN as i32);
        }
        params.average_maxrgb = AVRational::new(gb.get_bits(17) as i32, RGB_DEN as i32);
        params.num_distribution_maxrgb_percentiles = gb.get_bits(4) as u8;

        if gb.get_bits_left() < i64::from(params.num_distribution_maxrgb_percentiles) * 24 {
            return AVERROR_INVALIDDATA;
        }

        for i in 0..params.num_distribution_maxrgb_percentiles as usize {
            params.distribution_maxrgb[i].percentage = gb.get_bits(7) as u8;
            params.distribution_maxrgb[i].percentile =
                AVRational::new(gb.get_bits(17) as i32, RGB_DEN as i32);
        }

        if gb.get_bits_left() < 10 {
            return AVERROR_INVALIDDATA;
        }

        params.fraction_bright_pixels =
            AVRational::new(gb.get_bits(10) as i32, FRACTION_PIXEL_DEN);
    }
    if gb.get_bits_left() < 1 {
        return AVERROR_INVALIDDATA;
    }
    s.mastering_display_actual_peak_luminance_flag = gb.get_bits1() as u8;
    if s.mastering_display_actual_peak_luminance_flag != 0 {
        if gb.get_bits_left() < 10 {
            return AVERROR_INVALIDDATA;
        }
        let rows = gb.get_bits(5);
        let cols = gb.get_bits(5);
        if !(2..=25).contains(&rows) || !(2..=25).contains(&cols) {
            return AVERROR_INVALIDDATA;
        }
        s.num_rows_mastering_display_actual_peak_luminance = rows as u8;
        s.num_cols_mastering_display_actual_peak_luminance = cols as u8;

        if gb.get_bits_left() < i64::from(rows * cols * 4) {
            return AVERROR_INVALIDDATA;
        }

        for i in 0..rows as usize {
            for j in 0..cols as usize {
                s.mastering_display_actual_peak_luminance[i][j] =
                    AVRational::new(gb.get_bits(4) as i32, PEAK_LUMINANCE_DEN);
            }
        }
    }

    for w in 0..s.num_windows as usize {
        let params = &mut s.params[w];
        if gb.get_bits_left() < 1 {
            return AVERROR_INVALIDDATA;
        }

        params.tone_mapping_flag = gb.get_bits1() as u8;
        if params.tone_mapping_flag != 0 {
            if gb.get_bits_left() < 28 {
                return AVERROR_INVALIDDATA;
            }

            params.knee_point_x = AVRational::new(gb.get_bits(12) as i32, KNEE_POINT_DEN);
            params.knee_point_y = AVRational::new(gb.get_bits(12) as i32, KNEE_POINT_DEN);
            params.num_bezier_curve_anchors = gb.get_bits(4) as u8;

            if gb.get_bits_left() < i64::from(params.num_bezier_curve_anchors) * 10 {
                return AVERROR_INVALIDDATA;
            }

            for i in 0..params.num_bezier_curve_anchors as usize {
                params.bezier_curve_anchors[i] =
                    AVRational::new(gb.get_bits(10) as i32, BEZIER_ANCHOR_DEN);
            }
        }

        if gb.get_bits_left() < 1 {
            return AVERROR_INVALIDDATA;
        }
        params.color_saturation_mapping_flag = gb.get_bits1() as u8;
        if params.color_saturation_mapping_flag != 0 {
            if gb.get_bits_left() < 6 {
                return AVERROR_INVALIDDATA;
            }
            params.color_saturation_weight =
                AVRational::new(gb.get_bits(6) as i32, SATURATION_WEIGHT_DEN);
        }
    }

    0
}

/// `av_dynamic_hdr_plus_to_t35()`: serialize `s` into a T.35 payload.
pub fn av_dynamic_hdr_plus_to_t35(
    s: Option<&AVDynamicHDRPlus>,
    data: Option<&mut Option<Vec<u8>>>,
    size: Option<&mut usize>,
) -> i32 {
    let Some(s) = s else {
        return averror(22); // EINVAL
    };
    if data.is_none() && size.is_none() {
        return averror(22); // EINVAL
    }
    if let Some(slot) = &data {
        if slot.is_some() && size.is_none() {
            return averror(22); // EINVAL
        }
    }
    /* The caps put the payload at exactly 907 bytes; the assert cannot fire. */
    if s.num_windows as usize > s.params.len() {
        return averror(22); // EINVAL
    }

    for w in 0..s.num_windows as usize {
        let p = &s.params[w];

        if p.num_distribution_maxrgb_percentiles as usize > p.distribution_maxrgb.len() {
            return averror(22); // EINVAL
        }

        /* The anchors are only read while tone mapping is enabled. */
        if p.tone_mapping_flag != 0
            && p.num_bezier_curve_anchors as usize > p.bezier_curve_anchors.len()
        {
            return averror(22); // EINVAL
        }
    }

    /* The peak-luminance pairs use a row count and a column count, and are
     * only read when their flag is set, so check them the same way. */
    if s.targeted_system_display_actual_peak_luminance_flag != 0 {
        if s.num_rows_targeted_system_display_actual_peak_luminance as usize
            > s.targeted_system_display_actual_peak_luminance.len()
            || s.num_cols_targeted_system_display_actual_peak_luminance as usize
                > s.targeted_system_display_actual_peak_luminance[0].len()
        {
            return averror(22); // EINVAL
        }
    }

    if s.mastering_display_actual_peak_luminance_flag != 0 {
        if s.num_rows_mastering_display_actual_peak_luminance as usize
            > s.mastering_display_actual_peak_luminance.len()
            || s.num_cols_mastering_display_actual_peak_luminance as usize
                > s.mastering_display_actual_peak_luminance[0].len()
        {
            return averror(22); // EINVAL
        }
    }

    // Buffer size per CTA-861-H p.253-254 (see the C comment).
    let mut size_bits: usize = 8;

    size_bits += 2;

    for _ in 1..s.num_windows as usize {
        size_bits += 153;
    }

    size_bits += 27;

    size_bits += 1;
    if s.targeted_system_display_actual_peak_luminance_flag != 0 {
        size_bits += 10
            + s.num_rows_targeted_system_display_actual_peak_luminance as usize
                * s.num_cols_targeted_system_display_actual_peak_luminance as usize
                * 4;
    }

    for w in 0..s.num_windows as usize {
        size_bits += 72 + s.params[w].num_distribution_maxrgb_percentiles as usize * 24 + 10;
    }

    size_bits += 1;
    if s.mastering_display_actual_peak_luminance_flag != 0 {
        size_bits += 10
            + s.num_rows_mastering_display_actual_peak_luminance as usize
                * s.num_cols_mastering_display_actual_peak_luminance as usize
                * 4;
    }

    for w in 0..s.num_windows as usize {
        size_bits += 1;
        if s.params[w].tone_mapping_flag != 0 {
            size_bits += 28 + s.params[w].num_bezier_curve_anchors as usize * 10;
        }

        size_bits += 1;
        if s.params[w].color_saturation_mapping_flag != 0 {
            size_bits += 6;
        }
    }

    let size_bytes = size_bits.div_ceil(8);

    assert!(size_bytes <= AV_HDR_PLUS_MAX_PAYLOAD_SIZE);

    let Some(slot) = data else {
        // data == NULL: size query only.
        if let Some(size) = size {
            *size = size_bytes;
        }
        return 0;
    };

    let mut buf = match slot.take() {
        Some(buf) => {
            if let Some(cap) = size.as_deref() {
                if *cap < size_bytes {
                    *slot = Some(buf);
                    return AVERROR_BUFFER_TOO_SMALL;
                }
            }
            buf
        }
        None => match av_malloc(size_bytes) {
            Some(buf) => buf,
            None => return averror(12), // ENOMEM
        },
    };

    let mut pb = PutBitContext::init(size_bytes);

    // application_mode is set to Application Version 1
    pb.put_bits(8, 1);

    // Payload as per CTA-861-H p.253-254
    pb.put_bits(2, u32::from(s.num_windows));

    for w in 1..s.num_windows as usize {
        let p = &s.params[w];
        pb.put_bits(
            16,
            (p.window_upper_left_corner_x.num / p.window_upper_left_corner_x.den) as u32,
        );
        pb.put_bits(
            16,
            (p.window_upper_left_corner_y.num / p.window_upper_left_corner_y.den) as u32,
        );
        pb.put_bits(
            16,
            (p.window_lower_right_corner_x.num / p.window_lower_right_corner_x.den) as u32,
        );
        pb.put_bits(
            16,
            (p.window_lower_right_corner_y.num / p.window_lower_right_corner_y.den) as u32,
        );
        pb.put_bits(16, u32::from(p.center_of_ellipse_x));
        pb.put_bits(16, u32::from(p.center_of_ellipse_y));
        pb.put_bits(8, u32::from(p.rotation_angle));
        pb.put_bits(16, u32::from(p.semimajor_axis_internal_ellipse));
        pb.put_bits(16, u32::from(p.semimajor_axis_external_ellipse));
        pb.put_bits(16, u32::from(p.semiminor_axis_external_ellipse));
        pb.put_bits(1, p.overlap_process_option as u32);
    }

    pb.put_bits(
        27,
        (i64::from(s.targeted_system_display_maximum_luminance.num) * LUMINANCE_DEN
            / i64::from(s.targeted_system_display_maximum_luminance.den)) as u32,
    );
    pb.put_bits(
        1,
        u32::from(s.targeted_system_display_actual_peak_luminance_flag),
    );
    if s.targeted_system_display_actual_peak_luminance_flag != 0 {
        pb.put_bits(
            5,
            u32::from(s.num_rows_targeted_system_display_actual_peak_luminance),
        );
        pb.put_bits(
            5,
            u32::from(s.num_cols_targeted_system_display_actual_peak_luminance),
        );
        for i in 0..s.num_rows_targeted_system_display_actual_peak_luminance as usize {
            for j in 0..s.num_cols_targeted_system_display_actual_peak_luminance as usize {
                let q = s.targeted_system_display_actual_peak_luminance[i][j];
                pb.put_bits(4, (q.num.wrapping_mul(PEAK_LUMINANCE_DEN) / q.den) as u32);
            }
        }
    }

    for w in 0..s.num_windows as usize {
        let p = &s.params[w];
        for i in 0..3 {
            pb.put_bits(
                17,
                (i64::from(p.maxscl[i].num) * RGB_DEN / i64::from(p.maxscl[i].den)) as u32,
            );
        }
        pb.put_bits(
            17,
            (i64::from(p.average_maxrgb.num) * RGB_DEN / i64::from(p.average_maxrgb.den))
                as u32,
        );
        pb.put_bits(4, u32::from(p.num_distribution_maxrgb_percentiles));
        for i in 0..p.num_distribution_maxrgb_percentiles as usize {
            pb.put_bits(7, u32::from(p.distribution_maxrgb[i].percentage));
            let q = p.distribution_maxrgb[i].percentile;
            pb.put_bits(17, (i64::from(q.num) * RGB_DEN / i64::from(q.den)) as u32);
        }
        pb.put_bits(
            10,
            (p.fraction_bright_pixels
                .num
                .wrapping_mul(FRACTION_PIXEL_DEN)
                / p.fraction_bright_pixels.den) as u32,
        );
    }

    pb.put_bits(
        1,
        u32::from(s.mastering_display_actual_peak_luminance_flag),
    );
    if s.mastering_display_actual_peak_luminance_flag != 0 {
        pb.put_bits(
            5,
            u32::from(s.num_rows_mastering_display_actual_peak_luminance),
        );
        pb.put_bits(
            5,
            u32::from(s.num_cols_mastering_display_actual_peak_luminance),
        );
        for i in 0..s.num_rows_mastering_display_actual_peak_luminance as usize {
            for j in 0..s.num_cols_mastering_display_actual_peak_luminance as usize {
                let q = s.mastering_display_actual_peak_luminance[i][j];
                pb.put_bits(4, (q.num.wrapping_mul(PEAK_LUMINANCE_DEN) / q.den) as u32);
            }
        }
    }

    for w in 0..s.num_windows as usize {
        let p = &s.params[w];
        pb.put_bits(1, u32::from(p.tone_mapping_flag));
        if p.tone_mapping_flag != 0 {
            pb.put_bits(
                12,
                (p.knee_point_x.num.wrapping_mul(KNEE_POINT_DEN) / p.knee_point_x.den) as u32,
            );
            pb.put_bits(
                12,
                (p.knee_point_y.num.wrapping_mul(KNEE_POINT_DEN) / p.knee_point_y.den) as u32,
            );
            pb.put_bits(4, u32::from(p.num_bezier_curve_anchors));
            for i in 0..p.num_bezier_curve_anchors as usize {
                let q = p.bezier_curve_anchors[i];
                pb.put_bits(10, (q.num.wrapping_mul(BEZIER_ANCHOR_DEN) / q.den) as u32);
            }
        }
        pb.put_bits(1, u32::from(p.color_saturation_mapping_flag));
        if p.color_saturation_mapping_flag != 0 {
            let q = p.color_saturation_weight;
            pb.put_bits(6, (q.num.wrapping_mul(SATURATION_WEIGHT_DEN) / q.den) as u32);
        }
    }

    pb.flush_put_bits();

    buf[..size_bytes].copy_from_slice(&pb.buf[..size_bytes]);
    *slot = Some(buf);
    if let Some(size) = size {
        *size = size_bytes;
    }
    0
}

// --------------------------------------------- ST 2094-50 App 5 functions

/// `av_dynamic_hdr_smpte2094_app5_alloc()`.
pub fn av_dynamic_hdr_smpte2094_app5_alloc(
    size: Option<&mut usize>,
) -> Option<AVDynamicHDRSmpte2094App5> {
    let ok = av_max_alloc_get() >= AVDYNAMICHDRSMPTE2094APP5_SIZE;
    if let Some(size) = size {
        *size = if ok {
            AVDYNAMICHDRSMPTE2094APP5_SIZE
        } else {
            0
        };
    }
    if !ok {
        return None;
    }
    Some(AVDynamicHDRSmpte2094App5::default())
}

/// `av_dynamic_hdr_smpte2094_app5_create_side_data()`.
pub fn av_dynamic_hdr_smpte2094_app5_create_side_data(
    frame: &mut AVFrame,
) -> Option<&mut AVFrameSideData> {
    if av_max_alloc_get() < AVDYNAMICHDRSMPTE2094APP5_SIZE {
        return None;
    }
    let side_data = av_frame_new_side_data(
        frame,
        frame_side_data::DYNAMIC_HDR_SMPTE_2094_APP5,
        AVDYNAMICHDRSMPTE2094APP5_SIZE,
    )?;
    // C: memset(side_data->data, 0, sizeof(AVDynamicHDRSmpte2094App5)).
    side_data.buf.make_mut().fill(0);
    Some(side_data)
}

/// `GET_BITS_OR_FAIL()`: read `n` bits or return `AVERROR_INVALIDDATA`.
macro_rules! get_bits_or_fail {
    ($gb:expr, $n:expr) => {{
        if $gb.get_bits_left() < $n {
            return AVERROR_INVALIDDATA;
        }
        $gb.get_bits($n as u32)
    }};
}

/// `av_dynamic_hdr_smpte2094_app5_from_t35()`: parse a T.35 payload.
pub fn av_dynamic_hdr_smpte2094_app5_from_t35(
    s: Option<&mut AVDynamicHDRSmpte2094App5>,
    data: &[u8],
) -> i32 {
    let Some(s) = s else {
        return averror(22); // EINVAL
    };
    let size = data.len();
    let padded_size = match size.checked_add(AV_INPUT_BUFFER_PADDING_SIZE) {
        Some(v) => v,
        None => return averror(12), // ENOMEM (av_mallocz wrap)
    };

    // uint8_t *padded_data = av_mallocz(padded_size);
    let Some(mut padded_data) = crate::mem::av_mallocz(padded_size) else {
        return averror(12); // ENOMEM
    };
    padded_data[..size].copy_from_slice(data);

    let mut gb = match GetBitContext::init(&padded_data, size) {
        Ok(gb) => gb,
        Err(ret) => return ret,
    };

    // Table C.1
    s.application_version = get_bits_or_fail!(gb, 3) as u8;
    s.minimum_application_version = get_bits_or_fail!(gb, 3) as u8;
    let reserved_zero = get_bits_or_fail!(gb, 2);
    if reserved_zero != 0 {
        return AVERROR_INVALIDDATA;
    }

    // Table C.2
    s.has_custom_hdr_reference_white_flag = get_bits_or_fail!(gb, 1) as u8;
    s.has_adaptive_tone_map_flag = get_bits_or_fail!(gb, 1) as u8;
    let reserved_zero = get_bits_or_fail!(gb, 6);
    if reserved_zero != 0 {
        return AVERROR_INVALIDDATA;
    }
    if s.has_custom_hdr_reference_white_flag != 0 {
        s.hdr_reference_white = get_bits_or_fail!(gb, 16) as u16;
    }
    if s.has_adaptive_tone_map_flag == 0 {
        return 0;
    }

    // Table C.3
    s.baseline_hdr_headroom = get_bits_or_fail!(gb, 16) as u16;
    s.use_reference_white_tone_mapping_flag = get_bits_or_fail!(gb, 1) as u8;
    if s.use_reference_white_tone_mapping_flag != 0 {
        let reserved_zero = get_bits_or_fail!(gb, 7);
        return if reserved_zero != 0 {
            AVERROR_INVALIDDATA
        } else {
            0
        };
    }
    s.num_alternate_images = get_bits_or_fail!(gb, 3) as u8;
    if s.num_alternate_images > 4 {
        return AVERROR_INVALIDDATA;
    }
    s.gain_application_space_chromaticities_flag = get_bits_or_fail!(gb, 2) as u8;
    s.has_common_component_mix_params_flag = get_bits_or_fail!(gb, 1) as u8;
    s.has_common_curve_params_flag = get_bits_or_fail!(gb, 1) as u8;
    if s.gain_application_space_chromaticities_flag == 3 {
        for r in 0..8 {
            s.gain_application_space_chromaticities[r] = get_bits_or_fail!(gb, 16) as u16;
        }
    }

    for a in 0..s.num_alternate_images as usize {
        s.alternate_hdr_headrooms[a] = get_bits_or_fail!(gb, 16) as u16;

        // Table C.4
        if a == 0 || s.has_common_component_mix_params_flag == 0 {
            s.component_mixing_type[a] = get_bits_or_fail!(gb, 2) as u8;
            if s.component_mixing_type[a] != 3 {
                let reserved_zero = get_bits_or_fail!(gb, 6);
                if reserved_zero != 0 {
                    return AVERROR_INVALIDDATA;
                }
            } else {
                for k in 0..6 {
                    s.has_component_mixing_coefficient_flag[a][k] =
                        get_bits_or_fail!(gb, 1) as u8;
                }
                for k in 0..6 {
                    if s.has_component_mixing_coefficient_flag[a][k] != 0 {
                        s.component_mixing_coefficient[a][k] = get_bits_or_fail!(gb, 16) as u16;
                    } else {
                        s.component_mixing_coefficient[a][k] = 0;
                    }
                }
            }
        } else {
            s.component_mixing_type[a] = s.component_mixing_type[0];
            if s.component_mixing_type[a] == 3 {
                for k in 0..6 {
                    s.has_component_mixing_coefficient_flag[a][k] =
                        s.has_component_mixing_coefficient_flag[0][k];
                    s.component_mixing_coefficient[a][k] =
                        s.component_mixing_coefficient[0][k];
                }
            }
        }

        // Table C.5
        if a == 0 || s.has_common_curve_params_flag == 0 {
            s.gain_curve_num_control_points_minus_1[a] = get_bits_or_fail!(gb, 5) as u8;
            if s.gain_curve_num_control_points_minus_1[a] > 31 {
                return AVERROR_INVALIDDATA;
            }
            s.gain_curve_use_pchip_slope_flag[a] = get_bits_or_fail!(gb, 1) as u8;
            let reserved_zero = get_bits_or_fail!(gb, 2);
            if reserved_zero != 0 {
                return AVERROR_INVALIDDATA;
            }
            for c in 0..=s.gain_curve_num_control_points_minus_1[a] as usize {
                s.gain_curve_control_points_x[a][c] = get_bits_or_fail!(gb, 16) as u16;
            }
        } else {
            s.gain_curve_num_control_points_minus_1[a] =
                s.gain_curve_num_control_points_minus_1[0];
            s.gain_curve_use_pchip_slope_flag[a] = s.gain_curve_use_pchip_slope_flag[0];
            for c in 0..=s.gain_curve_num_control_points_minus_1[a] as usize {
                s.gain_curve_control_points_x[a][c] = s.gain_curve_control_points_x[0][c];
            }
        }
        for c in 0..=s.gain_curve_num_control_points_minus_1[a] as usize {
            s.gain_curve_control_points_y[a][c] = get_bits_or_fail!(gb, 16) as u16;
        }
        if s.gain_curve_use_pchip_slope_flag[a] == 0 {
            for c in 0..=s.gain_curve_num_control_points_minus_1[a] as usize {
                s.gain_curve_control_points_theta[a][c] = get_bits_or_fail!(gb, 16) as u16;
            }
        }
    }
    0
}

/// `av_dynamic_hdr_smpte2094_app5_to_t35()`: serialize `s` into a T.35
/// payload.
pub fn av_dynamic_hdr_smpte2094_app5_to_t35(
    s: Option<&AVDynamicHDRSmpte2094App5>,
    data: Option<&mut Option<Vec<u8>>>,
    size: Option<&mut usize>,
) -> i32 {
    let Some(s) = s else {
        return averror(22); // EINVAL
    };
    if data.is_none() && size.is_none() {
        return averror(22); // EINVAL
    }
    if let Some(slot) = &data {
        if slot.is_some() && size.is_none() {
            return averror(22); // EINVAL
        }
    }

    if s.application_version >= 8 || s.minimum_application_version >= 3 {
        return AVERROR_INVALIDDATA;
    }
    let mut size_bits: usize = 0;
    size_bits += 3 + 3 + 2;
    size_bits += 1 + 1 + 6;
    if s.has_custom_hdr_reference_white_flag != 0 {
        size_bits += 16;
    }
    if s.has_adaptive_tone_map_flag != 0 {
        size_bits += 16 + 1;
        if s.use_reference_white_tone_mapping_flag != 0 {
            size_bits += 7;
        } else {
            size_bits += 3 + 2 + 1 + 1;
            if s.gain_application_space_chromaticities_flag == 3 {
                size_bits += 16 * 8;
            }
            if s.num_alternate_images > 4 {
                return AVERROR_INVALIDDATA;
            }
            for a in 0..s.num_alternate_images as usize {
                size_bits += 16;
                if a == 0 || s.has_common_component_mix_params_flag == 0 {
                    size_bits += 2;
                    if s.component_mixing_type[a] != 3 {
                        size_bits += 6;
                    } else {
                        size_bits += 6;
                        for k in 0..6 {
                            if s.has_component_mixing_coefficient_flag[a][k] != 0 {
                                size_bits += 16;
                            }
                        }
                    }
                }
                if a == 0 || s.has_common_curve_params_flag == 0 {
                    size_bits += 5 + 1 + 2;
                    if s.gain_curve_num_control_points_minus_1[a] > 31 {
                        return AVERROR_INVALIDDATA;
                    }
                    size_bits += 16 * (s.gain_curve_num_control_points_minus_1[a] as usize + 1);
                }
                size_bits += 16 * (s.gain_curve_num_control_points_minus_1[a] as usize + 1);
                if s.gain_curve_use_pchip_slope_flag[a] == 0 {
                    size_bits += 16 * (s.gain_curve_num_control_points_minus_1[a] as usize + 1);
                }
            }
        }
    }
    if size_bits % 8 != 0 {
        return AVERROR_INVALIDDATA;
    }
    let size_bytes = size_bits >> 3;

    let Some(slot) = data else {
        if let Some(size) = size {
            *size = size_bytes;
        }
        return 0;
    };

    let mut buf = match slot.take() {
        Some(buf) => {
            if let Some(cap) = size.as_deref() {
                if *cap < size_bytes {
                    *slot = Some(buf);
                    return AVERROR_BUFFER_TOO_SMALL;
                }
            }
            buf
        }
        None => match av_malloc(size_bytes) {
            Some(buf) => buf,
            None => return averror(12), // ENOMEM
        },
    };

    let mut pb = PutBitContext::init(size_bytes);

    // Table C.1
    pb.put_bits(3, u32::from(s.application_version));
    pb.put_bits(3, u32::from(s.minimum_application_version));
    pb.put_bits(2, 0); // reserved_zero

    // Table C.2
    pb.put_bits(1, u32::from(s.has_custom_hdr_reference_white_flag));
    pb.put_bits(1, u32::from(s.has_adaptive_tone_map_flag));
    pb.put_bits(6, 0); // reserved_zero

    if s.has_custom_hdr_reference_white_flag != 0 {
        pb.put_bits(16, u32::from(s.hdr_reference_white));
    }

    if s.has_adaptive_tone_map_flag != 0 {
        // Table C.3
        pb.put_bits(16, u32::from(s.baseline_hdr_headroom));
        pb.put_bits(1, u32::from(s.use_reference_white_tone_mapping_flag));
        if s.use_reference_white_tone_mapping_flag != 0 {
            pb.put_bits(7, 0); // reserved_zero
        } else {
            pb.put_bits(3, u32::from(s.num_alternate_images));
            pb.put_bits(
                2,
                u32::from(s.gain_application_space_chromaticities_flag),
            );
            pb.put_bits(1, u32::from(s.has_common_component_mix_params_flag));
            pb.put_bits(1, u32::from(s.has_common_curve_params_flag));

            if s.gain_application_space_chromaticities_flag == 3 {
                for r in 0..8 {
                    pb.put_bits(16, u32::from(s.gain_application_space_chromaticities[r]));
                }
            }

            for a in 0..s.num_alternate_images as usize {
                pb.put_bits(16, u32::from(s.alternate_hdr_headrooms[a]));

                // Table C.4
                if a == 0 || s.has_common_component_mix_params_flag == 0 {
                    pb.put_bits(2, u32::from(s.component_mixing_type[a]));
                    if s.component_mixing_type[a] != 3 {
                        pb.put_bits(6, 0); // reserved_zero
                    } else {
                        for k in 0..6 {
                            pb.put_bits(
                                1,
                                u32::from(s.has_component_mixing_coefficient_flag[a][k]),
                            );
                        }
                        for k in 0..6 {
                            if s.has_component_mixing_coefficient_flag[a][k] != 0 {
                                pb.put_bits(16, u32::from(s.component_mixing_coefficient[a][k]));
                            }
                        }
                    }
                }

                // Table C.5
                if a == 0 || s.has_common_curve_params_flag == 0 {
                    pb.put_bits(
                        5,
                        u32::from(s.gain_curve_num_control_points_minus_1[a]),
                    );
                    pb.put_bits(1, u32::from(s.gain_curve_use_pchip_slope_flag[a]));
                    pb.put_bits(2, 0); // reserved_zero
                    for c in 0..=s.gain_curve_num_control_points_minus_1[a] as usize {
                        pb.put_bits(16, u32::from(s.gain_curve_control_points_x[a][c]));
                    }
                }
                for c in 0..=s.gain_curve_num_control_points_minus_1[a] as usize {
                    pb.put_bits(16, u32::from(s.gain_curve_control_points_y[a][c]));
                }
                if s.gain_curve_use_pchip_slope_flag[a] == 0 {
                    for c in 0..=s.gain_curve_num_control_points_minus_1[a] as usize {
                        pb.put_bits(16, u32::from(s.gain_curve_control_points_theta[a][c]));
                    }
                }
            }
        }
    }

    pb.flush_put_bits();

    buf[..size_bytes].copy_from_slice(&pb.buf[..size_bytes]);
    *slot = Some(buf);
    if let Some(size) = size {
        *size = size_bytes;
    }
    0
}
