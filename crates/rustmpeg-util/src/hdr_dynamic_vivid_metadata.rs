//! `libavutil/hdr_dynamic_vivid_metadata.c` (release/9.1) port: CUVA
//! 005.1:2021 HDR Vivid dynamic metadata.
//!
//! API mapping vs the C header:
//! * The three parameter structs and `AVDynamicHDRVivid` are `#[repr(C)]`
//!   with the exact C field order and types, so their `SIZE` constants are
//!   the C `sizeof` values on the oracle.
//! * `av_dynamic_hdr_vivid_alloc(size_t *size)` keeps the `size`
//!   out-parameter as `Option<&mut usize>` (set to 0 when the modelled
//!   `av_mallocz` fails).
//! * `av_dynamic_hdr_vivid_create_side_data()` returns the newly-created
//!   [`AVFrameSideData`] (the C function returns a pointer to its payload;
//!   the payload bytes are reached through `side_data.buf`).
//!
//! Side data payloads are byte buffers in this crate, so every struct has
//! `from_bytes` / `write_to` codecs for the exact native-endian C memory
//! layout.

use crate::frame::{av_frame_new_side_data, frame_side_data, AVFrame, AVFrameSideData};
use crate::mem::av_max_alloc_get;
use crate::rational::AVRational;

// ------------------------------------------------------------------ structs

/// `AVHDRVivid3SplineParams` (hdr_dynamic_vivid_metadata.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AVHDRVivid3SplineParams {
    /// Mode of three Spline (0..3).
    pub th_mode: i32,
    /// three_Spline_TH_enable_MB (multiples of 1/255).
    pub th_enable_mb: AVRational,
    /// 3Spline_TH_enable (multiples of 1/4095).
    pub th_enable: AVRational,
    /// 3Spline_TH_Delta1 (multiples of 0.25/1023).
    pub th_delta1: AVRational,
    /// 3Spline_TH_Delta2 (multiples of 0.25/1023).
    pub th_delta2: AVRational,
    /// 3Spline_enable_Strength (multiples of 1/255).
    pub enable_strength: AVRational,
}

/// `AVHDRVividColorToneMappingParams` (hdr_dynamic_vivid_metadata.h).
#[allow(non_snake_case)] // field names mirror the C header exactly
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AVHDRVividColorToneMappingParams {
    /// Nominal maximum display luminance (multiples of 1/4095).
    pub targeted_system_display_maximum_luminance: AVRational,
    /// Transfer the base parameter.
    pub base_enable_flag: i32,
    /// base_param_m_p (multiples of 1/16383).
    pub base_param_m_p: AVRational,
    /// base_param_m_m (multiples of 1/10).
    pub base_param_m_m: AVRational,
    /// base_param_m_a (multiples of 1/1023).
    pub base_param_m_a: AVRational,
    /// base_param_m_b (multiples of 1/1023).
    pub base_param_m_b: AVRational,
    /// base_param_m_n (multiples of 1/10).
    pub base_param_m_n: AVRational,
    /// base_param_k1.
    pub base_param_k1: i32,
    /// base_param_k2.
    pub base_param_k2: i32,
    /// base_param_k3.
    pub base_param_k3: i32,
    /// Delta mode of base parameter.
    pub base_param_Delta_enable_mode: i32,
    /// base_param_Delta (multiples of 1/127).
    pub base_param_Delta: AVRational,
    /// Transfer three Spline of base parameter.
    pub three_Spline_enable_flag: i32,
    /// Number of three Spline (1..2).
    pub three_Spline_num: i32,
    /// The three Spline parameters.
    pub three_spline: [AVHDRVivid3SplineParams; 2],
}

/// `AVHDRVividColorTransformParams` (hdr_dynamic_vivid_metadata.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AVHDRVividColorTransformParams {
    /// Minimum brightness (multiples of 1/4095).
    pub minimum_maxrgb: AVRational,
    /// Average brightness (multiples of 1/4095).
    pub average_maxrgb: AVRational,
    /// Variance brightness (multiples of 1/4095).
    pub variance_maxrgb: AVRational,
    /// Maximum brightness (multiples of 1/4095).
    pub maximum_maxrgb: AVRational,
    /// Tone mapping metadata present.
    pub tone_mapping_mode_flag: i32,
    /// Number of tone mapping params (1..2).
    pub tone_mapping_param_num: i32,
    /// The color tone mapping parameters.
    pub tm_params: [AVHDRVividColorToneMappingParams; 2],
    /// Color saturation metadata present.
    pub color_saturation_mapping_flag: i32,
    /// Number of color saturation params (0..7).
    pub color_saturation_num: i32,
    /// Color correction strength (multiples of 1/128).
    pub color_saturation_gain: [AVRational; 8],
}

/// `AVDynamicHDRVivid` (hdr_dynamic_vivid_metadata.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AVDynamicHDRVivid {
    /// System start code (0x01).
    pub system_start_code: u8,
    /// Number of processing windows.
    pub num_windows: u8,
    /// Color transform parameters per processing window.
    pub params: [AVHDRVividColorTransformParams; 3],
}

impl Default for AVHDRVivid3SplineParams {
    fn default() -> Self {
        Self {
            th_mode: 0,
            th_enable_mb: AVRational::new(0, 0),
            th_enable: AVRational::new(0, 0),
            th_delta1: AVRational::new(0, 0),
            th_delta2: AVRational::new(0, 0),
            enable_strength: AVRational::new(0, 0),
        }
    }
}

impl Default for AVHDRVividColorToneMappingParams {
    fn default() -> Self {
        Self {
            targeted_system_display_maximum_luminance: AVRational::new(0, 0),
            base_enable_flag: 0,
            base_param_m_p: AVRational::new(0, 0),
            base_param_m_m: AVRational::new(0, 0),
            base_param_m_a: AVRational::new(0, 0),
            base_param_m_b: AVRational::new(0, 0),
            base_param_m_n: AVRational::new(0, 0),
            base_param_k1: 0,
            base_param_k2: 0,
            base_param_k3: 0,
            base_param_Delta_enable_mode: 0,
            base_param_Delta: AVRational::new(0, 0),
            three_Spline_enable_flag: 0,
            three_Spline_num: 0,
            three_spline: [AVHDRVivid3SplineParams::default(); 2],
        }
    }
}

impl Default for AVHDRVividColorTransformParams {
    fn default() -> Self {
        Self {
            minimum_maxrgb: AVRational::new(0, 0),
            average_maxrgb: AVRational::new(0, 0),
            variance_maxrgb: AVRational::new(0, 0),
            maximum_maxrgb: AVRational::new(0, 0),
            tone_mapping_mode_flag: 0,
            tone_mapping_param_num: 0,
            tm_params: [AVHDRVividColorToneMappingParams::default(); 2],
            color_saturation_mapping_flag: 0,
            color_saturation_num: 0,
            color_saturation_gain: [AVRational::new(0, 0); 8],
        }
    }
}

impl Default for AVDynamicHDRVivid {
    /// The value `av_mallocz(sizeof(AVDynamicHDRVivid))` returns.
    fn default() -> Self {
        Self {
            system_start_code: 0,
            num_windows: 0,
            params: [AVHDRVividColorTransformParams::default(); 3],
        }
    }
}

/// `sizeof(AVHDRVivid3SplineParams)`.
pub const AVHDRVIVID3SPLINEPARAMS_SIZE: usize = std::mem::size_of::<AVHDRVivid3SplineParams>();
/// `sizeof(AVHDRVividColorToneMappingParams)`.
pub const AVHDRVIVIDCOLORTONEMAPPINGPARAMS_SIZE: usize =
    std::mem::size_of::<AVHDRVividColorToneMappingParams>();
/// `sizeof(AVHDRVividColorTransformParams)`.
pub const AVHDRVIVIDCOLORTRANSFORMPARAMS_SIZE: usize =
    std::mem::size_of::<AVHDRVividColorTransformParams>();
/// `sizeof(AVDynamicHDRVivid)`.
pub const AVDYNAMICHDRVIVID_SIZE: usize = std::mem::size_of::<AVDynamicHDRVivid>();

// ------------------------------------------------------ byte layout codecs
//
// Side data payloads are byte buffers, so each struct is encoded/decoded
// field by field. The cursor keeps the native alignment of every C field
// type, which reproduces the exact `#[repr(C)]` offsets.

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

impl AVHDRVivid3SplineParams {
    /// `sizeof(AVHDRVivid3SplineParams)`.
    pub const SIZE: usize = AVHDRVIVID3SPLINEPARAMS_SIZE;

    fn read(r: &mut Reader) -> Self {
        Self {
            th_mode: r.i32(),
            th_enable_mb: r.q(),
            th_enable: r.q(),
            th_delta1: r.q(),
            th_delta2: r.q(),
            enable_strength: r.q(),
        }
    }

    fn write(&self, w: &mut Writer) {
        w.i32(self.th_mode);
        w.q(self.th_enable_mb);
        w.q(self.th_enable);
        w.q(self.th_delta1);
        w.q(self.th_delta2);
        w.q(self.enable_strength);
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

impl AVHDRVividColorToneMappingParams {
    /// `sizeof(AVHDRVividColorToneMappingParams)`.
    pub const SIZE: usize = AVHDRVIVIDCOLORTONEMAPPINGPARAMS_SIZE;

    fn read(r: &mut Reader) -> Self {
        let mut s = Self {
            targeted_system_display_maximum_luminance: r.q(),
            base_enable_flag: r.i32(),
            base_param_m_p: r.q(),
            base_param_m_m: r.q(),
            base_param_m_a: r.q(),
            base_param_m_b: r.q(),
            base_param_m_n: r.q(),
            base_param_k1: r.i32(),
            base_param_k2: r.i32(),
            base_param_k3: r.i32(),
            base_param_Delta_enable_mode: r.i32(),
            base_param_Delta: r.q(),
            three_Spline_enable_flag: r.i32(),
            three_Spline_num: r.i32(),
            three_spline: [AVHDRVivid3SplineParams::default(); 2],
        };
        for i in 0..2 {
            s.three_spline[i] = AVHDRVivid3SplineParams::read(r);
        }
        s
    }

    fn write(&self, w: &mut Writer) {
        w.q(self.targeted_system_display_maximum_luminance);
        w.i32(self.base_enable_flag);
        w.q(self.base_param_m_p);
        w.q(self.base_param_m_m);
        w.q(self.base_param_m_a);
        w.q(self.base_param_m_b);
        w.q(self.base_param_m_n);
        w.i32(self.base_param_k1);
        w.i32(self.base_param_k2);
        w.i32(self.base_param_k3);
        w.i32(self.base_param_Delta_enable_mode);
        w.q(self.base_param_Delta);
        w.i32(self.three_Spline_enable_flag);
        w.i32(self.three_Spline_num);
        for spline in &self.three_spline {
            spline.write(w);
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

impl AVHDRVividColorTransformParams {
    /// `sizeof(AVHDRVividColorTransformParams)`.
    pub const SIZE: usize = AVHDRVIVIDCOLORTRANSFORMPARAMS_SIZE;

    fn read(r: &mut Reader) -> Self {
        let mut s = Self {
            minimum_maxrgb: r.q(),
            average_maxrgb: r.q(),
            variance_maxrgb: r.q(),
            maximum_maxrgb: r.q(),
            tone_mapping_mode_flag: r.i32(),
            tone_mapping_param_num: r.i32(),
            tm_params: [AVHDRVividColorToneMappingParams::default(); 2],
            color_saturation_mapping_flag: 0,
            color_saturation_num: 0,
            color_saturation_gain: [AVRational::new(0, 0); 8],
        };
        for p in &mut s.tm_params {
            *p = AVHDRVividColorToneMappingParams::read(r);
        }
        s.color_saturation_mapping_flag = r.i32();
        s.color_saturation_num = r.i32();
        for g in &mut s.color_saturation_gain {
            *g = r.q();
        }
        s
    }

    fn write(&self, w: &mut Writer) {
        w.q(self.minimum_maxrgb);
        w.q(self.average_maxrgb);
        w.q(self.variance_maxrgb);
        w.q(self.maximum_maxrgb);
        w.i32(self.tone_mapping_mode_flag);
        w.i32(self.tone_mapping_param_num);
        for p in &self.tm_params {
            p.write(w);
        }
        w.i32(self.color_saturation_mapping_flag);
        w.i32(self.color_saturation_num);
        for g in &self.color_saturation_gain {
            w.q(*g);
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

impl AVDynamicHDRVivid {
    /// `sizeof(AVDynamicHDRVivid)`.
    pub const SIZE: usize = AVDYNAMICHDRVIVID_SIZE;

    fn read(r: &mut Reader) -> Self {
        let system_start_code = r.u8();
        let num_windows = r.u8();
        let mut params = [AVHDRVividColorTransformParams::default(); 3];
        for p in &mut params {
            *p = AVHDRVividColorTransformParams::read(r);
        }
        Self {
            system_start_code,
            num_windows,
            params,
        }
    }

    fn write(&self, w: &mut Writer) {
        w.u8(self.system_start_code);
        w.u8(self.num_windows);
        for p in &self.params {
            p.write(w);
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

// --------------------------------------------------------------- functions

/// `av_dynamic_hdr_vivid_alloc()`.
pub fn av_dynamic_hdr_vivid_alloc(size: Option<&mut usize>) -> Option<AVDynamicHDRVivid> {
    let ok = av_max_alloc_get() >= AVDYNAMICHDRVIVID_SIZE;
    if let Some(size) = size {
        *size = if ok { AVDYNAMICHDRVIVID_SIZE } else { 0 };
    }
    if !ok {
        return None;
    }
    Some(AVDynamicHDRVivid::default())
}

/// `av_dynamic_hdr_vivid_create_side_data()`.
pub fn av_dynamic_hdr_vivid_create_side_data(frame: &mut AVFrame) -> Option<&mut AVFrameSideData> {
    if av_max_alloc_get() < AVDYNAMICHDRVIVID_SIZE {
        return None;
    }
    let side_data = av_frame_new_side_data(
        frame,
        frame_side_data::DYNAMIC_HDR_VIVID,
        AVDYNAMICHDRVIVID_SIZE,
    )?;
    // C: memset(side_data->data, 0, sizeof(AVDynamicHDRVivid)).
    side_data.buf.make_mut().fill(0);
    Some(side_data)
}
