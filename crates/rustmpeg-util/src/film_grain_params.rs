//! `libavutil/film_grain_params.c` (release/9.1) port: film grain synthesis
//! parameters for AV1 (AOM) and H.274 codecs.
//!
//! API mapping vs the C header:
//! * `AVFilmGrainAOMParams` / `AVFilmGrainH274Params` are `#[repr(C)]`
//!   structs with the exact C field order and types; their `SIZE` constants
//!   are the C `sizeof` (208 / 10788 on the x86-64 oracle).
//! * The C `union { AVFilmGrainAOMParams aom; AVFilmGrainH274Params h274; }`
//!   is [`AVFilmGrainCodecParams`], a safe Rust enum: the active member is
//!   selected by `AVFilmGrainParams::type_` exactly like C consumers do
//!   (`H274` reads the H.274 view, anything else the AOM view).
//! * `AVFilmGrainParams` keeps every C header field in order; its side-data
//!   byte layout is [`AVFilmGrainParams::SIZE`] = C `sizeof` (10848).
//! * `av_film_grain_params_alloc(size_t *size)` keeps the out-parameter as
//!   `Option<&mut usize>`; `av_film_grain_params_create_side_data()` returns
//!   the [`AVFrameSideData`]; `av_film_grain_params_select()` returns a copy
//!   of the selected parameters (C returns a pointer into the side data).
//!
//! Side data payloads are byte buffers in this crate, so all three structs
//! have `from_bytes` / `write_to` codecs for the exact native-endian C memory
//! layout.

use crate::frame::{
    av_frame_new_side_data, frame_color, frame_side_data, AVFrame, AVFrameSideData,
};
use crate::mem::av_max_alloc_get;
use crate::pixdesc_data::av_pix_fmt_desc_get;

/// `enum AVFilmGrainParamsType` (film_grain_params.h).
pub mod film_grain_type {
    /// `AV_FILM_GRAIN_PARAMS_NONE`.
    pub const NONE: i32 = 0;
    /// `AV_FILM_GRAIN_PARAMS_AV1` (union valid as `AVFilmGrainAOMParams`).
    pub const AV1: i32 = 1;
    /// `AV_FILM_GRAIN_PARAMS_H274` (union valid as `AVFilmGrainH274Params`).
    pub const H274: i32 = 2;
}

/// `AVFilmGrainAOMParams` (film_grain_params.h): AOM/AV1 film grain
/// synthesis parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVFilmGrainAOMParams {
    /// Number of points of the piecewise linear scaling function for uma.
    pub num_y_points: i32,
    /// `[value, scaling]` per point of the luma scaling function.
    pub y_points: [[u8; 2]; 14],
    /// Signals whether to derive the chroma scaling function from the luma.
    pub chroma_scaling_from_luma: i32,
    /// Number of points of the chroma scaling functions (cb, cr).
    pub num_uv_points: [i32; 2],
    /// `[value, scaling]` per point of the chroma scaling functions.
    pub uv_points: [[[u8; 2]; 10]; 2],
    /// Shift applied to the chroma components.
    pub scaling_shift: i32,
    /// Auto-regression lag.
    pub ar_coeff_lag: i32,
    /// Luma auto-regression coefficients.
    pub ar_coeffs_y: [i8; 24],
    /// Chroma auto-regression coefficients (cb, cr).
    pub ar_coeffs_uv: [[i8; 25]; 2],
    /// Range of the auto-regressive coefficients.
    pub ar_coeff_shift: i32,
    /// Down shift applied to the generated gaussian numbers.
    pub grain_scale_shift: i32,
    /// Luma/chroma multipliers for the component scaling function index.
    pub uv_mult: [i32; 2],
    /// Luma multipliers for the component scaling function index.
    pub uv_mult_luma: [i32; 2],
    /// Offset used for the component scaling function.
    pub uv_offset: [i32; 2],
    /// Signals whether to overlap film grain blocks.
    pub overlap_flag: i32,
    /// Signals to clip to limited color levels after film grain.
    pub limit_output_range: i32,
}

/// `AVFilmGrainH274Params` (film_grain_params.h): H.274 film grain
/// synthesis parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AVFilmGrainH274Params {
    /// Film grain simulation mode (0 = frequency filtering, 1 = AR).
    pub model_id: i32,
    /// Blending mode (0 = additive, 1 = multiplicative).
    pub blending_mode_id: i32,
    /// Scale factor used in the film grain characterization equations.
    pub log2_scale_factor: i32,
    /// Whether the modelling is present for a component (y, cb, cr).
    pub component_model_present: [i32; 3],
    /// Number of intensity intervals per component (y, cb, cr).
    pub num_intensity_intervals: [u16; 3],
    /// Number of model values per intensity interval and component.
    pub num_model_values: [u8; 3],
    /// Lower bound of each intensity interval per component.
    pub intensity_interval_lower_bound: [[u8; 256]; 3],
    /// Upper bound of each intensity interval per component.
    pub intensity_interval_upper_bound: [[u8; 256]; 3],
    /// Model values per component, intensity interval and model value.
    pub comp_model_value: [[[i16; 6]; 256]; 3],
}

impl Default for AVFilmGrainH274Params {
    /// Zeroed, like the C `av_mallocz()` allocation (the arrays are too
    /// large for the derived `Default`).
    fn default() -> Self {
        Self {
            model_id: 0,
            blending_mode_id: 0,
            log2_scale_factor: 0,
            component_model_present: [0; 3],
            num_intensity_intervals: [0; 3],
            num_model_values: [0; 3],
            intensity_interval_lower_bound: [[0; 256]; 3],
            intensity_interval_upper_bound: [[0; 256]; 3],
            comp_model_value: [[[0; 6]; 256]; 3],
        }
    }
}

/// `sizeof(AVFilmGrainAOMParams)` on the oracle (x86-64).
pub const AVFILMGRAINAOMPARAMS_SIZE: usize = std::mem::size_of::<AVFilmGrainAOMParams>();
/// `sizeof(AVFilmGrainH274Params)` on the oracle (x86-64).
pub const AVFILMGRAINH274PARAMS_SIZE: usize = std::mem::size_of::<AVFilmGrainH274Params>();

/// The C `union` member, selected by `AVFilmGrainParams::type_`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AVFilmGrainCodecParams {
    /// `codec.aom` (AV1 / AOM).
    Aom(AVFilmGrainAOMParams),
    /// `codec.h274` (H.274).
    H274(AVFilmGrainH274Params),
}

impl Default for AVFilmGrainCodecParams {
    /// `av_mallocz()` leaves the union zeroed; the AOM view describes it.
    fn default() -> Self {
        Self::Aom(AVFilmGrainAOMParams::default())
    }
}

/// `AVFilmGrainParams` (film_grain_params.h): film grain synthesis
/// parameters for one frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AVFilmGrainParams {
    /// `enum AVFilmGrainParamsType`; selects the valid union member.
    pub type_: i32,
    /// Seed used for the synthesis process, if the codec allows it.
    pub seed: u64,
    /// Intended display width (0 = unspecified).
    pub width: i32,
    /// Intended display height (0 = unspecified).
    pub height: i32,
    /// Intended horizontal subsampling ratio (0 = luma only).
    pub subsampling_x: i32,
    /// Intended vertical subsampling ratio (0 = luma only).
    pub subsampling_y: i32,
    /// `enum AVColorRange`.
    pub color_range: i32,
    /// `enum AVColorPrimaries`.
    pub color_primaries: i32,
    /// `enum AVColorTransferCharacteristic`.
    pub color_trc: i32,
    /// `enum AVColorSpace`.
    pub color_space: i32,
    /// Intended luma bit depth (0 = unspecified).
    pub bit_depth_luma: i32,
    /// Intended chroma bit depth (0 = unspecified).
    pub bit_depth_chroma: i32,
    /// The codec-specific union member.
    pub codec: AVFilmGrainCodecParams,
}

impl Default for AVFilmGrainParams {
    /// `av_mallocz(sizeof(AVFilmGrainParams))`: everything zeroed.
    fn default() -> Self {
        Self {
            type_: 0,
            seed: 0,
            width: 0,
            height: 0,
            subsampling_x: 0,
            subsampling_y: 0,
            color_range: 0,
            color_primaries: 0,
            color_trc: 0,
            color_space: 0,
            bit_depth_luma: 0,
            bit_depth_chroma: 0,
            codec: AVFilmGrainCodecParams::default(),
        }
    }
}

/// The exact C layout of `AVFilmGrainParams` (the union as a 4-byte-aligned
/// byte area), used to derive the ABI size and offsets without `unsafe`.
#[repr(C)]
struct FilmGrainParamsLayout {
    type_: i32,
    seed: u64,
    width: i32,
    height: i32,
    subsampling_x: i32,
    subsampling_y: i32,
    color_range: i32,
    color_primaries: i32,
    color_trc: i32,
    color_space: i32,
    bit_depth_luma: i32,
    bit_depth_chroma: i32,
    codec: [u32; AVFILMGRAINH274PARAMS_SIZE / 4],
}

/// `sizeof(AVFilmGrainParams)` on the oracle (x86-64).
pub const AVFILMGRAINPARAMS_SIZE: usize = std::mem::size_of::<FilmGrainParamsLayout>();

// ------------------------------------------------------------- byte codecs
//
// The payloads are the native-endian C memory images. Every offset comes
// from `offset_of!` on a `#[repr(C)]` mirror of the C struct, so the codecs
// cannot drift from the ABI.

fn rd_i8(src: &[u8], o: usize) -> i8 {
    src[o] as i8
}
fn rd_u8(src: &[u8], o: usize) -> u8 {
    src[o]
}
fn rd_i16(src: &[u8], o: usize) -> i16 {
    i16::from_ne_bytes(src[o..o + 2].try_into().expect("2 bytes"))
}
fn rd_u16(src: &[u8], o: usize) -> u16 {
    u16::from_ne_bytes(src[o..o + 2].try_into().expect("2 bytes"))
}
fn rd_i32(src: &[u8], o: usize) -> i32 {
    i32::from_ne_bytes(src[o..o + 4].try_into().expect("4 bytes"))
}
fn rd_u64(src: &[u8], o: usize) -> u64 {
    u64::from_ne_bytes(src[o..o + 8].try_into().expect("8 bytes"))
}
fn wr_i8(dst: &mut [u8], o: usize, v: i8) {
    dst[o] = v as u8;
}
fn wr_u8(dst: &mut [u8], o: usize, v: u8) {
    dst[o] = v;
}
fn wr_i16(dst: &mut [u8], o: usize, v: i16) {
    dst[o..o + 2].copy_from_slice(&v.to_ne_bytes());
}
fn wr_u16(dst: &mut [u8], o: usize, v: u16) {
    dst[o..o + 2].copy_from_slice(&v.to_ne_bytes());
}
fn wr_i32(dst: &mut [u8], o: usize, v: i32) {
    dst[o..o + 4].copy_from_slice(&v.to_ne_bytes());
}
fn wr_u64(dst: &mut [u8], o: usize, v: u64) {
    dst[o..o + 8].copy_from_slice(&v.to_ne_bytes());
}

impl AVFilmGrainAOMParams {
    /// `sizeof(AVFilmGrainAOMParams)`.
    pub const SIZE: usize = AVFILMGRAINAOMPARAMS_SIZE;

    /// Decode the AOM union view (native endian, exact C layout). Returns
    /// `None` when the buffer is shorter than [`Self::SIZE`].
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let o_y = std::mem::offset_of!(Self, y_points);
        let o_nuv = std::mem::offset_of!(Self, num_uv_points);
        let o_uv = std::mem::offset_of!(Self, uv_points);
        let o_ay = std::mem::offset_of!(Self, ar_coeffs_y);
        let o_auv = std::mem::offset_of!(Self, ar_coeffs_uv);
        let o_um = std::mem::offset_of!(Self, uv_mult);
        let o_uml = std::mem::offset_of!(Self, uv_mult_luma);
        let o_uo = std::mem::offset_of!(Self, uv_offset);
        Some(Self {
            num_y_points: rd_i32(src, std::mem::offset_of!(Self, num_y_points)),
            y_points: std::array::from_fn(|i| [rd_u8(src, o_y + i * 2), rd_u8(src, o_y + i * 2 + 1)]),
            chroma_scaling_from_luma: rd_i32(
                src,
                std::mem::offset_of!(Self, chroma_scaling_from_luma),
            ),
            num_uv_points: std::array::from_fn(|i| rd_i32(src, o_nuv + i * 4)),
            uv_points: std::array::from_fn(|a| {
                std::array::from_fn(|b| {
                    [rd_u8(src, o_uv + (a * 10 + b) * 2), rd_u8(src, o_uv + (a * 10 + b) * 2 + 1)]
                })
            }),
            scaling_shift: rd_i32(src, std::mem::offset_of!(Self, scaling_shift)),
            ar_coeff_lag: rd_i32(src, std::mem::offset_of!(Self, ar_coeff_lag)),
            ar_coeffs_y: std::array::from_fn(|i| rd_i8(src, o_ay + i)),
            ar_coeffs_uv: std::array::from_fn(|a| std::array::from_fn(|b| rd_i8(src, o_auv + a * 25 + b))),
            ar_coeff_shift: rd_i32(src, std::mem::offset_of!(Self, ar_coeff_shift)),
            grain_scale_shift: rd_i32(src, std::mem::offset_of!(Self, grain_scale_shift)),
            uv_mult: std::array::from_fn(|i| rd_i32(src, o_um + i * 4)),
            uv_mult_luma: std::array::from_fn(|i| rd_i32(src, o_uml + i * 4)),
            uv_offset: std::array::from_fn(|i| rd_i32(src, o_uo + i * 4)),
            overlap_flag: rd_i32(src, std::mem::offset_of!(Self, overlap_flag)),
            limit_output_range: rd_i32(src, std::mem::offset_of!(Self, limit_output_range)),
        })
    }

    /// Encode the AOM union view (native endian, exact C layout). Returns
    /// `false` when `dst` is shorter than [`Self::SIZE`].
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        dst[..Self::SIZE].fill(0);
        let o_y = std::mem::offset_of!(Self, y_points);
        let o_nuv = std::mem::offset_of!(Self, num_uv_points);
        let o_uv = std::mem::offset_of!(Self, uv_points);
        let o_ay = std::mem::offset_of!(Self, ar_coeffs_y);
        let o_auv = std::mem::offset_of!(Self, ar_coeffs_uv);
        let o_um = std::mem::offset_of!(Self, uv_mult);
        let o_uml = std::mem::offset_of!(Self, uv_mult_luma);
        let o_uo = std::mem::offset_of!(Self, uv_offset);
        wr_i32(dst, std::mem::offset_of!(Self, num_y_points), self.num_y_points);
        for i in 0..14 {
            wr_u8(dst, o_y + i * 2, self.y_points[i][0]);
            wr_u8(dst, o_y + i * 2 + 1, self.y_points[i][1]);
        }
        wr_i32(
            dst,
            std::mem::offset_of!(Self, chroma_scaling_from_luma),
            self.chroma_scaling_from_luma,
        );
        for i in 0..2 {
            wr_i32(dst, o_nuv + i * 4, self.num_uv_points[i]);
        }
        for a in 0..2 {
            for b in 0..10 {
                wr_u8(dst, o_uv + (a * 10 + b) * 2, self.uv_points[a][b][0]);
                wr_u8(dst, o_uv + (a * 10 + b) * 2 + 1, self.uv_points[a][b][1]);
            }
        }
        wr_i32(dst, std::mem::offset_of!(Self, scaling_shift), self.scaling_shift);
        wr_i32(dst, std::mem::offset_of!(Self, ar_coeff_lag), self.ar_coeff_lag);
        for i in 0..24 {
            wr_i8(dst, o_ay + i, self.ar_coeffs_y[i]);
        }
        for a in 0..2 {
            for b in 0..25 {
                wr_i8(dst, o_auv + a * 25 + b, self.ar_coeffs_uv[a][b]);
            }
        }
        wr_i32(dst, std::mem::offset_of!(Self, ar_coeff_shift), self.ar_coeff_shift);
        wr_i32(dst, std::mem::offset_of!(Self, grain_scale_shift), self.grain_scale_shift);
        for i in 0..2 {
            wr_i32(dst, o_um + i * 4, self.uv_mult[i]);
            wr_i32(dst, o_uml + i * 4, self.uv_mult_luma[i]);
            wr_i32(dst, o_uo + i * 4, self.uv_offset[i]);
        }
        wr_i32(dst, std::mem::offset_of!(Self, overlap_flag), self.overlap_flag);
        wr_i32(
            dst,
            std::mem::offset_of!(Self, limit_output_range),
            self.limit_output_range,
        );
        true
    }

    /// Convenience: [`Self::write_to`] into a fresh [`Self::SIZE`]-byte buffer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; Self::SIZE];
        assert!(self.write_to(&mut out));
        out
    }
}

impl AVFilmGrainH274Params {
    /// `sizeof(AVFilmGrainH274Params)`.
    pub const SIZE: usize = AVFILMGRAINH274PARAMS_SIZE;

    /// Decode the H.274 union view (native endian, exact C layout). Returns
    /// `None` when the buffer is shorter than [`Self::SIZE`].
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let o_cmp = std::mem::offset_of!(Self, component_model_present);
        let o_nii = std::mem::offset_of!(Self, num_intensity_intervals);
        let o_nmv = std::mem::offset_of!(Self, num_model_values);
        let o_lb = std::mem::offset_of!(Self, intensity_interval_lower_bound);
        let o_ub = std::mem::offset_of!(Self, intensity_interval_upper_bound);
        let o_cmv = std::mem::offset_of!(Self, comp_model_value);
        Some(Self {
            model_id: rd_i32(src, std::mem::offset_of!(Self, model_id)),
            blending_mode_id: rd_i32(src, std::mem::offset_of!(Self, blending_mode_id)),
            log2_scale_factor: rd_i32(src, std::mem::offset_of!(Self, log2_scale_factor)),
            component_model_present: std::array::from_fn(|i| rd_i32(src, o_cmp + i * 4)),
            num_intensity_intervals: std::array::from_fn(|i| rd_u16(src, o_nii + i * 2)),
            num_model_values: std::array::from_fn(|i| rd_u8(src, o_nmv + i)),
            intensity_interval_lower_bound: std::array::from_fn(|c| {
                std::array::from_fn(|i| rd_u8(src, o_lb + c * 256 + i))
            }),
            intensity_interval_upper_bound: std::array::from_fn(|c| {
                std::array::from_fn(|i| rd_u8(src, o_ub + c * 256 + i))
            }),
            comp_model_value: std::array::from_fn(|c| {
                std::array::from_fn(|iv| {
                    std::array::from_fn(|mv| rd_i16(src, o_cmv + ((c * 256 + iv) * 6 + mv) * 2))
                })
            }),
        })
    }

    /// Encode the H.274 union view (native endian, exact C layout). Returns
    /// `false` when `dst` is shorter than [`Self::SIZE`].
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        dst[..Self::SIZE].fill(0);
        let o_cmp = std::mem::offset_of!(Self, component_model_present);
        let o_nii = std::mem::offset_of!(Self, num_intensity_intervals);
        let o_nmv = std::mem::offset_of!(Self, num_model_values);
        let o_lb = std::mem::offset_of!(Self, intensity_interval_lower_bound);
        let o_ub = std::mem::offset_of!(Self, intensity_interval_upper_bound);
        let o_cmv = std::mem::offset_of!(Self, comp_model_value);
        wr_i32(dst, std::mem::offset_of!(Self, model_id), self.model_id);
        wr_i32(dst, std::mem::offset_of!(Self, blending_mode_id), self.blending_mode_id);
        wr_i32(dst, std::mem::offset_of!(Self, log2_scale_factor), self.log2_scale_factor);
        for i in 0..3 {
            wr_i32(dst, o_cmp + i * 4, self.component_model_present[i]);
            wr_u16(dst, o_nii + i * 2, self.num_intensity_intervals[i]);
            wr_u8(dst, o_nmv + i, self.num_model_values[i]);
        }
        for c in 0..3 {
            for i in 0..256 {
                wr_u8(dst, o_lb + c * 256 + i, self.intensity_interval_lower_bound[c][i]);
                wr_u8(dst, o_ub + c * 256 + i, self.intensity_interval_upper_bound[c][i]);
            }
            for iv in 0..256 {
                for mv in 0..6 {
                    wr_i16(
                        dst,
                        o_cmv + ((c * 256 + iv) * 6 + mv) * 2,
                        self.comp_model_value[c][iv][mv],
                    );
                }
            }
        }
        true
    }

    /// Convenience: [`Self::write_to`] into a fresh [`Self::SIZE`]-byte buffer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; Self::SIZE];
        assert!(self.write_to(&mut out));
        out
    }
}

impl AVFilmGrainParams {
    /// `sizeof(AVFilmGrainParams)`.
    pub const SIZE: usize = AVFILMGRAINPARAMS_SIZE;

    /// Decode a side-data payload (native endian, exact C layout). The union
    /// member is read according to `type_`, exactly like C consumers. Returns
    /// `None` when the buffer is shorter than [`Self::SIZE`].
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let type_ = rd_i32(src, std::mem::offset_of!(FilmGrainParamsLayout, type_));
        let codec_off = std::mem::offset_of!(FilmGrainParamsLayout, codec);
        let codec = if type_ == film_grain_type::H274 {
            AVFilmGrainCodecParams::H274(AVFilmGrainH274Params::from_bytes(&src[codec_off..])?)
        } else {
            AVFilmGrainCodecParams::Aom(AVFilmGrainAOMParams::from_bytes(&src[codec_off..])?)
        };
        Some(Self {
            type_,
            seed: rd_u64(src, std::mem::offset_of!(FilmGrainParamsLayout, seed)),
            width: rd_i32(src, std::mem::offset_of!(FilmGrainParamsLayout, width)),
            height: rd_i32(src, std::mem::offset_of!(FilmGrainParamsLayout, height)),
            subsampling_x: rd_i32(src, std::mem::offset_of!(FilmGrainParamsLayout, subsampling_x)),
            subsampling_y: rd_i32(src, std::mem::offset_of!(FilmGrainParamsLayout, subsampling_y)),
            color_range: rd_i32(src, std::mem::offset_of!(FilmGrainParamsLayout, color_range)),
            color_primaries: rd_i32(src, std::mem::offset_of!(FilmGrainParamsLayout, color_primaries)),
            color_trc: rd_i32(src, std::mem::offset_of!(FilmGrainParamsLayout, color_trc)),
            color_space: rd_i32(src, std::mem::offset_of!(FilmGrainParamsLayout, color_space)),
            bit_depth_luma: rd_i32(src, std::mem::offset_of!(FilmGrainParamsLayout, bit_depth_luma)),
            bit_depth_chroma: rd_i32(src, std::mem::offset_of!(FilmGrainParamsLayout, bit_depth_chroma)),
            codec,
        })
    }

    /// Encode into a side-data payload (native endian, exact C layout; the
    /// buffer is zeroed first, like the C `av_mallocz` payload). Returns
    /// `false` when `dst` is shorter than [`Self::SIZE`].
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        dst[..Self::SIZE].fill(0);
        wr_i32(dst, std::mem::offset_of!(FilmGrainParamsLayout, type_), self.type_);
        wr_u64(dst, std::mem::offset_of!(FilmGrainParamsLayout, seed), self.seed);
        wr_i32(dst, std::mem::offset_of!(FilmGrainParamsLayout, width), self.width);
        wr_i32(dst, std::mem::offset_of!(FilmGrainParamsLayout, height), self.height);
        wr_i32(dst, std::mem::offset_of!(FilmGrainParamsLayout, subsampling_x), self.subsampling_x);
        wr_i32(dst, std::mem::offset_of!(FilmGrainParamsLayout, subsampling_y), self.subsampling_y);
        wr_i32(dst, std::mem::offset_of!(FilmGrainParamsLayout, color_range), self.color_range);
        wr_i32(dst, std::mem::offset_of!(FilmGrainParamsLayout, color_primaries), self.color_primaries);
        wr_i32(dst, std::mem::offset_of!(FilmGrainParamsLayout, color_trc), self.color_trc);
        wr_i32(dst, std::mem::offset_of!(FilmGrainParamsLayout, color_space), self.color_space);
        wr_i32(dst, std::mem::offset_of!(FilmGrainParamsLayout, bit_depth_luma), self.bit_depth_luma);
        wr_i32(dst, std::mem::offset_of!(FilmGrainParamsLayout, bit_depth_chroma), self.bit_depth_chroma);
        let codec_off = std::mem::offset_of!(FilmGrainParamsLayout, codec);
        match &self.codec {
            AVFilmGrainCodecParams::Aom(p) => p.write_to(&mut dst[codec_off..]),
            AVFilmGrainCodecParams::H274(p) => p.write_to(&mut dst[codec_off..]),
        }
    }

    /// Convenience: [`Self::write_to`] into a fresh [`Self::SIZE`]-byte buffer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; Self::SIZE];
        assert!(self.write_to(&mut out));
        out
    }
}

/// `av_film_grain_params_alloc()`: allocate zeroed parameters. `size`, when
/// given, receives `sizeof(AVFilmGrainParams)` on success and 0 when the
/// modelled `av_mallocz` fails (`av_max_alloc` limit).
pub fn av_film_grain_params_alloc(size: Option<&mut usize>) -> Option<AVFilmGrainParams> {
    let ok = av_max_alloc_get() >= AVFILMGRAINPARAMS_SIZE;
    if let Some(size) = size {
        *size = if ok { AVFILMGRAINPARAMS_SIZE } else { 0 };
    }
    if !ok {
        return None;
    }
    Some(AVFilmGrainParams::default())
}

/// `av_film_grain_params_create_side_data()`: allocate a complete parameter
/// set as frame side data with the C defaults (all colors unspecified).
pub fn av_film_grain_params_create_side_data(frame: &mut AVFrame) -> Option<&mut AVFrameSideData> {
    // av_frame_new_side_data() -> av_buffer_alloc() -> av_malloc(size).
    if av_max_alloc_get() < AVFILMGRAINPARAMS_SIZE {
        return None;
    }
    let side_data = av_frame_new_side_data(
        frame,
        frame_side_data::FILM_GRAIN_PARAMS,
        AVFILMGRAINPARAMS_SIZE,
    )?;
    let params = AVFilmGrainParams {
        color_range: frame_color::AVCOL_RANGE_UNSPECIFIED,
        color_primaries: frame_color::AVCOL_PRI_UNSPECIFIED,
        color_trc: frame_color::AVCOL_TRC_UNSPECIFIED,
        color_space: frame_color::AVCOL_SPC_UNSPECIFIED,
        ..Default::default()
    };
    params.write_to(side_data.buf.make_mut());
    Some(side_data)
}

/// `av_film_grain_params_select()`: the most appropriate parameter set for
/// the frame, honoring format, resolution and video signal characteristics.
/// Returns a copy of the selected parameters (C returns a pointer into the
/// frame's side data).
#[must_use]
pub fn av_film_grain_params_select(frame: &AVFrame) -> Option<AVFilmGrainParams> {
    let desc = av_pix_fmt_desc_get(frame.format)?;

    // There are no YUV formats with different bit depth per component,
    // so both are the first component's depth.
    let bit_depth_luma = desc.comp[0].depth;
    let bit_depth_chroma = desc.comp[0].depth;

    let mut best: Option<AVFilmGrainParams> = None;
    for sd in &frame.side_data {
        if sd.type_ != frame_side_data::FILM_GRAIN_PARAMS {
            continue;
        }
        let Some(fgp) = AVFilmGrainParams::from_bytes(sd.data()) else {
            continue;
        };
        if fgp.width != 0 && fgp.width > frame.width
            || fgp.height != 0 && fgp.height > frame.height
        {
            continue;
        }

        // CHECK(a, b, unspec): mismatch only when both sides are specified.
        macro_rules! check {
            ($a:expr, $b:expr, $unspec:expr) => {
                if $a != $unspec && $b != $unspec && $a != $b {
                    continue;
                }
            };
        }
        check!(fgp.bit_depth_luma, bit_depth_luma, 0);
        check!(fgp.bit_depth_chroma, bit_depth_chroma, 0);
        check!(fgp.color_range, frame.color_range, frame_color::AVCOL_RANGE_UNSPECIFIED);
        check!(fgp.color_primaries, frame.color_primaries, frame_color::AVCOL_PRI_UNSPECIFIED);
        check!(fgp.color_trc, frame.color_trc, frame_color::AVCOL_TRC_UNSPECIFIED);
        check!(fgp.color_space, frame.colorspace, frame_color::AVCOL_SPC_UNSPECIFIED);

        match fgp.type_ {
            film_grain_type::NONE => continue,
            film_grain_type::AV1 => {
                // AOM FGS needs an exact match for the chroma resolution.
                if fgp.subsampling_x != desc.log2_chroma_w
                    || fgp.subsampling_y != desc.log2_chroma_h
                {
                    continue;
                }
            }
            film_grain_type::H274 => {
                // H.274 FGS can be adapted to any lower chroma resolution.
                if fgp.subsampling_x > desc.log2_chroma_w
                    || fgp.subsampling_y > desc.log2_chroma_h
                {
                    continue;
                }
            }
            _ => {}
        }

        if best
            .as_ref()
            .is_none_or(|b| b.width < fgp.width || b.height < fgp.height)
        {
            best = Some(fgp);
        }
    }

    best
}
