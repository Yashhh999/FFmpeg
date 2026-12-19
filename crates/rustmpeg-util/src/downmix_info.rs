//! `libavutil/downmix_info.c` (release/9.1) port: audio downmix metadata and
//! the remixing matrix.
//!
//! API mapping vs the C header:
//! * `AVDownmixInfo` is a `#[repr(C)]` struct with the exact C field order
//!   and types (`SIZE` = C `sizeof`, 48 on the x86-64 oracle).
//! * `av_downmix_info_update_side_data(AVFrame *frame)` returns the
//!   [`AVFrameSideData`] (existing entry reused, new one zero-initialized),
//!   or `None` where C returns NULL.
//! * `AVDownmixMatrix` is the C header struct plus the trailing coefficient
//!   array as a `Vec<AVDownmixCoeff>`: C allocates one block and reaches the
//!   coeffs with `coeffs_offset`, safe Rust cannot build that self-reference,
//!   so the coeffs are a separate field and the inline header accessor
//!   `av_downmix_matrix_coeff()` becomes [`AVDownmixMatrix::coeff`] /
//!   [`AVDownmixMatrix::coeff_mut`] (bounds-checked; C does not check).
//! * `av_downmix_matrix_alloc()` keeps the `size_t *out_size` out-parameter
//!   as `Option<&mut usize>` and returns `Option<AVDownmixMatrix>`.
//!
//! `AVDownmixInfo` also has `from_bytes` / `write_to` codecs for the exact
//! native-endian C memory layout used by side-data payloads.

use crate::frame::{
    av_frame_get_side_data, av_frame_new_side_data, frame_side_data, AVFrame, AVFrameSideData,
};
use crate::mem::av_max_alloc_get;

/// `MAX_CHANNELS` in downmix_info.c.
pub const AV_DOWNMIX_MAX_CHANNELS: i32 = 64;

/// `enum AVDownmixType` (downmix_info.h).
pub mod downmix_type {
    /// `AV_DOWNMIX_TYPE_UNKNOWN`.
    pub const UNKNOWN: i32 = 0;
    /// `AV_DOWNMIX_TYPE_LORO` (Lo/Ro 2-channel downmix).
    pub const LORO: i32 = 1;
    /// `AV_DOWNMIX_TYPE_LTRT` (Lt/Rt, Dolby Surround compatible).
    pub const LTRT: i32 = 2;
    /// `AV_DOWNMIX_TYPE_DPLII` (Lt/Rt, Dolby Pro Logic II compatible).
    pub const DPLII: i32 = 3;
    /// `AV_DOWNMIX_TYPE_NB` (not part of the ABI).
    pub const NB: i32 = 4;
}

/// `AVDownmixInfo` (downmix_info.h).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct AVDownmixInfo {
    /// `enum AVDownmixType` preferred by the mastering engineer.
    pub preferred_downmix_type: i32,
    /// Nominal level of the center channel during a regular downmix.
    pub center_mix_level: f64,
    /// Nominal level of the center channel during an Lt/Rt downmix.
    pub center_mix_level_ltrt: f64,
    /// Nominal level of the surround channels during a regular downmix.
    pub surround_mix_level: f64,
    /// Nominal level of the surround channels during an Lt/Rt downmix.
    pub surround_mix_level_ltrt: f64,
    /// Level at which LFE is mixed into L/R during downmixing.
    pub lfe_mix_level: f64,
}

/// `sizeof(AVDownmixInfo)` on the oracle (x86-64).
pub const AVDOWNMIXINFO_SIZE: usize = std::mem::size_of::<AVDownmixInfo>();

impl AVDownmixInfo {
    /// `sizeof(AVDownmixInfo)`.
    pub const SIZE: usize = AVDOWNMIXINFO_SIZE;

    /// Decode a side-data payload (native endian, exact C layout). Returns
    /// `None` when the buffer is shorter than [`Self::SIZE`].
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let f64_at = |o: usize| f64::from_ne_bytes(src[o..o + 8].try_into().expect("8 bytes"));
        Some(Self {
            preferred_downmix_type: i32::from_ne_bytes(
                src[std::mem::offset_of!(Self, preferred_downmix_type)
                    ..std::mem::offset_of!(Self, preferred_downmix_type) + 4]
                    .try_into()
                    .expect("4 bytes"),
            ),
            center_mix_level: f64_at(std::mem::offset_of!(Self, center_mix_level)),
            center_mix_level_ltrt: f64_at(std::mem::offset_of!(Self, center_mix_level_ltrt)),
            surround_mix_level: f64_at(std::mem::offset_of!(Self, surround_mix_level)),
            surround_mix_level_ltrt: f64_at(std::mem::offset_of!(Self, surround_mix_level_ltrt)),
            lfe_mix_level: f64_at(std::mem::offset_of!(Self, lfe_mix_level)),
        })
    }

    /// Encode into a side-data payload (native endian, exact C layout).
    /// Returns `false` when `dst` is shorter than [`Self::SIZE`].
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        let o = std::mem::offset_of!(Self, preferred_downmix_type);
        dst[o..o + 4].copy_from_slice(&self.preferred_downmix_type.to_ne_bytes());
        let mut put_f64 = |o: usize, v: f64| dst[o..o + 8].copy_from_slice(&v.to_ne_bytes());
        put_f64(
            std::mem::offset_of!(Self, center_mix_level),
            self.center_mix_level,
        );
        put_f64(
            std::mem::offset_of!(Self, center_mix_level_ltrt),
            self.center_mix_level_ltrt,
        );
        put_f64(
            std::mem::offset_of!(Self, surround_mix_level),
            self.surround_mix_level,
        );
        put_f64(
            std::mem::offset_of!(Self, surround_mix_level_ltrt),
            self.surround_mix_level_ltrt,
        );
        put_f64(
            std::mem::offset_of!(Self, lfe_mix_level),
            self.lfe_mix_level,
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

/// `av_downmix_info_update_side_data()`: get the frame's downmix side data
/// for editing, creating it (zero-initialized) when absent.
pub fn av_downmix_info_update_side_data(frame: &mut AVFrame) -> Option<&mut AVFrameSideData> {
    if av_frame_get_side_data(frame, frame_side_data::DOWNMIX_INFO).is_none() {
        // av_frame_new_side_data() -> av_buffer_alloc() -> av_malloc(size).
        if av_max_alloc_get() < AVDOWNMIXINFO_SIZE {
            return None;
        }
        let side_data =
            av_frame_new_side_data(frame, frame_side_data::DOWNMIX_INFO, AVDOWNMIXINFO_SIZE)?;
        // C: memset(side_data->data, 0, sizeof(AVDownmixInfo)).
        side_data.buf.make_mut().fill(0);
    }
    frame
        .side_data
        .iter_mut()
        .find(|sd| sd.type_ == frame_side_data::DOWNMIX_INFO)
}

/// `AVDownmixCoeff` (downmix_info.h): one matrix coefficient.
pub type AVDownmixCoeff = f64;

/// `AVDownmixMatrix` (downmix_info.h) plus the trailing coefficient array.
#[derive(Debug, Clone, PartialEq)]
pub struct AVDownmixMatrix {
    /// `enum AVDownmixType`; the output channel count is derived from it.
    pub downmix_type: i32,
    /// Input channel count.
    pub in_ch_count: i32,
    /// Amount of coefficients in the matrix.
    pub nb_coeffs: u32,
    /// C ABI offset of the coefficient array inside the allocated block.
    pub coeffs_offset: usize,
    /// The coefficient array (C: `AVDownmixCoeff[]` stored at
    /// `coeffs_offset` inside the same allocation).
    pub coeffs: Vec<AVDownmixCoeff>,
}

/// The C `AVDownmixMatrix` prefix, used only to compute the ABI
/// `coeffs_offset` exactly like C's
/// `offsetof(struct { AVDownmixMatrix p; AVDownmixCoeff b; }, b)`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DownmixMatrixAbi {
    downmix_type: i32,
    in_ch_count: i32,
    nb_coeffs: u32,
    coeffs_offset: usize,
}

#[repr(C)]
struct DownmixMatrixAndCoeff {
    matrix: DownmixMatrixAbi,
    coeff: AVDownmixCoeff,
}

/// `offsetof(struct TestStruct, b)` from downmix_info.c.
pub const AV_DOWNMIX_MATRIX_COEFFS_OFFSET: usize =
    std::mem::offset_of!(DownmixMatrixAndCoeff, coeff);

impl AVDownmixMatrix {
    /// `av_downmix_matrix_coeff()` (inline in the header): the weight of
    /// input channel `in_` in output channel `out`. Bounds-checked (the C
    /// inline documents the valid ranges but does not check them).
    #[must_use]
    pub fn coeff(&self, out: u32, in_: u32) -> Option<AVDownmixCoeff> {
        let idx = in_ as usize + self.in_ch_count as usize * out as usize;
        self.coeffs.get(idx).copied()
    }

    /// Mutable [`Self::coeff`].
    pub fn coeff_mut(&mut self, out: u32, in_: u32) -> Option<&mut AVDownmixCoeff> {
        let idx = in_ as usize + self.in_ch_count as usize * out as usize;
        self.coeffs.get_mut(idx)
    }

    /// Bytes of the C allocation: `coeffs_offset + sizeof(coeff) * nb_coeffs`.
    #[must_use]
    pub fn size(&self) -> usize {
        self.coeffs_offset + std::mem::size_of::<AVDownmixCoeff>() * self.nb_coeffs as usize
    }
}

/// `type_map[]`: output channel count per `enum AVDownmixType` (the C array
/// uses designated initializers; indices UNKNOWN..DPLII).
const TYPE_MAP: [i32; 4] = [0, 2, 2, 2];

/// `av_downmix_matrix_alloc()`: allocate a matrix of `type` for
/// `in_ch_count` input channels, zero-initialized.
pub fn av_downmix_matrix_alloc(
    type_: i32,
    in_ch_count: i32,
    out_size: Option<&mut usize>,
) -> Option<AVDownmixMatrix> {
    let coeffs_offset = AV_DOWNMIX_MATRIX_COEFFS_OFFSET;
    let mut size = coeffs_offset;

    if (type_ as u32) >= TYPE_MAP.len() as u32 || (in_ch_count as u32) > AV_DOWNMIX_MAX_CHANNELS as u32
    {
        return None;
    }

    let nb_coeffs = (TYPE_MAP[type_ as usize] * in_ch_count) as u32;
    size += std::mem::size_of::<AVDownmixCoeff>() * nb_coeffs as usize;

    if av_max_alloc_get() < size {
        return None;
    }

    if let Some(out_size) = out_size {
        *out_size = size;
    }

    Some(AVDownmixMatrix {
        downmix_type: type_,
        nb_coeffs,
        in_ch_count,
        coeffs_offset,
        coeffs: vec![0.0; nb_coeffs as usize],
    })
}
