//! `libavutil/ambient_viewing_environment.c` (release/9.1) port: H.274
//! ambient viewing environment metadata.
//!
//! API mapping vs the C header:
//! * `AVAmbientViewingEnvironment` is a `#[repr(C)]` struct with the exact
//!   C field order and types, so [`AVAmbientViewingEnvironment::SIZE`] is the
//!   C `sizeof` (24 on the x86-64 oracle).
//! * `av_ambient_viewing_environment_alloc(size_t *size)` keeps the `size`
//!   out-parameter as `Option<&mut usize>` (set to 0 when the modelled
//!   `av_mallocz` fails) and returns `Option<...>` for the C NULL.
//! * `av_ambient_viewing_environment_create_side_data()` returns the
//!   newly-created [`AVFrameSideData`] (the C function returns a pointer to
//!   its payload; the payload bytes are reached through `side_data.buf`).
//!
//! Side data payloads are byte buffers in this crate, so the struct also has
//! [`AVAmbientViewingEnvironment::from_bytes`] /
//! [`AVAmbientViewingEnvironment::write_to`] codecs for the exact
//! native-endian C memory layout.

use crate::frame::{av_frame_new_side_data, frame_side_data, AVFrame, AVFrameSideData};
use crate::mem::av_max_alloc_get;
use crate::rational::AVRational;

/// `AVAmbientViewingEnvironment` (ambient_viewing_environment.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AVAmbientViewingEnvironment {
    /// Environmental illuminance in lux.
    pub ambient_illuminance: AVRational,
    /// Normalized x chromaticity coordinate of the ambient light.
    pub ambient_light_x: AVRational,
    /// Normalized y chromaticity coordinate of the ambient light.
    pub ambient_light_y: AVRational,
}

/// `sizeof(AVAmbientViewingEnvironment)` on the oracle (x86-64).
pub const AVAMBIENTVIEWINGENVIRONMENT_SIZE: usize =
    std::mem::size_of::<AVAmbientViewingEnvironment>();

impl AVAmbientViewingEnvironment {
    /// `sizeof(AVAmbientViewingEnvironment)`.
    pub const SIZE: usize = AVAMBIENTVIEWINGENVIRONMENT_SIZE;

    /// Decode a side-data payload (native endian, exact C layout). Returns
    /// `None` when the buffer is shorter than [`Self::SIZE`].
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let q = |o: usize| {
            AVRational::new(
                i32::from_ne_bytes(src[o..o + 4].try_into().expect("4 bytes")),
                i32::from_ne_bytes(src[o + 4..o + 8].try_into().expect("4 bytes")),
            )
        };
        Some(Self {
            ambient_illuminance: q(std::mem::offset_of!(Self, ambient_illuminance)),
            ambient_light_x: q(std::mem::offset_of!(Self, ambient_light_x)),
            ambient_light_y: q(std::mem::offset_of!(Self, ambient_light_y)),
        })
    }

    /// Encode into a side-data payload (native endian, exact C layout).
    /// Returns `false` when `dst` is shorter than [`Self::SIZE`].
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        fn put_q(dst: &mut [u8], o: usize, q: AVRational) {
            dst[o..o + 4].copy_from_slice(&q.num.to_ne_bytes());
            dst[o + 4..o + 8].copy_from_slice(&q.den.to_ne_bytes());
        }
        put_q(
            dst,
            std::mem::offset_of!(Self, ambient_illuminance),
            self.ambient_illuminance,
        );
        put_q(
            dst,
            std::mem::offset_of!(Self, ambient_light_x),
            self.ambient_light_x,
        );
        put_q(
            dst,
            std::mem::offset_of!(Self, ambient_light_y),
            self.ambient_light_y,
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

impl Default for AVAmbientViewingEnvironment {
    /// `get_defaults()`: every rational is `{ 0, 1 }`.
    fn default() -> Self {
        Self {
            ambient_illuminance: AVRational::new(0, 1),
            ambient_light_x: AVRational::new(0, 1),
            ambient_light_y: AVRational::new(0, 1),
        }
    }
}

/// `av_ambient_viewing_environment_alloc()`.
pub fn av_ambient_viewing_environment_alloc(
    size: Option<&mut usize>,
) -> Option<AVAmbientViewingEnvironment> {
    let ok = av_max_alloc_get() >= AVAMBIENTVIEWINGENVIRONMENT_SIZE;
    if let Some(size) = size {
        *size = if ok {
            AVAMBIENTVIEWINGENVIRONMENT_SIZE
        } else {
            0
        };
    }
    if !ok {
        return None;
    }
    Some(AVAmbientViewingEnvironment::default())
}

/// `av_ambient_viewing_environment_create_side_data()`.
pub fn av_ambient_viewing_environment_create_side_data(
    frame: &mut AVFrame,
) -> Option<&mut AVFrameSideData> {
    if av_max_alloc_get() < AVAMBIENTVIEWINGENVIRONMENT_SIZE {
        return None;
    }
    let side_data = av_frame_new_side_data(
        frame,
        frame_side_data::AMBIENT_VIEWING_ENVIRONMENT,
        AVAMBIENTVIEWINGENVIRONMENT_SIZE,
    )?;
    // C: memset(side_data->data, 0, side_data->size); get_defaults(...).
    AVAmbientViewingEnvironment::default().write_to(side_data.buf.make_mut());
    Some(side_data)
}
