//! `libavutil/spherical.c` (release/9.1) port: spherical video mapping
//! metadata.
//!
//! API mapping vs the C header:
//! * `AVSphericalMapping` is a `#[repr(C)]` struct with the exact C field
//!   order and types, so [`AVSphericalMapping::SIZE`] is the C
//!   `sizeof(AVSphericalMapping)` (36 on the x86-64 oracle).
//! * `av_spherical_alloc(size_t *size)` keeps the `size` out-parameter as
//!   `Option<&mut usize>` (set to 0 when the modelled `av_mallocz` fails).
//! * `av_spherical_tile_bounds()` returns the four `size_t` outputs as a
//!   tuple `(left, top, right, bottom)` instead of pointer out-parameters.
//! * `av_spherical_projection_name()` returns the C string as `&'static str`.
//!
//! Side data payloads are byte buffers in this crate, so the struct also has
//! [`AVSphericalMapping::from_bytes`] / [`AVSphericalMapping::write_to`],
//! which encode the exact native-endian C memory layout.

use crate::avstring::av_strstart;
use crate::mem::av_max_alloc_get;

/// `enum AVSphericalProjection` (spherical.h).
pub mod spherical_projection {
    /// `AV_SPHERICAL_EQUIRECTANGULAR`.
    pub const EQUIRECTANGULAR: i32 = 0;
    /// `AV_SPHERICAL_CUBEMAP`.
    pub const CUBEMAP: i32 = 1;
    /// `AV_SPHERICAL_EQUIRECTANGULAR_TILE`.
    pub const EQUIRECTANGULAR_TILE: i32 = 2;
    /// `AV_SPHERICAL_HALF_EQUIRECTANGULAR`.
    pub const HALF_EQUIRECTANGULAR: i32 = 3;
    /// `AV_SPHERICAL_RECTILINEAR`.
    pub const RECTILINEAR: i32 = 4;
    /// `AV_SPHERICAL_FISHEYE`.
    pub const FISHEYE: i32 = 5;
    /// `AV_SPHERICAL_PARAMETRIC_IMMERSIVE`.
    pub const PARAMETRIC_IMMERSIVE: i32 = 6;
}

/// `AVSphericalMapping` (spherical.h): projection, orientation and bounding
/// rectangle of a mapped spherical video surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AVSphericalMapping {
    /// `enum AVSphericalProjection`.
    pub projection: i32,
    /// Rotation around the up vector, 16.16 fixed point.
    pub yaw: i32,
    /// Rotation around the right vector, 16.16 fixed point.
    pub pitch: i32,
    /// Rotation around the forward vector, 16.16 fixed point.
    pub roll: i32,
    /// Distance from the left edge, 0.32 fixed point.
    pub bound_left: u32,
    /// Distance from the top edge, 0.32 fixed point.
    pub bound_top: u32,
    /// Distance from the right edge, 0.32 fixed point.
    pub bound_right: u32,
    /// Distance from the bottom edge, 0.32 fixed point.
    pub bound_bottom: u32,
    /// Padding from the edge of each cube face.
    pub padding: u32,
}

/// `sizeof(AVSphericalMapping)` on the oracle (x86-64).
pub const AVSPHERICALMAPPING_SIZE: usize = std::mem::size_of::<AVSphericalMapping>();

impl AVSphericalMapping {
    /// `sizeof(AVSphericalMapping)`.
    pub const SIZE: usize = AVSPHERICALMAPPING_SIZE;

    /// Decode a side-data payload (native endian, exact C layout). Returns
    /// `None` when the buffer is shorter than [`Self::SIZE`].
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let i32_at = |o: usize| i32::from_ne_bytes(src[o..o + 4].try_into().expect("4 bytes"));
        let u32_at = |o: usize| u32::from_ne_bytes(src[o..o + 4].try_into().expect("4 bytes"));
        Some(Self {
            projection: i32_at(std::mem::offset_of!(Self, projection)),
            yaw: i32_at(std::mem::offset_of!(Self, yaw)),
            pitch: i32_at(std::mem::offset_of!(Self, pitch)),
            roll: i32_at(std::mem::offset_of!(Self, roll)),
            bound_left: u32_at(std::mem::offset_of!(Self, bound_left)),
            bound_top: u32_at(std::mem::offset_of!(Self, bound_top)),
            bound_right: u32_at(std::mem::offset_of!(Self, bound_right)),
            bound_bottom: u32_at(std::mem::offset_of!(Self, bound_bottom)),
            padding: u32_at(std::mem::offset_of!(Self, padding)),
        })
    }

    /// Encode into a side-data payload (native endian, exact C layout).
    /// Returns `false` when `dst` is shorter than [`Self::SIZE`].
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        fn put_i32(dst: &mut [u8], o: usize, v: i32) {
            dst[o..o + 4].copy_from_slice(&v.to_ne_bytes());
        }
        fn put_u32(dst: &mut [u8], o: usize, v: u32) {
            dst[o..o + 4].copy_from_slice(&v.to_ne_bytes());
        }
        put_i32(dst, std::mem::offset_of!(Self, projection), self.projection);
        put_i32(dst, std::mem::offset_of!(Self, yaw), self.yaw);
        put_i32(dst, std::mem::offset_of!(Self, pitch), self.pitch);
        put_i32(dst, std::mem::offset_of!(Self, roll), self.roll);
        put_u32(dst, std::mem::offset_of!(Self, bound_left), self.bound_left);
        put_u32(dst, std::mem::offset_of!(Self, bound_top), self.bound_top);
        put_u32(dst, std::mem::offset_of!(Self, bound_right), self.bound_right);
        put_u32(dst, std::mem::offset_of!(Self, bound_bottom), self.bound_bottom);
        put_u32(dst, std::mem::offset_of!(Self, padding), self.padding);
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

impl Default for AVSphericalMapping {
    /// The value [`av_spherical_alloc`] returns: zeroed fields with
    /// `projection = AV_SPHERICAL_RECTILINEAR` (the C code `av_mallocz`es then
    /// assigns the projection).
    fn default() -> Self {
        Self {
            projection: spherical_projection::RECTILINEAR,
            yaw: 0,
            pitch: 0,
            roll: 0,
            bound_left: 0,
            bound_top: 0,
            bound_right: 0,
            bound_bottom: 0,
            padding: 0,
        }
    }
}

/// `av_spherical_alloc()`: allocate a mapping with default values. `size`,
/// when given, receives `sizeof(AVSphericalMapping)` on success and 0 when
/// the modelled `av_mallocz` fails (`av_max_alloc` limit).
pub fn av_spherical_alloc(size: Option<&mut usize>) -> Option<AVSphericalMapping> {
    let ok = av_max_alloc_get() >= AVSPHERICALMAPPING_SIZE;
    if let Some(size) = size {
        *size = if ok { AVSPHERICALMAPPING_SIZE } else { 0 };
    }
    if !ok {
        return None;
    }
    Some(AVSphericalMapping::default())
}

/// `av_spherical_tile_bounds()`: convert the 0.32 fixed-point bounding
/// fields to pixel margins, returning `(left, top, right, bottom)`.
///
/// The C expression `UINT32_MAX - bound_right - bound_left` is computed in
/// `uint32_t` arithmetic (wrapping); the Rust port uses `wrapping_sub`
/// identically. C divides by zero (undefined behavior) when
/// `bound_left + bound_right == UINT32_MAX`, so this function panics there.
#[must_use]
pub fn av_spherical_tile_bounds(
    map: &AVSphericalMapping,
    width: usize,
    height: usize,
) -> (usize, usize, usize, usize) {
    // conversion from 0.32 coordinates to pixels
    let orig_width = (width as u64)
        .wrapping_mul(u64::from(u32::MAX))
        / u64::from(u32::MAX.wrapping_sub(map.bound_right).wrapping_sub(map.bound_left));
    let orig_height = (height as u64)
        .wrapping_mul(u64::from(u32::MAX))
        / u64::from(
            u32::MAX
                .wrapping_sub(map.bound_bottom)
                .wrapping_sub(map.bound_top),
        );

    // add a (UINT32_MAX - 1) to round up integer division
    let left = orig_width
        .wrapping_mul(u64::from(map.bound_left))
        .wrapping_add(u64::from(u32::MAX) - 1)
        / u64::from(u32::MAX);
    let top = orig_height
        .wrapping_mul(u64::from(map.bound_top))
        .wrapping_add(u64::from(u32::MAX) - 1)
        / u64::from(u32::MAX);
    let right = orig_width.wrapping_sub(width as u64).wrapping_sub(left);
    let bottom = orig_height.wrapping_sub(height as u64).wrapping_sub(top);

    (left as usize, top as usize, right as usize, bottom as usize)
}

/// `spherical_projection_names[]`: index = `enum AVSphericalProjection`.
const SPHERICAL_PROJECTION_NAMES: [&str; 7] = [
    "equirectangular",
    "cubemap",
    "tiled equirectangular",
    "half equirectangular",
    "rectilinear",
    "fisheye",
    "parametric immersive",
];

/// `av_spherical_projection_name()`: the projection's name, or `"unknown"`.
#[must_use]
pub fn av_spherical_projection_name(projection: i32) -> &'static str {
    if (projection as u32) >= SPHERICAL_PROJECTION_NAMES.len() as u32 {
        return "unknown";
    }
    SPHERICAL_PROJECTION_NAMES[projection as usize]
}

/// `av_spherical_from_name()`: the projection with that name (prefix match,
/// like `av_strstart`), or -1.
#[must_use]
pub fn av_spherical_from_name(name: &str) -> i32 {
    for (i, projection_name) in SPHERICAL_PROJECTION_NAMES.iter().enumerate() {
        if av_strstart(name, projection_name).is_some() {
            return i as i32;
        }
    }
    -1
}
