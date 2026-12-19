//! `libavutil/mastering_display_metadata.c` (release/9.1) port: SMPTE 2086
//! mastering display colour volume and CTA-861.3 content light metadata.
//!
//! API mapping vs the C header:
//! * `AVMasteringDisplayMetadata` / `AVContentLightMetadata` are `#[repr(C)]`
//!   structs with the exact C field order and types; `SIZE` is the C
//!   `sizeof(...)` (88 / 8 on the x86-64 oracle).
//! * The allocation helpers keep the `size_t *size` out-parameter as
//!   `Option<&mut usize>` (set to 0 when the modelled `av_mallocz` fails) and
//!   return `Option<...>` where C returns NULL on failure.
//! * `av_*_create_side_data(AVFrame *frame)` returns the newly-created
//!   [`AVFrameSideData`] (the C function returns a pointer to its payload;
//!   the payload bytes are reached through `side_data.buf`).
//!
//! Side data payloads are byte buffers in this crate, so both structs also
//! have `from_bytes` / `write_to` codecs for the exact native-endian C
//! memory layout.

use crate::frame::{
    av_frame_new_side_data, frame_side_data, AVFrame, AVFrameSideData,
};
use crate::mem::av_max_alloc_get;
use crate::rational::AVRational;

/// `AVMasteringDisplayMetadata` (mastering_display_metadata.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AVMasteringDisplayMetadata {
    /// CIE 1931 xy chromaticity coords of color primaries (r, g, b order).
    pub display_primaries: [[AVRational; 2]; 3],
    /// CIE 1931 xy chromaticity coords of white point.
    pub white_point: [AVRational; 2],
    /// Min luminance of mastering display (cd/m^2).
    pub min_luminance: AVRational,
    /// Max luminance of mastering display (cd/m^2).
    pub max_luminance: AVRational,
    /// Flag indicating whether the display primaries (and white point) are set.
    pub has_primaries: i32,
    /// Flag indicating whether the luminance (min_ and max_) have been set.
    pub has_luminance: i32,
}

/// `AVContentLightMetadata` (mastering_display_metadata.h): CTA-861.3
/// content light level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVContentLightMetadata {
    /// Max content light level (cd/m^2).
    pub max_cll: u32,
    /// Max average light level per frame (cd/m^2).
    pub max_fall: u32,
}

/// `sizeof(AVMasteringDisplayMetadata)` on the oracle (x86-64).
pub const AVMASTERINGDISPLAYMETADATA_SIZE: usize = std::mem::size_of::<AVMasteringDisplayMetadata>();
/// `sizeof(AVContentLightMetadata)` on the oracle (x86-64).
pub const AVCONTENTLIGHTMETADATA_SIZE: usize = std::mem::size_of::<AVContentLightMetadata>();

/// `get_defaults()`: every rational set to `{ 0, 1 }`.
fn get_defaults(mastering: &mut AVMasteringDisplayMetadata) {
    for i in 0..3 {
        for j in 0..2 {
            mastering.display_primaries[i][j] = AVRational::new(0, 1);
        }
    }
    mastering.white_point[0] = AVRational::new(0, 1);
    mastering.white_point[1] = AVRational::new(0, 1);
    mastering.min_luminance = AVRational::new(0, 1);
    mastering.max_luminance = AVRational::new(0, 1);
}

impl Default for AVMasteringDisplayMetadata {
    /// The value the C allocation helpers return: a zeroed struct after
    /// `get_defaults()`.
    fn default() -> Self {
        let mut m = Self {
            display_primaries: [[AVRational::new(0, 0); 2]; 3],
            white_point: [AVRational::new(0, 0); 2],
            min_luminance: AVRational::new(0, 0),
            max_luminance: AVRational::new(0, 0),
            has_primaries: 0,
            has_luminance: 0,
        };
        get_defaults(&mut m);
        m
    }
}

/// Read one `AVRational` at byte offset `o`.
fn get_q(src: &[u8], o: usize) -> AVRational {
    AVRational::new(
        i32::from_ne_bytes(src[o..o + 4].try_into().expect("4 bytes")),
        i32::from_ne_bytes(src[o + 4..o + 8].try_into().expect("4 bytes")),
    )
}

/// Write one `AVRational` at byte offset `o`.
fn put_q(dst: &mut [u8], o: usize, q: AVRational) {
    dst[o..o + 4].copy_from_slice(&q.num.to_ne_bytes());
    dst[o + 4..o + 8].copy_from_slice(&q.den.to_ne_bytes());
}

impl AVMasteringDisplayMetadata {
    /// `sizeof(AVMasteringDisplayMetadata)`.
    pub const SIZE: usize = AVMASTERINGDISPLAYMETADATA_SIZE;

    /// Decode a side-data payload (native endian, exact C layout). Returns
    /// `None` when the buffer is shorter than [`Self::SIZE`].
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let mut m = Self {
            display_primaries: [[AVRational::new(0, 0); 2]; 3],
            white_point: [AVRational::new(0, 0); 2],
            min_luminance: AVRational::new(0, 0),
            max_luminance: AVRational::new(0, 0),
            has_primaries: i32::from_ne_bytes(
                src[std::mem::offset_of!(Self, has_primaries)
                    ..std::mem::offset_of!(Self, has_primaries) + 4]
                    .try_into()
                    .expect("4 bytes"),
            ),
            has_luminance: i32::from_ne_bytes(
                src[std::mem::offset_of!(Self, has_luminance)
                    ..std::mem::offset_of!(Self, has_luminance) + 4]
                    .try_into()
                    .expect("4 bytes"),
            ),
        };
        let base = std::mem::offset_of!(Self, display_primaries);
        for i in 0..3 {
            for j in 0..2 {
                m.display_primaries[i][j] = get_q(src, base + (i * 2 + j) * 8);
            }
        }
        let base = std::mem::offset_of!(Self, white_point);
        for j in 0..2 {
            m.white_point[j] = get_q(src, base + j * 8);
        }
        m.min_luminance = get_q(src, std::mem::offset_of!(Self, min_luminance));
        m.max_luminance = get_q(src, std::mem::offset_of!(Self, max_luminance));
        Some(m)
    }

    /// Encode into a side-data payload (native endian, exact C layout).
    /// Returns `false` when `dst` is shorter than [`Self::SIZE`].
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        let base = std::mem::offset_of!(Self, display_primaries);
        for i in 0..3 {
            for j in 0..2 {
                put_q(dst, base + (i * 2 + j) * 8, self.display_primaries[i][j]);
            }
        }
        let base = std::mem::offset_of!(Self, white_point);
        for j in 0..2 {
            put_q(dst, base + j * 8, self.white_point[j]);
        }
        put_q(dst, std::mem::offset_of!(Self, min_luminance), self.min_luminance);
        put_q(dst, std::mem::offset_of!(Self, max_luminance), self.max_luminance);
        dst[std::mem::offset_of!(Self, has_primaries)..std::mem::offset_of!(Self, has_primaries) + 4]
            .copy_from_slice(&self.has_primaries.to_ne_bytes());
        dst[std::mem::offset_of!(Self, has_luminance)..std::mem::offset_of!(Self, has_luminance) + 4]
            .copy_from_slice(&self.has_luminance.to_ne_bytes());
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

impl AVContentLightMetadata {
    /// `sizeof(AVContentLightMetadata)`.
    pub const SIZE: usize = AVCONTENTLIGHTMETADATA_SIZE;

    /// Decode a side-data payload (native endian, exact C layout). Returns
    /// `None` when the buffer is shorter than [`Self::SIZE`].
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            max_cll: u32::from_ne_bytes(src[0..4].try_into().expect("4 bytes")),
            max_fall: u32::from_ne_bytes(src[4..8].try_into().expect("4 bytes")),
        })
    }

    /// Encode into a side-data payload (native endian, exact C layout).
    /// Returns `false` when `dst` is shorter than [`Self::SIZE`].
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        dst[0..4].copy_from_slice(&self.max_cll.to_ne_bytes());
        dst[4..8].copy_from_slice(&self.max_fall.to_ne_bytes());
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

/// `av_mallocz(sizeof(x))` succeeds when the process-wide `av_max_alloc`
/// limit allows it (the same model as `crate::mem`).
fn alloc_ok(size: usize) -> bool {
    av_max_alloc_get() >= size
}

/// `av_mastering_display_metadata_alloc()`.
pub fn av_mastering_display_metadata_alloc() -> Option<AVMasteringDisplayMetadata> {
    av_mastering_display_metadata_alloc_size(None)
}

/// `av_mastering_display_metadata_alloc_size()`.
pub fn av_mastering_display_metadata_alloc_size(
    size: Option<&mut usize>,
) -> Option<AVMasteringDisplayMetadata> {
    let ok = alloc_ok(AVMASTERINGDISPLAYMETADATA_SIZE);
    if let Some(size) = size {
        *size = if ok {
            AVMASTERINGDISPLAYMETADATA_SIZE
        } else {
            0
        };
    }
    if !ok {
        return None;
    }
    Some(AVMasteringDisplayMetadata::default())
}

/// `av_mastering_display_metadata_create_side_data()`.
pub fn av_mastering_display_metadata_create_side_data(
    frame: &mut AVFrame,
) -> Option<&mut AVFrameSideData> {
    // av_frame_new_side_data() -> av_buffer_alloc() -> av_malloc(size).
    if !alloc_ok(AVMASTERINGDISPLAYMETADATA_SIZE) {
        return None;
    }
    let side_data = av_frame_new_side_data(
        frame,
        frame_side_data::MASTERING_DISPLAY_METADATA,
        AVMASTERINGDISPLAYMETADATA_SIZE,
    )?;
    // C: memset(side_data->data, 0, sizeof(...)); get_defaults(...).
    AVMasteringDisplayMetadata::default().write_to(side_data.buf.make_mut());
    Some(side_data)
}

/// `av_content_light_metadata_alloc()`.
pub fn av_content_light_metadata_alloc(size: Option<&mut usize>) -> Option<AVContentLightMetadata> {
    let ok = alloc_ok(AVCONTENTLIGHTMETADATA_SIZE);
    if let Some(size) = size {
        *size = if ok { AVCONTENTLIGHTMETADATA_SIZE } else { 0 };
    }
    if !ok {
        return None;
    }
    Some(AVContentLightMetadata::default())
}

/// `av_content_light_metadata_create_side_data()`.
pub fn av_content_light_metadata_create_side_data(
    frame: &mut AVFrame,
) -> Option<&mut AVFrameSideData> {
    if !alloc_ok(AVCONTENTLIGHTMETADATA_SIZE) {
        return None;
    }
    let side_data = av_frame_new_side_data(
        frame,
        frame_side_data::CONTENT_LIGHT_LEVEL,
        AVCONTENTLIGHTMETADATA_SIZE,
    )?;
    // C: memset(side_data->data, 0, sizeof(...)).
    side_data.buf.make_mut().fill(0);
    Some(side_data)
}
