//! `libavutil/detection_bbox.c` + `detection_bbox.h` (release/9.1) port:
//! object-detection bounding boxes attached to frames as side data.
//!
//! API mapping vs the C header:
//! * `AVDetectionBBox` / `AVDetectionBBoxHeader` are `#[repr(C)]` structs with
//!   the exact C field order and types, so their sizes/offsets match the
//!   x86-64 oracle (380 / 280 bytes).
//! * `av_detection_bbox_alloc()` returns the zeroed allocation as an
//!   [`AVBuffer`] (C returns `AVDetectionBBoxHeader *` into it); the header and
//!   each box are decoded/encoded with `from_bytes` / `write_to`.
//! * `av_get_detection_bbox()` is bounds-checked (`Option`) where C only has
//!   `av_assert0`.
//! * `av_detection_bbox_create_side_data()` returns the created
//!   [`AVFrameSideData`] (C returns the header pointer inside it).

use std::sync::Arc;

use crate::frame::{
    AVBuffer, AVFrame, AVFrameSideData, av_frame_new_side_data_from_buf, frame_side_data,
};
use crate::mem::av_mallocz;
use crate::rational::AVRational;

/// `AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE`.
pub const AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE: usize = 64;
/// `AV_NUM_DETECTION_BBOX_CLASSIFY`.
pub const AV_NUM_DETECTION_BBOX_CLASSIFY: usize = 4;

/// `AVDetectionBBox` (detection_bbox.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AVDetectionBBox {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub detect_label: [u8; AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE],
    pub detect_confidence: AVRational,
    pub classify_count: u32,
    pub classify_labels:
        [[u8; AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE]; AV_NUM_DETECTION_BBOX_CLASSIFY],
    pub classify_confidences: [AVRational; AV_NUM_DETECTION_BBOX_CLASSIFY],
}

impl Default for AVDetectionBBox {
    /// Zeroed, like the C `av_mallocz()` allocation.
    fn default() -> Self {
        Self {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
            detect_label: [0; AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE],
            detect_confidence: AVRational::default(),
            classify_count: 0,
            classify_labels: [[0; AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE];
                AV_NUM_DETECTION_BBOX_CLASSIFY],
            classify_confidences: [AVRational::default(); AV_NUM_DETECTION_BBOX_CLASSIFY],
        }
    }
}

/// `AVDetectionBBoxHeader` (detection_bbox.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AVDetectionBBoxHeader {
    pub source: [u8; 256],
    pub nb_bboxes: u32,
    pub bboxes_offset: usize,
    pub bbox_size: usize,
}

impl Default for AVDetectionBBoxHeader {
    /// Zeroed, like the C `av_mallocz()` allocation.
    fn default() -> Self {
        Self {
            source: [0; 256],
            nb_bboxes: 0,
            bboxes_offset: 0,
            bbox_size: 0,
        }
    }
}

/// The anonymous `struct BBoxContext` in `av_detection_bbox_alloc()`: the
/// header is followed by the box array, so `offsetof(..., boxes)` is where the
/// boxes start.
#[repr(C)]
struct BBoxContext {
    header: AVDetectionBBoxHeader,
    boxes: AVDetectionBBox,
}

fn get_u32(src: &[u8], o: usize) -> u32 {
    u32::from_ne_bytes(src[o..o + 4].try_into().expect("4 bytes"))
}

fn put_u32(dst: &mut [u8], o: usize, v: u32) {
    dst[o..o + 4].copy_from_slice(&v.to_ne_bytes());
}

fn get_usize(src: &[u8], o: usize) -> usize {
    usize::from_ne_bytes(
        src[o..o + std::mem::size_of::<usize>()]
            .try_into()
            .expect("usize bytes"),
    )
}

fn put_usize(dst: &mut [u8], o: usize, v: usize) {
    dst[o..o + std::mem::size_of::<usize>()].copy_from_slice(&v.to_ne_bytes());
}

fn get_q(src: &[u8], o: usize) -> AVRational {
    AVRational::new(
        i32::from_ne_bytes(src[o..o + 4].try_into().expect("4 bytes")),
        i32::from_ne_bytes(src[o + 4..o + 8].try_into().expect("4 bytes")),
    )
}

fn put_q(dst: &mut [u8], o: usize, q: AVRational) {
    dst[o..o + 4].copy_from_slice(&q.num.to_ne_bytes());
    dst[o + 4..o + 8].copy_from_slice(&q.den.to_ne_bytes());
}

impl AVDetectionBBoxHeader {
    /// `sizeof(AVDetectionBBoxHeader)`.
    pub const SIZE: usize = std::mem::size_of::<Self>();

    /// Decode from the native-endian C layout. `None` when the slice is too
    /// short.
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let mut source = [0u8; 256];
        source.copy_from_slice(&src[std::mem::offset_of!(Self, source)..][..256]);
        Some(Self {
            source,
            nb_bboxes: get_u32(src, std::mem::offset_of!(Self, nb_bboxes)),
            bboxes_offset: get_usize(src, std::mem::offset_of!(Self, bboxes_offset)),
            bbox_size: get_usize(src, std::mem::offset_of!(Self, bbox_size)),
        })
    }

    /// Encode into the native-endian C layout. `false` when `dst` is too
    /// short.
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        let o = std::mem::offset_of!(Self, source);
        dst[o..o + 256].copy_from_slice(&self.source);
        put_u32(dst, std::mem::offset_of!(Self, nb_bboxes), self.nb_bboxes);
        put_usize(
            dst,
            std::mem::offset_of!(Self, bboxes_offset),
            self.bboxes_offset,
        );
        put_usize(dst, std::mem::offset_of!(Self, bbox_size), self.bbox_size);
        true
    }
}

impl AVDetectionBBox {
    /// `sizeof(AVDetectionBBox)`.
    pub const SIZE: usize = std::mem::size_of::<Self>();

    /// Decode from the native-endian C layout. `None` when the slice is too
    /// short.
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let mut detect_label = [0u8; AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE];
        detect_label.copy_from_slice(
            &src[std::mem::offset_of!(Self, detect_label)..]
                [..AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE],
        );
        let mut classify_labels =
            [[0u8; AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE]; AV_NUM_DETECTION_BBOX_CLASSIFY];
        let base = std::mem::offset_of!(Self, classify_labels);
        for (i, label) in classify_labels.iter_mut().enumerate() {
            label.copy_from_slice(
                &src[base + i * AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE..]
                    [..AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE],
            );
        }
        let mut classify_confidences = [AVRational::default(); AV_NUM_DETECTION_BBOX_CLASSIFY];
        let base = std::mem::offset_of!(Self, classify_confidences);
        for (i, conf) in classify_confidences.iter_mut().enumerate() {
            *conf = get_q(src, base + i * 8);
        }
        Some(Self {
            x: i32::from_ne_bytes(
                src[std::mem::offset_of!(Self, x)..][..4]
                    .try_into()
                    .expect("4 bytes"),
            ),
            y: i32::from_ne_bytes(
                src[std::mem::offset_of!(Self, y)..][..4]
                    .try_into()
                    .expect("4 bytes"),
            ),
            w: i32::from_ne_bytes(
                src[std::mem::offset_of!(Self, w)..][..4]
                    .try_into()
                    .expect("4 bytes"),
            ),
            h: i32::from_ne_bytes(
                src[std::mem::offset_of!(Self, h)..][..4]
                    .try_into()
                    .expect("4 bytes"),
            ),
            detect_label,
            detect_confidence: get_q(src, std::mem::offset_of!(Self, detect_confidence)),
            classify_count: get_u32(src, std::mem::offset_of!(Self, classify_count)),
            classify_labels,
            classify_confidences,
        })
    }

    /// Encode into the native-endian C layout. `false` when `dst` is too
    /// short.
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        put_u32(dst, std::mem::offset_of!(Self, x), self.x as u32);
        put_u32(dst, std::mem::offset_of!(Self, y), self.y as u32);
        put_u32(dst, std::mem::offset_of!(Self, w), self.w as u32);
        put_u32(dst, std::mem::offset_of!(Self, h), self.h as u32);
        let o = std::mem::offset_of!(Self, detect_label);
        dst[o..o + AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE].copy_from_slice(&self.detect_label);
        put_q(
            dst,
            std::mem::offset_of!(Self, detect_confidence),
            self.detect_confidence,
        );
        put_u32(
            dst,
            std::mem::offset_of!(Self, classify_count),
            self.classify_count,
        );
        let base = std::mem::offset_of!(Self, classify_labels);
        for (i, label) in self.classify_labels.iter().enumerate() {
            let o = base + i * AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE;
            dst[o..o + AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE].copy_from_slice(label);
        }
        let base = std::mem::offset_of!(Self, classify_confidences);
        for (i, conf) in self.classify_confidences.iter().enumerate() {
            put_q(dst, base + i * 8, *conf);
        }
        true
    }
}

/// `av_detection_bbox_alloc()`: allocate a header plus `nb_bboxes` boxes,
/// zero-initialized. Returns the C allocation as an [`AVBuffer`]; `out_size`
/// receives the byte size on success (nothing on failure, like C).
pub fn av_detection_bbox_alloc(
    nb_bboxes: u32,
    mut out_size: Option<&mut usize>,
) -> Option<AVBuffer> {
    let bboxes_offset = std::mem::offset_of!(BBoxContext, boxes);
    let bbox_size = std::mem::size_of::<AVDetectionBBox>();
    let mut size = bboxes_offset;
    if (nb_bboxes as usize) > (usize::MAX - size) / bbox_size {
        return None;
    }
    size += bbox_size * nb_bboxes as usize;

    let mut data = av_mallocz(size)?;
    let header = AVDetectionBBoxHeader {
        source: [0; 256],
        nb_bboxes,
        bboxes_offset,
        bbox_size,
    };
    header.write_to(&mut data);
    if let Some(size_out) = out_size.as_mut() {
        **size_out = size;
    }
    Some(AVBuffer::from_arc(Arc::new(data)))
}

/// Read the [`AVDetectionBBoxHeader`] stored at the start of an allocation
/// made by [`av_detection_bbox_alloc`].
#[must_use]
pub fn av_detection_bbox_header(data: &[u8]) -> Option<AVDetectionBBoxHeader> {
    AVDetectionBBoxHeader::from_bytes(data)
}

/// Write the header back into an allocation made by
/// [`av_detection_bbox_alloc`].
pub fn av_set_detection_bbox_header(data: &mut [u8], header: &AVDetectionBBoxHeader) -> bool {
    header.write_to(data)
}

/// `av_get_detection_bbox()`: the `idx`-th box. C asserts
/// `idx < header->nb_bboxes` and does no bounds check; this returns `None`.
#[must_use]
pub fn av_get_detection_bbox(data: &[u8], idx: u32) -> Option<AVDetectionBBox> {
    let header = av_detection_bbox_header(data)?;
    if idx >= header.nb_bboxes {
        return None;
    }
    let offset = header
        .bboxes_offset
        .checked_add((idx as usize).checked_mul(header.bbox_size)?)?;
    let end = offset.checked_add(header.bbox_size)?;
    if end > data.len() || header.bbox_size < AVDetectionBBox::SIZE {
        return None;
    }
    AVDetectionBBox::from_bytes(&data[offset..end])
}

/// Write box `idx` back into the allocation. `false` when the index or the
/// allocation is out of range.
pub fn av_set_detection_bbox(data: &mut [u8], idx: u32, bbox: &AVDetectionBBox) -> bool {
    let Some(header) = av_detection_bbox_header(data) else {
        return false;
    };
    if idx >= header.nb_bboxes {
        return false;
    }
    let Some(offset) = header
        .bboxes_offset
        .checked_add((idx as usize).saturating_mul(header.bbox_size))
    else {
        return false;
    };
    let end = offset.saturating_add(header.bbox_size);
    if end > data.len() || header.bbox_size < AVDetectionBBox::SIZE {
        return false;
    }
    bbox.write_to(&mut data[offset..end])
}

/// `av_detection_bbox_create_side_data()`.
pub fn av_detection_bbox_create_side_data(
    frame: &mut AVFrame,
    nb_bboxes: u32,
) -> Option<&mut AVFrameSideData> {
    let buf = av_detection_bbox_alloc(nb_bboxes, None)?;
    av_frame_new_side_data_from_buf(frame, frame_side_data::DETECTION_BBOXES, buf)
}
