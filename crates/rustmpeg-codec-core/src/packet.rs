//! `libavcodec/packet.c` - literal port of FFmpeg release/9.1.
//!
//! Every function of the upstream file that the local packet model can
//! express is ported here: allocation/free, reference counting, copy/move,
//! shrink/grow, side data (packet level and standalone arrays), the
//! dictionary pack/unpack helpers, timestamp rescaling and the producer
//! reference time side data.
//!
//! # Mapping onto `rustmpeg_util::AVPacket`
//!
//! The local packet is `{ buf: Option<AVBuffer>, offset, pts, dts, duration,
//! stream_index, flags, pos, time_base, side_data }`:
//!
//! * `pkt->data` is the view `buf[offset..]` and `pkt->size` is its length.
//!   There is no separate size field, so the logical size always equals the
//!   length of the data view.
//! * `AVBuffer` is an `Arc<Vec<u8>>` pool: cloning a packet bumps the
//!   refcount, `AVBuffer::is_writable` is the sole-owner check and
//!   `make_mut` is the copy-on-write accessor - the exact `AVBufferRef`
//!   semantics `av_packet_ref` / `av_packet_make_writable` rely on.
//! * A side data entry is the tuple `(type, Vec<u8>)`; the C
//!   `AVPacketSideData.size` field is `data.len()`.
//!
//! # Documented limits
//!
//! * `AV_INPUT_BUFFER_PADDING_SIZE` trailing zero bytes are not represented:
//!   every buffer created here is exactly the logical size. C allocates
//!   `size + 64` and zeroes the tail; the first `size` bytes are identical,
//!   and the local checked bit readers return zeros past the end instead of
//!   relying on padding. Side data is likewise `size` bytes (C appends 64
//!   zeroed bytes).
//! * `pkt->opaque` / `pkt->opaque_ref` do not exist in the local model, so
//!   `av_packet_copy_props` / `av_packet_unref` skip those two fields (the
//!   rest of the property copy is literal).
//! * `av_packet_shrink_packet` / `av_packet_grow_packet` rebuild the local
//!   buffer because the size is derived from it: payload bytes match C, but
//!   the buffer identity is not preserved (C keeps the same `AVBufferRef` for
//!   a shrink). `av_grow_packet` always takes the reallocation path of C
//!   (`av_buffer_realloc`), since an `Arc<Vec<u8>>` cannot grow in place.
//! * A "non-refcounted packet" (`buf == NULL` with a data pointer) cannot
//!   exist locally - data always lives in `buf` - so the alloc+memcpy branch
//!   of `av_packet_ref` / `av_packet_make_refcounted` only ever sees an empty
//!   packet.
//! * `av_container_fifo_alloc_avpacket` is not ported: there is no
//!   `AVContainerFifo` in `rustmpeg-util`.
//! * `av_packet_side_data_from_frame` / `..._to_frame` are not in packet.c
//!   (they live in frame.c) and are out of scope.
//!
//! # Traps
//!
//! * `AVPacket::default()` is the zeroed C struct, not `av_packet_alloc()`:
//!   only the latter sets `pts`/`dts` to `AV_NOPTS_VALUE`, `pos` to -1 and
//!   `time_base` to 0/1. Use [`av_packet_alloc`] / [`get_packet_defaults`].
//! * `av_packet_add_side_data` (packet level) rejects a 45th entry with
//!   `AVERROR(ERANGE)`, while `av_packet_side_data_add` (standalone array)
//!   only fails at `INT_MAX` entries - exactly like C.
//! * `av_packet_side_data_remove` removes the *last* matching entry and
//!   replaces it with the last array element.
//! * `av_packet_unpack_dictionary` rejects a buffer whose last byte is not
//!   NUL, an empty key and a key without a value terminator.

// Casts mirror the C implicit conversions of the original code
// (int <-> size_t <-> unsigned); values are in range by construction.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use std::sync::Arc;

use rustmpeg_util::error::{AVERROR_INVALIDDATA, averror};
use rustmpeg_util::frame::{AVBuffer, AVPacket};
use rustmpeg_util::opt::{AVDictionary, AVDictionaryEntry, av_dict_iterate, av_dict_set};
use rustmpeg_util::{AV_NOPTS_VALUE, AVRational, av_rescale_q};

pub use crate::codec_par::AV_INPUT_BUFFER_PADDING_SIZE;

/// `AV_PKT_DATA_NB` (libavcodec/packet.h): number of side data types
/// (valid type values are `0 .. AV_PKT_DATA_NB`).
pub const AV_PKT_DATA_NB: i32 = 44;

/// `AVPacketSideData` in the local model: `(type, data)`, with
/// `size == data.len()`.
pub type AVPacketSideData = (i32, Vec<u8>);

/// `sizeof(AVProducerReferenceTime)` on the x86-64 oracle: `int64_t
/// wallclock` + `int flags` + 4 bytes of tail padding. Only the first 12
/// bytes carry information.
pub const AV_PRODUCER_REFERENCE_TIME_SIZE: usize = 16;

/// `get_packet_defaults()` (packet.c).
pub fn get_packet_defaults(pkt: &mut AVPacket) {
    *pkt = AVPacket {
        buf: None,
        offset: 0,
        pts: AV_NOPTS_VALUE,
        dts: AV_NOPTS_VALUE,
        duration: 0,
        stream_index: 0,
        flags: 0,
        pos: -1,
        time_base: AVRational::new(0, 1),
        side_data: Vec::new(),
    };
}

/// `av_init_packet()` (`FF_API_INIT_PACKET`, deprecated): same field set as
/// `get_packet_defaults()` (the C version spells the assignments out; `memset`
/// covers `duration`, `flags`, `stream_index` and `side_data_elems`).
pub fn av_init_packet(pkt: &mut AVPacket) {
    get_packet_defaults(pkt);
}

/// `av_packet_alloc()`.
#[must_use]
pub fn av_packet_alloc() -> AVPacket {
    let mut pkt = AVPacket::default();
    get_packet_defaults(&mut pkt);
    pkt
}

/// `av_packet_free()`.
pub fn av_packet_free(pkt: &mut Option<AVPacket>) {
    if let Some(p) = pkt.as_mut() {
        av_packet_unref(p);
    }
    *pkt = None;
}

/// `av_new_packet()`.
pub fn av_new_packet(pkt: &mut AVPacket, size: i32) -> i32 {
    if size < 0 || size >= i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE as i32 {
        return averror(22); // AVERROR(EINVAL)
    }
    get_packet_defaults(pkt);
    // packet_alloc(): av_buffer_realloc(buf, size + PADDING) + memset tail.
    // The local buffer is exactly `size` zeroed bytes (padding documented).
    pkt.buf = Some(AVBuffer::new(size as usize));
    0
}

/// `av_shrink_packet()`.
///
/// C only lowers `pkt->size` and zeroes the tail; the local packet has no
/// separate size, so the payload is re-materialized (same first `size`
/// bytes, buffer identity not preserved - see the module docs). A negative
/// `size` is a no-op (C would store a negative size and run into UB).
pub fn av_shrink_packet(pkt: &mut AVPacket, size: i32) {
    if size < 0 || pkt.size() <= size as usize {
        return;
    }
    let data = pkt.data()[..size as usize].to_vec();
    pkt.buf = Some(AVBuffer::from_bytes(&data));
    pkt.offset = 0;
}

/// `av_grow_packet()`.
pub fn av_grow_packet(pkt: &mut AVPacket, grow_by: i32) -> i32 {
    let size = pkt.size();
    // av_assert0((unsigned)pkt->size <= INT_MAX - AV_INPUT_BUFFER_PADDING_SIZE)
    if size > i32::MAX as usize - AV_INPUT_BUFFER_PADDING_SIZE {
        return rustmpeg_util::AVERROR_BUG;
    }
    if grow_by < 0
        || (grow_by as u32) > i32::MAX as u32 - (size + AV_INPUT_BUFFER_PADDING_SIZE) as u32
    {
        return averror(12); // AVERROR(ENOMEM)
    }
    let new_size = size + grow_by as usize;
    let mut data = vec![0u8; new_size];
    data[..size].copy_from_slice(pkt.data());
    pkt.buf = Some(AVBuffer::from_bytes(&data));
    pkt.offset = 0;
    0
}

/// `av_packet_from_data()`: wrap an already allocated payload.
///
/// C takes ownership of a pointer that must have `AV_INPUT_BUFFER_PADDING_SIZE`
/// accessible padding; the Rust port takes ownership of the `Vec<u8>`.
pub fn av_packet_from_data(pkt: &mut AVPacket, data: Vec<u8>) -> i32 {
    if data.len() >= i32::MAX as usize - AV_INPUT_BUFFER_PADDING_SIZE {
        return averror(22); // AVERROR(EINVAL)
    }
    pkt.buf = Some(AVBuffer::from_arc(Arc::new(data)));
    pkt.offset = 0;
    0
}

/// `av_packet_free_side_data()`.
pub fn av_packet_free_side_data(pkt: &mut AVPacket) {
    pkt.side_data.clear();
}

/// `av_packet_add_side_data()`.
pub fn av_packet_add_side_data(pkt: &mut AVPacket, type_: i32, data: Vec<u8>) -> i32 {
    let elems = pkt.side_data.len();
    for sd in &mut pkt.side_data {
        if sd.0 == type_ {
            sd.1 = data;
            return 0;
        }
    }
    if elems + 1 > AV_PKT_DATA_NB as usize {
        return averror(34); // AVERROR(ERANGE)
    }
    pkt.side_data.push((type_, data));
    0
}

/// `av_packet_new_side_data()`: allocate a zeroed entry of `size` bytes.
pub fn av_packet_new_side_data(
    pkt: &mut AVPacket,
    type_: i32,
    size: usize,
) -> Option<&mut [u8]> {
    let data = vec![0u8; size];
    if av_packet_add_side_data(pkt, type_, data) < 0 {
        return None;
    }
    pkt.side_data
        .iter_mut()
        .find(|sd| sd.0 == type_)
        .map(|sd| sd.1.as_mut_slice())
}

/// `av_packet_get_side_data()`: first entry of `type_`.
///
/// The C `size` out parameter is the slice length.
#[must_use]
pub fn av_packet_get_side_data(pkt: &AVPacket, type_: i32) -> Option<&[u8]> {
    pkt.side_data
        .iter()
        .find(|sd| sd.0 == type_)
        .map(|sd| sd.1.as_slice())
}

/// Mutable `av_packet_get_side_data()` (the C function returns a writable
/// `uint8_t *`; the const-ness depends on the packet pointer).
pub fn av_packet_get_side_data_mut(pkt: &mut AVPacket, type_: i32) -> Option<&mut [u8]> {
    pkt.side_data
        .iter_mut()
        .find(|sd| sd.0 == type_)
        .map(|sd| sd.1.as_mut_slice())
}

/// `av_packet_side_data_name()`.
#[must_use]
pub fn av_packet_side_data_name(type_: i32) -> Option<&'static str> {
    use crate::avcodec::{
        AV_PKT_DATA_3D_REFERENCE_DISPLAYS, AV_PKT_DATA_A53_CC, AV_PKT_DATA_AFD,
        AV_PKT_DATA_AMBIENT_VIEWING_ENVIRONMENT, AV_PKT_DATA_AUDIO_SERVICE_TYPE,
        AV_PKT_DATA_CONTENT_LIGHT_LEVEL, AV_PKT_DATA_CPB_PROPERTIES, AV_PKT_DATA_DISPLAYMATRIX,
        AV_PKT_DATA_DOVI_CONF, AV_PKT_DATA_DYNAMIC_HDR10_PLUS, AV_PKT_DATA_DYNAMIC_HDR_SMPTE_2094_APP5,
        AV_PKT_DATA_ENCRYPTION_INFO, AV_PKT_DATA_ENCRYPTION_INIT_INFO, AV_PKT_DATA_EXIF,
        AV_PKT_DATA_FALLBACK_TRACK, AV_PKT_DATA_FRAME_CROPPING, AV_PKT_DATA_GAIN_MAP_PARAMS,
        AV_PKT_DATA_H263_MB_INFO, AV_PKT_DATA_HEVC_CONF, AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM,
        AV_PKT_DATA_IAMF_MIX_GAIN_PARAM, AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM,
        AV_PKT_DATA_ICC_PROFILE, AV_PKT_DATA_JP_DUALMONO, AV_PKT_DATA_LCEVC,
        AV_PKT_DATA_MASTERING_DISPLAY_METADATA, AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL,
        AV_PKT_DATA_METADATA_UPDATE, AV_PKT_DATA_MPEGTS_STREAM_ID, AV_PKT_DATA_NEW_EXTRADATA,
        AV_PKT_DATA_PALETTE, AV_PKT_DATA_PARAM_CHANGE, AV_PKT_DATA_PRFT,
        AV_PKT_DATA_QUALITY_STATS, AV_PKT_DATA_REPLAYGAIN, AV_PKT_DATA_RTCP_SR,
        AV_PKT_DATA_S12M_TIMECODE, AV_PKT_DATA_SKIP_SAMPLES, AV_PKT_DATA_SPHERICAL,
        AV_PKT_DATA_STEREO3D, AV_PKT_DATA_STRINGS_METADATA, AV_PKT_DATA_SUBTITLE_POSITION,
        AV_PKT_DATA_WEBVTT_IDENTIFIER, AV_PKT_DATA_WEBVTT_SETTINGS,
    };
    match i64::from(type_) {
        AV_PKT_DATA_PALETTE => Some("Palette"),
        AV_PKT_DATA_NEW_EXTRADATA => Some("New Extradata"),
        AV_PKT_DATA_PARAM_CHANGE => Some("Param Change"),
        AV_PKT_DATA_H263_MB_INFO => Some("H263 MB Info"),
        AV_PKT_DATA_REPLAYGAIN => Some("Replay Gain"),
        AV_PKT_DATA_DISPLAYMATRIX => Some("Display Matrix"),
        AV_PKT_DATA_STEREO3D => Some("Stereo 3D"),
        AV_PKT_DATA_AUDIO_SERVICE_TYPE => Some("Audio Service Type"),
        AV_PKT_DATA_QUALITY_STATS => Some("Quality stats"),
        AV_PKT_DATA_FALLBACK_TRACK => Some("Fallback track"),
        AV_PKT_DATA_CPB_PROPERTIES => Some("CPB properties"),
        AV_PKT_DATA_SKIP_SAMPLES => Some("Skip Samples"),
        AV_PKT_DATA_JP_DUALMONO => Some("JP Dual Mono"),
        AV_PKT_DATA_STRINGS_METADATA => Some("Strings Metadata"),
        AV_PKT_DATA_SUBTITLE_POSITION => Some("Subtitle Position"),
        AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL => Some("Matroska BlockAdditional"),
        AV_PKT_DATA_WEBVTT_IDENTIFIER => Some("WebVTT ID"),
        AV_PKT_DATA_WEBVTT_SETTINGS => Some("WebVTT Settings"),
        AV_PKT_DATA_METADATA_UPDATE => Some("Metadata Update"),
        AV_PKT_DATA_MPEGTS_STREAM_ID => Some("MPEGTS Stream ID"),
        AV_PKT_DATA_MASTERING_DISPLAY_METADATA => Some("Mastering display metadata"),
        AV_PKT_DATA_CONTENT_LIGHT_LEVEL => Some("Content light level metadata"),
        AV_PKT_DATA_SPHERICAL => Some("Spherical Mapping"),
        AV_PKT_DATA_A53_CC => Some("A53 Closed Captions"),
        AV_PKT_DATA_ENCRYPTION_INIT_INFO => Some("Encryption initialization data"),
        AV_PKT_DATA_ENCRYPTION_INFO => Some("Encryption info"),
        AV_PKT_DATA_AFD => Some("Active Format Description data"),
        AV_PKT_DATA_PRFT => Some("Producer Reference Time"),
        AV_PKT_DATA_ICC_PROFILE => Some("ICC Profile"),
        AV_PKT_DATA_DOVI_CONF => Some("DOVI configuration record"),
        AV_PKT_DATA_S12M_TIMECODE => Some("SMPTE ST 12-1:2014 timecode"),
        AV_PKT_DATA_DYNAMIC_HDR10_PLUS => Some("HDR10+ Dynamic Metadata (SMPTE 2094-40)"),
        AV_PKT_DATA_DYNAMIC_HDR_SMPTE_2094_APP5 => Some("HDR Dynamic Metadata (SMPTE 2094-50)"),
        AV_PKT_DATA_AMBIENT_VIEWING_ENVIRONMENT => Some("Ambient viewing environment"),
        AV_PKT_DATA_IAMF_MIX_GAIN_PARAM => Some("IAMF Mix Gain Parameter Data"),
        AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM => Some("IAMF Demixing Info Parameter Data"),
        AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM => Some("IAMF Recon Gain Info Parameter Data"),
        AV_PKT_DATA_FRAME_CROPPING => Some("Frame Cropping"),
        AV_PKT_DATA_LCEVC => Some("LCEVC NAL data"),
        AV_PKT_DATA_3D_REFERENCE_DISPLAYS => Some("3D Reference Displays Info"),
        AV_PKT_DATA_RTCP_SR => Some("RTCP Sender Report"),
        AV_PKT_DATA_EXIF => Some("EXIF metadata"),
        AV_PKT_DATA_HEVC_CONF => Some("HEVC enhancement-layer decoder configuration"),
        AV_PKT_DATA_GAIN_MAP_PARAMS => Some("Gain Map Parameters"),
        _ => None,
    }
}

/// `av_packet_pack_dictionary()`: serialize a dictionary as
/// `key\0value\0...` (each string NUL terminated).
///
/// C returns NULL and `*size = 0` for a NULL dictionary; the Rust port
/// returns `None`. An entry whose value is NULL crashes C's `strlen`; the
/// Rust port serializes it as the empty string.
#[must_use]
pub fn av_packet_pack_dictionary(dict: Option<&AVDictionary>) -> Option<Vec<u8>> {
    let dict = dict?;

    // First pass: total length (C's `pass == 0`).
    let mut total_length = 0usize;
    let mut t: Option<&AVDictionaryEntry> = None;
    loop {
        t = av_dict_iterate(Some(dict), t);
        let Some(entry) = t else { break };
        for s in [&entry.key[..], entry.value.as_deref().unwrap_or("")] {
            let len = s.len() + 1;
            if len > usize::MAX - total_length {
                return None;
            }
            total_length += len;
        }
    }

    // Second pass: write (`pass == 1`).
    let mut data = Vec::with_capacity(total_length);
    let mut t: Option<&AVDictionaryEntry> = None;
    loop {
        t = av_dict_iterate(Some(dict), t);
        let Some(entry) = t else { break };
        for s in [&entry.key[..], entry.value.as_deref().unwrap_or("")] {
            data.extend_from_slice(s.as_bytes());
            data.push(0);
        }
    }
    debug_assert_eq!(data.len(), total_length);
    Some(data)
}

/// `strlen()` over a byte slice: length up to (excluding) the first NUL.
fn c_strlen(data: &[u8]) -> usize {
    data.iter().position(|b| *b == 0).unwrap_or(data.len())
}

/// `av_packet_unpack_dictionary()`: parse `key\0value\0...` into `dict`.
pub fn av_packet_unpack_dictionary(data: &[u8], dict: &mut Option<AVDictionary>) -> i32 {
    if data.is_empty() {
        return 0;
    }
    let end = data.len();
    if data[end - 1] != 0 {
        return AVERROR_INVALIDDATA;
    }
    let mut p = 0usize;
    while p < end {
        let key_len = c_strlen(&data[p..]);
        let key = &data[p..p + key_len];
        let val_start = p + key_len + 1;
        if val_start >= end || key.is_empty() {
            return AVERROR_INVALIDDATA;
        }
        let val_len = c_strlen(&data[val_start..]);
        let val = &data[val_start..val_start + val_len];
        // AVDictionary keys/values are Rust strings; C keeps raw bytes.
        let key = String::from_utf8_lossy(key);
        let val = String::from_utf8_lossy(val);
        let ret = av_dict_set(dict, Some(&key), Some(&val), 0);
        if ret < 0 {
            return ret;
        }
        p = val_start + val_len + 1;
    }
    0
}

/// `av_packet_shrink_side_data()`.
pub fn av_packet_shrink_side_data(pkt: &mut AVPacket, type_: i32, size: usize) -> i32 {
    for sd in &mut pkt.side_data {
        if sd.0 == type_ {
            if size > sd.1.len() {
                return averror(12); // AVERROR(ENOMEM)
            }
            sd.1.truncate(size);
            return 0;
        }
    }
    averror(2) // AVERROR(ENOENT)
}

/// `av_packet_copy_props()`.
///
/// C resets `dst->side_data` to NULL before copying (leaking the old array);
/// the Rust assignment drops it. `opaque`/`opaque_ref` have no local field.
pub fn av_packet_copy_props(dst: &mut AVPacket, src: &AVPacket) -> i32 {
    dst.pts = src.pts;
    dst.dts = src.dts;
    dst.pos = src.pos;
    dst.duration = src.duration;
    dst.flags = src.flags;
    dst.stream_index = src.stream_index;
    dst.time_base = src.time_base;
    dst.side_data.clear();

    for (type_, data) in &src.side_data {
        if av_packet_add_side_data(dst, *type_, data.clone()) < 0 {
            av_packet_free_side_data(dst);
            return averror(12); // AVERROR(ENOMEM)
        }
    }
    0
}

/// `av_packet_unref()`: free side data and the payload, restore defaults.
pub fn av_packet_unref(pkt: &mut AVPacket) {
    av_packet_free_side_data(pkt);
    get_packet_defaults(pkt);
}

/// `av_packet_ref()`.
///
/// With a payload the buffer is shared (refcount +1), exactly like
/// `av_buffer_ref`; the non-refcounted branch of C cannot occur locally
/// (see the module docs).
pub fn av_packet_ref(dst: &mut AVPacket, src: &AVPacket) -> i32 {
    dst.buf = None;
    dst.offset = 0;

    let ret = av_packet_copy_props(dst, src);
    if ret < 0 {
        av_packet_unref(dst);
        return ret;
    }

    if src.buf.is_none() {
        // packet_alloc(&dst->buf, src->size) - src->size is 0 here.
        dst.buf = Some(AVBuffer::new(0));
    } else {
        dst.buf = src.buf.clone();
        dst.offset = src.offset;
    }
    0
}

/// `av_packet_clone()`: `None` where C returns NULL (allocation/reference
/// failure).
#[must_use]
pub fn av_packet_clone(src: &AVPacket) -> Option<AVPacket> {
    let mut ret = av_packet_alloc();
    if av_packet_ref(&mut ret, src) < 0 {
        av_packet_free(&mut Some(ret));
        return None;
    }
    Some(ret)
}

/// `av_packet_move_ref()`: move everything, reset the source.
pub fn av_packet_move_ref(dst: &mut AVPacket, src: &mut AVPacket) {
    *dst = std::mem::replace(src, av_packet_alloc());
}

/// `av_packet_make_refcounted()`.
pub fn av_packet_make_refcounted(pkt: &mut AVPacket) -> i32 {
    if pkt.buf.is_some() {
        return 0;
    }
    // packet_alloc(&pkt->buf, pkt->size): without a buffer the local size is 0.
    pkt.buf = Some(AVBuffer::new(pkt.size()));
    pkt.offset = 0;
    0
}

/// `av_packet_make_writable()`.
pub fn av_packet_make_writable(pkt: &mut AVPacket) -> i32 {
    if pkt.buf.as_ref().is_some_and(AVBuffer::is_writable) {
        return 0;
    }
    let data = pkt.data().to_vec();
    pkt.buf = Some(AVBuffer::from_bytes(&data));
    pkt.offset = 0;
    0
}

/// `av_packet_rescale_ts()`.
pub fn av_packet_rescale_ts(pkt: &mut AVPacket, src_tb: AVRational, dst_tb: AVRational) {
    if pkt.pts != AV_NOPTS_VALUE {
        pkt.pts = av_rescale_q(pkt.pts, src_tb, dst_tb);
    }
    if pkt.dts != AV_NOPTS_VALUE {
        pkt.dts = av_rescale_q(pkt.dts, src_tb, dst_tb);
    }
    if pkt.duration > 0 {
        pkt.duration = av_rescale_q(pkt.duration, src_tb, dst_tb);
    }
}

/// `ff_side_data_set_prft()`: write an `AVProducerReferenceTime` payload
/// (native endianness; 16 bytes allocated, `wallclock` + `flags` written).
pub fn ff_side_data_set_prft(pkt: &mut AVPacket, timestamp: i64) -> i32 {
    use crate::avcodec::AV_PKT_DATA_PRFT;
    let type_ = AV_PKT_DATA_PRFT as i32;

    let mut side_data_size = av_packet_get_side_data(pkt, type_).map_or(0, <[u8]>::len);
    if av_packet_get_side_data(pkt, type_).is_none() {
        side_data_size = AV_PRODUCER_REFERENCE_TIME_SIZE;
        if av_packet_new_side_data(pkt, type_, side_data_size).is_none() {
            side_data_size = 0;
        }
    }
    if side_data_size < AV_PRODUCER_REFERENCE_TIME_SIZE {
        return averror(12); // AVERROR(ENOMEM)
    }
    let sd = av_packet_get_side_data_mut(pkt, type_).expect("entry was just ensured");
    sd[..8].copy_from_slice(&timestamp.to_ne_bytes());
    sd[8..12].copy_from_slice(&0i32.to_ne_bytes());
    0
}

// ---------------------------------------------------------------------------
// Standalone side data arrays (AVPacketSideData **psd, int *pnb_sd)
// ---------------------------------------------------------------------------

/// `av_packet_side_data_get()`.
#[must_use]
pub fn av_packet_side_data_get(
    sd: &[AVPacketSideData],
    type_: i32,
) -> Option<&AVPacketSideData> {
    sd.iter().find(|entry| entry.0 == type_)
}

/// `packet_side_data_add()`: replace the first entry of `type_` or append.
///
/// Equivalent of C's `av_packet_side_data_add()` without the (unused)
/// `flags` argument.
pub fn av_packet_side_data_add(
    psd: &mut Vec<AVPacketSideData>,
    type_: i32,
    data: Vec<u8>,
) -> Option<&mut AVPacketSideData> {
    if let Some(i) = psd.iter().position(|entry| entry.0 == type_) {
        psd[i].1 = data;
        return psd.get_mut(i);
    }
    if psd.len() == i32::MAX as usize {
        return None;
    }
    psd.push((type_, data));
    psd.last_mut()
}

/// `av_packet_side_data_new()`: allocate a zeroed entry.
pub fn av_packet_side_data_new(
    psd: &mut Vec<AVPacketSideData>,
    type_: i32,
    size: usize,
) -> Option<&mut AVPacketSideData> {
    if size > usize::MAX - AV_INPUT_BUFFER_PADDING_SIZE {
        return None;
    }
    av_packet_side_data_add(psd, type_, vec![0u8; size])
}

/// `av_packet_side_data_remove()`: remove the last entry of `type_`,
/// replacing it with the last array element.
pub fn av_packet_side_data_remove(sd: &mut Vec<AVPacketSideData>, type_: i32) {
    let mut nb_sd = sd.len();
    for i in (0..nb_sd).rev() {
        if sd[i].0 != type_ {
            continue;
        }
        nb_sd -= 1;
        sd.swap(i, nb_sd);
        break;
    }
    sd.truncate(nb_sd);
}

/// `av_packet_side_data_free()`.
pub fn av_packet_side_data_free(psd: &mut Vec<AVPacketSideData>) {
    psd.clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::avcodec::{AV_PKT_DATA_DISPLAYMATRIX, AV_PKT_DATA_PRFT, AV_PKT_DATA_STEREO3D};
    use rustmpeg_util::av_dict_get;

    #[test]
    fn alloc_defaults_match_c() {
        let pkt = av_packet_alloc();
        assert!(pkt.buf.is_none());
        assert_eq!(pkt.pts, AV_NOPTS_VALUE);
        assert_eq!(pkt.dts, AV_NOPTS_VALUE);
        assert_eq!(pkt.pos, -1);
        assert_eq!(pkt.time_base, AVRational::new(0, 1));
        assert!(pkt.side_data.is_empty());
        // AVPacket::default() is the zeroed struct, not the C defaults.
        assert_eq!(AVPacket::default().pts, 0);
    }

    #[test]
    fn new_packet_shrink_grow() {
        let mut pkt = av_packet_alloc();
        assert_eq!(av_new_packet(&mut pkt, 100), 0);
        assert_eq!(pkt.size(), 100);
        assert_eq!(pkt.pts, AV_NOPTS_VALUE);
        let data = pkt.make_writable();
        data[..4].copy_from_slice(b"ABCD");

        av_shrink_packet(&mut pkt, 50);
        assert_eq!(pkt.size(), 50);
        assert_eq!(&pkt.data()[..4], b"ABCD");
        // never grows
        av_shrink_packet(&mut pkt, 60);
        assert_eq!(pkt.size(), 50);

        assert_eq!(av_grow_packet(&mut pkt, 6), 0);
        assert_eq!(pkt.size(), 56);
        assert_eq!(&pkt.data()[..4], b"ABCD");
        assert!(pkt.data()[4..].iter().all(|b| *b == 0));

        // negative grow: C's unsigned comparison -> ENOMEM
        assert_eq!(av_grow_packet(&mut pkt, -1), averror(12));
        // invalid size: EINVAL
        assert_eq!(av_new_packet(&mut pkt, -1), averror(22));
    }

    #[test]
    fn ref_shares_the_buffer() {
        let src = AVPacket::new(b"payload");
        let mut dst = av_packet_alloc();
        assert_eq!(av_packet_ref(&mut dst, &src), 0);
        assert_eq!(dst.data(), b"payload");
        assert_eq!(src.buf.as_ref().unwrap().ref_count(), 2);
        // COW: writing through one ref detaches it.
        dst.make_writable()[0] = b'P';
        assert_eq!(src.data(), b"payload");
        assert_eq!(dst.data(), b"Payload");

        // Ref of an empty packet allocates a (zero-sized) buffer like C.
        let empty = av_packet_alloc();
        let mut dst2 = av_packet_alloc();
        assert_eq!(av_packet_ref(&mut dst2, &empty), 0);
        assert!(dst2.buf.is_some());
        assert_eq!(dst2.size(), 0);
    }

    #[test]
    fn copy_props_copies_side_data_deeply() {
        let mut src = av_packet_alloc();
        src.pts = 7;
        src.dts = 6;
        src.pos = 42;
        src.duration = 3;
        src.flags = 1;
        src.stream_index = 2;
        src.time_base = AVRational::new(1, 1000);
        av_packet_add_side_data(
            &mut src,
            AV_PKT_DATA_DISPLAYMATRIX as i32,
            vec![1, 2, 3],
        );
        let mut dst = av_packet_alloc();
        assert_eq!(av_packet_copy_props(&mut dst, &src), 0);
        assert_eq!(dst.pts, 7);
        assert_eq!(dst.time_base, AVRational::new(1, 1000));
        assert_eq!(dst.side_data, src.side_data);
        dst.side_data[0].1[0] = 9;
        assert_eq!(src.side_data[0].1[0], 1); // deep copy, no shared bytes
        // copy_props does not touch the payload.
        assert!(dst.buf.is_none());
    }

    #[test]
    fn add_side_data_replaces_and_limits() {
        let mut pkt = av_packet_alloc();
        assert_eq!(
            av_packet_add_side_data(&mut pkt, AV_PKT_DATA_STEREO3D as i32, vec![1]),
            0
        );
        assert_eq!(
            av_packet_add_side_data(&mut pkt, AV_PKT_DATA_STEREO3D as i32, vec![2, 3]),
            0
        );
        assert_eq!(pkt.side_data.len(), 1);
        assert_eq!(pkt.side_data[0].1, vec![2, 3]);
        assert_eq!(
            av_packet_get_side_data(&pkt, AV_PKT_DATA_STEREO3D as i32),
            Some(&[2u8, 3][..])
        );
        assert_eq!(av_packet_get_side_data(&pkt, 41), None);

        // The 45th entry is rejected with ERANGE (AV_PKT_DATA_NB = 44).
        for ty in 0..AV_PKT_DATA_NB {
            if ty == AV_PKT_DATA_STEREO3D as i32 {
                continue;
            }
            assert_eq!(av_packet_add_side_data(&mut pkt, ty, vec![]), 0);
        }
        assert_eq!(pkt.side_data.len(), AV_PKT_DATA_NB as usize);
        // A type outside the enum is only rejected by the count check.
        assert_eq!(av_packet_add_side_data(&mut pkt, 100, vec![]), averror(34));
    }

    #[test]
    fn new_side_data_is_zeroed() {
        let mut pkt = av_packet_alloc();
        let sd = av_packet_new_side_data(&mut pkt, AV_PKT_DATA_PRFT as i32, 16).unwrap();
        assert_eq!(sd.len(), 16);
        assert!(sd.iter().all(|b| *b == 0));
        sd[0] = 0xAA;
        assert_eq!(
            av_packet_get_side_data(&pkt, AV_PKT_DATA_PRFT as i32).unwrap()[0],
            0xAA
        );
    }

    #[test]
    fn shrink_side_data_errors() {
        let mut pkt = av_packet_alloc();
        av_packet_add_side_data(&mut pkt, 5, vec![1, 2, 3, 4]);
        assert_eq!(av_packet_shrink_side_data(&mut pkt, 5, 2), 0);
        assert_eq!(av_packet_get_side_data(&pkt, 5), Some(&[1u8, 2][..]));
        assert_eq!(av_packet_shrink_side_data(&mut pkt, 5, 9), averror(12));
        assert_eq!(av_packet_shrink_side_data(&mut pkt, 6, 0), averror(2));
    }

    #[test]
    fn pack_unpack_dictionary_roundtrip() {
        let mut dict: Option<AVDictionary> = None;
        av_dict_set(&mut dict, Some("alpha"), Some("1"), 0);
        av_dict_set(&mut dict, Some("beta"), Some("two"), 0);
        let packed = av_packet_pack_dictionary(dict.as_ref()).unwrap();
        assert_eq!(packed, b"alpha\x001\x00beta\x00two\x00");

        let mut out: Option<AVDictionary> = None;
        assert_eq!(av_packet_unpack_dictionary(&packed, &mut out), 0);
        assert_eq!(
            av_dict_get(out.as_ref(), "beta", None, 0).unwrap().value.as_deref(),
            Some("two")
        );
        assert_eq!(rustmpeg_util::av_dict_count(out.as_ref()), 2);

        // NULL dictionary -> NULL buffer (size 0).
        assert!(av_packet_pack_dictionary(None).is_none());
        // Empty / missing input is a no-op.
        let mut untouched: Option<AVDictionary> = None;
        assert_eq!(av_packet_unpack_dictionary(&[], &mut untouched), 0);
        assert!(untouched.is_none());
    }

    #[test]
    fn unpack_dictionary_rejects_malformed() {
        let mut dict: Option<AVDictionary> = None;
        // last byte not NUL
        assert_eq!(
            av_packet_unpack_dictionary(b"k\x00v", &mut dict),
            AVERROR_INVALIDDATA
        );
        // empty key
        assert_eq!(
            av_packet_unpack_dictionary(b"\x00v\x00", &mut dict),
            AVERROR_INVALIDDATA
        );
        // key without a value terminator
        assert_eq!(
            av_packet_unpack_dictionary(b"k\x00", &mut dict),
            AVERROR_INVALIDDATA
        );
        assert_eq!(
            av_packet_unpack_dictionary(b"k\x00v\x00", &mut dict),
            0
        );
        assert_eq!(rustmpeg_util::av_dict_count(dict.as_ref()), 1);
    }

    #[test]
    fn move_ref_and_unref() {
        let mut src = AVPacket::new(b"data");
        src.pts = 5;
        let mut dst = av_packet_alloc();
        av_packet_move_ref(&mut dst, &mut src);
        assert_eq!(dst.data(), b"data");
        assert_eq!(dst.pts, 5);
        assert_eq!(src.pts, AV_NOPTS_VALUE);
        assert!(src.buf.is_none());
        av_packet_unref(&mut dst);
        assert_eq!(dst.pts, AV_NOPTS_VALUE);
        assert_eq!(dst.pos, -1);
        assert!(dst.buf.is_none());
    }

    #[test]
    fn make_refcounted_and_writable() {
        let mut pkt = av_packet_alloc();
        assert_eq!(av_packet_make_refcounted(&mut pkt), 0);
        assert!(pkt.buf.is_some());
        assert_eq!(pkt.size(), 0);

        let mut pkt = AVPacket::new(b"abc");
        let shared = pkt.clone();
        assert_eq!(pkt.buf.as_ref().unwrap().ref_count(), 2);
        assert_eq!(av_packet_make_writable(&mut pkt), 0);
        assert_eq!(pkt.buf.as_ref().unwrap().ref_count(), 1);
        assert_eq!(pkt.data(), b"abc");
        assert_eq!(shared.data(), b"abc");
    }

    #[test]
    fn from_data_takes_ownership() {
        let mut pkt = av_packet_alloc();
        assert_eq!(av_packet_from_data(&mut pkt, vec![1, 2, 3]), 0);
        assert_eq!(pkt.data(), &[1, 2, 3]);
        assert_eq!(pkt.pts, AV_NOPTS_VALUE); // only buf/offset are set
    }

    #[test]
    fn rescale_ts() {
        let mut pkt = av_packet_alloc();
        pkt.pts = 1000;
        pkt.dts = 500;
        pkt.duration = 100;
        av_packet_rescale_ts(&mut pkt, AVRational::new(1, 1000), AVRational::new(1, 90000));
        assert_eq!(pkt.pts, 90000);
        assert_eq!(pkt.dts, 45000);
        assert_eq!(pkt.duration, 9000);
        // NOPTS is left untouched
        let mut pkt = av_packet_alloc();
        av_packet_rescale_ts(&mut pkt, AVRational::new(1, 1000), AVRational::new(1, 90000));
        assert_eq!(pkt.pts, AV_NOPTS_VALUE);
        // duration <= 0 is not rescaled
        let mut pkt = av_packet_alloc();
        pkt.duration = -1;
        av_packet_rescale_ts(&mut pkt, AVRational::new(1, 1000), AVRational::new(1, 90000));
        assert_eq!(pkt.duration, -1);
    }

    #[test]
    fn side_data_name_table() {
        assert_eq!(av_packet_side_data_name(0), Some("Palette"));
        assert_eq!(av_packet_side_data_name(5), Some("Display Matrix"));
        assert_eq!(av_packet_side_data_name(20), Some("Mastering display metadata"));
        assert_eq!(av_packet_side_data_name(31), Some("HDR10+ Dynamic Metadata (SMPTE 2094-40)"));
        assert_eq!(av_packet_side_data_name(43), Some("Gain Map Parameters"));
        assert_eq!(av_packet_side_data_name(44), None);
        assert_eq!(av_packet_side_data_name(-1), None);
    }

    #[test]
    fn side_data_array_helpers() {
        let mut sd: Vec<AVPacketSideData> = Vec::new();
        assert!(av_packet_side_data_new(&mut sd, 3, 4).is_some());
        assert!(av_packet_side_data_add(&mut sd, 5, vec![7, 8]).is_some());
        assert_eq!(sd.len(), 2);
        // replace keeps the position
        av_packet_side_data_add(&mut sd, 3, vec![9]);
        assert_eq!(sd[0], (3, vec![9]));
        assert_eq!(
            av_packet_side_data_get(&sd, 5).map(|e| e.1.clone()),
            Some(vec![7, 8])
        );

        // remove: last match is swapped with the last element
        av_packet_side_data_add(&mut sd, 5, vec![1]);
        av_packet_side_data_add(&mut sd, 6, vec![2]);
        av_packet_side_data_remove(&mut sd, 5);
        assert_eq!(sd.len(), 2);
        assert!(av_packet_side_data_get(&sd, 5).is_none());
        // the last array element (type 6) was swapped into the removed slot
        assert_eq!(sd[1], (6, vec![2]));
        av_packet_side_data_free(&mut sd);
        assert!(sd.is_empty());
    }

    #[test]
    fn prft_side_data() {
        let mut pkt = av_packet_alloc();
        assert_eq!(ff_side_data_set_prft(&mut pkt, 1234), 0);
        let sd = av_packet_get_side_data(&pkt, AV_PKT_DATA_PRFT as i32).unwrap();
        assert_eq!(sd.len(), AV_PRODUCER_REFERENCE_TIME_SIZE);
        assert_eq!(i64::from_ne_bytes(sd[..8].try_into().unwrap()), 1234);
        assert_eq!(i32::from_ne_bytes(sd[8..12].try_into().unwrap()), 0);
        // second call overwrites in place
        assert_eq!(ff_side_data_set_prft(&mut pkt, 99), 0);
        assert_eq!(pkt.side_data.len(), 1);
        let sd = av_packet_get_side_data(&pkt, AV_PKT_DATA_PRFT as i32).unwrap();
        assert_eq!(i64::from_ne_bytes(sd[..8].try_into().unwrap()), 99);
    }
}
