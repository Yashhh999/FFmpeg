//! `libavutil/gain_map.c` + `gain_map.h` (release/9.1) port: ISO 21496-1
//! gain map metadata parameter parsing/serialization.
//!
//! API mapping vs the C header:
//! * [`AVGainMapParams`] / [`AVGainMapChannel`] are `#[repr(C)]` structs with
//!   the exact C field order and types; [`AVGainMapParams::SIZE`] is the C
//!   `sizeof` (148 on the x86-64 oracle), and the struct has
//!   `from_bytes`/`write_to` codecs for the native-endian C layout.
//! * `av_gain_map_params_alloc(size_t *size)` keeps the out-parameter as
//!   `Option<&mut usize>` and returns `Option<...>` for the C NULL.
//! * `av_gain_map_params_create_side_data(AVFrameSideData ***sd, int *nb_sd)`
//!   is modeled on the crate's side-data array,
//!   `&mut Vec<AVFrameSideData>` (`nb_sd` is the vector length): the C
//!   `AV_FRAME_SIDE_DATA_FLAG_REPLACE` call replaces an existing
//!   `AV_FRAME_DATA_GAIN_MAP_PARAMS` entry instead of appending a second one.
//! * `libavcodec/bytestream.h` get/put contexts are local big-endian cursor
//!   helpers with the same clamping behaviour.
//!
//! The C `av_frame_side_data_new()` helper lives in `side_data.c` (a
//! separate registry entry); only the semantics gain_map relies on are
//! modeled here.

use crate::error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use crate::frame::{frame_side_data, AVBuffer, AVFrameSideData};
use crate::mem::av_max_alloc_get;
use crate::rational::{av_cmp_q, av_reduce, AVRational};

/// `AV_ISO21496_VERSION`.
pub const AV_ISO21496_VERSION: i32 = 0;
/// `AV_ISO21496_IDENTIFIER`.
pub const AV_ISO21496_IDENTIFIER: &str = "urn:iso:std:iso:ts:21496:-1";
/// `AV_GAIN_MAP_MAX_PAYLOAD_SIZE` = `5 + 2*8 + 3*5*8`.
pub const AV_GAIN_MAP_MAX_PAYLOAD_SIZE: usize = 141;

const ISO21496_HEADER_SIZE: usize = 5;
const ISO21496_FLAG_MULTICHANNEL: u8 = 1 << 7;
const ISO21496_FLAG_USE_BASE_CG: u8 = 1 << 6;
const ISO21496_FLAG_RESERVED: u8 = 0x3f;

/// `struct AVGainMapChannel`: per-channel gain map parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AVGainMapChannel {
    /// Log-domain minimum gain.
    pub gain_map_min: AVRational,
    /// Log-domain maximum gain.
    pub gain_map_max: AVRational,
    /// Encoding gamma of the stored map values.
    pub gamma: AVRational,
    /// Offset for the base rendition.
    pub base_offset: AVRational,
    /// Offset for the alternate rendition.
    pub alternate_offset: AVRational,
}

/// `AVGainMapParams`: ISO 21496-1 metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AVGainMapParams {
    /// Struct version, `<= AV_ISO21496_VERSION`.
    pub version: i32,
    /// Apply the map in the base rendition's colour space.
    pub use_base_color_space: i32,
    /// log2 display headroom of the base rendition.
    pub base_hdr_headroom: AVRational,
    /// log2 display headroom of the alternate rendition.
    pub alternate_hdr_headroom: AVRational,
    /// Per-channel parameters (R, G, B).
    pub channels: [AVGainMapChannel; 3],
    /// 1 or 3: when 1, every channel shares `channels[0]`.
    pub nb_channels: i32,
}

impl Default for AVGainMapChannel {
    /// The convenience pre-fill of `gain_map_params_default()`.
    fn default() -> Self {
        Self {
            gain_map_min: AVRational::new(0, 1),
            gain_map_max: AVRational::new(0, 1),
            gamma: AVRational::new(1, 1),
            base_offset: AVRational::new(1, 64),
            alternate_offset: AVRational::new(1, 64),
        }
    }
}

impl Default for AVGainMapParams {
    /// `gain_map_params_default()`.
    fn default() -> Self {
        Self {
            version: 0,
            use_base_color_space: 0,
            base_hdr_headroom: AVRational::new(0, 1),
            alternate_hdr_headroom: AVRational::new(0, 1),
            channels: [AVGainMapChannel::default(); 3],
            nb_channels: 1,
        }
    }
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

impl AVGainMapChannel {
    /// `sizeof(struct AVGainMapChannel)` (40 on the x86-64 oracle).
    pub const SIZE: usize = std::mem::size_of::<Self>();

    /// Decode from the native-endian C layout.
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            gain_map_min: get_q(src, std::mem::offset_of!(Self, gain_map_min)),
            gain_map_max: get_q(src, std::mem::offset_of!(Self, gain_map_max)),
            gamma: get_q(src, std::mem::offset_of!(Self, gamma)),
            base_offset: get_q(src, std::mem::offset_of!(Self, base_offset)),
            alternate_offset: get_q(src, std::mem::offset_of!(Self, alternate_offset)),
        })
    }

    /// Encode into the native-endian C layout.
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        put_q(
            dst,
            std::mem::offset_of!(Self, gain_map_min),
            self.gain_map_min,
        );
        put_q(
            dst,
            std::mem::offset_of!(Self, gain_map_max),
            self.gain_map_max,
        );
        put_q(dst, std::mem::offset_of!(Self, gamma), self.gamma);
        put_q(
            dst,
            std::mem::offset_of!(Self, base_offset),
            self.base_offset,
        );
        put_q(
            dst,
            std::mem::offset_of!(Self, alternate_offset),
            self.alternate_offset,
        );
        true
    }
}

impl AVGainMapParams {
    /// `sizeof(AVGainMapParams)` (148 on the x86-64 oracle).
    pub const SIZE: usize = std::mem::size_of::<Self>();

    /// Decode from the native-endian C layout.
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let mut p = Self {
            version: i32::from_ne_bytes(
                src[std::mem::offset_of!(Self, version)..std::mem::offset_of!(Self, version) + 4]
                    .try_into()
                    .expect("4 bytes"),
            ),
            use_base_color_space: i32::from_ne_bytes(
                src[std::mem::offset_of!(Self, use_base_color_space)
                    ..std::mem::offset_of!(Self, use_base_color_space) + 4]
                    .try_into()
                    .expect("4 bytes"),
            ),
            base_hdr_headroom: get_q(src, std::mem::offset_of!(Self, base_hdr_headroom)),
            alternate_hdr_headroom: get_q(src, std::mem::offset_of!(Self, alternate_hdr_headroom)),
            channels: [AVGainMapChannel::default(); 3],
            nb_channels: i32::from_ne_bytes(
                src[std::mem::offset_of!(Self, nb_channels)
                    ..std::mem::offset_of!(Self, nb_channels) + 4]
                    .try_into()
                    .expect("4 bytes"),
            ),
        };
        let base = std::mem::offset_of!(Self, channels);
        for (c, ch) in p.channels.iter_mut().enumerate() {
            *ch = AVGainMapChannel::from_bytes(&src[base + c * AVGainMapChannel::SIZE..])
                .expect("channel bytes");
        }
        Some(p)
    }

    /// Encode into the native-endian C layout.
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        let o = std::mem::offset_of!(Self, version);
        dst[o..o + 4].copy_from_slice(&self.version.to_ne_bytes());
        let o = std::mem::offset_of!(Self, use_base_color_space);
        dst[o..o + 4].copy_from_slice(&self.use_base_color_space.to_ne_bytes());
        put_q(
            dst,
            std::mem::offset_of!(Self, base_hdr_headroom),
            self.base_hdr_headroom,
        );
        put_q(
            dst,
            std::mem::offset_of!(Self, alternate_hdr_headroom),
            self.alternate_hdr_headroom,
        );
        let base = std::mem::offset_of!(Self, channels);
        for (c, ch) in self.channels.iter().enumerate() {
            assert!(ch.write_to(&mut dst[base + c * AVGainMapChannel::SIZE..]));
        }
        let o = std::mem::offset_of!(Self, nb_channels);
        dst[o..o + 4].copy_from_slice(&self.nb_channels.to_ne_bytes());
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

/// `CHECK_SIGNED(q)`: the denominator must be positive.
#[inline]
fn check_signed(q: AVRational) -> bool {
    q.den > 0
}

/// `CHECK_UNSIGNED(q)`: non-negative numerator and positive denominator.
#[inline]
fn check_unsigned(q: AVRational) -> bool {
    q.num >= 0 && q.den > 0
}

/// `av_gain_map_params_validate()`: 0 when valid, else
/// `AVERROR_INVALIDDATA`.
pub fn av_gain_map_params_validate(p: &AVGainMapParams) -> i32 {
    if !(0 <= p.version && p.version <= AV_ISO21496_VERSION) {
        return AVERROR_INVALIDDATA;
    }
    if !(p.nb_channels == 1 || p.nb_channels == 3) {
        return AVERROR_INVALIDDATA;
    }
    if !check_unsigned(p.base_hdr_headroom) {
        return AVERROR_INVALIDDATA;
    }
    if !check_unsigned(p.alternate_hdr_headroom) {
        return AVERROR_INVALIDDATA;
    }

    for c in 0..p.nb_channels as usize {
        let ch = &p.channels[c];
        if !check_signed(ch.gain_map_min) {
            return AVERROR_INVALIDDATA;
        }
        if !check_signed(ch.gain_map_max) {
            return AVERROR_INVALIDDATA;
        }
        if !(check_unsigned(ch.gamma) && ch.gamma.num != 0) {
            return AVERROR_INVALIDDATA;
        }
        if !check_unsigned(ch.base_offset) {
            return AVERROR_INVALIDDATA;
        }
        if !check_unsigned(ch.alternate_offset) {
            return AVERROR_INVALIDDATA;
        }
        if av_cmp_q(ch.gain_map_min, ch.gain_map_max) > 0 {
            return AVERROR_INVALIDDATA;
        }
    }

    0
}

/// `iso21496_payload_size()`: `4*4 + nb_channels * 10*4`.
fn iso21496_payload_size(nb_channels: i32) -> usize {
    4 * 4 + nb_channels as usize * 10 * 4
}

/// `make_q()`: reduce into `AVRational`, rejecting a zero denominator.
fn make_q(num: i64, den: u32, out: &mut AVRational) -> i32 {
    if den == 0 {
        return AVERROR_INVALIDDATA;
    }
    let (n, d, _) = av_reduce(num, i64::from(den), i64::from(i32::MAX));
    out.num = n;
    out.den = d;
    0
}

/// `GetByteContext`: big-endian reader with bytestream2's clamped reads.
struct GetByteContext<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> GetByteContext<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.data.len() - self.pos
    }

    /// `bytestream2_get_byte()`.
    fn get_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    /// `bytestream2_get_be16()`.
    fn get_be16(&mut self) -> u16 {
        let left = self.bytes_left();
        let v = if left >= 2 {
            u16::from_be_bytes([self.data[self.pos], self.data[self.pos + 1]])
        } else {
            0
        };
        self.pos += left.min(2);
        v
    }

    /// `bytestream2_get_be32u()` (the unsigned variant used by gain_map).
    fn get_be32u(&mut self) -> u32 {
        let left = self.bytes_left();
        let v = if left >= 4 {
            u32::from_be_bytes(
                self.data[self.pos..self.pos + 4]
                    .try_into()
                    .expect("4 bytes"),
            )
        } else {
            0
        };
        self.pos += left.min(4);
        v
    }
}

/// `PutByteContext`: big-endian writer with bytestream2's clamped writes.
struct PutByteContext<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> PutByteContext<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn put_byte(&mut self, v: u8) {
        if self.pos < self.buf.len() {
            self.buf[self.pos] = v;
            self.pos += 1;
        }
    }

    fn put_be16(&mut self, v: u16) {
        let left = self.buf.len() - self.pos;
        if left >= 2 {
            self.buf[self.pos..self.pos + 2].copy_from_slice(&v.to_be_bytes());
        }
        self.pos += left.min(2);
    }

    fn put_be32(&mut self, v: u32) {
        let left = self.buf.len() - self.pos;
        if left >= 4 {
            self.buf[self.pos..self.pos + 4].copy_from_slice(&v.to_be_bytes());
        }
        self.pos += left.min(4);
    }
}

/// `get_sq()`: signed numerator, unsigned denominator.
fn get_sq(gb: &mut GetByteContext<'_>, out: &mut AVRational) -> i32 {
    let num = gb.get_be32u() as i32;
    let den = gb.get_be32u();
    make_q(i64::from(num), den, out)
}

/// `get_uq()`: unsigned numerator and denominator.
fn get_uq(gb: &mut GetByteContext<'_>, out: &mut AVRational) -> i32 {
    let num = gb.get_be32u();
    let den = gb.get_be32u();
    make_q(i64::from(num), den, out)
}

/// `av_gain_map_params_from_iso21496()`: parse an ISO 21496-1 payload.
///
/// The C NULL `p`/`data` check has no Rust equivalent (references are never
/// null); an empty slice takes the size check path (`AVERROR_INVALIDDATA`).
pub fn av_gain_map_params_from_iso21496(p: &mut AVGainMapParams, data: &[u8]) -> i32 {
    if data.len() < ISO21496_HEADER_SIZE || data.len() > i32::MAX as usize {
        return AVERROR_INVALIDDATA;
    }

    let mut gb = GetByteContext::new(data);

    // Parse header
    let minimum_version = gb.get_be16();
    let writer_version = gb.get_be16();
    if i32::from(minimum_version) > AV_ISO21496_VERSION
        || i32::from(writer_version) < i32::from(minimum_version)
    {
        return AVERROR_PATCHWELCOME;
    }
    let flags = gb.get_byte();

    // Reserved bits are only tolerated for writer_version > 0.
    if writer_version == 0 && (flags & ISO21496_FLAG_RESERVED) != 0 {
        return AVERROR_INVALIDDATA;
    }

    p.version = AV_ISO21496_VERSION;
    p.nb_channels = if flags & ISO21496_FLAG_MULTICHANNEL != 0 {
        3
    } else {
        1
    };
    p.use_base_color_space = i32::from(flags & ISO21496_FLAG_USE_BASE_CG != 0);

    // Parse payload
    if gb.bytes_left() < iso21496_payload_size(p.nb_channels) {
        return AVERROR_INVALIDDATA;
    }

    let mut ret = get_uq(&mut gb, &mut p.base_hdr_headroom);
    if ret < 0 {
        return ret;
    }
    ret = get_uq(&mut gb, &mut p.alternate_hdr_headroom);
    if ret < 0 {
        return ret;
    }

    for c in 0..p.nb_channels as usize {
        let ch = &mut p.channels[c];
        ret = get_sq(&mut gb, &mut ch.gain_map_min);
        if ret < 0 {
            return ret;
        }
        ret = get_sq(&mut gb, &mut ch.gain_map_max);
        if ret < 0 {
            return ret;
        }
        ret = get_uq(&mut gb, &mut ch.gamma);
        if ret < 0 {
            return ret;
        }
        ret = get_sq(&mut gb, &mut ch.base_offset);
        if ret < 0 {
            return ret;
        }
        ret = get_sq(&mut gb, &mut ch.alternate_offset);
        if ret < 0 {
            return ret;
        }
    }

    // nb_channels == 1 means every channel shares the same parameters
    for c in p.nb_channels as usize..3 {
        p.channels[c] = p.channels[0];
    }

    av_gain_map_params_validate(p)
}

fn put_q_be(pb: &mut PutByteContext<'_>, q: AVRational) {
    pb.put_be32(q.num as u32);
    pb.put_be32(q.den as u32);
}

/// `av_gain_map_params_to_iso21496()`: serialize into `buf` (which must hold
/// at least [`AV_GAIN_MAP_MAX_PAYLOAD_SIZE`] bytes for every valid struct);
/// returns the number of bytes written.
pub fn av_gain_map_params_to_iso21496(p: &AVGainMapParams, buf: &mut [u8]) -> i32 {
    // Ensures representability in the bitstream
    let ret = av_gain_map_params_validate(p);
    if ret < 0 {
        return ret;
    }

    let mut pb = PutByteContext::new(buf);

    let channels = if av_gain_map_channels_identical(p) != 0 {
        1
    } else {
        p.nb_channels
    };
    let mut flags = 0u8;
    if channels == 3 {
        flags |= ISO21496_FLAG_MULTICHANNEL;
    }
    if p.use_base_color_space != 0 {
        flags |= ISO21496_FLAG_USE_BASE_CG;
    }

    pb.put_be16(p.version as u16); // minimum_version
    pb.put_be16(p.version as u16); // writer_version
    pb.put_byte(flags);
    put_q_be(&mut pb, p.base_hdr_headroom);
    put_q_be(&mut pb, p.alternate_hdr_headroom);

    for c in 0..channels as usize {
        let ch = &p.channels[c];
        put_q_be(&mut pb, ch.gain_map_min);
        put_q_be(&mut pb, ch.gain_map_max);
        put_q_be(&mut pb, ch.gamma);
        put_q_be(&mut pb, ch.base_offset);
        put_q_be(&mut pb, ch.alternate_offset);
    }

    pb.pos as i32
}

/// `av_gain_map_channels_identical()`: 1 when all three channels are equal.
#[must_use]
pub fn av_gain_map_channels_identical(p: &AVGainMapParams) -> i32 {
    // C static_asserts the struct is tightly packed (5 rationals).
    i32::from(p.channels[0] == p.channels[1] && p.channels[0] == p.channels[2])
}

/// `av_gain_map_params_alloc()`.
pub fn av_gain_map_params_alloc(size: Option<&mut usize>) -> Option<AVGainMapParams> {
    let ok = av_max_alloc_get() >= AVGainMapParams::SIZE;
    if let Some(size) = size {
        *size = if ok { AVGainMapParams::SIZE } else { 0 };
    }
    if !ok {
        return None;
    }
    Some(AVGainMapParams::default())
}

/// `av_gain_map_params_create_side_data()`: replace (or append) the
/// `AV_FRAME_DATA_GAIN_MAP_PARAMS` entry of a side-data array and initialize
/// it to the defaults. `nb_sd` is `sd.len()` in this model.
pub fn av_gain_map_params_create_side_data(
    sd: &mut Vec<AVFrameSideData>,
) -> Option<&mut AVFrameSideData> {
    if av_max_alloc_get() < AVGainMapParams::SIZE {
        return None;
    }
    let idx = match sd
        .iter()
        .position(|e| e.type_ == frame_side_data::GAIN_MAP_PARAMS)
    {
        Some(i) => {
            // replace_side_data_from_buf(): free the dictionary and buffer.
            sd[i].metadata = None;
            sd[i].buf = AVBuffer::new(AVGainMapParams::SIZE);
            i
        }
        None => {
            sd.push(AVFrameSideData {
                type_: frame_side_data::GAIN_MAP_PARAMS,
                buf: AVBuffer::new(AVGainMapParams::SIZE),
                metadata: None,
            });
            sd.len() - 1
        }
    };
    let entry = &mut sd[idx];
    AVGainMapParams::default().write_to(entry.buf.make_mut());
    Some(entry)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_validate() {
        let p = AVGainMapParams::default();
        assert_eq!(p.version, 0);
        assert_eq!(p.nb_channels, 1);
        assert_eq!(p.base_hdr_headroom, AVRational::new(0, 1));
        assert_eq!(p.channels[0].gamma, AVRational::new(1, 1));
        assert_eq!(p.channels[0].base_offset, AVRational::new(1, 64));
        assert_eq!(av_gain_map_params_validate(&p), 0);
        assert_eq!(av_gain_map_channels_identical(&p), 1);

        let mut bad = p;
        bad.nb_channels = 2;
        assert_eq!(av_gain_map_params_validate(&bad), AVERROR_INVALIDDATA);
    }

    #[test]
    fn iso_roundtrip() {
        let mut m = AVGainMapParams::default();
        m.nb_channels = 3;
        m.base_hdr_headroom = AVRational::new(1, 2);
        m.channels[1].gamma = AVRational::new(2, 3);
        m.channels[0].gain_map_min = AVRational::new(-1, 2);
        assert_eq!(av_gain_map_channels_identical(&m), 0);

        let mut buf = [0u8; AV_GAIN_MAP_MAX_PAYLOAD_SIZE];
        let n = av_gain_map_params_to_iso21496(&m, &mut buf);
        assert_eq!(n, 141);
        let mut q = AVGainMapParams::default();
        assert_eq!(
            av_gain_map_params_from_iso21496(&mut q, &buf[..n as usize]),
            0
        );
        assert_eq!(q, m);
    }

    #[test]
    fn short_and_reserved_payloads() {
        let p = AVGainMapParams::default();
        let mut buf = [0u8; AV_GAIN_MAP_MAX_PAYLOAD_SIZE];
        let n = av_gain_map_params_to_iso21496(&p, &mut buf);
        assert_eq!(n, 61);

        let mut q = AVGainMapParams::default();
        assert_eq!(
            av_gain_map_params_from_iso21496(&mut q, &buf[..4]),
            AVERROR_INVALIDDATA
        );
        assert_eq!(
            av_gain_map_params_from_iso21496(&mut q, &buf[..(n as usize - 1)]),
            AVERROR_INVALIDDATA
        );

        buf[4] = 0x3f;
        assert_eq!(
            av_gain_map_params_from_iso21496(&mut q, &buf[..n as usize]),
            AVERROR_INVALIDDATA
        );
        buf[2] = 0;
        buf[3] = 1; // writer_version 1
        assert_eq!(
            av_gain_map_params_from_iso21496(&mut q, &buf[..n as usize]),
            0
        );

        buf[1] = 1; // minimum_version 1
        assert_eq!(
            av_gain_map_params_from_iso21496(&mut q, &buf[..n as usize]),
            AVERROR_PATCHWELCOME
        );
    }

    #[test]
    fn side_data_replaces() {
        let mut sd = Vec::new();
        let e = av_gain_map_params_create_side_data(&mut sd).expect("side data");
        assert_eq!(e.type_, frame_side_data::GAIN_MAP_PARAMS);
        assert_eq!(e.size(), AVGainMapParams::SIZE);
        let _ = av_gain_map_params_create_side_data(&mut sd).expect("side data 2");
        assert_eq!(sd.len(), 1);
    }
}
