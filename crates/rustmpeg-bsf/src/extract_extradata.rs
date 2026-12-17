//! `extract_extradata` bitstream filter
//! (`libavcodec/bsf/extract_extradata.c`, release/9.1).
//!
//! Extracts the parameter sets / global headers of a packet into
//! `AV_PKT_DATA_NEW_EXTRADATA` packet side data and, with `remove=1`, strips
//! them from the packet payload.  Which bytes count as extradata is decided
//! per codec exactly like upstream:
//!
//! * AV1 (`extract_extradata_av1`): sequence header OBUs and metadata OBUs of
//!   type HDR_CLL / HDR_MDCV (`ff_av1_packet_split`, `parse_obu_header`,
//!   `get_leb`, `get_obu_bit_length`);
//! * H.264 / HEVC / VVC (`extract_extradata_h2645`): SPS/PPS (H.264),
//!   VPS/SPS/PPS (HEVC and VVC) NAL units (`ff_h2645_packet_split`,
//!   `ff_h2645_unit_requires_zero_byte`);
//! * LCEVC (`extract_extradata_lcevc`): the SEQUENCE/GLOBAL config payloads
//!   of IDR/non-IDR NAL units (`process_lcevc_nalu`);
//! * MPEG-1/2 video (`extract_extradata_mpeg12`), MPEG-4/AVS2/AVS3/CAVS
//!   (`extract_extradata_mpeg4`) and VC-1 (`extract_extradata_vc1`) with the
//!   literal start-code state machines (`avpriv_find_start_code`).
//!
//! The C `extract_tab` registers exactly: AV1, AVS2, AVS3, CAVS, H.264, HEVC,
//! LCEVC, MPEG-1 video, MPEG-2 video, MPEG-4, VC-1 and VVC.  VP9 and JPEG are
//! *not* registered upstream (the bsf rejects them with `AVERROR_BUG`), so
//! they are not handled here either.
//!
//! `AV_INPUT_BUFFER_PADDING_SIZE` (64) zero bytes are logically appended to
//! every buffer the C code allocates: the Rust payloads are exact `Vec<u8>`s
//! and every reader in this file zero-fills past the end, which is
//! observationally identical.  The `remove` option is an `AVOption` in
//! `[0, 1]`; any non-zero value behaves like 1, as in C.
//!
//! `par_out` is a plain copy of `par_in` for this filter (the C `init` only
//! selects the extract function), exposed through
//! [`ExtractExtradataBsf::extradata_out`].
//!
//! Traps of the C implementation reproduced here:
//! * `ff_h2645_extract_rbsp` scans start codes in 2-byte steps; a raw NAL may
//!   therefore keep one trailing zero byte of the following start code, and
//!   that byte is part of the extracted extradata (`H2645NAL.raw_size`).
//! * The H.264/HEVC/VVC extradata is re-assembled with a fixed 4-byte start
//!   code per unit, while the filtered stream uses the zero-byte rule of
//!   Annex B (`ff_h2645_unit_requires_zero_byte`).
//! * HEVC requires both VPS and SPS (PPS alone or SPS alone is not enough);
//!   H.264 and VVC only require an SPS.
//!
//! Documented limits:
//! * LCEVC is implemented from the C source but could not be driven through
//!   the oracle (the system FFmpeg has a LCEVC decoder, no encoder); its
//!   tests are hand-computed unit vectors.
//! * VVC is implemented (header parsing, VPS/SPS/PPS extraction), but the
//!   local FFmpeg build cannot mux VVC into NUT ("no codec tag defined"), so
//!   it has no oracle fixture; unit tests cover its header and the shared
//!   H.264/HEVC/VVC NAL splitter (also oracle-tested through H.264/HEVC).
//! * VC-1, AVS2, AVS3 and CAVS cannot be driven through the oracle in this
//!   environment (no encoder / no demuxable sample); the MPEG-4 extractor
//!   they share is oracle-tested through MPEG-4, the VC-1 state machine is
//!   unit-tested.
//! * MP4 / length-prefixed input is rejected with `AVERROR_INVALIDDATA`: the
//!   C filter always calls `ff_h2645_packet_split` with `is_nalff = 0`, even
//!   when the packets carry length prefixes (the `h264_global` fixture goes
//!   through `h264_mp4toannexb` first).
//! * The C code stores `int` sizes; here sizes are `usize`/`i64`, so
//!   multi-gigabyte packets do not wrap (a C overflow would be undefined
//!   behaviour, not a meaningful reference).

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AV1, AV_CODEC_ID_AVS2, AV_CODEC_ID_AVS3, AV_CODEC_ID_CAVS, AV_CODEC_ID_H264,
    AV_CODEC_ID_HEVC, AV_CODEC_ID_LCEVC, AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO,
    AV_CODEC_ID_MPEG4, AV_CODEC_ID_VC1, AV_CODEC_ID_VVC,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    AVPacket,
    error::{AVERROR_BUG, AVERROR_INVALIDDATA, averror},
};

use crate::filter_units::find_next_start_code;
use crate::{rb16, rb32};

// ---------------------------------------------------------------------------
// Constants from the C headers
// ---------------------------------------------------------------------------

// NAL unit types (`libavcodec/h264.h`, `libavcodec/hevc/hevc.h`,
// `libavcodec/vvc.h`, `libavcodec/lcevc.h`).
const H264_NAL_SPS: i32 = 7;
const H264_NAL_PPS: i32 = 8;
const HEVC_NAL_VPS: i32 = 32;
const HEVC_NAL_SPS: i32 = 33;
const HEVC_NAL_PPS: i32 = 34;
const VVC_OPI_NUT: i32 = 12;
const VVC_VPS_NUT: i32 = 14;
const VVC_SPS_NUT: i32 = 15;
const VVC_PPS_NUT: i32 = 16;
const VVC_SUFFIX_APS_NUT: i32 = 18;
const VVC_IDR_W_RADL: i32 = 7;
const VVC_RSV_IRAP_11: i32 = 11;
const LCEVC_NON_IDR_NUT: i32 = 28;
const LCEVC_IDR_NUT: i32 = 29;

// LCEVC payload types (`libavcodec/lcevc.h`).
const LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG: i32 = 0;
const LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG: i32 = 1;
const LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO: i32 = 5;

// VC-1 markers (`libavcodec/vc1_common.h`).
const VC1_CODE_ENTRYPOINT: u32 = 0x0000_010E;
const VC1_CODE_SEQHDR: u32 = 0x0000_010F;

// AV1 OBU types and metadata types (`libavcodec/av1.h`).
const AV1_OBU_SEQUENCE_HEADER: i32 = 1;
const AV1_OBU_TEMPORAL_DELIMITER: i32 = 2;
const AV1_OBU_TILE_GROUP: i32 = 4;
const AV1_OBU_METADATA: i32 = 5;
const AV1_OBU_FRAME: i32 = 6;
const AV1_OBU_TILE_LIST: i32 = 8;
const AV1_OBU_PADDING: i32 = 15;
const AV1_METADATA_TYPE_HDR_CLL: i32 = 1;
const AV1_METADATA_TYPE_HDR_MDCV: i32 = 2;

/// `MAX_OBU_HEADER_SIZE` (`av1_parse.h`): OBU header fields + max leb128.
const MAX_OBU_HEADER_SIZE: usize = 10;

/// `IS_MARKER` (`vc1_common.h`).
fn is_marker(x: u32) -> bool {
    (x & !0xFF) == 0x100
}

/// `val_in_array`.
fn val_in_array(arr: &[i32], val: i32) -> bool {
    arr.contains(&val)
}

// ---------------------------------------------------------------------------
// Bit reader: literal `init_get_bits` / `get_bits` checked-mode semantics
// ---------------------------------------------------------------------------

/// Checked-mode `GetBitContext` (`libavcodec/get_bits.h`) over a byte slice
/// with an explicit bit size.  Reads past the end return zero bits and the
/// index clamps at `size_in_bits_plus8`, exactly like the C checked reader
/// (the C reader relies on input padding; here the padding is virtual).
#[derive(Clone, Copy)]
struct BitReader<'a> {
    data: &'a [u8],
    index: i32,
    size_in_bits: i32,
    size_in_bits_plus8: i32,
}

impl<'a> BitReader<'a> {
    /// `init_get_bits`.  Returns `None` where C returns `AVERROR_INVALIDDATA`
    /// (`bit_size < 0`, `bit_size` close to `INT_MAX`, or no buffer).
    fn new(data: &'a [u8], bit_size: i64) -> Option<Self> {
        // C: if (bit_size >= INT_MAX - FFMAX(7, AV_INPUT_BUFFER_PADDING_SIZE*8)
        //        || bit_size < 0 || !buffer) error;
        if bit_size < 0 || bit_size > i64::from(i32::MAX) - 512 {
            return None;
        }
        let bit_size = bit_size as i32;
        Some(Self {
            data,
            index: 0,
            size_in_bits: bit_size,
            size_in_bits_plus8: bit_size.wrapping_add(8),
        })
    }

    /// `get_bits_count`.
    #[inline]
    fn bits_count(&self) -> i32 {
        self.index
    }

    /// `get_bits_left`.
    #[inline]
    fn bits_left(&self) -> i32 {
        self.size_in_bits - self.index
    }

    /// One bit with checked-mode overread.  Like C, bits up to
    /// `size_in_bits_plus8` are read from the buffer itself (the last byte is
    /// still readable past `size_in_bits`); only bytes beyond the slice read
    /// as zero (the virtual padding).
    #[inline]
    fn get_bit(&mut self) -> u32 {
        let byte = self
            .data
            .get((self.index >> 3) as usize)
            .copied()
            .unwrap_or(0);
        let bit = u32::from((byte >> (7 - (self.index & 7))) & 1);
        // SKIP_COUNTER: index = min(size_in_bits_plus8, index + 1).
        self.index = (self.index + 1).min(self.size_in_bits_plus8);
        bit
    }

    /// `get_bits(s, n)` for the widths used here (<= 25 in C's fast path).
    fn get_bits(&mut self, n: i32) -> u32 {
        debug_assert!((0..=25).contains(&n));
        let mut value = 0u32;
        for _ in 0..n {
            value = (value << 1) | self.get_bit();
        }
        value
    }

    /// `skip_bits1`.
    #[inline]
    fn skip_bit(&mut self) {
        self.index = (self.index + 1).min(self.size_in_bits_plus8);
    }

    /// `skip_bits(s, n)` (checked: clamped).
    fn skip_bits(&mut self, n: i32) {
        self.index = (self.index + n).min(self.size_in_bits_plus8);
    }
}

// ---------------------------------------------------------------------------
// Byte helpers (`GetByteContext` / `PutByteContext` of bytestream.h)
// ---------------------------------------------------------------------------

/// `GetByteContext`: a cursor over a byte slice.  The unchecked accessors
/// (`*u`) advance past the end like C (reads there yield 0); the checked
/// ones clamp.
#[derive(Clone, Copy)]
struct GetByte<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> GetByte<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn tell(&self) -> i64 {
        self.pos as i64
    }

    #[inline]
    fn bytes_left(&self) -> i64 {
        self.data.len() as i64 - self.pos as i64
    }

    /// `g->buffer`: the unread part (`&[]` once the cursor left the buffer).
    #[inline]
    fn buffer(&self) -> &'a [u8] {
        &self.data[self.pos.min(self.data.len())..]
    }

    /// `bytestream2_get_be16u` (unchecked, zero-filled past the end).
    fn get_be16u(&mut self) -> u16 {
        let v = rb16(&self.data[self.pos.min(self.data.len())..]);
        self.pos = self.pos.wrapping_add(2);
        v
    }

    /// `bytestream2_skip` (checked: never past the end).
    fn skip(&mut self, size: usize) {
        let left = self.bytes_left();
        if left > 0 {
            self.pos += (left as usize).min(size);
        }
    }

    /// `bytestream2_skipu` (unchecked advance).
    fn skipu(&mut self, size: usize) {
        self.pos = self.pos.wrapping_add(size);
    }
}

/// `PutByteContext` writer.  The C `*u` accessors are unchecked `memcpy`s
/// into a pre-sized buffer; here the buffer grows, and the sizes the C
/// asserts (only under `av_assert1`) are checked by the caller.
struct PutByte {
    buf: Vec<u8>,
}

impl PutByte {
    fn new(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    fn tell(&self) -> i64 {
        self.buf.len() as i64
    }

    fn put_byteu(&mut self, b: u8) {
        self.buf.push(b);
    }

    fn put_be16u(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn put_be24u(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes()[1..4]);
    }

    fn put_be32u(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn put_bufferu(&mut self, src: &[u8]) {
        self.buf.extend_from_slice(src);
    }

    fn into_inner(self) -> Vec<u8> {
        self.buf
    }
}

// ---------------------------------------------------------------------------
// AV1 (av1_parse.c / av1_parse.h / leb.h)
// ---------------------------------------------------------------------------

/// One valid OBU of `AV1Packet`, as offsets into the packet payload.
#[derive(Clone, Debug, Default)]
struct Av1Obu {
    /// `AV1OBU.data` offset (payload start).
    data_start: usize,
    /// `AV1OBU.size_bits`: bit length of the payload after trailing bits.
    size_bits: i64,
    /// `AV1OBU.raw_size`: whole OBU size including the header.
    raw_size: i32,
    /// `AV1OBU.raw_data` offset (OBU start).
    raw_start: usize,
    /// `AV1OBU.type`.
    type_: i32,
}

/// `get_leb128` (`leb.h`).
fn get_leb128(gb: &mut BitReader<'_>) -> i64 {
    let mut ret: i64 = 0;
    for i in 0..8 {
        let byte = gb.get_bits(8) as i32;
        ret |= i64::from(byte & 0x7f) << (i * 7);
        if byte & 0x80 == 0 {
            break;
        }
    }
    ret
}

/// `get_leb` (`leb.h`): all coded bits are read, values > UINT_MAX are
/// truncated (the C `int` shift is ported with wrapping arithmetic).
fn get_leb(gb: &mut BitReader<'_>) -> u32 {
    let mut leb: u32 = 0;
    let mut i = 0u32;
    loop {
        let byte = gb.get_bits(8) as i32;
        let bits = (byte & 0x7f) as u32;
        let more = byte & 0x80;
        if i <= 4 {
            leb |= bits.wrapping_shl(i * 7);
        }
        i += 1;
        if i == 8 || more == 0 {
            break;
        }
    }
    leb
}

/// Fields of `parse_obu_header` (`av1_parse.h`) that this filter uses.
/// (`AV1OBU` also stores temporal_id/spatial_id, but extract_extradata never
/// reads them.)
struct ObuHeader {
    /// `obu_size`: payload size.
    obu_size: i64,
    /// `start_pos`: OBU header length in bytes.
    start_pos: i32,
    /// `type`.
    type_: i32,
}

/// `parse_obu_header` (`av1_parse.h`).  The C return value (the whole-OBU
/// length) is `obu_size + start_pos`, checked against `buf_size`.
fn parse_obu_header(buf: &[u8]) -> Result<ObuHeader, i32> {
    let buf_size = buf.len();
    let head = &buf[..buf_size.min(MAX_OBU_HEADER_SIZE)];
    let mut gb = BitReader::new(head, (head.len() as i64) * 8).ok_or(AVERROR_INVALIDDATA)?;

    if gb.get_bit() != 0 {
        // obu_forbidden_bit
        return Err(AVERROR_INVALIDDATA);
    }
    let type_ = gb.get_bits(4) as i32;
    let extension_flag = gb.get_bits(1);
    let has_size_flag = gb.get_bits(1);
    gb.skip_bit(); // obu_reserved_1bit

    if extension_flag != 0 {
        let _temporal_id = gb.get_bits(3);
        let _spatial_id = gb.get_bits(2);
        gb.skip_bits(3); // extension_header_reserved_3bits
    }

    let obu_size: i64 = if has_size_flag != 0 {
        get_leb128(&mut gb)
    } else {
        buf_size as i64 - 1 - i64::from(extension_flag)
    };

    if gb.bits_left() < 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    let start_pos = gb.bits_count() / 8;
    let size = obu_size + i64::from(start_pos);
    if size > buf_size as i64 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(ObuHeader {
        obu_size,
        start_pos,
        type_,
    })
}

/// `get_obu_bit_length` (`av1_parse.h`).
fn get_obu_bit_length(buf: &[u8], size: i32, type_: i32) -> i64 {
    if type_ == AV1_OBU_TILE_GROUP || type_ == AV1_OBU_TILE_LIST || type_ == AV1_OBU_FRAME {
        return if size > i32::MAX / 8 {
            i64::from(averror(34)) // AVERROR(ERANGE)
        } else {
            i64::from(size) * 8
        };
    }

    let mut size = size as usize;
    while size > 0 && buf[size - 1] == 0 {
        size -= 1;
    }
    if size == 0 {
        return 0;
    }
    let v = buf[size - 1];
    if size > i32::MAX as usize / 8 {
        return i64::from(averror(34));
    }
    let mut bits = (size * 8) as i64;
    if v != 0 {
        bits -= i64::from(v.trailing_zeros()) + 1;
    }
    bits
}

/// `ff_av1_packet_split`: returns the valid OBUs (`nb_obus` entries).
fn av1_packet_split(data: &[u8]) -> Result<Vec<Av1Obu>, i32> {
    let mut obus: Vec<Av1Obu> = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let raw_start = pos;
        let hdr = parse_obu_header(&data[pos..])?;
        // C: obu->size = obu_size (int); the header check bounds it by
        // buf_size, so the truncation is value preserving.
        let obu_size = hdr.obu_size as i32;
        let raw_size = obu_size + hdr.start_pos;
        pos += raw_size as usize;
        let data_start = raw_start + hdr.start_pos as usize;

        let size_bits = get_obu_bit_length(
            &data[data_start..data_start + obu_size as usize],
            obu_size,
            hdr.type_,
        );

        if size_bits < 0
            || (size_bits == 0
                && hdr.type_ != AV1_OBU_TEMPORAL_DELIMITER
                && hdr.type_ != AV1_OBU_PADDING)
        {
            // "Invalid OBU of type %d, skipping."
            continue;
        }

        obus.push(Av1Obu {
            data_start,
            size_bits,
            raw_size,
            raw_start,
            type_: hdr.type_,
        });
    }
    Ok(obus)
}

/// `metadata_is_global`.
fn metadata_is_global(obu: &Av1Obu, data: &[u8]) -> bool {
    // C: init_get_bits(&gb, obu->data, obu->size_bits) -- the buffer is the
    // rest of the packet, so reads past size_bits see the following bytes
    // (the reader is bounded by size_bits + 8, not by the payload size).
    let payload = &data[obu.data_start..];
    let Some(mut gb) = BitReader::new(payload, obu.size_bits) else {
        return false;
    };
    let metadata_type = get_leb(&mut gb);
    val_in_array(
        &[AV1_METADATA_TYPE_HDR_CLL, AV1_METADATA_TYPE_HDR_MDCV],
        metadata_type as i32, // C: int metadata_type = get_leb(&gb);
    )
}

/// `obu_is_global`.
fn obu_is_global(obu: &Av1Obu, data: &[u8]) -> bool {
    if !val_in_array(&[AV1_OBU_SEQUENCE_HEADER, AV1_OBU_METADATA], obu.type_) {
        return false;
    }
    if obu.type_ != AV1_OBU_METADATA {
        return true;
    }
    metadata_is_global(obu, data)
}

// ---------------------------------------------------------------------------
// H.264 / HEVC / VVC / LCEVC NAL splitting (h2645_parse.c)
// ---------------------------------------------------------------------------

/// One `H2645NAL` of `ff_h2645_packet_split`.
#[derive(Clone, Debug, Default)]
struct H2645Nal {
    /// Unescaped RBSP data (`H2645NAL.data`, `size` bytes).
    data: Vec<u8>,
    size: usize,
    /// Bit size of the data after trailing bits (`H2645NAL.size_bits`).
    size_bits: i64,
    /// Raw NAL bytes (emulation prevention intact), as an offset/length into
    /// the input packet (`H2645NAL.raw_data`, `raw_size`).
    raw_start: usize,
    raw_size: usize,
    type_: i32,
    ref_idc: i32,
    temporal_id: i32,
    nuh_layer_id: i32,
    /// Positions in `data` of removed emulation prevention bytes
    /// (`H2645NAL.skipped_bytes_pos`).
    skipped_bytes_pos: Vec<i32>,
}

/// Result of `ff_h2645_extract_rbsp`.
struct RbspResult {
    data: Vec<u8>,
    size: usize,
    raw_size: usize,
    skipped_bytes_pos: Vec<i32>,
}

/// `ff_h2645_extract_rbsp` (single NAL, no RBSP pool).
fn h2645_extract_rbsp(src: &[u8], length_in: usize, small_padding: bool) -> RbspResult {
    let mut length = length_in;
    let mut i: usize = 0;

    while i + 1 < length {
        if src[i] != 0 {
            i += 2;
            continue;
        }
        if i > 0 && src[i - 1] == 0 {
            i -= 1;
        }
        if i + 2 < length && src[i + 1] == 0 && (src[i + 2] == 3 || src[i + 2] == 1) {
            if src[i + 2] == 1 {
                // startcode, so we must be past the end
                length = i;
            }
            break;
        }
        i += 2;
    }

    // C: if (i >= length - 1 && small_padding) { no escaped 0 }
    if (length == 0 || i + 1 >= length) && small_padding {
        return RbspResult {
            data: src[..length].to_vec(),
            size: length,
            raw_size: length,
            skipped_bytes_pos: Vec::new(),
        };
    } else if i > length {
        i = length;
    }

    let mut dst: Vec<u8> = Vec::with_capacity(length);
    dst.extend_from_slice(&src[..i]);
    let mut si = i;
    let mut skipped_bytes_pos: Vec<i32> = Vec::new();
    let mut hit_nsc = false;
    while si + 2 < length {
        // remove escapes (very rare 1:2^22)
        if src[si + 2] > 3 {
            dst.push(src[si]);
            si += 1;
            dst.push(src[si]);
            si += 1;
        } else if src[si] == 0 && src[si + 1] == 0 && src[si + 2] != 0 {
            if src[si + 2] == 3 {
                // escape
                dst.push(0);
                dst.push(0);
                si += 3;
                skipped_bytes_pos.push(dst.len() as i32 - 1);
                continue;
            }
            // next start code (C: goto nsc)
            hit_nsc = true;
            break;
        }
        dst.push(src[si]);
        si += 1;
    }
    if !hit_nsc {
        while si < length {
            dst.push(src[si]);
            si += 1;
        }
    }

    RbspResult {
        size: dst.len(),
        data: dst,
        raw_size: si,
        skipped_bytes_pos,
    }
}

/// `get_bit_length` (`h2645_parse.c`).
fn get_bit_length(nal: &H2645Nal, min_size: usize, skip_trailing_zeros: bool) -> i64 {
    let mut size = nal.size;
    let mut trailing_padding = 0i64;

    while skip_trailing_zeros && size > 0 && nal.data[size - 1] == 0 {
        size -= 1;
    }
    if size == 0 {
        return 0;
    }
    if size <= min_size {
        if nal.size < min_size {
            return i64::from(AVERROR_INVALIDDATA);
        }
        size = min_size;
    } else {
        let v = nal.data[size - 1];
        // remove the stop bit and following trailing zeros, or nothing for
        // damaged bitstreams
        if v != 0 {
            trailing_padding = i64::from(v.trailing_zeros()) + 1;
        }
    }
    if size > i32::MAX as usize / 8 {
        return i64::from(averror(34)); // AVERROR(ERANGE)
    }
    (size * 8) as i64 - trailing_padding
}

/// `ff_h2645_packet_split` for the flags used by this filter
/// (`H2645_FLAG_SMALL_PADDING` only: no NALFF, no ref-owned RBSP).
fn h2645_packet_split(nals: &mut Vec<H2645Nal>, buf: &[u8], codec_id: i32) -> Result<(), i32> {
    let length = buf.len();
    let next_avc = length;
    let mut pos = 0usize;
    nals.clear();

    while length - pos >= 4 {
        let mut skip_trailing_zeros = true;

        // `pos == next_avc` can never hold here: next_avc == length and the
        // loop requires at least 4 remaining bytes (the NALFF branch is dead
        // with nal_length_size == 0 and H2645_FLAG_IS_NALFF unset).
        let buf_index = find_next_start_code(buf, pos, next_avc);
        pos = if buf_index < 0 {
            // bytestream2_skip() with a wrapped negative size: to the end.
            length
        } else {
            (pos + buf_index as usize).min(length)
        };
        if pos >= length {
            if !nals.is_empty() {
                // No more start codes: discarded irrelevant bytes at the end.
                return Ok(());
            }
            // "No start code is found."
            return Err(AVERROR_INVALIDDATA);
        }

        let extract_length = length - pos; // FFMIN(bytes_left, next_avc - tell)

        let rbsp = h2645_extract_rbsp(&buf[pos..pos + extract_length], extract_length, true);
        let raw_start = pos;
        pos += rbsp.raw_size;

        // see commit 3566042a0
        if length - pos >= 4 && rb32(&buf[pos..]) == 0x0000_01E0 {
            skip_trailing_zeros = false;
        }

        let mut nal = H2645Nal {
            data: rbsp.data,
            size: rbsp.size,
            size_bits: 0,
            raw_start,
            raw_size: rbsp.raw_size,
            type_: 0,
            ref_idc: 0,
            temporal_id: 0,
            nuh_layer_id: 0,
            skipped_bytes_pos: rbsp.skipped_bytes_pos,
        };

        nal.size_bits = get_bit_length(
            &nal,
            1 + usize::from(codec_id == AV_CODEC_ID_HEVC),
            skip_trailing_zeros,
        );
        if nal.size == 0 || nal.size_bits <= 0 {
            continue;
        }

        let Some(mut gb) = BitReader::new(&nal.data, nal.size_bits) else {
            return Err(AVERROR_INVALIDDATA);
        };

        // Header parsing (h2645_parse.c).  `nal->type` is reset first in C.
        let header = if codec_id == AV_CODEC_ID_VVC {
            vvc_parse_nal_header(&mut gb)
        } else if codec_id == AV_CODEC_ID_LCEVC {
            lcevc_parse_nal_header(&mut gb)
        } else if codec_id == AV_CODEC_ID_HEVC {
            let h = hevc_parse_nal_header(&mut gb);
            if h.as_ref().is_some_and(|h| h.nuh_layer_id == 63) {
                continue;
            }
            h
        } else {
            h264_parse_nal_header(&mut gb)
        };
        let Some(header) = header else {
            continue;
        };
        nal.type_ = header.type_;
        nal.ref_idc = header.ref_idc;
        nal.temporal_id = header.temporal_id;
        nal.nuh_layer_id = header.nuh_layer_id;

        nals.push(nal);
    }

    Ok(())
}

/// NAL header fields written by the `*_parse_nal_header` functions.
#[derive(Clone, Copy, Debug, Default)]
struct NalHeader {
    type_: i32,
    ref_idc: i32,
    temporal_id: i32,
    nuh_layer_id: i32,
}

/// `h264_parse_nal_header` (None on error).
fn h264_parse_nal_header(gb: &mut BitReader<'_>) -> Option<NalHeader> {
    if gb.get_bit() != 0 {
        // forbidden_zero_bit
        return None;
    }
    Some(NalHeader {
        ref_idc: gb.get_bits(2) as i32,
        type_: gb.get_bits(5) as i32,
        ..NalHeader::default()
    })
}

/// `hevc_parse_nal_header`.
fn hevc_parse_nal_header(gb: &mut BitReader<'_>) -> Option<NalHeader> {
    if gb.get_bit() != 0 {
        return None;
    }
    let type_ = gb.get_bits(6) as i32;
    let nuh_layer_id = gb.get_bits(6) as i32;
    let temporal_id = gb.get_bits(3) as i32 - 1;
    if temporal_id < 0 {
        return None;
    }
    Some(NalHeader {
        type_,
        temporal_id,
        nuh_layer_id,
        ..NalHeader::default()
    })
}

/// `vvc_parse_nal_header`.
fn vvc_parse_nal_header(gb: &mut BitReader<'_>) -> Option<NalHeader> {
    if gb.get_bit() != 0 {
        // forbidden_zero_bit
        return None;
    }
    gb.skip_bit(); // nuh_reserved_zero_bit
    let nuh_layer_id = gb.get_bits(6) as i32;
    let type_ = gb.get_bits(5) as i32;
    let temporal_id = gb.get_bits(3) as i32 - 1;
    if temporal_id < 0 {
        return None;
    }
    if type_ >= VVC_IDR_W_RADL && type_ <= VVC_RSV_IRAP_11 && temporal_id != 0 {
        return None;
    }
    Some(NalHeader {
        type_,
        temporal_id,
        nuh_layer_id,
        ..NalHeader::default()
    })
}

/// `lcevc_parse_nal_header`.
fn lcevc_parse_nal_header(gb: &mut BitReader<'_>) -> Option<NalHeader> {
    if gb.get_bit() != 0 {
        // forbidden_zero_bit
        return None;
    }
    if gb.get_bit() != 1 {
        // forbidden_one_bit
        return None;
    }
    Some(NalHeader {
        type_: gb.get_bits(5) as i32,
        ..NalHeader::default()
    })
}

/// `ff_h2645_unit_requires_zero_byte` (`h2645_parse.c`).
fn h2645_unit_requires_zero_byte(codec_id: i32, type_: i32, nal_unit_index: usize) -> bool {
    // Section B.1.2 in H.264, section B.2.2 in H.265, H.266.
    if nal_unit_index == 0 {
        // Assume that this is the first NAL unit in an access unit.
        return true;
    }
    if codec_id == AV_CODEC_ID_H264 {
        return type_ == H264_NAL_SPS || type_ == H264_NAL_PPS;
    }
    if codec_id == AV_CODEC_ID_HEVC {
        return type_ == HEVC_NAL_VPS || type_ == HEVC_NAL_SPS || type_ == HEVC_NAL_PPS;
    }
    if codec_id == AV_CODEC_ID_VVC {
        return type_ >= VVC_OPI_NUT && type_ <= VVC_SUFFIX_APS_NUT;
    }
    false
}

// ---------------------------------------------------------------------------
// LCEVC payload rewriting (process_lcevc_nalu)
// ---------------------------------------------------------------------------

/// `get_mb` (`lcevc_parse.h`): a big-endian base-128 varint of up to 10 bytes.
fn get_mb(gb: &mut BitReader<'_>) -> u64 {
    let mut mb: u64 = 0;
    let mut i = 0;
    loop {
        let byte = gb.get_bits(8) as i32;
        let bits = (byte & 0x7f) as u64;
        let more = byte & 0x80;
        mb = (mb << 7) | bits;
        i += 1;
        if i == 10 || more == 0 {
            break;
        }
    }
    mb
}

/// Output of one `process_lcevc_nalu` pass.
struct LcevcProcessResult {
    /// `*extradata_sizep` (valid when `has_extradata`).
    extradata_size: usize,
    /// `*data_sizep`.
    data_size: usize,
    /// 1 = the NALU contained extradata, 0 = none.
    has_extradata: bool,
}

/// `process_lcevc_nalu`.  `raw_data` is `nal.raw_data[..nal.raw_size]` (the
/// NAL bytes of the input packet, emulation prevention intact).
fn process_lcevc_nalu(
    mut extradata: Option<&mut PutByte>,
    mut data: Option<&mut PutByte>,
    nal: &H2645Nal,
    raw_data: &[u8],
) -> Result<LcevcProcessResult, i32> {
    let mut sc = false;
    let mut gc = false;
    let mut skipped_byte_pos = 0usize;
    let mut extradata_size = 0usize;
    let mut data_size = 0usize;

    if nal.size < 2 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut gbc = GetByte::new(&nal.data[..nal.size]);
    let mut raw_gbc = GetByte::new(raw_data);

    let nalu_header = gbc.get_be16u();
    if let Some(w) = data.as_deref_mut() {
        w.put_be16u(nalu_header);
    }
    data_size += 2;
    raw_gbc.skipu(2);

    while gbc.bytes_left() > 1 {
        let Some(mut gb) = BitReader::new(gbc.buffer(), gbc.bytes_left() * 8) else {
            // C: av_assert1(ret >= 0) after h2645_parse opened a GetBitContext
            // on this data; unreachable for a non-negative byte count.
            return Err(AVERROR_BUG);
        };

        let payload_size_type = gb.get_bits(3) as i32;
        let payload_type = gb.get_bits(5) as i32;
        let mut payload_size = payload_size_type as u64;
        if payload_size_type == 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        if payload_size_type == 7 {
            payload_size = get_mb(&mut gb);
        }

        let header_bytes = i64::from(gb.bits_count() >> 3);
        if payload_size > (i64::from(i32::MAX) - header_bytes) as u64 {
            return Err(AVERROR_INVALIDDATA);
        }

        let block_size = payload_size as i32 + header_bytes as i32;
        let mut raw_block_size = block_size;
        if i64::from(block_size) >= gbc.bytes_left() {
            return Err(AVERROR_INVALIDDATA);
        }

        let block_end = gbc.tell() + i64::from(block_size);
        // Take into account removed emulation 3bytes, as payload_size in the
        // bitstream is not aware of them.
        while skipped_byte_pos < nal.skipped_bytes_pos.len() {
            if i64::from(nal.skipped_bytes_pos[skipped_byte_pos]) >= block_end {
                break;
            }
            raw_block_size += 1;
            skipped_byte_pos += 1;
        }
        if i64::from(raw_block_size) > raw_gbc.bytes_left() {
            return Err(AVERROR_INVALIDDATA);
        }

        match payload_type {
            LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG
            | LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG
            | LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO => {
                if extradata_size == 0 {
                    extradata_size = 2;
                    if let Some(w) = extradata.as_deref_mut() {
                        w.put_be16u(nalu_header);
                    }
                }
                if let Some(w) = extradata.as_deref_mut() {
                    w.put_bufferu(&raw_gbc.buffer()[..raw_block_size as usize]);
                }
                extradata_size += raw_block_size as usize;
                sc |= payload_type == LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG;
                gc |= payload_type == LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG;
            }
            _ => {
                if let Some(w) = data.as_deref_mut() {
                    w.put_bufferu(&raw_gbc.buffer()[..raw_block_size as usize]);
                }
                data_size += raw_block_size as usize;
            }
        }

        gbc.skip(block_size as usize);
        raw_gbc.skip(raw_block_size as usize);
    }

    data_size += 1;
    if let Some(w) = data.as_deref_mut() {
        w.put_byteu(0x80); // rbsp_alignment bits
    }
    if extradata_size > 0 {
        if !sc && !gc {
            return Err(AVERROR_INVALIDDATA);
        }
        extradata_size += 1;
        if let Some(w) = extradata.as_deref_mut() {
            w.put_byteu(0x80); // rbsp_alignment bits
        }
        return Ok(LcevcProcessResult {
            extradata_size,
            data_size,
            has_extradata: true,
        });
    }
    Ok(LcevcProcessResult {
        extradata_size: 0,
        data_size,
        has_extradata: false,
    })
}

// ---------------------------------------------------------------------------
// Per-codec extract functions
// ---------------------------------------------------------------------------

/// What one extract function produced: the NEW_EXTRADATA payload (if any)
/// and, for `remove=1`, the rewritten packet payload (if it changed).
#[derive(Default)]
struct ExtractOut {
    extradata: Option<Vec<u8>>,
    filtered: Option<Vec<u8>>,
}

/// `extract_extradata_av1`.
fn extract_av1(data: &[u8], remove: bool, state: &mut Vec<Av1Obu>) -> Result<ExtractOut, i32> {
    *state = av1_packet_split(data)?;

    let mut extradata_size = 0usize;
    let mut filtered_size = 0usize;
    let mut has_seq = false;

    for obu in state.iter() {
        if obu_is_global(obu, data) {
            extradata_size += obu.raw_size as usize;
            if obu.type_ == AV1_OBU_SEQUENCE_HEADER {
                has_seq = true;
            }
        } else {
            filtered_size += obu.raw_size as usize;
        }
    }

    if extradata_size == 0 || !has_seq {
        return Ok(ExtractOut::default());
    }

    let mut pb_extradata = PutByte::new(extradata_size);
    let mut pb_filtered = remove.then(|| PutByte::new(filtered_size));

    for obu in state.iter() {
        let raw = &data[obu.raw_start..obu.raw_start + obu.raw_size as usize];
        if obu_is_global(obu, data) {
            pb_extradata.put_bufferu(raw);
        } else if let Some(w) = pb_filtered.as_mut() {
            w.put_bufferu(raw);
        }
    }

    Ok(ExtractOut {
        extradata: Some(pb_extradata.into_inner()),
        filtered: pb_filtered.map(PutByte::into_inner),
    })
}

/// `extract_extradata_h2645`.
fn extract_h2645(
    data: &[u8],
    codec_id: i32,
    remove: bool,
    state: &mut Vec<H2645Nal>,
) -> Result<ExtractOut, i32> {
    let extradata_nal_types: &[i32] = match codec_id {
        AV_CODEC_ID_VVC => &[VVC_VPS_NUT, VVC_SPS_NUT, VVC_PPS_NUT],
        AV_CODEC_ID_HEVC => &[HEVC_NAL_VPS, HEVC_NAL_SPS, HEVC_NAL_PPS],
        _ => &[H264_NAL_SPS, H264_NAL_PPS],
    };

    h2645_packet_split(state, data, codec_id)?;

    let mut extradata_size = 0usize;
    let mut filtered_size = 0usize;
    let mut filtered_nb_nals = 0usize;
    let mut has_sps = false;
    let mut has_vps = false;

    for nal in state.iter() {
        if val_in_array(extradata_nal_types, nal.type_) {
            extradata_size += nal.raw_size + 4;
            if codec_id == AV_CODEC_ID_VVC {
                if nal.type_ == VVC_SPS_NUT {
                    has_sps = true;
                }
                if nal.type_ == VVC_VPS_NUT {
                    has_vps = true;
                }
            } else if codec_id == AV_CODEC_ID_HEVC {
                if nal.type_ == HEVC_NAL_SPS {
                    has_sps = true;
                }
                if nal.type_ == HEVC_NAL_VPS {
                    has_vps = true;
                }
            } else if nal.type_ == H264_NAL_SPS {
                has_sps = true;
            }
        } else {
            let zero = h2645_unit_requires_zero_byte(codec_id, nal.type_, filtered_nb_nals);
            filtered_nb_nals += 1;
            filtered_size += nal.raw_size + 3 + usize::from(zero);
        }
    }

    let extract = extradata_size != 0
        && ((codec_id == AV_CODEC_ID_VVC && has_sps)
            || (codec_id == AV_CODEC_ID_HEVC && has_sps && has_vps)
            || (codec_id == AV_CODEC_ID_H264 && has_sps));
    if !extract {
        return Ok(ExtractOut::default());
    }

    let mut pb_extradata = PutByte::new(extradata_size);
    let mut pb_filtered = remove.then(|| PutByte::new(filtered_size));

    filtered_nb_nals = 0;
    for nal in state.iter() {
        let raw = &data[nal.raw_start..nal.raw_start + nal.raw_size];
        if val_in_array(extradata_nal_types, nal.type_) {
            pb_extradata.put_be32u(1); // startcode
            pb_extradata.put_bufferu(raw);
        } else if let Some(w) = pb_filtered.as_mut() {
            if h2645_unit_requires_zero_byte(codec_id, nal.type_, filtered_nb_nals) {
                w.put_byteu(0); // zero_byte
            }
            filtered_nb_nals += 1;
            w.put_be24u(1); // startcode
            w.put_bufferu(raw);
        }
    }

    Ok(ExtractOut {
        extradata: Some(pb_extradata.into_inner()),
        filtered: pb_filtered.map(PutByte::into_inner),
    })
}

/// `extract_extradata_lcevc`.
fn extract_lcevc(data: &[u8], remove: bool, state: &mut Vec<H2645Nal>) -> Result<ExtractOut, i32> {
    let extradata_nal_types = [LCEVC_IDR_NUT, LCEVC_NON_IDR_NUT];

    h2645_packet_split(state, data, AV_CODEC_ID_LCEVC)?;

    let mut extradata_size = 0usize;
    let mut filtered_size = 0usize;

    for nal in state.iter() {
        let raw = &data[nal.raw_start..nal.raw_start + nal.raw_size];
        let start_code_size = 3 + usize::from(filtered_size == 0);
        if val_in_array(&extradata_nal_types, nal.type_) {
            let res = process_lcevc_nalu(None, None, nal, raw)?;
            if res.has_extradata {
                let extra_start_code_size = 3 + usize::from(extradata_size == 0);
                extradata_size += extra_start_code_size + res.extradata_size;
                if extradata_size > i32::MAX as usize - 64 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            filtered_size += start_code_size + res.data_size;
        } else {
            filtered_size += start_code_size + nal.raw_size;
        }
        if filtered_size > i32::MAX as usize - 64 {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    if extradata_size == 0 {
        return Ok(ExtractOut::default());
    }

    let mut pb_filtered = if remove {
        let mut w = PutByte::new(filtered_size);
        // this is the first byte of a four-byte startcode; it is written here
        // so that only three-byte startcodes are needed below
        w.put_byteu(0x00);
        Some(w)
    } else {
        None
    };

    let mut pb_extradata = PutByte::new(extradata_size);
    // The start codes are written before the actual units: it is known when
    // the last unit containing extradata is encountered.
    pb_extradata.put_be32u(0x0000_0001);

    for nal in state.iter() {
        let raw = &data[nal.raw_start..nal.raw_start + nal.raw_size];
        if let Some(w) = pb_filtered.as_mut() {
            w.put_be24u(0x0000_0001);
        }
        if val_in_array(&extradata_nal_types, nal.type_) {
            let res = process_lcevc_nalu(Some(&mut pb_extradata), pb_filtered.as_mut(), nal, raw)?;
            if res.has_extradata && pb_extradata.tell() != extradata_size as i64 {
                // There will be another NALU containing extradata: write the
                // next start code now.
                pb_extradata.put_be24u(0x0000_0001);
            }
        } else if let Some(w) = pb_filtered.as_mut() {
            w.put_bufferu(raw);
        }
    }

    // C: av_assert1(bytestream2_tell_p(&pb_extradata) == extradata_size);
    if pb_extradata.tell() != extradata_size as i64 {
        return Err(AVERROR_BUG);
    }
    if let Some(w) = pb_filtered.as_ref() {
        // C: av_assert1(bytestream2_tell_p(&pb_filtered_data) == filtered_size);
        if w.tell() != filtered_size as i64 {
            return Err(AVERROR_BUG);
        }
    }

    Ok(ExtractOut {
        extradata: Some(pb_extradata.into_inner()),
        filtered: pb_filtered.map(PutByte::into_inner),
    })
}

/// `extract_extradata_vc1`.
fn extract_vc1(data: &[u8], remove: bool) -> ExtractOut {
    let end = data.len();
    let mut ptr = 0usize;
    let mut state = u32::MAX;
    let mut has_extradata = false;
    let mut extradata_size = 0usize;

    while ptr < end {
        ptr = avpriv_find_start_code(data, ptr, end, &mut state);
        if state == VC1_CODE_SEQHDR || state == VC1_CODE_ENTRYPOINT {
            has_extradata = true;
        } else if has_extradata && is_marker(state) {
            // A marker state always ends a 4-byte window, so ptr >= 4; the
            // saturating subtraction only guards the port.
            extradata_size = ptr.saturating_sub(4);
            break;
        }
    }

    if extradata_size == 0 {
        return ExtractOut::default();
    }
    ExtractOut {
        extradata: Some(data[..extradata_size].to_vec()),
        filtered: remove.then(|| data[extradata_size..].to_vec()),
    }
}

/// `extract_extradata_mpeg12`.
fn extract_mpeg12(data: &[u8], remove: bool) -> ExtractOut {
    let mut state = u32::MAX;
    let mut found = false;

    for i in 0..data.len() {
        state = state.wrapping_shl(8) | u32::from(data[i]);
        if state == 0x1B3 {
            found = true;
        } else if found && state != 0x1B5 && state < 0x200 && state >= 0x100 {
            // i >= 7 here (a start code needs 4 bytes after the 0x1B3 one);
            // saturating keeps the port panic-free without changing results.
            let size = i.saturating_sub(3);
            return ExtractOut {
                extradata: Some(data[..size].to_vec()),
                filtered: remove.then(|| data[size..].to_vec()),
            };
        }
    }
    ExtractOut::default()
}

/// `extract_extradata_mpeg4`.
fn extract_mpeg4(data: &[u8], remove: bool) -> ExtractOut {
    let end = data.len();
    let mut ptr = 0usize;
    let mut state = u32::MAX;

    while ptr < end {
        ptr = avpriv_find_start_code(data, ptr, end, &mut state);
        if state == 0x1B3 || state == 0x1B6 {
            if ptr > 4 {
                let size = ptr - 4;
                return ExtractOut {
                    extradata: Some(data[..size].to_vec()),
                    filtered: remove.then(|| data[size..].to_vec()),
                };
            }
            break;
        }
    }
    ExtractOut::default()
}

/// `avpriv_find_start_code` (`libavcodec/utils.c`), ported literally
/// (including the sliding 32-bit state and the `min(p, end) - 4` rewind).
pub(crate) fn avpriv_find_start_code(data: &[u8], mut pos: usize, end: usize, state: &mut u32) -> usize {
    // av_assert0(p <= end); if (p >= end) return end;
    if pos >= end {
        return end;
    }

    for _ in 0..3 {
        let tmp = state.wrapping_shl(8);
        // *state = tmp + *(p++);
        *state = tmp.wrapping_add(u32::from(data[pos]));
        pos += 1;
        if tmp == 0x100 || pos == end {
            return pos;
        }
    }

    while pos < end {
        if data[pos - 1] > 1 {
            pos += 3;
        } else if data[pos - 2] != 0 {
            pos += 2;
        } else if data[pos - 3] != 0 || data[pos - 1] != 1 {
            pos += 1;
        } else {
            pos += 1;
            break;
        }
    }

    // p = FFMIN(p, end) - 4; *state = AV_RB32(p); return p + 4;
    let p = pos.min(end) - 4;
    *state = rb32(&data[p..]);
    p + 4
}

// ---------------------------------------------------------------------------
// Filter
// ---------------------------------------------------------------------------

/// Extract function selected by `extract_extradata_init` (`extract_tab`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExtractKind {
    Av1,
    H2645,
    Lcevc,
    Vc1,
    Mpeg12,
    Mpeg4,
}

/// The `extract_extradata` bitstream filter.
#[derive(Debug, Clone)]
pub struct ExtractExtradataBsf {
    /// `remove` option (0 = keep the parameter sets in the packet).
    remove: i32,
    codec_id: i32,
    kind: Option<ExtractKind>,
    /// `AVBSFContext.par_out.extradata` (a copy of `par_in.extradata`).
    extradata_out: Vec<u8>,

    // Reused per-packet state (C keeps these in the private context).
    av1_pkt: Vec<Av1Obu>,
    h2645_pkt: Vec<H2645Nal>,
}

impl Default for ExtractExtradataBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl ExtractExtradataBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            remove: 0,
            codec_id: 0,
            kind: None,
            extradata_out: Vec::new(),
            av1_pkt: Vec::new(),
            h2645_pkt: Vec::new(),
        }
    }

    /// `remove` option: remove the extracted extradata from the packet.
    #[must_use]
    pub fn remove(mut self, remove: i32) -> Self {
        self.remove = remove;
        self
    }

    /// `AVBSFContext.par_out.extradata` after `init` (for this filter always
    /// a copy of `par_in.extradata`).
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `extract_extradata_init`: select the extract function from the codec.
    fn select_extract(codec_id: i32) -> Option<ExtractKind> {
        // extract_tab order in C; the codec id fully determines the entry.
        match codec_id {
            AV_CODEC_ID_AV1 => Some(ExtractKind::Av1),
            AV_CODEC_ID_AVS2 | AV_CODEC_ID_AVS3 | AV_CODEC_ID_CAVS | AV_CODEC_ID_MPEG4 => {
                Some(ExtractKind::Mpeg4)
            }
            AV_CODEC_ID_H264 | AV_CODEC_ID_HEVC | AV_CODEC_ID_VVC => Some(ExtractKind::H2645),
            AV_CODEC_ID_LCEVC => Some(ExtractKind::Lcevc),
            AV_CODEC_ID_MPEG1VIDEO | AV_CODEC_ID_MPEG2VIDEO => Some(ExtractKind::Mpeg12),
            AV_CODEC_ID_VC1 => Some(ExtractKind::Vc1),
            _ => None,
        }
    }

    /// The C `s->extract(ctx, pkt, &extradata, &extradata_size)` dispatch.
    fn extract(&mut self, data: &[u8]) -> Result<ExtractOut, i32> {
        let remove = self.remove != 0;
        match self.kind {
            Some(ExtractKind::Av1) => extract_av1(data, remove, &mut self.av1_pkt),
            Some(ExtractKind::H2645) => {
                extract_h2645(data, self.codec_id, remove, &mut self.h2645_pkt)
            }
            Some(ExtractKind::Lcevc) => extract_lcevc(data, remove, &mut self.h2645_pkt),
            Some(ExtractKind::Vc1) => Ok(extract_vc1(data, remove)),
            Some(ExtractKind::Mpeg12) => Ok(extract_mpeg12(data, remove)),
            Some(ExtractKind::Mpeg4) => Ok(extract_mpeg4(data, remove)),
            None => Err(AVERROR_BUG),
        }
    }
}

impl BitstreamFilter for ExtractExtradataBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.codec_id = par.codec_id;
        self.kind = ExtractExtradataBsf::select_extract(par.codec_id);
        if self.kind.is_none() {
            // av_bsf_init() rejects codecs missing from `ff_extract_extradata_bsf.
            // codec_ids` with AVERROR(EINVAL) before extract_extradata_init()
            // runs; the private init's AVERROR_BUG branch is therefore dead
            // code in C and is not reproduced here.
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        // AVBSFContext.par_out is a copy of par_in.
        self.extradata_out = par.extradata.clone();
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        // ff_bsf_get_packet_ref + s->extract; on error C unrefs the packet.
        let out = self.extract(packet.data())?;

        let mut pkt = match out.filtered {
            Some(filtered) => crate::packet_with_data(packet, filtered),
            None => packet.clone(),
        };
        if let Some(extradata) = out.extradata {
            // av_packet_add_side_data(pkt, AV_PKT_DATA_NEW_EXTRADATA, ...)
            // appends a new side data entry (no deduplication).
            pkt.side_data
                .push((crate::AV_PKT_DATA_NEW_EXTRADATA, extradata));
        }
        Ok(Some(pkt))
    }

    fn name(&self) -> &'static str {
        "extract_extradata"
    }
}

// ---------------------------------------------------------------------------
// Unit tests (hand-computed C vectors; the oracle fixtures live in
// tests/oracle_bsf6.rs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn par(codec_id: i32) -> AVCodecParameters {
        AVCodecParameters::new(0, codec_id)
    }

    fn run(codec_id: i32, remove: i32, packets: &[&[u8]]) -> Vec<AVPacket> {
        let mut bsf = ExtractExtradataBsf::new().remove(remove);
        bsf.init(&par(codec_id)).expect("init");
        packets
            .iter()
            .map(|p| {
                bsf.filter(&AVPacket::new(p))
                    .expect("filter")
                    .expect("packet")
            })
            .collect()
    }

    #[test]
    fn init_accepts_registered_codecs_only() {
        for id in [
            AV_CODEC_ID_AV1,
            AV_CODEC_ID_AVS2,
            AV_CODEC_ID_AVS3,
            AV_CODEC_ID_CAVS,
            AV_CODEC_ID_H264,
            AV_CODEC_ID_HEVC,
            AV_CODEC_ID_LCEVC,
            AV_CODEC_ID_MPEG1VIDEO,
            AV_CODEC_ID_MPEG2VIDEO,
            AV_CODEC_ID_MPEG4,
            AV_CODEC_ID_VC1,
            AV_CODEC_ID_VVC,
        ] {
            let mut bsf = ExtractExtradataBsf::new();
            assert_eq!(bsf.init(&par(id)), Ok(()), "codec {id}");
        }
        // VP9 and MJPEG are not in the C codec_ids list: av_bsf_init()
        // returns AVERROR(EINVAL).
        for id in [
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP9,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_MJPEG,
        ] {
            let mut bsf = ExtractExtradataBsf::new();
            assert_eq!(bsf.init(&par(id)), Err(averror(22)), "codec {id}");
        }
    }

    #[test]
    fn par_out_extradata_is_par_in_copy() {
        let mut p = par(AV_CODEC_ID_H264);
        p.extradata = vec![0, 0, 0, 1, 0x67];
        let mut bsf = ExtractExtradataBsf::new();
        bsf.init(&p).unwrap();
        assert_eq!(bsf.extradata_out(), &[0, 0, 0, 1, 0x67]);
    }

    #[test]
    fn empty_packet_passes_through() {
        let out = run(AV_CODEC_ID_H264, 0, &[&[]]);
        assert_eq!(out.len(), 1);
        assert!(out[0].data().is_empty());
        assert!(out[0].side_data.is_empty());
    }

    /// Annex B NAL: 4-byte start code + payload.
    fn annexb(nals: &[&[u8]]) -> Vec<u8> {
        let mut v = Vec::new();
        for n in nals {
            v.extend_from_slice(&[0, 0, 0, 1]);
            v.extend_from_slice(n);
        }
        v
    }

    #[test]
    fn h264_all_extradata_packet() {
        // SPS + PPS only: extradata = both NALs with 4-byte start codes,
        // filtered packet empty.
        let sps: &[u8] = &[0x67, 0x64, 0x00, 0x1f];
        let pps: &[u8] = &[0x68, 0xEB, 0xE3, 0xCB, 0x22, 0xC0];
        let pkt = annexb(&[sps, pps]);
        let out = run(AV_CODEC_ID_H264, 1, &[&pkt]);
        assert_eq!(out[0].data(), &[] as &[u8]);
        assert_eq!(out[0].side_data.len(), 1);
        assert_eq!(out[0].side_data[0].0, crate::AV_PKT_DATA_NEW_EXTRADATA);
        let mut expected = Vec::new();
        expected.extend_from_slice(&[0, 0, 0, 1]);
        expected.extend_from_slice(sps);
        // The 2-byte-step start-code scan stops on the first zero of the
        // next start code, so one trailing zero belongs to the raw NAL.
        expected.push(0);
        expected.extend_from_slice(&[0, 0, 0, 1]);
        expected.extend_from_slice(pps);
        assert_eq!(out[0].side_data[0].1, expected);
    }

    #[test]
    fn h264_remove_keeps_other_nals_with_zero_byte_rule() {
        // SPS, PPS, SEI, slice: the filtered stream starts with the SEI at
        // index 0 (4-byte start code), then the slice with a 3-byte code.
        let sps: &[u8] = &[0x67, 0x64, 0x00, 0x1f];
        let pps: &[u8] = &[0x68, 0xEB, 0xE3, 0xCB, 0x22, 0xC0];
        let sei: &[u8] = &[0x06, 0x05, 0x01, 0x80];
        let slice: &[u8] = &[0x65, 0x88, 0x84, 0x00];
        let pkt = annexb(&[sps, pps, sei, slice]);
        let out = run(AV_CODEC_ID_H264, 1, &[&pkt]);
        let mut expected = Vec::new();
        expected.extend_from_slice(&[0, 0, 0, 1]); // first filtered NAL: zero byte
        expected.extend_from_slice(sei);
        expected.push(0); // raw NAL keeps one trailing zero
        expected.extend_from_slice(&[0, 0, 1]); // second: 3-byte start code
        expected.extend_from_slice(slice);
        assert_eq!(out[0].data(), expected.as_slice());
        assert_eq!(out[0].side_data.len(), 1);
    }

    #[test]
    fn h264_pps_without_sps_is_not_extracted() {
        let pps: &[u8] = &[0x68, 0xEB, 0xE3, 0xCB, 0x22, 0xC0];
        let pkt = annexb(&[pps]);
        let out = run(AV_CODEC_ID_H264, 1, &[&pkt]);
        assert_eq!(out[0].data(), pkt.as_slice());
        assert!(out[0].side_data.is_empty());
    }

    #[test]
    fn hevc_requires_sps_and_vps() {
        // VPS+SPS+PPS -> extracted; SPS+PPS (no VPS) -> not extracted.
        let vps: &[u8] = &[0x40, 0x01, 0x0C, 0x01];
        let sps: &[u8] = &[0x42, 0x01, 0x01, 0x01];
        let pps: &[u8] = &[0x44, 0x01, 0xC0, 0x73];
        let full = annexb(&[vps, sps, pps]);
        let out = run(AV_CODEC_ID_HEVC, 0, &[&full]);
        assert_eq!(out[0].side_data.len(), 1);
        let mut expected = Vec::new();
        for nal in [vps, sps] {
            expected.extend_from_slice(&[0, 0, 0, 1]);
            expected.extend_from_slice(nal);
            expected.push(0); // one trailing zero of the next start code
        }
        expected.extend_from_slice(&[0, 0, 0, 1]);
        expected.extend_from_slice(pps);
        assert_eq!(out[0].side_data[0].1, expected);

        let no_vps = annexb(&[sps, pps]);
        let out = run(AV_CODEC_ID_HEVC, 0, &[&no_vps]);
        assert!(out[0].side_data.is_empty());
    }

    #[test]
    fn vvc_extradata_keeps_vps_sps_pps() {
        // VVC 2-byte NAL headers: forbidden(1)=0, reserved(1)=0,
        // nuh_layer_id(6)=0, nal_unit_type(5), temporal_id_plus1(3)=1.
        // byte0 = 0; byte1 = type << 3 | 1.
        let vps: &[u8] = &[0x00, 14 << 3 | 1, 0xAA]; // type 14
        let sps: &[u8] = &[0x00, 15 << 3 | 1, 0xBB]; // type 15
        let pps: &[u8] = &[0x00, 16 << 3 | 1, 0xCC]; // type 16
        let pkt = annexb(&[vps, sps, pps]);
        let out = run(AV_CODEC_ID_VVC, 0, &[&pkt]);
        // All three are extradata NAL types; the 2-byte-step scan leaves one
        // trailing zero on every NAL followed by a start code.
        let mut expected = Vec::new();
        for nal in [vps, sps] {
            expected.extend_from_slice(&[0, 0, 0, 1]);
            expected.extend_from_slice(nal);
            expected.push(0);
        }
        expected.extend_from_slice(&[0, 0, 0, 1]);
        expected.extend_from_slice(pps);
        assert_eq!(out[0].side_data.len(), 1);
        assert_eq!(out[0].side_data[0].1, expected);
    }

    #[test]
    fn mpeg12_extracts_sequence_header() {
        // sequence header 00 00 01 B3 + payload, then picture 00 00 01 00.
        let pkt = [
            0x00, 0x00, 0x01, 0xB3, 0x2D, 0x01, 0xE0, 0x00, 0x00, 0x01, 0x00, 0x55,
        ];
        let out = run(AV_CODEC_ID_MPEG2VIDEO, 1, &[&pkt]);
        assert_eq!(out[0].side_data.len(), 1);
        assert_eq!(out[0].side_data[0].1, pkt[..7]);
        assert_eq!(out[0].data(), &pkt[7..]);

        // Extension (0x1B5) between the sequence header and the picture is
        // skipped by the state machine.
        let pkt = [
            0x00, 0x00, 0x01, 0xB3, 0x11, 0x00, 0x00, 0x01, 0xB5, 0x22, 0x00, 0x00, 0x01, 0x00,
            0x33,
        ];
        let out = run(AV_CODEC_ID_MPEG1VIDEO, 0, &[&pkt]);
        assert_eq!(out[0].side_data[0].1, pkt[..10]);
    }

    #[test]
    fn mpeg4_extracts_vos_and_vop_headers() {
        // VOS 00 00 01 B0, then VOP 00 00 01 B6.
        let pkt = [0x00, 0x00, 0x01, 0xB0, 0xF5, 0x00, 0x00, 0x01, 0xB6, 0x11];
        let out = run(AV_CODEC_ID_MPEG4, 1, &[&pkt]);
        assert_eq!(out[0].side_data[0].1, pkt[..5]);
        assert_eq!(out[0].data(), &pkt[5..]);

        // A second start code at the very end: ptr == 8 > 4, so the four
        // leading bytes become extradata even though no payload followed.
        let pkt = [0x00, 0x00, 0x01, 0xB0, 0x00, 0x00, 0x01, 0xB6];
        let out = run(AV_CODEC_ID_MPEG4, 1, &[&pkt]);
        assert_eq!(out[0].side_data[0].1, pkt[..4]);
        assert_eq!(out[0].data(), &pkt[4..]);

        // A start code at position 0 and no other: ptr == 4, not > 4, and
        // the loop breaks -> no extradata.
        let pkt = [0x00, 0x00, 0x01, 0xB0, 0x11];
        let out = run(AV_CODEC_ID_MPEG4, 1, &[&pkt]);
        assert!(out[0].side_data.is_empty());
        assert_eq!(out[0].data(), pkt.as_slice());

        // AVS2/AVS3/CAVS share the same extractor.
        for id in [AV_CODEC_ID_AVS2, AV_CODEC_ID_AVS3, AV_CODEC_ID_CAVS] {
            let pkt = [0x00, 0x00, 0x01, 0xB0, 0xF5, 0x00, 0x00, 0x01, 0xB6, 0x11];
            let out = run(id, 0, &[&pkt]);
            assert_eq!(out[0].side_data[0].1, pkt[..5], "codec {id}");
        }
    }

    #[test]
    fn vc1_extracts_until_next_marker() {
        // SEQHDR (00 00 01 0F) then ENTRYPOINT (00 00 01 0E) then FRAME
        // (00 00 01 0D).
        let pkt = [
            0x00, 0x00, 0x01, 0x0F, 0xAA, 0xBB, 0x00, 0x00, 0x01, 0x0E, 0xCC, 0x00, 0x00, 0x01,
            0x0D, 0xDD,
        ];
        let out = run(AV_CODEC_ID_VC1, 1, &[&pkt]);
        assert_eq!(out[0].side_data.len(), 1);
        // avpriv_find_start_code rewinds to the marker start: 15 - 4 = 11.
        assert_eq!(out[0].side_data[0].1, pkt[..11]);
        assert_eq!(out[0].data(), &pkt[11..]);

        // No sequence header -> no extradata.
        let pkt = [0x00, 0x00, 0x01, 0x0D, 0xDD];
        let out = run(AV_CODEC_ID_VC1, 1, &[&pkt]);
        assert!(out[0].side_data.is_empty());
    }

    #[test]
    fn av1_sequence_header_and_metadata() {
        // OBU with has_size flag: header 0b0_0001_0_1_0 = 0x0A (type 1),
        // leb128 size 3, payload 0xAA 0xBB 0xCC.
        let seq = [0x0A, 0x03, 0xAA, 0xBB, 0xCC];
        let out = run(AV_CODEC_ID_AV1, 1, &[&seq]);
        assert_eq!(out[0].data(), &[] as &[u8]);
        assert_eq!(out[0].side_data.len(), 1);
        assert_eq!(out[0].side_data[0].1, seq);

        // Metadata OBU (type 5) with metadata_type 1 (HDR_CLL) is global,
        // but only extracted when the same packet has a sequence header.
        // header 0b0_0101_0_1_0 = 0x2A; payload = leb(1) + 4 bytes.
        let md = [0x2A, 0x05, 0x01, 0x00, 0x64, 0x00, 0x08];
        let out = run(AV_CODEC_ID_AV1, 0, &[&md]);
        assert!(out[0].side_data.is_empty(), "no sequence header");
        let both = [seq.as_slice(), md.as_slice()].concat();
        let out = run(AV_CODEC_ID_AV1, 0, &[&both]);
        assert_eq!(out[0].side_data.len(), 1);
        assert_eq!(out[0].side_data[0].1, both);

        // Metadata type 3 (scalability) is not global: only the sequence
        // header is extracted, and (remove=1) the metadata stays.
        let md3 = [0x2A, 0x02, 0x03, 0x00];
        let both = [seq.as_slice(), md3.as_slice()].concat();
        let out = run(AV_CODEC_ID_AV1, 1, &[&both]);
        assert_eq!(out[0].side_data[0].1, seq);
        assert_eq!(out[0].data(), md3);

        // Temporal delimiter (type 2, size 0) is kept in the filtered data.
        let td = [0x12, 0x00];
        let all = [seq.as_slice(), td.as_slice(), md.as_slice()].concat();
        let out = run(AV_CODEC_ID_AV1, 1, &[&all]);
        assert_eq!(out[0].side_data.len(), 1);
        assert_eq!(
            out[0].side_data[0].1,
            [seq.as_slice(), md.as_slice()].concat()
        );
        assert_eq!(out[0].data(), td);
    }

    #[test]
    fn av1_invalid_obu_is_skipped() {
        // A frame OBU (type 6) with size 0 is invalid (size_bits 0) and is
        // skipped; the sequence header still produces extradata.
        let data = [
            0x32, 0x00, // frame, size 0 -> skipped
            0x0A, 0x03, 0xAA, 0xBB, 0xCC,
        ];
        let out = run(AV_CODEC_ID_AV1, 0, &[&data]);
        assert_eq!(out[0].side_data.len(), 1);
        assert_eq!(out[0].side_data[0].1, data[2..]);
    }

    #[test]
    fn h264_emulation_prevention_is_kept_in_extradata() {
        // SPS raw data containing an emulation prevention byte: the raw NAL
        // (escaped) is copied to extradata, not the unescaped RBSP.
        let sps: &[u8] = &[0x67, 0x00, 0x00, 0x03, 0x01, 0xAA];
        let pkt = annexb(&[sps]);
        let out = run(AV_CODEC_ID_H264, 0, &[&pkt]);
        let mut expected = vec![0, 0, 0, 1];
        expected.extend_from_slice(sps);
        assert_eq!(out[0].side_data[0].1, expected);
    }

    #[test]
    fn h264_extract_remove_padding_zeros() {
        // A NAL followed by zero padding: raw_size stops at the next start
        // code; trailing zeroes before it are part of the previous raw NAL.
        let sps: &[u8] = &[0x67, 0x64, 0x00];
        let mut pkt = Vec::new();
        pkt.extend_from_slice(&[0, 0, 0, 1]);
        pkt.extend_from_slice(sps);
        pkt.extend_from_slice(&[0, 0, 0, 1, 0x65, 0x88]);
        let out = run(AV_CODEC_ID_H264, 1, &[&pkt]);
        // extradata holds the SPS raw bytes including the trailing zero
        let mut expected = vec![0, 0, 0, 1];
        expected.extend_from_slice(sps);
        expected.push(0);
        assert_eq!(out[0].side_data[0].1, expected);
        assert_eq!(out[0].data(), &[0, 0, 0, 1, 0x65, 0x88]);
    }

    /// Split one Annex B LCEVC NAL and return the packet plus the NALs.
    fn lcevc_split(nal: &[u8]) -> (Vec<u8>, Vec<H2645Nal>) {
        let pkt = annexb(&[nal]);
        let mut nals = Vec::new();
        h2645_packet_split(&mut nals, &pkt, AV_CODEC_ID_LCEVC).unwrap();
        (pkt, nals)
    }

    fn lcevc_raw<'a>(pkt: &'a [u8], nal: &H2645Nal) -> &'a [u8] {
        &pkt[nal.raw_start..nal.raw_start + nal.raw_size]
    }

    #[test]
    fn lcevc_process_splits_config_payloads() {
        // LCEVC NAL header: forbidden=0, forbidden_one=1, type=29 (IDR):
        // 0b0_1_11101_0 = 0x7A, then 0x00.
        // First block: size_type=1, type=0 (sequence config), 1 payload byte
        // -> block size 2.  Second block: size_type=0, type=3 (encoded data)
        // -> block size 1.
        let nal_bytes = [
            0x7A,
            0x00, // nalu header
            0b001_00000,
            0xAB,        // sequence config block (2 bytes)
            0b000_00011, // encoded data block (1 byte, no payload)
            0xF0,        // keeps the previous block inside the `> 1` loop
        ];
        let (pkt, nals) = lcevc_split(&nal_bytes);
        assert_eq!(nals.len(), 1);
        let raw = lcevc_raw(&pkt, &nals[0]);
        let res = process_lcevc_nalu(None, None, &nals[0], raw).unwrap();
        assert!(res.has_extradata);
        // extradata = 2-byte header + sequence config block + 0x80
        assert_eq!(res.extradata_size, 2 + 2 + 1);
        // data = 2-byte header + encoded data block + 0x80
        assert_eq!(res.data_size, 2 + 1 + 1);

        let mut extra = PutByte::new(64);
        let mut data = PutByte::new(64);
        let res = process_lcevc_nalu(Some(&mut extra), Some(&mut data), &nals[0], raw).unwrap();
        assert!(res.has_extradata);
        assert_eq!(extra.into_inner(), [0x7A, 0x00, 0b001_00000, 0xAB, 0x80]);
        assert_eq!(data.into_inner(), [0x7A, 0x00, 0b000_00011, 0x80]);
    }

    #[test]
    fn h264_length_prefixed_packet_is_rejected() {
        // The C filter always calls ff_h2645_packet_split with
        // is_nalff = 0 (no H2645_FLAG_IS_NALFF): an MP4-style length
        // prefixed packet has no start code -> AVERROR_INVALIDDATA.
        let pkt = [0x00, 0x00, 0x00, 0x05, 0x67, 0x64, 0x00, 0x1f, 0x01];
        let mut bsf = ExtractExtradataBsf::new();
        bsf.init(&par(AV_CODEC_ID_H264)).unwrap();
        assert_eq!(
            bsf.filter(&AVPacket::new(&pkt)).err(),
            Some(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn h264_sps_without_pps_is_extracted() {
        // The C condition only requires has_sps.
        let sps: &[u8] = &[0x67, 0x64, 0x00, 0x1f];
        let pkt = annexb(&[sps]);
        let out = run(AV_CODEC_ID_H264, 1, &[&pkt]);
        assert_eq!(out[0].side_data.len(), 1);
        assert_eq!(out[0].data(), &[] as &[u8]);
    }

    #[test]
    fn h264_000001e0_disables_trailing_zero_strip() {
        // After the first NAL the next four bytes are 00 00 01 E0 (commit
        // 3566042a0), so get_bit_length() must not strip the trailing zero:
        // 3 bytes * 8 = 24 bits instead of 16 - (ctz(0x64) + 1) = 13.
        let mut pkt = Vec::new();
        pkt.extend_from_slice(&[0, 0, 1]);
        pkt.extend_from_slice(&[0x67, 0x64, 0x00]);
        pkt.extend_from_slice(&[0x00, 0x00, 0x01, 0xE0]);
        pkt.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x65]);
        let mut nals = Vec::new();
        h2645_packet_split(&mut nals, &pkt, AV_CODEC_ID_H264).unwrap();
        assert_eq!(nals[0].size_bits, 24);
    }

    #[test]
    fn find_start_code_semantics() {
        // Two 3-byte start codes: the state is the 4-byte window ending at
        // the returned position (start code + code byte).
        let data = [0x00, 0x00, 0x01, 0x67, 0x00, 0x00, 0x01, 0xB3];
        let mut state = u32::MAX;
        let pos = avpriv_find_start_code(&data, 0, data.len(), &mut state);
        assert_eq!(pos, 4);
        assert_eq!(state, 0x167);
        let pos = avpriv_find_start_code(&data, pos, data.len(), &mut state);
        assert_eq!(pos, 8);
        assert_eq!(state, 0x1B3);

        // Shorter than the three-byte prologue: returns end.
        let data = [0x00, 0x00];
        let mut state = u32::MAX;
        assert_eq!(avpriv_find_start_code(&data, 0, data.len(), &mut state), 2);
    }

    #[test]
    fn mpeg12_needs_sequence_header() {
        // No 0x1B3: nothing is extracted even though a picture start code
        // follows.
        let pkt = [0x00, 0x00, 0x01, 0x00, 0x11, 0x22];
        let out = run(AV_CODEC_ID_MPEG2VIDEO, 1, &[&pkt]);
        assert!(out[0].side_data.is_empty());
        assert_eq!(out[0].data(), pkt.as_slice());
    }

    #[test]
    fn av1_obu_extension_and_size_flags() {
        // Extension flag set: header 0_0001_1_1_0 = 0x0E, extension byte,
        // leb size 3, payload.
        let obu = [0x0E, 0x00, 0x03, 0xAA, 0xBB, 0xCC];
        let out = run(AV_CODEC_ID_AV1, 1, &[&obu]);
        assert_eq!(out[0].side_data[0].1, obu);
        assert_eq!(out[0].data(), &[] as &[u8]);

        // No size field: obu_size = buf_size - 1 - extension_flag.
        let obu = [0x08, 0xAA, 0xBB];
        let out = run(AV_CODEC_ID_AV1, 0, &[&obu]);
        assert_eq!(out[0].side_data[0].1, obu);
    }

    #[test]
    fn av1_errors_propagate() {
        // obu_forbidden_bit set.
        let out = {
            let mut bsf = ExtractExtradataBsf::new();
            bsf.init(&par(AV_CODEC_ID_AV1)).unwrap();
            bsf.filter(&AVPacket::new(&[0x80]))
        };
        assert_eq!(out.err(), Some(AVERROR_INVALIDDATA));

        // Declared OBU size larger than the packet.
        let mut bsf = ExtractExtradataBsf::new();
        bsf.init(&par(AV_CODEC_ID_AV1)).unwrap();
        assert_eq!(
            bsf.filter(&AVPacket::new(&[0x0A, 0x05, 0xAA])).err(),
            Some(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn h264_without_start_code_is_invalid() {
        let mut bsf = ExtractExtradataBsf::new();
        bsf.init(&par(AV_CODEC_ID_H264)).unwrap();
        assert_eq!(
            bsf.filter(&AVPacket::new(&[1, 2, 3, 4])).err(),
            Some(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn av1_metadata_type_reads_past_payload_with_zero_fill() {
        // Metadata OBU sized 1 with payload [0x80] (leb continuation set):
        // get_leb reads a second byte past the payload end; the virtual
        // padding yields 0, so the type is 0 and the OBU is not global.
        let data = [0x2A, 0x01, 0x80];
        let out = run(AV_CODEC_ID_AV1, 0, &[&data]);
        assert!(out[0].side_data.is_empty());
    }

    #[test]
    fn lcevc_extract_end_to_end() {
        // NON_IDR NAL (type 28, header 0b01_11100_0 = 0x78) carrying a
        // sequence-config block (2 bytes) and an encoded-data block (2
        // bytes), followed by a regular NAL (type 1, 0x42 0x00) that is kept.
        // NOTE: the unescaped NAL data includes the first zero of the next
        // start code, so the last payload block must reach the end of the
        // data (the C parser would otherwise read a bogus block).
        let nal1: &[u8] = &[0x78, 0x00, 0b001_00000, 0xAB, 0b001_00011, 0xCD];
        let nal2: &[u8] = &[0x42, 0x00, 0xCC];
        let pkt = annexb(&[nal1, nal2]);
        let out = run(AV_CODEC_ID_LCEVC, 1, &[&pkt]);

        // Extradata: one 4-byte start code, the NAL header, the sequence
        // config block and the rbsp alignment byte.
        assert_eq!(
            out[0].side_data,
            vec![(
                crate::AV_PKT_DATA_NEW_EXTRADATA,
                vec![0, 0, 0, 1, 0x78, 0x00, 0b001_00000, 0xAB, 0x80]
            )]
        );
        // Filtered: 4-byte start code for the first NAL, the rewritten NAL
        // (header + encoded data + alignment), then the untouched NAL.
        let mut expected = vec![0, 0, 0, 1, 0x78, 0x00, 0b001_00011, 0xCD, 0x80];
        expected.extend_from_slice(&[0, 0, 1]);
        expected.extend_from_slice(nal2);
        assert_eq!(out[0].data(), expected.as_slice());

        // Without any config payload nothing is extracted and the packet is
        // passed through untouched (the trailing byte keeps the last block
        // inside the `bytes_left > 1` loop, like the C parser requires).
        let pkt = annexb(&[&[0x78, 0x00, 0b001_00011, 0xCD, 0xEE]]);
        let out = run(AV_CODEC_ID_LCEVC, 1, &[&pkt]);
        assert!(out[0].side_data.is_empty());
        assert_eq!(out[0].data(), pkt.as_slice());
    }

    #[test]
    fn lcevc_nal_without_sc_or_gc_is_invalid() {
        // Only an encoded-data block -> no extradata (returns 0).
        let nal_bytes = [0x7A, 0x00, 0b000_00011];
        let (pkt, nals) = lcevc_split(&nal_bytes);
        let raw = lcevc_raw(&pkt, &nals[0]);
        let res = process_lcevc_nalu(None, None, &nals[0], raw).unwrap();
        assert!(!res.has_extradata);

        // Additional-info block without sequence/global config -> after the
        // first pass the second pass rejects it (sc == gc == 0).
        let nal_bytes = [0x7A, 0x00, 0b001_00101, 0xEE, 0xFF];
        let (pkt, nals) = lcevc_split(&nal_bytes);
        let raw = lcevc_raw(&pkt, &nals[0]);
        assert_eq!(
            process_lcevc_nalu(None, None, &nals[0], raw).err(),
            Some(AVERROR_INVALIDDATA)
        );
    }
}
