//! TIFF still-image decoder - port of the decode path of
//! `libavcodec/tiff.c` (`decode_frame`, `init_image`, `tiff_decode_tag`,
//! `tiff_unpack_strip`) plus the shared IFD helpers of
//! `libavcodec/tiff_common.c` (`ff_tdecode_header`, `ff_tread_tag`,
//! `ff_tget*`). Classic TIFF only: upstream's `ff_tdecode_header` accepts
//! exactly `II*\0` / `MM\0*` (BigTIFF magic 43 is rejected), and so do we.
//! The [`TiffEncoder`] at the bottom is the port of `libavcodec/tiffenc.c`
//! (see the section comment for the supported formats and compressions).
//!
//! ## Supported
//! * Photometric: MINISBLACK (incl. WHITE_IS_ZERO inversion),
//!   MINISWHITE, RGB, PALETTE, YCbCr (1x1/2x1/4x1/1x2/2x2/4x4), SEPARATED
//!   (CMYK -> RGB0/RGBA conversion, and the 16-bit `RGBA64BE` path),
//!   CFA (Bayer pixel formats) and LINEAR_RAW.
//! * Bit depths: 1/2/4/8-bit unpacking (mono, paletted), 10/12/14-bit
//!   packed Bayer, 16-bit, 24/32/40/48/64-bit and 96/128-bit float RGB.
//! * Compression: none, PackBits, LZW (TIFF flavour), Deflate /
//!   Adobe-Deflate (via [`rustmpeg_bitstream::inflate::inflate_zlib`]).
//! * Predictors: horizontal (2) for 8-bit and 16-bit LE/BE pixel formats,
//!   floating-point predictor (3) for the RGB float formats.
//! * Strips (including multiple strips per image and planar
//!   `PlanarConfiguration == 2`), YCbCr subsampling, palette expansion,
//!   `FillOrder == 2` bit reversal, sample aspect ratio from X/Y
//!   resolution tags, thumbnail `SubIFD` selection when the first IFD is a
//!   reduced-resolution image (upstream's `subimage`/`thumbnail` options
//!   are not exposed; the default selection rule is mirrored).
//!
//! ## Unsupported (returns `AVERROR_PATCHWELCOME` / `AVERROR_INVALIDDATA`)
//! * DNG and CinemaDNG images (`DNGVersion`, camera matrices, JPEG-compressed
//!   DNG tiles, `dng_blit` colour processing) - rejected once the IFD marks
//!   itself as DNG.
//! * CCITT fax compression (G3/G4/RLE) - upstream decodes it with
//!   `ff_ccitt_unpack` from `faxcompr.c`.
//! * Old-style / new-style JPEG compressed strips, and DNG JPEG tiles -
//!   upstream only decodes the DNG tile flavour through the MJPEG decoder.
//! * LZMA compression.
//! * Tiled images (upstream only decodes tiles for DNG; for a plain tiled
//!   TIFF its strip loop would spin forever with `rps == 0`, so we return an
//!   error instead of hanging).
//! * Metadata-only tags: EXIF IFD side data, ICC profile side data, GeoTIFF
//!   key dictionaries, artist/date/software/... dictionary entries, and
//!   `AVFrame.color_trc` (the `AVFrame` of `rustmpeg-util` has no metadata or
//!   colour fields). These never affect decoded pixels.
//!
//! Deviation from C where memory safety requires it: expansions into a row
//! buffer never write past the end of the row (C relies on the linesize
//! padding), and the LZW stack is bounds-checked (C can overflow its
//! 4096-byte stack on malformed streams). Both are byte-identical for valid
//! input.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder, Encoder};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::*;
use std::collections::VecDeque;

use crate::faxcompr;

// ---------------------------------------------------------------------------
// Pixel formats referenced by tiff.c whose constants are not declared in
// `rustmpeg-util`'s pixfmt module (values are the upstream AVPixelFormat
// enum integers, little-endian host assumed for the native aliases).
// ---------------------------------------------------------------------------
const AV_PIX_FMT_RGB0: i32 = 119;
const AV_PIX_FMT_RGBA64LE: i32 = 105;
const AV_PIX_FMT_GBRP16BE: i32 = 76;
const AV_PIX_FMT_GBRAP16BE: i32 = 112;
const AV_PIX_FMT_GRAY12: i32 = 166; // AV_PIX_FMT_GRAY12LE on LE hosts
const AV_PIX_FMT_RGBF32LE: i32 = 218;
const AV_PIX_FMT_RGBF32BE: i32 = 217;
const AV_PIX_FMT_RGBAF32LE: i32 = 220;
const AV_PIX_FMT_RGBAF32BE: i32 = 219;
const AV_PIX_FMT_GBRPF32LE: i32 = 175;
const AV_PIX_FMT_GBRPF32BE: i32 = 174;
const AV_PIX_FMT_GBRAPF32LE: i32 = 177;
const AV_PIX_FMT_GBRAPF32BE: i32 = 176;
const AV_PIX_FMT_BAYER_BGGR8: i32 = 139;
const AV_PIX_FMT_BAYER_RGGB8: i32 = 140;
const AV_PIX_FMT_BAYER_GBRG8: i32 = 141;
const AV_PIX_FMT_BAYER_GRBG8: i32 = 142;
const AV_PIX_FMT_BAYER_BGGR16LE: i32 = 143;
const AV_PIX_FMT_BAYER_BGGR16BE: i32 = 144;
const AV_PIX_FMT_BAYER_RGGB16LE: i32 = 145;
const AV_PIX_FMT_BAYER_RGGB16BE: i32 = 146;
const AV_PIX_FMT_BAYER_GBRG16LE: i32 = 147;
const AV_PIX_FMT_BAYER_GBRG16BE: i32 = 148;
const AV_PIX_FMT_BAYER_GRBG16LE: i32 = 149;
const AV_PIX_FMT_BAYER_GRBG16BE: i32 = 150;

// ---------------------------------------------------------------------------
// Tags (libavcodec/tiff.h, abridged list kept by upstream)
// ---------------------------------------------------------------------------
const TIFF_SUBFILE: u32 = 0xfe;
const TIFF_WIDTH: u32 = 0x100;
const TIFF_HEIGHT: u32 = 0x101;
const TIFF_BPP: u32 = 0x102;
const TIFF_COMPR: u32 = 0x103;
const TIFF_PHOTOMETRIC: u32 = 0x106;
const TIFF_FILL_ORDER: u32 = 0x10A;
const TIFF_DOCUMENT_NAME: u32 = 0x10D;
const TIFF_IMAGE_DESCRIPTION: u32 = 0x10E;
const TIFF_MAKE: u32 = 0x10F;
const TIFF_MODEL: u32 = 0x110;
const TIFF_STRIP_OFFS: u32 = 0x111;
const TIFF_SAMPLES_PER_PIXEL: u32 = 0x115;
const TIFF_ROWSPERSTRIP: u32 = 0x116;
const TIFF_STRIP_SIZE: u32 = 0x117;
const TIFF_XRES: u32 = 0x11A;
const TIFF_YRES: u32 = 0x11B;
const TIFF_PLANAR: u32 = 0x11C;
const TIFF_PAGE_NAME: u32 = 0x11D;
const TIFF_GRAY_RESPONSE_CURVE: u32 = 0x123;
const TIFF_T4OPTIONS: u32 = 0x124;
const TIFF_T6OPTIONS: u32 = 0x125;
const TIFF_PAGE_NUMBER: u32 = 0x129;
const TIFF_SOFTWARE_NAME: u32 = 0x131;
const TIFF_DATE: u32 = 0x132;
const TIFF_ARTIST: u32 = 0x13B;
const TIFF_HOST_COMPUTER: u32 = 0x13C;
const TIFF_PREDICTOR: u32 = 0x13D;
const TIFF_PAL: u32 = 0x140;
const TIFF_TILE_WIDTH: u32 = 0x142;
const TIFF_TILE_LENGTH: u32 = 0x143;
const TIFF_TILE_OFFSETS: u32 = 0x144;
const TIFF_TILE_BYTE_COUNTS: u32 = 0x145;
const TIFF_SUB_IFDS: u32 = 0x14A;
const TIFF_YCBCR_SUBSAMPLING: u32 = 0x212;
const TIFF_CFA_PATTERN_DIM: u32 = 0x828D;
const TIFF_CFA_PATTERN: u32 = 0x828E;
const TIFF_COPYRIGHT: u32 = 0x8298;
const TIFF_ICC_PROFILE: u32 = 0x8773;
const TIFF_MODEL_PIXEL_SCALE: u32 = 0x830E;
const TIFF_MODEL_TRANSFORMATION: u32 = 0x8480;
const TIFF_MODEL_TIEPOINT: u32 = 0x8482;
const TIFF_GEO_KEY_DIRECTORY: u32 = 0x87AF;
const TIFF_GEO_DOUBLE_PARAMS: u32 = 0x87B0;
const TIFF_GEO_ASCII_PARAMS: u32 = 0x87B1;

// DNG / CinemaDNG tags: only tracked so that DNG images can be recognised
// and rejected honestly (the DNG decode path is not ported).
const DNG_VERSION: u32 = 0xC612;
const DNG_WHITE_LEVEL: u32 = 0xC61D;
const CINEMADNG_TIME_CODES: u32 = 0xC763;
const CINEMADNG_FRAME_RATE: u32 = 0xC764;
const CINEMADNG_T_STOP: u32 = 0xC772;
const CINEMADNG_REEL_NAME: u32 = 0xC789;
const CINEMADNG_CAMERA_LABEL: u32 = 0xC7A1;

// ---------------------------------------------------------------------------
// Compression types (enum TiffCompr)
// ---------------------------------------------------------------------------
const TIFF_RAW: u32 = 1;
const TIFF_CCITT_RLE: u32 = 2;
const TIFF_G3: u32 = 3;
const TIFF_G4: u32 = 4;
const TIFF_LZW: u32 = 5;
const TIFF_JPEG: u32 = 6;
const TIFF_NEWJPEG: u32 = 7;
const TIFF_ADOBE_DEFLATE: u32 = 8;
const TIFF_PACKBITS: u32 = 0x8005;
const TIFF_DEFLATE: u32 = 0x80B2;
const TIFF_LZMA: u32 = 0x886D;

// ---------------------------------------------------------------------------
// Photometric interpretation (enum TiffPhotometric)
// ---------------------------------------------------------------------------
const TIFF_PHOTOMETRIC_NONE: i32 = -1;
const TIFF_PHOTOMETRIC_WHITE_IS_ZERO: i32 = 0;
const TIFF_PHOTOMETRIC_BLACK_IS_ZERO: i32 = 1;
const TIFF_PHOTOMETRIC_RGB: i32 = 2;
const TIFF_PHOTOMETRIC_PALETTE: i32 = 3;
const TIFF_PHOTOMETRIC_ALPHA_MASK: i32 = 4;
const TIFF_PHOTOMETRIC_SEPARATED: i32 = 5;
const TIFF_PHOTOMETRIC_YCBCR: i32 = 6;
const TIFF_PHOTOMETRIC_CIE_LAB: i32 = 8;
const TIFF_PHOTOMETRIC_ICC_LAB: i32 = 9;
const TIFF_PHOTOMETRIC_ITU_LAB: i32 = 10;
const TIFF_PHOTOMETRIC_CFA: i32 = 32803;
const TIFF_PHOTOMETRIC_LOG_L: i32 = 32844;
const TIFF_PHOTOMETRIC_LOG_LUV: i32 = 32845;
const TIFF_PHOTOMETRIC_LINEAR_RAW: i32 = 34892;

// ---------------------------------------------------------------------------
// Field types (libavutil/tiff.h `TiffFieldType`)
// ---------------------------------------------------------------------------
const AV_TIFF_BYTE: u32 = 1;
const AV_TIFF_STRING: u32 = 2;
const AV_TIFF_SHORT: u32 = 3;
const AV_TIFF_LONG: u32 = 4;
const AV_TIFF_RATIONAL: u32 = 5;

/// `type_sizes[14]` from tiff_common.h (string size = 100).
const TYPE_SIZES: [u32; 14] = [0, 1, 100, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4];

/// `ifd_tags[]` from tiff_common.h.
const IFD_TAGS: [u32; 3] = [0x8769, 0x8825, 0xA005];

fn tis_ifd(tag: u32) -> usize {
    IFD_TAGS.iter().position(|&t| t == tag).map_or(0, |i| i + 1)
}

// ---------------------------------------------------------------------------
// GetByteContext (libavcodec/bytestream.h) - checked reads, clamped seeks.
// ---------------------------------------------------------------------------

/// Byte reader with `bytestream2_*` semantics: past-the-end reads return 0
/// without advancing, seeks clamp to the buffer.
#[derive(Clone, Copy)]
struct Gb<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Gb<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn tell(&self) -> usize {
        self.pos
    }

    fn bytes_left(&self) -> usize {
        self.data.len() - self.pos
    }

    fn seek_set(&mut self, off: u32) {
        self.pos = (off as usize).min(self.data.len());
    }

    fn get_byte(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        if self.pos < self.data.len() {
            self.pos += 1;
        }
        b
    }

    fn get_short(&mut self, le: bool) -> u32 {
        if self.bytes_left() < 2 {
            return 0;
        }
        let b = [self.data[self.pos], self.data[self.pos + 1]];
        self.pos += 2;
        u32::from(if le {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    }

    fn get_long(&mut self, le: bool) -> u32 {
        if self.bytes_left() < 4 {
            return 0;
        }
        let b = [
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ];
        self.pos += 4;
        if le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        }
    }

    /// `ff_tget_double` - only used by the metadata tags that are not
    /// ported (GeoTIFF doubles, ModelTransformation, ...).
    #[allow(dead_code)]
    fn get_double(&mut self, le: bool) -> f64 {
        if self.bytes_left() < 8 {
            return 0.0;
        }
        let mut b = [0u8; 8];
        b.copy_from_slice(&self.data[self.pos..self.pos + 8]);
        self.pos += 8;
        f64::from_bits(if le {
            u64::from_le_bytes(b)
        } else {
            u64::from_be_bytes(b)
        })
    }

    /// `ff_tget`: BYTE/SHORT/LONG only, everything else yields `UINT_MAX`.
    fn tget(&mut self, type_: u32, le: bool) -> u32 {
        match type_ {
            AV_TIFF_BYTE => u32::from(self.get_byte()),
            AV_TIFF_SHORT => self.get_short(le),
            AV_TIFF_LONG => self.get_long(le),
            _ => u32::MAX,
        }
    }
}

// ---------------------------------------------------------------------------
// tiff_common.c helpers
// ---------------------------------------------------------------------------

/// `ff_tdecode_header`: endianness + first IFD offset. BigTIFF (magic 43)
/// is rejected exactly like upstream.
fn tdecode_header(gb: &mut Gb, le: &mut bool, ifd_offset: &mut u32) -> Result<(), i32> {
    if gb.bytes_left() < 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    // C: *le = bytestream2_get_le16u(gb); then *le == AV_RB16("II"/"MM")
    let v = gb.get_short(true);
    if v == u32::from(u16::from_be_bytes(*b"II")) {
        *le = true;
    } else if v == u32::from(u16::from_be_bytes(*b"MM")) {
        *le = false;
    } else {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.get_short(*le) != 42 {
        return Err(AVERROR_INVALIDDATA);
    }
    *ifd_offset = gb.get_long(*le);
    Ok(())
}

/// `ff_tread_tag`: read tag/type/count, seek to the value data when it does
/// not fit inline, and report the offset of the next IFD entry.
fn tread_tag(
    gb: &mut Gb,
    le: bool,
    tag: &mut u32,
    type_: &mut u32,
    count: &mut u32,
    next: &mut usize,
) -> Result<(), i32> {
    *tag = gb.get_short(le);
    *type_ = gb.get_short(le);
    *count = gb.get_long(le);

    let ifd_tag = tis_ifd(*tag) != 0;
    let valid_type = *type_ != 0 && *type_ < TYPE_SIZES.len() as u32;

    *next = gb.tell() + 4;

    if !valid_type {
        return Err(AVERROR_INVALIDDATA);
    }

    // C multiplies uint8_t by unsigned int (wrapping on 32-bit int).
    let inline_size = TYPE_SIZES[*type_ as usize].wrapping_mul(*count);
    if ifd_tag || (*count > 4 || !(inline_size <= 4 || *type_ == AV_TIFF_STRING)) {
        let off = gb.get_long(le);
        gb.seek_set(off);
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Decoder state (struct TiffContext, decode-relevant fields only)
// ---------------------------------------------------------------------------

/// `enum TiffType` - tracked to reject DNG/CinemaDNG.
const TIFF_TYPE_TIFF: u8 = 0;
const TIFF_TYPE_DNG: u8 = 1;
const TIFF_TYPE_CINEMADNG: u8 = 2;

struct TiffState {
    tiff_type: u8,
    width: i32,
    height: i32,
    bpp: u32,
    bppcount: u32,
    palette: [u32; 256],
    palette_is_set: bool,
    le: bool,
    compr: u32,
    photometric: i32,
    planar: bool,
    subsampling: [i32; 2],
    fax_opts: i32,
    predictor: i32,
    fill_order: i32,
    res: [u32; 4],
    is_thumbnail: bool,
    last_tag: u32,
    is_bayer: bool,
    pattern: [u8; 4],
    white_level: u32,
    sub_ifd: u32,
    cur_page: u16,
    strips: i32,
    rps: i32,
    sstype: u32,
    sot: u32,
    stripsizesoff: i32,
    stripsize: i32,
    stripoff: i32,
    strippos: i32,
    is_tiled: bool,
    tile_byte_counts_offset: i32,
    tile_offsets_offset: i32,
    tile_width: i32,
    tile_length: i32,
    is_jpeg: bool,
    sar: AVRational,
}

impl TiffState {
    fn new() -> Self {
        Self {
            tiff_type: TIFF_TYPE_TIFF,
            width: 0,
            height: 0,
            bpp: 1,
            bppcount: 1,
            palette: [0; 256],
            palette_is_set: false,
            le: false,
            compr: TIFF_RAW,
            photometric: TIFF_PHOTOMETRIC_NONE,
            planar: false,
            subsampling: [1, 1],
            fax_opts: 0,
            predictor: 0,
            fill_order: 0,
            res: [0; 4],
            is_thumbnail: false,
            last_tag: 0,
            is_bayer: false,
            pattern: [0; 4],
            white_level: 0,
            sub_ifd: 0,
            cur_page: 0,
            strips: 0,
            rps: 0,
            sstype: 0,
            sot: 0,
            stripsizesoff: 0,
            stripsize: 0,
            stripoff: 0,
            strippos: 0,
            is_tiled: false,
            tile_byte_counts_offset: 0,
            tile_offsets_offset: 0,
            tile_width: 0,
            tile_length: 0,
            is_jpeg: false,
            sar: AVRational::new(0, 1),
        }
    }

    fn set_type(&mut self, t: u8) {
        if self.tiff_type < t {
            self.tiff_type = t;
        }
    }

    // -- tag decoding (tiff_decode_tag) ------------------------------------

    fn decode_tag(&mut self, gb: &mut Gb) -> Result<(), i32> {
        let mut tag = 0u32;
        let mut type_ = 0u32;
        let mut count = 0u32;
        let mut start = 0usize;
        let mut value: u32 = 0;
        // value2 is a denominator, initialised to 1
        let mut value2: u32 = 1;

        if tread_tag(gb, self.le, &mut tag, &mut type_, &mut count, &mut start).is_err() {
            // upstream `goto end` -> seek to `start`, return 0
            gb.seek_set(start as u32);
            return self.end_of_tag(count);
        }
        if tag <= self.last_tag {
            return Err(AVERROR_INVALIDDATA);
        }

        // TIFF_STRIP_SIZE is ignored here: it is sometimes in the wrong
        // order around TIFF_STRIP_OFFS.
        if tag != TIFF_STRIP_SIZE {
            self.last_tag = tag;
        }

        let off = gb.tell();
        if count == 1 {
            match type_ {
                AV_TIFF_BYTE | AV_TIFF_SHORT | AV_TIFF_LONG => {
                    value = gb.tget(type_, self.le);
                }
                AV_TIFF_RATIONAL => {
                    value = gb.get_long(self.le);
                    value2 = gb.get_long(self.le);
                    if value2 == 0 {
                        value2 = 1;
                    }
                }
                AV_TIFF_STRING => {
                    if count > 4 {
                        value = u32::MAX;
                    }
                }
                _ => value = u32::MAX,
            }
        }

        match tag {
            TIFF_SUBFILE => self.is_thumbnail = value != 0,
            TIFF_WIDTH => {
                if value > i32::MAX as u32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.width = value as i32;
            }
            TIFF_HEIGHT => {
                if value > i32::MAX as u32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.height = value as i32;
            }
            TIFF_BPP => {
                if count > 5 || count == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.bppcount = count;
                if count == 1 {
                    self.bpp = value;
                } else {
                    match type_ {
                        AV_TIFF_BYTE | AV_TIFF_SHORT | AV_TIFF_LONG => {
                            self.bpp = 0;
                            if (gb.bytes_left() as u64)
                                < u64::from(TYPE_SIZES[type_ as usize]) * u64::from(count)
                            {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            for _ in 0..count {
                                self.bpp = self.bpp.wrapping_add(gb.tget(type_, self.le));
                            }
                        }
                        _ => self.bpp = u32::MAX, // C assigns -1 to unsigned
                    }
                }
            }
            TIFF_SAMPLES_PER_PIXEL => {
                if count != 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if value > 5 || value == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.bppcount == 1 {
                    self.bpp = self.bpp.wrapping_mul(value);
                }
                self.bppcount = value;
            }
            TIFF_COMPR => {
                self.compr = value;
                self.predictor = 0;
                match self.compr {
                    TIFF_RAW | TIFF_PACKBITS | TIFF_LZW | TIFF_CCITT_RLE => {}
                    TIFF_G3 | TIFF_G4 => self.fax_opts = 0,
                    TIFF_DEFLATE | TIFF_ADOBE_DEFLATE => {}
                    TIFF_JPEG | TIFF_NEWJPEG => self.is_jpeg = true,
                    TIFF_LZMA => {}
                    _ => return Err(AVERROR_INVALIDDATA),
                }
            }
            TIFF_ROWSPERSTRIP => {
                let mut v = value;
                if v == 0 || (type_ == AV_TIFF_LONG && v == u32::MAX) {
                    v = self.height as u32;
                }
                // FFMIN(value, height) with C's unsigned comparison
                self.rps = v.min(self.height as u32) as i32;
            }
            TIFF_STRIP_OFFS => {
                if count == 1 {
                    if value > i32::MAX as u32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.strippos = 0;
                    self.stripoff = value as i32;
                } else {
                    self.strippos = off as i32;
                }
                self.strips = count as i32;
                if self.strips == self.bppcount as i32 {
                    self.rps = self.height;
                }
                self.sot = type_;
            }
            TIFF_STRIP_SIZE => {
                if count == 1 {
                    if value > i32::MAX as u32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.stripsizesoff = 0;
                    self.stripsize = value as i32;
                    self.strips = 1;
                } else {
                    self.stripsizesoff = off as i32;
                }
                self.strips = count as i32;
                self.sstype = type_;
            }
            TIFF_XRES | TIFF_YRES => self.set_sar(tag, value, value2),
            TIFF_TILE_OFFSETS => {
                self.tile_offsets_offset = off as i32;
                self.is_tiled = true;
            }
            TIFF_TILE_BYTE_COUNTS => self.tile_byte_counts_offset = off as i32,
            TIFF_TILE_LENGTH => {
                if value > i32::MAX as u32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.tile_length = value as i32;
            }
            TIFF_TILE_WIDTH => {
                if value > i32::MAX as u32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.tile_width = value as i32;
            }
            TIFF_PREDICTOR => {
                if value > i32::MAX as u32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.predictor = value as i32;
            }
            TIFF_SUB_IFDS => {
                if count == 1 {
                    self.sub_ifd = value;
                } else if count > 1 {
                    self.sub_ifd = gb.get_long(self.le);
                }
            }
            TIFF_GRAY_RESPONSE_CURVE | DNG_WHITE_LEVEL => {
                if tag == TIFF_GRAY_RESPONSE_CURVE {
                    // The 64K lookup table itself is only consumed by the
                    // DNG path (not ported); keep the white_level side
                    // effect used by the non-DNG 16-bit Bayer scaling.
                    if count < 1 || count > 65536 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut last = 0u32;
                    for _ in 0..count {
                        last = gb.tget(type_, self.le);
                    }
                    self.white_level = last;
                } else {
                    self.white_level = value;
                }
            }
            TIFF_CFA_PATTERN_DIM => {
                // C: count != 2 || (first != 2 && second != 2) - the second
                // value is only read when the first equals 2.
                if count != 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let a = gb.tget(type_, self.le);
                let ok = if a != 2 {
                    false
                } else {
                    gb.tget(type_, self.le) == 2
                };
                if !ok {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            TIFF_CFA_PATTERN => {
                self.is_bayer = true;
                for i in 0..4 {
                    self.pattern[i] = gb.tget(type_, self.le) as u8;
                }
            }
            TIFF_PHOTOMETRIC => match value as i32 {
                TIFF_PHOTOMETRIC_WHITE_IS_ZERO
                | TIFF_PHOTOMETRIC_BLACK_IS_ZERO
                | TIFF_PHOTOMETRIC_RGB
                | TIFF_PHOTOMETRIC_PALETTE
                | TIFF_PHOTOMETRIC_SEPARATED
                | TIFF_PHOTOMETRIC_YCBCR
                | TIFF_PHOTOMETRIC_CFA
                | TIFF_PHOTOMETRIC_LINEAR_RAW => self.photometric = value as i32,
                TIFF_PHOTOMETRIC_ALPHA_MASK
                | TIFF_PHOTOMETRIC_CIE_LAB
                | TIFF_PHOTOMETRIC_ICC_LAB
                | TIFF_PHOTOMETRIC_ITU_LAB
                | TIFF_PHOTOMETRIC_LOG_L
                | TIFF_PHOTOMETRIC_LOG_LUV => return Err(AVERROR_PATCHWELCOME),
                _ => return Err(AVERROR_INVALIDDATA),
            },
            TIFF_FILL_ORDER => {
                let mut v = value;
                if v < 1 || v > 2 {
                    v = 1;
                }
                self.fill_order = v as i32 - 1;
            }
            TIFF_PAL => {
                let tsize = TYPE_SIZES[type_ as usize];
                let entries = count / 3;
                if entries > 256
                    || (gb.bytes_left() as u64) < u64::from(entries) * u64::from(tsize) * 3
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                // Three independent readers over the R/G/B planes of the
                // colormap (C copies the bytestream and skips).
                let mut g0 = *gb;
                let mut g1 = *gb;
                let mut g2 = *gb;
                g1.pos += entries as usize * tsize as usize;
                g2.pos += entries as usize * tsize as usize * 2;
                let shift = (tsize - 1) << 3;
                if shift > 31 {
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in 0..entries as usize {
                    let mut p: u32 = 0xFF00_0000;
                    p |= (g0.tget(type_, self.le) >> shift) << 16;
                    p |= (g1.tget(type_, self.le) >> shift) << 8;
                    p |= g2.tget(type_, self.le) >> shift;
                    self.palette[i] = p;
                }
                self.palette_is_set = true;
            }
            TIFF_PLANAR => self.planar = value == 2,
            TIFF_YCBCR_SUBSAMPLING => {
                if count != 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in 0..count as usize {
                    let v = gb.tget(type_, self.le) as i32;
                    self.subsampling[i] = v;
                    if v <= 0 {
                        self.subsampling[i] = 1;
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
            TIFF_T4OPTIONS => {
                if self.compr == TIFF_G3 {
                    if value > i32::MAX as u32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.fax_opts = value as i32;
                }
            }
            TIFF_T6OPTIONS => {
                if self.compr == TIFF_G4 {
                    if value > i32::MAX as u32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.fax_opts = value as i32;
                }
            }
            TIFF_PAGE_NUMBER => {
                // cur_page is only used by the (unexposed) `page` option;
                // parse it like upstream: seek back, read, seek forward.
                gb.pos = gb.pos.saturating_sub(count as usize * 2);
                self.cur_page = gb.get_short(self.le) as u16;
                let back = count as usize * 2 - 2;
                gb.pos = (gb.pos + back).min(gb.data.len());
            }
            DNG_VERSION => {
                if count == 4 {
                    for _ in 0..4 {
                        gb.tget(type_, self.le);
                    }
                    self.set_type(TIFF_TYPE_DNG);
                }
            }
            CINEMADNG_TIME_CODES
            | CINEMADNG_FRAME_RATE
            | CINEMADNG_T_STOP
            | CINEMADNG_REEL_NAME
            | CINEMADNG_CAMERA_LABEL => self.set_type(TIFF_TYPE_CINEMADNG),
            // Metadata-only tags (EXIF/ICC/GeoTIFF/strings): no side effects
            // are kept, but they are listed so the intent is explicit.
            TIFF_MODEL_PIXEL_SCALE
            | TIFF_MODEL_TRANSFORMATION
            | TIFF_MODEL_TIEPOINT
            | TIFF_GEO_KEY_DIRECTORY
            | TIFF_GEO_DOUBLE_PARAMS
            | TIFF_GEO_ASCII_PARAMS
            | TIFF_ICC_PROFILE
            | TIFF_ARTIST
            | TIFF_COPYRIGHT
            | TIFF_DATE
            | TIFF_DOCUMENT_NAME
            | TIFF_HOST_COMPUTER
            | TIFF_IMAGE_DESCRIPTION
            | TIFF_MAKE
            | TIFF_MODEL
            | TIFF_PAGE_NAME
            | TIFF_SOFTWARE_NAME => {}
            _ => {}
        }

        // end:
        self.end_of_tag(count)?;
        gb.seek_set(start as u32);
        Ok(())
    }

    /// Tail of `tiff_decode_tag`: reject bpp > 128.
    fn end_of_tag(&mut self, _count: u32) -> Result<(), i32> {
        if self.bpp > 128 {
            self.bpp = 0;
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    /// `set_sar`.
    fn set_sar(&mut self, tag: u32, numerator: u32, denominator: u32) {
        let mut offset = if tag == TIFF_YRES { 2 } else { 0 };
        self.res[offset] = numerator;
        offset += 1;
        self.res[offset] = denominator;
        if self.res[0] != 0 && self.res[1] != 0 && self.res[2] != 0 && self.res[3] != 0 {
            let mut num = u64::from(self.res[2]) * u64::from(self.res[1]);
            let mut den = u64::from(self.res[0]) * u64::from(self.res[3]);
            if num > i64::MAX as u64 || den > i64::MAX as u64 {
                num >>= 1;
                den >>= 1;
            }
            let (n, d, _exact) = av_reduce(num as i64, den as i64, i32::MAX as i64);
            self.sar = AVRational::new(n, d);
            if self.sar.den == 0 {
                self.sar = AVRational::new(0, 1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pixel helpers
// ---------------------------------------------------------------------------

/// `horizontal_fill` - expand packed samples into the destination layout.
/// Writes are clipped to `dst.len()` (C relies on linesize padding).
fn horizontal_fill(
    st: &TiffState,
    bpp: u32,
    dst: &mut [u8],
    use_src: bool,
    src: &[u8],
    c: u8,
    width: i32,
    offset: i32,
) {
    let byte_at = |i: usize| -> u8 {
        if use_src {
            src.get(i).copied().unwrap_or(0)
        } else {
            c
        }
    };
    match bpp {
        1 => {
            for w in (0..width.max(0)).rev() {
                let v = byte_at(w as usize);
                let base = (w as usize + offset.max(0) as usize) * 8;
                for k in 0..8 {
                    let idx = base + 7 - k;
                    if idx < dst.len() {
                        dst[idx] = (v >> k) & 1;
                    }
                }
            }
        }
        2 => {
            for w in (0..width.max(0)).rev() {
                let v = byte_at(w as usize);
                let base = (w as usize + offset.max(0) as usize) * 4;
                for k in 0..4 {
                    let idx = base + 3 - k;
                    if idx < dst.len() {
                        dst[idx] = (v >> (2 * k)) & 3;
                    }
                }
            }
        }
        4 => {
            for w in (0..width.max(0)).rev() {
                let v = byte_at(w as usize);
                let base = (w as usize + offset.max(0) as usize) * 2;
                if base + 1 < dst.len() {
                    dst[base + 1] = v & 0xF;
                }
                if base < dst.len() {
                    dst[base] = v >> 4;
                }
            }
        }
        10 | 12 | 14 => {
            let shift = 16 - bpp;
            let mut gb = GetBitContext::init_get_bits(src);
            for i in 0..st.width.max(0) as usize {
                let v = (gb.get_bits(bpp as i32) << shift) as u16;
                let idx = i * 2;
                if idx + 1 < dst.len() {
                    dst[idx..idx + 2].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        _ => {
            let n = (width.max(0) as usize).min(if use_src { src.len() } else { usize::MAX });
            let start = offset.max(0) as usize;
            for i in 0..n {
                if start + i < dst.len() {
                    dst[start + i] = byte_at(i);
                }
            }
        }
    }
}

/// In-place variant used after LZW/Deflate decoding when `bpp < 8` and the
/// output is PAL8: packed bytes expand to one index byte per pixel.
fn horizontal_fill_inplace(bpp: u32, buf: &mut [u8], width: i32) {
    match bpp {
        1 => {
            for w in (0..width.max(0)).rev() {
                let v = buf[w as usize];
                let base = w as usize * 8;
                for k in 0..8 {
                    let idx = base + 7 - k;
                    if idx < buf.len() {
                        buf[idx] = (v >> k) & 1;
                    }
                }
            }
        }
        2 => {
            for w in (0..width.max(0)).rev() {
                let v = buf[w as usize];
                let base = w as usize * 4;
                for k in 0..4 {
                    let idx = base + 3 - k;
                    if idx < buf.len() {
                        buf[idx] = (v >> (2 * k)) & 3;
                    }
                }
            }
        }
        4 => {
            for w in (0..width.max(0)).rev() {
                let v = buf[w as usize];
                let base = w as usize * 2;
                if base + 1 < buf.len() {
                    buf[base + 1] = v & 0xF;
                }
                if base < buf.len() {
                    buf[base] = v >> 4;
                }
            }
        }
        _ => {}
    }
}

/// `unpack_gray` (12-bit gray stored in 16-bit words).
fn unpack_gray(frame: &mut AVFrame, src: &[u8], lnum: i32, width: i32, bpp: u32) {
    if lnum < 0 {
        return;
    }
    let linesize = frame.linesize[0] as usize;
    let row_off = lnum as usize * linesize;
    let Some(buf) = frame.buf[0].as_mut() else {
        return;
    };
    let data = buf.make_mut();
    if row_off >= data.len() {
        return;
    }
    let mut gb = GetBitContext::init_get_bits(src);
    for i in 0..width.max(0) as usize {
        let v = gb.get_bits(bpp as i32) as u16;
        let idx = row_off + i * 2;
        if idx + 1 < data.len() {
            data[idx..idx + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// `unpack_yuv` - de-interleave one YCbCr chunk into the frame planes.
fn unpack_yuv(st: &TiffState, frame: &mut AVFrame, src: &[u8], width: i32, height: i32, lnum: i32) {
    let sub_h = st.subsampling[0];
    let sub_v = st.subsampling[1];
    if sub_h <= 0 || sub_v <= 0 || lnum < 0 || width <= 0 || height <= 0 {
        return;
    }
    let w = (width - 1) / sub_h + 1;
    let clamped = width % sub_h != 0 || height % sub_v != 0;

    let ls0 = frame.linesize[0] as usize;
    let ls1 = frame.linesize[1] as usize;
    let ls2 = frame.linesize[2] as usize;

    let mut b0 = frame.buf[0].take();
    let mut b1 = frame.buf[1].take();
    let mut b2 = frame.buf[2].take();
    {
        let p0: &mut [u8] = match b0.as_mut() {
            Some(b) => b.make_mut(),
            None => &mut [],
        };
        let p1: &mut [u8] = match b1.as_mut() {
            Some(b) => b.make_mut(),
            None => &mut [],
        };
        let p2: &mut [u8] = match b2.as_mut() {
            Some(b) => b.make_mut(),
            None => &mut [],
        };
        let mut src_pos = 0usize;
        let mut pu = (lnum / sub_v) as usize * ls1;
        let mut pv = (lnum / sub_v) as usize * ls2;
        for i in 0..w {
            for j in 0..sub_v {
                for k in 0..sub_h {
                    let v = src.get(src_pos).copied().unwrap_or(0);
                    src_pos += 1;
                    let y = if clamped {
                        (lnum + j).min(height - 1).max(0) as usize
                    } else {
                        (lnum + j) as usize
                    };
                    let x = if clamped {
                        (i * sub_h + k).min(width - 1).max(0) as usize
                    } else {
                        (i * sub_h + k) as usize
                    };
                    if y * ls0 + x < p0.len() {
                        p0[y * ls0 + x] = v;
                    }
                }
            }
            let cb = src.get(src_pos).copied().unwrap_or(0);
            src_pos += 1;
            if pu < p1.len() {
                p1[pu] = cb;
            }
            pu += 1;
            let cr = src.get(src_pos).copied().unwrap_or(0);
            src_pos += 1;
            if pv < p2.len() {
                p2[pv] = cr;
            }
            pv += 1;
        }
    }
    frame.buf[0] = b0;
    frame.buf[1] = b1;
    frame.buf[2] = b2;
}

// ---------------------------------------------------------------------------
// LZW (libavcodec/lzw.c, FF_LZW_TIFF mode)
// ---------------------------------------------------------------------------

const LZW_MASK: [u32; 17] = [
    0x0000, 0x0001, 0x0003, 0x0007, 0x000F, 0x001F, 0x003F, 0x007F, 0x00FF, 0x01FF, 0x03FF, 0x07FF,
    0x0FFF, 0x1FFF, 0x3FFF, 0x7FFF, 0xFFFF,
];

/// TIFF-flavoured LZW decoder: MSB-first codes, `extra_slot = 1` (the code
/// width grows one slot early, as TIFF requires).
struct LzwTiff {
    data: Vec<u8>,
    pos: usize,
    bbits: u32,
    bbuf: u32,
    codesize: u32,
    cursize: u32,
    curmask: u32,
    clear_code: u32,
    end_code: i32,
    newcodes: u32,
    top_slot: u32,
    slot: u32,
    fc: i32,
    oc: i32,
    sp: usize,
    stack: [u8; 4096],
    suffix: [u8; 4096],
    prefix: [u16; 4096],
}

impl LzwTiff {
    /// `ff_lzw_decode_init(s, 8, src, size, FF_LZW_TIFF)`.
    fn new(src: &[u8]) -> Self {
        let codesize = 8u32;
        let cursize = codesize + 1;
        let clear_code = 1 << codesize;
        Self {
            data: src.to_vec(),
            pos: 0,
            bbits: 0,
            bbuf: 0,
            codesize,
            cursize,
            curmask: LZW_MASK[cursize as usize],
            clear_code,
            end_code: (clear_code + 1) as i32,
            newcodes: clear_code + 2,
            top_slot: 1 << cursize,
            slot: clear_code + 2,
            fc: -1,
            oc: -1,
            sp: 0,
            stack: [0; 4096],
            suffix: [0; 4096],
            prefix: [0; 4096],
        }
    }

    /// `lzw_get_code`, TIFF branch (MSB-first).
    fn get_code(&mut self) -> i32 {
        if self.bbits < self.cursize && self.pos >= self.data.len() {
            return self.end_code;
        }
        while self.bbits < self.cursize {
            let b = self.data.get(self.pos).copied().unwrap_or(0);
            if self.pos < self.data.len() {
                self.pos += 1;
            }
            self.bbuf = (self.bbuf << 8) | u32::from(b);
            self.bbits += 8;
        }
        let c = self.bbuf >> (self.bbits - self.cursize);
        self.bbits -= self.cursize;
        (c & self.curmask) as i32
    }

    /// `ff_lzw_decode` - fill `out`, return bytes produced.
    fn decode_into(&mut self, out: &mut [u8]) -> usize {
        if self.end_code < 0 {
            return 0;
        }
        let mut l = out.len();
        let mut written = 0usize;
        let mut sp = self.sp;
        let mut oc = self.oc;
        let mut fc = self.fc;
        'outer: loop {
            while sp > 0 {
                out[written] = self.stack[sp - 1];
                sp -= 1;
                written += 1;
                l -= 1;
                if l == 0 {
                    break 'outer;
                }
            }
            let c = self.get_code();
            if c == self.end_code {
                self.end_code = -1;
                break;
            } else if c as u32 == self.clear_code {
                self.cursize = self.codesize + 1;
                self.curmask = LZW_MASK[self.cursize as usize];
                self.slot = self.newcodes;
                self.top_slot = 1 << self.cursize;
                fc = -1;
                oc = -1;
            } else {
                let mut code = c;
                if code == self.slot as i32 && fc >= 0 {
                    if sp >= self.stack.len() {
                        break;
                    }
                    self.stack[sp] = fc as u8;
                    sp += 1;
                    code = oc;
                } else if code < 0 || code >= self.slot as i32 {
                    self.end_code = -1;
                    break;
                }
                while code >= self.newcodes as i32 {
                    if sp >= self.stack.len() || code as usize >= 4096 {
                        break 'outer;
                    }
                    self.stack[sp] = self.suffix[code as usize];
                    sp += 1;
                    code = i32::from(self.prefix[code as usize]);
                }
                if sp >= self.stack.len() || code < 0 {
                    self.end_code = -1;
                    break;
                }
                self.stack[sp] = code as u8;
                sp += 1;
                if self.slot < self.top_slot && oc >= 0 {
                    self.suffix[self.slot as usize] = code as u8;
                    self.prefix[self.slot as usize] = oc as u16;
                    self.slot += 1;
                }
                fc = code;
                oc = c;
                // extra_slot == 1 in TIFF mode
                if self.slot >= self.top_slot - 1 && self.cursize < 12 {
                    self.top_slot <<= 1;
                    self.cursize += 1;
                    self.curmask = LZW_MASK[self.cursize as usize];
                }
            }
        }
        // C only runs `s->end_code = -1` on a plain `break`; `goto the_end`
        // (output buffer full / added safety guards) skips it.
        self.sp = sp;
        self.oc = oc;
        self.fc = fc;
        written
    }
}

// ---------------------------------------------------------------------------
// Row sink: where a decoded line goes (plane / YCbCr / GRAY12 scratch)
// ---------------------------------------------------------------------------

enum SinkMode<'a> {
    /// Plain destination: `data` is the strip's rows, `stride` bytes apart.
    Plane { data: &'a mut [u8], stride: usize },
    /// YCbCr: each decoded chunk covers `sub[1]` luma rows; de-interleaved
    /// into the frame planes.
    Yuv {
        frame: &'a mut AVFrame,
        strip_start: i32,
        line: Vec<u8>,
    },
    /// 12-bit gray: packed samples expanded into 16-bit words.
    Gray12 {
        frame: &'a mut AVFrame,
        strip_start: i32,
        line: Vec<u8>,
    },
}

struct RowSink<'a> {
    mode: SinkMode<'a>,
    pix_fmt: i32,
    /// iteration -> line mapping step (1, or subsampling[1] for YCbCr)
    line_step: i32,
}

impl RowSink<'_> {
    fn row(&mut self, iter: usize) -> &mut [u8] {
        match &mut self.mode {
            SinkMode::Plane { data, stride } => {
                let off = iter * *stride;
                &mut data[off..off + *stride]
            }
            SinkMode::Yuv { line, .. } | SinkMode::Gray12 { line, .. } => line,
        }
    }

    fn post(&mut self, st: &TiffState, line_idx: i32) {
        match &mut self.mode {
            SinkMode::Plane { .. } => {}
            SinkMode::Yuv {
                frame,
                strip_start,
                line,
            } => unpack_yuv(
                st,
                frame,
                line,
                st.width,
                st.height,
                *strip_start + line_idx,
            ),
            SinkMode::Gray12 {
                frame,
                strip_start,
                line,
            } => unpack_gray(frame, line, *strip_start + line_idx, st.width, st.bpp),
        }
    }

    fn is_pal8(&self) -> bool {
        self.pix_fmt == AV_PIX_FMT_PAL8
    }
}

// ---------------------------------------------------------------------------
// Strip unpacking (tiff_unpack_strip and friends)
// ---------------------------------------------------------------------------

/// `tiff_unpack_strip` - decode one strip.
///
/// `plane` is the plane index, `stride` its linesize (or the 5-byte-per-pixel
/// stride for the SEPARATED/RGBA scratch), `dst_off` the byte offset of the
/// strip's first row, and `five` an optional scratch destination (upstream's
/// `five_planes`) that replaces `frame.buf[plane]` as the decode target.
#[allow(clippy::too_many_arguments)]
fn tiff_unpack_strip(
    st: &mut TiffState,
    frame: &mut AVFrame,
    plane: usize,
    stride: usize,
    dst_off: usize,
    five: Option<&mut [u8]>,
    src: &[u8],
    strip_start: i32,
    lines: i32,
) -> Result<(), i32> {
    let size = src.len();
    if size == 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    // width = ((s->width * s->bpp) + 7) >> 3; if (s->planar) width /= bppcount;
    let mut width = (st.width as u32).wrapping_mul(st.bpp).wrapping_add(7) >> 3;
    if st.planar {
        width /= st.bppcount;
    }
    let mut width = width as usize;

    let desc = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
    let is_yuv = (desc.flags & AV_PIX_FMT_FLAG_RGB) == 0
        && (desc.flags & AV_PIX_FMT_FLAG_PLANAR) != 0
        && desc.nb_components >= 3;
    let is_gray12 = frame.format == AV_PIX_FMT_GRAY12;

    if is_yuv {
        if st.subsampling[0] <= 0 || st.subsampling[1] <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if st.bpp != 24 {
            // upstream av_assert0(s->bpp == 24)
            return Err(AVERROR_INVALIDDATA);
        }
        let sub_h = st.subsampling[0] as i64;
        let sub_v = st.subsampling[1] as i64;
        let blocks = (st.width as i64 - 1) / sub_h + 1;
        let bytes_per_row = (blocks * st.bpp as i64 * sub_h * sub_v + 7) >> 3;
        // width = blocks * sub_h * sub_v + 2 * blocks
        width = (blocks * sub_h * sub_v + 2 * blocks) as usize;
        if width as i64 > bytes_per_row {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    let line_step = if is_yuv { st.subsampling[1] } else { 1 };
    let pix_fmt = frame.format;

    if is_yuv || is_gray12 {
        let mut line = vec![0u8; width.max(1)];
        let mode = if is_yuv {
            SinkMode::Yuv {
                frame,
                strip_start,
                line: std::mem::take(&mut line),
            }
        } else {
            SinkMode::Gray12 {
                frame,
                strip_start,
                line: std::mem::take(&mut line),
            }
        };
        let mut sink = RowSink {
            mode,
            pix_fmt,
            line_step,
        };
        return decode_strip_body(st, src, width, lines, &mut sink);
    }

    let mut buf = frame.buf[plane].take().ok_or(AVERROR_INVALIDDATA)?;
    let data = buf.make_mut();
    let dst: &mut [u8] = match five {
        Some(f) => f,
        None => {
            let end = (dst_off + stride * lines.max(0) as usize).min(data.len());
            if dst_off > end {
                frame.buf[plane] = Some(buf);
                return Err(AVERROR_INVALIDDATA);
            }
            &mut data[dst_off..end]
        }
    };
    let mut sink = RowSink {
        mode: SinkMode::Plane { data: dst, stride },
        pix_fmt,
        line_step,
    };
    let ret = decode_strip_body(st, src, width, lines, &mut sink);
    frame.buf[plane] = Some(buf);
    ret
}

/// Shared line loop for `tiff_unpack_strip` after the destination is set up.
fn decode_strip_body(
    st: &mut TiffState,
    src: &[u8],
    width: usize,
    lines: i32,
    sink: &mut RowSink,
) -> Result<(), i32> {
    match st.compr {
        TIFF_DEFLATE | TIFF_ADOBE_DEFLATE => unpack_deflate(st, src, width, lines, sink),
        TIFF_LZW => unpack_lzw(st, src, width, lines, sink),
        TIFF_RAW | TIFF_PACKBITS => unpack_raw_packbits(st, src, width, lines, sink),
        TIFF_CCITT_RLE | TIFF_G3 | TIFF_G4 => unpack_fax(st, src, width, lines, sink),
        TIFF_JPEG | TIFF_NEWJPEG => Err(AVERROR_PATCHWELCOME),
        TIFF_LZMA => Err(AVERROR_PATCHWELCOME),
        _ => Err(AVERROR_INVALIDDATA),
    }
}

/// `tiff_unpack_fax` - CCITT RLE / Group 3 / Group 4 strips
/// (`faxcompr.c`). The fax decoder writes packed rows into the strip
/// destination; for sub-byte paletted output each row is then expanded to
/// one palette index per pixel, exactly like upstream.
fn unpack_fax(
    st: &TiffState,
    src: &[u8],
    width: usize,
    lines: i32,
    sink: &mut RowSink,
) -> Result<(), i32> {
    let pix_fmt = sink.pix_fmt;
    let (data, stride) = match &mut sink.mode {
        SinkMode::Plane { data, stride } => (&mut **data, *stride),
        // Upstream rejects YUV/GRAY12 before reaching the fax unpacker.
        _ => return Err(AVERROR_INVALIDDATA),
    };
    // deinvert_buffer: fill_order 1 stores bits LSB-first.
    let deinverted;
    let src: &[u8] = if st.fill_order != 0 {
        deinverted = src.iter().map(|b| b.reverse_bits()).collect::<Vec<u8>>();
        &deinverted
    } else {
        src
    };
    faxcompr::ccitt_unpack(
        st.width,
        lines,
        src,
        data,
        stride,
        st.compr,
        st.fax_opts,
    )?;
    if st.bpp < 8 && pix_fmt == AV_PIX_FMT_PAL8 {
        for line in 0..lines.max(0) as usize {
            let start = line * stride;
            if start >= data.len() {
                break;
            }
            let end = (start + stride).min(data.len());
            horizontal_fill_inplace(st.bpp, &mut data[start..end], width as i32);
        }
    }
    Ok(())
}

fn unpack_raw_packbits(
    st: &mut TiffState,
    src: &[u8],
    width: usize,
    lines: i32,
    sink: &mut RowSink,
) -> Result<(), i32> {
    let size = src.len();
    let compr = st.compr;
    let mut src_pos = 0usize;
    let mut iter = 0usize;
    let mut line_idx: i32 = 0;
    while line_idx < lines {
        let pal8 = sink.is_pal8();
        let dst = sink.row(iter);
        match compr {
            TIFF_RAW => {
                if size - src_pos < width {
                    return Err(AVERROR_INVALIDDATA);
                }
                if st.fill_order == 0 {
                    let expand = if pal8 || st.is_bayer { st.bpp } else { 0 };
                    if expand != 0 {
                        horizontal_fill(st, expand, dst, true, &src[src_pos..], 0, width as i32, 0);
                    } else {
                        let n = width.min(dst.len());
                        dst[..n].copy_from_slice(&src[src_pos..src_pos + n]);
                    }
                } else {
                    for i in 0..width {
                        let v = src.get(src_pos + i).copied().unwrap_or(0);
                        if i < dst.len() {
                            dst[i] = v.reverse_bits();
                        }
                    }
                }
                src_pos += width;
            }
            TIFF_PACKBITS => {
                let mut pixels = 0usize;
                while pixels < width {
                    if size - src_pos < 2 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let raw = src[src_pos];
                    src_pos += 1;
                    let code = if st.fill_order != 0 {
                        raw.reverse_bits() as i8
                    } else {
                        raw as i8
                    };
                    if code >= 0 {
                        let code = code as usize + 1;
                        if pixels + code > width || size - src_pos < code {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if pal8 {
                            horizontal_fill(
                                st,
                                st.bpp,
                                dst,
                                true,
                                &src[src_pos..],
                                0,
                                code as i32,
                                pixels as i32,
                            );
                        } else {
                            let n = code.min(dst.len().saturating_sub(pixels));
                            dst[pixels..pixels + n].copy_from_slice(&src[src_pos..src_pos + n]);
                        }
                        src_pos += code;
                        pixels += code;
                    } else if code != -128 {
                        let code = (-(code as i32) + 1) as usize;
                        if pixels + code > width {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let c = src.get(src_pos).copied().unwrap_or(0);
                        src_pos += 1;
                        if pal8 {
                            horizontal_fill(
                                st,
                                st.bpp,
                                dst,
                                false,
                                &[],
                                c,
                                code as i32,
                                pixels as i32,
                            );
                        } else {
                            let n = code.min(dst.len().saturating_sub(pixels));
                            dst[pixels..pixels + n].fill(c);
                        }
                        pixels += code;
                    }
                }
                if st.fill_order != 0 {
                    for b in dst.iter_mut() {
                        *b = b.reverse_bits();
                    }
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        sink.post(st, line_idx);
        iter += 1;
        line_idx += sink.line_step;
    }
    Ok(())
}

fn unpack_lzw(
    st: &mut TiffState,
    src: &[u8],
    width: usize,
    lines: i32,
    sink: &mut RowSink,
) -> Result<(), i32> {
    let deinverted: Vec<u8>;
    let src: &[u8] = if st.fill_order != 0 {
        deinverted = src.iter().map(|b| b.reverse_bits()).collect();
        &deinverted
    } else {
        src
    };
    // Old-style LZW (first byte 0, second odd) is only logged by upstream.
    let mut lzw = LzwTiff::new(src);
    let mut iter = 0usize;
    let mut line_idx: i32 = 0;
    while line_idx < lines {
        let pal8 = sink.is_pal8();
        let dst = sink.row(iter);
        let pixels = lzw.decode_into(dst);
        if pixels < width {
            return Err(AVERROR_INVALIDDATA);
        }
        if st.bpp < 8 && pal8 {
            let bpp = st.bpp;
            horizontal_fill_inplace(bpp, dst, width as i32);
        }
        sink.post(st, line_idx);
        iter += 1;
        line_idx += sink.line_step;
    }
    Ok(())
}

fn unpack_deflate(
    st: &mut TiffState,
    src: &[u8],
    width: usize,
    lines: i32,
    sink: &mut RowSink,
) -> Result<(), i32> {
    let src: Vec<u8> = if st.fill_order != 0 {
        src.iter().map(|b| b.reverse_bits()).collect()
    } else {
        src.to_vec()
    };
    let zbuf = rustmpeg_bitstream::inflate::inflate_zlib(&src).map_err(|_| AVERROR_INVALIDDATA)?;
    let is_yuv = matches!(sink.mode, SinkMode::Yuv { .. });
    let rows = if is_yuv {
        (lines + st.subsampling[1] - 1) / st.subsampling[1]
    } else {
        lines
    } as usize;
    if zbuf.len() < width.saturating_mul(rows) {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut src_pos = 0usize;
    let mut iter = 0usize;
    let mut line_idx: i32 = 0;
    while line_idx < lines {
        let pal8 = sink.is_pal8();
        let dst = sink.row(iter);
        if st.bpp < 8 && pal8 {
            horizontal_fill(st, st.bpp, dst, true, &zbuf[src_pos..], 0, width as i32, 0);
        } else {
            let n = width.min(dst.len());
            let end = (src_pos + n).min(zbuf.len());
            dst[..end - src_pos].copy_from_slice(&zbuf[src_pos..end]);
        }
        sink.post(st, line_idx);
        src_pos += width;
        iter += 1;
        line_idx += sink.line_step;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// init_image
// ---------------------------------------------------------------------------

/// `init_image` - choose the pixel format and allocate the frame.
fn init_image(st: &mut TiffState, frame: &mut AVFrame) -> Result<i32, i32> {
    if st.bpp > 128 || st.bppcount >= 10 {
        return Err(AVERROR_INVALIDDATA);
    }

    let key = i64::from(st.planar as u8) * 10000
        + i64::from(st.bpp) * 10
        + i64::from(st.bppcount)
        + i64::from(st.is_bayer as u8) * 100000;

    let pix_fmt: i32 = match key {
        11 => {
            if st.palette_is_set {
                AV_PIX_FMT_PAL8
            } else {
                AV_PIX_FMT_MONOBLACK
            }
        }
        21 | 41 => AV_PIX_FMT_PAL8,
        81 => {
            if st.palette_is_set {
                AV_PIX_FMT_PAL8
            } else {
                AV_PIX_FMT_GRAY8
            }
        }
        121 => AV_PIX_FMT_GRAY12,
        100081 => match u32::from_le_bytes(st.pattern) {
            0x0201_0100 => AV_PIX_FMT_BAYER_RGGB8,
            0x0001_0102 => AV_PIX_FMT_BAYER_BGGR8,
            0x0100_0201 => AV_PIX_FMT_BAYER_GBRG8,
            0x0102_0001 => AV_PIX_FMT_BAYER_GRBG8,
            _ => return Err(AVERROR_PATCHWELCOME),
        },
        100101 | 100121 | 100141 | 100161 => {
            let (le8, be8) = match u32::from_le_bytes(st.pattern) {
                0x0201_0100 => (AV_PIX_FMT_BAYER_RGGB16LE, AV_PIX_FMT_BAYER_RGGB16BE),
                0x0001_0102 => (AV_PIX_FMT_BAYER_BGGR16LE, AV_PIX_FMT_BAYER_BGGR16BE),
                0x0100_0201 => (AV_PIX_FMT_BAYER_GBRG16LE, AV_PIX_FMT_BAYER_GBRG16BE),
                0x0102_0001 => (AV_PIX_FMT_BAYER_GRBG16LE, AV_PIX_FMT_BAYER_GRBG16BE),
                _ => return Err(AVERROR_PATCHWELCOME),
            };
            if st.le { le8 } else { be8 }
        }
        243 => {
            if st.photometric == TIFF_PHOTOMETRIC_YCBCR {
                match (st.subsampling[0], st.subsampling[1]) {
                    (1, 1) => AV_PIX_FMT_YUV444P,
                    (2, 1) => AV_PIX_FMT_YUV422P,
                    (4, 1) => AV_PIX_FMT_YUV411P,
                    (1, 2) => AV_PIX_FMT_YUV440P,
                    (2, 2) => AV_PIX_FMT_YUV420P,
                    (4, 4) => AV_PIX_FMT_YUV410P,
                    _ => return Err(AVERROR_PATCHWELCOME),
                }
            } else {
                AV_PIX_FMT_RGB24
            }
        }
        161 => {
            if st.le {
                AV_PIX_FMT_GRAY16LE
            } else {
                AV_PIX_FMT_GRAY16BE
            }
        }
        162 => AV_PIX_FMT_YA8,
        322 => {
            if st.le {
                AV_PIX_FMT_YA16LE
            } else {
                AV_PIX_FMT_YA16BE
            }
        }
        324 => {
            if st.photometric == TIFF_PHOTOMETRIC_SEPARATED {
                AV_PIX_FMT_RGB0
            } else {
                AV_PIX_FMT_RGBA
            }
        }
        405 => {
            if st.photometric == TIFF_PHOTOMETRIC_SEPARATED {
                AV_PIX_FMT_RGBA
            } else {
                return Err(AVERROR_PATCHWELCOME);
            }
        }
        483 => {
            if st.le {
                AV_PIX_FMT_RGB48LE
            } else {
                AV_PIX_FMT_RGB48BE
            }
        }
        644 => {
            if st.le {
                AV_PIX_FMT_RGBA64LE
            } else {
                AV_PIX_FMT_RGBA64BE
            }
        }
        10243 => AV_PIX_FMT_GBRP,
        10324 => AV_PIX_FMT_GBRAP,
        10483 => {
            if st.le {
                AV_PIX_FMT_GBRP16LE
            } else {
                AV_PIX_FMT_GBRP16BE
            }
        }
        10644 => {
            if st.le {
                AV_PIX_FMT_GBRAP16LE
            } else {
                AV_PIX_FMT_GBRAP16BE
            }
        }
        963 => {
            if st.le {
                AV_PIX_FMT_RGBF32LE
            } else {
                AV_PIX_FMT_RGBF32BE
            }
        }
        1284 => {
            if st.le {
                AV_PIX_FMT_RGBAF32LE
            } else {
                AV_PIX_FMT_RGBAF32BE
            }
        }
        10963 => {
            if st.le {
                AV_PIX_FMT_GBRPF32LE
            } else {
                AV_PIX_FMT_GBRPF32BE
            }
        }
        11284 => {
            if st.le {
                AV_PIX_FMT_GBRAPF32LE
            } else {
                AV_PIX_FMT_GBRAPF32BE
            }
        }
        _ => return Err(AVERROR_INVALIDDATA),
    };

    if st.photometric == TIFF_PHOTOMETRIC_YCBCR {
        let desc = av_pix_fmt_desc_get(pix_fmt).ok_or(AVERROR_INVALIDDATA)?;
        if (desc.flags & AV_PIX_FMT_FLAG_RGB) != 0
            || (desc.flags & AV_PIX_FMT_FLAG_PLANAR) == 0
            || desc.nb_components < 3
        {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    // ff_set_dimensions (av_image_check_size2 with the default max_pixels)
    if st.width <= 0 || st.height <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    if i64::from(st.width) * i64::from(st.height) > i64::from(i32::MAX) {
        return Err(AVERROR_INVALIDDATA);
    }

    frame.width = st.width;
    frame.height = st.height;
    frame.format = pix_fmt;

    let linesizes = av_image_fill_linesizes(pix_fmt, st.width).map_err(|_| AVERROR_INVALIDDATA)?;
    let sizes = av_image_fill_plane_sizes(pix_fmt, st.height, &linesizes)
        .map_err(|_| AVERROR_INVALIDDATA)?;
    for i in 0..4 {
        if sizes[i] > 0 {
            let size = usize::try_from(sizes[i]).map_err(|_| AVERROR_INVALIDDATA)?;
            // Safety cap: a hostile header must not ask for an absurd allocation.
            if size > (1usize << 32) {
                return Err(AVERROR_INVALIDDATA);
            }
            frame.buf[i] = Some(AVBuffer::new(size));
            frame.linesize[i] = linesizes[i];
        }
    }
    if pix_fmt == AV_PIX_FMT_PAL8 {
        frame.linesize[1] = 1024;
        let create_gray_palette = matches!(key, 21 | 41) && !st.palette_is_set;
        let pal = frame.buf[1].as_mut().ok_or(AVERROR_INVALIDDATA)?.make_mut();
        if create_gray_palette {
            let n = 1u32 << st.bpp;
            for i in 0..n as usize {
                if i * 4 + 4 <= pal.len() {
                    let v = (0xFFu32 << 24) | (i as u32 * 255 / (n - 1)).wrapping_mul(0x0101_0101);
                    pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        } else {
            for i in 0..256 {
                pal[i * 4..i * 4 + 4].copy_from_slice(&st.palette[i].to_le_bytes());
            }
        }
    }

    Ok(1)
}

// ---------------------------------------------------------------------------
// Post-strip processing
// ---------------------------------------------------------------------------

fn apply_predictor2(
    data: &mut [u8],
    stride: usize,
    decoded_height: i32,
    ssize: usize,
    soff: usize,
    fmt: i32,
) {
    let le16 = matches!(
        fmt,
        AV_PIX_FMT_RGB48LE
            | AV_PIX_FMT_RGBA64LE
            | AV_PIX_FMT_GRAY16LE
            | AV_PIX_FMT_YA16LE
            | AV_PIX_FMT_GBRP16LE
            | AV_PIX_FMT_GBRAP16LE
    );
    let be16 = matches!(
        fmt,
        AV_PIX_FMT_RGB48BE
            | AV_PIX_FMT_RGBA64BE
            | AV_PIX_FMT_GRAY16BE
            | AV_PIX_FMT_YA16BE
            | AV_PIX_FMT_GBRP16BE
            | AV_PIX_FMT_GBRAP16BE
    );
    for r in 0..decoded_height.max(0) as usize {
        let row = r * stride;
        if row >= data.len() {
            break;
        }
        let row_end = ssize.min(data.len() - row);
        if le16 {
            let mut j = soff;
            while j + 1 < row_end {
                let a = u16::from_le_bytes([data[row + j], data[row + j + 1]]);
                let b = u16::from_le_bytes([data[row + j - soff], data[row + j - soff + 1]]);
                let v = a.wrapping_add(b);
                data[row + j..row + j + 2].copy_from_slice(&v.to_le_bytes());
                j += 2;
            }
        } else if be16 {
            let mut j = soff;
            while j + 1 < row_end {
                let a = u16::from_be_bytes([data[row + j], data[row + j + 1]]);
                let b = u16::from_be_bytes([data[row + j - soff], data[row + j - soff + 1]]);
                let v = a.wrapping_add(b);
                data[row + j..row + j + 2].copy_from_slice(&v.to_be_bytes());
                j += 2;
            }
        } else {
            for j in soff..row_end {
                data[row + j] = data[row + j].wrapping_add(data[row + j - soff]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_predictor3(
    data: &mut [u8],
    stride: usize,
    decoded_height: i32,
    ssize: usize,
    bpc: usize,
    group_size: usize,
    channels: usize,
    fmt: i32,
) {
    let is_le = fmt == AV_PIX_FMT_RGBF32LE || fmt == AV_PIX_FMT_RGBAF32LE;
    let is_be = fmt == AV_PIX_FMT_RGBF32BE || fmt == AV_PIX_FMT_RGBAF32BE;
    if !is_le && !is_be {
        return;
    }
    let mut tmp = vec![0u8; ssize];
    for r in 0..decoded_height.max(0) as usize {
        let row = r * stride;
        if row + ssize > data.len() {
            break;
        }
        for j in 0..channels {
            tmp[j] = data[row + j];
        }
        for j in channels..ssize {
            tmp[j] = data[row + j].wrapping_add(tmp[j - channels]);
        }
        for j in 0..group_size {
            for k in 0..bpc {
                let src_idx = if is_le {
                    (bpc - k - 1) * group_size + j
                } else {
                    k * group_size + j
                };
                if src_idx < tmp.len() && bpc * j + k < ssize {
                    data[row + bpc * j + k] = tmp[src_idx];
                }
            }
        }
    }
}

fn invert_plane(data: &mut [u8], stride: usize, height: i32, c: u32) {
    for r in 0..height.max(0) as usize {
        let row = r * stride;
        if row + stride > data.len() {
            break;
        }
        for j in 0..stride {
            data[row + j] = c.wrapping_sub(u32::from(data[row + j])) as u8;
        }
    }
}

fn separated_to_rgb8(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    width: usize,
    height: usize,
    fmt: i32,
) {
    let x = if fmt == AV_PIX_FMT_RGB0 { 4 } else { 5 };
    for r in 0..height {
        let row = r * stride;
        if row + stride > src.len() || row + stride > dst.len() {
            break;
        }
        for j in 0..width {
            let k = 255 - i32::from(src[row + x * j + 3]);
            let rr = (255 - i32::from(src[row + x * j])) * k;
            let gg = (255 - i32::from(src[row + x * j + 1])) * k;
            let bb = (255 - i32::from(src[row + x * j + 2])) * k;
            dst[row + 4 * j] = (rr * 257 >> 16) as u8;
            dst[row + 4 * j + 1] = (gg * 257 >> 16) as u8;
            dst[row + 4 * j + 2] = (bb * 257 >> 16) as u8;
            dst[row + 4 * j + 3] = if fmt == AV_PIX_FMT_RGBA {
                src[row + x * j + 4]
            } else {
                255
            };
        }
    }
}

fn separated_to_rgba64be(src: &[u8], dst: &mut [u8], stride: usize, width: usize, height: usize) {
    for r in 0..height {
        let row = r * stride;
        if row + stride > src.len() || row + stride > dst.len() {
            break;
        }
        for j in 0..width {
            let rb16 = |o: usize| -> u64 { u64::from(u16::from_be_bytes([src[o], src[o + 1]])) };
            let k = 65535 - rb16(row + 8 * j + 6);
            let rr = (65535 - rb16(row + 8 * j)) * k;
            let gg = (65535 - rb16(row + 8 * j + 2)) * k;
            let bb = (65535 - rb16(row + 8 * j + 4)) * k;
            let w = |v: u64| -> [u8; 2] { ((v * 65537 >> 32) as u16).to_be_bytes() };
            dst[row + 8 * j..row + 8 * j + 2].copy_from_slice(&w(rr));
            dst[row + 8 * j + 2..row + 8 * j + 4].copy_from_slice(&w(gg));
            dst[row + 8 * j + 4..row + 8 * j + 6].copy_from_slice(&w(bb));
            dst[row + 8 * j + 6..row + 8 * j + 8].copy_from_slice(&65535u16.to_be_bytes());
        }
    }
}

fn bayer_scale_white_level(
    data: &mut [u8],
    stride: usize,
    width: i32,
    height: i32,
    white_level: u32,
) {
    // C: uint16_t *dst; dst[j] (u16 units); dst += stride / 2 per row.
    for r in 0..height.max(0) as usize {
        let row = r * stride;
        for j in 0..width.max(0) as usize {
            let idx = row + j * 2;
            if idx + 1 >= data.len() {
                break;
            }
            let v = u16::from_le_bytes([data[idx], data[idx + 1]]);
            let scaled = (f32::from(v) / white_level as f32) * 65535.0;
            let out = scaled.min(65535.0) as u16;
            data[idx..idx + 2].copy_from_slice(&out.to_le_bytes());
        }
    }
}

// ---------------------------------------------------------------------------
// decode_frame
// ---------------------------------------------------------------------------

impl TiffState {
    fn decode_frame(&mut self, packet: &[u8], frame: &mut AVFrame) -> Result<(), i32> {
        let mut gb = Gb::new(packet);
        let mut le = false;
        let mut off = 0u32;
        tdecode_header(&mut gb, &mut le, &mut off)?;
        if off >= u32::MAX - 14 || packet.len() < off as usize + 14 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.le = le;

        self.tiff_type = TIFF_TYPE_TIFF;
        let mut last_off = 0u32;
        loop {
            // `again:`
            self.is_thumbnail = false;
            self.bppcount = 1;
            self.bpp = 1;
            self.photometric = TIFF_PHOTOMETRIC_NONE;
            self.compr = TIFF_RAW;
            self.fill_order = 0;
            self.white_level = 0;
            self.is_bayer = false;
            self.is_tiled = false;
            self.is_jpeg = false;
            self.cur_page = 0;
            self.last_tag = 0;
            self.stripsizesoff = 0;
            self.strippos = 0;

            gb.seek_set(off);
            let entries = gb.get_short(le);
            if gb.bytes_left() < entries as usize * 12 {
                return Err(AVERROR_INVALIDDATA);
            }
            for _ in 0..entries {
                self.decode_tag(&mut gb)?;
            }

            // Only the default `subimage`/`thumbnail`/`page` settings are
            // available: retry for the SubIFD when this IFD is a thumbnail.
            let retry_for_subifd = self.sub_ifd != 0 && self.is_thumbnail;
            if retry_for_subifd {
                off = self.sub_ifd;
                if off == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if off <= last_off {
                    return Err(AVERROR_INVALIDDATA);
                }
                last_off = off;
                if off >= u32::MAX - 14 || packet.len() < off as usize + 14 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.sub_ifd = 0;
                continue;
            }
            break;
        }

        if self.tiff_type != TIFF_TYPE_TIFF {
            // DNG / CinemaDNG processing (dng_blit, camera matrices, JPEG
            // tiles) is not ported.
            return Err(AVERROR_PATCHWELCOME);
        }

        if !self.is_tiled && self.strippos == 0 && self.stripoff == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let has_tile_bits = self.is_tiled
            || self.tile_byte_counts_offset != 0
            || self.tile_offsets_offset != 0
            || self.tile_width != 0
            || self.tile_length != 0;
        let has_strip_bits = self.strippos != 0
            || self.strips != 0
            || self.stripoff != 0
            || self.rps != 0
            || self.sot != 0
            || self.sstype != 0
            || self.stripsize != 0
            || self.stripsizesoff != 0;
        if has_tile_bits && has_strip_bits {
            // Tiled DNG is the only accepted mix upstream.
            return Err(AVERROR_INVALIDDATA);
        }
        if has_tile_bits && !has_strip_bits {
            // Upstream only decodes tiles for DNG; for a plain tiled TIFF its
            // strip loop would spin forever with rps == 0.
            return Err(AVERROR_PATCHWELCOME);
        }

        init_image(self, frame)?;

        if self.strips == 1 && self.stripsize == 0 {
            self.stripsize = packet.len().wrapping_sub(self.stripoff as usize) as i32;
        }
        let mut stripsizes = Gb::new(&[]);
        let mut stripdata = Gb::new(&[]);
        if self.stripsizesoff != 0 {
            if self.stripsizesoff as u32 as usize >= packet.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            stripsizes = Gb::new(&packet[self.stripsizesoff as usize..]);
        }
        if self.strippos != 0 {
            if self.strippos as u32 as usize >= packet.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            stripdata = Gb::new(&packet[self.strippos as usize..]);
        }
        if self.rps <= 0 || self.rps % self.subsampling[1] != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let planes = if self.planar { self.bppcount } else { 1 };
        for plane in 0..planes as usize {
            let stride0 = frame.linesize[plane] as usize;
            let mut stride = stride0;
            let mut five: Option<Vec<u8>> = None;
            if self.photometric == TIFF_PHOTOMETRIC_SEPARATED && frame.format == AV_PIX_FMT_RGBA {
                stride = stride * 5 / 4;
                let total = (self.height.max(0) as usize)
                    .checked_mul(stride)
                    .ok_or(AVERROR_INVALIDDATA)?;
                if total > (1usize << 32) {
                    return Err(AVERROR_INVALIDDATA);
                }
                five = Some(vec![0u8; total]);
            }

            let mut remaining = packet.len();
            let mut i: i32 = 0;
            while i < self.height {
                let ssize: u32 = if self.stripsizesoff != 0 {
                    stripsizes.tget(self.sstype, le)
                } else {
                    self.stripsize as u32
                };
                let soff: u32 = if self.strippos != 0 {
                    stripdata.tget(self.sot, le)
                } else {
                    self.stripoff as u32
                };
                if soff as u64 > packet.len() as u64
                    || ssize as u64 > packet.len() as u64 - soff as u64
                    || ssize as u64 > remaining as u64
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                remaining -= ssize as usize;
                let strip = &packet[soff as usize..soff as usize + ssize as usize];
                let lines = self.rps.min(self.height - i);
                let dst_off = i as usize * stride;
                let res = match five.as_mut() {
                    Some(f) => {
                        if dst_off + stride * lines.max(0) as usize <= f.len() {
                            tiff_unpack_strip(
                                self,
                                frame,
                                plane,
                                stride,
                                dst_off,
                                Some(&mut f[dst_off..]),
                                strip,
                                i,
                                lines,
                            )
                        } else {
                            Err(AVERROR_INVALIDDATA)
                        }
                    }
                    None => tiff_unpack_strip(
                        self, frame, plane, stride, dst_off, None, strip, i, lines,
                    ),
                };
                if let Err(e) = res {
                    // Default err_recognition keeps the partial frame for
                    // corrupt data; an unported feature is reported instead
                    // of silently returning a blank picture.
                    if e == AVERROR_PATCHWELCOME {
                        return Err(e);
                    }
                    break;
                }
                i += self.rps;
            }
            let decoded_height = i.min(self.height);

            // ---- predictor / photometric conversions ---------------------
            let mut plane_buf = frame.buf[plane].take();
            let has_five = five.is_some();
            {
                let data: &mut [u8] = match five.as_mut() {
                    Some(f) => f,
                    None => match plane_buf.as_mut() {
                        Some(b) => b.make_mut(),
                        None => &mut [],
                    },
                };
                if self.predictor == 2 {
                    if self.photometric == TIFF_PHOTOMETRIC_YCBCR {
                        frame.buf[plane] = plane_buf;
                        return Err(AVERROR_PATCHWELCOME);
                    }
                    let mut soff = (self.bpp >> 3) as usize;
                    if self.planar {
                        soff = (soff / self.bppcount as usize).max(1);
                    }
                    let ssize = self.width.max(0) as usize * soff;
                    apply_predictor2(data, stride, decoded_height, ssize, soff, frame.format);
                }
                if self.predictor == 3 {
                    let channels = if self.planar {
                        1
                    } else {
                        self.bppcount as usize
                    };
                    let mut soff = (self.bpp >> 3) as usize;
                    if self.planar {
                        soff = (soff / self.bppcount as usize).max(1);
                    }
                    let ssize = self.width.max(0) as usize * soff;
                    let bpc = (soff / self.bppcount as usize).max(1);
                    let group_size = self.width.max(0) as usize * channels;
                    apply_predictor3(
                        data,
                        stride,
                        decoded_height,
                        ssize,
                        bpc,
                        group_size,
                        channels,
                        frame.format,
                    );
                }
                if self.photometric == TIFF_PHOTOMETRIC_WHITE_IS_ZERO && !has_five {
                    let c = if frame.format == AV_PIX_FMT_PAL8 {
                        1u32.wrapping_shl(self.bpp).wrapping_sub(1)
                    } else {
                        255
                    };
                    invert_plane(data, stride, self.height, c);
                }
            }
            // CMYK conversions (source may be the five_planes scratch).
            if self.photometric == TIFF_PHOTOMETRIC_SEPARATED {
                if frame.format == AV_PIX_FMT_RGB0 || frame.format == AV_PIX_FMT_RGBA {
                    let width = frame.width.max(0) as usize;
                    let height = frame.height.max(0) as usize;
                    let src: Vec<u8> = match &five {
                        Some(f) => f.clone(),
                        None => plane_buf
                            .as_ref()
                            .map(|b| b.as_slice().to_vec())
                            .unwrap_or_default(),
                    };
                    if let Some(b) = plane_buf.as_mut() {
                        separated_to_rgb8(&src, b.make_mut(), stride, width, height, frame.format);
                    }
                } else if frame.format == AV_PIX_FMT_RGBA64BE {
                    let width = frame.width.max(0) as usize;
                    let height = frame.height.max(0) as usize;
                    let src: Vec<u8> = plane_buf
                        .as_ref()
                        .map(|b| b.as_slice().to_vec())
                        .unwrap_or_default();
                    if let Some(b) = plane_buf.as_mut() {
                        separated_to_rgba64be(&src, b.make_mut(), stride, width, height);
                    }
                }
            }
            frame.buf[plane] = plane_buf;
        }

        // FFSWAP(data[0], data[2]); FFSWAP(linesize); FFSWAP(data[0], data[1]);
        if self.planar && self.bppcount > 2 {
            frame.buf.swap(0, 2);
            frame.linesize.swap(0, 2);
            frame.buf.swap(0, 1);
            frame.linesize.swap(0, 1);
        }

        if self.is_bayer && self.white_level != 0 && self.bpp == 16 {
            let mut b = frame.buf[0].take();
            if let Some(buf) = b.as_mut() {
                bayer_scale_white_level(
                    buf.make_mut(),
                    frame.linesize[0] as usize,
                    frame.width,
                    frame.height,
                    self.white_level,
                );
            }
            frame.buf[0] = b;
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

/// TIFF decoder (one still image per packet, like the other image codecs).
pub struct TiffDecoder {
    st: TiffState,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
    done: bool,
}

impl TiffDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            st: TiffState::new(),
            queue: VecDeque::new(),
            flushed: false,
            par: None,
            done: false,
        }
    }

    fn decode_all(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut frame = AVFrame::new();
        self.st.decode_frame(data, &mut frame)?;
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_TIFF);
        par.width = frame.width;
        par.height = frame.height;
        par.format = frame.format;
        par.sample_aspect_ratio = self.st.sar;
        self.par = Some(par);
        Ok(frame)
    }
}

impl Default for TiffDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for TiffDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if self.done {
                    return Ok(());
                }
                let frame = self.decode_all(pkt.data())?;
                self.queue.push_back(frame);
                self.done = true;
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed || self.done {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.done = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_TIFF
    }

    fn name(&self) -> &'static str {
        "tiff"
    }
}

/// One-shot decode helper (tests/CLI).
pub fn decode_tiff(data: &[u8]) -> Result<AVFrame, i32> {
    let mut d = TiffDecoder::new();
    d.decode_all(data)
}

// ---------------------------------------------------------------------------
// Encoder (libavcodec/tiffenc.c)
//
// The encoder emits one complete little-endian ("II") classic TIFF per frame:
// the 8-byte header, the strip payloads, the out-of-line tag values, then the
// IFD whose offset is patched into the header at the end. Entries are the
// upstream set: SubFileType, Width, Height, BitsPerSample, Compression,
// PhotometricInterpretation, StripOffsets, SamplesPerPixel, RowsPerStrip,
// StripByteCounts, XResolution, YResolution, ResolutionUnit, Software
// (dropped with `bitexact`), ColorMap for PAL8, ExtraSamples for the alpha
// formats, and YCbCrSubSampling / YCbCrPositioning / ReferenceBlackWhite for
// the YUV formats.
//
// Supported pixel formats (upstream CODEC_PIXFMTS): RGB24, RGB48LE, PAL8,
// RGBA, RGBA64LE, GRAY8, GRAY8A, GRAY16LE, YA16LE, MONOBLACK, MONOWHITE and
// YUV420P/422P/440P/444P/410P/411P.
//
// Compressions: raw (1), LZW (5), Deflate (8) and PackBits (0x8005, the
// default). Raw, PackBits and LZW are byte-identical ports of the C code
// (LZW through libavcodec/lzwenc.c in FF_LZW_TIFF mode). The Deflate stream
// comes from the crate's own DEFLATE writer (`rustmpeg-bitstream`): FFmpeg
// calls the linked zlib, and this oracle build links zlib-ng
// ("1.3.2.zlib-ng", zlib-ng 2.3.90 devel), whose compressed output is an
// implementation detail of a third-party library - see the encoder test for
// the proof and the exact matches/mismatches. Our stream is a valid zlib
// stream that inflates to the exact strip payload.
//
// Not modelled: ICC profile and display-matrix frame side data (the
// `rustmpeg-util` AVFrame carries none), so those optional tags never appear.
// release/9.1 tiffenc.c has no predictor option (the predictor is decoder
// only); the AVOptions are `dpi` and `compression_algo`.
// ---------------------------------------------------------------------------

/// `AVERROR(EINVAL)`; tiffenc/pcxenc report unsupported input with it.
const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = -12;
/// `FF_INPUT_BUFFER_MIN_SIZE` used in the packet size estimate.
const FF_INPUT_BUFFER_MIN_SIZE: i64 = 16384;
const TIFF_MAX_ENTRY: usize = 32;
/// `LIBAVCODEC_IDENT` of FFmpeg 9.1 (libavcodec 63.24.100).
const LIBAVCODEC_IDENT: &[u8] = b"Lavc63.24.100";
/// `type_sizes2` from tiffenc.c (string size 1, unlike `type_sizes`).
const TYPE_SIZES2: [u8; 14] = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4];

// Tags written by the encoder that the decoder above never inspects.
// (TIFF_ORIENTATION 0x112 and TIFF_ICC_PROFILE would only be written from
// AVFrame side data, which rustmpeg's AVFrame does not carry.)
const TIFF_RES_UNIT: u32 = 0x128;
const TIFF_EXTRASAMPLES: u32 = 0x152;
const TIFF_YCBCR_POSITIONING: u32 = 0x213;
const TIFF_REFERENCE_BW: u32 = 0x214;
/// `AVCHROMA_LOC_TOPLEFT` (only value that emits YCbCrPositioning).
const AVCHROMA_LOC_TOPLEFT: i32 = 3;
/// `AV_PIX_FMT_GRAY8A` is an alias of `AV_PIX_FMT_YA8`.
const AV_PIX_FMT_GRAY8A: i32 = AV_PIX_FMT_YA8;

/// `av_get_bits_per_pixel` (libavutil/pixdesc.c).
fn av_get_bits_per_pixel(desc: &rustmpeg_util::PixDesc) -> u32 {
    let log2_pixels = desc.log2_chroma_w + desc.log2_chroma_h;
    let mut bits = 0i32;
    for c in 0..desc.nb_components as usize {
        let s = if c == 1 || c == 2 { 0 } else { log2_pixels };
        bits += desc.comp[c].depth << s;
    }
    (bits >> log2_pixels) as u32
}

// --- PackBits (libavcodec/rle.c) -------------------------------------------

/// `ff_rle_count_pixels` (identical to the SGI helper of rle.c).
fn ff_rle_count_pixels(start: &[u8], len: usize, bpp: usize, same: bool) -> usize {
    let mut count = 1usize;
    let max = 127.min(len);
    let mut pos = bpp;
    while count < max {
        // C: if (same != !memcmp(pos - bpp, pos, bpp)) -- !memcmp is 1 when
        // the pixels are equal.
        let eq = start[pos - bpp..pos] == start[pos..pos + bpp];
        if same != eq {
            if !same {
                // bpp == 1: 0 1 1 0 is more efficiently encoded as one raw
                // block; for larger bpp RLE is as good or better.
                if bpp == 1 && count + 1 < max && start[pos] != start[pos + 1] {
                    pos += bpp;
                    count += 1;
                    continue;
                }
                // let RLE take all identical pixels
                count -= 1;
            }
            break;
        }
        pos += bpp;
        count += 1;
    }
    count
}

/// `ff_rle_encode`; returns the bytes written or `None` (-1 in C).
#[allow(clippy::too_many_arguments)]
fn ff_rle_encode(
    out: &mut Vec<u8>,
    out_size: usize,
    ptr: &[u8],
    bpp: usize,
    w: usize,
    add_rep: i32,
    xor_rep: i32,
    add_raw: i32,
    xor_raw: i32,
) -> Option<usize> {
    let start = out.len();
    let mut x = 0usize;
    while x < w {
        let mut count = ff_rle_count_pixels(&ptr[x * bpp..], w - x, bpp, true);
        if count > 1 {
            if out.len() - start + bpp + 1 > out_size {
                return None;
            }
            out.push(((count as i32 ^ xor_rep) + add_rep) as u8);
            out.extend_from_slice(&ptr[x * bpp..x * bpp + bpp]);
        } else {
            count = ff_rle_count_pixels(&ptr[x * bpp..], w - x, bpp, false);
            if out.len() - start + bpp * count >= out_size {
                return None;
            }
            out.push(((count as i32 ^ xor_raw) + add_raw) as u8);
            out.extend_from_slice(&ptr[x * bpp..(x + count) * bpp]);
        }
        x += count;
    }
    Some(out.len() - start)
}

// --- LZW encoder (libavcodec/lzwenc.c, FF_LZW_TIFF, big-endian codes) ------

const LZW_HASH_SIZE: i32 = 16411;
const LZW_HASH_SHIFT: i32 = 6;
const LZW_PREFIX_EMPTY: i32 = -1;
const LZW_PREFIX_FREE: i32 = -2;

#[derive(Clone, Copy, Default)]
struct LzwEncCode {
    hash_prefix: i32,
    code: i32,
    suffix: u8,
}

/// `hash(head, add)`.
fn lzw_hash(head: i32, add: i32) -> usize {
    let mut head = head ^ (add << LZW_HASH_SHIFT);
    if head >= LZW_HASH_SIZE {
        head -= LZW_HASH_SIZE;
    }
    head as usize
}

/// `hashNext`.
fn lzw_hash_next(head: usize, offset: i32) -> usize {
    let mut head = head as i32 - offset;
    if head < 0 {
        head += LZW_HASH_SIZE;
    }
    head as usize
}

/// `hashOffset`.
fn lzw_hash_offset(head: usize) -> i32 {
    if head != 0 {
        LZW_HASH_SIZE - head as i32
    } else {
        1
    }
}

/// `LZWEncodeState` for the TIFF mode (MSB-first codes).
struct LzwEncoder {
    clear_code: i32,
    end_code: i32,
    tab: Vec<LzwEncCode>,
    tabsize: i32,
    bits: i32,
    maxcode: i32,
    output_bytes: i32,
    last_code: i32,
}

impl LzwEncoder {
    fn new() -> Self {
        Self {
            clear_code: 0,
            end_code: 0,
            tab: vec![LzwEncCode::default(); LZW_HASH_SIZE as usize],
            tabsize: 0,
            bits: 0,
            maxcode: 0,
            output_bytes: 0,
            last_code: 0,
        }
    }

    /// `ff_lzw_encode_init` (maxbits is always 12 here).
    fn init(&mut self, maxbits: i32) {
        self.clear_code = 256;
        self.end_code = 257;
        self.maxcode = 1 << maxbits;
        self.output_bytes = 0;
        self.last_code = LZW_PREFIX_EMPTY;
        self.bits = 9;
    }

    /// `writeCode` (little_endian = 0: plain `put_bits`).
    fn write_code(&self, pb: &mut PutBitContext, c: i32) {
        pb.put_bits(self.bits, c as u64);
    }

    /// `findCode`.
    fn find_code(&self, c: u8, hash_prefix: i32) -> usize {
        let mut h = lzw_hash(hash_prefix.max(0), i32::from(c));
        let hash_offset = lzw_hash_offset(h);
        while self.tab[h].hash_prefix != LZW_PREFIX_FREE {
            if self.tab[h].suffix == c && self.tab[h].hash_prefix == hash_prefix {
                return h;
            }
            h = lzw_hash_next(h, hash_offset);
        }
        h
    }

    /// `addCode`; FF_LZW_TIFF grows the code width one slot later than GIF.
    fn add_code(&mut self, c: u8, hash_prefix: i32, hash_code: usize) {
        self.tab[hash_code].code = self.tabsize;
        self.tab[hash_code].suffix = c;
        self.tab[hash_code].hash_prefix = hash_prefix;
        self.tabsize += 1;
        if self.tabsize >= 1 << self.bits {
            self.bits += 1;
        }
    }

    /// `clearTable`.
    fn clear_table(&mut self, pb: &mut PutBitContext) {
        self.write_code(pb, self.clear_code);
        self.bits = 9;
        for e in self.tab.iter_mut() {
            e.hash_prefix = LZW_PREFIX_FREE;
        }
        for i in 0..256 {
            let h = lzw_hash(0, i);
            self.tab[h].code = i;
            self.tab[h].suffix = i as u8;
            self.tab[h].hash_prefix = LZW_PREFIX_EMPTY;
        }
        self.tabsize = 258;
    }

    /// `writtenBytes`.
    fn written_bytes(&mut self, pb: &PutBitContext) -> i32 {
        let mut ret = pb.put_bytes_count(false);
        ret -= self.output_bytes;
        self.output_bytes += ret;
        ret
    }

    /// `ff_lzw_encode`. The C out-of-space guard (`insize * 3 >
    /// (bufsize - output_bytes) * 2`) only trips for very large images; the
    /// growable writer cannot run out of space, so it is omitted (same
    /// choice as the GIF encoder port).
    fn encode(&mut self, pb: &mut PutBitContext, input: &[u8]) -> i32 {
        if self.last_code == LZW_PREFIX_EMPTY {
            self.clear_table(pb);
        }
        for &c in input {
            let mut code = self.find_code(c, self.last_code);
            if self.tab[code].hash_prefix == LZW_PREFIX_FREE {
                self.write_code(pb, self.last_code);
                self.add_code(c, self.last_code, code);
                code = lzw_hash(0, i32::from(c));
            }
            self.last_code = self.tab[code].code;
            if self.tabsize >= self.maxcode - 1 {
                self.clear_table(pb);
            }
        }
        self.written_bytes(pb)
    }

    /// `ff_lzw_encode_flush`.
    fn flush(&mut self, pb: &mut PutBitContext) -> i32 {
        if self.last_code != -1 {
            self.write_code(pb, self.last_code);
        }
        self.write_code(pb, self.end_code);
        pb.flush_put_bits();
        self.last_code = -1;
        self.written_bytes(pb)
    }
}

// --- header/IFD writing helpers -------------------------------------------

/// `check_size`: would `need` more bytes overflow the C packet buffer?
fn tiff_check_size(packet_len: usize, buf_size: usize, need: u64) -> bool {
    (packet_len as u64) + need > buf_size as u64
}

/// `add_entry`: append one 12-byte IFD entry, spilling the value into the
/// packet (even-aligned) when it does not fit inline.
#[allow(clippy::too_many_arguments)]
fn tiff_add_entry(
    packet: &mut Vec<u8>,
    entries: &mut [u8],
    num_entries: &mut usize,
    buf_size: usize,
    tag: u32,
    type_: u32,
    count: usize,
    val: &[u8],
) -> Result<(), i32> {
    debug_assert!(*num_entries < TIFF_MAX_ENTRY);
    let off = 12 * *num_entries;
    let data_size = count * TYPE_SIZES2[type_ as usize] as usize;
    entries[off..off + 2].copy_from_slice(&(tag as u16).to_le_bytes());
    entries[off + 2..off + 4].copy_from_slice(&(type_ as u16).to_le_bytes());
    entries[off + 4..off + 8].copy_from_slice(&(count as u32).to_le_bytes());
    if TYPE_SIZES[type_ as usize] as usize * count <= 4 {
        // tnput(..., flip = 0): plain copy on a little-endian host.
        for i in 0..data_size {
            entries[off + 8 + i] = val[i];
        }
    } else {
        let padding = packet.len() & 1;
        if tiff_check_size(packet.len(), buf_size, (data_size + padding) as u64) {
            return Err(AVERROR_INVALIDDATA);
        }
        if padding != 0 {
            packet.push(0);
        }
        entries[off + 8..off + 12].copy_from_slice(&(packet.len() as u32).to_le_bytes());
        packet.extend_from_slice(&val[..data_size]);
    }
    *num_entries += 1;
    Ok(())
}

/// `add_entry1`.
fn tiff_add_entry1(
    packet: &mut Vec<u8>,
    entries: &mut [u8],
    num_entries: &mut usize,
    buf_size: usize,
    tag: u32,
    type_: u32,
    val: u32,
) -> Result<(), i32> {
    if type_ == AV_TIFF_SHORT {
        let w = val as u16;
        tiff_add_entry(
            packet,
            entries,
            num_entries,
            buf_size,
            tag,
            type_,
            1,
            &w.to_le_bytes(),
        )
    } else {
        tiff_add_entry(
            packet,
            entries,
            num_entries,
            buf_size,
            tag,
            type_,
            1,
            &val.to_le_bytes(),
        )
    }
}

/// `put_tiff_rational`: two native-endian 32-bit values (little-endian host).
fn tiff_add_rational(
    packet: &mut Vec<u8>,
    entries: &mut [u8],
    num_entries: &mut usize,
    buf_size: usize,
    tag: u32,
    val: [u32; 2],
) -> Result<(), i32> {
    let bytes = [val[0].to_le_bytes(), val[1].to_le_bytes()].concat();
    tiff_add_entry(
        packet,
        entries,
        num_entries,
        buf_size,
        tag,
        AV_TIFF_RATIONAL,
        1,
        &bytes,
    )
}

/// One row of plane 0, `need` bytes, honouring the frame linesize.
fn frame_row(frame: &AVFrame, y: usize, need: usize) -> Result<&[u8], i32> {
    let ls = frame.linesize[0];
    if ls <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let start = y.checked_mul(ls as usize).ok_or(AVERROR_INVALIDDATA)?;
    let plane = frame.plane(0);
    let end = start.checked_add(need).ok_or(AVERROR_INVALIDDATA)?;
    if end > plane.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(&plane[start..end])
}

/// `pack_yuv`: interleave one row group of a planar YUV frame.
fn pack_yuv(
    frame: &AVFrame,
    dst: &mut [u8],
    lnum: i32,
    width: i32,
    height: i32,
    subsampling: [u16; 2],
) -> Result<(), i32> {
    let sub_h = subsampling[0] as i32;
    let sub_v = subsampling[1] as i32;
    let w = (width - 1) / sub_h + 1;
    let (ly, lu, lv) = (frame.linesize[0], frame.linesize[1], frame.linesize[2]);
    if ly <= 0 || lu <= 0 || lv <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let yplane = frame.plane(0);
    let uplane = frame.plane(1);
    let vplane = frame.plane(2);
    let pu0 = (lnum / sub_v) as usize * lu as usize;
    let pv0 = (lnum / sub_v) as usize * lv as usize;
    let clamped = width % sub_h != 0 || height % sub_v != 0;
    let get = |plane: &[u8], off: usize| -> u8 { plane.get(off).copied().unwrap_or(0) };
    let mut pos = 0usize;
    let mut put = |v: u8| {
        if pos < dst.len() {
            dst[pos] = v;
        }
        pos += 1;
    };
    for i in 0..w {
        for j in 0..sub_v {
            for k in 0..sub_h {
                let yy = if clamped {
                    (lnum + j).min(height - 1).max(0)
                } else {
                    lnum + j
                };
                let xx = if clamped {
                    (i * sub_h + k).min(width - 1).max(0)
                } else {
                    i * sub_h + k
                };
                put(get(yplane, yy as usize * ly as usize + xx as usize));
            }
        }
        put(get(uplane, pu0 + i as usize));
        put(get(vplane, pv0 + i as usize));
    }
    Ok(())
}

/// TIFF encoder (`libavcodec/tiffenc.c`).
pub struct TiffEncoder {
    /// `dpi` AVOption (default 72).
    pub dpi: u32,
    /// `compression_algo` AVOption: `TIFF_PACKBITS` (0x8005) by default, or
    /// `TIFF_RAW` (1) / `TIFF_LZW` (5) / `TIFF_DEFLATE` (8).
    pub compression: u32,
    /// `AV_CODEC_FLAG_BITEXACT`: omit the Software tag.
    pub bitexact: bool,
    /// `avctx->chroma_sample_location` (only TOPLEFT is written).
    pub chroma_sample_location: i32,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    sar: AVRational,
    /// `TiffEncoderContext.entries` persists across frames in C (inline
    /// values only overwrite their first bytes).
    entries: [u8; TIFF_MAX_ENTRY * 12],
}

impl Default for TiffEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl TiffEncoder {
    /// Encoder with the upstream defaults (dpi 72, PackBits).
    #[must_use]
    pub fn new() -> Self {
        Self {
            dpi: 72,
            compression: TIFF_PACKBITS,
            bitexact: false,
            chroma_sample_location: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            sar: AVRational::new(0, 1),
            entries: [0u8; TIFF_MAX_ENTRY * 12],
        }
    }

    /// Encoder with an explicit `compression_algo` value.
    #[must_use]
    pub fn with_compression(compression: u32) -> Self {
        Self {
            compression,
            ..Self::new()
        }
    }

    /// `encode_strip` for the raw / PackBits paths (LZW and Deflate are
    /// handled by their own branches because they need bit-writer state).
    fn encode_strip(&self, dst: &mut Vec<u8>, src: &[u8], buf_size: usize) -> Result<usize, i32> {
        match self.compression {
            TIFF_RAW => {
                if tiff_check_size(dst.len(), buf_size, src.len() as u64) {
                    return Err(AVERROR_EINVAL);
                }
                dst.extend_from_slice(src);
                Ok(src.len())
            }
            TIFF_PACKBITS => {
                ff_rle_encode(dst, buf_size - dst.len(), src, 1, src.len(), 2, 0xff, -1, 0)
                    .ok_or(AVERROR_EINVAL)
            }
            _ => Err(AVERROR_EINVAL),
        }
    }

    /// `encode_frame`.
    fn encode_frame(&mut self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let width = self.width;
        let height = self.height;
        if width <= 0 || height <= 0 {
            return Err(AVERROR_EINVAL);
        }
        let desc = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_EINVAL)?;
        let bpp = av_get_bits_per_pixel(desc);
        let bpp_tab_size = desc.nb_components as usize;
        let mut bpp_tab = [0u16; 4];
        for i in 0..bpp_tab_size {
            bpp_tab[i] = desc.comp[i].depth as u16;
        }

        let mut subsampling = [1u16, 1u16];
        let mut is_yuv = false;
        let mut alpha = false;
        let photometric: i32 = match frame.format {
            x if x == AV_PIX_FMT_RGBA64LE || x == AV_PIX_FMT_RGBA => {
                alpha = true;
                TIFF_PHOTOMETRIC_RGB
            }
            x if x == AV_PIX_FMT_RGB48LE || x == AV_PIX_FMT_RGB24 => TIFF_PHOTOMETRIC_RGB,
            // GRAY8 falls through GRAY8A/YA16LE and GRAY16LE/MONOBLACK in C.
            x if x == AV_PIX_FMT_GRAY8 => TIFF_PHOTOMETRIC_BLACK_IS_ZERO,
            x if x == AV_PIX_FMT_GRAY8A || x == AV_PIX_FMT_YA16LE => {
                alpha = true;
                TIFF_PHOTOMETRIC_BLACK_IS_ZERO
            }
            x if x == AV_PIX_FMT_GRAY16LE || x == AV_PIX_FMT_MONOBLACK => {
                TIFF_PHOTOMETRIC_BLACK_IS_ZERO
            }
            x if x == AV_PIX_FMT_PAL8 => TIFF_PHOTOMETRIC_PALETTE,
            x if x == AV_PIX_FMT_MONOWHITE => TIFF_PHOTOMETRIC_WHITE_IS_ZERO,
            x if x == AV_PIX_FMT_YUV420P
                || x == AV_PIX_FMT_YUV422P
                || x == AV_PIX_FMT_YUV440P
                || x == AV_PIX_FMT_YUV444P
                || x == AV_PIX_FMT_YUV410P
                || x == AV_PIX_FMT_YUV411P =>
            {
                is_yuv = true;
                subsampling = [1 << desc.log2_chroma_w, 1 << desc.log2_chroma_h];
                TIFF_PHOTOMETRIC_YCBCR
            }
            _ => return Err(AVERROR_EINVAL),
        };

        // ICC profile side data is not modelled by the rustmpeg AVFrame.
        let icc_size: i64 = 0;

        // rows per strip: whole image for the stream compressions, else the
        // suggested 8 KB strip, rounded up to a multiple of the vertical
        // subsampling.
        let rps: i32 = {
            let rps = if self.compression == TIFF_DEFLATE
                || self.compression == TIFF_ADOBE_DEFLATE
                || self.compression == TIFF_LZW
            {
                height
            } else {
                ((8192 / (((width as i64 * bpp as i64) >> 3) + 1)).max(1)) as i32
            };
            ((rps - 1) / subsampling[1] as i32 + 1) * subsampling[1] as i32
        };
        let strips: u32 = ((height - 1) / rps + 1) as u32;
        if strips > i32::MAX as u32 / 4 {
            return Err(AVERROR_ENOMEM);
        }

        let bytes_per_row: i64 = (((width as i64 - 1) / subsampling[0] as i64 + 1)
            * bpp as i64
            * subsampling[0] as i64
            * subsampling[1] as i64
            + 7)
            >> 3;
        if bytes_per_row > i32::MAX as i64 {
            return Err(AVERROR_EINVAL);
        }
        if height as i64
            > (i64::MAX - FF_INPUT_BUFFER_MIN_SIZE - icc_size - i64::from(icc_size != 0))
                / (2 * bytes_per_row + 4)
        {
            return Err(AVERROR_EINVAL);
        }
        let packet_size: i64 = height as i64 * (2 * bytes_per_row + 4)
            + FF_INPUT_BUFFER_MIN_SIZE
            + icc_size
            + i64::from(icc_size != 0);
        let buf_size = packet_size as usize;

        let bpr = bytes_per_row as usize;
        let mut packet: Vec<u8> = Vec::new();
        packet.extend_from_slice(&[0x49, 0x49, 42, 0, 0, 0, 0, 0]);
        let mut strip_sizes = vec![0u32; strips as usize];
        let mut strip_offsets = vec![0u32; strips as usize];
        let mut yuv_line: Vec<u8> = if is_yuv { vec![0u8; bpr] } else { Vec::new() };

        if self.compression == TIFF_DEFLATE || self.compression == TIFF_ADOBE_DEFLATE {
            strip_offsets[0] = packet.len() as u32;
            let mut zbuf = vec![0u8; bpr * rps as usize];
            let mut zn = 0usize;
            let mut j: i32 = 0;
            while j < rps {
                if is_yuv {
                    pack_yuv(frame, &mut yuv_line, j, width, height, subsampling)?;
                    zbuf[zn..zn + bpr].copy_from_slice(&yuv_line[..bpr]);
                    j += subsampling[1] as i32 - 1;
                } else {
                    let row = frame_row(frame, j as usize, bpr)?;
                    zbuf[zn..zn + bpr].copy_from_slice(row);
                }
                zn += bpr;
                j += 1;
            }
            let comp = rustmpeg_bitstream::inflate::deflate_zlib_stored(&zbuf[..zn]);
            packet.extend_from_slice(&comp);
            strip_sizes[0] = (packet.len() - strip_offsets[0] as usize) as u32;
        } else if self.compression == TIFF_LZW {
            let mut lzw = LzwEncoder::new();
            let mut pb = PutBitContext::new();
            let mut i: i32 = 0;
            while i < height {
                let si = (i / rps) as usize;
                if strip_sizes[si] == 0 {
                    lzw.init(12);
                    pb = PutBitContext::new();
                    strip_offsets[si] = packet.len() as u32;
                }
                let ret = if is_yuv {
                    pack_yuv(frame, &mut yuv_line, i, width, height, subsampling)?;
                    lzw.encode(&mut pb, &yuv_line[..bpr])
                } else {
                    lzw.encode(&mut pb, frame_row(frame, i as usize, bpr)?)
                };
                strip_sizes[si] = strip_sizes[si].wrapping_add(ret as u32);
                if is_yuv {
                    i += subsampling[1] as i32 - 1;
                }
                // Upstream flushes only on these conditions (evaluated before
                // the for-loop increment), which for odd heights misses the
                // last partial strip - kept bug-for-bug.
                if i == height - 1 || i % rps == rps - 1 {
                    let ret = lzw.flush(&mut pb);
                    strip_sizes[si] = strip_sizes[si].wrapping_add(ret as u32);
                    packet.extend_from_slice(pb.output());
                }
                i += 1;
            }
        } else {
            let mut i: i32 = 0;
            while i < height {
                let si = (i / rps) as usize;
                if strip_sizes[si] == 0 {
                    strip_offsets[si] = packet.len() as u32;
                }
                let ret = if is_yuv {
                    pack_yuv(frame, &mut yuv_line, i, width, height, subsampling)?;
                    self.encode_strip(&mut packet, &yuv_line[..bpr], buf_size)?
                } else {
                    self.encode_strip(&mut packet, frame_row(frame, i as usize, bpr)?, buf_size)?
                };
                strip_sizes[si] = strip_sizes[si].wrapping_add(ret as u32);
                if is_yuv {
                    i += subsampling[1] as i32 - 1;
                }
                i += 1;
            }
        }

        let mut num_entries = 0usize;
        let mut entries = self.entries;
        tiff_add_entry1(
            &mut packet,
            &mut entries,
            &mut num_entries,
            buf_size,
            TIFF_SUBFILE,
            AV_TIFF_LONG,
            0,
        )?;
        tiff_add_entry1(
            &mut packet,
            &mut entries,
            &mut num_entries,
            buf_size,
            TIFF_WIDTH,
            AV_TIFF_LONG,
            width as u32,
        )?;
        tiff_add_entry1(
            &mut packet,
            &mut entries,
            &mut num_entries,
            buf_size,
            TIFF_HEIGHT,
            AV_TIFF_LONG,
            height as u32,
        )?;

        if bpp_tab_size != 0 {
            let bytes: Vec<u8> = bpp_tab.iter().flat_map(|v| v.to_le_bytes()).collect();
            tiff_add_entry(
                &mut packet,
                &mut entries,
                &mut num_entries,
                buf_size,
                TIFF_BPP,
                AV_TIFF_SHORT,
                bpp_tab_size,
                &bytes,
            )?;
        }

        tiff_add_entry1(
            &mut packet,
            &mut entries,
            &mut num_entries,
            buf_size,
            TIFF_COMPR,
            AV_TIFF_SHORT,
            self.compression,
        )?;
        tiff_add_entry1(
            &mut packet,
            &mut entries,
            &mut num_entries,
            buf_size,
            TIFF_PHOTOMETRIC,
            AV_TIFF_SHORT,
            photometric as u32,
        )?;

        let so: Vec<u8> = strip_offsets.iter().flat_map(|v| v.to_le_bytes()).collect();
        tiff_add_entry(
            &mut packet,
            &mut entries,
            &mut num_entries,
            buf_size,
            TIFF_STRIP_OFFS,
            AV_TIFF_LONG,
            strips as usize,
            &so,
        )?;

        if bpp_tab_size != 0 {
            tiff_add_entry1(
                &mut packet,
                &mut entries,
                &mut num_entries,
                buf_size,
                TIFF_SAMPLES_PER_PIXEL,
                AV_TIFF_SHORT,
                bpp_tab_size as u32,
            )?;
        }

        tiff_add_entry1(
            &mut packet,
            &mut entries,
            &mut num_entries,
            buf_size,
            TIFF_ROWSPERSTRIP,
            AV_TIFF_LONG,
            rps as u32,
        )?;

        let ss: Vec<u8> = strip_sizes.iter().flat_map(|v| v.to_le_bytes()).collect();
        tiff_add_entry(
            &mut packet,
            &mut entries,
            &mut num_entries,
            buf_size,
            TIFF_STRIP_SIZE,
            AV_TIFF_LONG,
            strips as usize,
            &ss,
        )?;

        let mut res = [self.dpi, 1u32];
        tiff_add_rational(
            &mut packet,
            &mut entries,
            &mut num_entries,
            buf_size,
            TIFF_XRES,
            res,
        )?;
        let sar = self.sar;
        if sar.num > 0 && sar.den > 0 {
            let y = av_mul_q(AVRational::new(self.dpi as i32, 1), sar);
            res = [y.num as u32, y.den as u32];
        }
        tiff_add_rational(
            &mut packet,
            &mut entries,
            &mut num_entries,
            buf_size,
            TIFF_YRES,
            res,
        )?;
        tiff_add_entry1(
            &mut packet,
            &mut entries,
            &mut num_entries,
            buf_size,
            TIFF_RES_UNIT,
            AV_TIFF_SHORT,
            2,
        )?;

        if !self.bitexact {
            let mut sw = LIBAVCODEC_IDENT.to_vec();
            sw.push(0);
            tiff_add_entry(
                &mut packet,
                &mut entries,
                &mut num_entries,
                buf_size,
                TIFF_SOFTWARE_NAME,
                AV_TIFF_STRING,
                sw.len(),
                &sw,
            )?;
        }

        if frame.format == AV_PIX_FMT_PAL8 {
            let pal = frame.plane(1);
            if pal.len() < 1024 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut p = [0u16; 768];
            for i in 0..256 {
                let rgb = u32::from_le_bytes(pal[i * 4..i * 4 + 4].try_into().unwrap());
                p[i] = (((rgb >> 16) & 0xff) * 257) as u16;
                p[i + 256] = (((rgb >> 8) & 0xff) * 257) as u16;
                p[i + 512] = ((rgb & 0xff) * 257) as u16;
            }
            let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
            tiff_add_entry(
                &mut packet,
                &mut entries,
                &mut num_entries,
                buf_size,
                TIFF_PAL,
                AV_TIFF_SHORT,
                768,
                &bytes,
            )?;
        }
        if alpha {
            tiff_add_entry1(
                &mut packet,
                &mut entries,
                &mut num_entries,
                buf_size,
                TIFF_EXTRASAMPLES,
                AV_TIFF_SHORT,
                2,
            )?;
        }
        if is_yuv {
            let refbw: [u32; 12] = [15, 1, 235, 1, 128, 1, 240, 1, 128, 1, 240, 1];
            let sub: Vec<u8> = subsampling.iter().flat_map(|v| v.to_le_bytes()).collect();
            tiff_add_entry(
                &mut packet,
                &mut entries,
                &mut num_entries,
                buf_size,
                TIFF_YCBCR_SUBSAMPLING,
                AV_TIFF_SHORT,
                2,
                &sub,
            )?;
            if self.chroma_sample_location == AVCHROMA_LOC_TOPLEFT {
                tiff_add_entry1(
                    &mut packet,
                    &mut entries,
                    &mut num_entries,
                    buf_size,
                    TIFF_YCBCR_POSITIONING,
                    AV_TIFF_SHORT,
                    2,
                )?;
            }
            let rb: Vec<u8> = refbw.iter().flat_map(|v| v.to_le_bytes()).collect();
            tiff_add_entry(
                &mut packet,
                &mut entries,
                &mut num_entries,
                buf_size,
                TIFF_REFERENCE_BW,
                AV_TIFF_RATIONAL,
                6,
                &rb,
            )?;
        }

        // write offset to dir
        let ifd_offset = packet.len() as u32;
        packet[4..8].copy_from_slice(&ifd_offset.to_le_bytes());

        if tiff_check_size(packet.len(), buf_size, 6 + (num_entries * 12) as u64) {
            return Err(AVERROR_EINVAL);
        }
        packet.extend_from_slice(&(num_entries as u16).to_le_bytes());
        packet.extend_from_slice(&entries[..num_entries * 12]);
        packet.extend_from_slice(&0u32.to_le_bytes());

        self.entries = entries;
        Ok(packet)
    }
}

impl Encoder for TiffEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // The C encode_frame rejects bad dimensions; storing them here keeps
        // `open` total for the Rust send/receive API.
        self.width = par.width;
        self.height = par.height;
        self.sar = par.sample_aspect_ratio;
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = self.encode_frame(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_TIFF
    }

    fn name(&self) -> &'static str {
        "tiff"
    }
}

// ---------------------------------------------------------------------------
// Tests (synthetic files; the oracle differential lives in
// tests/oracle_tiff.rs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a little-endian classic TIFF with the given IFD entries.
    struct TiffBuilder {
        ifd: Vec<(u16, u16, u32, [u8; 4])>,
        extra: Vec<(usize, Vec<u8>)>,
    }

    impl TiffBuilder {
        fn new() -> Self {
            Self {
                ifd: Vec::new(),
                extra: Vec::new(),
            }
        }

        fn tag_short(&mut self, tag: u16, v: u16) {
            let mut b = [0u8; 4];
            b[..2].copy_from_slice(&v.to_le_bytes());
            self.ifd.push((tag, 3, 1, b));
        }

        fn tag_long(&mut self, tag: u16, v: u32) {
            self.ifd.push((tag, 4, 1, v.to_le_bytes()));
        }

        fn tag_data(&mut self, tag: u16, type_: u16, count: u32, payload: &[u8]) {
            self.ifd.push((tag, type_, count, [0u8; 4]));
            let idx = self.ifd.len() - 1;
            self.extra.push((idx, payload.to_vec()));
        }

        fn finish(mut self, pixels: &[u8]) -> Vec<u8> {
            let mut out = vec![0u8; 8];
            out[0] = b'I';
            out[1] = b'I';
            out[2] = 42;
            out[3] = 0;
            out.extend_from_slice(pixels);
            for (idx, payload) in &self.extra {
                self.ifd[*idx].3 = (out.len() as u32).to_le_bytes();
                out.extend_from_slice(payload);
            }
            // Real TIFF writers emit tags in ascending order and the decoder
            // enforces it; payload offsets are already baked in above.
            self.ifd.sort_by_key(|e| e.0);
            let ifd_off = out.len() as u32;
            out[4..8].copy_from_slice(&ifd_off.to_le_bytes());
            out.extend_from_slice(&(self.ifd.len() as u16).to_le_bytes());
            for (tag, type_, count, value) in &self.ifd {
                out.extend_from_slice(&tag.to_le_bytes());
                out.extend_from_slice(&type_.to_le_bytes());
                out.extend_from_slice(&count.to_le_bytes());
                out.extend_from_slice(value);
            }
            out.extend_from_slice(&0u32.to_le_bytes()); // next IFD
            out
        }
    }

    fn gray_tiff(width: u16, height: u16, rows_per_strip: u32, pixels: &[u8]) -> Vec<u8> {
        let mut b = TiffBuilder::new();
        b.tag_long(TIFF_WIDTH as u16, u32::from(width));
        b.tag_long(TIFF_HEIGHT as u16, u32::from(height));
        b.tag_short(TIFF_BPP as u16, 8);
        b.tag_short(TIFF_COMPR as u16, TIFF_RAW as u16);
        b.tag_short(TIFF_PHOTOMETRIC as u16, 1);
        b.tag_long(TIFF_STRIP_OFFS as u16, 8);
        b.tag_long(TIFF_ROWSPERSTRIP as u16, rows_per_strip);
        b.tag_long(TIFF_STRIP_SIZE as u16, pixels.len() as u32);
        b.tag_short(TIFF_SAMPLES_PER_PIXEL as u16, 1);
        b.finish(pixels)
    }

    #[test]
    fn gray8_single_strip() {
        let pixels = [0u8, 1, 2, 3, 4, 5];
        let tif = gray_tiff(3, 2, 2, &pixels);
        let f = decode_tiff(&tif).unwrap();
        assert_eq!((f.width, f.height, f.format), (3, 2, AV_PIX_FMT_GRAY8));
        assert_eq!(f.plane(0), &pixels[..]);
    }

    #[test]
    fn gray8_multi_strip() {
        // 3x4, 2 rows per strip: two strips, each 6 bytes.
        let pixels = [10u8, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25];
        let mut b = TiffBuilder::new();
        b.tag_long(TIFF_WIDTH as u16, 3);
        b.tag_long(TIFF_HEIGHT as u16, 4);
        b.tag_short(TIFF_BPP as u16, 8);
        b.tag_short(TIFF_COMPR as u16, TIFF_RAW as u16);
        b.tag_short(TIFF_PHOTOMETRIC as u16, 1);
        b.tag_data(
            TIFF_STRIP_OFFS as u16,
            AV_TIFF_LONG as u16,
            2,
            &[8u32.to_le_bytes(), 14u32.to_le_bytes()].concat(),
        );
        b.tag_long(TIFF_ROWSPERSTRIP as u16, 2);
        b.tag_data(
            TIFF_STRIP_SIZE as u16,
            AV_TIFF_LONG as u16,
            2,
            &[6u32.to_le_bytes(), 6u32.to_le_bytes()].concat(),
        );
        b.tag_short(TIFF_SAMPLES_PER_PIXEL as u16, 1);
        let tif = b.finish(&pixels);
        let f = decode_tiff(&tif).unwrap();
        assert_eq!(f.plane(0), &pixels[..]);
    }

    #[test]
    fn packbits_runs_and_literals() {
        // PackBits: literal run of 4 bytes then repeat 0xAA x 5
        // (control byte for n repeats is -(n-1) = -4 -> 0xFC).
        let packed = [3u8, 1, 2, 3, 4, 0xFC, 0xAA];
        let mut b = TiffBuilder::new();
        b.tag_long(TIFF_WIDTH as u16, 9);
        b.tag_long(TIFF_HEIGHT as u16, 1);
        b.tag_short(TIFF_BPP as u16, 8);
        b.tag_short(TIFF_COMPR as u16, TIFF_PACKBITS as u16);
        b.tag_short(TIFF_PHOTOMETRIC as u16, 1);
        b.tag_long(TIFF_STRIP_OFFS as u16, 8);
        b.tag_long(TIFF_ROWSPERSTRIP as u16, 1);
        b.tag_long(TIFF_STRIP_SIZE as u16, packed.len() as u32);
        b.tag_short(TIFF_SAMPLES_PER_PIXEL as u16, 1);
        let tif = b.finish(&packed);
        let f = decode_tiff(&tif).unwrap();
        assert_eq!(
            f.plane(0),
            &[1u8, 2, 3, 4, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA][..]
        );
    }

    #[test]
    fn lzw_msb_first_roundtrip() {
        // Hand-encoded TIFF LZW: 9-bit MSB-first codes.
        // clear(256), 'a'(97), 'b'(98), 'c'(99), end(257)
        let codes: [u32; 5] = [256, 97, 98, 99, 257];
        let mut bits: u64 = 0;
        let mut nbits = 0;
        for c in codes {
            bits = (bits << 9) | u64::from(c);
            nbits += 9;
        }
        let pad = (8 - nbits % 8) % 8;
        bits <<= pad;
        nbits += pad;
        let bytes: Vec<u8> = (0..nbits / 8)
            .map(|i| ((bits >> (nbits - 8 * (i + 1))) & 0xFF) as u8)
            .collect();
        let mut b = TiffBuilder::new();
        b.tag_long(TIFF_WIDTH as u16, 3);
        b.tag_long(TIFF_HEIGHT as u16, 1);
        b.tag_short(TIFF_BPP as u16, 8);
        b.tag_short(TIFF_COMPR as u16, TIFF_LZW as u16);
        b.tag_short(TIFF_PHOTOMETRIC as u16, 1);
        b.tag_long(TIFF_STRIP_OFFS as u16, 8);
        b.tag_long(TIFF_ROWSPERSTRIP as u16, 1);
        b.tag_long(TIFF_STRIP_SIZE as u16, bytes.len() as u32);
        b.tag_short(TIFF_SAMPLES_PER_PIXEL as u16, 1);
        let tif = b.finish(&bytes);
        let f = decode_tiff(&tif).unwrap();
        assert_eq!(f.plane(0), b"abc");
    }

    #[test]
    fn palette_4bit_expands() {
        // 4-bit palette image 3x1, packed bytes 0x12 0x30, 16-entry palette.
        let mut pal = Vec::new();
        for i in 0..16u16 {
            pal.extend_from_slice(&(i << 12).to_le_bytes()); // R (16-bit)
        }
        for i in 0..16u16 {
            pal.extend_from_slice(&((15 - i) << 12).to_le_bytes()); // G
        }
        for _ in 0..16u16 {
            pal.extend_from_slice(&0u16.to_le_bytes()); // B
        }
        let mut b = TiffBuilder::new();
        b.tag_long(TIFF_WIDTH as u16, 3);
        b.tag_long(TIFF_HEIGHT as u16, 1);
        b.tag_short(TIFF_BPP as u16, 4);
        b.tag_short(TIFF_COMPR as u16, TIFF_RAW as u16);
        b.tag_short(TIFF_PHOTOMETRIC as u16, 3);
        b.tag_long(TIFF_STRIP_OFFS as u16, 8);
        b.tag_long(TIFF_ROWSPERSTRIP as u16, 1);
        b.tag_long(TIFF_STRIP_SIZE as u16, 2);
        b.tag_short(TIFF_SAMPLES_PER_PIXEL as u16, 1);
        b.tag_data(TIFF_PAL as u16, AV_TIFF_SHORT as u16, 48, &pal);
        let tif = b.finish(&[0x12, 0x30]);
        let f = decode_tiff(&tif).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8);
        assert_eq!(f.plane(0), &[1u8, 2, 3][..]);
        // palette entries are LE32 0xFFRRGGBB words -> memory [B, G, R, 0xFF]
        assert_eq!(f.plane(1)[0..4], [0u8, 0xF0, 0, 0xFF]);
        assert_eq!(f.plane(1)[4..8], [0u8, 0xE0, 0x10, 0xFF]);
    }

    #[test]
    fn horizontal_predictor() {
        // 3x2 gray, predictor 2: rows are delta-coded.
        // row0: 10, 5, 5 -> 10, 15, 20 ; row1: 1, 1, 1 -> 1, 2, 3
        let pixels = [10u8, 5, 5, 1, 1, 1];
        let mut b = TiffBuilder::new();
        b.tag_long(TIFF_WIDTH as u16, 3);
        b.tag_long(TIFF_HEIGHT as u16, 2);
        b.tag_short(TIFF_BPP as u16, 8);
        b.tag_short(TIFF_COMPR as u16, TIFF_RAW as u16);
        b.tag_short(TIFF_PHOTOMETRIC as u16, 1);
        b.tag_long(TIFF_STRIP_OFFS as u16, 8);
        b.tag_long(TIFF_ROWSPERSTRIP as u16, 2);
        b.tag_long(TIFF_STRIP_SIZE as u16, pixels.len() as u32);
        b.tag_short(TIFF_SAMPLES_PER_PIXEL as u16, 1);
        b.tag_short(TIFF_PREDICTOR as u16, 2);
        let tif = b.finish(&pixels);
        let f = decode_tiff(&tif).unwrap();
        assert_eq!(f.plane(0), &[10u8, 15, 20, 1, 2, 3][..]);
    }

    #[test]
    fn rejects_bad_header_and_truncated() {
        assert_eq!(decode_tiff(b"II").unwrap_err(), AVERROR_INVALIDDATA);
        assert_eq!(
            decode_tiff(b"XX\x2a\0\0\0\0\0").unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // BigTIFF header (magic 43) - upstream ff_tdecode_header rejects it.
        assert_eq!(
            decode_tiff(b"II\x2b\0\x08\0\0\0\x10\0\0\0\0\0\0\0").unwrap_err(),
            AVERROR_INVALIDDATA
        );
        let tif = gray_tiff(3, 2, 2, &[0; 6]);
        // Truncating inside the IFD entries must be rejected; dropping only
        // the trailing next-IFD offset is still decodable (as in C).
        assert_eq!(
            decode_tiff(&tif[..tif.len() - 20]).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        assert!(decode_tiff(&tif[..tif.len() - 4]).is_ok());
    }

    fn gray_tiff_with_compr(compr: u16) -> Vec<u8> {
        let mut b = TiffBuilder::new();
        b.tag_long(TIFF_WIDTH as u16, 4);
        b.tag_long(TIFF_HEIGHT as u16, 1);
        b.tag_short(TIFF_BPP as u16, 8);
        b.tag_short(TIFF_COMPR as u16, compr);
        b.tag_short(TIFF_PHOTOMETRIC as u16, 1);
        b.tag_long(TIFF_STRIP_OFFS as u16, 8);
        b.tag_long(TIFF_ROWSPERSTRIP as u16, 1);
        b.tag_long(TIFF_STRIP_SIZE as u16, 4);
        b.tag_short(TIFF_SAMPLES_PER_PIXEL as u16, 1);
        b.finish(&[0u8; 4])
    }

    #[test]
    fn unsupported_features_error_cleanly() {
        // JPEG and LZMA are not ported (CCITT fax is, via faxcompr.rs).
        for compr in [
            TIFF_JPEG as u16,
            TIFF_NEWJPEG as u16,
            TIFF_LZMA as u16,
        ] {
            assert_eq!(
                decode_tiff(&gray_tiff_with_compr(compr)).unwrap_err(),
                AVERROR_PATCHWELCOME,
                "compression {compr}"
            );
        }
        // CCITT fax now decodes: a 4x1 strip of zero bytes decodes to the
        // reference line pattern (upstream continues after a line error
        // when err_recognition has no AV_EF_EXPLODE), so it must not be a
        // PATCHWELCOME anymore.
        for compr in [TIFF_CCITT_RLE as u16, TIFF_G3 as u16, TIFF_G4 as u16] {
            assert!(
                decode_tiff(&gray_tiff_with_compr(compr)).is_ok(),
                "compression {compr}"
            );
        }
        // DNG images are not ported.
        let mut b = TiffBuilder::new();
        b.tag_long(TIFF_WIDTH as u16, 4);
        b.tag_long(TIFF_HEIGHT as u16, 1);
        b.tag_short(TIFF_BPP as u16, 8);
        b.tag_short(TIFF_COMPR as u16, TIFF_RAW as u16);
        b.tag_short(TIFF_PHOTOMETRIC as u16, 1);
        b.tag_long(TIFF_STRIP_OFFS as u16, 8);
        b.tag_long(TIFF_ROWSPERSTRIP as u16, 1);
        b.tag_long(TIFF_STRIP_SIZE as u16, 4);
        b.tag_short(TIFF_SAMPLES_PER_PIXEL as u16, 1);
        b.tag_data(DNG_VERSION as u16, AV_TIFF_BYTE as u16, 4, &[1, 4, 0, 0]);
        assert_eq!(
            decode_tiff(&b.finish(&[0u8; 4])).unwrap_err(),
            AVERROR_PATCHWELCOME
        );
    }

    #[test]
    fn monob_and_white_is_zero_inversion() {
        // 8x1, 1-bit. Photometric 0 (white is zero) inverts the byte.
        let raw = [0b1010_0000u8];
        let tif = {
            let mut b = TiffBuilder::new();
            b.tag_long(TIFF_WIDTH as u16, 8);
            b.tag_long(TIFF_HEIGHT as u16, 1);
            b.tag_short(TIFF_BPP as u16, 1);
            b.tag_short(TIFF_COMPR as u16, TIFF_RAW as u16);
            b.tag_short(TIFF_PHOTOMETRIC as u16, 0);
            b.tag_long(TIFF_STRIP_OFFS as u16, 8);
            b.tag_long(TIFF_ROWSPERSTRIP as u16, 1);
            b.tag_long(TIFF_STRIP_SIZE as u16, 1);
            b.tag_short(TIFF_SAMPLES_PER_PIXEL as u16, 1);
            b.finish(&raw)
        };
        let f = decode_tiff(&tif).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_MONOBLACK);
        assert_eq!(f.plane(0), &[0b0101_1111u8][..]);
    }

    #[test]
    fn pal8_1bit_expands_to_indices() {
        // 5x1, 1-bit palette image: packed 0b10101000 -> indices 1,0,1,0,1.
        let mut pal = Vec::new();
        pal.extend_from_slice(&[0u16, 0xFFFF].map(|v| v.to_le_bytes()).concat()); // R
        pal.extend_from_slice(&[0u16, 0].map(|v| v.to_le_bytes()).concat()); // G
        pal.extend_from_slice(&[0u16, 0].map(|v| v.to_le_bytes()).concat()); // B
        let mut b = TiffBuilder::new();
        b.tag_long(TIFF_WIDTH as u16, 5);
        b.tag_long(TIFF_HEIGHT as u16, 1);
        b.tag_short(TIFF_BPP as u16, 1);
        b.tag_short(TIFF_COMPR as u16, TIFF_RAW as u16);
        b.tag_short(TIFF_PHOTOMETRIC as u16, 3);
        b.tag_long(TIFF_STRIP_OFFS as u16, 8);
        b.tag_long(TIFF_ROWSPERSTRIP as u16, 1);
        b.tag_long(TIFF_STRIP_SIZE as u16, 1);
        b.tag_short(TIFF_SAMPLES_PER_PIXEL as u16, 1);
        b.tag_data(TIFF_PAL as u16, AV_TIFF_SHORT as u16, 6, &pal);
        let tif = b.finish(&[0b1010_1000]);
        let f = decode_tiff(&tif).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8);
        assert_eq!(&f.plane(0)[..5], &[1u8, 0, 1, 0, 1][..]);
        assert_eq!(f.plane(1)[0..4], [0u8, 0, 0, 0xFF]);
        assert_eq!(f.plane(1)[4..8], [0u8, 0, 0xFF, 0xFF]);
    }

    #[test]
    fn bayer16_white_level_scaling() {
        // 4x2 RGGB 16-bit Bayer with WhiteLevel 0x4000: exact f32 maths.
        let pixels: [u16; 8] = [0x4000, 0x2000, 0x1000, 0, 0x4000, 0x2000, 0x1000, 0];
        let bytes: Vec<u8> = pixels.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut b = TiffBuilder::new();
        b.tag_long(TIFF_WIDTH as u16, 4);
        b.tag_long(TIFF_HEIGHT as u16, 2);
        b.tag_short(TIFF_BPP as u16, 16);
        b.tag_short(TIFF_COMPR as u16, TIFF_RAW as u16);
        b.tag_short(TIFF_PHOTOMETRIC as u16, TIFF_PHOTOMETRIC_CFA as u16);
        b.tag_long(TIFF_STRIP_OFFS as u16, 8);
        b.tag_long(TIFF_ROWSPERSTRIP as u16, 2);
        b.tag_long(TIFF_STRIP_SIZE as u16, bytes.len() as u32);
        b.tag_short(TIFF_SAMPLES_PER_PIXEL as u16, 1);
        b.tag_data(
            TIFF_CFA_PATTERN as u16,
            AV_TIFF_SHORT as u16,
            4,
            &[0u16, 1, 1, 2].map(|v| v.to_le_bytes()).concat(),
        );
        b.tag_long(DNG_WHITE_LEVEL as u16, 0x4000);
        let tif = b.finish(&bytes);
        let f = decode_tiff(&tif).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_BAYER_RGGB16LE);
        let out: Vec<u16> = f
            .plane(0)
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(&out[..4], &[65535u16, 32767, 16383, 0][..]);
        assert_eq!(&out[4..8], &[65535u16, 32767, 16383, 0][..]);
    }
}
