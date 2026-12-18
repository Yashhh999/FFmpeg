//! JPEG XL header parser — port of `libavcodec/jpegxl_parse.c`
//! (`ff_jpegxl_parse_codestream_header` and
//! `ff_jpegxl_collect_codestream_header`).
//!
//! The codestream header is a little-endian bitstream (`BITSTREAM_READER_LE`)
//! read in checked mode.

// Literal constants from the JXL spec and C casts of bounded values.
#![allow(
    clippy::unreadable_literal,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_util::AVERROR_INVALIDDATA;
use rustmpeg_util::error::AVERROR_BUFFER_TOO_SMALL;

/// `FF_JPEGXL_CODESTREAM_SIGNATURE_LE`.
pub const FF_JPEGXL_CODESTREAM_SIGNATURE_LE: u32 = 0x0AFF;
/// `FF_JPEGXL_CONTAINER_SIGNATURE_BE`.
pub const FF_JPEGXL_CONTAINER_SIGNATURE_BE: u32 = 0x0000_000C;

pub const JPEGXL_CT_ALPHA: u32 = 0;
pub const JPEGXL_CT_SPOT_COLOR: u32 = 2;
pub const JPEGXL_CT_BLACK: u32 = 4;
pub const JPEGXL_CT_CFA: u32 = 5;

pub const JPEGXL_CS_RGB: i32 = 0;
pub const JPEGXL_CS_GRAY: i32 = 1;
pub const JPEGXL_CS_XYB: i32 = 2;

pub const JPEGXL_WP_D65: i32 = 1;
pub const JPEGXL_WP_CUSTOM: i32 = 2;

pub const JPEGXL_PR_SRGB: i32 = 1;
pub const JPEGXL_PR_CUSTOM: i32 = 2;

pub const JPEGXL_TR_SRGB: i32 = 13;
pub const JPEGXL_TR_LINEAR: i32 = 8;
/// `JPEGXL_TR_GAMMA = 1 << 24` (added to enum transfer functions).
pub const JPEGXL_TR_GAMMA: i32 = 1 << 24;

/// `FFJXLMetadata`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JxlMetadata {
    pub width: u32,
    pub height: u32,
    pub coded_width: u32,
    pub coded_height: u32,
    pub bit_depth: i32,
    pub have_alpha: i32,
    pub alpha_associated: i32,
    /// Offset, in bits, of the animation header (zero if not animated).
    pub animation_offset: i32,
    pub timebase: (i32, i32),
    pub csp: i32,
    pub wp: i32,
    pub primaries: i32,
    pub trc: i32,
    pub xyb_encoded: i32,
    pub have_icc_profile: i32,
    pub have_timecodes: i32,
    pub num_extra_channels: u32,
}

/// LE `get_bits()`.
#[inline]
fn get_bits(gb: &mut GetBitContext<'_>, n: i32) -> u32 {
    gb.get_bits_le(n)
}

/// LE `get_bits1()`.
#[inline]
fn get_bits1(gb: &mut GetBitContext<'_>) -> u32 {
    gb.get_bits_le(1)
}

/// LE `get_bits_long()`.
#[inline]
fn get_bits_long(gb: &mut GetBitContext<'_>, n: i32) -> u32 {
    gb.get_bits_le(n)
}

/// `jxl_u32()`: read a `U32(c_i + u(u_i))`.
#[allow(clippy::too_many_arguments)]
fn jxl_u32(
    gb: &mut GetBitContext<'_>,
    c0: u32,
    c1: u32,
    c2: u32,
    c3: u32,
    u0: u32,
    u1: u32,
    u2: u32,
    u3: u32,
) -> u32 {
    let constants = [c0, c1, c2, c3];
    let ubits = [u0, u1, u2, u3];
    let choice = get_bits(gb, 2) as usize;
    let mut ret = constants[choice];
    if ubits[choice] != 0 {
        ret = ret.wrapping_add(get_bits_long(gb, ubits[choice] as i32));
    }
    ret
}

/// `jxl_enum()`.
fn jxl_enum(gb: &mut GetBitContext<'_>) -> u32 {
    jxl_u32(gb, 0, 1, 2, 18, 0, 0, 4, 6)
}

/// `jxl_u64()`.
fn jxl_u64(gb: &mut GetBitContext<'_>) -> u64 {
    let mut shift: u32 = 12;
    match get_bits(gb, 2) {
        1 => 1 + u64::from(get_bits(gb, 4)),
        2 => 17 + u64::from(get_bits(gb, 8)),
        3 => {
            let mut r = u64::from(get_bits(gb, 12));
            while get_bits1(gb) != 0 {
                if shift < 60 {
                    r |= u64::from(get_bits(gb, 8)) << shift;
                    shift += 8;
                } else {
                    r |= u64::from(get_bits(gb, 4)) << shift;
                    break;
                }
            }
            r
        }
        _ => 0,
    }
}

/// `jpegxl_width_from_ratio()`.
fn jpegxl_width_from_ratio(height: u32, ratio: i32) -> u32 {
    let height64 = u64::from(height);
    match ratio {
        1 => height,
        2 => ((height64 * 12) / 10) as u32,
        3 => ((height64 * 4) / 3) as u32,
        4 => ((height64 * 3) / 2) as u32,
        5 => ((height64 * 16) / 9) as u32,
        6 => ((height64 * 5) / 4) as u32,
        7 => (height64 * 2) as u32,
        _ => 0,
    }
}

/// `jpegxl_read_size_header()`.
fn jpegxl_read_size_header(
    gb: &mut GetBitContext<'_>,
    meta: Option<&mut JxlMetadata>,
    validate: i32,
) -> Result<(), i32> {
    let mut width;
    let height;
    if get_bits1(gb) != 0 {
        // small size header
        height = (get_bits(gb, 5) + 1) << 3;
        width = jpegxl_width_from_ratio(height, get_bits(gb, 3) as i32);
        if width == 0 {
            width = (get_bits(gb, 5) + 1) << 3;
        }
    } else {
        // large size header
        height = 1u32.wrapping_add(jxl_u32(gb, 0, 0, 0, 0, 9, 13, 18, 30));
        width = jpegxl_width_from_ratio(height, get_bits(gb, 3) as i32);
        if width == 0 {
            width = 1u32.wrapping_add(jxl_u32(gb, 0, 0, 0, 0, 9, 13, 18, 30));
        }
    }
    if validate != 0
        && (width > (1 << 18)
            || height > (1 << 18)
            || (width >> 4).wrapping_mul(height >> 4) > (1 << 20))
    {
        return Err(AVERROR_INVALIDDATA);
    }
    if let Some(meta) = meta {
        meta.width = width;
        meta.coded_width = width;
        meta.height = height;
        meta.coded_height = height;
    }
    Ok(())
}

/// `jpegxl_read_preview_header()`.
fn jpegxl_read_preview_header(gb: &mut GetBitContext<'_>, validate: i32) -> Result<(), i32> {
    let mut width;
    let height;
    if get_bits1(gb) != 0 {
        // coded height and width divided by eight
        height = jxl_u32(gb, 16, 32, 1, 33, 0, 0, 5, 9).wrapping_shl(3);
        width = jpegxl_width_from_ratio(height, get_bits(gb, 3) as i32);
        if width == 0 {
            width = jxl_u32(gb, 16, 32, 1, 33, 0, 0, 5, 9).wrapping_shl(3);
        }
    } else {
        // full height and width coded
        height = jxl_u32(gb, 1, 65, 321, 1345, 6, 8, 10, 12);
        width = jpegxl_width_from_ratio(height, get_bits(gb, 3) as i32);
        if width == 0 {
            width = jxl_u32(gb, 1, 65, 321, 1345, 6, 8, 10, 12);
        }
    }
    if validate != 0 && (width > 4096 || height > 4096) {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `jpegxl_get_bit_depth()`.
fn jpegxl_get_bit_depth(gb: &mut GetBitContext<'_>, meta: Option<&mut JxlMetadata>) {
    let bit_depth;
    if get_bits1(gb) != 0 {
        // float samples
        bit_depth = jxl_u32(gb, 32, 16, 24, 1, 0, 0, 0, 6) as i32; // mantissa
        gb.skip_bits_long(4); // exponent
    } else {
        // integer samples
        bit_depth = jxl_u32(gb, 8, 10, 12, 1, 0, 0, 0, 6) as i32;
    }
    if let Some(meta) = meta {
        meta.bit_depth = bit_depth;
    }
}

/// `jpegxl_read_extra_channel_info()`.
fn jpegxl_read_extra_channel_info(
    gb: &mut GetBitContext<'_>,
    meta: Option<&mut JxlMetadata>,
    validate: i32,
) -> Result<(), i32> {
    let default_alpha = get_bits1(gb);
    let mut alpha_associated = 0;
    let ch_type: u32;
    let mut name_len: u32 = 0;

    if default_alpha == 0 {
        let t = jxl_enum(gb);
        if validate != 0 && t > 63 {
            return Err(AVERROR_INVALIDDATA); // enum types cannot be 64+
        }
        if validate != 0 && validate < 10 && t == JPEGXL_CT_BLACK {
            return Err(AVERROR_INVALIDDATA);
        }
        jpegxl_get_bit_depth(gb, None);
        jxl_u32(gb, 0, 3, 4, 1, 0, 0, 0, 3); // dim-shift
        // max of name_len is 1071 = 48 + 2^10 - 1
        name_len = 8u32.wrapping_mul(jxl_u32(gb, 0, 0, 16, 48, 0, 4, 5, 10));
        ch_type = t;
    } else {
        ch_type = JPEGXL_CT_ALPHA;
    }

    // C compares `int get_bits_left()` with `uint32_t name_len`: the int is
    // converted to unsigned, so a negative bits_left never triggers this.
    if (gb.bits_left() as u32) < name_len {
        return Err(AVERROR_BUFFER_TOO_SMALL);
    }

    // skip over the name
    gb.skip_bits_long(name_len as i32);

    if default_alpha == 0 && ch_type == JPEGXL_CT_ALPHA {
        alpha_associated = get_bits1(gb) as i32;
    }

    if ch_type == JPEGXL_CT_SPOT_COLOR {
        gb.skip_bits_long(16 * 4);
    }

    if ch_type == JPEGXL_CT_CFA {
        jxl_u32(gb, 1, 0, 3, 19, 0, 2, 4, 8);
    }

    if let Some(meta) = meta {
        if ch_type == JPEGXL_CT_ALPHA {
            meta.have_alpha = 1;
            meta.alpha_associated = alpha_associated;
        }
    }
    Ok(())
}

/// `jpegxl_skip_extensions()`.
fn jpegxl_skip_extensions(gb: &mut GetBitContext<'_>) -> Result<(), i32> {
    let extensions = jxl_u64(gb);
    let mut extensions_len: u64 = 0;

    if gb.bits_left() <= 0 {
        return Err(AVERROR_BUFFER_TOO_SMALL);
    }
    if extensions == 0 {
        return Ok(());
    }
    for i in 0..64 {
        if extensions & (1u64 << i) != 0 {
            extensions_len = extensions_len.wrapping_add(jxl_u64(gb));
        }
        if gb.bits_left() <= 0 {
            return Err(AVERROR_BUFFER_TOO_SMALL);
        }
    }
    // C: int bits_left converted to uint64_t in the comparison.
    if extensions_len > i32::MAX as u64 || (gb.bits_left() as i64 as u64) <= extensions_len {
        return Err(AVERROR_BUFFER_TOO_SMALL);
    }
    gb.skip_bits_long(extensions_len as i32);
    Ok(())
}

/// Inner parse; `meta` is always provided (the public wrapper copies in/out).
fn parse_codestream_header(buf: &[u8], meta: &mut JxlMetadata, validate: i32) -> Result<i32, i32> {
    // `init_get_bits8` rejects buffers larger than INT_MAX/8 bits.
    if buf.len() > i32::MAX as usize / 8 {
        return Err(-22); // AVERROR(EINVAL)
    }
    let mut gb = GetBitContext::init_get_bits(buf);

    let mut extra_fields = 0;
    let mut xyb_encoded = 1;
    let mut have_icc_profile = 0;
    let mut animation_offset = 0;
    let mut have_timecodes = 0;

    let mut primaries: i32 = JPEGXL_PR_SRGB;
    let mut trc: i32 = JPEGXL_TR_SRGB + (1 << 24);
    let mut white_point: i32 = JPEGXL_WP_D65;
    let mut color_space: i32 = JPEGXL_CS_RGB;
    let mut tb = (0i32, 0i32);
    let mut num_extra_channels: u32 = 0;

    if get_bits(&mut gb, 16) != FF_JPEGXL_CODESTREAM_SIGNATURE_LE && validate != 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    jpegxl_read_size_header(&mut gb, Some(meta), validate)?;

    let all_default = get_bits1(&mut gb);
    if all_default == 0 {
        extra_fields = get_bits1(&mut gb) as i32;
    }

    if extra_fields != 0 {
        let orientation = get_bits(&mut gb, 3);
        if orientation > 3 {
            std::mem::swap(&mut meta.width, &mut meta.height);
        }

        // intrinsic size: any size header here is valid, but as it is
        // variable length we have to read it
        if get_bits1(&mut gb) != 0 {
            jpegxl_read_size_header(&mut gb, None, 0)?;
        }

        // preview header
        if get_bits1(&mut gb) != 0 {
            jpegxl_read_preview_header(&mut gb, 0)?;
        }

        // animation header
        if get_bits1(&mut gb) != 0 {
            animation_offset = gb.get_bits_count();
            tb.1 = jxl_u32(&mut gb, 100, 1000, 1, 1, 0, 0, 10, 30) as i32;
            tb.0 = jxl_u32(&mut gb, 1, 1001, 1, 1, 0, 0, 8, 10) as i32;
            jxl_u32(&mut gb, 0, 0, 0, 0, 0, 3, 16, 32);
            have_timecodes = get_bits1(&mut gb) as i32;
        }
    }

    if animation_offset != 0 {
        meta.animation_offset = animation_offset;
        meta.timebase = tb;
        meta.have_timecodes = have_timecodes;
    }

    if gb.bits_left() <= 0 {
        return Err(AVERROR_BUFFER_TOO_SMALL);
    }

    if all_default == 0 {
        jpegxl_get_bit_depth(&mut gb, Some(meta));

        // modular_16bit_buffers must equal 1
        if get_bits1(&mut gb) == 0 && validate != 0 && validate < 10 {
            return Err(AVERROR_INVALIDDATA);
        }

        num_extra_channels = jxl_u32(&mut gb, 0, 1, 2, 1, 0, 0, 4, 12);
        if num_extra_channels > 4 && validate != 0 && validate < 10 {
            return Err(AVERROR_INVALIDDATA);
        }
        for _ in 0..num_extra_channels {
            jpegxl_read_extra_channel_info(&mut gb, Some(meta), validate)?;
            if gb.bits_left() <= 0 {
                return Err(AVERROR_BUFFER_TOO_SMALL);
            }
        }

        xyb_encoded = get_bits1(&mut gb) as i32;

        // color encoding bundle
        if get_bits1(&mut gb) == 0 {
            have_icc_profile = get_bits1(&mut gb) as i32;
            color_space = jxl_enum(&mut gb) as i32;
            if color_space > 63 && validate != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if have_icc_profile == 0 {
                if color_space != JPEGXL_CS_XYB {
                    white_point = jxl_enum(&mut gb) as i32;
                    if white_point > 63 && validate != 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if white_point == JPEGXL_WP_CUSTOM {
                        // ux and uy values
                        jxl_u32(&mut gb, 0, 524288, 1048576, 2097152, 19, 19, 20, 21);
                        jxl_u32(&mut gb, 0, 524288, 1048576, 2097152, 19, 19, 20, 21);
                    }
                    if color_space != JPEGXL_CS_GRAY {
                        // primaries
                        primaries = jxl_enum(&mut gb) as i32;
                        if primaries > 63 && validate != 0 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if primaries == JPEGXL_PR_CUSTOM {
                            // ux/uy values for r,g,b
                            for _ in 0..6 {
                                jxl_u32(&mut gb, 0, 524288, 1048576, 2097152, 19, 19, 20, 21);
                                if gb.bits_left() <= 0 {
                                    return Err(AVERROR_BUFFER_TOO_SMALL);
                                }
                            }
                        }
                    }
                }

                // transfer characteristics
                if get_bits1(&mut gb) != 0 {
                    // gamma
                    trc = get_bits(&mut gb, 24) as i32;
                } else {
                    // transfer function
                    trc = jxl_enum(&mut gb) as i32;
                    if trc > 63 && validate != 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    trc += 1 << 24;
                }

                // rendering intent
                if jxl_enum(&mut gb) > 63 && validate != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }

        // tone mapping bundle
        if extra_fields != 0 && get_bits1(&mut gb) == 0 {
            gb.skip_bits_long(16 + 16 + 1 + 16);
        }

        jpegxl_skip_extensions(&mut gb)?;
    }

    meta.xyb_encoded = xyb_encoded;
    meta.have_icc_profile = have_icc_profile;
    meta.csp = color_space;
    meta.primaries = primaries;
    meta.wp = white_point;
    meta.trc = trc;
    if meta.bit_depth == 0 {
        meta.bit_depth = 8;
    }
    meta.num_extra_channels = num_extra_channels;

    // default transform
    if get_bits1(&mut gb) == 0 {
        // opsin inverse matrix
        if xyb_encoded != 0 && get_bits1(&mut gb) == 0 {
            gb.skip_bits_long(16 * 16);
        }
        // cw_mask and default weights
        if get_bits1(&mut gb) != 0 {
            gb.skip_bits_long(16 * 15);
        }
        if get_bits1(&mut gb) != 0 {
            gb.skip_bits_long(16 * 55);
        }
        if get_bits1(&mut gb) != 0 {
            gb.skip_bits_long(16 * 210);
        }
    }

    if have_icc_profile == 0 {
        let bits_remaining = 7 - ((gb.get_bits_count() - 1) & 0x7);
        if bits_remaining != 0 && get_bits(&mut gb, bits_remaining) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    if gb.bits_left() < 0 {
        return Err(AVERROR_BUFFER_TOO_SMALL);
    }

    Ok(gb.get_bits_count())
}

/// `ff_jpegxl_parse_codestream_header()`: returns the number of bits
/// consumed, or an `AVERROR`.
pub fn ff_jpegxl_parse_codestream_header(
    buf: &[u8],
    meta: Option<&mut JxlMetadata>,
    validate: i32,
) -> Result<i32, i32> {
    let mut m = meta.as_deref().cloned().unwrap_or_default();
    let ret = parse_codestream_header(buf, &mut m, validate);
    if let Some(out) = meta {
        *out = m;
    }
    ret
}

/// `ff_jpegxl_collect_codestream_header()`: copies as much of the codestream
/// into `buffer` as possible. Returns bytes consumed from the input (may be
/// greater than `input.len()` when the input doesn't end on a box boundary).
pub fn ff_jpegxl_collect_codestream_header(
    input: &[u8],
    buffer: &mut [u8],
    copied: &mut i32,
) -> Result<i32, i32> {
    let buflen = buffer.len() as i32;
    let mut pos: i64 = 0;
    let mut p = 0usize; // bytestream2 position in `input`
    let mut last_box = false;

    loop {
        let mut head_size: i32 = 8;
        if input.len() - p < 8 {
            return Err(AVERROR_BUFFER_TOO_SMALL);
        }
        let mut size = u64::from(u32::from_be_bytes([
            input[p],
            input[p + 1],
            input[p + 2],
            input[p + 3],
        ]));
        let tag = u32::from_le_bytes([input[p + 4], input[p + 5], input[p + 6], input[p + 7]]);
        p += 8;

        if size == 1 {
            if input.len() - p < 8 {
                return Err(AVERROR_BUFFER_TOO_SMALL);
            }
            size = u64::from_be_bytes([
                input[p],
                input[p + 1],
                input[p + 2],
                input[p + 3],
                input[p + 4],
                input[p + 5],
                input[p + 6],
                input[p + 7],
            ]);
            p += 8;
            head_size = 16;
        }
        // invalid ISOBMFF size
        if size != 0 && size <= head_size as u64 {
            return Err(AVERROR_INVALIDDATA);
        }
        if size != 0 {
            size -= head_size as u64;
        }

        if tag == u32::from_le_bytes(*b"jxlp") {
            if input.len() - p < 4 {
                return Err(AVERROR_BUFFER_TOO_SMALL);
            }
            let idx = u32::from_be_bytes([input[p], input[p + 1], input[p + 2], input[p + 3]]);
            p += 4;
            if idx >= 0x8000_0000 {
                last_box = true;
            }
            if size != 0 {
                if size <= 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                size -= 4;
            }
        }
        if tag == u32::from_le_bytes(*b"jxlc") {
            last_box = true;
        }

        // size = 0 means "until EOF"; set it to the remaining probe size.
        if size == 0 {
            size = (input.len() - p) as u64;
        } else {
            pos += (size + head_size as u64) as i64;
        }

        if tag == u32::from_le_bytes(*b"jxlc") || tag == u32::from_le_bytes(*b"jxlp") {
            // C: `if (size > buflen - *copied)` with int converted to u64.
            let room = buflen.wrapping_sub(*copied) as i64 as u64;
            if size > room {
                size = room;
            }
            let n = (size as usize).min(input.len() - p);
            let dst_start = *copied as usize;
            let dst_end = dst_start.saturating_add(n).min(buffer.len());
            let copy_n = dst_end.saturating_sub(dst_start);
            if copy_n > 0 {
                buffer[dst_start..dst_start + copy_n].copy_from_slice(&input[p..p + copy_n]);
            }
            *copied = copied.wrapping_add(copy_n as i32);
            p += copy_n;
        } else {
            // bytestream2_skip clamps to the input.
            let skip = (size as usize).min(input.len() - p);
            p += skip;
        }
        if last_box || input.len() - p == 0 || *copied >= buflen {
            break;
        }
    }

    Ok(pos.min(i32::MAX as i64) as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncated_header_never_panics() {
        for len in 0..64 {
            let buf = [0u8; 64];
            let _ = ff_jpegxl_parse_codestream_header(&buf[..len], None, 1);
            let _ = ff_jpegxl_parse_codestream_header(&buf[..len], None, 0);
        }
    }

    #[test]
    fn collect_truncated_never_panics() {
        for len in 0..24 {
            let buf = [0u8; 24];
            let mut out = [0u8; 16];
            let mut copied = 0;
            let _ = ff_jpegxl_collect_codestream_header(&buf[..len], &mut out, &mut copied);
        }
    }

    #[test]
    fn collect_single_box() {
        // 20-byte jxlc box containing 8 payload bytes.
        let mut input = Vec::new();
        input.extend_from_slice(&20u32.to_be_bytes());
        input.extend_from_slice(b"jxlc");
        input.extend_from_slice(b"01234567");
        let mut out = [0u8; 16];
        let mut copied = 0;
        let consumed = ff_jpegxl_collect_codestream_header(&input, &mut out, &mut copied).unwrap();
        assert_eq!(consumed, 20);
        assert_eq!(copied, 8);
        assert_eq!(&out[..8], b"01234567");
    }
}
