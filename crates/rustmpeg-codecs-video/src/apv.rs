//! APV (Advanced Professional Video) decoder - literal port of
//! `libavcodec/apv_decode.c`, `libavcodec/apv_entropy.c`,
//! `libavcodec/apv_dsp.c` and the APV syntax of `libavcodec/cbs_apv.c`
//! (FFmpeg release/9.1).
//!
//! The CodedBitstream layer is folded into a direct parser
//! ([`parse_pbu`]): the access-unit signature/PBU framing, the frame header
//! (frame info, colour description, quantization matrix, tile info) and the
//! per-tile headers are read in the same order and with the same range
//! checks as the CBS syntax template. Tile payloads are zero-copy slices of
//! the packet.
//!
//! Deliberate differences from upstream:
//! - Only the primary-frame PBU is decoded; auxiliary PBUs (metadata,
//!   non-primary/preview/depth/alpha frames, access-unit info, filler) are
//!   skipped. Metadata side data (MDCV/CLL) is not attached to the frame.
//! - The entropy errors abort the frame instead of honouring
//!   `AV_CODEC_FLAG_OUTPUT_CORRUPT`.
//! - All reads are bounds-checked; a truncated packet returns an error and
//!   never panics.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_APV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

/// `APV_SIGNATURE` = `MKBETAG('a','P','v','1')`.
pub const APV_SIGNATURE: u32 = 0x6150_7631;

// PBU types (apv.h).
pub const APV_PBU_PRIMARY_FRAME: u8 = 1;
pub const APV_PBU_NON_PRIMARY_FRAME: u8 = 2;
pub const APV_PBU_PREVIEW_FRAME: u8 = 25;
pub const APV_PBU_DEPTH_FRAME: u8 = 26;
pub const APV_PBU_ALPHA_FRAME: u8 = 27;
pub const APV_PBU_ACCESS_UNIT_INFORMATION: u8 = 65;
pub const APV_PBU_METADATA: u8 = 66;
pub const APV_PBU_FILLER: u8 = 67;

// Format parameters (apv.h).
pub const APV_MAX_NUM_COMP: usize = 4;
pub const APV_MB_WIDTH: usize = 16;
pub const APV_MB_HEIGHT: usize = 16;
pub const APV_TR_SIZE: usize = 8;

// Chroma formats (apv.h).
pub const APV_CHROMA_FORMAT_400: u32 = 0;
pub const APV_CHROMA_FORMAT_422: u32 = 2;
pub const APV_CHROMA_FORMAT_444: u32 = 3;
pub const APV_CHROMA_FORMAT_4444: u32 = 4;

// Coefficient limits (apv.h).
pub const APV_MIN_TRANS_COEFF: i32 = -32768;
pub const APV_MAX_TRANS_COEFF: i32 = 32767;

// Tile limits (apv.h).
pub const APV_MAX_TILE_COLS: usize = 20;
pub const APV_MAX_TILE_ROWS: usize = 20;

/// `APV_VLC_LUT_BITS` (apv_decode.h).
pub const APV_VLC_LUT_BITS: u32 = 9;
/// `APV_VLC_LUT_SIZE`.
pub const APV_VLC_LUT_SIZE: usize = 1 << APV_VLC_LUT_BITS;

/// `ff_zigzag_direct` (mathtables.c), shared from the CAVS tables.
use crate::cavs_tables::ZIGZAG_DIRECT as ff_zigzag_direct;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// `av_log2()`: floor(log2(v)), and 0 for v == 0 (ff_log2_tab[0] == 0).
#[inline]
fn av_log2(v: u32) -> u32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros()
    }
}

/// `av_zero_extend(x, p)` = `x & ((1 << p) - 1)`.
#[inline]
fn av_zero_extend(x: u32, p: u32) -> u32 {
    if p == 0 {
        0
    } else if p >= 32 {
        x
    } else {
        x & ((1u32 << p) - 1)
    }
}

/// `av_clip()`.
#[inline]
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_clip_uintp2()`.
#[inline]
fn av_clip_uintp2(a: i32, p: i32) -> u16 {
    if a & !((1i32 << p) - 1) != 0 {
        if a < 0 {
            0
        } else {
            ((1i32 << p) - 1) as u16
        }
    } else {
        a as u16
    }
}

// ---------------------------------------------------------------------------
// VLC look-up tables (apv_entropy.c)
// ---------------------------------------------------------------------------

/// `APVSingleVLCLUTEntry`.
#[derive(Clone, Copy, Default)]
pub struct ApvSingleVlcLutEntry {
    pub result: u16,
    pub consume: u8,
    pub more: u8,
}

/// `APVMultiVLCLUTEntry`.
#[derive(Clone, Copy, Default)]
pub struct ApvMultiVlcLutEntry {
    pub count: u8,
    pub k_run: u8,
    pub k_level_0: u8,
    pub k_level_1: u8,
    pub run: [u8; 2],
    pub level: [i16; 2],
    pub offset: [u8; 4],
}

/// `APVVLCLUT`.
pub struct ApvVlcLut {
    pub single_lut: [[ApvSingleVlcLutEntry; APV_VLC_LUT_SIZE]; 6],
    pub run_first_lut: [[[ApvMultiVlcLutEntry; APV_VLC_LUT_SIZE]; 5]; 3],
    pub level_first_lut: [[[ApvMultiVlcLutEntry; APV_VLC_LUT_SIZE]; 5]; 3],
}

impl ApvVlcLut {
    fn new() -> Self {
        Self {
            single_lut: [[ApvSingleVlcLutEntry::default(); APV_VLC_LUT_SIZE]; 6],
            run_first_lut: [[[ApvMultiVlcLutEntry::default(); APV_VLC_LUT_SIZE]; 5]; 3],
            level_first_lut: [[[ApvMultiVlcLutEntry::default(); APV_VLC_LUT_SIZE]; 5]; 3],
        }
    }
}

/// `apv_read_vlc()`.
type ApvSingleLut = [[ApvSingleVlcLutEntry; APV_VLC_LUT_SIZE]; 6];

/// `apv_read_vlc()`.
#[inline]
fn apv_read_vlc(gbc: &mut GetBitContext, k_param: u32, single_lut: &ApvSingleLut) -> u32 {
    let next_bits = gbc.show_bits(APV_VLC_LUT_BITS as i32);
    let ent = &single_lut[k_param as usize][next_bits as usize];

    if ent.more != 0 {
        gbc.skip_bits(i32::from(ent.consume));

        let next_bits = gbc.show_bits(16);
        let leading_zeroes = 15 - av_log2(next_bits);

        if leading_zeroes == 0 {
            // Can only happen at the end of the buffer; return an
            // invalid code to propagate as an error.
            return APV_MAX_TRANS_COEFF as u32 + 1;
        }

        gbc.skip_bits((leading_zeroes + 1) as i32);

        (2u32 << k_param)
            + ((1u32 << leading_zeroes) - 1) * (1u32 << k_param)
            + gbc.get_bits((leading_zeroes + k_param) as i32)
    } else {
        gbc.skip_bits(i32::from(ent.consume));
        u32::from(ent.result)
    }
}

/// `ff_apv_entropy_build_decode_lut()`.
pub fn ff_apv_entropy_build_decode_lut(decode_lut: &mut ApvVlcLut) {
    let code_len = APV_VLC_LUT_BITS;
    let lut_size = APV_VLC_LUT_SIZE as u32;

    // Build the single-symbol VLC table.
    for k in 0..=5u32 {
        for code in 0..lut_size {
            let ent = &mut decode_lut.single_lut[k as usize][code as usize];
            let first_bit = code & (1 << (code_len - 1));
            let mut remaining_bits = code ^ first_bit;

            if first_bit != 0 {
                ent.consume = (1 + k) as u8;
                ent.result = (remaining_bits >> (code_len - k - 1)) as u16;
                ent.more = 0;
            } else {
                let second_bit = code & (1 << (code_len - 2));
                remaining_bits ^= second_bit;

                if second_bit != 0 {
                    let bits_left = code_len - 2;
                    let first_set = bits_left - av_log2(remaining_bits);
                    let last_bits = first_set - 1 + k;

                    if first_set + last_bits <= bits_left {
                        // Whole code fits here.
                        ent.consume = (2 + first_set + last_bits) as u8;
                        ent.result = ((2u32 << k)
                            + (((1u32 << (first_set - 1)) - 1) << k)
                            + ((code >> (bits_left - first_set - last_bits))
                                & ((1u32 << last_bits) - 1)))
                            as u16;
                        ent.more = 0;
                    } else {
                        // Need to read more, collapse to default.
                        ent.consume = 2;
                        ent.more = 1;
                    }
                } else {
                    ent.consume = (2 + k) as u8;
                    ent.result = ((1u32 << k) + (remaining_bits >> (code_len - k - 2))) as u16;
                    ent.more = 0;
                }
            }
        }
    }

    // Build the multi-symbol VLC table.
    let single_lut = &decode_lut.single_lut;
    for start_run in 0..=2usize {
        for start_level in 0..=4usize {
            for code in 0..lut_size {
                let mut buffer = [0u8; 16];
                // put_bits(&pbc, APV_VLC_LUT_BITS, code); flush_put_bits()
                // 9 bits MSB-first followed by zero padding.
                buffer[0] = (code >> 1) as u8;
                buffer[1] = ((code & 1) << 7) as u8;

                let run_first_buffer = buffer;
                let level_first_buffer = buffer;

                let mut k_run = start_run as u32;
                let mut k_level = start_level as u32;

                {
                    let ent = &mut decode_lut.run_first_lut[k_run as usize][k_level as usize]
                        [code as usize];
                    *ent = ApvMultiVlcLutEntry::default();
                    let mut gbc = GetBitContext::init_get_bits(&run_first_buffer);

                    ent.count = 0;
                    for i in 0..=1usize {
                        let mut value = apv_read_vlc(&mut gbc, k_run, single_lut) as i32;
                        let mut pos = gbc.get_bits_count();
                        if pos > APV_VLC_LUT_BITS as i32 {
                            break;
                        }
                        ent.run[i] = value as u8;
                        ent.offset[ent.count as usize] = pos as u8;
                        ent.count += 1;
                        k_run = (value >> 2).min(2) as u32;

                        value = apv_read_vlc(&mut gbc, k_level, single_lut) as i32;
                        let sign = gbc.get_bits1();
                        pos = gbc.get_bits_count();
                        if pos > APV_VLC_LUT_BITS as i32 {
                            break;
                        }
                        value += 1;
                        ent.level[i] = if sign != 0 {
                            (-value) as i16
                        } else {
                            value as i16
                        };
                        ent.offset[ent.count as usize] = pos as u8;
                        ent.count += 1;
                        k_level = (value >> 2).min(4) as u32;
                        if i == 0 {
                            ent.k_level_0 = k_level as u8;
                        }
                    }
                    if ent.count > 0 && ent.count < 4 {
                        ent.offset[3] = ent.offset[ent.count as usize - 1];
                    }
                    ent.k_run = k_run as u8;
                    ent.k_level_1 = k_level as u8;
                }

                k_run = start_run as u32;
                k_level = start_level as u32;

                {
                    let ent = &mut decode_lut.level_first_lut[k_run as usize][k_level as usize]
                        [code as usize];
                    *ent = ApvMultiVlcLutEntry::default();
                    let mut gbc = GetBitContext::init_get_bits(&level_first_buffer);

                    ent.count = 0;
                    for i in 0..=1usize {
                        let mut value = apv_read_vlc(&mut gbc, k_level, single_lut) as i32;
                        let sign = gbc.get_bits1();
                        let mut pos = gbc.get_bits_count();
                        if pos > APV_VLC_LUT_BITS as i32 {
                            break;
                        }
                        value += 1;
                        ent.level[i] = if sign != 0 {
                            (-value) as i16
                        } else {
                            value as i16
                        };
                        ent.offset[ent.count as usize] = pos as u8;
                        ent.count += 1;
                        k_level = (value >> 2).min(4) as u32;
                        if i == 0 {
                            ent.k_level_0 = k_level as u8;
                        }

                        value = apv_read_vlc(&mut gbc, k_run, single_lut) as i32;
                        pos = gbc.get_bits_count();
                        if pos > APV_VLC_LUT_BITS as i32 {
                            break;
                        }
                        ent.run[i] = value as u8;
                        ent.offset[ent.count as usize] = pos as u8;
                        ent.count += 1;
                        k_run = (value >> 2).min(2) as u32;
                    }
                    if ent.count > 0 && ent.count < 4 {
                        ent.offset[3] = ent.offset[ent.count as usize - 1];
                    }
                    ent.k_run = k_run as u8;
                    ent.k_level_1 = k_level as u8;
                }
            }
        }
    }
}

/// Process-wide decode LUT (`ff_apv_decode_lut`, built once).
///
/// The table is ~260 KiB, so it is built on a dedicated thread with a large
/// stack (building it inline overflows the 1 MiB Windows main-thread stack in
/// debug builds) and stored boxed.
fn apv_decode_lut() -> &'static ApvVlcLut {
    static LUT: OnceLock<Box<ApvVlcLut>> = OnceLock::new();
    LUT.get_or_init(|| {
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let mut lut = Box::new(ApvVlcLut::new());
                ff_apv_entropy_build_decode_lut(&mut lut);
                lut
            })
            .expect("spawn APV LUT builder")
            .join()
            .expect("build APV LUT")
    })
}

/// `APVEntropyState`.
#[derive(Clone, Copy, Default)]
pub struct ApvEntropyState {
    pub prev_dc: i16,
    pub prev_k_dc: u8,
    pub prev_k_level: u8,
}

/// `ff_apv_entropy_decode_block()`: entropy-decode one 8x8 block into
/// `coeff` (row-major, dezigzagged). `coeff` must be zeroed by the caller.
pub fn ff_apv_entropy_decode_block(
    coeff: &mut [i16; 64],
    gbc: &mut GetBitContext,
    state: &mut ApvEntropyState,
) -> Result<(), i32> {
    let lut = apv_decode_lut();
    let mut scan_pos: i32;
    let k_dc = u32::from(state.prev_k_dc);
    let mut k_run: u32 = 0;
    let mut k_level: u32;

    // DC coefficient.
    {
        let abs_diff = apv_read_vlc(gbc, k_dc, &lut.single_lut) as i32;
        let dc_coeff = if abs_diff != 0 {
            let sign = gbc.get_bits1();
            if sign != 0 {
                i32::from(state.prev_dc) - abs_diff
            } else {
                i32::from(state.prev_dc) + abs_diff
            }
        } else {
            i32::from(state.prev_dc)
        };

        if !(APV_MIN_TRANS_COEFF..=APV_MAX_TRANS_COEFF).contains(&dc_coeff) {
            return Err(AVERROR_INVALIDDATA);
        }

        coeff[0] = dc_coeff as i16;
        state.prev_dc = dc_coeff as i16;
        state.prev_k_dc = ((abs_diff >> 1).min(5)) as u8;
    }

    k_level = u32::from(state.prev_k_level);

    // Initial run-first step (`k_run` is implicitly 0).
    #[derive(Clone, Copy, PartialEq)]
    enum Next {
        FirstLevel,
        Run,
        Level,
        End,
    }
    let mut next;

    {
        let next_bits = gbc.show_bits(18);
        let lut_bits = next_bits >> (18 - APV_VLC_LUT_BITS);
        let ent = &lut.run_first_lut[0][k_level as usize][lut_bits as usize];

        if ent.count == 0 {
            // One long code.
            let bits = next_bits & 0xffff;
            let leading_zeroes = 15 - av_log2(bits);
            if leading_zeroes >= 6 {
                return Err(AVERROR_INVALIDDATA);
            }
            let low_bit_count = leading_zeroes;
            let low_bit_shift = 16 - (1 + 2 * leading_zeroes);
            let low_bits = av_zero_extend(bits >> low_bit_shift, low_bit_count);
            let run = 2 + ((1 << leading_zeroes) - 1) + low_bits;
            gbc.skip_bits((2 + leading_zeroes + 1 + low_bit_count) as i32);

            scan_pos = run as i32 + 1;
            if scan_pos >= 64 {
                next = Next::End;
            } else {
                k_run = (run >> 2).min(2);
                next = Next::FirstLevel;
            }
        } else {
            // One or more short codes starting with a run.
            scan_pos = i32::from(ent.run[0]) + 1;
            if scan_pos >= 64 {
                gbc.skip_bits(i32::from(ent.offset[0]));
                next = Next::End;
            } else {
                next = Next::Run;
                if ent.count > 1 {
                    coeff[ff_zigzag_direct[scan_pos as usize] as usize] = ent.level[0];
                    scan_pos += 1;
                    state.prev_k_level = ent.k_level_0;
                    if scan_pos >= 64 {
                        gbc.skip_bits(i32::from(ent.offset[1]));
                        next = Next::End;
                    }
                }
                if next != Next::End {
                    if ent.count > 2 {
                        scan_pos += i32::from(ent.run[1]);
                        if scan_pos >= 64 {
                            gbc.skip_bits(i32::from(ent.offset[2]));
                            next = Next::End;
                        }
                    }
                    if next != Next::End {
                        if ent.count > 3 {
                            coeff[ff_zigzag_direct[scan_pos as usize] as usize] = ent.level[1];
                            scan_pos += 1;
                            if scan_pos >= 64 {
                                gbc.skip_bits(i32::from(ent.offset[3]));
                                next = Next::End;
                            }
                        }
                        if next != Next::End {
                            gbc.skip_bits(i32::from(ent.offset[3]));
                            k_run = u32::from(ent.k_run);
                            k_level = u32::from(ent.k_level_1);
                            next = if ent.count == 1 {
                                Next::FirstLevel
                            } else if ent.count & 1 != 0 {
                                Next::Level
                            } else {
                                Next::Run
                            };
                        }
                    }
                }
            }
        }
    }

    while next != Next::End {
        match next {
            Next::FirstLevel => {
                let next_bits = gbc.show_bits(18);
                let lut_bits = next_bits >> (18 - APV_VLC_LUT_BITS);
                let ent = &lut.level_first_lut[k_run as usize][k_level as usize]
                    [lut_bits as usize];

                if ent.count == 0 {
                    // One long code.
                    let bits = next_bits & 0xffff;
                    let leading_zeroes = 15 - av_log2(bits);
                    gbc.skip_bits((2 + leading_zeroes + 1) as i32);
                    let abs_level = (2u32 << k_level)
                        + ((1u32 << leading_zeroes) - 1) * (1u32 << k_level)
                        + gbc.get_bits((leading_zeroes + k_level) as i32)
                        + 1;

                    let sign = gbc.get_bits(1);
                    let level = if sign != 0 {
                        -(abs_level as i32)
                    } else {
                        abs_level as i32
                    };

                    if !(APV_MIN_TRANS_COEFF..=APV_MAX_TRANS_COEFF).contains(&level) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    coeff[ff_zigzag_direct[scan_pos as usize] as usize] = level as i16;
                    scan_pos += 1;
                    k_level = (abs_level >> 2).min(4);
                    state.prev_k_level = k_level as u8;
                    next = if scan_pos >= 64 { Next::End } else { Next::Run };
                } else {
                    // One or more short codes.
                    coeff[ff_zigzag_direct[scan_pos as usize] as usize] = ent.level[0];
                    scan_pos += 1;
                    state.prev_k_level = ent.k_level_0;
                    next = Next::Level;
                    if scan_pos >= 64 {
                        gbc.skip_bits(i32::from(ent.offset[0]));
                        next = Next::End;
                    } else {
                        if ent.count > 1 {
                            scan_pos += i32::from(ent.run[0]);
                            if scan_pos >= 64 {
                                gbc.skip_bits(i32::from(ent.offset[1]));
                                next = Next::End;
                            }
                        }
                        if next != Next::End {
                            if ent.count > 2 {
                                coeff[ff_zigzag_direct[scan_pos as usize] as usize] =
                                    ent.level[1];
                                scan_pos += 1;
                                if scan_pos >= 64 {
                                    gbc.skip_bits(i32::from(ent.offset[2]));
                                    next = Next::End;
                                }
                            }
                            if next != Next::End {
                                if ent.count > 3 {
                                    scan_pos += i32::from(ent.run[1]);
                                    if scan_pos >= 64 {
                                        gbc.skip_bits(i32::from(ent.offset[3]));
                                        next = Next::End;
                                    }
                                }
                                if next != Next::End {
                                    gbc.skip_bits(i32::from(ent.offset[3]));
                                    k_run = u32::from(ent.k_run);
                                    k_level = u32::from(ent.k_level_1);
                                    next = if ent.count & 1 != 0 {
                                        Next::Run
                                    } else {
                                        Next::Level
                                    };
                                }
                            }
                        }
                    }
                }
            }
            Next::Run => {
                let next_bits = gbc.show_bits(18);
                let lut_bits = next_bits >> (18 - APV_VLC_LUT_BITS);
                let ent = &lut.run_first_lut[k_run as usize][k_level as usize]
                    [lut_bits as usize];

                if ent.count == 0 {
                    // One long code.
                    let bits = next_bits & 0xffff;
                    let leading_zeroes = 15 - av_log2(bits);
                    if leading_zeroes >= 6 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let low_bit_count = leading_zeroes + k_run;
                    let low_bit_shift = 16u32.wrapping_sub(1 + 2 * leading_zeroes + k_run);
                    let low_bits = av_zero_extend(bits >> low_bit_shift, low_bit_count);
                    let run = (2u32 << k_run)
                        + ((1u32 << leading_zeroes) - 1) * (1u32 << k_run)
                        + low_bits;
                    gbc.skip_bits((2 + leading_zeroes + 1 + low_bit_count) as i32);

                    scan_pos += run as i32;
                    if scan_pos >= 64 {
                        next = Next::End;
                    } else {
                        k_run = (run >> 2).min(2);
                        next = Next::Level;
                    }
                } else {
                    // One or more short codes.
                    scan_pos += i32::from(ent.run[0]);
                    next = Next::Run;
                    if scan_pos >= 64 {
                        gbc.skip_bits(i32::from(ent.offset[0]));
                        next = Next::End;
                    } else {
                        if ent.count > 1 {
                            coeff[ff_zigzag_direct[scan_pos as usize] as usize] = ent.level[0];
                            scan_pos += 1;
                            if scan_pos >= 64 {
                                gbc.skip_bits(i32::from(ent.offset[1]));
                                next = Next::End;
                            }
                        }
                        if next != Next::End {
                            if ent.count > 2 {
                                scan_pos += i32::from(ent.run[1]);
                                if scan_pos >= 64 {
                                    gbc.skip_bits(i32::from(ent.offset[2]));
                                    next = Next::End;
                                }
                            }
                            if next != Next::End {
                                if ent.count > 3 {
                                    coeff[ff_zigzag_direct[scan_pos as usize] as usize] =
                                        ent.level[1];
                                    scan_pos += 1;
                                    if scan_pos >= 64 {
                                        gbc.skip_bits(i32::from(ent.offset[3]));
                                        next = Next::End;
                                    }
                                }
                                if next != Next::End {
                                    gbc.skip_bits(i32::from(ent.offset[3]));
                                    k_run = u32::from(ent.k_run);
                                    k_level = u32::from(ent.k_level_1);
                                    next = if ent.count & 1 != 0 {
                                        Next::Level
                                    } else {
                                        Next::Run
                                    };
                                }
                            }
                        }
                    }
                }
            }
            Next::Level => {
                let next_bits = gbc.show_bits(18);
                let lut_bits = next_bits >> (18 - APV_VLC_LUT_BITS);
                let ent = &lut.level_first_lut[k_run as usize][k_level as usize]
                    [lut_bits as usize];

                if ent.count == 0 {
                    // One long code.
                    let bits = next_bits & 0xffff;
                    let leading_zeroes = 15 - av_log2(bits);
                    gbc.skip_bits((2 + leading_zeroes + 1) as i32);
                    let abs_level = (2u32 << k_level)
                        + ((1u32 << leading_zeroes) - 1) * (1u32 << k_level)
                        + gbc.get_bits((leading_zeroes + k_level) as i32)
                        + 1;

                    let sign = gbc.get_bits(1);
                    let level = if sign != 0 {
                        -(abs_level as i32)
                    } else {
                        abs_level as i32
                    };

                    if !(APV_MIN_TRANS_COEFF..=APV_MAX_TRANS_COEFF).contains(&level) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    coeff[ff_zigzag_direct[scan_pos as usize] as usize] = level as i16;
                    scan_pos += 1;
                    k_level = (abs_level >> 2).min(4);
                    next = if scan_pos >= 64 { Next::End } else { Next::Run };
                } else {
                    // One or more short codes.
                    coeff[ff_zigzag_direct[scan_pos as usize] as usize] = ent.level[0];
                    scan_pos += 1;
                    next = Next::Run;
                    if scan_pos >= 64 {
                        gbc.skip_bits(i32::from(ent.offset[0]));
                        next = Next::End;
                    } else {
                        if ent.count > 1 {
                            scan_pos += i32::from(ent.run[0]);
                            if scan_pos >= 64 {
                                gbc.skip_bits(i32::from(ent.offset[1]));
                                next = Next::End;
                            }
                        }
                        if next != Next::End {
                            if ent.count > 2 {
                                coeff[ff_zigzag_direct[scan_pos as usize] as usize] =
                                    ent.level[1];
                                scan_pos += 1;
                                if scan_pos >= 64 {
                                    gbc.skip_bits(i32::from(ent.offset[2]));
                                    next = Next::End;
                                }
                            }
                            if next != Next::End {
                                if ent.count > 3 {
                                    scan_pos += i32::from(ent.run[1]);
                                    if scan_pos >= 64 {
                                        gbc.skip_bits(i32::from(ent.offset[3]));
                                        next = Next::End;
                                    }
                                }
                                if next != Next::End {
                                    gbc.skip_bits(i32::from(ent.offset[3]));
                                    k_run = u32::from(ent.k_run);
                                    k_level = u32::from(ent.k_level_1);
                                    next = if ent.count & 1 != 0 {
                                        Next::Run
                                    } else {
                                        Next::Level
                                    };
                                }
                            }
                        }
                    }
                }
            }
            Next::End => break,
        }
    }

    if scan_pos > 64 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Pixel reconstruction (apv_dsp.c)
// ---------------------------------------------------------------------------

const APV_TRANS_MATRIX: [[i32; 8]; 8] = [
    [64, 64, 64, 64, 64, 64, 64, 64],
    [89, 75, 50, 18, -18, -50, -75, -89],
    [84, 35, -35, -84, -84, -35, 35, 84],
    [75, -18, -89, -50, 50, 89, 18, -75],
    [64, -64, -64, 64, 64, -64, -64, 64],
    [50, -89, 18, 75, -75, -18, 89, -50],
    [35, -84, 84, -35, -35, 84, -84, 35],
    [18, -50, 75, -89, 89, -75, 50, -18],
];

/// `apv_decode_transquant_c()`: dequantize + inverse transform one block,
/// writing 16-bit samples into `output` (u16 samples, `pitch` in samples).
fn apv_decode_transquant_c(
    output: &mut [u16],
    pitch: usize,
    input: &[i16; 64],
    qmatrix: &[i16; 64],
    bit_depth: i32,
    qp_shift: i32,
) {
    let mut scaled_coeff = [[0i16; 8]; 8];
    let mut recon_sample = [[0i32; 8]; 8];

    // Dequant.
    {
        // level_scale was already combined into qmatrix.
        let bd_shift = bit_depth + 3 - 5;

        for y in 0..8 {
            for x in 0..8 {
                let a = i32::from(input[y * 8 + x]) * i32::from(qmatrix[y * 8 + x]);
                let c = (a as u32)
                    .wrapping_mul(1u32 << qp_shift)
                    .wrapping_add(1u32 << (bd_shift - 1));
                let coeff = (c as i32) >> bd_shift;

                scaled_coeff[y][x] =
                    av_clip(coeff, APV_MIN_TRANS_COEFF, APV_MAX_TRANS_COEFF) as i16;
            }
        }
    }

    // Transform.
    {
        let mut tmp = [[0i32; 8]; 8];

        // Vertical transform of columns.
        for x in 0..8 {
            for i in 0..8 {
                let mut sum = 0i32;
                for j in 0..8 {
                    sum += APV_TRANS_MATRIX[j][i] * i32::from(scaled_coeff[j][x]);
                }
                tmp[i][x] = sum;
            }
        }

        // Renormalise.
        for x in 0..8 {
            for y in 0..8 {
                tmp[y][x] = (tmp[y][x] + 64) >> 7;
            }
        }

        // Horizontal transform of rows.
        for y in 0..8 {
            for i in 0..8 {
                let mut sum = 0i32;
                for j in 0..8 {
                    sum += APV_TRANS_MATRIX[j][i] * tmp[y][j];
                }
                recon_sample[y][i] = sum;
            }
        }
    }

    // Output.
    let bd_shift = 20 - bit_depth;
    for y in 0..8 {
        for x in 0..8 {
            let sample = ((recon_sample[y][x] + (1 << (bd_shift - 1))) >> bd_shift)
                + (1 << (bit_depth - 1));
            if let Some(dst) = output.get_mut(y * pitch + x) {
                *dst = av_clip_uintp2(sample, bit_depth);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// APV raw frame structures (cbs_apv.h subset)
// ---------------------------------------------------------------------------

/// `APVRawFrameInfo`.
#[derive(Clone, Copy, Default)]
pub struct ApvFrameInfo {
    pub profile_idc: u8,
    pub level_idc: u8,
    pub band_idc: u8,
    pub frame_width: u32,
    pub frame_height: u32,
    pub chroma_format_idc: u32,
    pub bit_depth_minus8: u32,
    pub capture_time_distance: u8,
}

/// `APVRawTileInfo`.
#[derive(Clone, Copy)]
pub struct ApvTileInfo {
    pub tile_width_in_mbs: u32,
    pub tile_height_in_mbs: u32,
    pub tile_size_present_in_fh_flag: u8,
    pub tile_size_in_fh: [u32; APV_MAX_TILE_COLS * APV_MAX_TILE_ROWS],
}

impl Default for ApvTileInfo {
    fn default() -> Self {
        Self {
            tile_width_in_mbs: 0,
            tile_height_in_mbs: 0,
            tile_size_present_in_fh_flag: 0,
            tile_size_in_fh: [0; APV_MAX_TILE_COLS * APV_MAX_TILE_ROWS],
        }
    }
}

/// `APVRawFrameHeader`.
#[derive(Clone, Copy)]
pub struct ApvFrameHeader {
    pub frame_info: ApvFrameInfo,
    pub color_description_present_flag: u8,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub full_range_flag: u8,
    pub use_q_matrix: u8,
    /// `q_matrix[comp][x][y]` stored as `[comp * 64 + x * 8 + y]`.
    pub q_matrix: [[i16; 64]; APV_MAX_NUM_COMP],
    pub tile_info: ApvTileInfo,
}

impl Default for ApvFrameHeader {
    fn default() -> Self {
        Self {
            frame_info: ApvFrameInfo::default(),
            color_description_present_flag: 0,
            color_primaries: 0,
            transfer_characteristics: 0,
            matrix_coefficients: 0,
            full_range_flag: 0,
            use_q_matrix: 0,
            q_matrix: [[0; 64]; APV_MAX_NUM_COMP],
            tile_info: ApvTileInfo::default(),
        }
    }
}

/// `APVRawTileHeader`.
#[derive(Clone, Copy, Default)]
pub struct ApvTileHeader {
    pub tile_header_size: u16,
    pub tile_index: u16,
    pub tile_data_size: [u32; APV_MAX_NUM_COMP],
    pub tile_qp: [u8; APV_MAX_NUM_COMP],
}

/// Decoded tile: header plus component payload slices.
pub struct ApvTile<'a> {
    pub tile_header: ApvTileHeader,
    pub tile_data: [&'a [u8]; APV_MAX_NUM_COMP],
}

/// `ff_apv_get_num_comp()` (cbs_apv.c): number of components for a chroma
/// format; `None` for an invalid format.
pub fn apv_get_num_comp(chroma_format_idc: u32) -> Option<usize> {
    match chroma_format_idc {
        APV_CHROMA_FORMAT_400 => Some(1),
        APV_CHROMA_FORMAT_422 | APV_CHROMA_FORMAT_444 => Some(3),
        APV_CHROMA_FORMAT_4444 => Some(4),
        _ => None,
    }
}

/// Log2 chroma subsampling for a chroma format: `(log2_chroma_w,
/// log2_chroma_h)`.
fn chroma_subsampling(chroma_format_idc: u32) -> (usize, usize) {
    match chroma_format_idc {
        APV_CHROMA_FORMAT_422 => (1, 0),
        _ => (0, 0),
    }
}

/// Pixel format for `(chroma_format_idc, bit_depth)`, mirroring
/// `apv_format_table`; `None` for unsupported combinations.
pub fn apv_pix_fmt(chroma_format_idc: u32, bit_depth: u32) -> Option<i32> {
    let idx = bit_depth.checked_sub(10)? / 2;
    if bit_depth % 2 != 0 || idx > 3 {
        return None;
    }
    // AV_PIX_FMT_* enum values (rustmpeg-util exports only a subset of the
    // names; the numbers are the stable FFmpeg enum values).
    const GRAY10: i32 = 168;
    const GRAY12: i32 = 166;
    const GRAY14: i32 = 181;
    const YUV422P12: i32 = 127;
    const YUV422P14: i32 = 129;
    const YUV422P16: i32 = 47;
    const YUV444P12: i32 = 131;
    const YUV444P14: i32 = 133;
    const YUV444P16: i32 = 49;
    const YUVA444P10: i32 = 91;
    const YUVA444P12: i32 = 187;
    const YUVA444P16: i32 = 97;
    let table: [[i32; 4]; 5] = [
        [GRAY10, GRAY12, GRAY14, AV_PIX_FMT_GRAY16LE],
        [-1; 4], // 4:2:0 is not valid.
        [AV_PIX_FMT_YUV422P10LE, YUV422P12, YUV422P14, YUV422P16],
        [AV_PIX_FMT_YUV444P10LE, YUV444P12, YUV444P14, YUV444P16],
        [YUVA444P10, YUVA444P12, -1, YUVA444P16],
    ];
    let v = table.get(chroma_format_idc as usize)?[idx as usize];
    if v < 0 { None } else { Some(v) }
}

// ---------------------------------------------------------------------------
// Bitstream parsing (cbs_apv.c + cbs_apv_syntax_template.c)
// ---------------------------------------------------------------------------

fn rb_u32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// `cbs_apv_derive_tile_info()`: number of tiles.
fn derive_num_tiles(fi: &ApvFrameInfo, tile_info: &ApvTileInfo) -> Option<usize> {
    let frame_width_in_mbs = (fi.frame_width as usize + 15) / 16;
    let frame_height_in_mbs = (fi.frame_height as usize + 15) / 16;
    let tw = tile_info.tile_width_in_mbs as usize;
    let th = tile_info.tile_height_in_mbs as usize;
    if tw == 0 || th == 0 {
        return None;
    }
    let tile_cols = (frame_width_in_mbs + tw - 1) / tw;
    let tile_rows = (frame_height_in_mbs + th - 1) / th;
    if tile_cols > APV_MAX_TILE_COLS || tile_rows > APV_MAX_TILE_ROWS {
        return None;
    }
    Some(tile_cols * tile_rows)
}

/// `APVDerivedTileInfo`.
#[derive(Clone, Copy)]
pub struct ApvDerivedTileInfo {
    pub tile_cols: usize,
    pub tile_rows: usize,
    pub num_tiles: usize,
    pub col_starts: [usize; APV_MAX_TILE_COLS + 1],
    pub row_starts: [usize; APV_MAX_TILE_ROWS + 1],
}

impl Default for ApvDerivedTileInfo {
    fn default() -> Self {
        Self {
            tile_cols: 0,
            tile_rows: 0,
            num_tiles: 0,
            col_starts: [0; APV_MAX_TILE_COLS + 1],
            row_starts: [0; APV_MAX_TILE_ROWS + 1],
        }
    }
}

/// `apv_derive_tile_info()` (apv_decode.c): column/row starts in pixels.
fn apv_derive_tile_info(fh: &ApvFrameHeader) -> Option<ApvDerivedTileInfo> {
    let mut ti = ApvDerivedTileInfo::default();
    let frame_width_in_mbs = (fh.frame_info.frame_width as usize + (APV_MB_WIDTH - 1)) >> 4;
    let frame_height_in_mbs = (fh.frame_info.frame_height as usize + (APV_MB_HEIGHT - 1)) >> 4;
    let tw = fh.tile_info.tile_width_in_mbs as usize;
    let th = fh.tile_info.tile_height_in_mbs as usize;
    if tw == 0 || th == 0 {
        return None;
    }

    let mut start_mb = 0usize;
    let mut i = 0usize;
    while start_mb < frame_width_in_mbs {
        if i > APV_MAX_TILE_COLS {
            return None;
        }
        ti.col_starts[i] = start_mb * APV_MB_WIDTH;
        start_mb += tw;
        i += 1;
    }
    if i > APV_MAX_TILE_COLS {
        return None;
    }
    ti.col_starts[i] = frame_width_in_mbs * APV_MB_WIDTH;
    ti.tile_cols = i;

    start_mb = 0;
    i = 0;
    while start_mb < frame_height_in_mbs {
        if i > APV_MAX_TILE_ROWS {
            return None;
        }
        ti.row_starts[i] = start_mb * APV_MB_HEIGHT;
        start_mb += th;
        i += 1;
    }
    if i > APV_MAX_TILE_ROWS {
        return None;
    }
    ti.row_starts[i] = frame_height_in_mbs * APV_MB_HEIGHT;
    ti.tile_rows = i;
    ti.num_tiles = ti.tile_cols * ti.tile_rows;
    Some(ti)
}

fn parse_frame_info(gb: &mut GetBitContext, fi: &mut ApvFrameInfo) -> Result<(), ()> {
    fi.profile_idc = gb.get_bits(8) as u8;
    fi.level_idc = gb.get_bits(8) as u8;
    fi.band_idc = gb.get_bits(3) as u8;
    if gb.get_bits(5) != 0 {
        return Err(());
    }
    fi.frame_width = gb.get_bits(24);
    fi.frame_height = gb.get_bits(24);
    if fi.frame_width == 0 || fi.frame_height == 0 {
        return Err(());
    }
    fi.chroma_format_idc = gb.get_bits(4);
    if fi.chroma_format_idc == 1 {
        return Err(());
    }
    fi.bit_depth_minus8 = gb.get_bits(4);
    if !(2..=8).contains(&fi.bit_depth_minus8) {
        return Err(());
    }
    fi.capture_time_distance = gb.get_bits(8) as u8;
    if gb.get_bits(8) != 0 {
        return Err(());
    }
    Ok(())
}

fn parse_tile_info(
    gb: &mut GetBitContext,
    ti: &mut ApvTileInfo,
    fi: &ApvFrameInfo,
) -> Result<(), ()> {
    let frame_width_in_mbs = (fi.frame_width as usize + 15) / 16;
    let frame_height_in_mbs = (fi.frame_height as usize + 15) / 16;
    let min_tile_width = (frame_width_in_mbs + APV_MAX_TILE_COLS - 1) / APV_MAX_TILE_COLS;
    let min_tile_height = (frame_height_in_mbs + APV_MAX_TILE_ROWS - 1) / APV_MAX_TILE_ROWS;

    ti.tile_width_in_mbs = gb.get_bits(20);
    ti.tile_height_in_mbs = gb.get_bits(20);
    if (ti.tile_width_in_mbs as usize) < min_tile_width
        || (ti.tile_height_in_mbs as usize) < min_tile_height
        || ti.tile_width_in_mbs == 0
        || ti.tile_height_in_mbs == 0
    {
        return Err(());
    }
    ti.tile_size_present_in_fh_flag = gb.get_bits(1) as u8;

    let num_tiles = derive_num_tiles(fi, ti).ok_or(())?;
    if ti.tile_size_present_in_fh_flag != 0 {
        for t in 0..num_tiles {
            let v = gb.get_bits(32);
            if v < 10 {
                return Err(());
            }
            ti.tile_size_in_fh[t] = v;
        }
    }
    Ok(())
}

fn parse_frame_header(gb: &mut GetBitContext, fh: &mut ApvFrameHeader) -> Result<(), ()> {
    parse_frame_info(gb, &mut fh.frame_info)?;

    if gb.get_bits(8) != 0 {
        return Err(());
    }

    fh.color_description_present_flag = gb.get_bits(1) as u8;
    if fh.color_description_present_flag != 0 {
        fh.color_primaries = gb.get_bits(8) as u8;
        fh.transfer_characteristics = gb.get_bits(8) as u8;
        fh.matrix_coefficients = gb.get_bits(8) as u8;
        fh.full_range_flag = gb.get_bits(1) as u8;
    } else {
        fh.color_primaries = 2;
        fh.transfer_characteristics = 2;
        fh.matrix_coefficients = 2;
        fh.full_range_flag = 0;
    }

    let num_comp = apv_get_num_comp(fh.frame_info.chroma_format_idc).ok_or(())?;

    fh.use_q_matrix = gb.get_bits(1) as u8;
    if fh.use_q_matrix != 0 {
        for c in 0..num_comp {
            for y in 0..8 {
                for x in 0..8 {
                    let v = gb.get_bits(8) as i16;
                    if v == 0 {
                        return Err(());
                    }
                    fh.q_matrix[c][x * 8 + y] = v;
                }
            }
        }
    } else {
        for c in 0..num_comp {
            for i in 0..64 {
                fh.q_matrix[c][i] = 16;
            }
        }
    }

    let fi_copy = fh.frame_info;
    parse_tile_info(gb, &mut fh.tile_info, &fi_copy)?;

    if gb.get_bits(8) != 0 {
        return Err(());
    }
    // byte_alignment()
    while gb.get_bits_count() % 8 != 0 {
        if gb.get_bits(1) != 0 {
            return Err(());
        }
    }
    Ok(())
}

/// Parses one primary-frame PBU payload (starting right after the
/// 4-byte PBU header) into the frame header and tile list.
fn parse_frame<'a>(
    gb: &mut GetBitContext<'a>,
    header: &mut ApvFrameHeader,
    tiles: &mut Vec<ApvTile<'a>>,
) -> Result<(), ()> {
    parse_frame_header(gb, header)?;
    let ti = apv_derive_tile_info(header).ok_or(())?;
    let num_comp = apv_get_num_comp(header.frame_info.chroma_format_idc).ok_or(())?;
    let bit_depth = header.frame_info.bit_depth_minus8 + 8;
    let max_qp = 3 + bit_depth * 6;

    for t in 0..ti.num_tiles {
        let tile_size = gb.get_bits(32);
        if tile_size < 10 {
            return Err(());
        }
        let mut th = ApvTileHeader::default();
        th.tile_header_size = gb.get_bits(16) as u16;
        let expected = (4 + num_comp * (4 + 1) + 1) as u16;
        if th.tile_header_size != expected {
            return Err(());
        }
        th.tile_index = gb.get_bits(16) as u16;
        if th.tile_index as usize != t {
            return Err(());
        }
        if tile_size < u32::from(th.tile_header_size) {
            return Err(());
        }
        let mut remaining = tile_size - u32::from(th.tile_header_size);
        for c in 0..num_comp {
            let v = gb.get_bits(32);
            if v < 1 || v > remaining {
                return Err(());
            }
            th.tile_data_size[c] = v;
            remaining -= v;
        }
        for c in 0..num_comp {
            let qp = gb.get_bits(8) as u8;
            if u32::from(qp) > max_qp {
                return Err(());
            }
            th.tile_qp[c] = qp;
        }
        if gb.get_bits(8) != 0 {
            return Err(());
        }

        let mut tile_data: [&[u8]; APV_MAX_NUM_COMP] = [&[]; APV_MAX_NUM_COMP];
        let mut data_size = 0u32;
        for c in 0..num_comp {
            let comp_size = th.tile_data_size[c];
            if gb.get_bits_count() % 8 != 0 {
                return Err(());
            }
            if gb.bits_left() < 8 * comp_size as i32 {
                return Err(());
            }
            let pos = (gb.get_bits_count() / 8) as usize;
            let buf = gb.buffer();
            tile_data[c] = buf.get(pos..pos + comp_size as usize).ok_or(())?;
            gb.skip_bits_long(8 * comp_size as i32);
            data_size += comp_size;
        }
        let total = u32::from(th.tile_header_size) + data_size;
        if tile_size < total {
            return Err(());
        }
        let padding_size = tile_size - total;
        if padding_size > 0 {
            if gb.bits_left() < 8 * padding_size as i32 {
                return Err(());
            }
            gb.skip_bits_long(8 * padding_size as i32);
        }
        tiles.push(ApvTile { tile_header: th, tile_data });
    }

    // filler(): consume 0xff bytes.
    while gb.show_bits(8) == 0xff {
        gb.skip_bits(8);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Frame decoding (apv_decode.c)
// ---------------------------------------------------------------------------

struct Plane {
    data: Vec<u16>,
    width: usize,
    height: usize,
    linesize: usize, // in samples
}

impl Plane {
    fn new(width: usize, height: usize) -> Self {
        Self {
            data: vec![0; width * height],
            width,
            height,
            linesize: width,
        }
    }
}

// ---------------------------------------------------------------------------
// Public decoder
// ---------------------------------------------------------------------------

/// APV decoder (`AV_CODEC_ID_APV`).
pub struct ApvDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
}

impl Default for ApvDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ApvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            par: None,
        }
    }
}

impl Decoder for ApvDecoder {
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
                if let Ok(Some(frame)) = decode_access_unit(pkt.data()) {
                    self.queue.push_back(frame);
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_APV
    }

    fn name(&self) -> &'static str {
        "apv"
    }
}

/// Decodes one access unit (a packet) into a frame, if it contains a
/// decodable primary frame.
pub fn decode_access_unit(data: &[u8]) -> Result<Option<AVFrame>, i32> {
    if data.len() < 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    if rb_u32(data, 0) != APV_SIGNATURE {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut pos = 4usize;
    while pos < data.len() {
        if data.len() - pos < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let pbu_size = rb_u32(data, pos) as usize;
        pos += 4;
        if pbu_size < 8 || pbu_size > data.len() - pos {
            return Err(AVERROR_INVALIDDATA);
        }
        let pbu = &data[pos..pos + pbu_size];
        pos += pbu_size;

        let mut gb = GetBitContext::init_get_bits(pbu);
        let pbu_type = gb.get_bits(8) as u8;
        let _group_id = gb.get_bits(16);
        if gb.get_bits(8) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        match pbu_type {
            APV_PBU_PRIMARY_FRAME => {
                let mut header = ApvFrameHeader::default();
                let mut tiles = Vec::new();
                parse_frame(&mut gb, &mut header, &mut tiles)
                    .map_err(|()| AVERROR_INVALIDDATA)?;
                return decode_frame(&header, &tiles).map(Some);
            }
            APV_PBU_NON_PRIMARY_FRAME
            | APV_PBU_PREVIEW_FRAME
            | APV_PBU_DEPTH_FRAME
            | APV_PBU_ALPHA_FRAME
            | APV_PBU_ACCESS_UNIT_INFORMATION
            | APV_PBU_METADATA
            | APV_PBU_FILLER => {
                // Not decoded (see module docs).
            }
            _ => {
                // Unknown PBU type: ignore.
            }
        }
    }
    Ok(None)
}

/// `apv_decode()`: reconstruct the primary frame from the parsed header and
/// tiles.
fn decode_frame(header: &ApvFrameHeader, tiles: &[ApvTile]) -> Result<AVFrame, i32> {
    let fi = &header.frame_info;
    let bit_depth = fi.bit_depth_minus8 + 8;
    if bit_depth % 2 != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let pix_fmt = apv_pix_fmt(fi.chroma_format_idc, bit_depth).ok_or(AVERROR_INVALIDDATA)?;
    let num_comp = apv_get_num_comp(fi.chroma_format_idc).ok_or(AVERROR_INVALIDDATA)?;
    let (log2_chroma_w, log2_chroma_h) = chroma_subsampling(fi.chroma_format_idc);

    let coded_width = (fi.frame_width as usize + 15) & !15;
    let coded_height = (fi.frame_height as usize + 15) & !15;

    let ti = apv_derive_tile_info(header).ok_or(AVERROR_INVALIDDATA)?;
    if tiles.len() < ti.num_tiles {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut planes: Vec<Plane> = Vec::with_capacity(num_comp);
    for c in 0..num_comp {
        let (sw, sh) = if c == 0 {
            (0, 0)
        } else {
            (log2_chroma_w, log2_chroma_h)
        };
        planes.push(Plane::new((coded_width >> sw).max(1), (coded_height >> sh).max(1)));
    }

    for t in 0..ti.num_tiles {
        let tile = &tiles[t];
        let tile_y = t / ti.tile_cols;
        let tile_x = t % ti.tile_cols;
        for c in 0..num_comp {
            decode_tile_component_into(
                tile,
                c,
                tile_x,
                tile_y,
                &ti,
                header,
                &mut planes[c],
                log2_chroma_w,
                log2_chroma_h,
            )?;
        }
    }

    let mut frame = AVFrame::new();
    frame.format = pix_fmt;
    frame.width = fi.frame_width as i32;
    frame.height = fi.frame_height as i32;
    for (c, plane) in planes.iter().enumerate() {
        let mut bytes = Vec::with_capacity(plane.data.len() * 2);
        for v in &plane.data {
            bytes.extend_from_slice(&v.to_ne_bytes());
        }
        frame.buf[c] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[c] = (plane.linesize * 2) as i32;
    }
    Ok(frame)
}

/// Like [`decode_tile_component`] but writing each block at its
/// `(frame_x, frame_y)` position inside the plane.
#[allow(clippy::too_many_arguments)]
fn decode_tile_component_into(
    tile: &ApvTile,
    comp_index: usize,
    tile_x: usize,
    tile_y: usize,
    ti: &ApvDerivedTileInfo,
    header: &ApvFrameHeader,
    plane: &mut Plane,
    log2_chroma_w: usize,
    log2_chroma_h: usize,
) -> Result<(), i32> {
    let sub_w_shift = if comp_index == 0 { 0 } else { log2_chroma_w };
    let sub_h_shift = if comp_index == 0 { 0 } else { log2_chroma_h };

    let tile_start_x = ti.col_starts[tile_x];
    let tile_start_y = ti.row_starts[tile_y];
    let tile_width = ti.col_starts[tile_x + 1] - tile_start_x;
    let tile_height = ti.row_starts[tile_y + 1] - tile_start_y;

    let tile_mb_width = tile_width / APV_MB_WIDTH;
    let tile_mb_height = tile_height / APV_MB_HEIGHT;

    let blk_mb_width = 2 >> sub_w_shift;
    let blk_mb_height = 2 >> sub_h_shift;

    let bit_depth = header.frame_info.bit_depth_minus8 as i32 + 8;

    let mut gbc = GetBitContext::init_get_bits(tile.tile_data[comp_index]);

    let mut qmatrix_scaled = [0i16; 64];
    let level_scale_tab: [i32; 6] = [40, 45, 51, 57, 64, 71];
    let qp = i32::from(tile.tile_header.tile_qp[comp_index]);
    let level_scale = level_scale_tab[(qp % 6) as usize];
    let qp_shift = qp / 6;
    for y in 0..8 {
        for x in 0..8 {
            qmatrix_scaled[y * 8 + x] =
                (level_scale * i32::from(header.q_matrix[comp_index][x * 8 + y])) as i16;
        }
    }

    let mut entropy_state = ApvEntropyState {
        prev_dc: 0,
        prev_k_dc: 5,
        prev_k_level: 0,
    };

    for mb_y in 0..tile_mb_height {
        for mb_x in 0..tile_mb_width {
            for blk_y in 0..blk_mb_height {
                for blk_x in 0..blk_mb_width {
                    let frame_y =
                        (tile_start_y + APV_MB_HEIGHT * mb_y + APV_TR_SIZE * blk_y) >> sub_h_shift;
                    let frame_x =
                        (tile_start_x + APV_MB_WIDTH * mb_x + APV_TR_SIZE * blk_x) >> sub_w_shift;

                    let mut coeff = [0i16; 64];
                    ff_apv_entropy_decode_block(&mut coeff, &mut gbc, &mut entropy_state)?;

                    // Offset view of the destination block: rows are
                    // `plane.linesize` samples apart.
                    let mut block = [0u16; 64];
                    apv_decode_transquant_c(
                        &mut block,
                        8,
                        &coeff,
                        &qmatrix_scaled,
                        bit_depth,
                        qp_shift,
                    );
                    for by in 0..8 {
                        for bx in 0..8 {
                            let dy = frame_y + by;
                            let dx = frame_x + bx;
                            if dy < plane.height && dx < plane.width {
                                plane.data[dy * plane.linesize + dx] = block[by * 8 + bx];
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(())
}
