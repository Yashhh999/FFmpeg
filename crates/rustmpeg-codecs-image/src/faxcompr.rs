//! CCITT fax Group 3 and 4 decompression - port of `libavcodec/faxcompr.c`.
//!
//! Used by the TIFF decoder for `TIFF_CCITT_RLE`, `TIFF_G3` and `TIFF_G4`
//! strips. The C decoder builds three VLC tables once (`ccitt_vlc[2]` and
//! the Group 3 2-D mode table) and then reconstructs each line as an
//! alternating run list, which [`put_line`] packs MSB-first into the
//! destination row.
//!
//! # Safety deviations (malformed input only)
//!
//! Upstream indexes `runs`/`ref` arrays and the destination row without
//! bounds checks, so a corrupt fax stream can read or write out of
//! bounds (undefined behaviour in C). This port bounds-checks every
//! access and returns [`AVERROR_INVALIDDATA`] instead. For valid streams
//! the decoded rows are byte-identical.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{ff_vlc_init_sparse, VlcTable};
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use std::sync::OnceLock;

// `enum TiffCompr` values from libavcodec/tiff.h.
pub const TIFF_CCITT_RLE: u32 = 2;
pub const TIFF_G3: u32 = 3;
pub const TIFF_G4: u32 = 4;

const CCITT_SYMS: usize = 104;

const CCITT_SYMS_TAB: [u16; CCITT_SYMS] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
    50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 128, 192, 256, 320, 384, 448, 512,
    576, 640, 704, 768, 832, 896, 960, 1024, 1088, 1152, 1216, 1280, 1344, 1408, 1472, 1536, 1600,
    1664, 1728, 1792, 1856, 1920, 1984, 2048, 2112, 2176, 2240, 2304, 2368, 2432, 2496, 2560,
];

const CCITT_CODES_BITS: [[u8; CCITT_SYMS]; 2] = [
    [
        0x35, 0x07, 0x07, 0x08, 0x0B, 0x0C, 0x0E, 0x0F, 0x13, 0x14, 0x07, 0x08, 0x08, 0x03, 0x34,
        0x35, 0x2A, 0x2B, 0x27, 0x0C, 0x08, 0x17, 0x03, 0x04, 0x28, 0x2B, 0x13, 0x24, 0x18, 0x02,
        0x03, 0x1A, 0x1B, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D,
        0x04, 0x05, 0x0A, 0x0B, 0x52, 0x53, 0x54, 0x55, 0x24, 0x25, 0x58, 0x59, 0x5A, 0x5B, 0x4A,
        0x4B, 0x32, 0x33, 0x34, 0x1B, 0x12, 0x17, 0x37, 0x36, 0x37, 0x64, 0x65, 0x68, 0x67, 0xCC,
        0xCD, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xDB, 0x98, 0x99, 0x9A, 0x18,
        0x9B, 0x08, 0x0C, 0x0D, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x1C, 0x1D, 0x1E, 0x1F,
    ],
    [
        0x37, 0x02, 0x03, 0x02, 0x03, 0x03, 0x02, 0x03, 0x05, 0x04, 0x04, 0x05, 0x07, 0x04, 0x07,
        0x18, 0x17, 0x18, 0x08, 0x67, 0x68, 0x6C, 0x37, 0x28, 0x17, 0x18, 0xCA, 0xCB, 0xCC, 0xCD,
        0x68, 0x69, 0x6A, 0x6B, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0x6C, 0x6D, 0xDA, 0xDB, 0x54,
        0x55, 0x56, 0x57, 0x64, 0x65, 0x52, 0x53, 0x24, 0x37, 0x38, 0x27, 0x28, 0x58, 0x59, 0x2B,
        0x2C, 0x5A, 0x66, 0x67, 0x0F, 0xC8, 0xC9, 0x5B, 0x33, 0x34, 0x35, 0x6C, 0x6D, 0x4A, 0x4B,
        0x4C, 0x4D, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x52, 0x53, 0x54, 0x55, 0x5A, 0x5B, 0x64,
        0x65, 0x08, 0x0C, 0x0D, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x1C, 0x1D, 0x1E, 0x1F,
    ],
];

const CCITT_CODES_LENS: [[u8; CCITT_SYMS]; 2] = [
    [
        8, 6, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 8,
        8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
        8, 8, 8, 8, 5, 5, 6, 7, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 6,
        9, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    ],
    [
        10, 3, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 7, 8, 8, 9, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11,
        12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
        12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 10, 12, 12, 12, 12, 12, 12, 13,
        13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 11, 11, 11, 12,
        12, 12, 12, 12, 12, 12, 12, 12, 12,
    ],
];

const CCITT_GROUP3_2D_BITS: [u8; 11] = [1, 1, 2, 2, 2, 1, 3, 3, 3, 1, 1];

const CCITT_GROUP3_2D_LENS: [u8; 11] = [4, 3, 7, 6, 3, 1, 3, 6, 7, 7, 9];

struct FaxVlcs {
    /// `ccitt_vlc[2]`: white/black run-length codes.
    ccitt: [VlcTable; 2],
    /// Group 3 2-D mode codes.
    group3_2d: VlcTable,
}

static VLC_TABLES: OnceLock<Option<FaxVlcs>> = OnceLock::new();

fn tables() -> Result<&'static FaxVlcs, i32> {
    VLC_TABLES
        .get_or_init(|| build_tables().ok())
        .as_ref()
        .ok_or(AVERROR_INVALIDDATA)
}

fn build_tables() -> Result<FaxVlcs, i32> {
    let group3_2d = ff_vlc_init_sparse(
        9,
        &CCITT_GROUP3_2D_LENS,
        &CCITT_GROUP3_2D_BITS.map(u32::from),
        None,
    )?;
    let syms: [i32; CCITT_SYMS] = CCITT_SYMS_TAB.map(i32::from);
    let mut ccitt: Vec<VlcTable> = Vec::with_capacity(2);
    for i in 0..2 {
        let codes: [u32; CCITT_SYMS] = CCITT_CODES_BITS[i].map(u32::from);
        ccitt.push(ff_vlc_init_sparse(
            9,
            &CCITT_CODES_LENS[i],
            &codes,
            Some(&syms),
        )?);
    }
    let ccitt: [VlcTable; 2] = ccitt.try_into().map_err(|_| AVERROR_INVALIDDATA)?;
    Ok(FaxVlcs { ccitt, group3_2d })
}

/// `av_log2` for a non-zero value.
#[inline]
fn av_log2(v: u32) -> i32 {
    31 - v.leading_zeros() as i32
}

/// State shared by the line decoders: an alternating run list being
/// filled plus the `runend` bound.
struct RunList<'a> {
    runs: &'a mut [i32],
    idx: usize,
}

impl RunList<'_> {
    /// `*(*runs)++ = v` followed by the C `if (*runs >= runend)` check.
    /// The write itself is bounds-checked (safe deviation).
    fn push(&mut self, v: i32) -> Result<(), i32> {
        if self.idx >= self.runs.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        self.runs[self.idx] = v;
        self.idx += 1;
        if self.idx >= self.runs.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }
}

/// `decode_uncompressed`: returns 1 when the line is complete, 0 when it
/// continues, or an error.
fn decode_uncompressed(
    gb: &mut GetBitContext,
    pix_left: &mut u32,
    runs: &mut RunList,
    mode: &mut i32,
) -> Result<i32, i32> {
    let mut eob = false;
    let mut newmode = 0i32;
    let mut saved_run: i32 = 0;

    loop {
        let mut cw: u32 = 0;
        let mut codes = [0i32; 2];
        loop {
            let peek = gb.show_bits(11);
            if peek == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut cwi = 10 - av_log2(peek);
            if gb.bits_left() < cwi + 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            gb.skip_bits(cwi + 1);
            if cwi > 5 {
                newmode = gb.get_bits1() as i32;
                eob = true;
                cwi -= 6;
            }
            cw = cw.wrapping_add(cwi as u32);
            if cwi != 5 {
                break;
            }
        }

        codes[0] = cw as i32;
        codes[1] = i32::from(!eob);

        for (k, &code) in codes.iter().enumerate() {
            if code != 0 {
                if *mode == (1 - k as i32) {
                    runs.push(saved_run)?;
                    if *pix_left <= saved_run as u32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    *pix_left -= saved_run as u32;
                    saved_run = 0;
                    *mode = 1 - *mode;
                }
                saved_run = saved_run.wrapping_add(code);
            }
        }
        if eob {
            break;
        }
    }

    runs.push(saved_run)?;
    if *pix_left <= saved_run as u32 {
        if *pix_left == saved_run as u32 {
            return Ok(1);
        }
        return Err(AVERROR_INVALIDDATA);
    }
    *pix_left -= saved_run as u32;
    *mode = 1 - *mode;
    if newmode != *mode {
        runs.push(0)?;
        *mode = newmode;
    }
    Ok(0)
}

/// `decode_group3_1d_line`.
fn decode_group3_1d_line(
    gb: &mut GetBitContext,
    mut pix_left: u32,
    runs: &mut RunList,
    vlcs: &FaxVlcs,
) -> Result<(), i32> {
    let mut mode: i32 = 0;
    let mut run: u32 = 0;
    loop {
        if gb.bits_left() <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let t = vlcs.ccitt[mode as usize].get_vlc2(gb, 2);
        run = run.wrapping_add(t as u32);
        if t < 64 {
            runs.push(run as i32)?;
            if pix_left <= run {
                if pix_left == run {
                    break;
                }
                return Err(AVERROR_INVALIDDATA);
            }
            pix_left -= run;
            run = 0;
            mode = 1 - mode;
        } else if t == -1 {
            // Unreachable upstream too (`-1 < 64` takes the branch
            // above), kept for a literal port.
            if gb.bits_left() > 12 && gb.show_bits(12) == 15 {
                gb.skip_bits(12);
                let ret = decode_uncompressed(gb, &mut pix_left, runs, &mut mode)?;
                if ret != 0 {
                    break;
                }
            } else {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }
    runs.push(0)?;
    Ok(())
}

/// `decode_group3_2d_line`.
#[allow(unused_assignments)]
fn decode_group3_2d_line(
    gb: &mut GetBitContext,
    width: u32,
    runs: &mut RunList,
    reference: &mut [i32],
    ref_idx: &mut usize,
    vlcs: &FaxVlcs,
) -> Result<(), i32> {
    let mut mode: i32 = 0;
    let mut saved_run: i32 = 0;
    let mut offs: u32 = 0;
    let mut run: u32 = 0;

    let next_ref = |reference: &[i32], idx: &mut usize| -> Result<i32, i32> {
        if *idx >= reference.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let v = reference[*idx];
        *idx += 1;
        Ok(v)
    };

    let mut run_off = next_ref(reference, ref_idx)?;

    while offs < width {
        if gb.bits_left() <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let cmode = vlcs.group3_2d.get_vlc2(gb, 1);
        if cmode == -1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if cmode == 0 {
            // pass mode
            if run_off < width as i32 {
                run_off += next_ref(reference, ref_idx)?;
            }
            run = (run_off as u32).wrapping_sub(offs);
            offs = run_off as u32;
            if run_off < width as i32 {
                run_off += next_ref(reference, ref_idx)?;
            }
            if offs > width {
                return Err(AVERROR_INVALIDDATA);
            }
            saved_run = saved_run.wrapping_add(run as i32);
        } else if cmode == 1 {
            // horizontal mode
            for _k in 0..2 {
                run = 0;
                loop {
                    if gb.bits_left() <= 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let t = vlcs.ccitt[mode as usize].get_vlc2(gb, 2);
                    if t == -1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    run = run.wrapping_add(t as u32);
                    if t < 64 {
                        break;
                    }
                }
                runs.push((run.wrapping_add(saved_run as u32)) as i32)?;
                saved_run = 0;
                offs = offs.wrapping_add(run);
                if offs > width || run > width {
                    return Err(AVERROR_INVALIDDATA);
                }
                mode = 1 - mode;
            }
        } else if cmode == 9 || cmode == 10 {
            if gb.bits_left() < 3 {
                return Err(AVERROR_INVALIDDATA);
            }
            let xxx = gb.get_bits(3);
            if cmode == 9 && xxx == 7 {
                if saved_run != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut pix_left: u32 = width.wrapping_sub(offs);
                let ret = decode_uncompressed(gb, &mut pix_left, runs, &mut mode)?;
                offs = width.wrapping_sub(pix_left);
                if ret != 0 {
                    break;
                }
            } else {
                return Err(AVERROR_PATCHWELCOME);
            }
        } else {
            // vertical mode
            run = (run_off as u32)
                .wrapping_sub(offs)
                .wrapping_add((cmode - 5) as u32);
            if *ref_idx == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            *ref_idx -= 1;
            run_off = run_off.wrapping_sub(reference[*ref_idx]);
            offs = offs.wrapping_add(run);
            if offs > width || run > width {
                return Err(AVERROR_INVALIDDATA);
            }
            runs.push((run.wrapping_add(saved_run as u32)) as i32)?;
            saved_run = 0;
            mode = 1 - mode;
        }
        // sync line pointers
        while offs < width && run_off as u32 <= offs {
            run_off = run_off.wrapping_add(next_ref(reference, ref_idx)?);
            run_off = run_off.wrapping_add(next_ref(reference, ref_idx)?);
        }
    }

    runs.push(saved_run)?;
    if saved_run != 0 {
        runs.push(0).map_err(|_| -1)?;
    }
    Ok(())
}

/// `put_line`: pack the alternating run list into `dst` MSB-first.
fn put_line(dst: &mut [u8], width: i32, runs: &[i32]) -> Result<(), i32> {
    let mut pb = PutBitContext::with_capacity(dst.len());
    let mut mode: i32 = -1;
    let mut pix_left = width;
    let mut run_idx = 0usize;

    while pix_left > 0 {
        if run_idx >= runs.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut run = runs[run_idx];
        run_idx += 1;
        mode = !mode;
        if run < 0 {
            // C would call put_sbits with a negative length (UB).
            return Err(AVERROR_INVALIDDATA);
        }
        pix_left = pix_left.wrapping_sub(run);
        while run > 16 {
            pb.put_bits(16, if mode != 0 { 0xFFFF } else { 0 });
            run -= 16;
        }
        if run > 0 {
            let v = if mode != 0 { (1u64 << run) - 1 } else { 0 };
            pb.put_bits(run, v);
        }
    }
    pb.flush_put_bits();
    if pb.error() {
        return Err(AVERROR_INVALIDDATA);
    }
    let out = pb.output();
    if out.len() > dst.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    dst[..out.len()].copy_from_slice(out);
    Ok(())
}

/// `find_group3_syncmarker`.
fn find_group3_syncmarker(gb: &mut GetBitContext, mut srcsize: i32) -> i32 {
    let mut state: u32 = u32::MAX;
    srcsize -= gb.get_bits_count();
    while srcsize > 0 {
        srcsize -= 1;
        state = state.wrapping_add(state).wrapping_add(gb.get_bits1());
        if (state & 0xFFF) == 1 {
            return 0;
        }
    }
    -1
}

/// `ff_ccitt_unpack`: decode `height` fax-coded rows of `width` pixels
/// into `dst` (`stride` bytes per row).
///
/// `compr` is one of [`TIFF_CCITT_RLE`], [`TIFF_G3`], [`TIFF_G4`];
/// `opts` is the T4/T6 options value from the TIFF tags.
pub fn ccitt_unpack(
    width: i32,
    height: i32,
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    compr: u32,
    opts: i32,
) -> Result<(), i32> {
    let vlcs = tables()?;
    if width < 0 || height < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let runsize = (width as usize).saturating_add(2);

    let mut runs = vec![0i32; runsize];
    let mut reference = vec![0i32; runsize];
    reference[0] = width;
    // reference[1] and [2] are already zero.

    let mut gb = GetBitContext::init_get_bits(src);
    let has_eol = gb.show_bits(12) == 1 || gb.show_bits(16) == 1;
    let srcsize_bits = (src.len() as i64 * 8) as i32;

    for j in 0..height as usize {
        let row_start = j.saturating_mul(stride);
        if row_start >= dst.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let row_end = row_start.saturating_add(stride).min(dst.len());
        let row = &mut dst[row_start..row_end];

        let mut ref_idx = 0usize;
        let ret: Result<(), i32> = {
            let mut list = RunList {
                runs: &mut runs,
                idx: 0,
            };
            if compr == TIFF_G4 {
                decode_group3_2d_line(
                    &mut gb,
                    width as u32,
                    &mut list,
                    &mut reference,
                    &mut ref_idx,
                    vlcs,
                )
            } else {
                let g3d1 = compr == TIFF_G3 && (opts & 1) == 0;
                if compr != TIFF_CCITT_RLE
                    && has_eol
                    && find_group3_syncmarker(&mut gb, srcsize_bits) < 0
                {
                    break;
                }
                if compr == TIFF_CCITT_RLE || g3d1 || gb.get_bits1() != 0 {
                    decode_group3_1d_line(&mut gb, width as u32, &mut list, vlcs)
                } else {
                    decode_group3_2d_line(
                        &mut gb,
                        width as u32,
                        &mut list,
                        &mut reference,
                        &mut ref_idx,
                        vlcs,
                    )
                }
            }
        };
        if compr == TIFF_CCITT_RLE {
            gb.align_get_bits();
        }

        match ret {
            Err(_) => {
                // upstream re-emits the previous reference line
                put_line(row, width, &reference)?;
            }
            Ok(()) => {
                put_line(row, width, &runs)?;
                std::mem::swap(&mut runs, &mut reference);
            }
        }
    }
    Ok(())
}
