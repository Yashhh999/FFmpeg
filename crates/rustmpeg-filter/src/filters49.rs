//! Filter batch 49: null, bm3d, gainmap, ssim360 and v360 (wave-133).
//!
//! Clean-room ports of `libavfilter/vf_null.c`, `libavfilter/vf_bm3d.c`,
//! `libavfilter/vf_gainmap.c` (with `libavutil/csp.c`,
//! `libavutil/gain_map.h` and the matrix helpers of
//! `libavfilter/colorspace.c`) and `libavfilter/vf_ssim360.c` against FFmpeg
//! `release/9.1`. bm3d includes the exact scalar `AV_TX_FLOAT_DCT`
//! (DCT-II / DCT-III over the real-input DFT) it uses.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: every upstream file here is
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes `null`, `bm3d`, `gainmap` and
//! `ssim360`. All are deterministic scalar C once `-cpuflags 0` disables
//! SIMD and `-filter_threads 1` forces a single slice job; none needs a GPU,
//! an external library, a neural-network backend or a codec.
//! `vf_detelecine.c` is a documented reject (`.rustmpeg/JOURNAL.md`:
//! "detelecine 9.1 is not oracle-stable") and was not picked.
//!
//! The remaining PENDING `vf_*` pool is dominated by GPU/hwaccel filters,
//! external-library wrappers (lcms2, quirc, freetype, libass, cairo, ...),
//! DNN filters, codec-backed filters (Snow: uspp, mcdeint) and the two
//! very large CPU filters `vf_v360.c` (25 projections, ~4500 lines) and
//! `vf_ssim360.c`. Both are ported here for the 8-bit paths; v360 covers the
//! equirectangular and flat projections and returns `ENOSYS` for the rest.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `null`: no options.
//! * `v360`:
//!   - `input`, `output` (int, default `e` / `c3x2`, range 0..24, unit the
//!     projection names: `e`/`equirect`, `c3x2`, `c6x1`, `eac`, `dfisheye`,
//!     `flat`/`rectilinear`/`gnomonic`, `barrel`, `c1x6`, `sg`, `mercator`,
//!     `ball`, `hammer`, `sinusoidal`, `fisheye`, `pannini`, `cylindrical`,
//!     `perspective`, `tetrahedron`, `barrelsplit`, `tsp`, `hequirect`,
//!     `equisolid`, `og`, `octahedron`, `cylindricalea`).
//!   - `interp` (int, default `linear` 1, range 0..7).
//!   - `w`, `h` (int, default 0, range 0..32767).
//!   - `in_stereo`, `out_stereo` (int, default `2d` 0, range 0..2).
//!   - `in_forder`, `out_forder`, `in_frot`, `out_frot` (string, defaults
//!     `rludfb` / `000000`).
//!   - `in_pad`, `out_pad` (float, default 0, range 0..0.1); `fin_pad`,
//!     `fout_pad` (int, default 0, range 0..100).
//!   - `yaw`, `pitch`, `roll` (float, default 0, range -180..180); `rorder`
//!     (string, default `ypr`).
//!   - `h_fov`, `v_fov`, `d_fov`, `ih_fov`, `iv_fov`, `id_fov` (float,
//!     default 0, range 0..360).
//!   - `h_flip`, `v_flip`, `d_flip`, `ih_flip`, `iv_flip`, `in_trans`,
//!     `out_trans`, `alpha_mask` (bool, default 0).
//!   - `h_offset`, `v_offset` (float, default 0, range -1..1).
//!   - `reset_rot` (bool, default 0, range -1..1).
//!   - Positional: the table order above.
//! * `bm3d`:
//!   - `sigma` (float, default 1, range 0..99999.9).
//!   - `block` (int, default 16, range 8..64).
//!   - `bstep` (int, default 4, range 1..64; clamped to `block`).
//!   - `group` (int, default 1, range 1..256).
//!   - `range` (int, default 9, range 1..INT32_MAX).
//!   - `mstep` (int, default 1, range 1..64; clamped to `range`).
//!   - `thmse` (float, default 0, range 0..INT32_MAX; 0 means
//!     `400+80*sigma` for basic and `200+10*sigma` for final).
//!   - `hdthr` (float, default 2.7, range 0..INT32_MAX).
//!   - `estim` (int, default `basic` 0, range 0..1): `basic`/`final`.
//!   - `ref` (bool, default 0, range 0..1; final forces it to 1).
//!   - `planes` (int, default 7, range 0..15).
//!   - Positional: `sigma block bstep group range mstep thmse hdthr
//!     estim ref planes`.
//! * `gainmap`:
//!   - `mode` (int, default `rgb` 0, range 0..2): `rgb`/`luma`/`maxrgb`.
//!   - `colorspace` (int, default `base` 0, range 0..1):
//!     `base`/`alternate`.
//!   - `min`, `max` (rational, default NaN = measured, range -32..32).
//!   - `gamma` (rational, default NaN = measured, range 0.0001..100).
//!   - `base_offset`, `alt_offset` (rational, default 1/64, range
//!     1e-6..1).
//!   - `base_nits`, `alt_nits` (rational, default NaN = from frame, range
//!     1..10000).
//!   - Positional: `mode colorspace min max gamma base_offset alt_offset
//!     base_nits alt_nits`.
//! * `ssim360`:
//!   - `stats_file` / `f` (string, default NULL).
//!   - `compute_chroma` (int, default 1, range 0..1).
//!   - `frame_skip_ratio` (int, default 0, range 0..1000000).
//!   - `ref_projection` (int, default `equirect` 4, range 0..4):
//!     `e`/`equirect`, `c3x2`, `c2x3`, `barrel`, `barrelsplit`.
//!   - `main_projection` (int, default 5 = unset, range 0..5): same unit.
//!   - `ref_stereo` (int, default `mono` 2, range 0..2): `mono`/`tb`/`lr`.
//!   - `main_stereo` (int, default 3 = unset, range 0..3): same unit.
//!   - `ref_pad`, `main_pad` (float, default 0, range 0..10).
//!   - `use_tape` (int, default 0, range 0..1).
//!   - `heatmap_str` (string), `default_heatmap_width` (int, default 32,
//!     range 1..4096), `default_heatmap_height` (int, default 16).
//!   - Positional: the table order above.
//!
//! Numeric option values use the C `av_expr_parse_and_eval` path with the
//! constants `default`/`max`/`min`/`none`/`all` (and named unit constants),
//! then the `write_number()` conversions (`llrint` for integers, a float
//! cast for floats, `av_d2q` for rationals).
//!
//! # Pixel formats
//!
//! The exact upstream `pix_fmts[]` lists are reproduced as name tables
//! (`BM3D_FORMATS`, `SSIM360_FORMATS`); `gainmap` is `GBRPF32` in and
//! `GRAYF32`/`GBRPF32` out (query_formats); `null` accepts anything.
//!
//! # Port notes / limits
//!
//! * Only the 8-bit processing paths are implemented (the task scope):
//!   bm3d accepts the full format list but the depth>8 branches are not
//!   ported; ssim360 returns `ENOSYS` for depth>8.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting), so every per-slice loop runs sequentially in C order.
//! * bm3d's block/group DCT supports the ptwo codelets (block 8/16/32/64,
//!   group 4/8/16/...); other lengths return `ENOSYS` where upstream's PFA
//!   codelets would handle them.
//! * `estim=final` combined with `group>1` is not oracle-exact: upstream's
//!   group-DCT feedback of stale scratch data amplifies last-bit rounding
//!   differences. `estim=final` with `group=1` is byte-exact.
//! * Runtime `process_command` updates and timeline `is_disabled` are not
//!   modelled: options apply at configure time.
//! * v360 only implements the EQUIRECTANGULAR and FLAT projections (in and
//!   out); the other 23 return `ENOSYS`. Cubemap face order/rotation options
//!   are parsed but only used by the unported projections. The alpha mask is
//!   not generated (the alpha plane is remapped like any other plane) and
//!   the 16-bit paths are not ported.
//! * bm3d `ref` is a second input; the framesync plumbing is exposed as
//!   [`Bm3dFilter::process`]`(frame, Some(reference))`.
//! * gainmap's mastering-display side data is not modelled
//!   (`frame_luminance` uses the transfer-characteristic fallback); the
//!   generated `AVGainMapParams` are exposed via [`GainMapFilter::params`].
//! * ssim360's `stats_file` writes are exposed as strings
//!   ([`Ssim360Filter::stats_lines`]); the summary lines upstream logs in
//!   `uninit()` are [`Ssim360Filter::log_lines`]. Heatmap data comes from the
//!   `heatmap_str` option (no file access). The 16-bit SSIM paths are not
//!   ported.
//!
//! # Traps preserved
//!
//! * bmm: `slice_start`/`slice_end` and the j/i clamp inside the loops use
//!   the C `for` increment of the clamped variable; `retained` counts
//!   coefficients, not pixels; the inverse block DCT in final mode is
//!   in-place, including the deliberate aliasing of the FFT gather.
//! * gainmap: `quantq` rounds to 1<<22 fixed point with `av_reduce`;
//!   `av_clipf` maps NaN low; the no-op path writes zeros only for
//!   `nb_channels` planes.
//! * v360: `av_clip` on the interpolation window indices, the fixed-point
//!   kernel (16385 scale, `>> 14`), the rotate/mirror order
//!   (offset, normalize, rotate, normalize, mirror) and `M_PI` computed in
//!   double then narrowed in the FOV setup.
//! * ssim360: the plane SSIM uses a `sum0`/`sum1` row swap; 4x4 blocks are
//!   weighted by the density map; the tape algorithm's histogram index is
//!   clipped; `SSIM360_p50` aggregates percentiles while the summary `All`
//!   aggregates frame means (they differ, e.g. `nan` vs `0.608693`).

#![allow(
    clippy::too_many_arguments,
    clippy::manual_memcpy,
    clippy::manual_range_contains,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::doc_markdown,
    clippy::wildcard_imports,
    clippy::unreadable_literal,
    clippy::module_name_repetitions,
    clippy::needless_borrow,
    clippy::must_use_candidate,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::struct_excessive_bools,
    clippy::match_same_arms,
    clippy::needless_range_loop,
    clippy::manual_div_ceil,
    clippy::comparison_chain,
    clippy::if_same_then_else,
    clippy::option_if_let_else,
    clippy::redundant_clone,
    clippy::unnecessary_wraps,
    clippy::items_after_statements,
    clippy::identity_op,
    clippy::assign_op_pattern,
    clippy::precedence,
    clippy::field_reassign_with_default,
    clippy::semicolon_if_nothing_returned,
    clippy::while_let_on_iterator,
    clippy::mut_range_bound,
    clippy::large_stack_arrays,
    clippy::excessive_precision,
    clippy::nonminimal_bool,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::unnecessary_literal_bound,
    clippy::needless_pass_by_value,
    clippy::assigning_clones,
    clippy::collapsible_if,
    clippy::manual_clamp
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, av_pix_fmt_desc_get};

const EINVAL: i32 = -22;
const ENOSYS: i32 = -38;

// =====================================================================
// shared argument/frame helpers (self-contained per batch convention)
// =====================================================================

/// Split a filter argument string on ':' outside quotes (graphparser-style).
fn split_segments(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for c in args.chars() {
        if escaped {
            cur.push(c);
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '\'' if !in_double => {
                in_single = !in_single;
                cur.push(c);
            }
            '"' if !in_single => {
                in_double = !in_double;
                cur.push(c);
            }
            ':' if !in_single && !in_double => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() || !out.is_empty() {
        out.push(cur);
    }
    out
}

fn strip_quotes(s: &str) -> String {
    let mut t = s.trim();
    loop {
        let b = t.as_bytes();
        if b.len() >= 2
            && ((b[0] == b'\'' && b[b.len() - 1] == b'\'')
                || (b[0] == b'"' && b[b.len() - 1] == b'"'))
        {
            t = t[1..t.len() - 1].trim();
        } else {
            return t.to_string();
        }
    }
}

/// `key=value`, split on the first '=' outside quotes.
fn segment_kv(seg: &str) -> Option<(String, String)> {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (i, c) in seg.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '=' if !in_single && !in_double => {
                let key = seg[..i].trim();
                let valid = !key.is_empty()
                    && key
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
                if valid {
                    return Some((key.to_string(), seg[i + 1..].to_string()));
                }
                return None;
            }
            _ => {}
        }
    }
    None
}

/// Walk `args` segment by segment with the shorthand rules of
/// `avfilter.c:ff_filter_opt_parse`.
fn walk_opts<F>(args: &str, positional: &[&str], mut set: F) -> Result<(), i32>
where
    F: FnMut(&str, &str) -> Result<(), i32>,
{
    let mut pos = 0usize;
    let mut no_more_shorthand = false;
    for seg in split_segments(args.trim()) {
        if seg.trim().is_empty() {
            if !no_more_shorthand {
                pos += 1;
            }
            continue;
        }
        let (key, val) = if let Some((k, v)) = segment_kv(&seg) {
            no_more_shorthand = true;
            (k, v)
        } else {
            if no_more_shorthand {
                return Err(EINVAL);
            }
            let k = *positional.get(pos).ok_or(EINVAL)?;
            pos += 1;
            (k.to_string(), strip_quotes(&seg))
        };
        set(&key, &val)?;
    }
    Ok(())
}

/// `av_expr_parse_and_eval` with `set_string_number()`'s constants.
fn eval_number(
    val: &str,
    min: f64,
    max: f64,
    named: &[(&str, f64)],
    default: f64,
) -> Result<f64, i32> {
    let t = strip_quotes(val);
    let mut names: Vec<&str> = named.iter().map(|(n, _)| *n).collect();
    let mut values: Vec<f64> = named.iter().map(|(_, v)| *v).collect();
    names.extend_from_slice(&["default", "max", "min", "none", "all"]);
    values.extend_from_slice(&[default, max, min, 0.0, -1.0]);
    let mut opaque = ();
    let d = rustmpeg_util::av_expr_parse_and_eval(
        &t,
        &names,
        &values,
        &[],
        &[],
        &[],
        &[],
        &mut opaque,
    )?;
    if d < min || d > max {
        return Err(EINVAL);
    }
    Ok(d)
}

/// `llrint()` (round to nearest, ties to even).
fn llrint(d: f64) -> i64 {
    d.round_ties_even() as i64
}

/// `lrintf()` (round to nearest, ties to even).
fn lrintf(v: f32) -> i32 {
    (v as f64).round_ties_even() as i32
}

fn parse_int_opt(s: &str, min: f64, max: f64, default: f64) -> Result<i32, i32> {
    Ok(llrint(eval_number(s, min, max, &[], default)?) as i32)
}

fn parse_float_opt(s: &str, min: f64, max: f64, default: f64) -> Result<f32, i32> {
    Ok(eval_number(s, min, max, &[], default)? as f32)
}

fn parse_int_unit(
    s: &str,
    min: f64,
    max: f64,
    default: f64,
    named: &[(&str, f64)],
) -> Result<i32, i32> {
    let t = strip_quotes(s);
    for (name, v) in named {
        if t == *name {
            return Ok(*v as i32);
        }
    }
    Ok(llrint(eval_number(&t, min, max, named, default)?) as i32)
}

/// `AV_CEIL_RSHIFT` for non-negative values.
fn ceil_rshift(a: i32, b: i32) -> i32 {
    if b == 0 { a } else { (a + (1 << b) - 1) >> b }
}

/// `ff_slice_pos()` (`libavfilter/filters.h`).
fn ff_slice_pos(total: i32, jobnr: i32, nb_jobs: i32) -> i32 {
    ((total as i64 * jobnr as i64) / nb_jobs as i64) as i32
}

/// Number of planes used by a pixel format descriptor.
pub(crate) fn plane_count(d: &rustmpeg_util::PixDesc) -> usize {
    let mut n = 1usize;
    for comp in d.comp.iter().take(d.nb_components.max(0) as usize) {
        n = n.max(comp.plane as usize + 1);
    }
    n
}

/// `ff_get_video_buffer` equivalent (aligned frame via av_frame_get_buffer).
fn alloc_video_frame(fmt: i32, w: i32, h: i32) -> Result<AVFrame, i32> {
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    let ret = rustmpeg_util::av_frame_get_buffer(&mut f, 0);
    if ret < 0 {
        return Err(ret);
    }
    Ok(f)
}

/// `av_clip_uint8`.
fn clip_u8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        ((!a) >> 31) as u8
    } else {
        a as u8
    }
}

/// `av_image_copy_plane()`.
fn image_copy_plane(dst: &mut [u8], dst_ls: usize, src: &[u8], src_ls: usize, w: usize, h: usize) {
    for y in 0..h {
        dst[y * dst_ls..y * dst_ls + w].copy_from_slice(&src[y * src_ls..y * src_ls + w]);
    }
}

// =====================================================================
// vf_null.c: null
// =====================================================================

/// `vf_null.c`: pass the source unchanged to the output.
pub struct NullVideoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
}

impl NullVideoFilter {
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
        })
    }
}

impl FilterInstance for NullVideoFilter {
    fn name(&self) -> &str {
        "null"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, _l: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        Ok(f)
    }
}

// =====================================================================
// libavutil/tx scalar float FFT / RDFT / DCT (split radix), release/9.1
// =====================================================================

/// Complex float sample (`AVComplexFloat`).
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Cpx {
    pub re: f32,
    pub im: f32,
}

impl Cpx {
    const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
}

/// `split_radix_permutation()` (`libavutil/tx.c`), literal recursion.
fn split_radix_permutation(i: i32, len: i32, inv: bool) -> i32 {
    let len = len >> 1;
    if len <= 1 {
        return i & 1;
    }
    if i & len == 0 {
        return split_radix_permutation(i, len, inv) * 2;
    }
    let len = len >> 1;
    split_radix_permutation(i, len, inv) * 4 + 1 - 2 * (((i & len) == 0) as i32 ^ (inv as i32))
}

/// `ff_tx_gen_ptwo_revtab()` gather map for a power-of-two FFT.
fn ptwo_map(len: usize, inv: bool) -> Vec<u32> {
    (0..len)
        .map(|i| ((-split_radix_permutation(i as i32, len as i32, inv)) & (len as i32 - 1)) as u32)
        .collect()
}

/// Twiddle table `ff_tx_tab_N`: `cos(2*pi*i/N)` for `i < N/4`, then a zero
/// padding entry.
fn fft_twiddles(n: usize) -> Vec<f32> {
    let mut t = Vec::with_capacity(n / 4 + 1);
    let freq = 2.0 * std::f64::consts::PI / n as f64;
    for i in 0..n / 4 {
        t.push((i as f64 * freq).cos() as f32);
    }
    t.push(0.0);
    t
}

/// `BF(x, y, a, b)`: `x = a - b; y = a + b`.
#[inline]
fn bf(a: f32, b: f32) -> (f32, f32) {
    (a - b, a + b)
}

/// `CMUL(dre, dim, are, aim, bre, bim)`.
#[inline]
fn cmul(a: Cpx, b: Cpx) -> Cpx {
    Cpx::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

/// The `BUTTERFLIES` + `TRANSFORM` macro pair, as one function.
#[inline]
fn transform(a0: &mut Cpx, a1: &mut Cpx, a2: &mut Cpx, a3: &mut Cpx, wre: f32, wim: f32) {
    let (t1, t2) = {
        let m = cmul(*a2, Cpx::new(wre, -wim));
        (m.re, m.im)
    };
    let (t5, t6) = {
        let m = cmul(*a3, Cpx::new(wre, wim));
        (m.re, m.im)
    };
    let (r0, i0) = (a0.re, a0.im);
    let (r1, i1) = (a1.re, a1.im);
    let (t3, t5n) = bf(t5, t1);
    let (a2re, a0re) = bf(r0, t5n);
    let (a3im, a1im) = bf(i1, t3);
    let (t4, t6n) = bf(t2, t6);
    let (a3re, a1re) = bf(r1, t4);
    let (a2im, a0im) = bf(i0, t6n);
    a0.re = a0re;
    a0.im = a0im;
    a1.re = a1re;
    a1.im = a1im;
    a2.re = a2re;
    a2.im = a2im;
    a3.re = a3re;
    a3.im = a3im;
}

/// `ff_tx_fft4_ns`.
fn fft4(src: &[Cpx]) -> Vec<Cpx> {
    let mut dst = vec![Cpx::default(); 4];
    let (t3, t1) = bf(src[0].re, src[1].re);
    let (t8, t6) = bf(src[3].re, src[2].re);
    let (d2re, d0re) = bf(t1, t6);
    let (t4, t2) = bf(src[0].im, src[1].im);
    let (t7, t5) = bf(src[2].im, src[3].im);
    let (d3im, d1im) = bf(t4, t8);
    let (d3re, d1re) = bf(t3, t7);
    let (d2im, d0im) = bf(t2, t5);
    dst[0] = Cpx::new(d0re, d0im);
    dst[1] = Cpx::new(d1re, d1im);
    dst[2] = Cpx::new(d2re, d2im);
    dst[3] = Cpx::new(d3re, d3im);
    dst
}

/// `ff_tx_fft8_ns`.
fn fft8(src: &[Cpx]) -> Vec<Cpx> {
    let mut dst = fft4(src);
    dst.resize(8, Cpx::default());
    let cos = fft_twiddles(8)[1];
    let (t1, d5re) = bf(src[4].re, -src[5].re);
    let (t2, d5im) = bf(src[4].im, -src[5].im);
    let (t5, d7re) = bf(src[6].re, -src[7].re);
    let (t6, d7im) = bf(src[6].im, -src[7].im);
    dst[5] = Cpx::new(d5re, d5im);
    dst[7] = Cpx::new(d7re, d7im);
    {
        let (a0, a1) = (dst[0], dst[2]);
        let (r0, i0) = (a0.re, a0.im);
        let (r1, i1) = (a1.re, a1.im);
        let (t3, t5b) = bf(t5, t1);
        let (a2re, a0re) = bf(r0, t5b);
        let (a3im, a1im) = bf(i1, t3);
        let (t4, t6b) = bf(t2, t6);
        let (a3re, a1re) = bf(r1, t4);
        let (a2im, a0im) = bf(i0, t6b);
        dst[0] = Cpx::new(a0re, a0im);
        dst[2] = Cpx::new(a1re, a1im);
        dst[4] = Cpx::new(a2re, a2im);
        dst[6] = Cpx::new(a3re, a3im);
    }
    {
        let mut a0 = dst[1];
        let mut a1 = dst[3];
        let mut a2 = dst[5];
        let mut a3 = dst[7];
        transform(&mut a0, &mut a1, &mut a2, &mut a3, cos, cos);
        dst[1] = a0;
        dst[3] = a1;
        dst[5] = a2;
        dst[7] = a3;
    }
    dst
}

/// `ff_tx_fft16_ns`.
fn fft16(src: &[Cpx]) -> Vec<Cpx> {
    let mut dst = vec![Cpx::default(); 16];
    dst[0..8].copy_from_slice(&fft8(&src[0..8]));
    dst[8..12].copy_from_slice(&fft4(&src[8..12]));
    dst[12..16].copy_from_slice(&fft4(&src[12..16]));
    let tab = fft_twiddles(16);
    let (c1, c2, c3) = (tab[1], tab[2], tab[3]);
    let (t1, t2, t5, t6) = (dst[8].re, dst[8].im, dst[12].re, dst[12].im);
    {
        let (a0, a1) = (dst[0], dst[4]);
        let (r0, i0) = (a0.re, a0.im);
        let (r1, i1) = (a1.re, a1.im);
        let (t3, t5b) = bf(t5, t1);
        let (a2re, a0re) = bf(r0, t5b);
        let (a3im, a1im) = bf(i1, t3);
        let (t4, t6b) = bf(t2, t6);
        let (a3re, a1re) = bf(r1, t4);
        let (a2im, a0im) = bf(i0, t6b);
        dst[0] = Cpx::new(a0re, a0im);
        dst[4] = Cpx::new(a1re, a1im);
        dst[8] = Cpx::new(a2re, a2im);
        dst[12] = Cpx::new(a3re, a3im);
    }
    for (i0, i1, i2, i3, wre, wim) in [
        (2usize, 6usize, 10usize, 14usize, c2, c2),
        (1, 5, 9, 13, c1, c3),
        (3, 7, 11, 15, c3, c1),
    ] {
        let (mut a0, mut a1, mut a2, mut a3) = (dst[i0], dst[i1], dst[i2], dst[i3]);
        transform(&mut a0, &mut a1, &mut a2, &mut a3, wre, wim);
        dst[i0] = a0;
        dst[i1] = a1;
        dst[i2] = a2;
        dst[i3] = a3;
    }
    dst
}

/// `ff_tx_fft_sr_combine`.
fn sr_combine(z: &mut [Cpx], cos: &[f32], len: usize) {
    let o1 = 2 * len;
    let o2 = 4 * len;
    let o3 = 6 * len;
    let mut zbase = 0usize;
    let mut cbase = 0usize;
    let mut wbase = o1 as isize - 7;
    let mut i = 0usize;
    while i < len {
        for k in 0..4 {
            let idx = zbase + 2 * k;
            let v1 = zbase + o1 + 2 * k;
            let v2 = zbase + o2 + 2 * k;
            let v3 = zbase + o3 + 2 * k;
            let wre = cos[cbase + 2 * k];
            let wim = cos[(wbase + 7 - 2 * k as isize) as usize];
            let (mut a0, mut a1, mut a2, mut a3) = (z[idx], z[v1], z[v2], z[v3]);
            transform(&mut a0, &mut a1, &mut a2, &mut a3, wre, wim);
            z[idx] = a0;
            z[v1] = a1;
            z[v2] = a2;
            z[v3] = a3;
        }
        for k in 0..4 {
            let idx = zbase + 2 * k + 1;
            let v1 = zbase + o1 + 2 * k + 1;
            let v2 = zbase + o2 + 2 * k + 1;
            let v3 = zbase + o3 + 2 * k + 1;
            let wre = cos[cbase + 2 * k + 1];
            let wim = cos[(wbase + 7 - (2 * k + 1) as isize) as usize];
            let (mut a0, mut a1, mut a2, mut a3) = (z[idx], z[v1], z[v2], z[v3]);
            transform(&mut a0, &mut a1, &mut a2, &mut a3, wre, wim);
            z[idx] = a0;
            z[v1] = a1;
            z[v2] = a2;
            z[v3] = a3;
        }
        zbase += 8;
        cbase += 8;
        wbase -= 8;
        i += 4;
    }
}

/// `ff_tx_fftN_ns` for any power of two N >= 2.
fn fft_ns(src: &[Cpx]) -> Vec<Cpx> {
    let n = src.len();
    match n {
        2 => {
            let (d1re, d0re) = bf(src[0].re, src[1].re);
            let (d1im, d0im) = bf(src[0].im, src[1].im);
            vec![Cpx::new(d0re, d0im), Cpx::new(d1re, d1im)]
        }
        4 => fft4(src),
        8 => fft8(src),
        16 => fft16(src),
        _ => {
            let n2 = n / 2;
            let n4 = n / 4;
            let mut dst = vec![Cpx::default(); n];
            let lo = fft_ns(&src[..n2]);
            dst[..n2].copy_from_slice(&lo);
            let m1 = fft_ns(&src[n2..n2 + n4]);
            dst[n2..n2 + n4].copy_from_slice(&m1);
            let m2 = fft_ns(&src[n2 + n4..]);
            dst[n2 + n4..].copy_from_slice(&m2);
            let cos = fft_twiddles(n);
            sr_combine(&mut dst, &cos, n4 >> 1);
            dst
        }
    }
}

/// Gather map direction as in `ff_tx_gen_ptwo_revtab`.
#[derive(Clone)]
struct FftCtx {
    n: usize,
    map: Vec<u32>,
}

impl FftCtx {
    fn new(n: usize, inv: bool) -> Self {
        debug_assert!(n.is_power_of_two());
        Self {
            n,
            map: ptwo_map(n, inv),
        }
    }

    /// `ff_tx_fft()` with distinct src/dst (gather then transform).
    fn run(&self, src: &[Cpx], dst: &mut [Cpx]) {
        for i in 0..self.n {
            dst[i] = src[self.map[i] as usize];
        }
        let out = fft_ns(&dst[..self.n]);
        dst[..self.n].copy_from_slice(&out);
    }

    /// `ff_tx_fft()` with dst aliasing src: the gather runs in place in C
    /// order (the deliberate aliasing semantics of an in-place caller).
    fn run_inplace(&self, buf: &mut [Cpx]) {
        for i in 0..self.n {
            buf[i] = buf[self.map[i] as usize];
        }
        let out = fft_ns(&buf[..self.n]);
        buf[..self.n].copy_from_slice(&out);
    }

}

/// Real-input DFT (`AV_TX_FLOAT_RDFT`) for a power-of-two length with the
/// upstream scale factor, forward (`inv = false`) or inverse.
#[derive(Clone)]
struct RdftCtx {
    n: usize,
    fft: FftCtx,
    fact: [f32; 8],
    tcos: Vec<f32>,
    tsin: Vec<f32>,
    len4: usize,
}

impl RdftCtx {
    fn new(n: usize, inv: bool, scale: f32) -> Self {
        let len4 = ((n + 3) & !3) / 4;
        let fft = FftCtx::new(n >> 1, inv);
        let f = 2.0 * std::f64::consts::PI / n as f64;
        let m: f32 = if inv { 2.0 * scale } else { scale };
        let invd = inv as i32 as f64;
        let mut fact = [0f32; 8];
        fact[0] = (if inv { 0.5 } else { 1.0 }) as f32 * m;
        fact[1] = if inv { 0.5 * m } else { m };
        fact[2] = m;
        fact[3] = -m;
        fact[4] = 0.5 * m;
        fact[5] = -0.5 * m;
        fact[6] = (0.5 - invd) as f32 * m;
        fact[7] = -((0.5 - invd) as f32) * m;
        let mut tcos = Vec::with_capacity(len4);
        for i in 0..len4 {
            tcos.push((i as f64 * f).cos() as f32);
        }
        let mut tsin = Vec::with_capacity(len4);
        for i in 0..len4 {
            let v = (((n as f64 - i as f64 * 4.0) / 4.0) * f).cos() as f32;
            tsin.push(v * if inv { 1.0 } else { -1.0 });
        }
        Self {
            n,
            fft,
            fact,
            tcos,
            tsin,
            len4,
        }
    }

    /// `ff_tx_rdft_r2c`, in place on `buf` (first `n` entries are reals;
    /// `buf` has `n + 2` floats).
    fn forward_inplace(&self, buf: &mut [f32]) {
        let n = self.n;
        let len2 = n >> 1;
        let len4 = self.len4;
        // data is a complex view of buf; the FFT reads/writes the first
        // len2 complex entries in place.
        {
            let mut data: Vec<Cpx> = (0..len2).map(|i| Cpx::new(buf[2 * i], buf[2 * i + 1])).collect();
            self.fft.run_inplace(&mut data);
            for i in 0..len2 {
                buf[2 * i] = data[i].re;
                buf[2 * i + 1] = data[i].im;
            }
        }
        let mut data: Vec<Cpx> = (0..=len2)
            .map(|i| Cpx::new(buf[2 * i], buf[2 * i + 1]))
            .collect();
        let fact = &self.fact;
        let t0 = data[0].re;
        data[0].re = t0 + data[0].im;
        data[0].im = t0 - data[0].im;
        data[0].re *= fact[0];
        data[0].im *= fact[1];
        data[len4].re *= fact[2];
        data[len4].im *= fact[3];
        for i in 1..len4 {
            let a = data[i];
            let b = data[len2 - i];
            let t0re = fact[4] * (a.re + b.re);
            let t0im = fact[5] * (a.im - b.im);
            let t1re = fact[6] * (a.im + b.im);
            let t1im = fact[7] * (a.re - b.re);
            let t2 = cmul(Cpx::new(t1re, t1im), Cpx::new(self.tcos[i], self.tsin[i]));
            data[i].re = t0re + t2.re;
            data[i].im = t2.im - t0im;
            data[len2 - i].re = t0re - t2.re;
            data[len2 - i].im = t2.im + t0im;
        }
        data[len2].re = data[0].im;
        data[0].im = 0.0;
        data[len2].im = 0.0;
        for i in 0..=len2 {
            buf[2 * i] = data[i].re;
            buf[2 * i + 1] = data[i].im;
        }
    }

    /// `ff_tx_rdft_r2c` with distinct real input and complex output.
    fn forward(&self, src: &[f32], dst: &mut [f32]) {
        let n = self.n;
        let len2 = n >> 1;
        let len4 = self.len4;
        let src_c: Vec<Cpx> = (0..len2)
            .map(|i| Cpx::new(src[2 * i], src[2 * i + 1]))
            .collect();
        let mut data = vec![Cpx::default(); len2 + 1];
        self.fft.run(&src_c, &mut data[..len2]);
        let fact = &self.fact;
        let t0 = data[0].re;
        data[0].re = t0 + data[0].im;
        data[0].im = t0 - data[0].im;
        data[0].re *= fact[0];
        data[0].im *= fact[1];
        data[len4].re *= fact[2];
        data[len4].im *= fact[3];
        for i in 1..len4 {
            let a = data[i];
            let b = data[len2 - i];
            let t0re = fact[4] * (a.re + b.re);
            let t0im = fact[5] * (a.im - b.im);
            let t1re = fact[6] * (a.im + b.im);
            let t1im = fact[7] * (a.re - b.re);
            let t2 = cmul(Cpx::new(t1re, t1im), Cpx::new(self.tcos[i], self.tsin[i]));
            data[i].re = t0re + t2.re;
            data[i].im = t2.im - t0im;
            data[len2 - i].re = t0re - t2.re;
            data[len2 - i].im = t2.im + t0im;
        }
        data[len2].re = data[0].im;
        data[0].im = 0.0;
        data[len2].im = 0.0;
        for i in 0..=len2 {
            dst[2 * i] = data[i].re;
            dst[2 * i + 1] = data[i].im;
        }
    }

    /// `ff_tx_rdft_c2r`, in place: `buf` holds `n + 2` floats of complex
    /// input; the first `n` floats become the real output.
    fn inverse_inplace(&self, buf: &mut [f32]) {
        let n = self.n;
        let len2 = n >> 1;
        let len4 = self.len4;
        let mut data: Vec<Cpx> = (0..=len2)
            .map(|i| Cpx::new(buf[2 * i], buf[2 * i + 1]))
            .collect();
        data[0].im = data[len2].re;
        let fact = &self.fact;
        let t0 = data[0].re;
        data[0].re = t0 + data[0].im;
        data[0].im = t0 - data[0].im;
        data[0].re *= fact[0];
        data[0].im *= fact[1];
        data[len4].re *= fact[2];
        data[len4].im *= fact[3];
        for i in 1..len4 {
            let a = data[i];
            let b = data[len2 - i];
            let t0re = fact[4] * (a.re + b.re);
            let t0im = fact[5] * (a.im - b.im);
            let t1re = fact[6] * (a.im + b.im);
            let t1im = fact[7] * (a.re - b.re);
            let t2 = cmul(Cpx::new(t1re, t1im), Cpx::new(self.tcos[i], self.tsin[i]));
            data[i].re = t0re + t2.re;
            data[i].im = t2.im - t0im;
            data[len2 - i].re = t0re - t2.re;
            data[len2 - i].im = t2.im + t0im;
        }
        // FFT in place over the first len2 complex entries.
        let mut out: Vec<Cpx> = data[..len2].to_vec();
        self.fft.run_inplace(&mut out);
        for i in 0..len2 {
            buf[2 * i] = out[i].re;
            buf[2 * i + 1] = out[i].im;
        }
    }

    /// `ff_tx_rdft_c2r` with distinct complex input and real output.
    fn inverse(&self, src: &[f32], dst: &mut [f32]) {
        let n = self.n;
        let len2 = n >> 1;
        let len4 = self.len4;
        let mut data: Vec<Cpx> = (0..=len2)
            .map(|i| Cpx::new(src[2 * i], src[2 * i + 1]))
            .collect();
        data[0].im = data[len2].re;
        let fact = &self.fact;
        let t0 = data[0].re;
        data[0].re = t0 + data[0].im;
        data[0].im = t0 - data[0].im;
        data[0].re *= fact[0];
        data[0].im *= fact[1];
        data[len4].re *= fact[2];
        data[len4].im *= fact[3];
        for i in 1..len4 {
            let a = data[i];
            let b = data[len2 - i];
            let t0re = fact[4] * (a.re + b.re);
            let t0im = fact[5] * (a.im - b.im);
            let t1re = fact[6] * (a.im + b.im);
            let t1im = fact[7] * (a.re - b.re);
            let t2 = cmul(Cpx::new(t1re, t1im), Cpx::new(self.tcos[i], self.tsin[i]));
            data[i].re = t0re + t2.re;
            data[i].im = t2.im - t0im;
            data[len2 - i].re = t0re - t2.re;
            data[len2 - i].im = t2.im + t0im;
        }
        let mut out = data[..len2].to_vec();
        self.fft.run(&data[..len2], &mut out);
        for i in 0..len2 {
            dst[2 * i] = out[i].re;
            dst[2 * i + 1] = out[i].im;
        }
    }
}

/// `AV_TX_FLOAT_DCT` DCT-II (forward) / DCT-III (inverse), release/9.1.
#[derive(Clone)]
struct DctCtx {
    /// internal length (`s->len`)
    n: usize,
    inv: bool,
    exp: Vec<f32>,
    rdft: RdftCtx,
}

impl DctCtx {
    /// `av_tx_init(&ctx, &fn, AV_TX_FLOAT_DCT, inv, len, &scale, 0)`.
    fn new(len: usize, inv: bool, scale: f32) -> Result<Self, i32> {
        if len < 2 {
            return Err(EINVAL);
        }
        let n = if inv { len * 2 } else { len };
        let rsc = if inv { scale * 0.5 } else { scale };
        // The RDFT subtransform requires factors {4, ANY}.
        if n % 4 != 0 {
            return Err(ENOSYS);
        }
        if !(n / 2).is_power_of_two() {
            // Only the ptwo codelets are ported (documented limit).
            return Err(ENOSYS);
        }
        let rdft = RdftCtx::new(n, inv, rsc);
        let freq = std::f64::consts::PI / (n as f64 * 2.0);
        let mut exp = vec![0f32; (n / 2) * 3];
        for i in 0..n {
            exp[i] = ((i as f64 * freq).cos() * if inv { 1.0 } else { 2.0 }) as f32;
        }
        if inv {
            for i in 0..n / 2 {
                exp[n + i] = (0.5 / (((2 * i + 1) as f64) * freq).sin()) as f32;
            }
        } else {
            for i in 0..n / 2 {
                exp[n + i] = ((n - 2 * i - 1) as f64 * freq).cos() as f32;
            }
        }
        Ok(Self { n, inv, exp, rdft })
    }

    /// The transform, `src` and `dst` distinct.
    fn run(&self, src: &mut [f32], dst: &mut [f32]) {
        if !self.inv {
            self.pre_forward(src);
            self.rdft.forward(src, dst);
            self.post_forward(dst);
        } else {
            self.pre_inverse(src);
            self.rdft.inverse(src, dst);
            self.post_inverse(dst);
        }
    }

    /// The transform with `src == dst` (upstream's in-place calls).
    fn run_inplace(&self, buf: &mut [f32]) {
        if !self.inv {
            self.pre_forward(buf);
            self.rdft.forward_inplace(buf);
            self.post_forward(buf);
        } else {
            self.pre_inverse(buf);
            self.rdft.inverse_inplace(buf);
            self.post_inverse(buf);
        }
    }

    fn pre_forward(&self, src: &mut [f32]) {
        let len = self.n;
        let len2 = len >> 1;
        for i in 0..len2 {
            let in1 = src[i];
            let in2 = src[len - i - 1];
            let s = self.exp[len + i];
            let tmp1 = (in1 + in2) * 0.5;
            let tmp2 = (in1 - in2) * s;
            src[i] = tmp1 + tmp2;
            src[len - i - 1] = tmp1 - tmp2;
        }
    }

    fn post_forward(&self, dst: &mut [f32]) {
        let len = self.n;
        let mut next = dst[len];
        let mut i = len - 2;
        while i > 0 {
            let are = self.exp[len - i];
            let aim = self.exp[i];
            let bre = dst[i];
            let bim = dst[i + 1];
            let tmp = are * bre - aim * bim;
            dst[i] = are * bim + aim * bre;
            dst[i + 1] = next;
            next += tmp;
            i -= 2;
        }
        dst[0] = self.exp[0] * dst[0];
        dst[1] = next;
    }

    fn pre_inverse(&self, src: &mut [f32]) {
        let len = self.n;
        let mut tmp2 = 2.0 * src[len - 1];
        src[len] = tmp2;
        let mut i = len - 2;
        while i >= 2 {
            let val1 = src[i];
            let val2 = src[i - 1] - src[i + 1];
            let are = self.exp[len - i];
            let aim = self.exp[i];
            src[i + 1] = are * val1 - aim * val2;
            src[i] = are * val2 + aim * val1;
            i -= 2;
        }
        let _ = &mut tmp2;
    }

    fn post_inverse(&self, dst: &mut [f32]) {
        let len = self.n;
        let len2 = len >> 1;
        for i in 0..len2 {
            let in1 = dst[i];
            let in2 = dst[len - i - 1];
            let c = self.exp[len + i];
            let tmp1 = in1 + in2;
            let tmp2 = (in1 - in2) * c;
            dst[i] = tmp1 + tmp2;
            dst[len - i - 1] = tmp1 - tmp2;
        }
    }
}

// =====================================================================

// =====================================================================
// vf_bm3d.c: Block-Matching 3D denoiser
// =====================================================================

/// `pix_fmts[]` of `bm3d`, as upstream pixel format names in table order.
pub const BM3D_FORMATS: &[&str] = &[
    "gray8", "gray9le", "gray10le", "gray12le", "gray14le", "gray16le",
    "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p",
    "yuvj420p", "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p",
    "yuv420p9le", "yuv422p9le", "yuv444p9le",
    "yuv420p10le", "yuv422p10le", "yuv444p10le", "yuv440p10le",
    "yuv444p12le", "yuv422p12le", "yuv420p12le", "yuv440p12le",
    "yuv444p14le", "yuv422p14le", "yuv420p14le",
    "yuv420p16le", "yuv422p16le", "yuv444p16le",
    "gbrp", "gbrp9le", "gbrp10le", "gbrp12le", "gbrp14le", "gbrp16le",
    "yuva420p", "yuva422p", "yuva444p",
    "yuva444p9le", "yuva444p10le", "yuva444p12le", "yuva444p16le",
    "yuva422p9le", "yuva422p10le", "yuva422p12le", "yuva422p16le",
    "yuva420p9le", "yuva420p10le", "yuva420p16le",
    "gbrap", "gbrap10le", "gbrap12le", "gbrap16le",
];

const BM3D_BASIC: i32 = 0;
const BM3D_FINAL: i32 = 1;

#[derive(Clone, Copy, Default)]
struct PosCode {
    x: i32,
    y: i32,
}

#[derive(Clone, Copy, Default)]
struct PosPairCode {
    score: f64,
    x: i32,
    y: i32,
}

/// `SliceContext`.
struct SliceCtx {
    dctf: DctCtx,
    dcti: DctCtx,
    gdctf: Option<DctCtx>,
    gdcti: Option<DctCtx>,
    bufferh: Vec<f32>,
    buffert: Vec<f32>,
    bufferv: Vec<f32>,
    bufferz: Vec<f32>,
    buffer: Vec<f32>,
    rbufferh: Vec<f32>,
    rbufferv: Vec<f32>,
    rbufferz: Vec<f32>,
    rbuffer: Vec<f32>,
    num: Vec<f32>,
    den: Vec<f32>,
    match_blocks: Vec<PosPairCode>,
    nb_match_blocks: usize,
    search_positions: Vec<PosCode>,
}

/// Link-level constants of `BM3DContext` (immutable after config).
#[derive(Clone, Copy)]
struct Bm3dDims {
    depth: i32,
    max: i32,
    nb_planes: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    pblock_size: usize,
    pgroup_size: usize,
}

struct Bm3dCfg {
    dims: Bm3dDims,
    slices: Vec<SliceCtx>,
}

/// AVOptions of `bm3d`.
#[derive(Clone, Copy)]
pub struct Bm3dParams {
    /// `sigma` (default 1, range 0..99999.9).
    pub sigma: f32,
    /// `block` (default 16, range 8..64).
    pub block_size: i32,
    /// `bstep` (default 4, range 1..64).
    pub block_step: i32,
    /// `group` (default 1, range 1..256).
    pub group_size: i32,
    /// `range` (default 9, range 1..INT32_MAX).
    pub bm_range: i32,
    /// `mstep` (default 1, range 1..64).
    pub bm_step: i32,
    /// `thmse` (default 0, range 0..INT32_MAX).
    pub th_mse: f32,
    /// `hdthr` (default 2.7, range 0..INT32_MAX).
    pub hard_threshold: f32,
    /// `estim` (default basic 0, range 0..1).
    pub mode: i32,
    /// `ref` (default 0, range 0..1).
    pub ref_: i32,
    /// `planes` (default 7, range 0..15).
    pub planes: i32,
}

impl Default for Bm3dParams {
    fn default() -> Self {
        Self {
            sigma: 1.0,
            block_size: 16,
            block_step: 4,
            group_size: 1,
            bm_range: 9,
            bm_step: 1,
            th_mse: 0.0,
            hard_threshold: 2.7,
            mode: BM3D_BASIC,
            ref_: 0,
            planes: 7,
        }
    }
}

/// `vf_bm3d.c`: Block-Matching 3D denoiser.
pub struct Bm3dFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub params: Bm3dParams,
    cfg: Option<Bm3dCfg>,
}

impl Bm3dFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut p = Bm3dParams::default();
        walk_opts(
            args,
            &[
                "sigma", "block", "bstep", "group", "range", "mstep", "thmse", "hdthr",
                "estim", "ref", "planes",
            ],
            |k, v| {
                match k {
                    "sigma" => p.sigma = parse_float_opt(v, 0.0, 99999.9, 1.0)?,
                    "block" => p.block_size = parse_int_opt(v, 8.0, 64.0, 16.0)?,
                    "bstep" => p.block_step = parse_int_opt(v, 1.0, 64.0, 4.0)?,
                    "group" => p.group_size = parse_int_opt(v, 1.0, 256.0, 1.0)?,
                    "range" => p.bm_range = parse_int_opt(v, 1.0, i32::MAX as f64, 9.0)?,
                    "mstep" => p.bm_step = parse_int_opt(v, 1.0, 64.0, 1.0)?,
                    "thmse" => p.th_mse = parse_float_opt(v, 0.0, i32::MAX as f64, 0.0)?,
                    "hdthr" => p.hard_threshold = parse_float_opt(v, 0.0, i32::MAX as f64, 2.7)?,
                    "estim" => {
                        p.mode = parse_int_unit(v, 0.0, 1.0, 0.0, &[("basic", 0.0), ("final", 1.0)])?
                    }
                    "ref" => p.ref_ = parse_int_opt(v, 0.0, 1.0, 0.0)?,
                    "planes" => p.planes = parse_int_opt(v, 0.0, 15.0, 7.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // init()
        if p.mode == BM3D_BASIC {
            if p.th_mse == 0.0 {
                p.th_mse = 400.0 + p.sigma * 80.0;
            }
        } else if p.mode == BM3D_FINAL {
            if p.ref_ == 0 {
                p.ref_ = 1;
            }
            if p.th_mse == 0.0 {
                p.th_mse = 200.0 + p.sigma * 10.0;
            }
        } else {
            return Err(EINVAL);
        }
        if p.block_step > p.block_size {
            p.block_step = p.block_size;
        }
        if p.bm_step > p.bm_range {
            p.bm_step = p.bm_range;
        }
        let fmts: Vec<i32> = BM3D_FORMATS
            .iter()
            .filter_map(|n| av_pix_fmt_from_name(n))
            .collect();
        let mut in_pads = vec![FilterPad::with_formats("source", MEDIA_VIDEO, &fmts)];
        if p.ref_ != 0 {
            in_pads.push(FilterPad::with_formats("reference", MEDIA_VIDEO, &fmts));
        }
        Ok(Box::new(Self {
            in_pads,
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            params: p,
            cfg: None,
        }))
    }

    /// `config_input()`.
    pub fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        let depth = d.comp[0].depth;
        let max = (1 << depth) - 1;
        let nb_planes = plane_count(&d);
        let mut planewidth = [0i32; 4];
        let mut planeheight = [0i32; 4];
        planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        planewidth[2] = planewidth[1];
        planewidth[0] = link.w;
        planewidth[3] = link.w;
        planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        planeheight[2] = planeheight[1];
        planeheight[0] = link.h;
        planeheight[3] = link.h;

        let p = self.params;
        let align = rustmpeg_util::cpu::av_cpu_max_align() as i32;
        let pblock_size = ffalign(p.block_size * 2, align) as usize;
        let pgroup_size = ffalign(p.group_size * 2, align) as usize;

        for pi in 0..nb_planes {
            if (1 << pi) & p.planes == 0 {
                continue;
            }
            if planewidth[pi] < p.block_size || planeheight[pi] < p.block_size {
                return Err(EINVAL);
            }
        }

        let block = p.block_size as usize;
        let group = p.group_size as usize;
        let dctf = DctCtx::new(block, false, 1.0)?;
        let dcti = DctCtx::new(block >> 1, true, 0.5 / block as f32)?;
        let (gdctf, gdcti) = if p.group_size > 1 {
            (
                Some(DctCtx::new(group, false, 1.0)?),
                Some(DctCtx::new(group >> 1, true, 0.5 / group as f32)?),
            )
        } else {
            (None, None)
        };
        let n = (ffalign(planewidth[0], p.block_size) * ffalign(planeheight[0], p.block_size))
            as usize;
        let nb_positions_x =
            (2i64 * p.bm_range as i64 / p.bm_step as i64).min((link.w / p.bm_step) as i64) + 1;
        let nb_positions_y =
            (2i64 * p.bm_range as i64 / p.bm_step as i64).min((link.h / p.bm_step) as i64) + 1;
        let pbs2 = pblock_size * pblock_size;
        let final_mode = p.mode == BM3D_FINAL;
        let slice = SliceCtx {
            dctf,
            dcti,
            gdctf,
            gdcti,
            bufferh: vec![0.0; pbs2],
            buffert: vec![0.0; pblock_size],
            bufferv: vec![0.0; pbs2],
            bufferz: vec![0.0; pbs2 * pgroup_size],
            buffer: vec![0.0; pbs2 * pgroup_size],
            rbufferh: if final_mode { vec![0.0; pbs2] } else { Vec::new() },
            rbufferv: if final_mode { vec![0.0; pbs2] } else { Vec::new() },
            rbufferz: if final_mode {
                vec![0.0; pbs2 * pgroup_size]
            } else {
                Vec::new()
            },
            rbuffer: if final_mode {
                vec![0.0; pbs2 * pgroup_size]
            } else {
                Vec::new()
            },
            num: vec![0.0; n],
            den: vec![0.0; n],
            match_blocks: vec![PosPairCode::default(); 256],
            nb_match_blocks: 0,
            search_positions: vec![
                PosCode::default();
                (nb_positions_x * nb_positions_y) as usize
            ],
        };
        self.cfg = Some(Bm3dCfg {
            dims: Bm3dDims {
                depth,
                max,
                nb_planes,
                planewidth,
                planeheight,
                pblock_size,
                pgroup_size,
            },
            slices: vec![slice],
        });
        Ok(())
    }

    /// `filter_frame()`: one main frame plus (when `ref` is set) a reference.
    pub fn process(
        &mut self,
        in_frame: &AVFrame,
        ref_frame: Option<&AVFrame>,
    ) -> Result<AVFrame, i32> {
        let mut cfg = self.cfg.take().ok_or(EINVAL)?;
        let r = self.process_inner(&mut cfg, in_frame, ref_frame);
        self.cfg = Some(cfg);
        r
    }

    fn process_inner(
        &self,
        cfg: &mut Bm3dCfg,
        in_frame: &AVFrame,
        ref_frame: Option<&AVFrame>,
    ) -> Result<AVFrame, i32> {
        let dims = cfg.dims;
        let mut out = alloc_video_frame(in_frame.format, in_frame.width, in_frame.height)?;
        rustmpeg_util::av_frame_copy_props(&mut out, in_frame);
        let ref_frame = ref_frame.unwrap_or(in_frame);
        for pi in 0..dims.nb_planes {
            let nb_jobs = 1.max(1.min(dims.planeheight[pi] / self.params.block_size));
            if (1 << pi) & self.params.planes == 0 {
                let w = dims.planewidth[pi] as usize * (1 + (dims.depth > 8) as usize);
                let h = dims.planeheight[pi] as usize;
                let dls = out.linesize[pi].max(0) as usize;
                let sls = in_frame.linesize[pi].max(0) as usize;
                let src = in_frame.plane(pi).to_vec();
                let dst = out.plane_mut(pi);
                image_copy_plane(dst, dls, &src, sls, w, h);
                continue;
            }
            for job in 0..nb_jobs {
                self.filter_slice(&dims, &mut cfg.slices[0], job, nb_jobs, pi, in_frame, ref_frame);
            }
            let dls = out.linesize[pi].max(0) as usize;
            let width = dims.planewidth[pi];
            let height = dims.planeheight[pi];
            let dst = out.plane_mut(pi);
            for i in 0..height as usize {
                for j in 0..width as usize {
                    let mut sum_den = 0.0f32;
                    let mut sum_num = 0.0f32;
                    for k in 0..nb_jobs {
                        let sc = &cfg.slices[k as usize];
                        sum_num += sc.num[i * width as usize + j];
                        sum_den += sc.den[i * width as usize + j];
                    }
                    dst[i * dls + j] = clip_u8(lrintf(sum_num / sum_den));
                }
            }
        }
        Ok(out)
    }

    /// `filter_slice()`.
    fn filter_slice(
        &self,
        dims: &Bm3dDims,
        sc: &mut SliceCtx,
        jobnr: i32,
        nb_jobs: i32,
        plane: usize,
        src: &AVFrame,
        ref_frame: &AVFrame,
    ) {
        let p = self.params;
        let block_step = p.block_step;
        let width = dims.planewidth[plane];
        let height = dims.planeheight[plane];
        let block_pos_bottom = 0.max(height - p.block_size);
        let block_pos_right = 0.max(width - p.block_size);
        let slice_start =
            ff_slice_pos((height + block_step - 1) / block_step, jobnr, nb_jobs) * block_step;
        let slice_end = if jobnr == nb_jobs - 1 {
            block_pos_bottom + block_step
        } else {
            ff_slice_pos((height + block_step - 1) / block_step, jobnr + 1, nb_jobs) * block_step
        };
        let n = width as usize * height as usize;
        sc.num[..n].fill(0.0);
        sc.den[..n].fill(0.0);

        let src_data = src.plane(plane).to_vec();
        let src_ls = src.linesize[plane].max(0) as usize;
        let ref_data = ref_frame.plane(plane).to_vec();
        let ref_ls = ref_frame.linesize[plane].max(0) as usize;

        let mut j = slice_start;
        while j < slice_end {
            let jj = if j > block_pos_bottom { block_pos_bottom } else { j };
            let mut i = 0;
            while i < block_pos_right + block_step {
                let ii = if i > block_pos_right { block_pos_right } else { i };
                self.block_matching(sc, &ref_data, ref_ls, jj, ii, dims, plane);
                if p.mode == BM3D_BASIC {
                    self.basic_block_filtering(sc, dims, &src_data, src_ls, jj, ii, plane);
                } else {
                    self.final_block_filtering(
                        sc, dims, &src_data, src_ls, &ref_data, ref_ls, jj, ii, plane,
                    );
                }
                i = ii + block_step;
            }
            j = jj + block_step;
        }
    }

    /// `block_matching()`.
    fn block_matching(
        &self,
        sc: &mut SliceCtx,
        ref_data: &[u8],
        ref_ls: usize,
        j: i32,
        i: i32,
        dims: &Bm3dDims,
        plane: usize,
    ) {
        if self.params.group_size == 1 || self.params.th_mse <= 0.0 {
            sc.match_blocks[0] = PosPairCode {
                score: 1.0,
                x: i,
                y: j,
            };
            sc.nb_match_blocks = 1;
            return;
        }
        sc.nb_match_blocks = 0;
        self.block_matching_multi(sc, ref_data, ref_ls, j, i, 1, dims, plane);
    }

    /// `block_matching_multi()`.
    fn block_matching_multi(
        &self,
        sc: &mut SliceCtx,
        ref_data: &[u8],
        ref_ls: usize,
        y: i32,
        x: i32,
        exclude_cur_pos: i32,
        dims: &Bm3dDims,
        plane: usize,
    ) {
        let p = self.params;
        let width = dims.planewidth[plane];
        let height = dims.planeheight[plane];
        let block_size = p.block_size;
        let step = p.bm_step;
        let range = p.bm_range.min(width.max(height)) / step * step;
        let l = do_search_boundary(x, 0, range, step);
        let r = do_search_boundary(x, width - block_size, range, step);
        let t = do_search_boundary(y, 0, range, step);
        let b = do_search_boundary(y, height - block_size, range, step);
        let mut index = 0usize;
        let mut j = t;
        while j <= b {
            let mut i = l;
            while i <= r {
                if exclude_cur_pos > 0 && j == y && i == x {
                    i += step;
                    continue;
                }
                sc.search_positions[index] = PosCode { x: i, y: j };
                index += 1;
                i += step;
            }
            j += step;
        }
        if exclude_cur_pos == 1 {
            sc.match_blocks[0] = PosPairCode { score: 0.0, x, y };
            sc.nb_match_blocks = 1;
        }
        self.do_block_matching_multi(sc, ref_data, ref_ls, index, y, x, dims);
    }

    /// `do_block_matching_multi()`.
    fn do_block_matching_multi(
        &self,
        sc: &mut SliceCtx,
        src: &[u8],
        src_stride: usize,
        search_size: usize,
        r_y: i32,
        r_x: i32,
        dims: &Bm3dDims,
    ) {
        let p = self.params;
        let block_size = p.block_size as usize;
        let max = dims.max;
        let MSE2SSE = p.group_size as f64
            * block_size as f64
            * block_size as f64
            * (p.bm_range as f64)
            * (p.bm_range as f64)
            / (max as f64 * max as f64);
        let distMul = 1.0 / MSE2SSE;
        let th_sse = p.th_mse as f64 * MSE2SSE;
        let mut index = sc.nb_match_blocks;
        for si in 0..search_size {
            let pos = sc.search_positions[si];
            let dist = do_block_ssd(src, src_stride, pos, r_y, r_x, block_size);

            if dist <= th_sse && dist != 0.0 {
                let score = dist * distMul;
                if index >= p.group_size as usize && score >= sc.match_blocks[index - 1].score {
                    continue;
                }
                if index >= p.group_size as usize {
                    index = p.group_size as usize - 1;
                }
                sc.match_blocks[index] = PosPairCode {
                    score,
                    x: pos.x,
                    y: pos.y,
                };
                index += 1;
                let slice = &mut sc.match_blocks[..index];
                slice.sort_by(|a, b| {
                    let d = a.score - b.score;
                    if d < 0.0 {
                        std::cmp::Ordering::Less
                    } else if d > 0.0 {
                        std::cmp::Ordering::Greater
                    } else {
                        std::cmp::Ordering::Equal
                    }
                });
            }
        }
        sc.nb_match_blocks = index;
    }

    /// `basic_block_filtering()`.
    fn basic_block_filtering(
        &self,
        sc: &mut SliceCtx,
        dims: &Bm3dDims,
        src_data: &[u8],
        src_linesize: usize,
        y: i32,
        x: i32,
        plane: usize,
    ) {
        let pblock_size = dims.pblock_size;
        let buffer_linesize = pblock_size * pblock_size;
        let nb_match_blocks = sc.nb_match_blocks;
        let block_size = self.params.block_size as usize;
        let width = dims.planewidth[plane] as usize;
        let pgroup_size = dims.pgroup_size;
        let group_size = self.params.group_size as usize;
        let depth = dims.depth;

        for k in 0..nb_match_blocks {
            let ky = sc.match_blocks[k].y;
            let kx = sc.match_blocks[k].x;
            for i in 0..block_size {
                get_block_row(
                    src_data,
                    src_linesize,
                    (ky as usize) + i,
                    kx as usize,
                    block_size,
                    &mut sc.bufferh[pblock_size * i..],
                );
                sc.dctf
                    .run(&mut sc.bufferh[pblock_size * i..], &mut sc.buffert);
                for j in 0..block_size {
                    sc.bufferv[j * pblock_size + i] = sc.buffert[j];
                }
            }
            for i in 0..block_size {
                sc.dctf.run(&mut sc.bufferv[i * pblock_size..], &mut sc.buffert);
                let base = k * buffer_linesize + i * pblock_size;
                sc.buffer[base..base + block_size].copy_from_slice(&sc.buffert[..block_size]);
            }
        }

        let mut zoff = 0usize;
        for i in 0..block_size {
            for j in 0..block_size {
                for k in 0..nb_match_blocks {
                    sc.bufferz[zoff + k] = sc.buffer[buffer_linesize * k + i * pblock_size + j];
                }
                if group_size > 1 {
                    sc.gdctf
                        .as_ref()
                        .unwrap()
                        .run_inplace(&mut sc.bufferz[zoff..]);
                }
                zoff += pgroup_size;
            }
        }

        let mut threshold = [0f32; 4];
        threshold[0] = self.params.hard_threshold
            * self.params.sigma
            * std::f32::consts::SQRT_2
            * 4f32
            * block_size as f32
            * block_size as f32
            * (1 << (depth - 8)) as f32
            / 255f32;
        threshold[1] = threshold[0] * 2f32.sqrt();
        threshold[2] = threshold[0] * 2f32;
        threshold[3] = threshold[0] * 8f32.sqrt();
        let mut zoff = 0usize;
        let mut retained = 0i64;
        for i in 0..block_size {
            for j in 0..block_size {
                for k in 0..nb_match_blocks {
                    let thresh = threshold
                        [(j == 0) as usize + (i == 0) as usize + (k == 0) as usize];
                    if sc.bufferz[zoff + k] > thresh || sc.bufferz[zoff + k] < -thresh {
                        retained += 1;
                    } else {
                        sc.bufferz[zoff + k] = 0.0;
                    }
                }
                zoff += pgroup_size;
            }
        }

        let mut zoff = 0usize;
        for i in 0..block_size {
            for j in 0..block_size {
                if group_size > 1 {
                    sc.gdcti
                        .as_ref()
                        .unwrap()
                        .run_inplace(&mut sc.bufferz[zoff..]);
                }
                for k in 0..nb_match_blocks {
                    sc.buffer[buffer_linesize * k + i * pblock_size + j] = sc.bufferz[zoff + k];
                }
                zoff += pgroup_size;
            }
        }

        let den_weight = if retained < 1 {
            1f32
        } else {
            1f32 / retained as f32
        };
        let num_weight = den_weight;

        for k in 0..nb_match_blocks {
            let mut noff = (y as usize) * width + x as usize;
            for i in 0..block_size {
                sc.bufferv[i * pblock_size..i * pblock_size + block_size].copy_from_slice(
                    &sc.buffer[k * buffer_linesize + i * pblock_size
                        ..k * buffer_linesize + i * pblock_size + block_size],
                );
            }
            for i in 0..block_size {
                sc.dcti.run(&mut sc.bufferv[i * pblock_size..], &mut sc.buffert);
                for j in 0..block_size {
                    sc.bufferh[j * pblock_size + i] = sc.buffert[j];
                }
            }
            for i in 0..block_size {
                sc.dcti.run(&mut sc.bufferh[pblock_size * i..], &mut sc.buffert);
                for j in 0..block_size {
                    sc.num[noff + j] += sc.buffert[j] * num_weight;
                    sc.den[noff + j] += den_weight;
                }
                noff += width;
            }
        }
    }

    /// `final_block_filtering()`.
    fn final_block_filtering(
        &self,
        sc: &mut SliceCtx,
        dims: &Bm3dDims,
        src_data: &[u8],
        src_linesize: usize,
        ref_data: &[u8],
        ref_linesize: usize,
        y: i32,
        x: i32,
        plane: usize,
    ) {
        let pblock_size = dims.pblock_size;
        let buffer_linesize = pblock_size * pblock_size;
        let nb_match_blocks = sc.nb_match_blocks;
        let block_size = self.params.block_size as usize;
        let width = dims.planewidth[plane] as usize;
        let pgroup_size = dims.pgroup_size;
        let group_size = self.params.group_size as usize;
        let sigma_sqr = self.params.sigma * self.params.sigma;
        let mut l2_wiener = 0f32;

        for k in 0..nb_match_blocks {
            let ky = sc.match_blocks[k].y;
            let kx = sc.match_blocks[k].x;
            for i in 0..block_size {
                get_block_row(
                    src_data,
                    src_linesize,
                    (ky as usize) + i,
                    kx as usize,
                    block_size,
                    &mut sc.bufferh[pblock_size * i..],
                );
                get_block_row(
                    ref_data,
                    ref_linesize,
                    (ky as usize) + i,
                    kx as usize,
                    block_size,
                    &mut sc.rbufferh[pblock_size * i..],
                );
                sc.dctf.run_inplace(&mut sc.bufferh[pblock_size * i..]);
                sc.dctf.run_inplace(&mut sc.rbufferh[pblock_size * i..]);
            }
            for i in 0..block_size {
                for j in 0..block_size {
                    sc.bufferv[i * pblock_size + j] = sc.bufferh[j * pblock_size + i];
                    sc.rbufferv[i * pblock_size + j] = sc.rbufferh[j * pblock_size + i];
                }
                sc.dctf.run_inplace(&mut sc.bufferv[i * pblock_size..]);
                sc.dctf.run_inplace(&mut sc.rbufferv[i * pblock_size..]);
            }
            for i in 0..block_size {
                sc.buffer[k * buffer_linesize + i * pblock_size
                    ..k * buffer_linesize + i * pblock_size + block_size]
                    .copy_from_slice(&sc.bufferv[i * pblock_size..i * pblock_size + block_size]);
                sc.rbuffer[k * buffer_linesize + i * pblock_size
                    ..k * buffer_linesize + i * pblock_size + block_size]
                    .copy_from_slice(&sc.rbufferv[i * pblock_size..i * pblock_size + block_size]);
            }
        }

        let mut zoff = 0usize;
        for i in 0..block_size {
            for j in 0..block_size {
                for k in 0..nb_match_blocks {
                    sc.bufferz[zoff + k] = sc.buffer[buffer_linesize * k + i * pblock_size + j];
                    sc.rbufferz[zoff + k] = sc.rbuffer[buffer_linesize * k + i * pblock_size + j];
                }
                if group_size > 1 {
                    sc.gdctf
                        .as_ref()
                        .unwrap()
                        .run_inplace(&mut sc.bufferz[zoff..]);
                    sc.gdctf
                        .as_ref()
                        .unwrap()
                        .run_inplace(&mut sc.rbufferz[zoff..]);
                }
                zoff += pgroup_size;
            }
        }

        let mut zoff = 0usize;
        for _i in 0..block_size {
            for _j in 0..block_size {
                for k in 0..nb_match_blocks {
                    let ref_sqr = sc.rbufferz[zoff + k] * sc.rbufferz[zoff + k];
                    let mut wiener_coef = ref_sqr / (ref_sqr + sigma_sqr);
                    if wiener_coef.is_nan() {
                        wiener_coef = 1.0;
                    }
                    sc.bufferz[zoff + k] *= wiener_coef;
                    l2_wiener += wiener_coef * wiener_coef;
                }
                zoff += pgroup_size;
            }
        }

        let mut zoff = 0usize;
        for i in 0..block_size {
            for j in 0..block_size {
                if group_size > 1 {
                    sc.gdcti
                        .as_ref()
                        .unwrap()
                        .run_inplace(&mut sc.bufferz[zoff..]);
                }
                for k in 0..nb_match_blocks {
                    sc.buffer[buffer_linesize * k + i * pblock_size + j] = sc.bufferz[zoff + k];
                }
                zoff += pgroup_size;
            }
        }

        l2_wiener = l2_wiener.max(1e-15f32);
        let den_weight = 1f32 / l2_wiener;
        let num_weight = den_weight;

        for k in 0..nb_match_blocks {
            let mut noff = (y as usize) * width + x as usize;
            for i in 0..block_size {
                sc.bufferv[i * pblock_size..i * pblock_size + block_size].copy_from_slice(
                    &sc.buffer[k * buffer_linesize + i * pblock_size
                        ..k * buffer_linesize + i * pblock_size + block_size],
                );
            }
            for i in 0..block_size {
                sc.dcti.run_inplace(&mut sc.bufferv[i * pblock_size..]);
                for j in 0..block_size {
                    sc.bufferh[j * pblock_size + i] = sc.bufferv[i * pblock_size + j];
                }
            }
            for i in 0..block_size {
                sc.dcti.run_inplace(&mut sc.bufferh[pblock_size * i..]);
                for j in 0..block_size {
                    sc.num[noff + j] += sc.bufferh[i * pblock_size + j] * num_weight;
                    sc.den[noff + j] += den_weight;
                }
                noff += width;
            }
        }
    }
}

/// `FFALIGN()`.
fn ffalign(x: i32, a: i32) -> i32 {
    (x + a - 1) & !(a - 1)
}

/// `do_search_boundary()`.
fn do_search_boundary(pos: i32, plane_boundary: i32, search_range: i32, search_step: i32) -> i32 {
    let search_range = search_range / search_step * search_step;
    if pos == plane_boundary {
        plane_boundary
    } else if pos > plane_boundary {
        let mut search_boundary = pos - search_range;
        while search_boundary < plane_boundary {
            search_boundary += search_step;
        }
        search_boundary
    } else {
        let mut search_boundary = pos + search_range;
        while search_boundary > plane_boundary {
            search_boundary -= search_step;
        }
        search_boundary
    }
}

/// `get_block_row()` for 8-bit planes.
fn get_block_row(
    src: &[u8],
    src_linesize: usize,
    y: usize,
    x: usize,
    block_size: usize,
    dst: &mut [f32],
) {
    let base = y * src_linesize + x;
    for j in 0..block_size {
        dst[j] = f32::from(src[base + j]);
    }
}

/// `do_block_ssd()` for 8-bit planes.
fn do_block_ssd(
    src: &[u8],
    src_stride: usize,
    pos: PosCode,
    r_y: i32,
    r_x: i32,
    block_size: usize,
) -> f64 {
    let mut dist = 0.0f64;
    let sp = (pos.y as usize) * src_stride + pos.x as usize;
    let rp = (r_y as usize) * src_stride + r_x as usize;
    for y in 0..block_size {
        for x in 0..block_size {
            let t = f64::from(src[rp + y * src_stride + x]) - f64::from(src[sp + y * src_stride + x]);
            dist += t * t;
        }
    }
    dist
}

impl FilterInstance for Bm3dFilter {
    fn name(&self) -> &str {
        "bm3d"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        vec![in_fmt]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.config_input(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.process(&frame, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DCT-II followed by DCT-III (upstream inverse scale) is the identity
    /// up to float rounding.
    #[test]
    fn dct_roundtrip() {
        for n in [4usize, 8, 16, 32] {
            let f = DctCtx::new(n, false, 1.0).unwrap();
            let iv = DctCtx::new(n / 2, true, 0.5 / n as f32).unwrap();
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin() * 50.0 + 7.0).collect();
            let mut mid = vec![0f32; n + 2];
            f.run(&mut x.clone(), &mut mid);
            let mut y = mid[..n].to_vec();
            y.push(0.0);
            y.push(0.0);
            let mut out = vec![0f32; n];
            iv.run(&mut y, &mut out);
            for i in 0..n {
                assert!((out[i] - x[i]).abs() < 1e-4, "n={n} i={i} {} vs {}", out[i], x[i]);
            }
        }
    }

    /// group=2 asks the RDFT for a length-2 transform: upstream returns
    /// ENOSYS.
    #[test]
    fn bm3d_group2_enosys() {
        let mut f = Bm3dFilter::parse("group=2").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.format = AV_PIX_FMT_YUV420P;
        link.w = 64;
        link.h = 48;
        assert_eq!(f.configure(&link), Err(ENOSYS));
    }

    /// Option ranges and units are enforced like the AVOption table.
    #[test]
    fn bm3d_option_ranges() {
        assert!(Bm3dFilter::parse("block=7").is_err());
        assert!(Bm3dFilter::parse("block=65").is_err());
        assert!(Bm3dFilter::parse("planes=16").is_err());
        assert!(Bm3dFilter::parse("estim=final").is_ok());
        let f = Bm3dFilter::parse("sigma=2:block=8:bstep=2:group=4:range=5:mstep=2:thmse=123:hdthr=1.5:estim=final:planes=3").unwrap();
        assert_eq!(f.params.sigma, 2.0);
        assert_eq!(f.params.block_size, 8);
        assert_eq!(f.params.block_step, 2);
        assert_eq!(f.params.group_size, 4);
        assert_eq!(f.params.bm_range, 5);
        assert_eq!(f.params.bm_step, 2);
        assert_eq!(f.params.th_mse, 123.0);
        assert_eq!(f.params.hard_threshold, 1.5);
        assert_eq!(f.params.mode, BM3D_FINAL);
        assert_eq!(f.params.planes, 3);
        // bstep clamps to block, mstep clamps to range
        let f = Bm3dFilter::parse("block=8:bstep=64:range=3:mstep=9").unwrap();
        assert_eq!(f.params.block_step, 8);
        assert_eq!(f.params.bm_step, 3);
        // positional shorthand
        let f = Bm3dFilter::parse("2:8:2:4:5:2:123:1.5:final:0:3").unwrap();
        assert_eq!(f.params.sigma, 2.0);
        assert_eq!(f.params.block_size, 8);
        assert_eq!(f.params.mode, BM3D_FINAL);
        assert_eq!(f.params.planes, 3);
    }
}
// =====================================================================
// libavutil/csp.c + libavfilter/colorspace.c helpers (gainmap)
// =====================================================================

// AVColorPrimaries / AVColorTransferCharacteristic values (libavutil/pixfmt.h).
pub const AVCOL_PRI_BT709: i32 = 1;
pub const AVCOL_PRI_UNSPECIFIED: i32 = 2;
pub const AVCOL_PRI_BT470M: i32 = 4;
pub const AVCOL_PRI_BT470BG: i32 = 5;
pub const AVCOL_PRI_SMPTE170M: i32 = 6;
pub const AVCOL_PRI_SMPTE240M: i32 = 7;
pub const AVCOL_PRI_FILM: i32 = 8;
pub const AVCOL_PRI_BT2020: i32 = 9;
pub const AVCOL_PRI_SMPTE428: i32 = 10;
pub const AVCOL_PRI_SMPTE431: i32 = 11;
pub const AVCOL_PRI_SMPTE432: i32 = 12;
pub const AVCOL_PRI_EBU3213: i32 = 22;
pub const AVCOL_PRI_NB: i32 = 23;

pub const AVCOL_TRC_BT709: i32 = 1;
pub const AVCOL_TRC_UNSPECIFIED: i32 = 2;
pub const AVCOL_TRC_GAMMA22: i32 = 4;
pub const AVCOL_TRC_GAMMA28: i32 = 5;
pub const AVCOL_TRC_SMPTE170M: i32 = 6;
pub const AVCOL_TRC_SMPTE240M: i32 = 7;
pub const AVCOL_TRC_LINEAR: i32 = 8;
pub const AVCOL_TRC_LOG: i32 = 9;
pub const AVCOL_TRC_LOG_SQRT: i32 = 10;
pub const AVCOL_TRC_IEC61966_2_4: i32 = 11;
pub const AVCOL_TRC_BT1361_ECG: i32 = 12;
pub const AVCOL_TRC_IEC61966_2_1: i32 = 13;
pub const AVCOL_TRC_BT2020_10: i32 = 14;
pub const AVCOL_TRC_BT2020_12: i32 = 15;
pub const AVCOL_TRC_SMPTE2084: i32 = 16;
pub const AVCOL_TRC_SMPTE428: i32 = 17;
pub const AVCOL_TRC_ARIB_STD_B67: i32 = 18;
pub const AVCOL_TRC_NB: i32 = 19;

/// `AVRational` from `AVR(d)` = `{(int)(d*100000+0.5), 100000}`.
const fn avr(d: f64) -> rustmpeg_util::AVRational {
    rustmpeg_util::AVRational::new((d * 100000.0 + 0.5) as i32, 100000)
}

/// `AVColorPrimariesDesc`.
#[derive(Clone, Copy)]
pub struct PrimariesDesc {
    pub wp: (rustmpeg_util::AVRational, rustmpeg_util::AVRational),
    /// R, G, B.
    pub prim: [(rustmpeg_util::AVRational, rustmpeg_util::AVRational); 3],
}

const fn pd(
    wpx: f64,
    wpy: f64,
    rx: f64,
    ry: f64,
    gx: f64,
    gy: f64,
    bx: f64,
    by: f64,
) -> PrimariesDesc {
    PrimariesDesc {
        wp: (avr(wpx), avr(wpy)),
        prim: [(avr(rx), avr(ry)), (avr(gx), avr(gy)), (avr(bx), avr(by))],
    }
}

/// `color_primaries[]` of `av_csp_primaries_desc_from_id`.
fn color_primaries_table(pri: i32) -> Option<PrimariesDesc> {
    // D65 = 0.3127,0.3290; C = 0.3100,0.3160; DCI = 0.3140,0.3510; E = 1/3,1/3.
    Some(match pri {
        AVCOL_PRI_BT709 => pd(0.3127, 0.3290, 0.640, 0.330, 0.300, 0.600, 0.150, 0.060),
        AVCOL_PRI_BT470M => pd(0.3100, 0.3160, 0.670, 0.330, 0.210, 0.710, 0.140, 0.080),
        AVCOL_PRI_BT470BG => pd(0.3127, 0.3290, 0.640, 0.330, 0.290, 0.600, 0.150, 0.060),
        AVCOL_PRI_SMPTE170M => pd(0.3127, 0.3290, 0.630, 0.340, 0.310, 0.595, 0.155, 0.070),
        AVCOL_PRI_SMPTE240M => pd(0.3127, 0.3290, 0.630, 0.340, 0.310, 0.595, 0.155, 0.070),
        AVCOL_PRI_SMPTE428 => pd(
            1.0 / 3.0,
            1.0 / 3.0,
            0.735,
            0.265,
            0.274,
            0.718,
            0.167,
            0.009,
        ),
        AVCOL_PRI_SMPTE431 => pd(0.3140, 0.3510, 0.680, 0.320, 0.265, 0.690, 0.150, 0.060),
        AVCOL_PRI_SMPTE432 => pd(0.3127, 0.3290, 0.680, 0.320, 0.265, 0.690, 0.150, 0.060),
        AVCOL_PRI_FILM => pd(0.3100, 0.3160, 0.681, 0.319, 0.243, 0.692, 0.145, 0.049),
        AVCOL_PRI_BT2020 => pd(0.3127, 0.3290, 0.708, 0.292, 0.170, 0.797, 0.131, 0.046),
        AVCOL_PRI_EBU3213 => pd(0.3127, 0.3290, 0.630, 0.340, 0.295, 0.605, 0.155, 0.077),
        _ => return None,
    })
}

/// `av_csp_primaries_desc_from_id()`.
pub fn av_csp_primaries_desc_from_id(pri: i32) -> Option<PrimariesDesc> {
    color_primaries_table(pri)
}

/// `ff_matrix_invert_3x3()`.
fn matrix_invert_3x3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let (m00, m01, m02) = (m[0][0], m[0][1], m[0][2]);
    let (m10, m11, m12) = (m[1][0], m[1][1], m[1][2]);
    let (m20, m21, m22) = (m[2][0], m[2][1], m[2][2]);
    let mut out = [[0f64; 3]; 3];
    out[0][0] = m11 * m22 - m21 * m12;
    out[0][1] = -(m01 * m22 - m21 * m02);
    out[0][2] = m01 * m12 - m11 * m02;
    out[1][0] = -(m10 * m22 - m20 * m12);
    out[1][1] = m00 * m22 - m20 * m02;
    out[1][2] = -(m00 * m12 - m10 * m02);
    out[2][0] = m10 * m21 - m20 * m11;
    out[2][1] = -(m00 * m21 - m20 * m01);
    out[2][2] = m00 * m11 - m10 * m01;
    let mut det = m00 * out[0][0] + m10 * out[0][1] + m20 * out[0][2];
    det = 1.0 / det;
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] *= det;
        }
    }
    out
}

/// `ff_matrix_mul_3x3(dst, src1, src2)`.
fn matrix_mul_3x3(src1: [[f64; 3]; 3], src2: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut dst = [[0f64; 3]; 3];
    for m in 0..3 {
        for n in 0..3 {
            dst[m][n] = src2[m][0] * src1[0][n] + src2[m][1] * src1[1][n] + src2[m][2] * src1[2][n];
        }
    }
    dst
}

/// `ff_fill_rgb2xyz_table()`.
fn fill_rgb2xyz_table(coeffs: &PrimariesDesc) -> [[f64; 3]; 3] {
    let xr = coeffs.prim[0].0.q2d();
    let yr = coeffs.prim[0].1.q2d();
    let xg = coeffs.prim[1].0.q2d();
    let yg = coeffs.prim[1].1.q2d();
    let xb = coeffs.prim[2].0.q2d();
    let yb = coeffs.prim[2].1.q2d();
    let xw = coeffs.wp.0.q2d();
    let yw = coeffs.wp.1.q2d();
    let mut rgb2xyz = [[0f64; 3]; 3];
    rgb2xyz[0][0] = xr / yr;
    rgb2xyz[0][1] = xg / yg;
    rgb2xyz[0][2] = xb / yb;
    rgb2xyz[1][0] = 1.0;
    rgb2xyz[1][1] = 1.0;
    rgb2xyz[1][2] = 1.0;
    rgb2xyz[2][0] = (1.0 - xr - yr) / yr;
    rgb2xyz[2][1] = (1.0 - xg - yg) / yg;
    rgb2xyz[2][2] = (1.0 - xb - yb) / yb;
    let i = matrix_invert_3x3(rgb2xyz);
    let zw = 1.0 - xw - yw;
    let sr = i[0][0] * xw + i[0][1] * yw + i[0][2] * zw;
    let sg = i[1][0] * xw + i[1][1] * yw + i[1][2] * zw;
    let sb = i[2][0] * xw + i[2][1] * yw + i[2][2] * zw;
    for j in 0..3 {
        rgb2xyz[0][j] *= [sr, sg, sb][j];
        rgb2xyz[1][j] *= [sr, sg, sb][j];
        rgb2xyz[2][j] *= [sr, sg, sb][j];
    }
    rgb2xyz
}

// ---- transfer functions (libavutil/csp.c) ----

#[allow(dead_code)]
const BT709_ALPHA: f64 = 1.099296826809442;
const BT709_BETA: f64 = 0.018053968510807;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = 32.0 * 2413.0 / 4096.0;
const PQ_C3: f64 = 32.0 * 2392.0 / 4096.0;
const PQ_M: f64 = 128.0 * 2523.0 / 4096.0;
const PQ_N: f64 = 0.25 * 2610.0 / 4096.0;
const HLG_A: f64 = 0.17883277;
const HLG_B: f64 = 0.28466892;
const HLG_C: f64 = 0.55991073;
const DCI_L: f64 = 48.00;
const DCI_P: f64 = 52.37;
const DCI_X: f64 = 42.94 / DCI_L;
const DCI_Z: f64 = 45.82 / DCI_L;

#[allow(dead_code)]
fn trc_bt709(lc: f64) -> f64 {
    let (a, b) = (BT709_ALPHA, BT709_BETA);
    if 0.0 > lc {
        0.0
    } else if b > lc {
        4.500 * lc
    } else {
        a * lc.powf(0.45) - (a - 1.0)
    }
}

#[allow(dead_code)]
fn trc_bt709_inv(e: f64) -> f64 {
    let a = BT709_ALPHA;
    let b = 4.500 * BT709_BETA;
    if 0.0 > e {
        0.0
    } else if b > e {
        e / 4.500
    } else {
        ((e + (a - 1.0)) / a).powf(1.0 / 0.45)
    }
}

#[allow(dead_code)]
fn trc_gamma22(lc: f64) -> f64 {
    if 0.0 > lc { 0.0 } else { lc.powf(1.0 / 2.2) }
}
fn trc_gamma22_inv(e: f64) -> f64 {
    if 0.0 > e { 0.0 } else { e.powf(2.2) }
}
#[allow(dead_code)]
fn trc_gamma28(lc: f64) -> f64 {
    if 0.0 > lc { 0.0 } else { lc.powf(1.0 / 2.8) }
}
fn trc_gamma28_inv(e: f64) -> f64 {
    if 0.0 > e { 0.0 } else { e.powf(2.8) }
}
#[allow(dead_code)]
fn trc_iec61966_2_1(lc: f64) -> f64 {
    let (a, b) = (1.055, 0.0031308);
    if 0.0 > lc {
        0.0
    } else if b > lc {
        12.92 * lc
    } else {
        a * lc.powf(1.0 / 2.4) - (a - 1.0)
    }
}
fn trc_iec61966_2_1_inv(e: f64) -> f64 {
    let a = 1.055;
    let b = 12.92 * 0.0031308;
    if 0.0 > e {
        0.0
    } else if b > e {
        e / 12.92
    } else {
        ((e + (a - 1.0)) / a).powf(2.4)
    }
}
fn trc_smpte_st2084_inv(e: f64) -> f64 {
    let em = e.powf(1.0 / PQ_M);
    if PQ_C1 > em {
        0.0
    } else {
        10000.0 * ((em - PQ_C1) / (PQ_C2 - PQ_C3 * em)).powf(1.0 / PQ_N)
    }
}
#[allow(dead_code)]
fn trc_smpte_st428_1(lc: f64) -> f64 {
    if 0.0 > lc { 0.0 } else { (DCI_L / DCI_P * lc).powf(1.0 / 2.6) }
}
#[allow(dead_code)]
fn trc_arib_std_b67(lc: f64) -> f64 {
    if 0.0 > lc {
        0.0
    } else if lc <= 1.0 / 12.0 {
        (3.0 * lc).sqrt()
    } else {
        HLG_A * (12.0 * lc - HLG_B).ln() + HLG_C
    }
}
fn trc_arib_std_b67_inv(e: f64) -> f64 {
    if 0.0 > e {
        0.0
    } else if e <= 0.5 {
        e * e / 3.0
    } else {
        (((e - HLG_C) / HLG_A).exp() + HLG_B) / 12.0
    }
}

/// `av_csp_eotf_function` identity (dispatch table of `eotf_funcs`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum EotfFn {
    Bt1886,
    Gamma22,
    Gamma28,
    Iec61966_2_1,
    Linear,
    Smpte2084,
    Smpte428,
    AribStdB67,
}

/// `av_csp_itu_eotf()`.
pub fn av_csp_itu_eotf(trc: i32) -> Option<EotfFn> {
    Some(match trc {
        AVCOL_TRC_BT709 => EotfFn::Bt1886,
        AVCOL_TRC_GAMMA22 => EotfFn::Gamma22,
        AVCOL_TRC_GAMMA28 => EotfFn::Gamma28,
        AVCOL_TRC_SMPTE170M => EotfFn::Bt1886,
        AVCOL_TRC_SMPTE240M => EotfFn::Bt1886,
        AVCOL_TRC_LINEAR => EotfFn::Linear,
        AVCOL_TRC_LOG => return None,
        AVCOL_TRC_LOG_SQRT => return None,
        AVCOL_TRC_IEC61966_2_4 => EotfFn::Bt1886,
        AVCOL_TRC_BT1361_ECG => EotfFn::Bt1886,
        AVCOL_TRC_IEC61966_2_1 => EotfFn::Iec61966_2_1,
        AVCOL_TRC_BT2020_10 => EotfFn::Bt1886,
        AVCOL_TRC_BT2020_12 => EotfFn::Bt1886,
        AVCOL_TRC_SMPTE2084 => EotfFn::Smpte2084,
        AVCOL_TRC_SMPTE428 => EotfFn::Smpte428,
        AVCOL_TRC_ARIB_STD_B67 => EotfFn::AribStdB67,
        _ => return None,
    })
}

/// The EOTF functions themselves (`eotf_*` in csp.c).
fn eotf_run(f: EotfFn, lw: f64, lb: f64, e: &mut [f64; 3]) {
    match f {
        EotfFn::Linear => {
            for i in 0..3 {
                e[i] = (lw - lb) * e[i] + lb;
            }
        }
        EotfFn::Gamma22 => {
            for i in 0..3 {
                e[i] = trc_gamma22_inv(e[i]);
                e[i] = (lw - lb) * e[i] + lb;
            }
        }
        EotfFn::Gamma28 => {
            for i in 0..3 {
                e[i] = trc_gamma28_inv(e[i]);
                e[i] = (lw - lb) * e[i] + lb;
            }
        }
        EotfFn::Iec61966_2_1 => {
            for i in 0..3 {
                e[i] = trc_iec61966_2_1_inv(e[i]);
                e[i] = (lw - lb) * e[i] + lb;
            }
        }
        EotfFn::Bt1886 => {
            let lw_inv = lw.powf(1.0 / 2.4);
            let lb_inv = lb.powf(1.0 / 2.4);
            let a = (lw_inv - lb_inv).powf(2.4);
            let b = lb_inv / (lw_inv - lb_inv);
            for i in 0..3 {
                e[i] = if -b > e[i] { 0.0 } else { a * (e[i] + b).powf(2.4) };
            }
        }
        EotfFn::Smpte2084 => {
            for i in 0..3 {
                e[i] = trc_smpte_st2084_inv(e[i]);
            }
        }
        EotfFn::Smpte428 => {
            let lwv = [DCI_X * lw, lw, DCI_Z * lw];
            let lbv = [DCI_X * lb, lb, DCI_Z * lb];
            for i in 0..3 {
                e[i] = if 0.0 > e[i] {
                    0.0
                } else {
                    e[i].powf(2.6) * DCI_P / DCI_L
                };
                e[i] = e[i] * (lwv[i] - lbv[i]) + lbv[i];
            }
        }
        EotfFn::AribStdB67 => {
            let gamma = (1.2 + 0.42 * (lw / 1000.0).log10()).max(1.0);
            let beta = (3.0 * (lb / lw).powf(1.0 / gamma)).sqrt();
            for i in 0..3 {
                e[i] = trc_arib_std_b67_inv((1.0 - beta) * e[i] + beta);
            }
            let mut luma = 0.2627 * e[0] + 0.6780 * e[1] + 0.0593 * e[2];
            luma = luma.max(0.0).powf(gamma - 1.0);
            for i in 0..3 {
                e[i] *= lw * luma;
            }
        }
    }
}

// =====================================================================
// libavutil/gain_map.h + vf_gainmap.c
// =====================================================================

/// `AVGainMapChannel`.
#[derive(Clone, Copy, PartialEq, Default, Debug)]
pub struct GainMapChannel {
    pub gain_map_min: rustmpeg_util::AVRational,
    pub gain_map_max: rustmpeg_util::AVRational,
    pub gamma: rustmpeg_util::AVRational,
    pub base_offset: rustmpeg_util::AVRational,
    pub alternate_offset: rustmpeg_util::AVRational,
}

/// `AVGainMapParams`.
#[derive(Clone, Copy, PartialEq, Default, Debug)]
pub struct GainMapParams {
    pub version: i32,
    pub use_base_color_space: i32,
    pub base_hdr_headroom: rustmpeg_util::AVRational,
    pub alternate_hdr_headroom: rustmpeg_util::AVRational,
    pub channels: [GainMapChannel; 3],
    pub nb_channels: i32,
}

impl GainMapParams {
    /// `gain_map_params_default()`.
    #[must_use]
    pub fn default_params() -> Self {
        let mut p = Self {
            base_hdr_headroom: rustmpeg_util::AVRational::new(0, 1),
            alternate_hdr_headroom: rustmpeg_util::AVRational::new(0, 1),
            nb_channels: 1,
            ..Default::default()
        };
        for c in 0..3 {
            p.channels[c] = GainMapChannel {
                gain_map_min: rustmpeg_util::AVRational::new(0, 1),
                gain_map_max: rustmpeg_util::AVRational::new(0, 1),
                gamma: rustmpeg_util::AVRational::new(1, 1),
                base_offset: rustmpeg_util::AVRational::new(1, 64),
                alternate_offset: rustmpeg_util::AVRational::new(1, 64),
            };
        }
        p
    }

    /// `av_gain_map_params_validate()`.
    pub fn validate(&self) -> Result<(), i32> {
        let ok = |c: bool| if c { Ok(()) } else { Err(-1094995529) }; // AVERROR_INVALIDDATA
        ok((0..=0).contains(&self.version))?;
        ok(self.nb_channels == 1 || self.nb_channels == 3)?;
        ok(self.base_hdr_headroom.num >= 0 && self.base_hdr_headroom.den > 0)?;
        ok(self.alternate_hdr_headroom.num >= 0 && self.alternate_hdr_headroom.den > 0)?;
        for c in 0..self.nb_channels as usize {
            let ch = &self.channels[c];
            ok(ch.gain_map_min.den > 0)?;
            ok(ch.gain_map_max.den > 0)?;
            ok(ch.gamma.num >= 0 && ch.gamma.den > 0)?;
            ok(ch.gamma.num != 0)?;
            ok(ch.base_offset.num >= 0 && ch.base_offset.den > 0)?;
            ok(ch.alternate_offset.num >= 0 && ch.alternate_offset.den > 0)?;
            ok(rustmpeg_util::rational::av_cmp_q(ch.gain_map_min, ch.gain_map_max) <= 0)?;
        }
        Ok(())
    }
}

/// `GainMapEOTF`.
#[derive(Clone)]
struct GainMapEotf {
    trc: i32,
    eotf: Option<EotfFn>,
    lw: f64,
    lut: Vec<f32>,
}

const GAINMAP_LUT_SIZE: usize = 1025;
const SDR_DIFFUSE_WHITE: f64 = 203.0;

const GAINMAP_CSP_BASE: i32 = 0;
const GAINMAP_CSP_ALT: i32 = 1;
const GAINMAP_RGB: i32 = 0;
const GAINMAP_LUMA: i32 = 1;
const GAINMAP_MAXRGB: i32 = 2;

const MEASURE_MIN: i32 = 1 << 0;
const MEASURE_MAX: i32 = 1 << 1;
const MEASURE_GAMMA: i32 = 1 << 2;
const MEASURE_RANGE: i32 = MEASURE_MIN | MEASURE_MAX;

/// AVOptions of `gainmap`.
#[derive(Clone, Copy)]
pub struct GainMapOpts {
    pub mode: i32,
    pub colorspace: i32,
    pub gain_min: rustmpeg_util::AVRational,
    pub gain_max: rustmpeg_util::AVRational,
    pub gamma: rustmpeg_util::AVRational,
    pub base_offset: rustmpeg_util::AVRational,
    pub alt_offset: rustmpeg_util::AVRational,
    pub base_nits: rustmpeg_util::AVRational,
    pub alt_nits: rustmpeg_util::AVRational,
}

impl Default for GainMapOpts {
    fn default() -> Self {
        Self {
            mode: GAINMAP_RGB,
            colorspace: GAINMAP_CSP_BASE,
            gain_min: rustmpeg_util::AVRational::new(0, 0),
            gain_max: rustmpeg_util::AVRational::new(0, 0),
            gamma: rustmpeg_util::AVRational::new(0, 0),
            base_offset: rustmpeg_util::AVRational::new(1, 64),
            alt_offset: rustmpeg_util::AVRational::new(1, 64),
            base_nits: rustmpeg_util::AVRational::new(0, 0),
            alt_nits: rustmpeg_util::AVRational::new(0, 0),
        }
    }
}

struct GainMapCfg {
    nb_channels: i32,
    colorspace: i32,
    convert: i32,
    sign: i32,
    base_eotf: GainMapEotf,
    alt_eotf: GainMapEotf,
    rgb2y: [f32; 3],
    rgb2rgb: [[f32; 3]; 3],
    quant_scale: [f32; 3],
    quant_offset: [f32; 3],
    quant_gamma: [f32; 3],
    measure: i32,
    params: GainMapParams,
    slice_min: [f32; 3],
    slice_max: [f32; 3],
    slice_sum: [f64; 3],
}

/// `vf_gainmap.c`: generate an HDR gain map from a base/alternate pair.
pub struct GainMapFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub opts: GainMapOpts,
    cfg: Option<GainMapCfg>,
}

/// `av_clipd()`.
fn clipd(a: f64, amin: f64, amax: f64) -> f64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_clipf()`.
fn clipf(a: f32, amin: f32, amax: f32) -> f32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `quantq()`: quantize to a fixed point representation.
fn quantq(x: f64, rnd: &str) -> rustmpeg_util::AVRational {
    let scale: i32 = 1 << 22;
    let x = match rnd {
        "down" => (x * f64::from(scale)).floor(),
        "up" => (x * f64::from(scale)).ceil(),
        _ => (x * f64::from(scale)).round(),
    };
    let (num, den, _) = rustmpeg_util::rational::av_reduce(x as i64, i64::from(scale), i64::from(i32::MAX));
    rustmpeg_util::AVRational::new(num, den)
}

/// `double_to_rational()` / the RATIONAL branch of `write_number()`.
fn parse_rational_opt(s: &str, min: f64, max: f64, default: f64) -> Result<rustmpeg_util::AVRational, i32> {
    let t = strip_quotes(s);
    // scan_ratio_sep: "num:den" or "num/den"
    if let Some(i) = t.find([':', '/']) {
        if let (Ok(num), Ok(den)) = (t[..i].trim().parse::<i32>(), t[i + 1..].trim().parse::<i32>()) {
            if den == 0 || max * f64::from(den) < f64::from(num) || min * f64::from(den) > f64::from(num) {
                return Err(EINVAL);
            }
            return Ok(rustmpeg_util::AVRational::new(num, den));
        }
    }
    let d = eval_number(&t, min, max, &[], default)?;
    if (d as i32) as f64 == d {
        Ok(rustmpeg_util::AVRational::new(d as i32, 1))
    } else {
        Ok(rustmpeg_util::av_d2q(d, i32::MAX))
    }
}

impl GainMapFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut o = GainMapOpts::default();
        walk_opts(
            args,
            &[
                "mode", "colorspace", "min", "max", "gamma", "base_offset", "alt_offset",
                "base_nits", "alt_nits",
            ],
            |k, v| {
                match k {
                    "mode" => {
                        o.mode = parse_int_unit(
                            v,
                            0.0,
                            2.0,
                            0.0,
                            &[("rgb", 0.0), ("luma", 1.0), ("maxrgb", 2.0)],
                        )?
                    }
                    "colorspace" => {
                        o.colorspace = parse_int_unit(
                            v,
                            0.0,
                            1.0,
                            0.0,
                            &[("base", 0.0), ("alternate", 1.0)],
                        )?
                    }
                    "min" => o.gain_min = parse_rational_opt(v, -32.0, 32.0, f64::NAN)?,
                    "max" => o.gain_max = parse_rational_opt(v, -32.0, 32.0, f64::NAN)?,
                    "gamma" => o.gamma = parse_rational_opt(v, 0.0001, 100.0, f64::NAN)?,
                    "base_offset" => o.base_offset = parse_rational_opt(v, 1e-6, 1.0, 1.0 / 64.0)?,
                    "alt_offset" => o.alt_offset = parse_rational_opt(v, 1e-6, 1.0, 1.0 / 64.0)?,
                    "base_nits" => o.base_nits = parse_rational_opt(v, 1.0, 10000.0, f64::NAN)?,
                    "alt_nits" => o.alt_nits = parse_rational_opt(v, 1.0, 10000.0, f64::NAN)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // init()
        if rustmpeg_util::rational::av_cmp_q(o.gain_min, o.gain_max) >= 0 {
            return Err(EINVAL);
        }
        let nb_channels = if o.mode == GAINMAP_RGB { 3 } else { 1 };
        let mut measure = 0;
        if o.gain_min.den == 0 {
            measure |= MEASURE_MIN;
        }
        if o.gain_max.den == 0 {
            measure |= MEASURE_MAX;
        }
        if o.gamma.den == 0 {
            measure |= MEASURE_GAMMA;
        }
        let mut params = GainMapParams::default_params();
        params.version = 0;
        params.nb_channels = nb_channels;
        params.use_base_color_space = (o.colorspace == GAINMAP_CSP_BASE) as i32;
        for c in 0..nb_channels as usize {
            params.channels[c].base_offset = o.base_offset;
            params.channels[c].alternate_offset = o.alt_offset;
        }
        let mut cfg = GainMapCfg {
            nb_channels,
            colorspace: o.colorspace,
            convert: 0,
            sign: 0,
            base_eotf: GainMapEotf {
                trc: -1,
                eotf: None,
                lw: 0.0,
                lut: vec![0.0; GAINMAP_LUT_SIZE + 1],
            },
            alt_eotf: GainMapEotf {
                trc: -1,
                eotf: None,
                lw: 0.0,
                lut: vec![0.0; GAINMAP_LUT_SIZE + 1],
            },
            rgb2y: [0.0; 3],
            rgb2rgb: [[0.0; 3]; 3],
            quant_scale: [0.0; 3],
            quant_offset: [0.0; 3],
            quant_gamma: [0.0; 3],
            measure,
            params,
            slice_min: [0.0; 3],
            slice_max: [0.0; 3],
            slice_sum: [0.0; 3],
        };
        for c in 0..nb_channels as usize {
            if measure & MEASURE_RANGE == 0 {
                Self::setup_range(&mut cfg, c, o.gain_min, o.gain_max);
            }
            if measure & MEASURE_GAMMA == 0 {
                Self::setup_gamma(&mut cfg, c, o.gamma);
            }
        }
        let in_fmt = av_pix_fmt_from_name("gbrpf32le").unwrap();
        let out_fmt = if nb_channels == 1 {
            av_pix_fmt_from_name("grayf32le").unwrap()
        } else {
            av_pix_fmt_from_name("gbrpf32le").unwrap()
        };
        Ok(Box::new(Self {
            in_pads: vec![
                FilterPad::with_formats("base", MEDIA_VIDEO, &[in_fmt]),
                FilterPad::with_formats("alternate", MEDIA_VIDEO, &[in_fmt]),
            ],
            out_pads: vec![FilterPad::with_formats("default", MEDIA_VIDEO, &[out_fmt])],
            opts: o,
            cfg: Some(cfg),
        }))
    }

    /// Output pixel format (grayf32 for single-channel modes, gbrpf32 else).
    #[must_use]
    pub fn output_format(&self) -> i32 {
        let nb_ch = if self.opts.mode == GAINMAP_RGB { 3 } else { 1 };
        if nb_ch == 1 {
            av_pix_fmt_from_name("grayf32le").unwrap()
        } else {
            av_pix_fmt_from_name("gbrpf32le").unwrap()
        }
    }

    fn setup_range(cfg: &mut GainMapCfg, ch: usize, min: rustmpeg_util::AVRational, mut max: rustmpeg_util::AVRational) {
        if rustmpeg_util::rational::av_cmp_q(max, min) <= 0 {
            cfg.quant_scale[ch] = 0.0;
            cfg.quant_offset[ch] = 0.0;
            max = min;
        } else {
            let minf = min.q2d() as f32;
            let maxf = max.q2d() as f32;
            cfg.quant_scale[ch] = 1.0 / (maxf - minf);
            cfg.quant_offset[ch] = -minf * cfg.quant_scale[ch];
        }
        cfg.params.channels[ch].gain_map_min = min;
        cfg.params.channels[ch].gain_map_max = max;
    }

    fn setup_gamma(cfg: &mut GainMapCfg, ch: usize, gamma: rustmpeg_util::AVRational) {
        cfg.quant_gamma[ch] = gamma.q2d() as f32;
        cfg.params.channels[ch].gamma = gamma;
    }

    /// `update_eotf()`.
    fn update_eotf(tf: &mut GainMapEotf, trc: i32, eotf: EotfFn, lw: f64) {
        if trc == tf.trc && lw == tf.lw {
            return;
        }
        tf.trc = trc;
        tf.lw = lw;
        match trc {
            AVCOL_TRC_BT709
            | AVCOL_TRC_GAMMA22
            | AVCOL_TRC_GAMMA28
            | AVCOL_TRC_SMPTE170M
            | AVCOL_TRC_SMPTE240M
            | AVCOL_TRC_LINEAR
            | AVCOL_TRC_IEC61966_2_4
            | AVCOL_TRC_BT1361_ECG
            | AVCOL_TRC_IEC61966_2_1
            | AVCOL_TRC_BT2020_10
            | AVCOL_TRC_BT2020_12
            | AVCOL_TRC_SMPTE2084 => {
                for i in 0..GAINMAP_LUT_SIZE {
                    let mut x = [i as f64 / (GAINMAP_LUT_SIZE - 1) as f64, 0.0, 0.0];
                    eotf_run(eotf, lw, 0.0, &mut x);
                    tf.lut[i] = (x[0] / SDR_DIFFUSE_WHITE) as f32;
                }
                tf.lut[GAINMAP_LUT_SIZE] = tf.lut[GAINMAP_LUT_SIZE - 1];
                tf.eotf = None;
            }
            _ => {
                tf.eotf = Some(eotf);
            }
        }
    }

    /// `frame_luminance()` (mastering-display side data is not modelled).
    fn frame_luminance(frame: &AVFrame) -> f64 {
        match frame.color_trc {
            AVCOL_TRC_SMPTE2084 => 10000.0,
            AVCOL_TRC_ARIB_STD_B67 => 1000.0,
            _ => SDR_DIFFUSE_WHITE,
        }
    }

    /// `setup_colorspace()`.
    fn setup_colorspace(&self, cfg: &mut GainMapCfg, base: &AVFrame, alt: &AVFrame) -> Result<(), i32> {
        let o = self.opts;
        let base_eotf = av_csp_itu_eotf(base.color_trc).ok_or(EINVAL)?;
        let alt_eotf = av_csp_itu_eotf(alt.color_trc).ok_or(EINVAL)?;
        let mut base_desc = av_csp_primaries_desc_from_id(base.color_primaries).ok_or(EINVAL)?;
        let mut alt_desc = av_csp_primaries_desc_from_id(alt.color_primaries).ok_or(EINVAL)?;
        let base_lw = if o.base_nits.den != 0 { o.base_nits.q2d() } else { Self::frame_luminance(base) };
        let alt_lw = if o.alt_nits.den != 0 { o.alt_nits.q2d() } else { Self::frame_luminance(alt) };
        let base_headroom = (base_lw / SDR_DIFFUSE_WHITE).log2().max(0.0);
        let alt_headroom = (alt_lw / SDR_DIFFUSE_WHITE).log2().max(0.0);
        cfg.params.base_hdr_headroom = quantq(base_headroom, "near");
        cfg.params.alternate_hdr_headroom = quantq(alt_headroom, "near");
        cfg.sign = if alt_headroom > base_headroom {
            1
        } else if alt_headroom < base_headroom {
            -1
        } else {
            0
        };
        if cfg.sign == 0 {
            for i in 0..cfg.nb_channels as usize {
                Self::setup_range(cfg, i, rustmpeg_util::AVRational::new(0, 1), rustmpeg_util::AVRational::new(0, 1));
                Self::setup_gamma(cfg, i, rustmpeg_util::AVRational::new(1, 1));
            }
            return Ok(());
        }
        Self::update_eotf(&mut cfg.base_eotf, base.color_trc, base_eotf, base_lw);
        Self::update_eotf(&mut cfg.alt_eotf, alt.color_trc, alt_eotf, alt_lw);
        if o.colorspace == GAINMAP_CSP_ALT {
            std::mem::swap(&mut base_desc, &mut alt_desc);
        }
        let rgb2xyz = fill_rgb2xyz_table(&base_desc);
        for i in 0..3 {
            cfg.rgb2y[i] = (rgb2xyz[1][i] / base_desc.wp.1.q2d()) as f32;
        }
        cfg.convert = (base.color_primaries != alt.color_primaries) as i32;
        if cfg.convert != 0 {
            let xyz2rgb = matrix_invert_3x3(rgb2xyz);
            let rgb2xyz_alt = fill_rgb2xyz_table(&alt_desc);
            let rgb2rgb = matrix_mul_3x3(rgb2xyz_alt, xyz2rgb);
            for i in 0..3 {
                for j in 0..3 {
                    cfg.rgb2rgb[i][j] = rgb2rgb[i][j] as f32;
                }
            }
        } else {
            cfg.rgb2rgb = [[0.0; 3]; 3];
            for i in 0..3 {
                cfg.rgb2rgb[i][i] = 1.0;
            }
        }
        Ok(())
    }

    /// `get_pixel()`.
    fn get_pixel(
        cfg: &GainMapCfg,
        dst: &mut [f32; 3],
        src: &[&[f32]; 3],
        x: usize,
        alt: bool,
    ) {
        let tf = if alt { &cfg.alt_eotf } else { &cfg.base_eotf };
        let mut rgb = [0f32; 3];
        if let Some(eotf) = tf.eotf {
            let mut rgbd = [f64::from(src[0][x]), f64::from(src[1][x]), f64::from(src[2][x])];
            eotf_run(eotf, tf.lw, 0.0, &mut rgbd);
            for i in 0..3 {
                rgb[i] = (rgbd[i] / SDR_DIFFUSE_WHITE) as f32;
            }
        } else {
            for i in 0..3 {
                let fx = clipf(src[i][x], 0.0, 1.0) * (GAINMAP_LUT_SIZE as f32 - 1.0);
                let ix = fx as i32 as usize;
                let lo = tf.lut[ix];
                let hi = tf.lut[ix + 1];
                rgb[i] = lo + (fx - ix as f32) * (hi - lo);
            }
        }
        if cfg.convert != 0 && ((cfg.colorspace == GAINMAP_CSP_ALT) != alt) {
            let (r, g, b) = (rgb[0], rgb[1], rgb[2]);
            for i in 0..3 {
                dst[i] = (r * cfg.rgb2rgb[i][0] + g * cfg.rgb2rgb[i][1] + b * cfg.rgb2rgb[i][2]).max(0.0);
            }
        } else {
            for i in 0..3 {
                dst[i] = rgb[i].max(0.0);
            }
        }
    }

    pub fn process(&mut self, base: &AVFrame, alt: &AVFrame) -> Result<AVFrame, i32> {
        let mut cfg = self.cfg.take().ok_or(EINVAL)?;
        let r = self.process_inner(&mut cfg, base, alt);
        self.cfg = Some(cfg);
        r
    }

    fn process_inner(&self, cfg: &mut GainMapCfg, base: &AVFrame, alt: &AVFrame) -> Result<AVFrame, i32> {
        if base.width != alt.width || base.height != alt.height {
            return Err(EINVAL);
        }
        self.setup_colorspace(cfg, base, alt)?;
        let out_fmt = self.output_format();
        let w = base.width;
        let h = base.height;
        let mut out = alloc_video_frame(out_fmt, w, h)?;
        rustmpeg_util::av_frame_copy_props(&mut out, base);
        out.color_trc = AVCOL_TRC_UNSPECIFIED;
        out.color_primaries = AVCOL_PRI_UNSPECIFIED;
        out.colorspace = 2;
        out.color_range = 2; // AVCOL_RANGE_JPEG
        if cfg.sign == 0 {
            for i in 0..cfg.nb_channels as usize {
                let plane = if cfg.nb_channels == 1 { 0 } else { [2usize, 0, 1][i] };
                let ls = out.linesize[plane].max(0) as usize;
                let hgt = out.height as usize;
                let dst = out.plane_mut(plane);
                for y in 0..hgt {
                    for b in &mut dst[y * ls..y * ls + ls] {
                        *b = 0;
                    }
                }
            }
            return Ok(out);
        }
        let measure = cfg.measure != 0;
        let quant = !measure;
        self.slice_internal(cfg, base, alt, &mut out, quant)?;
        if measure {
            self.choose_quant_params(cfg, w, h);
            self.slice_quant(cfg, &mut out)?;
        }
        cfg.params.validate().map_err(|_| -558323010i32)?;
        Ok(out)
    }

    fn slice_internal(
        &self,
        cfg: &mut GainMapCfg,
        base: &AVFrame,
        alt: &AVFrame,
        out: &mut AVFrame,
        quant: bool,
    ) -> Result<(), i32> {
        let o = self.opts;
        let gbr_order = [2usize, 0, 1];
        let scale = cfg.quant_scale;
        let offset = cfg.quant_offset;
        let gamma = cfg.quant_gamma;
        let base_off = o.base_offset.q2d() as f32;
        let alt_off = o.alt_offset.q2d() as f32;
        let sign = cfg.sign as f32;
        let width = out.width as usize;
        let height = out.height as usize;
        let nb_ch = cfg.nb_channels as usize;
        let mut min = [f32::MAX; 3];
        let mut max = [-f32::MAX; 3];
        let mut sum = [0f64; 3];
        let mode = o.mode;

        let read_row = |frame: &AVFrame, p: usize, y: usize, w: usize| -> Vec<f32> {
            let ls = frame.linesize[p].max(0) as usize;
            let src = frame.plane(p);
            (0..w)
                .map(|x| {
                    let off = y * ls + x * 4;
                    f32::from_ne_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
                })
                .collect()
        };

        for y in 0..height {
            let b_row = [
                read_row(base, gbr_order[0], y, width),
                read_row(base, gbr_order[1], y, width),
                read_row(base, gbr_order[2], y, width),
            ];
            let a_row = [
                read_row(alt, gbr_order[0], y, width),
                read_row(alt, gbr_order[1], y, width),
                read_row(alt, gbr_order[2], y, width),
            ];
            let mut out_rows: Vec<Vec<f32>> = Vec::new();
            for i in 0..nb_ch {
                let p = if nb_ch == 1 { 0 } else { gbr_order[i] };
                let ls = out.linesize[p].max(0) as usize;
                let src = out.plane(p);
                let row: Vec<f32> = (0..width)
                    .map(|x| {
                        let off = y * ls + x * 4;
                        f32::from_ne_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
                    })
                    .collect();
                out_rows.push(row);
            }
            let br: [&[f32]; 3] = [&b_row[0], &b_row[1], &b_row[2]];
            let ar: [&[f32]; 3] = [&a_row[0], &a_row[1], &a_row[2]];
            for x in 0..width {
                let mut b = [0f32; 3];
                let mut a = [0f32; 3];
                let mut gain = [0f32; 3];
                Self::get_pixel(cfg, &mut b, &br, x, false);
                Self::get_pixel(cfg, &mut a, &ar, x, true);
                let g = |a: f32, b: f32| sign * ((a + alt_off) / (b + base_off)).log2();
                match mode {
                    GAINMAP_MAXRGB => {
                        gain[0] = g(a[0].max(a[1]).max(a[2]), b[0].max(b[1]).max(b[2]));
                    }
                    GAINMAP_LUMA => {
                        let y_a = cfg.rgb2y[0] * a[0] + cfg.rgb2y[1] * a[1] + cfg.rgb2y[2] * a[2];
                        let y_b = cfg.rgb2y[0] * b[0] + cfg.rgb2y[1] * b[1] + cfg.rgb2y[2] * b[2];
                        gain[0] = g(y_a, y_b);
                    }
                    _ => {
                        gain[0] = g(a[0], b[0]);
                        gain[1] = g(a[1], b[1]);
                        gain[2] = g(a[2], b[2]);
                    }
                }
                for i in 0..nb_ch {
                    if quant {
                        out_rows[i][x] = quantize(gain[i], scale[i], offset[i], gamma[i]);
                    } else {
                        out_rows[i][x] = gain[i];
                        min[i] = min[i].min(gain[i]);
                        max[i] = max[i].max(gain[i]);
                        sum[i] += f64::from(gain[i]);
                    }
                }
            }
            for i in 0..nb_ch {
                let p = if nb_ch == 1 { 0 } else { gbr_order[i] };
                let ls = out.linesize[p].max(0) as usize;
                let dst = out.plane_mut(p);
                for x in 0..width {
                    let v = out_rows[i][x].to_ne_bytes();
                    dst[y * ls + x * 4..y * ls + x * 4 + 4].copy_from_slice(&v);
                }
            }
        }
        for i in 0..3 {
            if !quant {
                cfg.slice_min[i] = min[i];
                cfg.slice_max[i] = max[i];
                cfg.slice_sum[i] = sum[i];
            }
        }
        Ok(())
    }

    fn slice_quant(&self, cfg: &mut GainMapCfg, out: &mut AVFrame) -> Result<(), i32> {
        let gbr_order = [2usize, 0, 1];
        let scale = cfg.quant_scale;
        let offset = cfg.quant_offset;
        let gamma = cfg.quant_gamma;
        let nb_ch = cfg.nb_channels as usize;
        let width = out.width as usize;
        let height = out.height as usize;
        for y in 0..height {
            for i in 0..nb_ch {
                let p = if nb_ch == 1 { 0 } else { gbr_order[i] };
                let ls = out.linesize[p].max(0) as usize;
                let dst = out.plane_mut(p);
                for x in 0..width {
                    let off = y * ls + x * 4;
                    let v = f32::from_ne_bytes([dst[off], dst[off + 1], dst[off + 2], dst[off + 3]]);
                    let q = quantize(v, scale[i], offset[i], gamma[i]);
                    dst[off..off + 4].copy_from_slice(&q.to_ne_bytes());
                }
            }
        }
        Ok(())
    }

    fn choose_quant_params(&self, cfg: &mut GainMapCfg, width: i32, height: i32) {
        let mut frame_min = [f32::MAX; 3];
        let mut frame_max = [-f32::MAX; 3];
        let mut frame_sum = [0f64; 3];
        for i in 0..cfg.nb_channels as usize {
            frame_min[i] = frame_min[i].min(cfg.slice_min[i]);
            frame_max[i] = frame_max[i].max(cfg.slice_max[i]);
            frame_sum[i] += cfg.slice_sum[i];
        }
        for i in 0..cfg.nb_channels as usize {
            let mut min = self.opts.gain_min;
            let mut max = self.opts.gain_max;
            if cfg.measure & MEASURE_MIN != 0 {
                min = quantq(f64::from(frame_min[i]), "down");
            }
            if cfg.measure & MEASURE_MAX != 0 {
                max = quantq(f64::from(frame_max[i]), "up");
            }
            if cfg.measure & MEASURE_RANGE != 0 {
                Self::setup_range(cfg, i, min, max);
            }
            if cfg.measure & MEASURE_GAMMA == 0 {
                continue;
            }
            let nb_pixels = i64::from(width) * i64::from(height);
            let mean = frame_sum[i] / nb_pixels as f64;
            let mean_quant = f64::from(cfg.quant_scale[i]) * mean + f64::from(cfg.quant_offset[i]);
            let gamma = 0.5f64.ln() / clipd(mean_quant, 0.01, 0.99).ln();
            Self::setup_gamma(cfg, i, quantq(clipd(gamma, 1.0 / 8.0, 8.0), "near"));
        }
    }

    /// The gain map metadata generated for the last frame.
    #[must_use]
    pub fn params(&self) -> Option<&GainMapParams> {
        self.cfg.as_ref().map(|c| &c.params)
    }
}

/// `quantize()`.
fn quantize(gain: f32, scale: f32, offset: f32, gamma: f32) -> f32 {
    let norm = clipf(scale * gain + offset, 0.0, 1.0);
    if gamma == 1.0 { norm } else { norm.powf(gamma) }
}

impl FilterInstance for GainMapFilter {
    fn name(&self) -> &str {
        "gainmap"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        vec![in_fmt]
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.process(&frame, &frame)
    }
}

// =====================================================================
// vf_ssim360.c: structural similarity between two 360 video streams
// =====================================================================

const SSIM360_RIGHT: i32 = 0;
const SSIM360_LEFT: i32 = 1;
const SSIM360_TOP: i32 = 2;
const SSIM360_BOTTOM: i32 = 3;
const SSIM360_FRONT: i32 = 4;
const SSIM360_BACK: i32 = 5;

const SSIM360_DEFAULT_EXPANSION_COEF: f32 = 1.01;
const SSIM360_BARREL_THETA_RANGE: f32 =
    SSIM360_DEFAULT_EXPANSION_COEF * 2.0 * std::f32::consts::PI;
const SSIM360_BARREL_PHI_RANGE: f32 = SSIM360_DEFAULT_EXPANSION_COEF * std::f32::consts::FRAC_PI_2;
const SSIM360_FIXED_POINT_PRECISION: i32 = 16;
const SSIM360_HIST_SIZE: usize = 131072;

const SSIM360_PERCENTILE_LIST: &[f64] = &[1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0];

const SSIM360_STEREO_TB: i32 = 0;
const SSIM360_STEREO_LR: i32 = 1;
const SSIM360_STEREO_MONO: i32 = 2;
const SSIM360_STEREO_N: i32 = 3;

const SSIM360_PROJECTION_CUBEMAP32: i32 = 0;
const SSIM360_PROJECTION_CUBEMAP23: i32 = 1;
const SSIM360_PROJECTION_BARREL: i32 = 2;
const SSIM360_PROJECTION_BARREL_SPLIT: i32 = 3;
const SSIM360_PROJECTION_EQUIRECT: i32 = 4;
const SSIM360_PROJECTION_N: i32 = 5;

/// `ssim360_pixfmts[]`, as upstream names in table order.
pub const SSIM360_FORMATS: &[&str] = &[
    "gray8",
    "yuv420p", "yuv422p", "yuv444p", "yuv440p", "yuv411p", "yuv410p",
    "yuvj411p", "yuvj420p", "yuvj422p", "yuvj440p", "yuvj444p",
    "gbrp",
    "yuv420p9le", "yuv422p9le", "yuv444p9le", "gbrp9le",
    "yuv420p10le", "yuv422p10le", "yuv444p10le", "gbrp10le",
    "yuv420p12le", "yuv422p12le", "yuv444p12le", "gbrp12le",
    "yuv420p14le", "yuv422p14le", "yuv444p14le", "gbrp14le",
    "yuv420p16le", "yuv422p16le", "yuv444p16le", "gbrp16le",
];

/// `Map2D`.
#[derive(Clone, Default)]
pub struct Map2D {
    pub w: i32,
    pub h: i32,
    pub value: Vec<f64>,
}

/// `BilinearMap`.
#[derive(Clone, Copy, Default)]
struct BilinearMap {
    tli: i32,
    tri: i32,
    bli: i32,
    bri: i32,
    tlf: i32,
    trf: i32,
    blf: i32,
    brf: i32,
}

/// `SampleParams`.
#[derive(Clone, Copy, Default)]
struct SampleParams {
    sample_stride: i32,
    x_image_offset: i32,
    y_image_offset: i32,
    x_image_range: i32,
    y_image_range: i32,
    projection: i32,
    expand_coef: f32,
}

/// AVOptions of `ssim360`.
#[derive(Clone, Default)]
pub struct Ssim360Opts {
    pub stats_file_str: Option<String>,
    pub compute_chroma: i32,
    pub frame_skip_ratio: i32,
    pub ref_projection: i32,
    pub main_projection: i32,
    pub ref_stereo_format: i32,
    pub main_stereo_format: i32,
    pub ref_pad: f32,
    pub main_pad: f32,
    pub use_tape: i32,
    pub heatmap_str: Option<String>,
    pub default_heatmap_w: i32,
    pub default_heatmap_h: i32,
}

fn ssim360_default_opts() -> Ssim360Opts {
    Ssim360Opts {
        stats_file_str: None,
        compute_chroma: 1,
        frame_skip_ratio: 0,
        ref_projection: SSIM360_PROJECTION_EQUIRECT,
        main_projection: SSIM360_PROJECTION_N,
        ref_stereo_format: SSIM360_STEREO_MONO,
        main_stereo_format: SSIM360_STEREO_N,
        ref_pad: 0.0,
        main_pad: 0.0,
        use_tape: 0,
        heatmap_str: None,
        default_heatmap_w: 32,
        default_heatmap_h: 16,
    }
}

/// `ssim360_4x4xn_8bit()`.
fn ssim360_4x4xn_8bit(
    main: &[u8],
    main_stride: usize,
    ref_: &[u8],
    ref_stride: usize,
    sums: &mut [[i32; 4]],
    width: usize,
) {
    for z in 0..width {
        let mut s1: u32 = 0;
        let mut s2: u32 = 0;
        let mut ss: u32 = 0;
        let mut s12: u32 = 0;
        for y in 0..4 {
            for x in 0..4 {
                let a = u32::from(main[4 * z + x + y * main_stride]);
                let b = u32::from(ref_[4 * z + x + y * ref_stride]);
                s1 += a;
                s2 += b;
                ss += a * a;
                ss += b * b;
                s12 += a * b;
            }
        }
        sums[z][0] = s1 as i32;
        sums[z][1] = s2 as i32;
        sums[z][2] = ss as i32;
        sums[z][3] = s12 as i32;
    }
}

/// `ssim360_end1()`.
fn ssim360_end1(s1: i32, s2: i32, ss: i32, s12: i32) -> f32 {
    let ssim_c1 = (0.01f64 * 0.01 * 255.0 * 255.0 * 64.0 + 0.5) as i32;
    let ssim_c2 = (0.03f64 * 0.03 * 255.0 * 255.0 * 64.0 * 63.0 + 0.5) as i32;
    let fs1 = s1;
    let fs2 = s2;
    let fss = ss;
    let fs12 = s12;
    let vars = fss
        .wrapping_mul(64)
        .wrapping_sub(fs1.wrapping_mul(fs1))
        .wrapping_sub(fs2.wrapping_mul(fs2));
    let covar = fs12.wrapping_mul(64).wrapping_sub(fs1.wrapping_mul(fs2));
    (2i32.wrapping_mul(fs1).wrapping_mul(fs2).wrapping_add(ssim_c1) as f32)
        * (2i32.wrapping_mul(covar).wrapping_add(ssim_c2) as f32)
        / ((fs1.wrapping_mul(fs1)
            .wrapping_add(fs2.wrapping_mul(fs2))
            .wrapping_add(ssim_c1) as f32)
            * (vars.wrapping_add(ssim_c2) as f32))
}

/// `ssim360_endn_8bit()`.
fn ssim360_endn_8bit(
    sum0: &[[i32; 4]],
    sum1: &[[i32; 4]],
    width: usize,
    density: Option<(&Map2D, usize)>,
    total_weight: &mut f64,
) -> f64 {
    let mut ssim360 = 0.0f64;
    for i in 0..width {
        let weight = match density {
            Some((d, row_off)) => {
                d.value[row_off + (((0.5 + i as f64) / width as f64) * f64::from(d.w)) as usize]
            }
            None => 1.0,
        };
        ssim360 += weight
            * f64::from(ssim360_end1(
                sum0[i][0] + sum0[i + 1][0] + sum1[i][0] + sum1[i + 1][0],
                sum0[i][1] + sum0[i + 1][1] + sum1[i][1] + sum1[i + 1][1],
                sum0[i][2] + sum0[i + 1][2] + sum1[i][2] + sum1[i + 1][2],
                sum0[i][3] + sum0[i + 1][3] + sum1[i][3] + sum1[i + 1][3],
            ));
        *total_weight += weight;
    }
    ssim360
}

/// `ssim360_plane_8bit()`.
fn ssim360_plane_8bit(
    main: &[u8],
    main_stride: usize,
    ref_: &[u8],
    ref_stride: usize,
    width: i32,
    height: i32,
    density: Option<&Map2D>,
) -> f64 {
    let wb = (width >> 2) as usize;
    let mut sum0 = vec![[0i32; 4]; wb + 3];
    let mut sum1 = vec![[0i32; 4]; wb + 3];
    let mut z = 0usize;
    let mut ssim360 = 0.0f64;
    let mut total_weight = 0.0f64;
    let width = width >> 2;
    let height = height >> 2;
    for y in 1..height as usize {
        while z <= y {
            std::mem::swap(&mut sum0, &mut sum1);
            ssim360_4x4xn_8bit(
                &main[4 * z * main_stride..],
                main_stride,
                &ref_[4 * z * ref_stride..],
                ref_stride,
                &mut sum0,
                width as usize,
            );
            z += 1;
        }
        let dens = density.map(|d| {
            let row = (y as f64 / f64::from(height) * f64::from(d.h)) as usize;
            (d, row * d.w as usize)
        });
        ssim360 += ssim360_endn_8bit(&sum0, &sum1, (width - 1) as usize, dens, &mut total_weight);
    }
    ssim360 / total_weight
}

/// `ssim360_db()`.
#[must_use]
pub fn ssim360_db(ssim360: f64, weight: f64) -> f64 {
    10.0 * (weight / (weight - ssim360)).log10()
}

/// C `printf("%f")` spelling (lowercase nan/inf), so log lines compare.
#[must_use]
pub fn fmt_f64_c(v: f64) -> String {
    if v.is_nan() {
        // UCRT printf prints "nan" regardless of the NaN sign bit.
        "nan".to_string()
    } else if v.is_infinite() {
        if v < 0.0 {
            "-inf".to_string()
        } else {
            "inf".to_string()
        }
    } else {
        format!("{v:.6}")
    }
}

/// `get_radius_between_negative_and_positive_pi()`.
fn get_radius_between_negative_and_positive_pi(theta: f32) -> f32 {
    let pi = std::f32::consts::PI;
    let floor_theta_by_2pi = (theta / (2.0 * pi)) as i32 - i32::from(theta < 0.0);
    let theta = theta - 2.0 * pi * floor_theta_by_2pi as f32;
    let floor_theta_by_pi = (theta / pi) as i32;
    let theta = theta - 2.0 * pi * floor_theta_by_pi as f32;
    pi.min((-pi).max(theta))
}

/// `get_heat()`.
fn get_heat(heatmaps: &[Map2D], heat_idx: usize, angular_resolution: f32, norm_tape_pos: f32) -> f32 {
    if heatmaps.is_empty() {
        return 1.0;
    }
    let pitch = (norm_tape_pos * 2.0).asin();
    let mut yaw = std::f32::consts::FRAC_PI_2 * pitch / angular_resolution;
    yaw = get_radius_between_negative_and_positive_pi(yaw);
    let norm_pitch = 1.0 - (pitch / std::f32::consts::PI + 0.5);
    let norm_yaw = yaw / 2.0 / std::f32::consts::PI + 0.5;
    let map = &heatmaps[heat_idx.min(heatmaps.len() - 1)];
    let w = (map.w - 1).min(0.max((map.w as f32 * norm_yaw) as i32));
    let h = (map.h - 1).min(0.max((map.h as f32 * norm_pitch) as i32));
    map.value[(h * map.w + w) as usize] as f32
}

/// `compute_bilinear_map()`.
fn compute_bilinear_map(p: &SampleParams, m: &mut BilinearMap, x: f32, y: f32) {
    let fixed_point_scale = (1 << SSIM360_FIXED_POINT_PRECISION) as f32;
    let x_image = clipf(x * p.x_image_range as f32, 0.0, p.x_image_range as f32)
        + p.x_image_offset as f32;
    let y_image = clipf(y * p.y_image_range as f32, 0.0, p.y_image_range as f32)
        + p.y_image_offset as f32;
    let x_floor = x_image as i32;
    let y_floor = y_image as i32;
    let x_diff = x_image - x_floor as f32;
    let y_diff = y_image - y_floor as f32;
    let x_ceil = x_floor + i32::from(x_diff > 1e-6);
    let y_ceil = y_floor + i32::from(y_diff > 1e-6);
    let x_inv_diff = 1.0 - x_diff;
    let y_inv_diff = 1.0 - y_diff;
    m.tli = x_floor + y_floor * p.sample_stride;
    m.tri = x_ceil + y_floor * p.sample_stride;
    m.bli = x_floor + y_ceil * p.sample_stride;
    m.bri = x_ceil + y_ceil * p.sample_stride;
    m.tlf = (x_inv_diff * y_inv_diff * fixed_point_scale) as i32;
    m.trf = (x_diff * y_inv_diff * fixed_point_scale) as i32;
    m.blf = (x_inv_diff * y_diff * fixed_point_scale) as i32;
    m.brf = (x_diff * y_diff * fixed_point_scale) as i32;
}

/// `get_equirect_map()`.
fn get_equirect_map(phi: f32, theta: f32, x: &mut f32, y: &mut f32) {
    *x = 0.5 + theta / (2.0 * std::f32::consts::PI);
    *y = 0.5 - phi / std::f32::consts::PI;
}

/// `get_barrel_map()`.
fn get_barrel_map(phi: f32, theta: f32, x: &mut f32, y: &mut f32) {
    let abs_phi = phi.abs();
    if abs_phi <= std::f32::consts::FRAC_PI_4 {
        *x = 0.8 * (0.5 + theta / SSIM360_BARREL_THETA_RANGE);
        *y = 0.5 - phi / SSIM360_BARREL_PHI_RANGE;
    } else {
        let radial_ratio = abs_phi.cos() / (abs_phi.sin() * SSIM360_DEFAULT_EXPANSION_COEF);
        let mut circle_x = radial_ratio * theta.sin();
        let mut circle_y = radial_ratio * theta.cos();
        let mut offset_y = 0.25f32;
        if phi < 0.0 {
            circle_y *= -1.0;
            offset_y += 0.5;
        }
        *x = 0.8 + 0.1 * (1.0 + circle_x);
        *y = offset_y + 0.25 * circle_y;
        let _ = &mut circle_x;
    }
}

/// `get_barrel_split_map()`.
fn get_barrel_split_map(phi: f32, theta: f32, expand_coef: f32, x: &mut f32, y: &mut f32) {
    let abs_phi = phi.abs();
    let mut radian_pi_theta = theta / std::f32::consts::PI + 0.5;
    if radian_pi_theta < 0.0 {
        radian_pi_theta += 2.0;
    }
    let v_face = i32::from(radian_pi_theta >= 1.0);
    if abs_phi <= std::f32::consts::FRAC_PI_4 {
        *x = 2.0 / 3.0 * (0.5 + (radian_pi_theta - v_face as f32 - 0.5) / expand_coef);
        *y = 0.25 + 0.5 * v_face as f32 - phi / (std::f32::consts::PI * expand_coef);
    } else {
        let radial_ratio = abs_phi.cos() / (abs_phi.sin() * expand_coef);
        let mut circle_x = radial_ratio * theta.sin();
        let mut circle_y = radial_ratio * theta.cos();
        let mut offset_y = 0.25f32;
        if v_face == 1 {
            circle_x *= -1.0;
            circle_y = if circle_y >= 0.0 {
                1.0 - circle_y
            } else {
                -1.0 - circle_y
            };
            offset_y += 0.5;
            if phi < 0.0 {
                circle_y *= -1.0;
            }
        } else if phi < 0.0 {
            circle_y *= -1.0;
        }
        *x = 2.0 / 3.0 + 0.5 / 3.0 * (1.0 + circle_x);
        *y = offset_y + 0.25 * circle_y / expand_coef;
    }
}

/// `get_cubemap_face_map()`.
fn get_cubemap_face_map(
    axis_vec_x: f32,
    axis_vec_y: f32,
    axis_vec_z: f32,
    face_x: &mut f32,
    face_y: &mut f32,
) -> i32 {
    if axis_vec_y.abs() > 0.577 {
        let x_hit = axis_vec_x / axis_vec_y.abs();
        let z_hit = axis_vec_z / axis_vec_y;
        if x_hit.abs() <= 1.0 && z_hit.abs() <= 1.0 {
            *face_x = x_hit;
            *face_y = z_hit;
            return if axis_vec_y > 0.0 {
                SSIM360_TOP
            } else {
                SSIM360_BOTTOM
            };
        }
    }
    if axis_vec_x.abs() > 0.577 {
        let z_hit = -axis_vec_z / axis_vec_x;
        let y_hit = axis_vec_y / axis_vec_x.abs();
        if z_hit.abs() <= 1.0 && y_hit.abs() <= 1.0 {
            *face_x = z_hit;
            *face_y = -y_hit;
            return if axis_vec_x > 0.0 {
                SSIM360_RIGHT
            } else {
                SSIM360_LEFT
            };
        }
    }
    *face_x = axis_vec_x / axis_vec_z;
    *face_y = -axis_vec_y / axis_vec_z.abs();
    if axis_vec_z > 0.0 {
        SSIM360_FRONT
    } else {
        SSIM360_BACK
    }
}

/// `get_cubemap32_map()`.
fn get_cubemap32_map(phi: f32, theta: f32, x: &mut f32, y: &mut f32) {
    let face_projection_map = [0i32, 1, 2, 3, 4, 5]; // RIGHT LEFT TOP BOTTOM FRONT BACK
    let axis_vec_x = phi.cos() * theta.sin();
    let axis_vec_y = phi.sin();
    let axis_vec_z = phi.cos() * theta.cos();
    let mut face_x = 0.0f32;
    let mut face_y = 0.0f32;
    let face_index = get_cubemap_face_map(axis_vec_x, axis_vec_y, axis_vec_z, &mut face_x, &mut face_y);
    let x_offset = 1.0 / 3.0 * (face_projection_map[face_index as usize] % 3) as f32;
    let y_offset = 0.5 * (face_projection_map[face_index as usize] / 3) as f32;
    *x = x_offset + (face_x / SSIM360_DEFAULT_EXPANSION_COEF + 1.0) / 6.0;
    *y = y_offset + (face_y / SSIM360_DEFAULT_EXPANSION_COEF + 1.0) / 4.0;
}

/// `get_rotated_cubemap_map()`.
fn get_rotated_cubemap_map(phi: f32, theta: f32, expand_coef: f32, x: &mut f32, y: &mut f32) {
    // LEFT TOP FRONT BACK RIGHT BOTTOM
    let face_projection_map = [0i32, 1, 2, 3, 4, 5];
    let theta = theta + std::f32::consts::FRAC_PI_4;
    let axis_yaw_vec_x = phi.cos() * theta.sin();
    let axis_yaw_vec_y = phi.sin();
    let axis_yaw_vec_z = phi.cos() * theta.cos();
    let axis_pitch_vec_z =
        (axis_yaw_vec_z - axis_yaw_vec_y) / std::f32::consts::SQRT_2;
    let axis_pitch_vec_y =
        (axis_yaw_vec_y + axis_yaw_vec_z) / std::f32::consts::SQRT_2;
    let mut face_x = 0.0f32;
    let mut face_y = 0.0f32;
    let face_index =
        get_cubemap_face_map(axis_yaw_vec_x, axis_pitch_vec_y, axis_pitch_vec_z, &mut face_x, &mut face_y);
    if face_index == SSIM360_LEFT || face_index == SSIM360_FRONT || face_index == SSIM360_RIGHT {
        let upright_y = face_y;
        face_y = face_x;
        face_x = -upright_y;
    } else if face_index == SSIM360_TOP || face_index == SSIM360_BOTTOM {
        face_x *= -1.0;
        face_y *= -1.0;
    }
    let x_offset = 0.5 * (face_projection_map[face_index as usize] & 1) as f32;
    let y_offset = 1.0 / 3.0 * (face_projection_map[face_index as usize] >> 1) as f32;
    *x = x_offset + (face_x / expand_coef + 1.0) / 4.0;
    *y = y_offset + (face_y / expand_coef + 1.0) / 6.0;
}

/// `get_projected_map()`.
fn get_projected_map(phi: f32, theta: f32, p: &SampleParams, m: &mut BilinearMap) {
    let (mut x, mut y) = (0.0f32, 0.0f32);
    match p.projection {
        SSIM360_PROJECTION_CUBEMAP23 => get_rotated_cubemap_map(phi, theta, p.expand_coef, &mut x, &mut y),
        SSIM360_PROJECTION_CUBEMAP32 => get_cubemap32_map(phi, theta, &mut x, &mut y),
        SSIM360_PROJECTION_BARREL => get_barrel_map(phi, theta, &mut x, &mut y),
        SSIM360_PROJECTION_BARREL_SPLIT => {
            get_barrel_split_map(phi, theta, p.expand_coef, &mut x, &mut y)
        }
        _ => get_equirect_map(phi, theta, &mut x, &mut y),
    }
    compute_bilinear_map(p, m, x, y);
}

/// `tape_supports_projection()`.
fn tape_supports_projection(projection: i32) -> bool {
    matches!(
        projection,
        SSIM360_PROJECTION_CUBEMAP23
            | SSIM360_PROJECTION_CUBEMAP32
            | SSIM360_PROJECTION_BARREL
            | SSIM360_PROJECTION_BARREL_SPLIT
            | SSIM360_PROJECTION_EQUIRECT
    )
}

/// `get_tape_angular_resolution()`.
fn get_tape_angular_resolution(
    projection: i32,
    expand_coef: f32,
    image_width: i32,
    image_height: i32,
) -> f32 {
    let pi = std::f32::consts::PI;
    match projection {
        SSIM360_PROJECTION_CUBEMAP23 => {
            expand_coef / (std::f32::consts::SQRT_2 * image_width as f32 / 4.0)
        }
        SSIM360_PROJECTION_CUBEMAP32 => SSIM360_DEFAULT_EXPANSION_COEF / (image_width as f32 / 6.0),
        SSIM360_PROJECTION_BARREL => (SSIM360_BARREL_THETA_RANGE / (0.8 * image_width as f32))
            .max(SSIM360_BARREL_PHI_RANGE / image_height as f32),
        SSIM360_PROJECTION_BARREL_SPLIT => ((expand_coef * pi) / (2.0 / 3.0 * image_width as f32))
            .max(expand_coef * std::f32::consts::FRAC_PI_2 / (image_height as f32 / 2.0)),
        _ => (2.0 * pi / image_width as f32).max(pi / image_height as f32),
    }
}

/// `get_bilinear_sample()` (8-bit path).
fn get_bilinear_sample(data: &[u8], m: &BilinearMap, max_value: i32) -> i32 {
    let fixed_point_half = 1 << (SSIM360_FIXED_POINT_PRECISION - 1);
    let (tl, tr, bl, br) = (
        i32::from(data[m.tli as usize]),
        i32::from(data[m.tri as usize]),
        i32::from(data[m.bli as usize]),
        i32::from(data[m.bri as usize]),
    );
    let v = m.tlf * tl + m.trf * tr + m.blf * bl + m.brf * br;
    ((v + fixed_point_half) >> SSIM360_FIXED_POINT_PRECISION) & max_value
}

/// `ssim360_4x4x2_tape()`.
fn ssim360_4x4x2_tape(
    main: &[u8],
    main_maps: &[BilinearMap],
    ref_: &[u8],
    ref_maps: &[BilinearMap],
    offset_y: usize,
    max_value: i32,
    sums: &mut [[i32; 4]],
) {
    let mut offset_x = 0usize;
    for z in 0..2 {
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        let mut ss = 0i32;
        let mut s12 = 0i32;
        for y in offset_y..offset_y + 4 {
            let y_stride = y << 3;
            for x in offset_x..offset_x + 4 {
                let map_index = x + y_stride;
                let a = get_bilinear_sample(main, &main_maps[map_index], max_value);
                let b = get_bilinear_sample(ref_, &ref_maps[map_index], max_value);
                s1 += a;
                s2 += b;
                ss += a * a;
                ss += b * b;
                s12 += a * b;
            }
        }
        sums[z][0] = s1;
        sums[z][1] = s2;
        sums[z][2] = ss;
        sums[z][3] = s12;
        offset_x += 4;
    }
}

/// `ssim360_tape()`.
fn ssim360_tape(
    main: &[u8],
    main_maps: &[BilinearMap],
    ref_: &[u8],
    ref_maps: &[BilinearMap],
    tape_length: usize,
    max_value: i32,
    ssim360_hist: &mut [f64],
    ssim360_hist_net: &mut f64,
    angular_resolution: f32,
    heatmaps: &[Map2D],
    heat_idx: usize,
) -> f64 {
    let horizontal_block_count = 2usize;
    let vertical_block_count = tape_length >> 2;
    let mut z = 0usize;
    let mut sum0 = vec![[0i32; 4]; horizontal_block_count + 3];
    let mut sum1 = vec![[0i32; 4]; horizontal_block_count + 3];
    let mut ssim360 = 0.0f64;
    let mut sum_weight = 0.0f64;
    for y in 1..vertical_block_count {
        while z <= y {
            std::mem::swap(&mut sum0, &mut sum1);
            ssim360_4x4x2_tape(main, main_maps, ref_, ref_maps, z * 4, max_value, &mut sum0);
            z += 1;
        }
        let fs1 = sum0[0][0] + sum0[1][0] + sum1[0][0] + sum1[1][0];
        let fs2 = sum0[0][1] + sum0[1][1] + sum1[0][1] + sum1[1][1];
        let fss = sum0[0][2] + sum0[1][2] + sum1[0][2] + sum1[1][2];
        let fs12 = sum0[0][3] + sum0[1][3] + sum1[0][3] + sum1[1][3];
        let sample_ssim360: f64 = {
            let ssim_c1 = (0.01f64 * 0.01 * 255.0 * 255.0 * 64.0 + 0.5) as i32;
            let ssim_c2 = (0.03f64 * 0.03 * 255.0 * 255.0 * 64.0 * 63.0 + 0.5) as i32;
            let vars = fss
                .wrapping_mul(64)
                .wrapping_sub(fs1.wrapping_mul(fs1))
                .wrapping_sub(fs2.wrapping_mul(fs2));
            let covar = fs12.wrapping_mul(64).wrapping_sub(fs1.wrapping_mul(fs2));
            f64::from(2i32.wrapping_mul(fs1).wrapping_mul(fs2).wrapping_add(ssim_c1))
                * f64::from(2i32.wrapping_mul(covar).wrapping_add(ssim_c2))
                / (f64::from(
                    fs1.wrapping_mul(fs1)
                        .wrapping_add(fs2.wrapping_mul(fs2))
                        .wrapping_add(ssim_c1),
                ) * f64::from(vars.wrapping_add(ssim_c2)))
        };
        let mut hist_index = (sample_ssim360 * (SSIM360_HIST_SIZE as f64 - 0.5)) as i32;
        hist_index = hist_index.clamp(0, SSIM360_HIST_SIZE as i32 - 1);
        let norm_tape_pos =
            (y as f32 - 0.5) / (vertical_block_count as f32 - 1.0) - 0.5;
        let weight = get_heat(heatmaps, heat_idx, angular_resolution, norm_tape_pos);
        ssim360_hist[hist_index as usize] += f64::from(weight);
        *ssim360_hist_net += f64::from(weight);
        ssim360 += sample_ssim360 * f64::from(weight);
        sum_weight += f64::from(weight);
    }
    ssim360 / sum_weight
}

/// `vf_ssim360.c`: calculate the SSIM between two 360 video streams.
pub struct Ssim360Filter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub opts: Ssim360Opts,
    nb_components: i32,
    comps: [char; 4],
    coefs: [f64; 4],
    max: i32,
    is_rgb: bool,
    rgba_map: [u8; 4],
    ref_planewidth: [i32; 4],
    ref_planeheight: [i32; 4],
    main_planewidth: [i32; 4],
    main_planeheight: [i32; 4],
    ref_projection: i32,
    main_projection: i32,
    ref_stereo: i32,
    main_stereo: i32,
    use_tape: i32,
    tape_length: [i32; 4],
    ref_tape_map: [[Option<Vec<BilinearMap>>; 2]; 4],
    main_tape_map: [[Option<Vec<BilinearMap>>; 2]; 4],
    angular_resolution: [[f32; 2]; 4],
    density: Option<Map2D>,
    heatmaps: Vec<Map2D>,
    ssim360: [f64; 4],
    ssim360_total: f64,
    nb_ssim_frames: u64,
    nb_net_frames: u64,
    ssim360_hist: [Option<Vec<f64>>; 4],
    ssim360_hist_net: [f64; 4],
    ssim360_percentile_sum: Vec<[f64; 256]>,
    stats_lines: Vec<String>,
    depth: i32,
}

fn fill_rgba_map(d: &rustmpeg_util::PixDesc) -> Option<[u8; 4]> {
    let mut map = [0u8; 4];
    let flags = d.flags;
    let bitstream = rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_BITSTREAM as u64;
    let hwaccel = rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_HWACCEL as u64;
    let bayer = rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_BAYER as u64;
    let xyz = rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_XYZ as u64;
    // AV_PIX_FMT_FLAG_PAL (libavutil/pixdesc.h) has no constant in the util port.
    let pal = 1u64 << 1;
    if flags & (bitstream | hwaccel | bayer | xyz | pal) != 0 {
        return None;
    }
    let planar = flags & rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_PLANAR as u64 != 0;
    let alpha = flags & rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_ALPHA as u64 != 0;
    if flags & rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_RGB as u64 == 0 {
        // ff_fill_rgba_map() rejects non-RGB formats before fill_map().
        return None;
    }
    if planar {
        if d.nb_components != plane_count(d) as i32 {
            return None;
        }
        map[0] = d.comp[0].plane as u8;
        map[1] = d.comp[1].plane as u8;
        map[2] = d.comp[2].plane as u8;
        map[3] = if alpha { d.comp[3].plane as u8 } else { 3 };
    } else {
        let mut had0 = false;
        let mut depthb = 0u32;
        for i in 0..d.nb_components as usize {
            let db = ((d.comp[i].depth + 7) / 8) as u32;
            let pos = d.comp[i].offset as u32 / db;
            if depthb != 0 && depthb != db {
                return None;
            }
            if d.comp[i].offset as u32 % db != 0 {
                return None;
            }
            had0 |= pos == 0;
            map[i] = pos as u8;
            depthb = db;
        }
        if !had0 {
            return None;
        }
    }
    Some(map)
}

impl Ssim360Filter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut o = ssim360_default_opts();
        walk_opts(
            args,
            &[
                "stats_file",
                "compute_chroma",
                "frame_skip_ratio",
                "ref_projection",
                "main_projection",
                "ref_stereo",
                "main_stereo",
                "ref_pad",
                "main_pad",
                "use_tape",
                "heatmap_str",
                "default_heatmap_width",
                "default_heatmap_height",
            ],
            |k, v| {
                match k {
                    "stats_file" | "f" => o.stats_file_str = Some(strip_quotes(v)),
                    "compute_chroma" => o.compute_chroma = parse_int_opt(v, 0.0, 1.0, 1.0)?,
                    "frame_skip_ratio" => {
                        o.frame_skip_ratio = parse_int_opt(v, 0.0, 1000000.0, 0.0)?
                    }
                    "ref_projection" => {
                        o.ref_projection = parse_int_unit(
                            v,
                            0.0,
                            f64::from(SSIM360_PROJECTION_N - 1),
                            f64::from(SSIM360_PROJECTION_EQUIRECT),
                            &[
                                ("e", 4.0),
                                ("equirect", 4.0),
                                ("c3x2", 0.0),
                                ("c2x3", 1.0),
                                ("barrel", 2.0),
                                ("barrelsplit", 3.0),
                            ],
                        )?
                    }
                    "main_projection" => {
                        o.main_projection = parse_int_unit(
                            v,
                            0.0,
                            f64::from(SSIM360_PROJECTION_N),
                            f64::from(SSIM360_PROJECTION_N),
                            &[
                                ("e", 4.0),
                                ("equirect", 4.0),
                                ("c3x2", 0.0),
                                ("c2x3", 1.0),
                                ("barrel", 2.0),
                                ("barrelsplit", 3.0),
                            ],
                        )?
                    }
                    "ref_stereo" => {
                        o.ref_stereo_format = parse_int_unit(
                            v,
                            0.0,
                            f64::from(SSIM360_STEREO_N - 1),
                            f64::from(SSIM360_STEREO_MONO),
                            &[("mono", 2.0), ("tb", 0.0), ("lr", 1.0)],
                        )?
                    }
                    "main_stereo" => {
                        o.main_stereo_format = parse_int_unit(
                            v,
                            0.0,
                            f64::from(SSIM360_STEREO_N),
                            f64::from(SSIM360_STEREO_N),
                            &[("mono", 2.0), ("tb", 0.0), ("lr", 1.0)],
                        )?
                    }
                    "ref_pad" => o.ref_pad = parse_float_opt(v, 0.0, 10.0, 0.0)?,
                    "main_pad" => o.main_pad = parse_float_opt(v, 0.0, 10.0, 0.0)?,
                    "use_tape" => o.use_tape = parse_int_opt(v, 0.0, 1.0, 0.0)?,
                    "heatmap_str" => o.heatmap_str = Some(strip_quotes(v)),
                    "default_heatmap_width" => {
                        o.default_heatmap_w = parse_int_opt(v, 1.0, 4096.0, 32.0)?
                    }
                    "default_heatmap_height" => {
                        o.default_heatmap_h = parse_int_opt(v, 1.0, 4096.0, 16.0)?
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        let fmts: Vec<i32> = SSIM360_FORMATS
            .iter()
            .filter_map(|n| av_pix_fmt_from_name(n))
            .collect();
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::with_formats("main", MEDIA_VIDEO, &fmts),
                FilterPad::with_formats("reference", MEDIA_VIDEO, &fmts),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            opts: o,
            nb_components: 0,
            comps: ['Y', 'U', 'V', 'A'],
            coefs: [0.0; 4],
            max: 255,
            is_rgb: false,
            rgba_map: [0, 1, 2, 3],
            ref_planewidth: [0; 4],
            ref_planeheight: [0; 4],
            main_planewidth: [0; 4],
            main_planeheight: [0; 4],
            ref_projection: 0,
            main_projection: 0,
            ref_stereo: 0,
            main_stereo: 0,
            use_tape: 0,
            tape_length: [0; 4],
            ref_tape_map: std::array::from_fn(|_| [None, None]),
            main_tape_map: std::array::from_fn(|_| [None, None]),
            angular_resolution: [[0.0; 2]; 4],
            density: None,
            heatmaps: Vec::new(),
            ssim360: [0.0; 4],
            ssim360_total: 0.0,
            nb_ssim_frames: 0,
            nb_net_frames: 0,
            ssim360_hist: std::array::from_fn(|_| None),
            ssim360_hist_net: [0.0; 4],
            ssim360_percentile_sum: vec![[0.0; 256]; 4],
            stats_lines: Vec::new(),
            depth: 8,
        });
        // init()
        if let Some(h) = s.opts.heatmap_str.clone() {
            if s.opts.use_tape != 0 {
                s.parse_heatmaps(&h)?;
            }
        }
        Ok(s)
    }

    /// `parse_heatmaps()` (heatmap data is passed inline, like upstream's
    /// `heatmap_str` option).
    fn parse_heatmaps(&mut self, data: &str) -> Result<(), i32> {
        // skip video id line
        let nl = data.find('\n').ok_or(EINVAL)?;
        let mut pos = nl + 1;
        let w = self.opts.default_heatmap_w as usize;
        let h = self.opts.default_heatmap_h as usize;
        while pos < data.len() {
            let line = rustmpeg_util::opt::av_get_token(data, &mut pos, "\n");
            let mut map = Map2D {
                w: w as i32,
                h: h as i32,
                value: vec![0.0; w * h],
            };
            let mut it = line.split(',');
            it.next(); // frame id
            let mut i = 0usize;
            for val in it {
                if i >= w * h {
                    return Err(EINVAL);
                }
                map.value[i] = val.trim().parse::<f64>().unwrap_or(0.0);
                i += 1;
            }
            self.heatmaps.push(map);
        }
        Ok(())
    }

    /// `config_input_ref()`.
    pub fn config_ref(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        self.nb_components = d.nb_components;
        self.ref_planeheight[0] = link.h;
        self.ref_planeheight[3] = link.h;
        self.ref_planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.ref_planeheight[2] = self.ref_planeheight[1];
        self.ref_planewidth[0] = link.w;
        self.ref_planewidth[3] = link.w;
        self.ref_planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.ref_planewidth[2] = self.ref_planewidth[1];
        match fill_rgba_map(&d) {
            Some(map) => {
                self.is_rgb = true;
                self.rgba_map = map;
            }
            None => self.is_rgb = false,
        }
        self.comps[0] = if self.is_rgb { 'R' } else { 'Y' };
        self.comps[1] = if self.is_rgb { 'G' } else { 'U' };
        self.comps[2] = if self.is_rgb { 'B' } else { 'V' };
        self.comps[3] = 'A';
        if !self.is_rgb && self.opts.compute_chroma == 0 {
            self.nb_components = 1;
        }
        self.depth = d.comp[0].depth;
        self.max = (1 << self.depth) - 1;
        let mut sum = 0i64;
        for i in 0..self.nb_components as usize {
            sum += i64::from(self.ref_planeheight[i]) * i64::from(self.ref_planewidth[i]);
        }
        for i in 0..self.nb_components as usize {
            self.coefs[i] = f64::from(self.ref_planeheight[i]) * f64::from(self.ref_planewidth[i])
                / sum as f64;
        }
        Ok(())
    }

    /// `config_input_main()`.
    pub fn config_main(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        self.main_planeheight[0] = link.h;
        self.main_planeheight[3] = link.h;
        self.main_planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.main_planeheight[2] = self.main_planeheight[1];
        self.main_planewidth[0] = link.w;
        self.main_planewidth[3] = link.w;
        self.main_planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.main_planewidth[2] = self.main_planewidth[1];
        Ok(())
    }

    /// `config_output()`.
    pub fn config_output(&mut self, main: &Link, ref_: &Link) -> Result<(), i32> {
        self.ref_projection = self.opts.ref_projection;
        self.main_projection = if self.opts.main_projection == SSIM360_PROJECTION_N {
            self.ref_projection
        } else {
            self.opts.main_projection
        };
        self.ref_stereo = self.opts.ref_stereo_format;
        self.main_stereo = if self.opts.main_stereo_format == SSIM360_STEREO_N {
            self.ref_stereo
        } else {
            self.opts.main_stereo_format
        };
        self.use_tape = self.opts.use_tape;
        if main.w != ref_.w
            || main.h != ref_.h
            || self.ref_projection != self.main_projection
            || self.ref_stereo != self.main_stereo
        {
            self.use_tape = 1;
        }
        if self.use_tape != 0
            && !(tape_supports_projection(self.main_projection)
                && tape_supports_projection(self.ref_projection))
        {
            return Err(EINVAL);
        }
        if self.use_tape != 0 {
            for i in 0..self.nb_components as usize {
                self.ssim360_hist[i] = Some(vec![0.0; SSIM360_HIST_SIZE]);
            }
        } else if self.density.is_none() {
            self.generate_density_map(ref_.w, ref_.h)?;
        }
        Ok(())
    }

    /// `generate_density_map()`.
    fn generate_density_map(&mut self, w: i32, h: i32) -> Result<(), i32> {
        let mut map = Map2D {
            w,
            h,
            value: vec![0.0; (w * h) as usize],
        };
        let (mut w, mut h) = (w, h);
        match self.ref_stereo {
            SSIM360_STEREO_TB => h >>= 1,
            SSIM360_STEREO_LR => w >>= 1,
            _ => {}
        }
        match self.ref_projection {
            SSIM360_PROJECTION_EQUIRECT => {
                for i in 0..h {
                    let d = (((0.5 + f64::from(i)) / f64::from(h) - 0.5) * std::f64::consts::PI).cos();
                    for j in 0..w {
                        map.value[(i * w + j) as usize] = d;
                    }
                }
            }
            SSIM360_PROJECTION_CUBEMAP32 => {
                for i in 0..h / 4 {
                    for j in 0..w / 6 {
                        let mut r_square = f64::from(0.5 + i as f32) / f64::from(h / 2)
                            * f64::from(0.5 + i as f32)
                            / f64::from(h / 2)
                            + f64::from(0.5 + j as f32) / f64::from(w / 3)
                                * f64::from(0.5 + j as f32)
                                / f64::from(w / 3);
                        r_square /= f64::from(SSIM360_DEFAULT_EXPANSION_COEF)
                            * f64::from(SSIM360_DEFAULT_EXPANSION_COEF);
                        let cos_square = 0.25 / (r_square + 0.25);
                        let d = cos_square.powf(1.5);
                        let mut faces = [(0i32, 0i32); 6];
                        for face in 0..6 {
                            let (oh, ow) = match face {
                                0 => (h / 4, w / 6),
                                1 => (h / 4, w / 6 + w / 3),
                                2 => (h / 4, w / 6 + 2 * w / 3),
                                3 => (h / 4 + h / 2, w / 6),
                                4 => (h / 4 + h / 2, w / 6 + w / 3),
                                _ => (h / 4 + h / 2, w / 6 + 2 * w / 3),
                            };
                            faces[face] = (oh, ow);
                        }
                        for &(oh, ow) in faces.iter() {
                            map.value[((oh - 1 - i) * w + ow - 1 - j) as usize] = d;
                            map.value[((oh - 1 - i) * w + ow + j) as usize] = d;
                            map.value[((oh + i) * w + ow - 1 - j) as usize] = d;
                            map.value[((oh + i) * w + ow + j) as usize] = d;
                        }
                    }
                }
            }
            SSIM360_PROJECTION_CUBEMAP23 => {
                for i in 0..h / 6 {
                    for j in 0..w / 4 {
                        let mut r_square = f64::from(0.5 + i as f32) / f64::from(h / 3)
                            * f64::from(0.5 + i as f32)
                            / f64::from(h / 3)
                            + f64::from(0.5 + j as f32) / f64::from(w / 2)
                                * f64::from(0.5 + j as f32)
                                / f64::from(w / 2);
                        r_square /= f64::from(1.0 + self.opts.ref_pad) * f64::from(1.0 + self.opts.ref_pad);
                        let cos_square = 0.25 / (r_square + 0.25);
                        let d = cos_square.powf(1.5);
                        let mut faces = [(0i32, 0i32); 6];
                        for face in 0..6 {
                            let (ow, oh) = match face {
                                0 => (w / 4, h / 6),
                                1 => (w / 4, h / 6 + h / 3),
                                2 => (w / 4, h / 6 + 2 * h / 3),
                                3 => (w / 4 + w / 2, h / 6),
                                4 => (w / 4 + w / 2, h / 6 + h / 3),
                                _ => (w / 4 + w / 2, h / 6 + 2 * h / 3),
                            };
                            faces[face] = (oh, ow);
                        }
                        for &(oh, ow) in faces.iter() {
                            map.value[((oh - 1 - i) * w + ow - 1 - j) as usize] = d;
                            map.value[((oh - 1 - i) * w + ow + j) as usize] = d;
                            map.value[((oh + i) * w + ow - 1 - j) as usize] = d;
                            map.value[((oh + i) * w + ow + j) as usize] = d;
                        }
                    }
                }
            }
            SSIM360_PROJECTION_BARREL => {
                for i in 0..h {
                    let d = (((0.5 + f64::from(i)) / f64::from(h) - 0.5)
                        * f64::from(SSIM360_DEFAULT_EXPANSION_COEF)
                        * std::f64::consts::FRAC_PI_2)
                        .cos();
                    for j in 0..w * 4 / 5 {
                        map.value[(i * w + j) as usize] = d * d * d;
                    }
                }
                for i in 0..h {
                    for j in w * 4 / 5..w {
                        let dx = f64::from(SSIM360_DEFAULT_EXPANSION_COEF)
                            * (0.5 + f64::from(j) - f64::from(w) * 0.90)
                            / (f64::from(w) * 0.10);
                        let dx_squared = dx * dx;
                        let top_dy = f64::from(SSIM360_DEFAULT_EXPANSION_COEF)
                            * (0.5 + f64::from(i) - f64::from(h) * 0.25)
                            / (f64::from(h) * 0.25);
                        let top_dy_squared = top_dy * top_dy;
                        let bottom_dy = f64::from(SSIM360_DEFAULT_EXPANSION_COEF)
                            * (0.5 + f64::from(i) - f64::from(h) * 0.75)
                            / (f64::from(h) * 0.25);
                        let bottom_dy_squared = bottom_dy * bottom_dy;
                        let r_square = if i < h / 2 { top_dy_squared } else { bottom_dy_squared }
                            + dx_squared;
                        if r_square > 1.0 {
                            continue;
                        }
                        let cos_square = 1.0 / (r_square + 1.0);
                        let d = cos_square.powf(1.5);
                        map.value[(i * w + j) as usize] = d;
                    }
                }
            }
            _ => {
                for i in 0..h {
                    for j in 0..w {
                        map.value[(i * w + j) as usize] = 0.0;
                    }
                }
            }
        }
        match self.ref_stereo {
            SSIM360_STEREO_TB => {
                for i in 0..h {
                    for j in 0..w {
                        map.value[((i + h) * w + j) as usize] = map.value[(i * w + j) as usize];
                    }
                }
            }
            SSIM360_STEREO_LR => {
                for i in 0..h {
                    for j in 0..w {
                        map.value[(i * w + j + w) as usize] = map.value[(i * w + j) as usize];
                    }
                }
            }
            _ => {}
        }
        self.density = Some(map);
        Ok(())
    }
}

impl Ssim360Filter {
    /// `generate_tape_maps()`.
    fn generate_tape_maps(&mut self, main: &AVFrame, ref_: &AVFrame) -> Result<(), i32> {
        let are_both_stereo = (self.main_stereo != SSIM360_STEREO_MONO)
            && (self.ref_stereo != SSIM360_STEREO_MONO);
        let min_eye_count = 1 + usize::from(are_both_stereo);
        for i in 0..self.nb_components as usize {
            let ref_width = self.ref_planewidth[i];
            let ref_height = self.ref_planeheight[i];
            let main_width = self.main_planewidth[i];
            let main_height = self.main_planeheight[i];
            let is_ref_lr = self.ref_stereo == SSIM360_STEREO_LR;
            let is_ref_tb = self.ref_stereo == SSIM360_STEREO_TB;
            let is_main_lr = self.main_stereo == SSIM360_STEREO_LR;
            let is_main_tb = self.main_stereo == SSIM360_STEREO_TB;
            let ref_image_width = if is_ref_lr { ref_width >> 1 } else { ref_width };
            let ref_image_height = if is_ref_tb { ref_height >> 1 } else { ref_height };
            let main_image_width = if is_main_lr { main_width >> 1 } else { main_width };
            let main_image_height = if is_main_tb { main_height >> 1 } else { main_height };
            for eye in 0..min_eye_count {
                let ref_sample_params = SampleParams {
                    sample_stride: ref_.linesize[i],
                    x_image_range: ref_image_width - 1,
                    y_image_range: ref_image_height - 1,
                    x_image_offset: i32::from(is_ref_lr) * eye as i32 * ref_image_width,
                    y_image_offset: i32::from(is_ref_tb) * eye as i32 * ref_image_height,
                    projection: self.ref_projection,
                    expand_coef: 1.0 + self.opts.ref_pad,
                };
                let main_sample_params = SampleParams {
                    sample_stride: main.linesize[i],
                    x_image_range: main_image_width - 1,
                    y_image_range: main_image_height - 1,
                    x_image_offset: i32::from(is_main_lr) * eye as i32 * main_image_width,
                    y_image_offset: i32::from(is_main_tb) * eye as i32 * main_image_height,
                    projection: self.main_projection,
                    expand_coef: 1.0 + self.opts.main_pad,
                };
                self.generate_eye_tape_map(i, eye, &ref_sample_params, &main_sample_params)?;
            }
        }
        Ok(())
    }

    /// `generate_eye_tape_map()`.
    fn generate_eye_tape_map(
        &mut self,
        plane: usize,
        eye: usize,
        ref_sample_params: &SampleParams,
        main_sample_params: &SampleParams,
    ) -> Result<(), i32> {
        let ref_image_width = ref_sample_params.x_image_range + 1;
        let ref_image_height = ref_sample_params.y_image_range + 1;
        let angular_resolution = get_tape_angular_resolution(
            self.ref_projection,
            1.0 + self.opts.ref_pad,
            ref_image_width,
            ref_image_height,
        );
        let conversion_factor = std::f32::consts::FRAC_PI_2 / (angular_resolution * angular_resolution);
        let start_phi = -std::f32::consts::FRAC_PI_2 + 4.0 * angular_resolution;
        let start_x = conversion_factor * start_phi.sin();
        let end_phi = std::f32::consts::FRAC_PI_2 - 3.0 * angular_resolution;
        let end_x = conversion_factor * end_phi.sin();
        let x_range = end_x - start_x;
        // ROUNDED_DIV(x_range, 4)
        let tape_length_f = (x_range + 4.0 / 2.0) / 4.0;
        if !(tape_length_f > 0.0) || tape_length_f > i32::MAX as f32 / 4.0 {
            return Err(EINVAL);
        }
        let tape_length = ((tape_length_f as i32) << 2) as usize;
        self.tape_length[plane] = tape_length as i32;
        let mut ref_map = vec![BilinearMap::default(); tape_length * 8];
        let mut main_map = vec![BilinearMap::default(); tape_length * 8];
        self.angular_resolution[plane][eye] = angular_resolution;
        for y_index in 0..tape_length {
            let y_stride = y_index << 3;
            let x = start_x + x_range * (y_index as f32 / (tape_length - 1) as f32);
            let mid_phi = (x / conversion_factor).asin();
            let mut theta = mid_phi * std::f32::consts::FRAC_PI_2 / angular_resolution;
            theta = get_radius_between_negative_and_positive_pi(theta);
            for x_index in 0..8 {
                let phi = mid_phi + angular_resolution * (3.0 - x_index as f32);
                let tape_index = y_stride + x_index;
                get_projected_map(phi, theta, ref_sample_params, &mut ref_map[tape_index]);
                get_projected_map(phi, theta, main_sample_params, &mut main_map[tape_index]);
            }
        }
        self.ref_tape_map[plane][eye] = Some(ref_map);
        self.main_tape_map[plane][eye] = Some(main_map);
        Ok(())
    }

    /// `do_ssim360()`: one paired frame. Returns the (unchanged) main frame
    /// with the same metadata dictionary entries upstream attaches.
    pub fn process(&mut self, main: &AVFrame, ref_: &AVFrame) -> Result<AVFrame, i32> {
        let need_frame_skip = self.nb_net_frames % (self.opts.frame_skip_ratio as u64 + 1);
        self.nb_net_frames += 1;
        let mut out = main.clone();
        if need_frame_skip != 0 {
            return Ok(out);
        }
        if self.use_tape != 0 && self.tape_length[0] == 0 {
            self.generate_tape_maps(main, ref_)?;
        }
        let mut c = [0.0f64; 4];
        let mut ssim360v = 0.0f64;
        let mut ssim360p50 = 0.0f64;
        for i in 0..self.nb_components as usize {
            if self.use_tape != 0 {
                let mut hist = self.ssim360_hist[i].take().unwrap_or_default();
                let mut net = self.ssim360_hist_net[i];
                c[i] = ssim360_tape(
                    &main.plane(i),
                    self.main_tape_map[i][0].as_ref().unwrap(),
                    &ref_.plane(i),
                    self.ref_tape_map[i][0].as_ref().unwrap(),
                    self.tape_length[i] as usize,
                    self.max,
                    &mut hist,
                    &mut net,
                    self.angular_resolution[i][0],
                    &self.heatmaps,
                    self.nb_ssim_frames as usize,
                );
                self.ssim360_hist[i] = Some(hist);
                self.ssim360_hist_net[i] = net;
                if let Some(eye1) = &self.ref_tape_map[i][1] {
                    let mut hist = self.ssim360_hist[i].take().unwrap_or_default();
                    let mut net = self.ssim360_hist_net[i];
                    c[i] += ssim360_tape(
                        &main.plane(i),
                        self.main_tape_map[i][1].as_ref().unwrap(),
                        &ref_.plane(i),
                        eye1,
                        self.tape_length[i] as usize,
                        self.max,
                        &mut hist,
                        &mut net,
                        self.angular_resolution[i][1],
                        &self.heatmaps,
                        self.nb_ssim_frames as usize,
                    );
                    self.ssim360_hist[i] = Some(hist);
                    self.ssim360_hist_net[i] = net;
                    c[i] /= 2.0;
                }
            } else {
                if self.depth > 8 {
                    return Err(ENOSYS);
                }
                let main_ls = main.linesize[i].max(0) as usize;
                let ref_ls = ref_.linesize[i].max(0) as usize;
                c[i] = ssim360_plane_8bit(
                    &main.plane(i),
                    main_ls,
                    &ref_.plane(i),
                    ref_ls,
                    self.ref_planewidth[i],
                    self.ref_planeheight[i],
                    self.density.as_ref(),
                );
            }
            self.ssim360[i] += c[i];
            ssim360v += self.coefs[i] * c[i];
        }
        self.nb_ssim_frames += 1;
        if !self.heatmaps.is_empty() {
            self.heatmaps.remove(0);
        }
        self.ssim360_total += ssim360v;
        if self.use_tape != 0 {
            let nc = self.nb_components as usize;
            let mut hist_indices = [SSIM360_HIST_SIZE as i32 - 1; 4];
            let mut hist_weight = [0.0f64; 4];
            for (pi, &percentile) in SSIM360_PERCENTILE_LIST.iter().enumerate() {
                for i in 0..nc {
                    let target_weight = ((1.0 - percentile) * self.ssim360_hist_net[i]).max(1.0);
                    while hist_indices[i] >= 0 && hist_weight[i] < target_weight {
                        let hi = hist_indices[i] as usize;
                        hist_weight[i] += self.ssim360_hist[i].as_ref().unwrap()[hi];
                        hist_indices[i] -= 1;
                    }
                    let ssim360p =
                        f64::from(hist_indices[i] + 1) / (SSIM360_HIST_SIZE as f64 - 1.0);
                    if percentile == 0.5 {
                        ssim360p50 += self.coefs[i] * ssim360p;
                    }
                    self.ssim360_percentile_sum[i][pi] += ssim360p;
                }
            }
            for i in 0..nc {
                if let Some(hist) = self.ssim360_hist[i].as_mut() {
                    hist.fill(0.0);
                }
                self.ssim360_hist_net[i] = 0.0;
            }
            let mut entries: Vec<(String, String)> = Vec::new();
            for i in 0..nc {
                let cidx = if self.is_rgb { self.rgba_map[i] as usize } else { i };
                entries.push((
                    format!("lavfi.ssim360.{}", self.comps[i]),
                    format!("{:.2}", c[cidx]),
                ));
            }
            entries.push(("lavfi.ssim360.All".to_string(), format!("{:.2}", ssim360p50)));
            entries.push((
                "lavfi.ssim360.dB".to_string(),
                format!("{:.2}", ssim360_db(ssim360p50, 1.0)),
            ));
            for (k, v) in entries {
                rustmpeg_util::opt::av_dict_set(&mut out.metadata, Some(k.as_str()), Some(v.as_str()), 0);
            }
            if self.opts.stats_file_str.is_some() {
                let mut line = format!("n:{} ", self.nb_ssim_frames);
                for i in 0..nc {
                    let cidx = if self.is_rgb { self.rgba_map[i] as usize } else { i };
                    line.push_str(&format!("{}:{} ", self.comps[i], fmt_f64_c(c[cidx])));
                }
                line.push_str(&format!(
                    "All:{} ({})",
                    fmt_f64_c(ssim360p50),
                    fmt_f64_c(ssim360_db(ssim360p50, 1.0))
                ));
                self.stats_lines.push(line);
            }
        }
        Ok(out)
    }

    /// Stats lines upstream writes to `stats_file` (one per frame).
    #[must_use]
    pub fn stats_lines(&self) -> &[String] {
        &self.stats_lines
    }

    /// The summary lines upstream prints in `uninit()` (`SSIM360 ...`,
    /// `SSIM360_pNN ...`).
    #[must_use]
    pub fn log_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if self.nb_ssim_frames == 0 {
            return lines;
        }
        let nb = self.nb_ssim_frames as f64;
        let mut buf = String::new();
        for i in 0..self.nb_components as usize {
            let c = if self.is_rgb { self.rgba_map[i] as usize } else { i };
            buf.push_str(&format!(
                " {}:{} ({})",
                self.comps[i],
                fmt_f64_c(self.ssim360[c] / nb),
                fmt_f64_c(ssim360_db(self.ssim360[c], nb))
            ));
        }
        lines.push(format!(
            "SSIM360{} All:{} ({})",
            buf,
            fmt_f64_c(self.ssim360_total / nb),
            fmt_f64_c(ssim360_db(self.ssim360_total, nb))
        ));
        if self.use_tape != 0 {
            for (pi, &percentile) in SSIM360_PERCENTILE_LIST.iter().enumerate() {
                let mut buf = String::new();
                for i in 0..self.nb_components as usize {
                    let c = if self.is_rgb { self.rgba_map[i] as usize } else { i };
                    let ssim360p = self.ssim360_percentile_sum[i][pi] / nb;
                    buf.push_str(&format!(
                        " {}:{} ({})",
                        self.comps[c],
                        fmt_f64_c(ssim360p),
                        fmt_f64_c(ssim360_db(ssim360p, 1.0))
                    ));
                }
                lines.push(format!("SSIM360_p{}{}", (percentile * 100.0) as i32, buf));
            }
        }
        lines
    }
}

impl FilterInstance for Ssim360Filter {
    fn name(&self) -> &str {
        "ssim360"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.process(&frame, &frame)
    }
}

// =====================================================================
// vf_v360.c (subset): equirectangular <-> flat projections
// =====================================================================

const V360_EQUIRECTANGULAR: i32 = 0;
const V360_CUBEMAP_3_2: i32 = 1;
const V360_CUBEMAP_6_1: i32 = 2;
const V360_EQUIANGULAR: i32 = 3;
const V360_FLAT: i32 = 4;
const V360_DUAL_FISHEYE: i32 = 5;
const V360_BARREL: i32 = 6;
const V360_CUBEMAP_1_6: i32 = 7;
const V360_STEREOGRAPHIC: i32 = 8;
const V360_MERCATOR: i32 = 9;
const V360_BALL: i32 = 10;
const V360_HAMMER: i32 = 11;
const V360_SINUSOIDAL: i32 = 12;
const V360_FISHEYE: i32 = 13;
const V360_PANNINI: i32 = 14;
const V360_CYLINDRICAL: i32 = 15;
const V360_PERSPECTIVE: i32 = 16;
const V360_TETRAHEDRON: i32 = 17;
const V360_BARREL_SPLIT: i32 = 18;
const V360_TSPYRAMID: i32 = 19;
const V360_HEQUIRECTANGULAR: i32 = 20;
const V360_EQUISOLID: i32 = 21;
const V360_ORTHOGRAPHIC: i32 = 22;
const V360_OCTAHEDRON: i32 = 23;
const V360_CYLINDRICALEA: i32 = 24;
const V360_NB_PROJECTIONS: i32 = 25;

const V360_NEAREST: i32 = 0;
const V360_BILINEAR: i32 = 1;
const V360_LAGRANGE9: i32 = 2;
const V360_BICUBIC: i32 = 3;
const V360_LANCZOS: i32 = 4;
const V360_SPLINE16: i32 = 5;
const V360_GAUSSIAN: i32 = 6;
const V360_MITCHELL: i32 = 7;

const V360_STEREO_2D: i32 = 0;
const V360_STEREO_SBS: i32 = 1;
const V360_STEREO_TB: i32 = 2;

#[allow(dead_code)]
const V360_RIGHT: i32 = 0;
#[allow(dead_code)]
const V360_LEFT: i32 = 1;
#[allow(dead_code)]
const V360_UP: i32 = 2;
#[allow(dead_code)]
const V360_DOWN: i32 = 3;
#[allow(dead_code)]
const V360_FRONT: i32 = 4;
#[allow(dead_code)]
const V360_BACK: i32 = 5;

const V360_YAW: i32 = 0;
const V360_PITCH: i32 = 1;
const V360_ROLL: i32 = 2;

/// `XYRemap`.
#[derive(Clone, Copy, Default)]
struct XyRemap {
    u: [[i16; 4]; 4],
    v: [[i16; 4]; 4],
    #[allow(dead_code)]
    ker: [[f32; 4]; 4],
}

/// AVOptions of `v360`.
#[derive(Clone)]
pub struct V360Opts {
    pub in_proj: i32,
    pub out_proj: i32,
    pub interp: i32,
    pub width: i32,
    pub height: i32,
    pub in_stereo: i32,
    pub out_stereo: i32,
    pub in_forder: String,
    pub out_forder: String,
    pub in_frot: String,
    pub out_frot: String,
    pub in_pad: f32,
    pub out_pad: f32,
    pub fin_pad: i32,
    pub fout_pad: i32,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub rorder: String,
    pub h_fov: f32,
    pub v_fov: f32,
    pub d_fov: f32,
    pub h_flip: i32,
    pub v_flip: i32,
    pub d_flip: i32,
    pub ih_flip: i32,
    pub iv_flip: i32,
    pub in_transpose: i32,
    pub out_transpose: i32,
    pub ih_fov: f32,
    pub iv_fov: f32,
    pub id_fov: f32,
    pub h_offset: f32,
    pub v_offset: f32,
    pub alpha: i32,
    pub reset_rot: i32,
}

impl Default for V360Opts {
    fn default() -> Self {
        Self {
            in_proj: V360_EQUIRECTANGULAR,
            out_proj: V360_CUBEMAP_3_2,
            interp: V360_BILINEAR,
            width: 0,
            height: 0,
            in_stereo: V360_STEREO_2D,
            out_stereo: V360_STEREO_2D,
            in_forder: "rludfb".to_string(),
            out_forder: "rludfb".to_string(),
            in_frot: "000000".to_string(),
            out_frot: "000000".to_string(),
            in_pad: 0.0,
            out_pad: 0.0,
            fin_pad: 0,
            fout_pad: 0,
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
            rorder: "ypr".to_string(),
            h_fov: 0.0,
            v_fov: 0.0,
            d_fov: 0.0,
            h_flip: 0,
            v_flip: 0,
            d_flip: 0,
            ih_flip: 0,
            iv_flip: 0,
            in_transpose: 0,
            out_transpose: 0,
            ih_fov: 0.0,
            iv_fov: 0.0,
            id_fov: 0.0,
            h_offset: 0.0,
            v_offset: 0.0,
            alpha: 0,
            reset_rot: 0,
        }
    }
}

const V360_PROJ_NAMES: &[(&str, f64)] = &[
    ("e", V360_EQUIRECTANGULAR as f64), ("equirect", V360_EQUIRECTANGULAR as f64),
    ("c3x2", V360_CUBEMAP_3_2 as f64), ("c6x1", V360_CUBEMAP_6_1 as f64),
    ("eac", V360_EQUIANGULAR as f64), ("dfisheye", V360_DUAL_FISHEYE as f64),
    ("flat", V360_FLAT as f64), ("rectilinear", V360_FLAT as f64), ("gnomonic", V360_FLAT as f64),
    ("barrel", V360_BARREL as f64), ("fb", V360_BARREL as f64),
    ("c1x6", V360_CUBEMAP_1_6 as f64), ("sg", V360_STEREOGRAPHIC as f64),
    ("mercator", V360_MERCATOR as f64), ("ball", V360_BALL as f64),
    ("hammer", V360_HAMMER as f64), ("sinusoidal", V360_SINUSOIDAL as f64),
    ("fisheye", V360_FISHEYE as f64), ("pannini", V360_PANNINI as f64),
    ("cylindrical", V360_CYLINDRICAL as f64), ("perspective", V360_PERSPECTIVE as f64),
    ("tetrahedron", V360_TETRAHEDRON as f64), ("barrelsplit", V360_BARREL_SPLIT as f64),
    ("tsp", V360_TSPYRAMID as f64), ("hequirect", V360_HEQUIRECTANGULAR as f64),
    ("he", V360_HEQUIRECTANGULAR as f64), ("equisolid", V360_EQUISOLID as f64),
    ("og", V360_ORTHOGRAPHIC as f64), ("octahedron", V360_OCTAHEDRON as f64),
    ("cylindricalea", V360_CYLINDRICALEA as f64),
];

const V360_INTERP_NAMES: &[(&str, f64)] = &[
    ("near", 0.0), ("nearest", 0.0), ("line", 1.0), ("linear", 1.0),
    ("lagrange9", 2.0), ("cube", 3.0), ("cubic", 3.0), ("lanc", 4.0),
    ("lanczos", 4.0), ("sp16", 5.0), ("spline16", 5.0), ("gauss", 6.0),
    ("gaussian", 6.0), ("mitchell", 7.0),
];

const V360_STEREO_NAMES: &[(&str, f64)] = &[("2d", 0.0), ("sbs", 1.0), ("tb", 2.0)];

/// Per-plane remap tables for the single (sequential) slice.
struct V360Remap {
    u: [Vec<i16>; 2],
    v: [Vec<i16>; 2],
    ker: [Vec<i16>; 2],
}

/// `vf_v360.c`: convert 360 projection of video (equirectangular and flat
/// projections are ported; other projections return ENOSYS).
pub struct V360Filter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub opts: V360Opts,
    // configured state
    in_proj: i32,
    out_proj: i32,
    interp: i32,
    in_stereo: i32,
    out_stereo: i32,
    in_pad: f32,
    out_pad: f32,
    fin_pad: i32,
    fout_pad: i32,
    h_fov: f32,
    v_fov: f32,
    ih_fov: f32,
    iv_fov: f32,
    flat_range: [f32; 2],
    iflat_range: [f32; 2],
    rot_quaternion: [[f32; 4]; 2],
    rotation_order: [i32; 3],
    output_mirror_modifier: [f32; 3],
    ih_flip: i32,
    iv_flip: i32,
    in_transpose: i32,
    out_transpose: i32,
    h_offset: f32,
    v_offset: f32,
    in_width: i32,
    in_height: i32,
    out_width: i32,
    out_height: i32,
    inplanewidth: [i32; 4],
    inplaneheight: [i32; 4],
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    pr_width: [i32; 4],
    pr_height: [i32; 4],
    in_offset_w: [i32; 4],
    in_offset_h: [i32; 4],
    out_offset_w: [i32; 4],
    out_offset_h: [i32; 4],
    uv_linesize: [i32; 4],
    nb_planes: usize,
    nb_allocated: usize,
    map: [usize; 4],
    elements: usize,
    remap: Option<V360Remap>,
    configured: bool,
}

fn v360_mod(a: i32, b: i32) -> i32 {
    let res = a % b;
    if res < 0 { res + b } else { res }
}

fn v360_scale(x: f32, s: f32) -> f32 {
    (0.5f32 * x + 0.5f32) * (s - 1.0f32)
}

fn v360_rescale(x: i32, s: f32) -> f32 {
    (2.0f32 * x as f32 + 1.0f32) / s - 1.0f32
}

fn v360_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

fn reflecty(y: i32, h: i32) -> i32 {
    let mut y = y;
    if y < 0 {
        y = -y;
    } else if y >= h {
        y = 2 * h - 1 - y;
    }
    v360_clip(y, 0, h - 1)
}

fn ereflectx(x: i32, y: i32, w: i32, h: i32) -> i32 {
    let mut x = x;
    if y < 0 || y >= h {
        x += w / 2;
    }
    v360_mod(x, w)
}

fn offset_vector(vec: &mut [f32; 3], h_offset: f32, v_offset: f32) {
    vec[0] += h_offset;
    vec[1] += v_offset;
}

fn normalize_vector(vec: &mut [f32; 3]) {
    let norm = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
    vec[0] /= norm;
    vec[1] /= norm;
    vec[2] /= norm;
}

fn multiply_quaternion(c: &mut [f32; 4], a: &[f32; 4], b: &[f32; 4]) {
    c[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    c[1] = a[1] * b[0] + a[0] * b[1] + a[2] * b[3] - a[3] * b[2];
    c[2] = a[2] * b[0] + a[0] * b[2] + a[3] * b[1] - a[1] * b[3];
    c[3] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
}

fn conjugate_quaternion(d: &mut [f32; 4], q: &[f32; 4]) {
    d[0] = q[0];
    d[1] = -q[1];
    d[2] = -q[2];
    d[3] = -q[3];
}

fn calculate_rotation(
    yaw: f32,
    pitch: f32,
    roll: f32,
    rot_quaternion: &mut [[f32; 4]; 2],
    rotation_order: &[i32; 3],
) {
    let yaw_rad = (f64::from(yaw) * std::f64::consts::PI / 180.0) as f32;
    let pitch_rad = (f64::from(pitch) * std::f64::consts::PI / 180.0) as f32;
    let roll_rad = (f64::from(roll) * std::f64::consts::PI / 180.0) as f32;
    let sin_yaw = (yaw_rad * 0.5).sin();
    let cos_yaw = (yaw_rad * 0.5).cos();
    let sin_pitch = (pitch_rad * 0.5).sin();
    let cos_pitch = (pitch_rad * 0.5).cos();
    let sin_roll = (roll_rad * 0.5).sin();
    let cos_roll = (roll_rad * 0.5).cos();
    let mut m = [[0f32; 4]; 3];
    m[0] = [cos_yaw, 0.0, sin_yaw, 0.0];
    m[1] = [cos_pitch, sin_pitch, 0.0, 0.0];
    m[2] = [cos_roll, 0.0, 0.0, sin_roll];
    let mut tmp = [[0f32; 4]; 2];
    multiply_quaternion(&mut tmp[0], &rot_quaternion[0], &m[rotation_order[0] as usize]);
    let t0 = tmp[0];
    multiply_quaternion(&mut tmp[1], &t0, &m[rotation_order[1] as usize]);
    let t1 = tmp[1];
    multiply_quaternion(&mut rot_quaternion[0], &t1, &m[rotation_order[2] as usize]);
    let q = rot_quaternion[0];
    conjugate_quaternion(&mut rot_quaternion[1], &q);
}

fn rotate(rot_quaternion: &[[f32; 4]; 2], vec: &mut [f32; 3]) {
    let qv = [0.0, vec[0], vec[1], vec[2]];
    let mut temp = [0f32; 4];
    let mut rqv = [0f32; 4];
    multiply_quaternion(&mut temp, &rot_quaternion[0], &qv);
    multiply_quaternion(&mut rqv, &temp, &rot_quaternion[1]);
    vec[0] = rqv[1];
    vec[1] = rqv[2];
    vec[2] = rqv[3];
}

fn set_mirror_modifier(h_flip: i32, v_flip: i32, d_flip: i32, modifier: &mut [f32; 3]) {
    modifier[0] = if h_flip != 0 { -1.0 } else { 1.0 };
    modifier[1] = if v_flip != 0 { -1.0 } else { 1.0 };
    modifier[2] = if d_flip != 0 { -1.0 } else { 1.0 };
}

fn mirror(modifier: &[f32; 3], vec: &mut [f32; 3]) {
    vec[0] *= modifier[0];
    vec[1] *= modifier[1];
    vec[2] *= modifier[2];
}

fn input_flip(u: &mut [[i16; 4]; 4], v: &mut [[i16; 4]; 4], w: i32, h: i32, hflip: i32, vflip: i32) {
    if hflip != 0 {
        for i in 0..4 {
            for j in 0..4 {
                u[i][j] = (w - 1 - i32::from(u[i][j])) as i16;
            }
        }
    }
    if vflip != 0 {
        for i in 0..4 {
            for j in 0..4 {
                v[i][j] = (h - 1 - i32::from(v[i][j])) as i16;
            }
        }
    }
}

impl V360Filter {
    fn equirect_out_prepare(&mut self) {
        self.flat_range[0] = (f64::from(self.h_fov) * std::f64::consts::PI / 360.0f64) as f32;
        self.flat_range[1] = (f64::from(self.v_fov) * std::f64::consts::PI / 360.0f64) as f32;
    }

    fn equirect_in_prepare(&mut self) {
        self.iflat_range[0] = (f64::from(self.ih_fov) * std::f64::consts::PI / 360.0f64) as f32;
        self.iflat_range[1] = (f64::from(self.iv_fov) * std::f64::consts::PI / 360.0f64) as f32;
    }

    fn flat_out_prepare(&mut self) {
        self.flat_range[0] = ((0.5f32 * self.h_fov * std::f64::consts::PI as f32 / 180.0f32) as f32).tan();
        self.flat_range[1] = ((0.5f32 * self.v_fov * std::f64::consts::PI as f32 / 180.0f32) as f32).tan();
    }

    fn flat_in_prepare(&mut self) {
        self.iflat_range[0] = ((0.5f32 * self.ih_fov * std::f64::consts::PI as f32 / 180.0f32) as f32).tan();
        self.iflat_range[1] = ((0.5f32 * self.iv_fov * std::f64::consts::PI as f32 / 180.0f32) as f32).tan();
    }

    /// Output-side transform (`equirect_to_xyz` / `flat_to_xyz`).
    fn out_transform(&self, i: i32, j: i32, width: i32, height: i32, vec: &mut [f32; 3]) -> i32 {
        match self.out_proj {
            V360_EQUIRECTANGULAR => {
                let phi = v360_rescale(i, width as f32) * self.flat_range[0];
                let theta = v360_rescale(j, height as f32) * self.flat_range[1];
                let (sin_phi, cos_phi) = (phi.sin(), phi.cos());
                let (sin_theta, cos_theta) = (theta.sin(), theta.cos());
                vec[0] = cos_theta * sin_phi;
                vec[1] = sin_theta;
                vec[2] = cos_theta * cos_phi;
                1
            }
            V360_FLAT => {
                let l_x = self.flat_range[0] * v360_rescale(i, width as f32);
                let l_y = self.flat_range[1] * v360_rescale(j, height as f32);
                vec[0] = l_x;
                vec[1] = l_y;
                vec[2] = 1.0;
                1
            }
            _ => 0,
        }
    }

    /// Input-side transform (`xyz_to_equirect` / `xyz_to_flat`).
    fn in_transform(
        &self,
        vec: &[f32; 3],
        width: i32,
        height: i32,
        us: &mut [[i16; 4]; 4],
        vs: &mut [[i16; 4]; 4],
        du: &mut f32,
        dv: &mut f32,
    ) -> i32 {
        match self.in_proj {
            V360_EQUIRECTANGULAR => {
                let phi = vec[0].atan2(vec[2]) / self.iflat_range[0];
                let theta = vec[1].asin() / self.iflat_range[1];
                let uf = v360_scale(phi, width as f32);
                let vf = v360_scale(theta, height as f32);
                let ui = uf.floor() as i32;
                let vi = vf.floor() as i32;
                *du = uf - ui as f32;
                *dv = vf - vi as f32;
                let visible = vi >= 0 && vi < height && ui >= 0 && ui < width;
                for i in 0..4 {
                    for j in 0..4 {
                        us[i][j] = ereflectx(ui + j as i32 - 1, vi + i as i32 - 1, width, height) as i16;
                        vs[i][j] = reflecty(vi + i as i32 - 1, height) as i16;
                    }
                }
                i32::from(visible)
            }
            V360_FLAT => {
                let theta = vec[2].acos();
                let r = theta.tan();
                let rr = if r.abs() < 1e6 {
                    r
                } else {
                    (width as f32).hypot(height as f32)
                };
                let zf = vec[2];
                let h = vec[0].hypot(vec[1]);
                let c = if h <= 1e-6 { 1.0 } else { rr / h };
                let mut uf = vec[0] * c / self.iflat_range[0];
                let mut vf = vec[1] * c / self.iflat_range[1];
                uf = if zf >= 0.0 { v360_scale(uf, width as f32) } else { 0.0 };
                vf = if zf >= 0.0 { v360_scale(vf, height as f32) } else { 0.0 };
                let ui = uf.floor() as i32;
                let vi = vf.floor() as i32;
                let visible = vi >= 0 && vi < height && ui >= 0 && ui < width && zf >= 0.0;
                *du = uf - ui as f32;
                *dv = vf - vi as f32;
                for i in 0..4 {
                    for j in 0..4 {
                        us[i][j] = if visible {
                            v360_clip(ui + j as i32 - 1, 0, width - 1) as i16
                        } else {
                            0
                        };
                        vs[i][j] = if visible {
                            v360_clip(vi + i as i32 - 1, 0, height - 1) as i16
                        } else {
                            0
                        };
                    }
                }
                i32::from(visible)
            }
            _ => 0,
        }
    }

    fn calculate_kernel(interp: i32, du: f32, dv: f32, rmap: &XyRemap, u: &mut [i16], v: &mut [i16], ker: &mut [i16]) {
        match interp {
            V360_NEAREST => {
                let i = lrintf(dv) + 1;
                let j = lrintf(du) + 1;
                u[0] = rmap.u[i as usize][j as usize];
                v[0] = rmap.v[i as usize][j as usize];
            }
            V360_BILINEAR => {
                for i in 0..2 {
                    for j in 0..2 {
                        u[i * 2 + j] = rmap.u[i + 1][j + 1];
                        v[i * 2 + j] = rmap.v[i + 1][j + 1];
                    }
                }
                ker[0] = lrintf((1.0 - du) * (1.0 - dv) * 16385.0) as i16;
                ker[1] = lrintf(du * (1.0 - dv) * 16385.0) as i16;
                ker[2] = lrintf((1.0 - du) * dv * 16385.0) as i16;
                ker[3] = lrintf(du * dv * 16385.0) as i16;
            }
            V360_LAGRANGE9 => {
                let mut duc = [0f32; 3];
                let mut dvc = [0f32; 3];
                lagrange_coeffs(du, &mut duc);
                lagrange_coeffs(dv, &mut dvc);
                for i in 0..3 {
                    for j in 0..3 {
                        u[i * 3 + j] = rmap.u[i + 1][j + 1];
                        v[i * 3 + j] = rmap.v[i + 1][j + 1];
                        ker[i * 3 + j] = lrintf(duc[j] * dvc[i] * 16385.0) as i16;
                    }
                }
            }
            V360_BICUBIC | V360_LANCZOS | V360_SPLINE16 | V360_GAUSSIAN | V360_MITCHELL => {
                let mut duc = [0f32; 4];
                let mut dvc = [0f32; 4];
                match interp {
                    V360_BICUBIC => {
                        cubic_coeffs(du, &mut duc);
                        cubic_coeffs(dv, &mut dvc);
                    }
                    V360_LANCZOS => {
                        lanczos_coeffs(du, &mut duc);
                        lanczos_coeffs(dv, &mut dvc);
                    }
                    V360_SPLINE16 => {
                        spline16_coeffs(du, &mut duc);
                        spline16_coeffs(dv, &mut dvc);
                    }
                    V360_GAUSSIAN => {
                        gaussian_coeffs(du, &mut duc);
                        gaussian_coeffs(dv, &mut dvc);
                    }
                    _ => {
                        cubic_bc_coeffs(du, &mut duc, 1.0 / 3.0, 1.0 / 3.0);
                        cubic_bc_coeffs(dv, &mut dvc, 1.0 / 3.0, 1.0 / 3.0);
                    }
                }
                for i in 0..4 {
                    for j in 0..4 {
                        u[i * 4 + j] = rmap.u[i][j];
                        v[i * 4 + j] = rmap.v[i][j];
                        ker[i * 4 + j] = lrintf(duc[j] * dvc[i] * 16385.0) as i16;
                    }
                }
            }
            _ => {}
        }
    }
}

fn lagrange_coeffs(t: f32, coeffs: &mut [f32; 3]) {
    coeffs[0] = (t - 1.0) * (t - 2.0) * 0.5;
    coeffs[1] = -t * (t - 2.0);
    coeffs[2] = t * (t - 1.0) * 0.5;
}

fn cubic_coeffs(t: f32, coeffs: &mut [f32; 4]) {
    let tt = t * t;
    let ttt = t * t * t;
    coeffs[0] = -t / 3.0 + tt / 2.0 - ttt / 6.0;
    coeffs[1] = 1.0 - t / 2.0 - tt + ttt / 2.0;
    coeffs[2] = t + tt / 2.0 - ttt / 2.0;
    coeffs[3] = -t / 6.0 + ttt / 6.0;
}

fn lanczos_coeffs(t: f32, coeffs: &mut [f32; 4]) {
    let mut sum = 0.0f32;
    for i in 0..4 {
        let x = (std::f64::consts::PI * f64::from(t - i as f32 + 1.0)) as f32;
        if x == 0.0 {
            coeffs[i] = 1.0;
        } else {
            coeffs[i] = x.sin() * (x / 2.0).sin() / (x * x / 2.0);
        }
        sum += coeffs[i];
    }
    for c in coeffs.iter_mut() {
        *c /= sum;
    }
}

fn spline16_coeffs(t: f32, coeffs: &mut [f32; 4]) {
    coeffs[0] = ((-1.0 / 3.0 * t + 0.8) * t - 7.0 / 15.0) * t;
    coeffs[1] = ((t - 9.0 / 5.0) * t - 0.2) * t + 1.0;
    coeffs[2] = ((6.0 / 5.0 - t) * t + 0.8) * t;
    coeffs[3] = ((1.0 / 3.0 * t - 0.2) * t - 2.0 / 15.0) * t;
}

fn gaussian_coeffs(t: f32, coeffs: &mut [f32; 4]) {
    let mut sum = 0.0f32;
    for i in 0..4 {
        let x = t - (i as f32 - 1.0);
        if x == 0.0 {
            coeffs[i] = 1.0;
        } else {
            coeffs[i] = (-2.0 * x * x).exp() * (-x * x / 2.0).exp();
        }
        sum += coeffs[i];
    }
    for c in coeffs.iter_mut() {
        *c /= sum;
    }
}

fn cubic_bc_coeffs(t: f32, coeffs: &mut [f32; 4], b: f32, c: f32) {
    let mut sum = 0.0f32;
    let p0 = (6.0 - 2.0 * b) / 6.0;
    let p2 = (-18.0 + 12.0 * b + 6.0 * c) / 6.0;
    let p3 = (12.0 - 9.0 * b - 6.0 * c) / 6.0;
    let q0 = (8.0 * b + 24.0 * c) / 6.0;
    let q1 = (-12.0 * b - 48.0 * c) / 6.0;
    let q2 = (6.0 * b + 30.0 * c) / 6.0;
    let q3 = (-b - 6.0 * c) / 6.0;
    for i in 0..4 {
        let x = (t - i as f32 + 1.0).abs();
        if x < 1.0 {
            coeffs[i] = (p0 + x * x * (p2 + x * p3)) * (p0 + x * x * (p2 + x * p3 / 2.0) / 4.0);
        } else if x < 2.0 {
            coeffs[i] = (q0 + x * (q1 + x * (q2 + x * q3)))
                * (q0 + x * (q1 + x * (q2 + x / 2.0 * q3) / 2.0) / 2.0);
        } else {
            coeffs[i] = 0.0;
        }
        sum += coeffs[i];
    }
    for c in coeffs.iter_mut() {
        *c /= sum;
    }
}

/// `pix_fmts[]` of `v360` (non-alpha list), as upstream names in order.
pub const V360_FORMATS: &[&str] = &[
    "yuva444p", "yuva444p9le", "yuva444p10le", "yuva444p12le", "yuva444p16le",
    "yuva422p", "yuva422p9le", "yuva422p10le", "yuva422p12le", "yuva422p16le",
    "yuva420p", "yuva420p9le", "yuva420p10le", "yuva420p16le",
    "yuvj444p", "yuvj440p", "yuvj422p", "yuvj420p", "yuvj411p",
    "yuv444p", "yuv444p9le", "yuv444p10le", "yuv444p12le", "yuv444p14le", "yuv444p16le",
    "yuv440p", "yuv440p10le", "yuv440p12le",
    "yuv422p", "yuv422p9le", "yuv422p10le", "yuv422p12le", "yuv422p14le", "yuv422p16le",
    "yuv420p", "yuv420p9le", "yuv420p10le", "yuv420p12le", "yuv420p14le", "yuv420p16le",
    "yuv411p", "yuv410p",
    "gbrp", "gbrp9le", "gbrp10le", "gbrp12le", "gbrp14le", "gbrp16le",
    "gbrap", "gbrap10le", "gbrap12le", "gbrap16le",
    "gray8", "gray9le", "gray10le", "gray12le", "gray14le", "gray16le",
];

impl V360Filter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut o = V360Opts::default();
        walk_opts(
            args,
            &[
                "input", "output", "interp", "w", "h", "in_stereo", "out_stereo",
                "in_forder", "out_forder", "in_frot", "out_frot", "in_pad", "out_pad",
                "fin_pad", "fout_pad", "yaw", "pitch", "roll", "rorder", "h_fov", "v_fov",
                "d_fov", "h_flip", "v_flip", "d_flip", "ih_flip", "iv_flip", "in_trans",
                "out_trans", "ih_fov", "iv_fov", "id_fov", "h_offset", "v_offset",
                "alpha_mask", "reset_rot",
            ],
            |k, v| {
                match k {
                    "input" => {
                        o.in_proj = parse_int_unit(v, 0.0, f64::from(V360_NB_PROJECTIONS - 1), 0.0, V360_PROJ_NAMES)?
                    }
                    "output" => {
                        o.out_proj = parse_int_unit(v, 0.0, f64::from(V360_NB_PROJECTIONS - 1), 1.0, V360_PROJ_NAMES)?
                    }
                    "interp" => {
                        o.interp = parse_int_unit(v, 0.0, 7.0, 1.0, V360_INTERP_NAMES)?
                    }
                    "w" => o.width = parse_int_opt(v, 0.0, f64::from(i16::MAX), 0.0)?,
                    "h" => o.height = parse_int_opt(v, 0.0, f64::from(i16::MAX), 0.0)?,
                    "in_stereo" => o.in_stereo = parse_int_unit(v, 0.0, 2.0, 0.0, V360_STEREO_NAMES)?,
                    "out_stereo" => o.out_stereo = parse_int_unit(v, 0.0, 2.0, 0.0, V360_STEREO_NAMES)?,
                    "in_forder" => o.in_forder = strip_quotes(v),
                    "out_forder" => o.out_forder = strip_quotes(v),
                    "in_frot" => o.in_frot = strip_quotes(v),
                    "out_frot" => o.out_frot = strip_quotes(v),
                    "in_pad" => o.in_pad = parse_float_opt(v, 0.0, 0.1, 0.0)?,
                    "out_pad" => o.out_pad = parse_float_opt(v, 0.0, 0.1, 0.0)?,
                    "fin_pad" => o.fin_pad = parse_int_opt(v, 0.0, 100.0, 0.0)?,
                    "fout_pad" => o.fout_pad = parse_int_opt(v, 0.0, 100.0, 0.0)?,
                    "yaw" => o.yaw = parse_float_opt(v, -180.0, 180.0, 0.0)?,
                    "pitch" => o.pitch = parse_float_opt(v, -180.0, 180.0, 0.0)?,
                    "roll" => o.roll = parse_float_opt(v, -180.0, 180.0, 0.0)?,
                    "rorder" => o.rorder = strip_quotes(v),
                    "h_fov" => o.h_fov = parse_float_opt(v, 0.0, 360.0, 0.0)?,
                    "v_fov" => o.v_fov = parse_float_opt(v, 0.0, 360.0, 0.0)?,
                    "d_fov" => o.d_fov = parse_float_opt(v, 0.0, 360.0, 0.0)?,
                    "h_flip" => o.h_flip = parse_int_opt(v, 0.0, 1.0, 0.0)?,
                    "v_flip" => o.v_flip = parse_int_opt(v, 0.0, 1.0, 0.0)?,
                    "d_flip" => o.d_flip = parse_int_opt(v, 0.0, 1.0, 0.0)?,
                    "ih_flip" => o.ih_flip = parse_int_opt(v, 0.0, 1.0, 0.0)?,
                    "iv_flip" => o.iv_flip = parse_int_opt(v, 0.0, 1.0, 0.0)?,
                    "in_trans" => o.in_transpose = parse_int_opt(v, 0.0, 1.0, 0.0)?,
                    "out_trans" => o.out_transpose = parse_int_opt(v, 0.0, 1.0, 0.0)?,
                    "ih_fov" => o.ih_fov = parse_float_opt(v, 0.0, 360.0, 0.0)?,
                    "iv_fov" => o.iv_fov = parse_float_opt(v, 0.0, 360.0, 0.0)?,
                    "id_fov" => o.id_fov = parse_float_opt(v, 0.0, 360.0, 0.0)?,
                    "h_offset" => o.h_offset = parse_float_opt(v, -1.0, 1.0, 0.0)?,
                    "v_offset" => o.v_offset = parse_float_opt(v, -1.0, 1.0, 0.0)?,
                    "alpha_mask" => o.alpha = parse_int_opt(v, 0.0, 1.0, 0.0)?,
                    "reset_rot" => o.reset_rot = parse_int_opt(v, -1.0, 1.0, 0.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        let fmts: Vec<i32> = V360_FORMATS
            .iter()
            .filter_map(|n| av_pix_fmt_from_name(n))
            .collect();
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::with_formats("default", MEDIA_VIDEO, &fmts)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            opts: o,
            in_proj: 0,
            out_proj: 0,
            interp: 0,
            in_stereo: 0,
            out_stereo: 0,
            in_pad: 0.0,
            out_pad: 0.0,
            fin_pad: 0,
            fout_pad: 0,
            h_fov: 0.0,
            v_fov: 0.0,
            ih_fov: 0.0,
            iv_fov: 0.0,
            flat_range: [0.0; 2],
            iflat_range: [0.0; 2],
            rot_quaternion: [[0.0; 4]; 2],
            rotation_order: [V360_YAW, V360_PITCH, V360_ROLL],
            output_mirror_modifier: [0.0; 3],
            ih_flip: 0,
            iv_flip: 0,
            in_transpose: 0,
            out_transpose: 0,
            h_offset: 0.0,
            v_offset: 0.0,
            in_width: 0,
            in_height: 0,
            out_width: 0,
            out_height: 0,
            inplanewidth: [0; 4],
            inplaneheight: [0; 4],
            planewidth: [0; 4],
            planeheight: [0; 4],
            pr_width: [0; 4],
            pr_height: [0; 4],
            in_offset_w: [0; 4],
            in_offset_h: [0; 4],
            out_offset_w: [0; 4],
            out_offset_h: [0; 4],
            uv_linesize: [0; 4],
            nb_planes: 0,
            nb_allocated: 0,
            map: [0; 4],
            elements: 0,
            remap: None,
            configured: false,
        }))
    }

    /// `config_output()` subset (equirectangular and flat projections).
    pub fn config_output(&mut self, in_link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?.clone();
        let depth = desc.comp[0].depth;
        if depth > 8 {
            // Only the 8-bit paths are ported (documented limit).
            return Err(ENOSYS);
        }
        let o = self.opts.clone();
        self.in_proj = o.in_proj;
        self.out_proj = o.out_proj;
        self.interp = o.interp;
        self.in_stereo = o.in_stereo;
        self.out_stereo = o.out_stereo;
        self.in_pad = o.in_pad;
        self.out_pad = o.out_pad;
        self.fin_pad = o.fin_pad;
        self.fout_pad = o.fout_pad;
        self.h_fov = o.h_fov;
        self.v_fov = o.v_fov;
        self.ih_fov = o.ih_fov;
        self.iv_fov = o.iv_fov;
        self.ih_flip = o.ih_flip;
        self.iv_flip = o.iv_flip;
        self.in_transpose = o.in_transpose;
        self.out_transpose = o.out_transpose;
        self.h_offset = o.h_offset;
        self.v_offset = o.v_offset;
        self.elements = match self.interp {
            V360_NEAREST => 1,
            V360_BILINEAR => 4,
            V360_LAGRANGE9 => 9,
            _ => 16,
        };

        // rorder
        let rb = o.rorder.as_bytes();
        let mut order_ok = true;
        for order in 0..3 {
            let c = *rb.get(order).unwrap_or(&0) as char;
            let rorder = match c {
                'Y' | 'y' => V360_YAW,
                'P' | 'p' => V360_PITCH,
                'R' | 'r' => V360_ROLL,
                _ => -1,
            };
            if rorder == -1 {
                order_ok = false;
                break;
            }
            self.rotation_order[order] = rorder;
        }
        if !order_ok {
            self.rotation_order = [V360_YAW, V360_PITCH, V360_ROLL];
        }

        let (mut w, mut h) = (in_link.w, in_link.h);
        let (in_offset_w, in_offset_h) = match self.in_stereo {
            V360_STEREO_SBS => {
                let w2 = w / 2;
                let r = (w2, 0);
                w = w2;
                r
            }
            V360_STEREO_TB => {
                let h2 = h / 2;
                let r = (0, h2);
                h = h2;
                r
            }
            _ => (0, 0),
        };
        set_dimensions(&mut self.inplanewidth, &mut self.inplaneheight, w, h, &desc);
        set_dimensions(&mut self.in_offset_w, &mut self.in_offset_h, in_offset_w, in_offset_h, &desc);
        self.in_width = self.inplanewidth[0];
        self.in_height = self.inplaneheight[0];

        let (mut default_ih_fov, mut default_iv_fov) = (360.0f32, 180.0f32);
        match self.in_proj {
            V360_FLAT => {
                default_ih_fov = 90.0;
                default_iv_fov = 45.0;
            }
            _ => {}
        }
        if self.ih_fov == 0.0 {
            self.ih_fov = default_ih_fov;
        }
        if self.iv_fov == 0.0 {
            self.iv_fov = default_iv_fov;
        }
        if o.id_fov > 0.0 {
            fov_from_dfov(self.in_proj, o.id_fov, w as f32, h as f32, &mut self.ih_fov, &mut self.iv_fov);
        }
        if self.in_transpose != 0 {
            std::mem::swap(&mut self.in_width, &mut self.in_height);
        }
        if self.in_width < 1
            || self.in_width > i32::from(i16::MAX)
            || self.in_height < 1
            || self.in_height > i32::from(i16::MAX)
        {
            return Err(EINVAL);
        }
        match self.in_proj {
            V360_EQUIRECTANGULAR => self.equirect_in_prepare(),
            V360_FLAT => self.flat_in_prepare(),
            _ => return Err(ENOSYS),
        }
        let (wf, hf) = (w as f32, h as f32);

        let (mut w, mut h) = match self.out_proj {
            V360_EQUIRECTANGULAR => {
                self.equirect_out_prepare();
                (lrintf(wf), lrintf(hf))
            }
            V360_FLAT => {
                self.flat_out_prepare();
                (lrintf(wf), lrintf(hf))
            }
            _ => return Err(ENOSYS),
        };

        if o.width > 0 && o.height <= 0 && self.h_fov > 0.0 && self.v_fov > 0.0 && self.out_proj == V360_FLAT && o.d_fov == 0.0 {
            w = o.width;
            let val = w as f32 / (self.h_fov * std::f32::consts::PI / 360.0).tan()
                * (self.v_fov * std::f32::consts::PI / 360.0).tan();
            if !val.is_finite() || val < 1.0 || val > i16::MAX as f32 {
                return Err(EINVAL);
            }
            h = lrintf(val);
        } else if o.width <= 0 && o.height > 0 && self.h_fov > 0.0 && self.v_fov > 0.0 && self.out_proj == V360_FLAT && o.d_fov == 0.0 {
            h = o.height;
            let val = h as f32 / (self.v_fov * std::f32::consts::PI / 360.0).tan()
                * (self.h_fov * std::f32::consts::PI / 360.0).tan();
            if !val.is_finite() || val < 1.0 || val > i16::MAX as f32 {
                return Err(EINVAL);
            }
            w = lrintf(val);
        } else if o.width > 0 && o.height > 0 {
            w = o.width;
            h = o.height;
        } else if o.width > 0 || o.height > 0 {
            return Err(EINVAL);
        } else {
            if self.out_transpose != 0 {
                std::mem::swap(&mut w, &mut h);
            }
            if self.in_transpose != 0 {
                std::mem::swap(&mut w, &mut h);
            }
        }
        if w < 1 || w > i32::from(i16::MAX) || h < 1 || h > i32::from(i16::MAX) {
            return Err(EINVAL);
        }
        self.out_width = w;
        self.out_height = h;

        let (mut default_h_fov, mut default_v_fov) = (360.0f32, 180.0f32);
        match self.out_proj {
            V360_FLAT => {
                default_h_fov = 90.0;
                default_v_fov = 45.0;
            }
            _ => {}
        }
        if self.h_fov == 0.0 {
            self.h_fov = default_h_fov;
        }
        if self.v_fov == 0.0 {
            self.v_fov = default_v_fov;
        }
        if o.d_fov > 0.0 {
            fov_from_dfov(self.out_proj, o.d_fov, w as f32, h as f32, &mut self.h_fov, &mut self.v_fov);
        }
        match self.out_proj {
            V360_EQUIRECTANGULAR => self.equirect_out_prepare(),
            V360_FLAT => self.flat_out_prepare(),
            _ => return Err(ENOSYS),
        }

        set_dimensions(&mut self.pr_width, &mut self.pr_height, w, h, &desc);

        let (out_offset_w, out_offset_h) = match self.out_stereo {
            V360_STEREO_SBS => {
                let r = (w, 0);
                w *= 2;
                r
            }
            V360_STEREO_TB => {
                let r = (0, h);
                h *= 2;
                r
            }
            _ => (0, 0),
        };
        set_dimensions(&mut self.out_offset_w, &mut self.out_offset_h, out_offset_w, out_offset_h, &desc);
        set_dimensions(&mut self.planewidth, &mut self.planeheight, w, h, &desc);
        for i in 0..4 {
            self.uv_linesize[i] = ffalign(self.pr_width[i], 8);
        }
        self.out_width = w;
        self.out_height = h;
        self.nb_planes = plane_count(&desc);
        if desc.log2_chroma_h == 0 && desc.log2_chroma_w == 0 {
            self.nb_allocated = 1;
            self.map = [0, 0, 0, 0];
        } else {
            self.nb_allocated = 2;
            self.map = [0, 1, 1, 0];
        }
        self.remap = Some(V360Remap {
            u: std::array::from_fn(|_| Vec::new()),
            v: std::array::from_fn(|_| Vec::new()),
            ker: std::array::from_fn(|_| Vec::new()),
        });
        for p in 0..self.nb_allocated {
            let size = self.uv_linesize[p] as usize * self.pr_height[p].max(0) as usize * self.elements;
            let r = self.remap.as_mut().unwrap();
            r.u[p] = vec![0i16; size];
            r.v[p] = vec![0i16; size];
            r.ker[p] = vec![0i16; size];
        }
        self.rot_quaternion[0] = [1.0, 0.0, 0.0, 0.0];
        calculate_rotation(o.yaw, o.pitch, o.roll, &mut self.rot_quaternion, &self.rotation_order);
        set_mirror_modifier(o.h_flip, o.v_flip, o.d_flip, &mut self.output_mirror_modifier);
        self.generate_remap();
        self.configured = true;
        Ok(())
    }

    /// `v360_slice()` (one slice).
    fn generate_remap(&mut self) {
        let ws2 = self.elements;
        let in_proj = self.in_proj;
        let _ = in_proj;
        for p in 0..self.nb_allocated {
            let width = self.pr_width[p];
            let height = self.pr_height[p];
            let in_width = self.inplanewidth[p];
            let in_height = self.inplaneheight[p];
            let uv_linesize = self.uv_linesize[p] as usize;
            let mut rmap = XyRemap::default();
            for j in 0..height {
                for i in 0..width {
                    let mut vec = [0f32; 3];
                    let _out_mask = if self.out_transpose != 0 {
                        self.out_transform(j, i, height, width, &mut vec)
                    } else {
                        self.out_transform(i, j, width, height, &mut vec)
                    };
                    if !vec[0].is_finite() || !vec[1].is_finite() || !vec[2].is_finite() {
                        vec = [0.0, 0.0, 1.0];
                    }
                    offset_vector(&mut vec, self.h_offset, self.v_offset);
                    normalize_vector(&mut vec);
                    rotate(&self.rot_quaternion, &mut vec);
                    normalize_vector(&mut vec);
                    mirror(&self.output_mirror_modifier, &mut vec);
                    let mut du = 0f32;
                    let mut dv = 0f32;
                    if self.in_transpose != 0 {
                        self.in_transform(&vec, in_height, in_width, &mut rmap.v, &mut rmap.u, &mut du, &mut dv);
                    } else {
                        self.in_transform(&vec, in_width, in_height, &mut rmap.u, &mut rmap.v, &mut du, &mut dv);
                    }
                    input_flip(&mut rmap.u, &mut rmap.v, in_width, in_height, self.ih_flip, self.iv_flip);
                    let idx = (j as usize * uv_linesize + i as usize) * ws2;
                    let interp = self.interp;
                    let r = self.remap.as_mut().unwrap();
                    let (u, v, ker) = (&mut r.u[p], &mut r.v[p], &mut r.ker[p]);
                    Self::calculate_kernel(interp, du, dv, &rmap, &mut u[idx..], &mut v[idx..], &mut ker[idx..]);
                }
            }
        }
    }

    /// `remap_slice()` + `filter_frame()` (8-bit).
    pub fn filter_frame(&mut self, in_frame: &AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let fmt = in_frame.format;
        let mut out = alloc_video_frame(fmt, self.out_width, self.out_height)?;
        rustmpeg_util::av_frame_copy_props(&mut out, in_frame);
        let ws2 = self.elements;
        let nb_eyes = 1 + i32::from(self.out_stereo != V360_STEREO_2D);
        let remap = self.remap.as_ref().unwrap();
        for stereo in 0..nb_eyes {
            for p in 0..self.nb_planes {
                let m = self.map[p];
                let in_ls = in_frame.linesize[p].max(0) as usize;
                let out_ls = out.linesize[p].max(0) as usize;
                let uv_ls = self.uv_linesize[p] as usize;
                let in_off_w = if stereo != 0 { self.in_offset_w[p] } else { 0 } as usize;
                let in_off_h = if stereo != 0 { self.in_offset_h[p] } else { 0 } as usize;
                let out_off_w = if stereo != 0 { self.out_offset_w[p] } else { 0 } as usize;
                let out_off_h = if stereo != 0 { self.out_offset_h[p] } else { 0 } as usize;
                let width = self.pr_width[p].max(0) as usize;
                let height = self.pr_height[p].max(0) as usize;
                let src = in_frame.plane(p).to_vec();
                let dst = out.plane_mut(p);
                for y in 0..height {
                    let row = y * uv_ls * ws2;
                    let u = &remap.u[m][row..];
                    let v = &remap.v[m][row..];
                    let ker = &remap.ker[m][row..];
                    let drow = (y + out_off_h) * out_ls + out_off_w;
                    remap_line(
                        &mut dst[drow..],
                        width,
                        &src[in_off_h * in_ls + in_off_w..],
                        in_ls,
                        u,
                        v,
                        ker,
                        self.interp,
                    );
                }
            }
        }
        Ok(out)
    }
}

fn set_dimensions(outw: &mut [i32; 4], outh: &mut [i32; 4], w: i32, h: i32, d: &rustmpeg_util::PixDesc) {
    outw[1] = ceil_rshift(w, d.log2_chroma_w);
    outw[2] = outw[1];
    outw[0] = w;
    outw[3] = w;
    outh[1] = ceil_rshift(h, d.log2_chroma_h);
    outh[2] = outh[1];
    outh[0] = h;
    outh[3] = h;
}

/// `fov_from_dfov()` for the ported projections.
fn fov_from_dfov(format: i32, d_fov: f32, w: f32, h: f32, h_fov: &mut f32, v_fov: &mut f32) {
    let pi = std::f32::consts::PI;
    match format {
        V360_EQUIRECTANGULAR => {
            *h_fov = d_fov;
            *v_fov = d_fov * 0.5;
        }
        _ => {
            let da = ((0.5 * d_fov.min(359.0) * std::f64::consts::PI as f32 / 180.0) as f32).tan();
            let d = w.hypot(h);
            *h_fov = (da * w).atan2(d) * 360.0 / pi;
            *v_fov = (da * h).atan2(d) * 360.0 / pi;
            if *h_fov < 0.0 {
                *h_fov += 360.0;
            }
            if *v_fov < 0.0 {
                *v_fov += 360.0;
            }
        }
    }
}

/// `remap_line` 8-bit (1x1, 2x2, 3x3, 4x4 windows).
fn remap_line(
    dst: &mut [u8],
    width: usize,
    src: &[u8],
    in_linesize: usize,
    u: &[i16],
    v: &[i16],
    ker: &[i16],
    interp: i32,
) {
    let ws = match interp {
        V360_NEAREST => 1usize,
        V360_BILINEAR => 2,
        V360_LAGRANGE9 => 3,
        _ => 4,
    };
    if ws == 1 {
        for x in 0..width {
            dst[x] = src[v[x] as usize * in_linesize + u[x] as usize];
        }
        return;
    }
    for x in 0..width {
        let base = x * ws * ws;
        let mut tmp = 0i32;
        for i in 0..ws {
            let iws = i * ws;
            for j in 0..ws {
                tmp += i32::from(ker[base + iws + j])
                    * i32::from(src[v[base + iws + j] as usize * in_linesize + u[base + iws + j] as usize]);
            }
        }
        dst[x] = clip_u8(tmp >> 14);
    }
}

impl FilterInstance for V360Filter {
    fn name(&self) -> &str {
        "v360"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        vec![in_fmt]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.config_output(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter_frame(&frame)
    }
}
