//! Filter batch 37: nlmeans, framerate, bwdif, qp and ccrepack (wave-93).
//!
//! Clean-room ports of `libavfilter/vf_nlmeans.c` (with `vf_nlmeans.h` and
//! the scalar templates of `vf_nlmeans_init.h`), `libavfilter/vf_framerate.c`
//! (with `framerate.h`), `libavfilter/vf_bwdif.c` (with `bwdifdsp.c`,
//! `yadif_common.c` and `yadif.h`), `libavfilter/vf_qp.c` and
//! `libavfilter/vf_ccrepack.c` (with `ccfifo.c` / `ccfifo.h`) against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING (no libavfilter entry is IN_PROGRESS), and the system ffmpeg 9.1
//! on PATH exposes all five filters (`nlmeans`, `framerate`, `bwdif`, `qp`,
//! `ccrepack`). All are deterministic filters with 8-bit paths and none is
//! already implemented in this crate.
//!
//! The PENDING pool has been mined by 36 earlier batches; the remaining
//! entries are dominated by GPU/hwaccel filters, filters that need external
//! libraries and multi-input filters. The five chosen here are the ones the
//! earlier batches explicitly left "PENDING for later batches"
//! (`vf_qp.c`, `vf_ccrepack.c`, `vf_bwdif.c`, `vf_nlmeans.c` and "friends")
//! plus `vf_framerate.c`, whose whole 8-bit path is pure scalar C (its only
//! dependency is the scene-SAD helper already ported for `vf_decimate.c`).
//! Earlier notes had deferred `bwdif` because it "needs the yadif state
//! machine"; that state machine is already ported in this crate
//! (`filters22.rs`) and is re-stated here together with the small
//! `bwdifdsp.c` scalar kernels so this module stays self-contained.
//!
//! Rejected candidates from the PENDING pool: GPU/VAAPI/OpenCL/Vulkan/QSV
//! filters, filters that need external libraries (drawtext, subtitles,
//! lensfun, frei0r, libplacebo, libvmaf, opencolorio, zscale, quirc,
//! lcms2-backed `iccdetect`/`iccgen`), float-only or huge debug filters
//! (`waveform`, `ciescope`, `datascope`, `v360`, `lut3d`, `colorspace`),
//! motion-estimation heavy filters (`minterpolate`, `mcdeint` - the latter
//! also needs the Snow encoder), multi-input filters (`limitdiff`, `fsync`,
//! `multiply`, `stack`, `mergeplanes`, ...), and `detelecine` (its C frame
//! handling is nondeterministic, documented in batch 35).
//!
//! The filters are exposed as public structs in this module (the module
//! itself is registered in `lib.rs`; the shared factory in `filters.rs` is
//! outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `nlmeans`:
//!   - `s` (double, default 1.0, range 1.0..30.0): denoising strength.
//!   - `p` (int, default 7, range 0..99): luma patch size.
//!   - `pc` (int, default 0, range 0..99): chroma patch size.
//!   - `r` (int, default 15, range 0..99): luma research window.
//!   - `rc` (int, default 0, range 0..99): chroma research window.
//!   - Positional: `s p pc r rc`.
//! * `framerate`:
//!   - `fps` (video rate, default "50", range 0..INT_MAX).
//!   - `interp_start` (int, default 15, range 0..255).
//!   - `interp_end` (int, default 240, range 0..255).
//!   - `scene` (double, default 8.2, range 0..100).
//!   - `flags` (flags, default 1, range 0..INT_MAX, unit `flags`):
//!     `scene_change_detect`=1, `scd`=1.
//!   - Positional: `fps interp_start interp_end scene flags`.
//! * `bwdif`:
//!   - `mode` (int, default `send_field`, range 0..1): `send_frame`=0,
//!     `send_field`=1.
//!   - `parity` (int, default `auto`, range -1..1): `tff`=0, `bff`=1,
//!     `auto`=-1.
//!   - `deint` (int, default `all`, range 0..1): `all`=0, `interlaced`=1.
//!   - Positional: `mode parity deint`.
//! * `qp`:
//!   - `qp` (string, default NULL): expression over `known`, `qp`, `x`,
//!     `y`, `w`, `h`.
//!   - Positional: `qp`.
//! * `ccrepack`: no options (`ccrepack_options` is `{ NULL }`).
//!
//! # Pixel formats
//!
//! * `nlmeans`: the 8-bit members of its `pix_fmts[]` list: `yuv410p
//!   yuv411p yuv420p yuv422p yuv440p yuv444p yuvj444p yuvj440p yuvj422p
//!   yuvj420p yuvj411p gray8 gbrp`.
//! * `framerate`: the 8-bit members of its list: `yuv410p yuv411p
//!   yuvj411p yuv420p yuvj420p yuv422p yuvj422p yuv440p yuvj440p yuv444p
//!   yuvj444p`.
//! * `bwdif`: the 8-bit members of its list: `yuv410p yuv411p yuv420p
//!   yuv422p yuv440p yuv444p yuvj411p yuvj420p yuvj422p yuvj440p yuvj444p
//!   yuva420p yuva422p yuva444p gbrp gbrap gray8`.
//! * `qp`, `ccrepack`: no format list (any video format); both are
//!   metadata-only filters that forward the frame payload untouched.
//!
//! # Port notes / limits
//!
//! * Only 8-bit paths are implemented. Skipped template instantiations:
//!   `nlmeans` has no 16-bit formats (its whole list is 8-bit);
//!   `framerate`'s 9/10/12-bit `blend_frames16_c`; `bwdif`'s 9..16-bit
//!   `filter_intra_16bit`/`filter_line_c_16bit`/`filter_edge_16bit`.
//!   Formats with a component depth other than 8 are rejected at configure
//!   time.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting): `nlmeans`' per-offset slices, `framerate`'s blend
//!   slices and `bwdif`'s row slices run sequentially in the same order as
//!   the C single-threaded run.
//! * `nlmeans` keeps the C's exact operation order and single precision
//!   accumulation (`total_weight += weight; sum += weight * src`), and the
//!   double-precision `exp()` weight table stored as float.
//! * `framerate` is a stateful 0..N filter. [`FramerateFilter`] implements
//!   [`StreamFilter`]: `push_frame` returns every frame the C `activate()`
//!   loop would emit after consuming one input frame, `flush` drains the
//!   tail. [`Link`] has no frame rate, so the output rate/time base are
//!   exposed as [`FramerateFilter::dest_frame_rate`] /
//!   [`FramerateFilter::dest_time_base`].
//! * `bwdif` is also a 0..N filter (default `send_field` emits two frames
//!   per input). [`BwdifFilter`] implements [`StreamFilter`] exactly like
//!   [`crate::filters22::YadifFilter`], with the `bwdifdsp.c` scalar
//!   kernels. The `filter_line3` slot is NULL in the scalar C build
//!   (`-cpuflags 0`), so the `filter_line` path is the one implemented.
//!   [`Link`] has no frame rate: [`BwdifFilter::frame_rate`] feeds the
//!   internal CCFifo (default 0/1 => passthrough).
//! * `qp` is metadata-only: it attaches `AV_FRAME_DATA_VIDEO_ENC_PARAMS` in
//!   the upstream `AVVideoEncParams` byte layout (64-byte header + 20-byte
//!   `AVVideoBlockParams` entries on 64-bit hosts) and forwards the frame
//!   payload untouched. [`QpFilter::qp_lut`] exposes the 257-entry table.
//!   `lrintf(NaN)` on the per-MB path is undefined in C; the port stores 0.
//! * `ccrepack` is metadata-only: the `ccfifo.c` FIFO is ported verbatim
//!   ([`CCFifo`]) and the filter extracts and re-injects `A53_CC` side data.
//!   [`Link`] has no frame rate: [`CcRepackFilter::frame_rate`] is used for
//!   the FIFO (default 0/1 => the C passthrough mode).
//! * `process_command` runtime updates and timeline `is_disabled` handling
//!   are not modelled by this crate's filter API: options apply at
//!   configure time.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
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
    clippy::missing_errors_doc,
    clippy::wildcard_imports,
    clippy::unreadable_literal,
    clippy::module_name_repetitions,
    clippy::needless_borrow,
    clippy::explicit_iter_loop,
    clippy::must_use_candidate,
    clippy::unnecessary_literal_bound,
    clippy::suboptimal_flops,
    clippy::manual_div_ceil,
    clippy::manual_midpoint,
    clippy::comparison_chain,
    clippy::if_same_then_else,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::option_if_let_else,
    clippy::struct_excessive_bools,
    clippy::match_same_arms,
    clippy::unused_self,
    clippy::missing_panics_doc,
    clippy::verbose_bit_mask,
    clippy::nonminimal_bool,
    clippy::needless_pass_by_value,
    clippy::items_after_statements,
    clippy::identity_op,
    clippy::erasing_op,
    clippy::eq_op,
    clippy::assign_op_pattern,
    clippy::precedence,
    clippy::field_reassign_with_default,
    clippy::excessive_precision,
    clippy::semicolon_if_nothing_returned,
    clippy::while_let_on_iterator,
    clippy::mut_range_bound,
    clippy::redundant_clone
)]

use crate::filters15::StreamFilter;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AV_PIX_FMT_FLAG_BE, AVERROR_INVALIDDATA, AVFrame, AVRational, PixDesc, av_clip,
    av_clip_uint8, av_expr_eval, av_expr_parse, av_frame_clone, av_frame_copy_props,
    av_frame_get_side_data, av_frame_new_side_data, av_frame_remove_side_data, av_gcd,
    av_image_fill_linesizes, av_pix_fmt_desc_get, av_reduce, av_rescale, av_rescale_q,
};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;
const ENOMEM: i32 = -12;

// `AVFrameSideDataType` values used here (frame.h).
const AV_FRAME_DATA_A53_CC: i32 = 1;
const AV_FRAME_DATA_VIDEO_ENC_PARAMS: i32 = 19;
const AV_FRAME_FLAG_INTERLACED: i32 = 1 << 3;
const AV_FRAME_FLAG_TOP_FIELD_FIRST: i32 = 1 << 4;

// ------------------------------------------------------------------ args
//
// Filter argument syntax: `key=value` pairs separated by ':' plus the
// positional shorthand of `ff_filter_opt_parse` (walks the AVOption table by
// unique offset).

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

fn parse_f64(s: &str) -> Result<f64, i32> {
    strip_quotes(s).trim().parse::<f64>().map_err(|_| EINVAL)
}

/// `AV_OPT_TYPE_INT` value parsing: the C parses a double expression and
/// stores `llrint(value)` after checking the range against the double.
fn parse_int_opt(s: &str, min: f64, max: f64) -> Result<i64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v.round_ties_even() as i64)
}

/// `AV_OPT_TYPE_DOUBLE` value parsing.
fn parse_double_opt(s: &str, min: f64, max: f64) -> Result<f64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
}

/// `AV_OPT_TYPE_INT` value parsing with a unit's named constants: a name is
/// looked up first, otherwise the numeric parse applies.
fn parse_int_named(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some((_, v)) = names.iter().find(|(n, _)| *n == t) {
        return Ok(*v);
    }
    parse_int_opt(t, min, max)
}

/// `AV_OPT_TYPE_FLAGS` value parsing: named constants joined by '+' or a
/// plain number. Named constants bypass the numeric range check (upstream
/// `av_opt_set` looks them up before parsing a number).
fn parse_flags(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if !t.is_empty()
        && t.chars()
            .all(|c| c.is_ascii_digit() || c == '-' || c == '+')
    {
        return parse_int_opt(t, min, max);
    }
    let mut v = 0i64;
    for part in t.split('+') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let (_, val) = names.iter().find(|(n, _)| *n == p).ok_or(EINVAL)?;
        v |= *val;
    }
    Ok(v)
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

// ------------------------------------------------------------- helpers

/// `AV_CEIL_RSHIFT` for nonnegative dimensions.
fn ceil_rshift(a: i32, b: i32) -> i32 {
    if b == 0 {
        a
    } else if a < 0 {
        -((-a) >> b)
    } else {
        (a + (1 << b) - 1) >> b
    }
}

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

/// 8-bit little-endian membership check (the ported template subset).
fn is_8bit(d: &PixDesc) -> bool {
    d.comp[0].depth == 8 && d.flags & AV_PIX_FMT_FLAG_BE == 0
}

/// Format check shared by the filters: 8 bits, single byte per component.
fn check_depth8(d: &PixDesc) -> Result<(), i32> {
    for c in 0..d.nb_components.max(0) as usize {
        if d.comp[c].depth != 8 || d.comp[c].shift != 0 {
            return Err(EINVAL);
        }
    }
    if !is_8bit(d) {
        return Err(EINVAL);
    }
    Ok(())
}

/// Number of distinct data planes (`av_pix_fmt_count_planes` for
/// non-paletted formats).
fn plane_count(d: &PixDesc) -> usize {
    let mut n = 1usize;
    for c in 0..d.nb_components.max(0) as usize {
        n = n.max(d.comp[c].plane as usize + 1);
    }
    n
}

/// Plane dimensions of a frame.
fn plane_dims(d: &PixDesc, w: i32, h: i32, p: usize) -> (usize, usize) {
    let alpha = d.nb_components >= 4 && d.comp[3].plane as usize == p;
    let (mut pw, mut ph) = (w.max(0) as usize, h.max(0) as usize);
    if p > 0 && !alpha {
        if d.log2_chroma_w > 0 {
            pw = (pw + (1usize << d.log2_chroma_w) - 1) >> d.log2_chroma_w;
        }
        if d.log2_chroma_h > 0 {
            ph = (ph + (1usize << d.log2_chroma_h) - 1) >> d.log2_chroma_h;
        }
    }
    (pw, ph)
}

/// Allocate a frame of the given format/dimensions (`ff_get_video_buffer`
/// equivalent: per-plane reference-counted buffers with the active linesize).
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

/// Accessor with a signed offset, like a C pointer expression.
fn at(buf: &[u8], base: usize, off: isize) -> i32 {
    buf[(base as isize + off) as usize] as i32
}

// ================================================================== nlmeans
//
// Port of `vf_nlmeans.c`. The SIMD variants are not used: `-cpuflags 0` runs
// the C templates of `vf_nlmeans_init.h` (`compute_safe_ssd_integral_image_c`
// and `compute_weights_line_c`).

const NLMEANS_FORMATS: &[&str] = &[
    "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj444p", "yuvj440p",
    "yuvj422p", "yuvj420p", "yuvj411p", "gray", "gbrp",
];

/// `vf_nlmeans.c` (8-bit).
pub struct NLMeansFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `s` (denoising strength, 1.0..30.0, default 1.0).
    pub sigma: f64,
    /// `p` (luma patch size, 0..99, default 7).
    pub patch_size: i32,
    /// `pc` (chroma patch size, 0..99, default 0 = same as luma).
    pub patch_size_uv: i32,
    /// `r` (luma research window, 0..99, default 15).
    pub research_size: i32,
    /// `rc` (chroma research window, 0..99, default 0 = same as luma).
    pub research_size_uv: i32,

    pdiff_scale: f64,
    patch_hsize: i32,
    patch_hsize_uv: i32,
    research_hsize: i32,
    research_hsize_uv: i32,
    weight_lut: Vec<f32>,
    max_meaningful_diff: u32,
    ii_orig: Vec<u32>,
    ii_lz_32: isize,
    ii_w: i32,
    ii_h: i32,
    total_weight: Vec<f32>,
    sum: Vec<f32>,
    linesize: i32,
    chroma_w: i32,
    chroma_h: i32,
    nb_planes: usize,
    format: i32,
    configured: bool,
}

impl NLMeansFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            sigma: 1.0,
            patch_size: 7,
            patch_size_uv: 0,
            research_size: 15,
            research_size_uv: 0,
            pdiff_scale: 0.0,
            patch_hsize: 0,
            patch_hsize_uv: 0,
            research_hsize: 0,
            research_hsize_uv: 0,
            weight_lut: Vec::new(),
            max_meaningful_diff: 0,
            ii_orig: Vec::new(),
            ii_lz_32: 0,
            ii_w: 0,
            ii_h: 0,
            total_weight: Vec::new(),
            sum: Vec::new(),
            linesize: 0,
            chroma_w: 0,
            chroma_h: 0,
            nb_planes: 0,
            format: -1,
            configured: false,
        });
        walk_opts(args, &["s", "p", "pc", "r", "rc"], |key, val| {
            match key {
                "s" => s.sigma = parse_double_opt(val, 1.0, 30.0)?,
                "p" => s.patch_size = parse_int_opt(val, 0.0, 99.0)? as i32,
                "pc" => s.patch_size_uv = parse_int_opt(val, 0.0, 99.0)? as i32,
                "r" => s.research_size = parse_int_opt(val, 0.0, 99.0)? as i32,
                "rc" => s.research_size_uv = parse_int_opt(val, 0.0, 99.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// The weight lookup table (`weight_lut[i] = exp(-i * pdiff_scale)`).
    pub fn weight_lut(&self) -> &[f32] {
        &self.weight_lut
    }

    /// `max_meaningful_diff` (uint32 truncation of `log(255)/pdiff_scale`).
    pub fn max_meaningful_diff(&self) -> u32 {
        self.max_meaningful_diff
    }

    /// `init()`: weight table + odd-size fixups.
    fn init(&mut self) {
        let h = self.sigma * 10.;
        self.pdiff_scale = 1. / (h * h);
        self.max_meaningful_diff = (255f64.ln() / self.pdiff_scale) as u32;
        self.weight_lut = vec![0f32; self.max_meaningful_diff as usize + 1];
        for i in 0..self.max_meaningful_diff as usize {
            self.weight_lut[i] = (-(i as f64) * self.pdiff_scale).exp() as f32;
        }

        // CHECK_ODD_FIELD(research_size, "Luma research window");
        if self.research_size & 1 == 0 {
            self.research_size |= 1;
        }
        if self.patch_size & 1 == 0 {
            self.patch_size |= 1;
        }

        if self.research_size_uv == 0 {
            self.research_size_uv = self.research_size;
        }
        if self.patch_size_uv == 0 {
            self.patch_size_uv = self.patch_size;
        }

        if self.research_size_uv & 1 == 0 {
            self.research_size_uv |= 1;
        }
        if self.patch_size_uv & 1 == 0 {
            self.patch_size_uv |= 1;
        }

        self.research_hsize = self.research_size / 2;
        self.research_hsize_uv = self.research_size_uv / 2;
        self.patch_hsize = self.patch_size / 2;
        self.patch_hsize_uv = self.patch_size_uv / 2;
    }

    /// `config_input()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, NLMEANS_FORMATS) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;

        self.init();

        let e = self.research_hsize.max(self.research_hsize_uv)
            + self.patch_hsize.max(self.patch_hsize_uv);
        self.chroma_w = ceil_rshift(link.w, desc.log2_chroma_w);
        self.chroma_h = ceil_rshift(link.h, desc.log2_chroma_h);
        self.nb_planes = plane_count(&desc);

        self.ii_w = link.w + e * 2;
        self.ii_h = link.h + e * 2;
        self.ii_lz_32 = (i64::from(self.ii_w) + 1 + 3 & !3) as isize;
        self.ii_orig = vec![0u32; (self.ii_h as usize + 1) * self.ii_lz_32 as usize];
        self.linesize = link.w + 100;
        let n = self.linesize as usize * link.h.max(0) as usize;
        self.total_weight = vec![0f32; n];
        self.sum = vec![0f32; n];
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `compute_unsafe_ssd_integral_image()`: zones where one of the two
    /// sources is not readable, so every access is clipped.
    fn compute_unsafe(
        &mut self,
        ii_base: isize,
        startx: i32,
        starty: i32,
        src: &[u8],
        linesize: usize,
        offx: i32,
        offy: i32,
        r: i32,
        sw: i32,
        sh: i32,
        w: i32,
        h: i32,
    ) {
        let lz = self.ii_lz_32;
        for y in starty..starty + h {
            let mut acc = self.ii_orig[(ii_base + y as isize * lz + startx as isize - 1) as usize]
                .wrapping_sub(
                    self.ii_orig[((y - 1) as isize * lz + ii_base + startx as isize - 1) as usize],
                );
            let s1y = av_clip(y - r, 0, sh - 1);
            let s2y = av_clip(y - (r + offy), 0, sh - 1);
            for x in startx..startx + w {
                let s1x = av_clip(x - r, 0, sw - 1);
                let s2x = av_clip(x - (r + offx), 0, sw - 1);
                let v1 = src[s1y as usize * linesize + s1x as usize];
                let v2 = src[s2y as usize * linesize + s2x as usize];
                let d = i32::from(v1) - i32::from(v2);
                acc = acc.wrapping_add((d * d) as u32);
                let top = self.ii_orig[((y - 1) as isize * lz + ii_base + x as isize) as usize];
                self.ii_orig[(ii_base + y as isize * lz + x as isize) as usize] =
                    top.wrapping_add(acc);
            }
        }
    }

    /// `compute_safe_ssd_integral_image_c()`: the overlapping rectangle where
    /// both sources are readable (no clipping needed).
    fn compute_safe(
        &mut self,
        dst_base: isize,
        s1: &[u8],
        s1_linesize: usize,
        s2: &[u8],
        s2_linesize: usize,
        w: usize,
        h: usize,
    ) {
        let lz = self.ii_lz_32;
        let mut dst_top = dst_base - lz;
        for y in 0..h {
            let row = s1_linesize * y;
            let row2 = s2_linesize * y;
            let mut x = 0usize;
            while x < w {
                let d0 = i32::from(s1[row + x]) - i32::from(s2[row2 + x]);
                let d1 = i32::from(s1[row + x + 1]) - i32::from(s2[row2 + x + 1]);
                let d2 = i32::from(s1[row + x + 2]) - i32::from(s2[row2 + x + 2]);
                let d3 = i32::from(s1[row + x + 3]) - i32::from(s2[row2 + x + 3]);

                let p = dst_base + (y as isize) * lz + x as isize;
                let t = dst_top + x as isize;
                self.ii_orig[(p) as usize] = self.ii_orig[(t) as usize]
                    .wrapping_sub(self.ii_orig[(t - 1) as usize])
                    .wrapping_add((d0 * d0) as u32);
                self.ii_orig[(p + 1) as usize] = self.ii_orig[(t + 1) as usize]
                    .wrapping_sub(self.ii_orig[(t) as usize])
                    .wrapping_add((d1 * d1) as u32);
                self.ii_orig[(p + 2) as usize] = self.ii_orig[(t + 2) as usize]
                    .wrapping_sub(self.ii_orig[(t + 1) as usize])
                    .wrapping_add((d2 * d2) as u32);
                self.ii_orig[(p + 3) as usize] = self.ii_orig[(t + 3) as usize]
                    .wrapping_sub(self.ii_orig[(t + 2) as usize])
                    .wrapping_add((d3 * d3) as u32);

                self.ii_orig[(p) as usize] =
                    self.ii_orig[(p) as usize].wrapping_add(self.ii_orig[(p - 1) as usize]);
                self.ii_orig[(p + 1) as usize] =
                    self.ii_orig[(p + 1) as usize].wrapping_add(self.ii_orig[(p) as usize]);
                self.ii_orig[(p + 2) as usize] =
                    self.ii_orig[(p + 2) as usize].wrapping_add(self.ii_orig[(p + 1) as usize]);
                self.ii_orig[(p + 3) as usize] =
                    self.ii_orig[(p + 3) as usize].wrapping_add(self.ii_orig[(p + 2) as usize]);
                x += 4;
            }
            dst_top += lz;
        }
    }

    /// `compute_ssd_integral_image()`: unsafe border + safe center + borders.
    fn compute_ssd_integral_image(
        &mut self,
        src: &[u8],
        linesize: usize,
        offx: i32,
        offy: i32,
        e: i32,
        w: i32,
        h: i32,
    ) {
        let ii_base = self.ii_lz_32 + 1;
        let ii_w = w + e * 2;
        let ii_h = h + e * 2;

        let s1x = e;
        let s1y = e;
        let s2x = e + offx;
        let s2y = e + offy;

        let startx_safe = s1x.max(s2x);
        let starty_safe = s1y.max(s2y);
        let u_endx_safe = (s1x + w).min(s2x + w);
        let endy_safe = (s1y + h).min(s2y + h);

        let safe_pw = (u_endx_safe - startx_safe) & !0xf;
        let safe_ph = endy_safe - starty_safe;
        let endx_safe = startx_safe + safe_pw;

        // top part
        self.compute_unsafe(
            ii_base,
            0,
            0,
            src,
            linesize,
            offx,
            offy,
            e,
            w,
            h,
            ii_w,
            starty_safe,
        );
        // left column
        self.compute_unsafe(
            ii_base,
            0,
            starty_safe,
            src,
            linesize,
            offx,
            offy,
            e,
            w,
            h,
            startx_safe,
            safe_ph,
        );
        // main safe part
        if safe_pw != 0 && safe_ph != 0 {
            let s1_off = (starty_safe - s1y) as usize * linesize + (startx_safe - s1x) as usize;
            let s2_off = (starty_safe - s2y) as usize * linesize + (startx_safe - s2x) as usize;
            let dst_base = ii_base + starty_safe as isize * self.ii_lz_32 + startx_safe as isize;
            self.compute_safe(
                dst_base,
                &src[s1_off..],
                linesize,
                &src[s2_off..],
                linesize,
                safe_pw as usize,
                safe_ph as usize,
            );
        }
        // right part
        self.compute_unsafe(
            ii_base,
            endx_safe,
            starty_safe,
            src,
            linesize,
            offx,
            offy,
            e,
            w,
            h,
            ii_w - endx_safe,
            safe_ph,
        );
        // bottom part
        self.compute_unsafe(
            ii_base,
            0,
            endy_safe,
            src,
            linesize,
            offx,
            offy,
            e,
            w,
            h,
            ii_w,
            ii_h - endy_safe,
        );
    }

    /// `nlmeans_plane()`.
    fn nlmeans_plane(
        &mut self,
        w: i32,
        h: i32,
        p: i32,
        r: i32,
        dst: &mut AVFrame,
        dst_p: usize,
        src: &AVFrame,
        src_p: usize,
    ) {
        let e = r + p;
        let centered_ii = self.ii_lz_32 + 1 + e as isize * self.ii_lz_32 + e as isize;
        let src_plane = src.plane(src_p).to_vec();
        let src_linesize = src.linesize[src_p].max(0) as usize;

        let n = self.linesize as usize * h.max(0) as usize;
        for v in self.total_weight[..n].iter_mut() {
            *v = 0.0;
        }
        for v in self.sum[..n].iter_mut() {
            *v = 0.0;
        }

        let max_diff = self.max_meaningful_diff;
        let weight_lut = self.weight_lut.clone();
        for offy in -r..=r {
            for offx in -r..=r {
                if offx == 0 && offy == 0 {
                    continue;
                }
                let startx = 0.max(-offx);
                let starty = 0.max(-offy);
                let endx = w.min(w - offx);
                let endy = h.min(h - offy);
                let ii_start = centered_ii + offy as isize * self.ii_lz_32 + offx as isize;

                self.compute_ssd_integral_image(&src_plane, src_linesize, offx, offy, e, w, h);

                // nlmeans_slice(), single job (filter_threads 1).
                let dist_b = 2 * p + 1;
                let dist_d = dist_b as isize * self.ii_lz_32;
                let dist_e = dist_d + dist_b as isize;
                for y in starty..endy {
                    let ii = ii_start + (y - p - 1) as isize * self.ii_lz_32 - p as isize - 1;
                    let iia = ii;
                    let iib = ii + dist_b as isize;
                    let iid = ii + dist_d;
                    let iie = ii + dist_e;
                    for x in startx..endx {
                        let xu = x as usize;
                        let row = y as usize * self.linesize as usize;
                        let a = self.ii_orig[iia as usize + xu];
                        let b = self.ii_orig[iib as usize + xu];
                        let d = self.ii_orig[iid as usize + xu];
                        let e_v = self.ii_orig[iie as usize + xu];
                        let patch_diff_sq =
                            (e_v.wrapping_sub(d).wrapping_sub(b).wrapping_add(a)).min(max_diff);
                        let weight = weight_lut[patch_diff_sq as usize];
                        self.total_weight[row + xu] += weight;
                        self.sum[row + xu] += weight
                            * f32::from(
                                src_plane[(y + offy) as usize * src_linesize + (x + offx) as usize],
                            );
                    }
                    // ii += lz handled by the y term above
                }
            }
        }

        let dst_ls = dst.linesize[dst_p].max(0) as usize;
        let dst_plane = dst.plane_mut(dst_p);
        for y in 0..h.max(0) as usize {
            let row = y * self.linesize as usize;
            for x in 0..w.max(0) as usize {
                self.total_weight[row + x] += 1.0;
                self.sum[row + x] += f32::from(src_plane[y * src_linesize + x]);
                dst_plane[y * dst_ls + x] =
                    av_clip_uint8((self.sum[row + x] / self.total_weight[row + x] + 0.5) as i32);
            }
        }
    }
}

impl FilterInstance for NLMeansFilter {
    fn name(&self) -> &str {
        "nlmeans"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        let mut v = Vec::new();
        for name in NLMEANS_FORMATS {
            if let Some(id) = rustmpeg_util::pixfmt::av_pix_fmt_from_name(name) {
                v.push(id);
            }
        }
        v
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(frame.format, frame.width, frame.height)?;
        av_frame_copy_props(&mut out, &frame);
        for i in 0..self.nb_planes {
            let (w, h) = if i > 0 {
                (self.chroma_w, self.chroma_h)
            } else {
                (frame.width, frame.height)
            };
            let p = if i > 0 {
                self.patch_hsize_uv
            } else {
                self.patch_hsize
            };
            let r = if i > 0 {
                self.research_hsize_uv
            } else {
                self.research_hsize
            };
            self.nlmeans_plane(w, h, p, r, &mut out, i, &frame, i);
        }
        Ok(out)
    }
}

// ================================================================ framerate
//
// Port of `vf_framerate.c` (8-bit `blend_frames8_c` only).

const FRAMERATE_FORMATS8: &[&str] = &[
    "yuv410p", "yuv411p", "yuvj411p", "yuv420p", "yuvj420p", "yuv422p", "yuvj422p", "yuv440p",
    "yuvj440p", "yuv444p", "yuvj444p",
];

const FRAMERATE_FLAG_SCD: i64 = 1;

/// `av_parse_video_rate()`: `num:den` / `num/den` or a double via `av_d2q`.
fn parse_video_rate(s: &str) -> Result<AVRational, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    for sep in [':', '/'] {
        if let Some((a, b)) = t.split_once(sep) {
            if let (Ok(n), Ok(d)) = (a.trim().parse::<i32>(), b.trim().parse::<i32>()) {
                let (num, den, _) = av_reduce(i64::from(n), i64::from(d), i64::from(i32::MAX));
                if num <= 0 || den <= 0 {
                    return Err(EINVAL);
                }
                return Ok(AVRational::new(num, den));
            }
            break;
        }
    }
    let v = parse_f64(t)?;
    let q = rustmpeg_util::av_d2q(v, i32::MAX);
    if q.num <= 0 || q.den <= 0 {
        return Err(EINVAL);
    }
    let (num, den, _) = av_reduce(i64::from(q.num), i64::from(q.den), i64::from(i32::MAX));
    Ok(AVRational::new(num, den))
}

/// `ff_scene_sad_c()` (8-bit): sum of absolute luma differences.
fn scene_sad8(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize, w: usize, h: usize) -> u64 {
    let mut sum = 0u64;
    for y in 0..h {
        for x in 0..w {
            sum += u64::from(
                (i32::from(src1[y * stride1 + x]) - i32::from(src2[y * stride2 + x]))
                    .unsigned_abs(),
            );
        }
    }
    sum
}

/// `av_clipf()` on floats.
fn clipf(a: f32, amin: f32, amax: f32) -> f32 {
    // FFMIN(FFMAX(a, amin), amax) with the C comparison semantics
    let mut v = if a > amin { a } else { amin };
    if v > amax {
        v = amax;
    }
    v
}

/// `vf_framerate.c` (8-bit).
pub struct FramerateFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `fps` (output frame rate, default 50/1).
    pub dest_frame_rate: AVRational,
    /// `interp_start` (0..255, default 15).
    pub interp_start: i32,
    /// `interp_end` (0..255, default 240).
    pub interp_end: i32,
    /// `scene` (0..100, default 8.2).
    pub scene_score: f64,
    /// `flags` (default scene_change_detect).
    pub flags: i64,
    /// Output time base, computed like `config_output()`.
    pub dest_time_base: AVRational,

    line_size: [i32; 4],
    height: [i32; 4],
    vsub: i32,
    srce_time_base: AVRational,
    blend_factor_max: i32,
    bitdepth: i32,
    prev_mafd: f64,
    f0: Option<AVFrame>,
    f1: Option<AVFrame>,
    work: Option<AVFrame>,
    pts0: i64,
    pts1: i64,
    delta: i64,
    score: f64,
    flush: i32,
    start_pts: i64,
    n: i64,
    format: i32,
    configured: bool,
}

impl FramerateFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            dest_frame_rate: AVRational::new(50, 1),
            interp_start: 15,
            interp_end: 240,
            scene_score: 8.2,
            flags: FRAMERATE_FLAG_SCD,
            dest_time_base: AVRational::new(0, 1),
            line_size: [0; 4],
            height: [0; 4],
            vsub: 0,
            srce_time_base: AVRational::new(0, 1),
            blend_factor_max: 0,
            bitdepth: 8,
            prev_mafd: 0.0,
            f0: None,
            f1: None,
            work: None,
            pts0: 0,
            pts1: 0,
            delta: 0,
            score: -1.0,
            flush: 0,
            start_pts: AV_NOPTS_VALUE,
            n: 0,
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &["fps", "interp_start", "interp_end", "scene", "flags"],
            |key, val| {
                match key {
                    "fps" => s.dest_frame_rate = parse_video_rate(val)?,
                    "interp_start" => s.interp_start = parse_int_opt(val, 0.0, 255.0)? as i32,
                    "interp_end" => s.interp_end = parse_int_opt(val, 0.0, 255.0)? as i32,
                    "scene" => s.scene_score = parse_double_opt(val, 0.0, 100.0)?,
                    "flags" => {
                        s.flags = parse_flags(
                            val,
                            &[
                                ("scene_change_detect", FRAMERATE_FLAG_SCD),
                                ("scd", FRAMERATE_FLAG_SCD),
                            ],
                            0.0,
                            f64::from(i32::MAX),
                        )?
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `config_input()` + `config_output()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, FRAMERATE_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;
        if self.dest_frame_rate.num <= 0 || self.dest_frame_rate.den <= 0 {
            return Err(EINVAL);
        }
        self.vsub = desc.log2_chroma_h;
        for plane in 0..4 {
            self.line_size[plane] =
                rustmpeg_util::imgutils::av_image_get_linesize(link.format, link.w, plane)
                    .unwrap_or(0);
            self.height[plane] = if plane == 1 || plane == 2 {
                link.h >> self.vsub
            } else {
                link.h
            };
        }
        self.bitdepth = desc.comp[0].depth;
        self.srce_time_base = link.time_base;
        self.blend_factor_max = 1 << 7; // BLEND_FACTOR_DEPTH(8) = 7

        // config_output(): exact = av_reduce(num, den, gcd(...), den, INT_MAX)
        let num = av_gcd(
            i64::from(self.srce_time_base.num) * i64::from(self.dest_frame_rate.num),
            i64::from(self.srce_time_base.den) * i64::from(self.dest_frame_rate.den),
        );
        let den = i64::from(self.srce_time_base.den) * i64::from(self.dest_frame_rate.num);
        let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
        self.dest_time_base = AVRational::new(n, d);
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `get_scene_score()`.
    fn get_scene_score(&mut self) -> f64 {
        let mut ret = 0.0;
        let (Some(crnt), Some(next)) = (&self.f0, &self.f1) else {
            return 0.0;
        };
        if crnt.height == next.height && crnt.width == next.width {
            let w = crnt.width.max(0) as usize;
            let h = crnt.height.max(0) as usize;
            let sad = scene_sad8(
                crnt.plane(0),
                crnt.linesize[0].max(0) as usize,
                next.plane(0),
                next.linesize[0].max(0) as usize,
                w,
                h,
            );
            let mafd = sad as f64 * 100.0
                / (crnt.width * crnt.height) as f64
                / f64::from(1i32 << self.bitdepth);
            let diff = (mafd - self.prev_mafd).abs();
            ret = f64::from(clipf(mafd.min(diff) as f32, 0.0, 100.0));
            self.prev_mafd = mafd;
        }
        ret
    }

    /// `blend_frames()`: returns 1 when a blended `work` frame was produced.
    fn blend_frames(&mut self, interpolate: i32) -> Result<i32, i32> {
        let mut interpolate_scene_score = 0.0;
        if self.flags & FRAMERATE_FLAG_SCD != 0 {
            if self.score >= 0.0 {
                interpolate_scene_score = self.score;
            } else {
                interpolate_scene_score = self.get_scene_score();
                self.score = interpolate_scene_score;
            }
        }
        if interpolate_scene_score < self.scene_score {
            let f0 = self.f0.as_ref().ok_or(EINVAL)?;
            let f1 = self.f1.as_ref().ok_or(EINVAL)?;
            let mut work = alloc_video_frame(self.format, f0.width, f0.height)?;
            av_frame_copy_props(&mut work, f0);
            let src2_factor = interpolate;
            let src1_factor = self.blend_factor_max - src2_factor;
            let half = self.blend_factor_max >> 1;
            for plane in 0..4 {
                if !f0.plane_exists(plane) || !f1.plane_exists(plane) {
                    break;
                }
                let dst_ls = work.linesize[plane].max(0) as usize;
                let s1_ls = f0.linesize[plane].max(0) as usize;
                let s2_ls = f1.linesize[plane].max(0) as usize;
                let width = self.line_size[plane].max(0) as usize;
                let height = self.height[plane].max(0) as usize;
                let src1 = f0.plane(plane);
                let src2 = f1.plane(plane);
                let dst = work.plane_mut(plane);
                for line in 0..height {
                    for pixel in 0..width {
                        dst[line * dst_ls + pixel] = (((i32::from(src1[line * s1_ls + pixel])
                            * src1_factor)
                            + (i32::from(src2[line * s2_ls + pixel]) * src2_factor)
                            + half)
                            >> 7) as u8;
                    }
                }
            }
            self.work = Some(work);
            return Ok(1);
        }
        Ok(0)
    }

    /// `process_work_frame()`: returns true when `self.work` holds a frame.
    fn process_work_frame(&mut self) -> Result<bool, i32> {
        if self.f1.is_none() {
            return Ok(false);
        }
        if self.f0.is_none() && self.flush == 0 {
            return Ok(false);
        }
        let work_pts = self.start_pts.wrapping_add(av_rescale_q(
            self.n,
            AVRational::new(self.dest_frame_rate.den, self.dest_frame_rate.num),
            self.dest_time_base,
        ));
        if work_pts >= self.pts1 && self.flush == 0 {
            return Ok(false);
        }
        if self.f0.is_none() {
            self.work = self.f1.take();
        } else {
            if work_pts >= self.pts1.wrapping_add(self.delta) && self.flush != 0 {
                return Ok(false);
            }
            let interpolate = av_rescale(
                work_pts - self.pts0,
                i64::from(self.blend_factor_max),
                self.delta,
            );
            let interpolate8 = av_rescale(work_pts - self.pts0, 256, self.delta);
            if interpolate >= i64::from(self.blend_factor_max)
                || interpolate8 > i64::from(self.interp_end)
            {
                self.work = self.f1.clone();
            } else if interpolate <= 0 || interpolate8 < i64::from(self.interp_start) {
                self.work = self.f0.clone();
            } else {
                let ret = self.blend_frames(interpolate as i32)?;
                if ret == 0 {
                    self.work = if interpolate > i64::from(self.blend_factor_max >> 1) {
                        self.f1.clone()
                    } else {
                        self.f0.clone()
                    };
                }
            }
        }
        match self.work.as_mut() {
            Some(w) => w.pts = work_pts,
            None => return Err(ENOMEM),
        }
        self.n += 1;
        Ok(true)
    }
}

impl FilterInstance for FramerateFilter {
    fn name(&self) -> &str {
        "framerate"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        let mut v = Vec::new();
        for name in FRAMERATE_FORMATS8 {
            if let Some(id) = rustmpeg_util::pixfmt::av_pix_fmt_from_name(name) {
                v.push(id);
            }
        }
        v
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut out = self.push_frame(link, frame)?;
        if out.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(out.remove(0))
        }
    }
}

impl StreamFilter for FramerateFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = Vec::new();
        let mut pending = Some(frame);
        loop {
            while self.process_work_frame()? {
                out.push(self.work.take().ok_or(ENOMEM)?);
            }
            let Some(fr) = pending.take() else { break };
            if fr.pts == AV_NOPTS_VALUE {
                continue;
            }
            let pts = av_rescale_q(fr.pts, self.srce_time_base, self.dest_time_base);
            if self.f1.is_some() && pts == self.pts1 {
                continue;
            }
            self.f0 = self.f1.take();
            self.pts0 = self.pts1;
            self.f1 = Some(fr);
            self.pts1 = pts;
            self.delta = self.pts1 - self.pts0;
            self.score = -1.0;
            if self.delta < 0 {
                self.start_pts = self.pts1;
                self.n = 0;
                self.f0 = None;
            }
            if self.start_pts == AV_NOPTS_VALUE {
                self.start_pts = self.pts1;
            }
        }
        Ok(out)
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        let mut out = Vec::new();
        self.flush = 1;
        while self.process_work_frame()? {
            out.push(self.work.take().ok_or(ENOMEM)?);
        }
        Ok(out)
    }
}

// ================================================================== ccfifo
//
// Port of `ccfifo.c` (CEA-708 closed caption FIFO), used by `ccrepack` and
// `bwdif` (`yadif_common.c`).

const CC_BYTES_PER_ENTRY: usize = 3;
const MAX_CC_ELEMENTS: usize = 128;

/// `cc_lookup_vals[]`: frame rate -> (cc_count, 608 tuples).
const CC_LOOKUP_VALS: &[(i32, i32, i32, i32)] = &[
    (15, 1, 40, 4),
    (24, 1, 25, 3),
    (24000, 1001, 25, 3),
    (30, 1, 20, 2),
    (30000, 1001, 20, 2),
    (60, 1, 10, 1),
    (60000, 1001, 10, 1),
];

/// `CCFifo`: two `av_fifo` queues of 3-byte CC entries.
pub struct CCFifo {
    cc_608_fifo: std::collections::VecDeque<[u8; CC_BYTES_PER_ENTRY]>,
    cc_708_fifo: std::collections::VecDeque<[u8; CC_BYTES_PER_ENTRY]>,
    pub framerate: AVRational,
    pub expected_cc_count: i32,
    pub expected_608: i32,
    pub cc_detected: i32,
    pub passthrough: i32,
    passthrough_warning: bool,
}

impl CCFifo {
    /// `ff_ccfifo_init()`.
    pub fn new(framerate: AVRational) -> Self {
        let mut c = Self {
            cc_608_fifo: std::collections::VecDeque::new(),
            cc_708_fifo: std::collections::VecDeque::new(),
            framerate,
            expected_cc_count: 0,
            expected_608: 0,
            cc_detected: 0,
            passthrough: 0,
            passthrough_warning: false,
        };
        for &(num, den, cc_count, num_608) in CC_LOOKUP_VALS {
            if framerate.num == num && framerate.den == den {
                c.expected_cc_count = cc_count;
                c.expected_608 = num_608;
                break;
            }
        }
        if c.expected_608 == 0 {
            c.passthrough = 1;
        }
        c
    }

    /// `ff_ccfifo_uninit()`.
    pub fn uninit(&mut self) {
        self.cc_608_fifo.clear();
        self.cc_708_fifo.clear();
    }

    /// `ff_ccfifo_getoutputsize()`.
    pub fn getoutputsize(&self) -> i32 {
        self.expected_cc_count * CC_BYTES_PER_ENTRY as i32
    }

    /// `ff_ccfifo_injectbytes()`.
    pub fn injectbytes(&mut self, cc_data: &mut [u8], len: usize) -> i32 {
        if self.passthrough != 0 {
            return 0;
        }
        if len < self.getoutputsize() as usize {
            return EINVAL;
        }
        let mut cc_filled = 0usize;
        let cc_608_tuples = (self.expected_608 as usize).min(self.cc_608_fifo.len());
        for i in 0..cc_608_tuples {
            let t = self.cc_608_fifo.pop_front().unwrap();
            cc_data[i * 3..i * 3 + 3].copy_from_slice(&t);
        }
        cc_filled += cc_608_tuples;

        let want = (self.expected_cc_count as usize).saturating_sub(cc_filled);
        let cc_708_tuples = want.min(self.cc_708_fifo.len());
        for i in 0..cc_708_tuples {
            let t = self.cc_708_fifo.pop_front().unwrap();
            let o = (cc_filled + i) * 3;
            cc_data[o..o + 3].copy_from_slice(&t);
        }
        cc_filled += cc_708_tuples;

        while cc_filled < self.expected_cc_count as usize {
            cc_data[cc_filled * 3] = 0xfa;
            cc_data[cc_filled * 3 + 1] = 0x00;
            cc_data[cc_filled * 3 + 2] = 0x00;
            cc_filled += 1;
        }
        0
    }

    /// `ff_ccfifo_inject()`.
    pub fn inject(&mut self, frame: &mut AVFrame) -> i32 {
        if self.passthrough == 1 || self.cc_detected == 0 {
            return 0;
        }
        let size = self.getoutputsize() as usize;
        let mut data = vec![0u8; size];
        let ret = self.injectbytes(&mut data, size);
        if ret < 0 {
            av_frame_remove_side_data(frame, AV_FRAME_DATA_A53_CC);
            return ret;
        }
        if let Some(sd) = av_frame_new_side_data(frame, AV_FRAME_DATA_A53_CC, size) {
            sd.buf.as_mut_slice()[..size].copy_from_slice(&data);
        }
        0
    }

    /// `ff_ccfifo_extractbytes()`.
    pub fn extractbytes(&mut self, cc_bytes: &[u8], len: usize) -> i32 {
        let cc_count = len / CC_BYTES_PER_ENTRY;
        if self.passthrough == 1 {
            if !self.passthrough_warning {
                self.passthrough_warning = true;
            }
            return 0;
        }
        self.cc_detected = 1;
        for i in 0..cc_count {
            let b = &cc_bytes[CC_BYTES_PER_ENTRY * i..CC_BYTES_PER_ENTRY * i + CC_BYTES_PER_ENTRY];
            let cc_valid = (b[0] & 0x04) >> 2;
            let cc_type = b[0] & 0x03;
            if cc_type == 0x00 || cc_type == 0x01 {
                if self.cc_608_fifo.len() < MAX_CC_ELEMENTS {
                    self.cc_608_fifo.push_back([b[0], b[1], b[2]]);
                }
            } else if cc_valid != 0
                && (cc_type == 0x02 || cc_type == 0x03)
                && self.cc_708_fifo.len() < MAX_CC_ELEMENTS
            {
                self.cc_708_fifo.push_back([b[0], b[1], b[2]]);
            }
        }
        0
    }

    /// `ff_ccfifo_extract()`.
    pub fn extract(&mut self, frame: &mut AVFrame) {
        let a53 = AV_FRAME_DATA_A53_CC;
        if let Some(sd) = av_frame_get_side_data(frame, a53) {
            let data = sd.data().to_vec();
            let len = data.len();
            self.extractbytes(&data, len);
            if self.passthrough == 0 {
                av_frame_remove_side_data(frame, a53);
            }
        }
    }
}

/// `vf_ccrepack.c`: repack CEA-708 caption metadata.
pub struct CcRepackFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// Input frame rate (`AVFilterLink.frame_rate`, absent from [`Link`]).
    pub frame_rate: AVRational,
    fifo: CCFifo,
    configured: bool,
}

impl CcRepackFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            frame_rate: AVRational::new(0, 1),
            fifo: CCFifo::new(AVRational::new(0, 1)),
            configured: false,
        });
        walk_opts(args, &[], |_key, _val| Err(EINVAL))?;
        Ok(s)
    }

    /// The CC FIFO state (for tests).
    pub fn fifo(&self) -> &CCFifo {
        &self.fifo
    }
}

impl FilterInstance for CcRepackFilter {
    fn name(&self) -> &str {
        "ccrepack"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, _link: &Link) -> Result<(), i32> {
        self.fifo = CCFifo::new(self.frame_rate);
        self.configured = true;
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        self.fifo.extract(&mut frame);
        self.fifo.inject(&mut frame);
        Ok(frame)
    }
}

// ====================================================================== qp
//
// Port of `vf_qp.c`. Metadata-only: attaches AVVideoEncParams.

/// `AVVideoEncParams` byte layout on x86-64 (`offsetof(TestStruct, b)`).
const VEP_HEADER_SIZE: usize = 64;
const VBP_SIZE: usize = 20;
const VEP_NB_BLOCKS: usize = 0;
const VEP_BLOCKS_OFFSET: usize = 8;
const VEP_BLOCK_SIZE: usize = 16;
const VEP_TYPE: usize = 24;
const VEP_QP: usize = 28;
const VBP_DELTA_QP: usize = 16;
const AV_VIDEO_ENC_PARAMS_MPEG2: i32 = 2;

fn rd_u32(d: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(d[off..off + 4].try_into().unwrap())
}
fn rd_i32(d: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(d[off..off + 4].try_into().unwrap())
}
fn rd_u64(d: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(d[off..off + 8].try_into().unwrap())
}
fn wr_i32(d: &mut [u8], off: usize, v: i32) {
    d[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn wr_u32(d: &mut [u8], off: usize, v: u32) {
    d[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn wr_u64(d: &mut [u8], off: usize, v: u64) {
    d[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

/// `lrintf()` (round to nearest, ties to even) truncated into `int8_t`.
fn lrintf_i8(v: f64) -> i8 {
    (v as f32).round_ties_even() as i64 as i8
}

/// `lrintf()` truncated into `int32_t`.
fn lrintf_i32(v: f64) -> i32 {
    (v as f32).round_ties_even() as i64 as i32
}

/// `vf_qp.c` (metadata-only).
pub struct QpFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `qp` expression (default NULL).
    pub qp_expr_str: Option<String>,
    lut: [i8; 257],
    h: i32,
    qstride: i32,
    evaluate_per_mb: bool,
    configured: bool,
}

impl QpFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            qp_expr_str: None,
            lut: [0; 257],
            h: 0,
            qstride: 0,
            evaluate_per_mb: false,
            configured: false,
        });
        walk_opts(args, &["qp"], |key, val| {
            match key {
                "qp" => {
                    let v = strip_quotes(val);
                    if v.is_empty() {
                        s.qp_expr_str = None;
                    } else {
                        s.qp_expr_str = Some(v);
                    }
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// The 257-entry QP lookup table (`lut[i + 129]` for QP `i`).
    pub fn qp_lut(&self) -> &[i8; 257] {
        &self.lut
    }

    /// Whether the expression uses `x`/`y` (per-macroblock evaluation).
    pub fn evaluate_per_mb(&self) -> bool {
        self.evaluate_per_mb
    }
}

impl FilterInstance for QpFilter {
    fn name(&self) -> &str {
        "qp"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let expr_str = match &self.qp_expr_str {
            Some(s) => s.clone(),
            None => {
                self.configured = true;
                return Ok(());
            }
        };
        self.h = (link.h + 15) >> 4;
        self.qstride = (link.w + 15) >> 4;
        const VAR_NAMES: &[&str] = &["known", "qp", "x", "y", "w", "h"];
        let mut e = av_expr_parse(&expr_str, VAR_NAMES, &[], &[], &[], &[])?;
        for i in -129..128 {
            let var_values = [
                f64::from(i32::from(i != -129)),
                f64::from(i),
                f64::NAN,
                f64::NAN,
                f64::from(self.qstride),
                f64::from(self.h),
                0.0,
            ];
            let temp_val = av_expr_eval(&mut e, &var_values, &mut ());
            if temp_val.is_nan() {
                if expr_str.contains('x') || expr_str.contains('y') {
                    self.evaluate_per_mb = true;
                } else {
                    return Err(EINVAL);
                }
            }
            self.lut[(i + 129) as usize] = if temp_val.is_nan() {
                // C: lrintf(NaN) is undefined; only reachable on the per-MB
                // path, where the table entry is never used.
                0
            } else {
                lrintf_i8(temp_val)
            };
        }
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let Some(expr_str) = self.qp_expr_str.clone() else {
            return Ok(frame);
        };

        let sd_in = av_frame_get_side_data(&frame, AV_FRAME_DATA_VIDEO_ENC_PARAMS).cloned();
        let mut in_qp_global: i8 = 0;
        let mut par_in: Option<Vec<u8>> = None;
        if let Some(sd) = &sd_in {
            if sd.size() >= VEP_HEADER_SIZE {
                let data = sd.data();
                if rd_i32(data, VEP_TYPE) == AV_VIDEO_ENC_PARAMS_MPEG2
                    && (rd_u32(data, VEP_NB_BLOCKS) as i32 == self.h * self.qstride
                        || rd_u32(data, VEP_NB_BLOCKS) == 0)
                {
                    in_qp_global = rd_i32(data, VEP_QP) as i8;
                    if rd_u32(data, VEP_NB_BLOCKS) == 0 {
                        par_in = None;
                    } else {
                        par_in = Some(data.to_vec());
                    }
                }
            }
        }

        let mut out = av_frame_clone(&frame).ok_or(ENOMEM)?;
        let nb_blocks = if self.evaluate_per_mb || sd_in.is_some() {
            (self.h * self.qstride) as u32
        } else {
            0
        };
        let size = VEP_HEADER_SIZE + VBP_SIZE * nb_blocks as usize;
        let data = match av_frame_new_side_data(&mut out, AV_FRAME_DATA_VIDEO_ENC_PARAMS, size) {
            Some(sd) => sd.buf.as_mut_slice(),
            None => return Err(ENOMEM),
        };
        wr_u32(data, VEP_NB_BLOCKS, nb_blocks);
        wr_u64(data, VEP_BLOCKS_OFFSET, VEP_HEADER_SIZE as u64);
        wr_u64(data, VEP_BLOCK_SIZE, VBP_SIZE as u64);
        wr_i32(data, VEP_TYPE, AV_VIDEO_ENC_PARAMS_MPEG2);

        // BLOCK_QP_DELTA(block_idx) from the accepted input table.
        let block_delta = |idx: usize| -> i32 {
            match &par_in {
                Some(p) => {
                    let off = rd_u64(p, VEP_BLOCKS_OFFSET) as usize
                        + idx * rd_u64(p, VEP_BLOCK_SIZE) as usize
                        + VBP_DELTA_QP;
                    rd_i32(p, off)
                }
                None => 0,
            }
        };

        if self.evaluate_per_mb {
            const VAR_NAMES: &[&str] = &["known", "qp", "x", "y", "w", "h"];
            for y in 0..self.h {
                for x in 0..self.qstride {
                    let block_idx = (y * self.qstride + x) as usize;
                    let qp = if sd_in.is_some() {
                        f64::from(in_qp_global) + f64::from(block_delta(block_idx))
                    } else {
                        f64::NAN
                    };
                    let var_values = [
                        f64::from(i32::from(sd_in.is_some())),
                        qp,
                        f64::from(x),
                        f64::from(y),
                        f64::from(self.qstride),
                        f64::from(self.h),
                        0.0,
                    ];
                    let temp_val = rustmpeg_util::av_expr_parse_and_eval(
                        &expr_str,
                        VAR_NAMES,
                        &var_values,
                        &[],
                        &[],
                        &[],
                        &[],
                        &mut (),
                    )?;
                    let off = VEP_HEADER_SIZE + block_idx * VBP_SIZE + VBP_DELTA_QP;
                    wr_i32(data, off, lrintf_i32(temp_val));
                }
            }
        } else if sd_in.is_some() {
            for y in 0..self.h {
                for x in 0..self.qstride {
                    let block_idx = (y * self.qstride + x) as usize;
                    let q = (in_qp_global.wrapping_add(block_delta(block_idx) as i8)) as i32;
                    let off = VEP_HEADER_SIZE + block_idx * VBP_SIZE + VBP_DELTA_QP;
                    wr_i32(data, off, i32::from(self.lut[(129 + q) as usize]));
                }
            }
        } else {
            wr_i32(data, VEP_QP, i32::from(self.lut[0]));
        }

        Ok(out)
    }
}

// ==================================================================== bwdif
//
// Port of `vf_bwdif.c` + `bwdifdsp.c` + `yadif_common.c` (8-bit scalar).

const BWDIF_FORMATS8: &[&str] = &[
    "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj411p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuva420p", "yuva422p", "yuva444p", "gbrp", "gbrap",
    "gray",
];

const YADIF_FIELD_BACK_END: i32 = -1;
const YADIF_FIELD_END: i32 = 0;
const YADIF_FIELD_NORMAL: i32 = 1;

// BBC PH-2071 (Weston 3 Field Deinterlacer) coefficients from bwdifdsp.c.
const COEF_LF: [i64; 2] = [4309, 213];
const COEF_HF: [i64; 3] = [5570, 3801, 1016];
const COEF_SP: [i64; 2] = [5077, 981];

/// `FILTER_INTRA()`.
fn bwdif_filter_intra(
    dst: &mut [u8],
    dst_base: usize,
    cur: &[u8],
    src_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs3: isize,
    mrefs3: isize,
    clip_max: i32,
) {
    for x in 0..w {
        let interpol = (COEF_SP[0]
            * i64::from(at(cur, src_base + x, mrefs) + at(cur, src_base + x, prefs))
            - COEF_SP[1]
                * i64::from(at(cur, src_base + x, mrefs3) + at(cur, src_base + x, prefs3)))
            >> 13;
        dst[dst_base + x] = av_clip(interpol as i32, 0, clip_max) as u8;
    }
}

/// Common `FILTER1()` prologue shared by line/edge.
#[inline]
fn bwdif_temporal(
    prev: &[u8],
    cur: &[u8],
    next: &[u8],
    prev2: &[u8],
    next2: &[u8],
    base: usize,
    x: usize,
    prefs: isize,
    mrefs: isize,
) -> (i32, i32, i32, i32, i32) {
    let c = at(cur, base + x, mrefs);
    let e = at(cur, base + x, prefs);
    let d = (at(prev2, base + x, 0) + at(next2, base + x, 0)) >> 1;
    let temporal_diff0 = (at(prev2, base + x, 0) - at(next2, base + x, 0)).abs();
    let temporal_diff1 =
        ((at(prev, base + x, mrefs) - c).abs() + (at(prev, base + x, prefs) - e).abs()) >> 1;
    let temporal_diff2 =
        ((at(next, base + x, mrefs) - c).abs() + (at(next, base + x, prefs) - e).abs()) >> 1;
    let diff = temporal_diff0 >> 1;
    let diff = diff.max(temporal_diff1).max(temporal_diff2);
    (c, e, d, diff, temporal_diff0)
}

/// `FILTER_LINE()` of `ff_bwdif_filter_line_c`.
fn bwdif_filter_line(
    dst: &mut [u8],
    dst_base: usize,
    prev: &[u8],
    cur: &[u8],
    next: &[u8],
    src_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs2: isize,
    mrefs2: isize,
    prefs3: isize,
    mrefs3: isize,
    prefs4: isize,
    mrefs4: isize,
    parity: bool,
    clip_max: i32,
) {
    let (prev2, next2) = if parity { (prev, cur) } else { (cur, next) };
    for x in 0..w {
        let (c, e, d, diff0, temporal_diff0) =
            bwdif_temporal(prev, cur, next, prev2, next2, src_base, x, prefs, mrefs);
        // FILTER1(): `if (!diff) { dst[0] = d; } else { ... }`.
        if diff0 == 0 {
            dst[dst_base + x] = d as u8;
            continue;
        }
        let mut diff = diff0;
        // SPAT_CHECK()
        let b = ((at(prev2, src_base + x, mrefs2) + at(next2, src_base + x, mrefs2)) >> 1) - c;
        let f = ((at(prev2, src_base + x, prefs2) + at(next2, src_base + x, prefs2)) >> 1) - e;
        let dc = d - c;
        let de = d - e;
        let max = de.max(dc).max(b.min(f));
        let min = de.min(dc).min(b.max(f));
        diff = diff.max(min).max(-max);

        let interpol = if (c - e).abs() > temporal_diff0 {
            let p = i64::from(at(prev2, src_base + x, 0) + at(next2, src_base + x, 0));
            let q = i64::from(
                at(prev2, src_base + x, mrefs2)
                    + at(next2, src_base + x, mrefs2)
                    + at(prev2, src_base + x, prefs2)
                    + at(next2, src_base + x, prefs2),
            );
            let r = i64::from(
                at(prev2, src_base + x, mrefs4)
                    + at(next2, src_base + x, mrefs4)
                    + at(prev2, src_base + x, prefs4)
                    + at(next2, src_base + x, prefs4),
            );
            let a = i64::from(at(cur, src_base + x, mrefs3) + at(cur, src_base + x, prefs3));
            (((COEF_HF[0] * p - COEF_HF[1] * q + COEF_HF[2] * r) >> 2)
                + COEF_LF[0] * i64::from(c + e)
                - COEF_LF[1] * a)
                >> 13
        } else {
            (COEF_SP[0] * i64::from(c + e)
                - COEF_SP[1]
                    * i64::from(at(cur, src_base + x, mrefs3) + at(cur, src_base + x, prefs3)))
                >> 13
        };
        let interpol = if interpol > i64::from(d + diff) {
            d + diff
        } else if interpol < i64::from(d - diff) {
            d - diff
        } else {
            interpol as i32
        };
        dst[dst_base + x] = av_clip(interpol, 0, clip_max) as u8;
    }
}

/// `FILTER_EDGE()` of `ff_bwdif_filter_edge_c`.
fn bwdif_filter_edge(
    dst: &mut [u8],
    dst_base: usize,
    prev: &[u8],
    cur: &[u8],
    next: &[u8],
    src_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    prefs2: isize,
    mrefs2: isize,
    parity: bool,
    clip_max: i32,
    spat: i32,
) {
    let (prev2, next2) = if parity { (prev, cur) } else { (cur, next) };
    for x in 0..w {
        let (c, e, d, diff0, _temporal_diff0) =
            bwdif_temporal(prev, cur, next, prev2, next2, src_base, x, prefs, mrefs);
        // FILTER1(): `if (!diff) { dst[0] = d; } else { ... }`.
        if diff0 == 0 {
            dst[dst_base + x] = d as u8;
            continue;
        }
        let mut diff = diff0;
        if spat != 0 {
            let b = ((at(prev2, src_base + x, mrefs2) + at(next2, src_base + x, mrefs2)) >> 1) - c;
            let f = ((at(prev2, src_base + x, prefs2) + at(next2, src_base + x, prefs2)) >> 1) - e;
            let dc = d - c;
            let de = d - e;
            let max = de.max(dc).max(b.min(f));
            let min = de.min(dc).min(b.max(f));
            diff = diff.max(min).max(-max);
        }
        let mut interpol = (c + e) >> 1;
        if interpol > d + diff {
            interpol = d + diff;
        } else if interpol < d - diff {
            interpol = d - diff;
        }
        dst[dst_base + x] = av_clip(interpol, 0, clip_max) as u8;
    }
}

/// `vf_bwdif.c` (8-bit paths).
pub struct BwdifFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `mode` (0..1, default `send_field`).
    pub mode: i32,
    /// `parity` (-1..1, default `auto`).
    pub parity: i32,
    /// `deint` (0..1, default `all`).
    pub deint: i32,
    /// Input frame rate (`AVFilterLink.frame_rate`, absent from [`Link`]).
    pub frame_rate: AVRational,
    prev: Option<AVFrame>,
    cur: Option<AVFrame>,
    next: Option<AVFrame>,
    out: Option<AVFrame>,
    frame_pending: bool,
    eof: bool,
    pts_multiplier: i32,
    current_field: i32,
    cc_fifo: CCFifo,
    format: i32,
    configured: bool,
}

impl BwdifFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: 1,
            parity: -1,
            deint: 0,
            frame_rate: AVRational::new(0, 1),
            prev: None,
            cur: None,
            next: None,
            out: None,
            frame_pending: false,
            eof: false,
            pts_multiplier: 1,
            current_field: YADIF_FIELD_NORMAL,
            cc_fifo: CCFifo::new(AVRational::new(0, 1)),
            format: -1,
            configured: false,
        });
        walk_opts(args, &["mode", "parity", "deint"], |key, val| {
            match key {
                "mode" => {
                    s.mode =
                        parse_int_named(val, &[("send_frame", 0), ("send_field", 1)], 0.0, 1.0)?
                            as i32;
                }
                "parity" => {
                    s.parity =
                        parse_int_named(val, &[("tff", 0), ("bff", 1), ("auto", -1)], -1.0, 1.0)?
                            as i32;
                }
                "deint" => {
                    s.deint =
                        parse_int_named(val, &[("all", 0), ("interlaced", 1)], 0.0, 1.0)? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_output()` (`ff_yadif_config_output_common` + format check).
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, BWDIF_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;
        if link.w < 3 || link.h < 3 {
            return Err(EINVAL);
        }
        if ceil_rshift(link.w, desc.log2_chroma_w) < 3
            || ceil_rshift(link.h, desc.log2_chroma_h) < 4
        {
            return Err(EINVAL);
        }
        let (_, _, exact) = av_reduce(
            i64::from(link.time_base.num),
            i64::from(link.time_base.den) * 2,
            i64::from(i32::MAX),
        );
        self.pts_multiplier = if exact != 0 { 2 } else { 1 };
        let out_rate = if self.mode & 1 != 0 {
            AVRational::new(self.frame_rate.num * 2, self.frame_rate.den)
        } else {
            self.frame_rate
        };
        self.cc_fifo = CCFifo::new(out_rate);
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `filter_slice()`: one job spans every row (`filter_threads 1`).
    fn filter_frame_pixels(&self, dst: &mut AVFrame, parity: i32, tff: i32) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let cur_frame = self.cur.as_ref().ok_or(EINVAL)?;
        let prev_frame = self.prev.as_ref().ok_or(EINVAL)?;
        let next_frame = self.next.as_ref().ok_or(EINVAL)?;
        for plane in 0..desc.nb_components.max(0) as usize {
            let (w, h) = if plane == 1 || plane == 2 {
                (
                    ceil_rshift(dst.width, desc.log2_chroma_w) as usize,
                    ceil_rshift(dst.height, desc.log2_chroma_h) as usize,
                )
            } else {
                (dst.width.max(0) as usize, dst.height.max(0) as usize)
            };
            let refs = cur_frame.linesize[plane];
            if refs < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let refs = refs as isize;
            let dst_ls = dst.linesize[plane].max(0) as usize;
            let clip_max = (1 << desc.comp[plane].depth) - 1;
            let prev_plane = prev_frame.plane(plane);
            let cur_plane = cur_frame.plane(plane);
            let next_plane = next_frame.plane(plane);
            let dst_plane = dst.plane_mut(plane);
            for y in 0..h {
                if ((y as i32) ^ parity) & 1 != 0 {
                    let src_base = y * refs as usize;
                    let dst_base = y * dst_ls;
                    if self.current_field == YADIF_FIELD_END {
                        let mrefs3 = if y > 2 { -3 * refs } else { refs };
                        let prefs3 = if y + 3 < h { 3 * refs } else { -refs };
                        bwdif_filter_intra(
                            &mut dst_plane[dst_base..],
                            0,
                            &cur_plane,
                            src_base,
                            w,
                            if y + 1 < h { refs } else { -refs },
                            if y > 0 { -refs } else { refs },
                            prefs3,
                            mrefs3,
                            clip_max,
                        );
                    } else if y < 4 || y + 5 > h {
                        bwdif_filter_edge(
                            &mut dst_plane[dst_base..],
                            0,
                            &prev_plane,
                            &cur_plane,
                            &next_plane,
                            src_base,
                            w,
                            if y + 1 < h { refs } else { -refs },
                            if y > 0 { -refs } else { refs },
                            refs << 1,
                            -(refs << 1),
                            (parity ^ tff) != 0,
                            clip_max,
                            i32::from(!(y < 2 || y + 3 > h)),
                        );
                    } else {
                        bwdif_filter_line(
                            &mut dst_plane[dst_base..],
                            0,
                            &prev_plane,
                            &cur_plane,
                            &next_plane,
                            src_base,
                            w,
                            refs,
                            -refs,
                            refs << 1,
                            -(refs << 1),
                            3 * refs,
                            -3 * refs,
                            refs << 2,
                            -(refs << 2),
                            (parity ^ tff) != 0,
                            clip_max,
                        );
                    }
                } else {
                    let ls = refs as usize;
                    let n = w;
                    dst_plane[y * dst_ls..y * dst_ls + n]
                        .copy_from_slice(&cur_plane[y * ls..y * ls + n]);
                }
            }
        }
        Ok(())
    }

    /// `filter()`: process every plane.
    fn filter(&self, dst: &mut AVFrame, parity: i32, tff: i32) -> Result<(), i32> {
        self.filter_frame_pixels(dst, parity, tff)
    }

    /// `return_frame()`: emit one frame.
    fn return_frame(&mut self, link: &Link, is_second: bool) -> Result<AVFrame, i32> {
        let cur = self.cur.as_ref().ok_or(EINVAL)?;
        let tff = if self.parity == -1 {
            if cur.flags & AV_FRAME_FLAG_INTERLACED != 0 {
                i32::from(cur.flags & AV_FRAME_FLAG_TOP_FIELD_FIRST != 0)
            } else {
                1
            }
        } else {
            self.parity ^ 1
        };
        if is_second {
            let mut o = alloc_video_frame(self.format, link.w, link.h)?;
            av_frame_copy_props(&mut o, cur);
            o.flags &= !AV_FRAME_FLAG_INTERLACED;
            if self.current_field == YADIF_FIELD_BACK_END {
                self.current_field = YADIF_FIELD_END;
            }
            self.out = Some(o);
        }
        let mut o = self.out.take().ok_or(EINVAL)?;
        self.filter(&mut o, tff ^ i32::from(!is_second), tff)?;
        if is_second {
            let cur_pts = self.cur.as_ref().ok_or(EINVAL)?.pts;
            let next_pts = self.next.as_ref().ok_or(EINVAL)?.pts;
            if next_pts != AV_NOPTS_VALUE && cur_pts != AV_NOPTS_VALUE {
                o.pts = cur_pts.wrapping_add(next_pts);
                if self.pts_multiplier == 1 {
                    o.pts >>= 1;
                    o.duration >>= 1;
                }
            } else {
                o.pts = AV_NOPTS_VALUE;
            }
        }
        self.cc_fifo.inject(&mut o);
        self.frame_pending = (self.mode & 1) != 0 && !is_second;
        if self.current_field == YADIF_FIELD_END {
            self.current_field = YADIF_FIELD_NORMAL;
        }
        Ok(o)
    }

    /// `ff_yadif_filter_frame()`: may emit up to two frames.
    fn feed(&mut self, link: &Link, mut frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = Vec::new();
        self.cc_fifo.extract(&mut frame);
        if self.frame_pending {
            out.push(self.return_frame(link, true)?);
        }

        self.prev = self.cur.take();
        self.cur = self.next.take();
        self.next = Some(frame);

        if self.cur.is_none() {
            self.cur = self.next.clone();
            self.current_field = YADIF_FIELD_END;
        }

        let nb_components = av_pix_fmt_desc_get(self.format)
            .map(|d| d.nb_components.max(0) as usize)
            .ok_or(AVERROR_INVALIDDATA)?;
        if bwdif_checkstride(
            self.next.as_ref().ok_or(EINVAL)?,
            self.cur.as_ref().ok_or(EINVAL)?,
            nb_components,
        ) {
            bwdif_fixstride(self.next.as_mut().ok_or(EINVAL)?)?;
        }
        if bwdif_checkstride(
            self.next.as_ref().ok_or(EINVAL)?,
            self.cur.as_ref().ok_or(EINVAL)?,
            nb_components,
        ) {
            bwdif_fixstride(self.cur.as_mut().ok_or(EINVAL)?)?;
        }
        if let Some(prev) = self.prev.as_mut() {
            if bwdif_checkstride(self.next.as_ref().ok_or(EINVAL)?, prev, nb_components) {
                bwdif_fixstride(prev)?;
            }
        }
        {
            let next = self.next.as_ref().ok_or(EINVAL)?;
            let cur = self.cur.as_ref().ok_or(EINVAL)?;
            let bad_prev = match &self.prev {
                Some(p) => bwdif_checkstride(next, p, nb_components),
                None => false,
            };
            if bwdif_checkstride(next, cur, nb_components) || bad_prev {
                return Err(-1);
            }
        }

        if self.prev.is_none() {
            return Ok(out);
        }

        let deint_passthrough = (self.deint != 0
            && self.cur.as_ref().ok_or(EINVAL)?.flags & AV_FRAME_FLAG_INTERLACED == 0)
            || (self.deint != 0
                && self.prev.as_ref().ok_or(EINVAL)?.flags & AV_FRAME_FLAG_INTERLACED == 0
                && self.prev.as_ref().ok_or(EINVAL)?.repeat_pict != 0)
            || (self.deint != 0
                && self.next.as_ref().ok_or(EINVAL)?.flags & AV_FRAME_FLAG_INTERLACED == 0
                && self.next.as_ref().ok_or(EINVAL)?.repeat_pict != 0);
        if deint_passthrough {
            let mut o = self.cur.clone().ok_or(EINVAL)?;
            self.prev = None;
            if o.pts != AV_NOPTS_VALUE {
                o.pts *= i64::from(self.pts_multiplier);
            }
            o.duration *= i64::from(self.pts_multiplier);
            self.cc_fifo.inject(&mut o);
            out.push(o);
            return Ok(out);
        }

        let mut o = alloc_video_frame(self.format, link.w, link.h)?;
        av_frame_copy_props(&mut o, self.cur.as_ref().ok_or(EINVAL)?);
        o.flags &= !AV_FRAME_FLAG_INTERLACED;
        if o.pts != AV_NOPTS_VALUE {
            o.pts *= i64::from(self.pts_multiplier);
        }
        if self.mode & 1 == 0 {
            o.duration *= i64::from(self.pts_multiplier);
        } else if self.pts_multiplier == 1 {
            o.duration >>= 1;
        }
        self.out = Some(o);
        out.push(self.return_frame(link, false)?);
        Ok(out)
    }
}

/// `checkstride()` of `yadif_common.c`.
fn bwdif_checkstride(f: &AVFrame, g: &AVFrame, nb_components: usize) -> bool {
    for i in 0..nb_components {
        if f.linesize[i] != g.linesize[i] {
            return true;
        }
    }
    false
}

/// `fixstride()`: reallocate with tight linesizes and copy the active
/// pixels (upstream reallocates with the default aligned allocator).
fn bwdif_fixstride(f: &mut AVFrame) -> Result<(), i32> {
    let mut dst = alloc_video_frame(f.format, f.width, f.height)?;
    av_frame_copy_props(&mut dst, f);
    let desc = av_pix_fmt_desc_get(f.format).ok_or(AVERROR_INVALIDDATA)?;
    let active = av_image_fill_linesizes(f.format, f.width).map_err(|_| AVERROR_INVALIDDATA)?;
    for p in 0..plane_count(&desc) {
        let (_, ph) = plane_dims(&desc, f.width, f.height, p);
        let src_ls = f.linesize[p];
        let dst_ls = dst.linesize[p];
        if src_ls < 0 || dst_ls < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let n = active[p].max(0) as usize;
        let src = f.plane(p);
        let d = dst.plane_mut(p);
        for y in 0..ph {
            d[y * dst_ls as usize..y * dst_ls as usize + n]
                .copy_from_slice(&src[y * src_ls as usize..y * src_ls as usize + n]);
        }
    }
    *f = dst;
    Ok(())
}

impl FilterInstance for BwdifFilter {
    fn name(&self) -> &str {
        "bwdif"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        let mut v = Vec::new();
        for name in BWDIF_FORMATS8 {
            if let Some(id) = rustmpeg_util::pixfmt::av_pix_fmt_from_name(name) {
                v.push(id);
            }
        }
        v
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        match self.feed(link, frame)?.into_iter().next() {
            Some(f) => Ok(f),
            None => Err(EAGAIN),
        }
    }
}

impl StreamFilter for BwdifFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.feed(link, frame)
    }

    /// `ff_yadif_request_frame()` drain.
    fn flush(&mut self, link: &Link) -> Result<Vec<AVFrame>, i32> {
        let mut out = Vec::new();
        loop {
            if self.frame_pending {
                out.push(self.return_frame(link, true)?);
                continue;
            }
            if self.eof {
                break;
            }
            if self.cur.is_none() {
                self.eof = true;
                break;
            }
            let mut next = self.next.clone().ok_or(EINVAL)?;
            self.current_field = YADIF_FIELD_BACK_END;
            next.pts = next
                .pts
                .wrapping_mul(2)
                .wrapping_sub(self.cur.as_ref().ok_or(EINVAL)?.pts);
            out.extend(self.feed(link, next)?);
            self.eof = true;
        }
        Ok(out)
    }
}

// ================================================================= factory

fn split_spec(spec: &str) -> (&str, &str) {
    match spec.split_once('=') {
        Some((n, a)) => (n.trim(), a),
        None => (spec.trim(), ""),
    }
}

/// Factory for this batch (graph / [`FilterInstance`] path).
pub fn create_filter(spec: &str) -> Result<Box<dyn FilterInstance>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "nlmeans" => Ok(NLMeansFilter::parse(args)? as Box<dyn FilterInstance>),
        "qp" => Ok(QpFilter::parse(args)? as Box<dyn FilterInstance>),
        "ccrepack" => Ok(CcRepackFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

/// Factory returning the exact-mirror streaming interface.
pub fn create_stream_filter(spec: &str) -> Result<Box<dyn StreamFilter>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "framerate" => Ok(FramerateFilter::parse(args)? as Box<dyn StreamFilter>),
        "bwdif" => Ok(BwdifFilter::parse(args)? as Box<dyn StreamFilter>),
        _ => Err(EINVAL),
    }
}
