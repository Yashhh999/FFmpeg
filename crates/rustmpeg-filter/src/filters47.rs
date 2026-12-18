//! Filter batch 47: feedback, codecview, mestimate, minterpolate and format
//! (wave-123).
//!
//! Clean-room ports of `libavfilter/vf_feedback.c`,
//! `libavfilter/vf_codecview.c` (+ `libavfilter/qp_table.c`),
//! `libavfilter/vf_mestimate.c` (+ `libavfilter/motion_estimation.c`),
//! `libavfilter/vf_minterpolate.c` (+ `libavfilter/motion_estimation.c`,
//! `libavfilter/scene_sad.c`) and `libavfilter/vf_format.c` against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes every filter (`feedback`, `codecview`,
//! `mestimate`, `minterpolate`, `format`/`noformat`). None needs a GPU, an
//! external library, a neural-network backend or the libavutil FFT, and all
//! are deterministic scalar C once `-cpuflags 0` disables SIMD.
//! `vf_detelecine.c` is a documented reject in `.rustmpeg/JOURNAL.md`
//! ("detelecine 9.1 is not oracle-stable") and was not picked.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `feedback`:
//!   - `x`, `y` (int, default 0, range 0..INT_MAX) top-left crop position.
//!   - `w`, `h` (int, default 0, range 0..INT_MAX) crop size.
//!   - Positional: `x y w h`.
//! * `codecview`:
//!   - `mv` (flags, default 0, unit `mv`): `pf`=1, `bf`=2, `bb`=4.
//!   - `qp` (bool, default 0).
//!   - `mv_type` / `mvt` (flags, default 0, unit `mv_type`): `fp`=1, `bp`=2.
//!   - `frame_type` / `ft` (flags, default 0, unit `frame_type`):
//!     `if`=1, `pf`=2, `bf`=4.
//!   - `block` (bool, default 0).
//!   - Positional: `mv qp mv_type frame_type block`.
//! * `mestimate`:
//!   - `method` (int, default `esa` 1, range 1..9, unit `method`):
//!     `esa`/`tss`/`tdls`/`ntss`/`fss`/`ds`/`hexbs`/`epzs`/`umh`.
//!   - `mb_size` (int, default 16, range 8..INT_MAX; rounded up to a power
//!     of two by `av_ceil_log2_c`).
//!   - `search_param` (int, default 7, range 4..INT_MAX).
//!   - Positional: `method mb_size search_param`.
//! * `minterpolate`:
//!   - `fps` (video rate, default `60`).
//!   - `mi_mode` (int, default `mci` 2, range 0..2): `dup`/`blend`/`mci`.
//!   - `mc_mode` (int, default `obmc` 0, range 0..1): `obmc`/`aobmc`.
//!   - `me_mode` (int, default `bilat` 1, range 0..1): `bidir`/`bilat`.
//!   - `me` (int, default `epzs` 8, range 1..9): the shared ME methods.
//!   - `mb_size` (int, default 16, range 4..16).
//!   - `search_param` (int, default 32, range 4..INT_MAX).
//!   - `vsbmc` (int, default 0, range 0..1).
//!   - `scd` (int, default `fdiff` 1, range 0..1, unit `scene`):
//!     `none`/`fdiff`.
//!   - `scd_threshold` (double, default 10, range 0..100).
//!   - Positional: `fps mi_mode mc_mode me_mode me mb_size search_param
//!     vsbmc scd scd_threshold`.
//! * `format` / `noformat`:
//!   - `pix_fmts`, `color_spaces`, `color_ranges`, `alpha_modes`,
//!     `chroma_locations` (string, `|`-separated lists; names from
//!     `libavutil/pixdesc.c` or numeric).
//!   - Positional: the table order above.
//!
//! Numeric option values use the C `av_expr_parse_and_eval` path with the
//! constants `default`/`max`/`min`/`none`/`all` (and named unit constants),
//! then the `write_number()` conversions (`llrint` for integers, a float
//! cast for floats).
//!
//! # Pixel formats
//!
//! The exact upstream `pix_fmts[]` lists are reproduced as name constants
//! (`MESTIMATE_FORMATS`, `MINTERPOLATE_FORMATS`). `feedback` accepts
//! `ff_formats_pixdesc_filter(0, BITSTREAM|HWACCEL|PAL)` (`software_pix_fmts()`),
//! `codecview` is `FILTER_SINGLE_PIXFMT(AV_PIX_FMT_YUV420P)` and
//! `format`/`noformat` accept whatever the option lists select
//! (`all_video_formats()` when unrestricted).
//!
//! # Port notes / limits
//!
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting): every per-slice loop runs sequentially in the C order.
//! * `process_command` runtime updates and timeline `is_disabled` handling
//!   are not modelled by this crate's filter API: options apply at
//!   configure time.
//! * Only the 8-bit processing paths are implemented (the task scope). The
//!   accepted-format constants still list what upstream negotiates, but
//!   `minterpolate` rejects >8-bit input for `scd=fdiff` exactly like C
//!   (`ff_scene_sad_get_fn` has no 8-bit C implementation beyond depth 8).
//! * `feedback` is a two-input/two-output filter. The C `activate()`
//!   branches are exposed as `push_main()` (input 0 -> `feedout`) and
//!   `combine()` (input 1 + FIFO -> `default`); the graph plumbing itself is
//!   not modelled. The oracle drives the documented loop
//!   `[in][blurin]feedback=...[out][blurout];[blurout]negate[blurin]`.
//! * `codecview`'s `qp` and `block` paths read decoder side data
//!   (`AVVideoEncParams`); the crate's filter layer does not produce it, so
//!   those paths are unit-tested on synthetic payloads while the `mv` path
//!   is oracle-tested through the `mestimate,codecview` chain.
//! * `mestimate` is metadata-only: it attaches `AV_FRAME_DATA_MOTION_VECTORS`
//!   entries laid out like the x86-64 C `AVMotionVector` (40 bytes, see
//!   `MOTION_VECTOR_SIZE`).
//! * `minterpolate` with `me_mode=bidir`/`bilat` needs `ff_get_video_buffer`
//!   linesizes (the C blend path indexes the input planes with the *output*
//!   linesize); the oracle test builds frames with `av_frame_get_buffer`.
//! * `minterpolate::filter_frame()` returns every due output frame; the
//!   single-output `FilterInstance` path can only hand the first one to the
//!   graph and documents that (the C `activate` loop pushes them all).
//! * `format`/`noformat` only constrain the link. This crate's `Link`
//!   carries the pixel format but not colour space/range/alpha/chroma
//!   location, so those lists are parsed, exposed and tested but not
//!   propagated.
//! * Motion estimation keeps owned copies of the current/reference planes
//!   (`MeContext::cur`/`refr`) instead of C pointers; the cost functions and
//!   search orders are unchanged.
//!
//! # Traps preserved
//!
//! * `feedback`'s chroma destination row is `(y + dy) >> vsub` (not
//!   `dy >> vsub + y`), so consecutive source rows write the same chroma row
//!   repeatedly, and the `feedout` frame keeps the input linesize after its
//!   data offset is moved.
//! * `feedback` clamps `x`/`y` to the frame minus the crop size only after
//!   filling in `w`/`h` defaults, so out-of-range positions move back.
//! * `codecview`'s `draw_line` accumulates with `unsigned char` wrap and
//!   `draw_block_rectangle` writes the top row and then the left/right
//!   columns (corner pixels get the colour twice).
//! * `mestimate` delays the output by one frame and flushes the last frame
//!   from `request_frame`; `mv_table` is rotated by content copy, and the
//!   EPZS/UMH median predictor uses the C 2/3/4-entry fallbacks.
//! * `minterpolate` duplicates the first input frame before the ring is
//!   filled, computes `alpha` by rescaling the output PTS into `ALPHA_MAX`
//!   units, and divides with C truncation; `ADD_PIXELS` clips the scaled
//!   motion vectors to `[-x, width-1-x]`; `var_size_bme` mutates
//!   `me_ctx->mb_size`/`search_param` and restores them; `cluster_mvs`
//!   iterates until stable and can reset `block->sb` after setting it.
//! * `minterpolate`'s scene-change test compares the double `mafd`/`diff`
//!   against `scd_threshold` (`av_clipf(FFMIN(mafd, diff), 0, 100)`).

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
use rustmpeg_util::{av_pix_fmt_desc_get, AVFrame, AVRational};
use std::collections::VecDeque;

const EINVAL: i32 = -22;
const ENOSYS: i32 = -38;
const EAGAIN: i32 = -11;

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

/// `av_expr_parse_and_eval` with the constants `set_string_number()` adds
/// (`default`, `max`, `min`, `none` = 0, `all` = ~0) plus named unit
/// constants, followed by the `write_number()` double range check.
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

/// `llrint()` (round to nearest, ties to even, the default FP rounding mode).
fn llrint(d: f64) -> i64 {
    d.round_ties_even() as i64
}

/// `AV_OPT_TYPE_INT` value parsing.
fn parse_int_opt(s: &str, min: f64, max: f64, default: f64) -> Result<i32, i32> {
    Ok(llrint(eval_number(s, min, max, &[], default)?) as i32)
}

/// `AV_OPT_TYPE_INT` with a unit: a named constant is looked up first, then
/// the numeric parse applies.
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
    if b == 0 {
        a
    } else {
        (a + (1 << b) - 1) >> b
    }
}

/// `ff_get_video_buffer` equivalent: per-plane reference-counted buffers
/// with the active linesize.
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

/// The `ff_formats_pixdesc_filter(0, AV_PIX_FMT_FLAG_BITSTREAM |
/// AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PAL)` list used by the filters
/// that take "any software frame format".
fn software_pix_fmts() -> Vec<i32> {
    let mut out = Vec::new();
    for fmt in 0..AV_PIX_FMT_NB {
        let Some(d) = av_pix_fmt_desc_get(fmt) else {
            continue;
        };
        let flags = d.flags;
        if flags & (AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PALETTE)
            != 0
        {
            continue;
        }
        out.push(fmt);
    }
    out
}

/// `av_frame_copy(tmp, dst)` for the video planes (row by row, active size).
fn copy_frame_video(tmp: &mut AVFrame, dst: &AVFrame) -> Result<(), i32> {
    let d = av_pix_fmt_desc_get(dst.format).ok_or(EINVAL)?;
    let planes = plane_count(&d);
    for p in 0..planes {
        if !dst.plane_exists(p) {
            continue;
        }
        let (w, h) = plane_dims(&d, dst.width, dst.height, p);
        let ls = dst.linesize[p].max(0) as usize;
        let tls = tmp.linesize[p].max(0) as usize;
        let s = dst.plane(p);
        let t = tmp.plane_mut(p);
        for y in 0..h {
            let srow = y * ls;
            let trow = y * tls;
            if srow + w > s.len() || trow + w > t.len() {
                break;
            }
            t[trow..trow + w].copy_from_slice(&s[srow..srow + w]);
        }
    }
    Ok(())
}

/// Number of planes used by a pixel format descriptor.
pub(crate) fn plane_count(d: &rustmpeg_util::PixDesc) -> usize {
    let mut n = 1usize;
    for comp in d.comp.iter().take(d.nb_components.max(0) as usize) {
        n = n.max(comp.plane as usize + 1);
    }
    n
}

/// Active (w, h) of plane `p` for a `w`x`h` frame.
pub(crate) fn plane_dims(d: &rustmpeg_util::PixDesc, w: i32, h: i32, p: usize) -> (usize, usize) {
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

// ================================================================= feedback
//
// vf_feedback.c: two inputs (`default`, `feedin`) and two outputs
// (`default`, `feedout`). Frames from the first input are delayed through an
// AVFifo; the cropped region is exposed on the second output; when a frame
// comes back on the second input it is pasted on top of the delayed frame and
// emitted on the first output.

/// `FeedbackContext`.
pub struct FeedbackFilter {
    /// Top-left crop position (`x`).
    pub x: i32,
    /// Top-left crop position (`y`).
    pub y: i32,
    /// Crop size (`w`).
    pub w: i32,
    /// Crop size (`h`).
    pub h: i32,

    hsub: i32,
    vsub: i32,
    max_step: [i32; 4],
    /// `AVFifo` of delayed main frames.
    fifo: VecDeque<AVFrame>,
    /// The pending `feedin` frame (`s->feed`).
    pub feed: Option<AVFrame>,
    in_w: i32,
    in_h: i32,
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
}

impl FeedbackFilter {
    /// Parse `feedback` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
            hsub: 0,
            vsub: 0,
            max_step: [0; 4],
            fifo: VecDeque::new(),
            feed: None,
            in_w: 0,
            in_h: 0,
            in_pads: vec![
                FilterPad::with_formats("default", MEDIA_VIDEO, &software_pix_fmts()),
                FilterPad::with_formats("feedin", MEDIA_VIDEO, &software_pix_fmts()),
            ],
            out_pads: vec![
                FilterPad::new("default", MEDIA_VIDEO),
                FilterPad::new("feedout", MEDIA_VIDEO),
            ],
        });
        walk_opts(args, &["x", "y", "w", "h"], |k, v| match k {
            "x" => {
                s.x = parse_int_opt(&v, 0.0, f64::from(i32::MAX), 0.0)?;
                Ok(())
            }
            "y" => {
                s.y = parse_int_opt(&v, 0.0, f64::from(i32::MAX), 0.0)?;
                Ok(())
            }
            "w" => {
                s.w = parse_int_opt(&v, 0.0, f64::from(i32::MAX), 0.0)?;
                Ok(())
            }
            "h" => {
                s.h = parse_int_opt(&v, 0.0, f64::from(i32::MAX), 0.0)?;
                Ok(())
            }
            _ => Err(EINVAL),
        })?;
        Ok(s)
    }

    /// `config_input`: records the descriptor geometry of the main input and
    /// sizes the second input.
    pub fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.max_step.copy_from_slice(&d.max_step);
        self.in_w = link.w;
        self.in_h = link.h;
        self.adjust_parameters();
        Ok(())
    }

    /// `adjust_pos`.
    fn adjust_pos(&mut self) {
        self.x = self.x.min(self.in_w - self.w);
        self.y = self.y.min(self.in_h - self.h);
    }

    /// `adjust_parameters`.
    fn adjust_parameters(&mut self) {
        if self.x >= self.in_w {
            self.x = 0;
        }
        if self.y >= self.in_h {
            self.y = 0;
        }
        if self.w <= 0 {
            self.w = self.in_w - self.x;
        }
        if self.h <= 0 {
            self.h = self.in_h - self.y;
        }
        if self.w > self.in_w {
            self.w = self.in_w;
        }
        if self.h > self.in_h {
            self.h = self.in_h;
        }
        self.adjust_pos();
    }

    /// Number of delayed frames in the FIFO.
    pub fn fifo_len(&self) -> usize {
        self.fifo.len()
    }

    /// The `activate()` branch that consumes a frame from input 0: queues it
    /// and returns the cropped view emitted on `feedout`.
    pub fn push_main(&mut self, frame: AVFrame) -> Result<AVFrame, i32> {
        self.fifo.push_back(frame);
        let mut crop = self.fifo.back().expect("just pushed").clone();
        crop.width = self.w;
        crop.height = self.h;
        crop.data_offset[0] += (self.y as usize) * (crop.linesize[0].max(0) as usize)
            + (self.x as usize) * (self.max_step[0].max(0) as usize);
        for i in 1..3usize {
            if crop.plane_exists(i) {
                crop.data_offset[i] += ((self.y >> self.vsub) as usize)
                    * (crop.linesize[i].max(0) as usize)
                    + ((self.x >> self.hsub) as usize) * (self.max_step[i].max(0) as usize);
            }
        }
        if crop.plane_exists(3) {
            crop.data_offset[3] += (self.y as usize) * (crop.linesize[3].max(0) as usize)
                + (self.x as usize) * (self.max_step[3].max(0) as usize);
        }
        Ok(crop)
    }

    /// The `activate()` branch that consumes a frame from input 1: pastes it
    /// into the oldest delayed frame and returns that frame on `default`.
    /// Returns `None` when the FIFO is empty.
    pub fn combine(&mut self, feed: AVFrame) -> Result<Option<AVFrame>, i32> {
        if self.fifo.is_empty() {
            return Ok(None);
        }
        self.adjust_pos();

        let mut dst = self.fifo.pop_front().expect("non-empty");

        if !dst.is_writable() {
            let mut tmp = alloc_video_frame(dst.format, dst.width, dst.height)?;
            copy_frame_video(&mut tmp, &dst)?;
            rustmpeg_util::av_frame_copy_props(&mut tmp, &dst);
            dst = tmp;
        }

        let src = &feed;
        // plane 0 (and packed plane 0 data)
        self.paste_plane(&mut dst, src, 0, false);
        for i in 1..3usize {
            if dst.plane_exists(i) {
                self.paste_plane(&mut dst, src, i, true);
            }
        }
        if dst.plane_exists(3) {
            self.paste_plane(&mut dst, src, 3, false);
        }
        Ok(Some(dst))
    }

    /// `memmove(dst->data[i] + ((y + dy) >> vsub) * linesize + (x >> hsub) *
    /// step, src->data[i] + (y >> vsub) * linesize, count * step)` for every
    /// source row `y`; each row is copied through a temporary exactly like
    /// `memmove` semantics.
    fn paste_plane(&self, dst: &mut AVFrame, src: &AVFrame, p: usize, chroma: bool) {
        let step = self.max_step[p].max(0) as usize;
        if step == 0 {
            return;
        }
        let dls = dst.linesize[p];
        let sls = src.linesize[p];
        if dls < 0 || sls < 0 {
            return;
        }
        let count = if chroma {
            (src.width >> self.hsub).max(0) as usize
        } else {
            src.width.max(0) as usize
        };
        let src_plane = src.plane(p).to_vec();
        let dst_plane = dst.plane_mut(p);
        for yy in 0..src.height.max(0) as usize {
            let (srow, drow) = if chroma {
                (
                    (yy >> self.vsub) * sls as usize,
                    (((self.y as usize) + yy) >> self.vsub) * dls as usize
                        + ((self.x >> self.hsub) as usize) * step,
                )
            } else {
                (
                    yy * sls as usize,
                    ((self.y as usize) + yy) * dls as usize + (self.x as usize) * step,
                )
            };
            if srow + count * step > src_plane.len() || drow + count * step > dst_plane.len() {
                continue;
            }
            // memmove: snapshot the source row first.
            let row: Vec<u8> = src_plane[srow..srow + count * step].to_vec();
            dst_plane[drow..drow + count * step].copy_from_slice(&row);
        }
    }
}

impl FilterInstance for FeedbackFilter {
    fn name(&self) -> &str {
        "feedback"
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
    /// Single-pad convenience: queue the frame and emit its cropped view
    /// (the `feedout` output of the C filter).
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.push_main(frame)
    }
}

// ===================================================== motion estimation
//
// motion_estimation.c: the AVMotionEstContext shared by mestimate and
// minterpolate. Frame planes are owned byte vectors here (the C pointers are
// views into AVFrame data); the search order and the cost formulas are the
// literal C ones.

/// `AV_ME_METHOD_*`.
pub const AV_ME_METHOD_ESA: i32 = 1;
pub const AV_ME_METHOD_TSS: i32 = 2;
pub const AV_ME_METHOD_TDLS: i32 = 3;
pub const AV_ME_METHOD_NTSS: i32 = 4;
pub const AV_ME_METHOD_FSS: i32 = 5;
pub const AV_ME_METHOD_DS: i32 = 6;
pub const AV_ME_METHOD_HEXBS: i32 = 7;
pub const AV_ME_METHOD_EPZS: i32 = 8;
pub const AV_ME_METHOD_UMH: i32 = 9;

/// `COST_PRED_SCALE` (vf_minterpolate.c).
pub const COST_PRED_SCALE: i32 = 64;

const SQR1: [[i8; 2]; 8] = [
    [0, -1],
    [0, 1],
    [-1, 0],
    [1, 0],
    [-1, -1],
    [-1, 1],
    [1, -1],
    [1, 1],
];
const DIA1: [[i8; 2]; 4] = [[-1, 0], [0, -1], [1, 0], [0, 1]];
const DIA2: [[i8; 2]; 8] = [
    [-2, 0],
    [-1, -1],
    [0, -2],
    [1, -1],
    [2, 0],
    [1, 1],
    [0, 2],
    [-1, 1],
];
const HEX2: [[i8; 2]; 6] = [[-2, 0], [-1, -2], [-1, 2], [1, -2], [1, 2], [2, 0]];
const HEX4: [[i8; 2]; 16] = [
    [-4, -2],
    [-4, -1],
    [-4, 0],
    [-4, 1],
    [-4, 2],
    [4, -2],
    [4, -1],
    [4, 0],
    [4, 1],
    [4, 2],
    [-2, 3],
    [0, 4],
    [2, 3],
    [-2, -3],
    [0, -4],
    [2, -3],
];

/// `AVMotionEstPredictor`.
#[derive(Clone, Copy, Default)]
pub struct MePredictor {
    pub mvs: [[i32; 2]; 10],
    pub nb: i32,
}

impl MePredictor {
    fn add(&mut self, x: i32, y: i32) {
        if (self.nb as usize) < self.mvs.len() {
            self.mvs[self.nb as usize] = [x, y];
            self.nb += 1;
        }
    }
}

/// Cost function selected for a [`MeContext`] (`me_ctx->get_cost`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MeCost {
    /// `ff_me_cmp_sad` (mestimate).
    Sad,
    /// `get_sad_ob` (minterpolate bidirectional mode).
    SadOb,
    /// `get_sbad_ob` (minterpolate bilateral mode).
    SbadOb,
    /// `get_sbad` (minterpolate adaptive OBMC weights).
    Sbad,
}

/// `AVMotionEstContext`.
#[derive(Clone)]
pub struct MeContext {
    /// `data_cur` plane (owned copy).
    pub cur: Vec<u8>,
    /// `data_ref` plane (owned copy).
    pub refr: Vec<u8>,
    pub linesize_cur: i32,
    pub linesize_ref: i32,
    pub mb_size: i32,
    pub search_param: i32,
    pub width: i32,
    pub height: i32,
    pub x_min: i32,
    pub x_max: i32,
    pub y_min: i32,
    pub y_max: i32,
    pub pred_x: i32,
    pub pred_y: i32,
    pub preds: [MePredictor; 2],
    pub cost: MeCost,
    /// Current per-search window (`x_min`..`y_max` locals of the C search
    /// functions, used by the `COST_P_MV` macro).
    pub sw_x_min: i32,
    pub sw_x_max: i32,
    pub sw_y_min: i32,
    pub sw_y_max: i32,
}

impl Default for MeContext {
    fn default() -> Self {
        Self {
            cur: Vec::new(),
            refr: Vec::new(),
            linesize_cur: 0,
            linesize_ref: 0,
            mb_size: 0,
            search_param: 0,
            width: 0,
            height: 0,
            x_min: 0,
            x_max: 0,
            y_min: 0,
            y_max: 0,
            pred_x: 0,
            pred_y: 0,
            preds: [MePredictor::default(); 2],
            cost: MeCost::Sad,
            sw_x_min: 0,
            sw_x_max: 0,
            sw_y_min: 0,
            sw_y_max: 0,
        }
    }
}

impl MeContext {
    /// `ff_me_init_context`.
    pub fn init(
        &mut self,
        mb_size: i32,
        search_param: i32,
        width: i32,
        height: i32,
        x_min: i32,
        x_max: i32,
        y_min: i32,
        y_max: i32,
    ) {
        self.width = width;
        self.height = height;
        self.mb_size = mb_size;
        self.search_param = search_param;
        self.x_min = x_min;
        self.x_max = x_max;
        self.y_min = y_min;
        self.y_max = y_max;
    }

    #[inline]
    fn px(plane: &[u8], ls: i32, row: i32, col: i32) -> u8 {
        let idx = row as isize * ls as isize + col as isize;
        assert!(
            idx >= 0 && (idx as usize) < plane.len(),
            "motion estimation read out of bounds"
        );
        plane[idx as usize]
    }

    /// `me_ctx->get_cost(...)`.
    pub fn get_cost(&mut self, x_mb: i32, y_mb: i32, x_mv: i32, y_mv: i32) -> u64 {
        let lsc = self.linesize_cur;
        let lsr = self.linesize_ref;
        match self.cost {
            MeCost::Sad => {
                let mut sad: u64 = 0;
                for j in 0..self.mb_size {
                    for i in 0..self.mb_size {
                        let a = Self::px(&self.refr, lsr, y_mv + j, x_mv + i);
                        let b = Self::px(&self.cur, lsc, y_mb + j, x_mb + i);
                        sad += u64::from((i32::from(a) - i32::from(b)).unsigned_abs());
                    }
                }
                sad
            }
            MeCost::SadOb => {
                let x_min = self.x_min + self.mb_size / 2;
                let x_max = self.x_max - self.mb_size / 2;
                let y_min = self.y_min + self.mb_size / 2;
                let y_max = self.y_max - self.mb_size / 2;
                let mv_x = x_mv - x_mb;
                let mv_y = y_mv - y_mb;
                let x = x_mb.clamp(x_min, x_max);
                let y = y_mb.clamp(y_min, y_max);
                let x_mv = x_mv.clamp(x_min, x_max);
                let y_mv = y_mv.clamp(y_min, y_max);
                let mut sad: u64 = 0;
                for j in -self.mb_size / 2..self.mb_size * 3 / 2 {
                    for i in -self.mb_size / 2..self.mb_size * 3 / 2 {
                        let a = Self::px(&self.refr, lsr, y_mv + j, x_mv + i);
                        let b = Self::px(&self.cur, lsc, y + j, x + i);
                        sad += u64::from((i32::from(a) - i32::from(b)).unsigned_abs());
                    }
                }
                sad + (((mv_x - self.pred_x).abs() + (mv_y - self.pred_y).abs()) * COST_PRED_SCALE)
                    as u64
            }
            MeCost::SbadOb => {
                let x_min = self.x_min + self.mb_size / 2;
                let x_max = self.x_max - self.mb_size / 2;
                let y_min = self.y_min + self.mb_size / 2;
                let y_max = self.y_max - self.mb_size / 2;
                let mv_x1 = x_mv - x_mb;
                let mv_y1 = y_mv - y_mb;
                let x = x_mb.clamp(x_min, x_max);
                let y = y_mb.clamp(y_min, y_max);
                let mv_x =
                    (x_mv - x).clamp(-(x - x_min).min(x_max - x), (x - x_min).min(x_max - x));
                let mv_y =
                    (y_mv - y).clamp(-(y - y_min).min(y_max - y), (y - y_min).min(y_max - y));
                let mut sbad: u64 = 0;
                for j in -self.mb_size / 2..self.mb_size * 3 / 2 {
                    for i in -self.mb_size / 2..self.mb_size * 3 / 2 {
                        let a = Self::px(&self.refr, lsr, y - mv_y + j, x - mv_x + i);
                        let b = Self::px(&self.cur, lsc, y + mv_y + j, x + mv_x + i);
                        sbad += u64::from((i32::from(a) - i32::from(b)).unsigned_abs());
                    }
                }
                sbad + (((mv_x1 - self.pred_x).abs() + (mv_y1 - self.pred_y).abs())
                    * COST_PRED_SCALE) as u64
            }
            MeCost::Sbad => {
                let mv_x1 = x_mv - x_mb;
                let mv_y1 = y_mv - y_mb;
                let x = x_mb.clamp(self.x_min, self.x_max);
                let y = y_mb.clamp(self.y_min, self.y_max);
                let mv_x = (x_mv - x).clamp(
                    -(x - self.x_min).min(self.x_max - x),
                    (x - self.x_min).min(self.x_max - x),
                );
                let mv_y = (y_mv - y).clamp(
                    -(y - self.y_min).min(self.y_max - y),
                    (y - self.y_min).min(self.y_max - y),
                );
                let mut sbad: u64 = 0;
                for j in 0..self.mb_size {
                    for i in 0..self.mb_size {
                        let a = Self::px(&self.refr, lsr, y - mv_y + j, x - mv_x + i);
                        let b = Self::px(&self.cur, lsc, y + mv_y + j, x + mv_x + i);
                        sbad += u64::from((i32::from(a) - i32::from(b)).unsigned_abs());
                    }
                }
                sbad + (((mv_x1 - self.pred_x).abs() + (mv_y1 - self.pred_y).abs())
                    * COST_PRED_SCALE) as u64
            }
        }
    }

    /// `COST_MV` macro: keep the best position.
    #[inline]
    fn cost_mv(
        &mut self,
        x_mb: i32,
        y_mb: i32,
        x: i32,
        y: i32,
        cost_min: &mut u64,
        mv: &mut [i32; 2],
    ) {
        let cost = self.get_cost(x_mb, y_mb, x, y);
        if cost < *cost_min {
            *cost_min = cost;
            mv[0] = x;
            mv[1] = y;
        }
    }

    /// Store the per-search window used by `COST_P_MV`.
    #[inline]
    fn set_search_window(&mut self, x_min: i32, x_max: i32, y_min: i32, y_max: i32) {
        self.sw_x_min = x_min;
        self.sw_x_max = x_max;
        self.sw_y_min = y_min;
        self.sw_y_max = y_max;
    }

    /// `COST_P_MV` macro: bounds check against the local search window, then
    /// `COST_MV`.
    #[inline]
    fn cost_p_mv(
        &mut self,
        x_mb: i32,
        y_mb: i32,
        x: i32,
        y: i32,
        cost_min: &mut u64,
        mv: &mut [i32; 2],
    ) {
        if x >= self.sw_x_min && x <= self.sw_x_max && y >= self.sw_y_min && y <= self.sw_y_max {
            self.cost_mv(x_mb, y_mb, x, y, cost_min, mv);
        }
    }

    /// `ff_me_search_esa`.
    pub fn search_esa(&mut self, x_mb: i32, y_mb: i32, mv: &mut [i32; 2]) -> u64 {
        let x_min = self.x_min.max(x_mb - self.search_param);
        let y_min = self.y_min.max(y_mb - self.search_param);
        let x_max = (x_mb + self.search_param).min(self.x_max);
        let y_max = (y_mb + self.search_param).min(self.y_max);
        self.set_search_window(x_min, x_max, y_min, y_max);
        let mut cost_min = self.get_cost(x_mb, y_mb, x_mb, y_mb);
        if cost_min == 0 {
            return cost_min;
        }
        for y in y_min..=y_max {
            for x in x_min..=x_max {
                self.cost_mv(x_mb, y_mb, x, y, &mut cost_min, mv);
            }
        }
        cost_min
    }

    /// `ff_me_search_tss`.
    pub fn search_tss(&mut self, x_mb: i32, y_mb: i32, mv: &mut [i32; 2]) -> u64 {
        let x_min = self.x_min.max(x_mb - self.search_param);
        let y_min = self.y_min.max(y_mb - self.search_param);
        let x_max = (x_mb + self.search_param).min(self.x_max);
        let y_max = (y_mb + self.search_param).min(self.y_max);
        self.set_search_window(x_min, x_max, y_min, y_max);
        let mut step = rounded_div(self.search_param, 2);
        mv[0] = x_mb;
        mv[1] = y_mb;
        let mut cost_min = self.get_cost(x_mb, y_mb, x_mb, y_mb);
        if cost_min == 0 {
            return cost_min;
        }
        loop {
            let x = mv[0];
            let y = mv[1];
            for s in &SQR1 {
                self.cost_p_mv(
                    x_mb,
                    y_mb,
                    x + i32::from(s[0]) * step,
                    y + i32::from(s[1]) * step,
                    &mut cost_min,
                    mv,
                );
            }
            step >>= 1;
            if step <= 0 {
                break;
            }
        }
        cost_min
    }

    /// `ff_me_search_tdls`.
    pub fn search_tdls(&mut self, x_mb: i32, y_mb: i32, mv: &mut [i32; 2]) -> u64 {
        let x_min = self.x_min.max(x_mb - self.search_param);
        let y_min = self.y_min.max(y_mb - self.search_param);
        let x_max = (x_mb + self.search_param).min(self.x_max);
        let y_max = (y_mb + self.search_param).min(self.y_max);
        self.set_search_window(x_min, x_max, y_min, y_max);
        let mut step = rounded_div(self.search_param, 2);
        mv[0] = x_mb;
        mv[1] = y_mb;
        let mut cost_min = self.get_cost(x_mb, y_mb, x_mb, y_mb);
        if cost_min == 0 {
            return cost_min;
        }
        loop {
            let x = mv[0];
            let y = mv[1];
            for s in &DIA1 {
                self.cost_p_mv(
                    x_mb,
                    y_mb,
                    x + i32::from(s[0]) * step,
                    y + i32::from(s[1]) * step,
                    &mut cost_min,
                    mv,
                );
            }
            if x == mv[0] && y == mv[1] {
                step >>= 1;
            }
            if step <= 0 {
                break;
            }
        }
        cost_min
    }

    /// `ff_me_search_ntss`.
    pub fn search_ntss(&mut self, x_mb: i32, y_mb: i32, mv: &mut [i32; 2]) -> u64 {
        let x_min = self.x_min.max(x_mb - self.search_param);
        let y_min = self.y_min.max(y_mb - self.search_param);
        let x_max = (x_mb + self.search_param).min(self.x_max);
        let y_max = (y_mb + self.search_param).min(self.y_max);
        self.set_search_window(x_min, x_max, y_min, y_max);
        let mut step = rounded_div(self.search_param, 2);
        let mut first_step = true;
        mv[0] = x_mb;
        mv[1] = y_mb;
        let mut cost_min = self.get_cost(x_mb, y_mb, x_mb, y_mb);
        if cost_min == 0 {
            return cost_min;
        }
        loop {
            let x = mv[0];
            let y = mv[1];
            for s in &SQR1 {
                self.cost_p_mv(
                    x_mb,
                    y_mb,
                    x + i32::from(s[0]) * step,
                    y + i32::from(s[1]) * step,
                    &mut cost_min,
                    mv,
                );
            }
            if first_step {
                for s in &SQR1 {
                    self.cost_p_mv(
                        x_mb,
                        y_mb,
                        x + i32::from(s[0]),
                        y + i32::from(s[1]),
                        &mut cost_min,
                        mv,
                    );
                }
                if x == mv[0] && y == mv[1] {
                    return cost_min;
                }
                if (x - mv[0]).abs() <= 1 && (y - mv[1]).abs() <= 1 {
                    let x = mv[0];
                    let y = mv[1];
                    for s in &SQR1 {
                        self.cost_p_mv(
                            x_mb,
                            y_mb,
                            x + i32::from(s[0]),
                            y + i32::from(s[1]),
                            &mut cost_min,
                            mv,
                        );
                    }
                    return cost_min;
                }
                first_step = false;
            }
            step >>= 1;
            if step <= 0 {
                break;
            }
        }
        cost_min
    }

    /// `ff_me_search_fss`.
    pub fn search_fss(&mut self, x_mb: i32, y_mb: i32, mv: &mut [i32; 2]) -> u64 {
        let x_min = self.x_min.max(x_mb - self.search_param);
        let y_min = self.y_min.max(y_mb - self.search_param);
        let x_max = (x_mb + self.search_param).min(self.x_max);
        let y_max = (y_mb + self.search_param).min(self.y_max);
        self.set_search_window(x_min, x_max, y_min, y_max);
        let mut step = 2;
        mv[0] = x_mb;
        mv[1] = y_mb;
        let mut cost_min = self.get_cost(x_mb, y_mb, x_mb, y_mb);
        if cost_min == 0 {
            return cost_min;
        }
        loop {
            let x = mv[0];
            let y = mv[1];
            for s in &SQR1 {
                self.cost_p_mv(
                    x_mb,
                    y_mb,
                    x + i32::from(s[0]) * step,
                    y + i32::from(s[1]) * step,
                    &mut cost_min,
                    mv,
                );
            }
            if x == mv[0] && y == mv[1] {
                step >>= 1;
            }
            if step <= 0 {
                break;
            }
        }
        cost_min
    }

    /// `ff_me_search_ds`.
    pub fn search_ds(&mut self, x_mb: i32, y_mb: i32, mv: &mut [i32; 2]) -> u64 {
        let x_min = self.x_min.max(x_mb - self.search_param);
        let y_min = self.y_min.max(y_mb - self.search_param);
        let x_max = (x_mb + self.search_param).min(self.x_max);
        let y_max = (y_mb + self.search_param).min(self.y_max);
        self.set_search_window(x_min, x_max, y_min, y_max);
        let mut cost_min = self.get_cost(x_mb, y_mb, x_mb, y_mb);
        if cost_min == 0 {
            return cost_min;
        }
        let mut x;
        let mut y;
        loop {
            x = mv[0];
            y = mv[1];
            for d in &DIA2 {
                self.cost_p_mv(
                    x_mb,
                    y_mb,
                    x + i32::from(d[0]),
                    y + i32::from(d[1]),
                    &mut cost_min,
                    mv,
                );
            }
            if x == mv[0] && y == mv[1] {
                break;
            }
        }
        for d in &DIA1 {
            self.cost_p_mv(
                x_mb,
                y_mb,
                x + i32::from(d[0]),
                y + i32::from(d[1]),
                &mut cost_min,
                mv,
            );
        }
        cost_min
    }

    /// `ff_me_search_hexbs`.
    pub fn search_hexbs(&mut self, x_mb: i32, y_mb: i32, mv: &mut [i32; 2]) -> u64 {
        let x_min = self.x_min.max(x_mb - self.search_param);
        let y_min = self.y_min.max(y_mb - self.search_param);
        let x_max = (x_mb + self.search_param).min(self.x_max);
        let y_max = (y_mb + self.search_param).min(self.y_max);
        self.set_search_window(x_min, x_max, y_min, y_max);
        let mut cost_min = self.get_cost(x_mb, y_mb, x_mb, y_mb);
        if cost_min == 0 {
            return cost_min;
        }
        let mut x;
        let mut y;
        loop {
            x = mv[0];
            y = mv[1];
            for s in &HEX2 {
                self.cost_p_mv(
                    x_mb,
                    y_mb,
                    x + i32::from(s[0]),
                    y + i32::from(s[1]),
                    &mut cost_min,
                    mv,
                );
            }
            if x == mv[0] && y == mv[1] {
                break;
            }
        }
        for d in &DIA1 {
            self.cost_p_mv(
                x_mb,
                y_mb,
                x + i32::from(d[0]),
                y + i32::from(d[1]),
                &mut cost_min,
                mv,
            );
        }
        cost_min
    }

    /// `ff_me_search_epzs`.
    pub fn search_epzs(&mut self, x_mb: i32, y_mb: i32, mv: &mut [i32; 2]) -> u64 {
        let x_min = self.x_min.max(x_mb - self.search_param);
        let y_min = self.y_min.max(y_mb - self.search_param);
        let x_max = (x_mb + self.search_param).min(self.x_max);
        let y_max = (y_mb + self.search_param).min(self.y_max);
        self.set_search_window(x_min, x_max, y_min, y_max);
        let mut cost_min = u64::MAX;
        self.cost_p_mv(
            x_mb,
            y_mb,
            x_mb + self.pred_x,
            y_mb + self.pred_y,
            &mut cost_min,
            mv,
        );
        for i in 0..self.preds[0].nb as usize {
            let (px, py) = (self.preds[0].mvs[i][0], self.preds[0].mvs[i][1]);
            self.cost_p_mv(x_mb, y_mb, x_mb + px, y_mb + py, &mut cost_min, mv);
        }
        for i in 0..self.preds[1].nb as usize {
            let (px, py) = (self.preds[1].mvs[i][0], self.preds[1].mvs[i][1]);
            self.cost_p_mv(x_mb, y_mb, x_mb + px, y_mb + py, &mut cost_min, mv);
        }
        let mut x;
        let mut y;
        loop {
            x = mv[0];
            y = mv[1];
            for d in &DIA1 {
                self.cost_p_mv(
                    x_mb,
                    y_mb,
                    x + i32::from(d[0]),
                    y + i32::from(d[1]),
                    &mut cost_min,
                    mv,
                );
            }
            if x == mv[0] && y == mv[1] {
                break;
            }
        }
        cost_min
    }

    /// `ff_me_search_umh`.
    pub fn search_umh(&mut self, x_mb: i32, y_mb: i32, mv: &mut [i32; 2]) -> u64 {
        let x_min = self.x_min.max(x_mb - self.search_param);
        let y_min = self.y_min.max(y_mb - self.search_param);
        let x_max = (x_mb + self.search_param).min(self.x_max);
        let y_max = (y_mb + self.search_param).min(self.y_max);
        self.set_search_window(x_min, x_max, y_min, y_max);
        let mut cost_min = u64::MAX;

        self.cost_p_mv(
            x_mb,
            y_mb,
            x_mb + self.pred_x,
            y_mb + self.pred_y,
            &mut cost_min,
            mv,
        );
        for i in 0..self.preds[0].nb as usize {
            let (px, py) = (self.preds[0].mvs[i][0], self.preds[0].mvs[i][1]);
            self.cost_p_mv(x_mb, y_mb, x_mb + px, y_mb + py, &mut cost_min, mv);
        }

        // Unsymmetrical-cross Search
        let mut x = mv[0];
        let mut y = mv[1];
        let mut d = 1;
        while d <= self.search_param {
            self.cost_p_mv(x_mb, y_mb, x - d, y, &mut cost_min, mv);
            self.cost_p_mv(x_mb, y_mb, x + d, y, &mut cost_min, mv);
            if d <= self.search_param / 2 {
                self.cost_p_mv(x_mb, y_mb, x, y - d, &mut cost_min, mv);
                self.cost_p_mv(x_mb, y_mb, x, y + d, &mut cost_min, mv);
            }
            d += 2;
        }

        // Uneven Multi-Hexagon-Grid Search
        let end_x = (mv[0] + 2).min(x_max);
        let end_y = (mv[1] + 2).min(y_max);
        for yy in y_min.max(mv[1] - 2)..=end_y {
            for xx in x_min.max(mv[0] - 2)..=end_x {
                self.cost_p_mv(x_mb, y_mb, xx, yy, &mut cost_min, mv);
            }
        }

        x = mv[0];
        y = mv[1];
        let mut d = 1;
        while d <= self.search_param / 4 {
            for h in HEX4.iter().skip(1) {
                self.cost_p_mv(
                    x_mb,
                    y_mb,
                    x + i32::from(h[0]) * d,
                    y + i32::from(h[1]) * d,
                    &mut cost_min,
                    mv,
                );
            }
            d += 1;
        }

        // Extended Hexagon-based Search
        loop {
            x = mv[0];
            y = mv[1];
            for s in &HEX2 {
                self.cost_p_mv(
                    x_mb,
                    y_mb,
                    x + i32::from(s[0]),
                    y + i32::from(s[1]),
                    &mut cost_min,
                    mv,
                );
            }
            if x == mv[0] && y == mv[1] {
                break;
            }
        }

        for dd in &DIA1 {
            self.cost_p_mv(
                x_mb,
                y_mb,
                x + i32::from(dd[0]),
                y + i32::from(dd[1]),
                &mut cost_min,
                mv,
            );
        }
        cost_min
    }
}

/// `ROUNDED_DIV(a, b)` for `b > 0`.
pub fn rounded_div(a: i32, b: i32) -> i32 {
    (if a >= 0 { a + (b >> 1) } else { a - (b >> 1) }) / b
}

/// `median3_c` (`mid_pred`).
pub fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let mut v = [a, b, c];
    v.sort_unstable();
    v[1]
}

/// `av_ceil_log2_c`.
pub fn ceil_log2(x: i32) -> i32 {
    if x <= 1 {
        0
    } else {
        32 - (x as u32 - 1).leading_zeros() as i32
    }
}

// =============================================================== mestimate
//
// vf_mestimate.c: generates AVMotionVector side data for each frame.

/// The `AVMotionVector` byte layout used by the side data (x86-64 C layout:
/// 40 bytes per entry).
pub const MOTION_VECTOR_SIZE: usize = 40;

/// Write one `AVMotionVector` (`add_mv_data`); unset fields stay zero.
pub fn write_motion_vector(
    sd: &mut [u8],
    mb_size: i32,
    x: i32,
    y: i32,
    x_mv: i32,
    y_mv: i32,
    dir: i32,
) {
    let o = &mut sd[..MOTION_VECTOR_SIZE];
    o[0..4].copy_from_slice(&(if dir != 0 { 1i32 } else { -1i32 }).to_le_bytes());
    o[4] = mb_size as u8;
    o[5] = mb_size as u8;
    o[6..8].copy_from_slice(&((x_mv + (mb_size >> 1)) as i16).to_le_bytes());
    o[8..10].copy_from_slice(&((y_mv + (mb_size >> 1)) as i16).to_le_bytes());
    o[10..12].copy_from_slice(&((x + (mb_size >> 1)) as i16).to_le_bytes());
    o[12..14].copy_from_slice(&((y + (mb_size >> 1)) as i16).to_le_bytes());
    // flags (u64 at 16), motion_x/motion_y/motion_scale: left zero.
}

/// Read one `AVMotionVector` field by offset.
pub fn read_mv_i32(sd: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([sd[off], sd[off + 1], sd[off + 2], sd[off + 3]])
}

pub fn read_mv_i16(sd: &[u8], off: usize) -> i32 {
    i32::from(i16::from_le_bytes([sd[off], sd[off + 1]]))
}

/// `mestimate` filter.
pub struct MestimateFilter {
    /// `method` (enum `method`, default esa).
    pub method: i32,
    /// `mb_size` (default 16).
    pub mb_size: i32,
    /// `search_param` (default 7).
    pub search_param: i32,

    log2_mb_size: i32,
    b_width: i32,
    b_height: i32,
    b_count: i32,

    prev: Option<AVFrame>,
    cur: Option<AVFrame>,
    next: Option<AVFrame>,

    mv_table: [Vec<[[i32; 2]; 2]>; 3],
    me: MeContext,

    format: i32,
    width: i32,
    height: i32,
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
}

/// `mestimate` accepted formats.
pub const MESTIMATE_FORMATS: &[&str] = &[
    "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj444p", "yuvj440p",
    "yuvj422p", "yuvj420p", "yuvj411p", "yuva420p", "yuva422p", "yuva444p", "gray",
];

impl MestimateFilter {
    /// Parse `mestimate` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            method: AV_ME_METHOD_ESA,
            mb_size: 16,
            search_param: 7,
            log2_mb_size: 0,
            b_width: 0,
            b_height: 0,
            b_count: 0,
            prev: None,
            cur: None,
            next: None,
            mv_table: [Vec::new(), Vec::new(), Vec::new()],
            me: MeContext::default(),
            format: -1,
            width: 0,
            height: 0,
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_VIDEO,
                &MESTIMATE_FORMATS
                    .iter()
                    .filter_map(|n| av_pix_fmt_from_name(n))
                    .collect::<Vec<_>>(),
            )],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
        });
        let named = [
            ("esa", f64::from(AV_ME_METHOD_ESA)),
            ("tss", f64::from(AV_ME_METHOD_TSS)),
            ("tdls", f64::from(AV_ME_METHOD_TDLS)),
            ("ntss", f64::from(AV_ME_METHOD_NTSS)),
            ("fss", f64::from(AV_ME_METHOD_FSS)),
            ("ds", f64::from(AV_ME_METHOD_DS)),
            ("hexbs", f64::from(AV_ME_METHOD_HEXBS)),
            ("epzs", f64::from(AV_ME_METHOD_EPZS)),
            ("umh", f64::from(AV_ME_METHOD_UMH)),
        ];
        walk_opts(
            args,
            &["method", "mb_size", "search_param"],
            |k, v| match k {
                "method" => {
                    s.method = parse_int_unit(&v, 1.0, 9.0, 1.0, &named)?;
                    Ok(())
                }
                "mb_size" => {
                    s.mb_size = parse_int_opt(&v, 8.0, f64::from(i32::MAX), 16.0)?;
                    Ok(())
                }
                "search_param" => {
                    s.search_param = parse_int_opt(&v, 4.0, f64::from(i32::MAX), 7.0)?;
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        Ok(s)
    }

    /// `config_input`.
    pub fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !MESTIMATE_FORMATS.contains(&d.name) {
            return Err(EINVAL);
        }
        self.format = link.format;
        self.width = link.w;
        self.height = link.h;
        self.log2_mb_size = ceil_log2(self.mb_size);
        self.mb_size = 1 << self.log2_mb_size;
        self.b_width = link.w >> self.log2_mb_size;
        self.b_height = link.h >> self.log2_mb_size;
        self.b_count = self.b_width * self.b_height;
        if self.b_count == 0 {
            return Err(EINVAL);
        }
        self.me.init(
            self.mb_size,
            self.search_param,
            link.w,
            link.h,
            0,
            (self.b_width - 1) << self.log2_mb_size,
            0,
            (self.b_height - 1) << self.log2_mb_size,
        );
        for t in &mut self.mv_table {
            *t = vec![[[0; 2]; 2]; self.b_count.max(0) as usize];
        }
        Ok(())
    }

    /// Shift the three-frame window (`prev`, `cur`, `next`).
    fn shift_frames(&mut self, frame: Option<AVFrame>) {
        self.prev = self.cur.take();
        self.cur = self.next.take();
        self.next = frame;
    }

    /// Shift the motion vector history tables.
    fn shift_mv_tables(&mut self) {
        let m1 = self.mv_table[1].clone();
        self.mv_table[2] = m1;
        let m0 = self.mv_table[0].clone();
        self.mv_table[1] = m0;
    }

    /// `filter_frame(inlink, frame)`; `None` is the EOF call. Returns the
    /// frame emitted for this input (if any).
    pub fn filter_frame(&mut self, frame: Option<AVFrame>) -> Result<Option<AVFrame>, i32> {
        if let Some(f) = &frame {
            if f.pts == rustmpeg_util::AV_NOPTS_VALUE {
                return Ok(frame);
            }
        }

        self.shift_frames(frame);
        self.shift_mv_tables();

        if self.cur.is_none() {
            let Some(f) = self.next.clone() else {
                return Ok(None);
            };
            self.cur = Some(f);
        }
        if self.prev.is_none() {
            return Ok(None);
        }

        let cur = self.cur.clone().expect("cur");
        let mut out = cur.clone();
        let nb_dirs = if self.next.is_some() { 2 } else { 1 };
        let sd_size = nb_dirs as usize * self.b_count.max(0) as usize * MOTION_VECTOR_SIZE;
        let mut sd = vec![0u8; sd_size];
        let mut mv_count = 0usize;

        self.me.cur = cur.plane(0).to_vec();
        self.me.linesize_cur = cur.linesize[0].max(0);

        for dir in 0..nb_dirs {
            let ref_frame = if dir == 0 {
                self.prev.clone().expect("prev")
            } else {
                self.next.clone().expect("next")
            };
            self.me.refr = ref_frame.plane(0).to_vec();
            self.me.linesize_ref = ref_frame.linesize[0].max(0);

            for mb_y in 0..self.b_height {
                for mb_x in 0..self.b_width {
                    let mb_i = (mb_x + mb_y * self.b_width) as usize;
                    let x_mb = mb_x << self.log2_mb_size;
                    let y_mb = mb_y << self.log2_mb_size;
                    let mut mv = [x_mb, y_mb];
                    match self.method {
                        AV_ME_METHOD_ESA => {
                            self.me.search_esa(x_mb, y_mb, &mut mv);
                        }
                        AV_ME_METHOD_TSS => {
                            self.me.search_tss(x_mb, y_mb, &mut mv);
                        }
                        AV_ME_METHOD_TDLS => {
                            self.me.search_tdls(x_mb, y_mb, &mut mv);
                        }
                        AV_ME_METHOD_NTSS => {
                            self.me.search_ntss(x_mb, y_mb, &mut mv);
                        }
                        AV_ME_METHOD_FSS => {
                            self.me.search_fss(x_mb, y_mb, &mut mv);
                        }
                        AV_ME_METHOD_DS => {
                            self.me.search_ds(x_mb, y_mb, &mut mv);
                        }
                        AV_ME_METHOD_HEXBS => {
                            self.me.search_hexbs(x_mb, y_mb, &mut mv);
                        }
                        AV_ME_METHOD_EPZS => {
                            let mut preds0 = MePredictor::default();
                            let mut preds1 = MePredictor::default();
                            preds0.add(0, 0);
                            if mb_x > 0 {
                                let p = self.mv_table[0][mb_i - 1][dir as usize];
                                preds0.add(p[0], p[1]);
                            }
                            if mb_y > 0 {
                                let p =
                                    self.mv_table[0][mb_i - self.b_width as usize][dir as usize];
                                preds0.add(p[0], p[1]);
                                if mb_x + 1 < self.b_width {
                                    let p = self.mv_table[0][mb_i - self.b_width as usize + 1]
                                        [dir as usize];
                                    preds0.add(p[0], p[1]);
                                } else if mb_x > 0 {
                                    let p = self.mv_table[0][mb_i - self.b_width as usize - 1]
                                        [dir as usize];
                                    preds0.add(p[0], p[1]);
                                }
                            }
                            self.me.pred_x = median_pred(&preds0, true);
                            self.me.pred_y = median_pred(&preds0, false);
                            let p = self.mv_table[1][mb_i][dir as usize];
                            preds0.add(p[0], p[1]);
                            let p2 = self.mv_table[2][mb_i][dir as usize];
                            preds1.add(p[0] + (p[0] - p2[0]), p[1] + (p[1] - p2[1]));
                            if mb_x > 0 {
                                let p = self.mv_table[1][mb_i - 1][dir as usize];
                                preds1.add(p[0], p[1]);
                            }
                            if mb_y > 0 {
                                let p =
                                    self.mv_table[1][mb_i - self.b_width as usize][dir as usize];
                                preds1.add(p[0], p[1]);
                            }
                            if mb_x + 1 < self.b_width {
                                let p = self.mv_table[1][mb_i + 1][dir as usize];
                                preds1.add(p[0], p[1]);
                            }
                            if mb_y + 1 < self.b_height {
                                let p =
                                    self.mv_table[1][mb_i + self.b_width as usize][dir as usize];
                                preds1.add(p[0], p[1]);
                            }
                            self.me.preds[0] = preds0;
                            self.me.preds[1] = preds1;
                            self.me.search_epzs(x_mb, y_mb, &mut mv);
                            self.mv_table[0][mb_i][dir as usize] = [mv[0] - x_mb, mv[1] - y_mb];
                        }
                        AV_ME_METHOD_UMH => {
                            let blocks = self.mv_table[0].clone();
                            let mut preds0 = MePredictor::default();
                            preds0.add(0, 0);
                            if mb_x > 0 {
                                let p = blocks[mb_i - 1][dir as usize];
                                preds0.add(p[0], p[1]);
                            }
                            if mb_y > 0 {
                                let p = blocks[mb_i - self.b_width as usize][dir as usize];
                                preds0.add(p[0], p[1]);
                                if mb_x + 1 < self.b_width {
                                    let p = blocks[mb_i - self.b_width as usize + 1][dir as usize];
                                    preds0.add(p[0], p[1]);
                                } else if mb_x > 0 {
                                    let p = blocks[mb_i - self.b_width as usize - 1][dir as usize];
                                    preds0.add(p[0], p[1]);
                                }
                            }
                            self.me.pred_x = median_pred(&preds0, true);
                            self.me.pred_y = median_pred(&preds0, false);
                            self.me.preds[0] = preds0;
                            self.me.search_umh(x_mb, y_mb, &mut mv);
                            self.mv_table[0][mb_i][dir as usize] = [mv[0] - x_mb, mv[1] - y_mb];
                        }
                        _ => return Err(EINVAL),
                    }
                    write_motion_vector(
                        &mut sd[mv_count * MOTION_VECTOR_SIZE..],
                        self.me.mb_size,
                        x_mb,
                        y_mb,
                        mv[0],
                        mv[1],
                        dir,
                    );
                    mv_count += 1;
                }
            }
        }

        out.side_data.push(rustmpeg_util::AVFrameSideData {
            type_: rustmpeg_util::frame_side_data::MOTION_VECTORS,
            buf: rustmpeg_util::AVBuffer::from_bytes(&sd),
            metadata: None,
        });
        Ok(Some(out))
    }
}

/// The median predictor of `search_mv` (EPZS / UMH): `mid_pred` over the
/// collected predictors, with the C fallbacks for 2/3/4 entries.
fn median_pred(p: &MePredictor, x: bool) -> i32 {
    let c = |i: usize| p.mvs[i][usize::from(!x)];
    match p.nb {
        4 => mid_pred(c(1), c(2), c(3)),
        3 => mid_pred(0, c(1), c(2)),
        2 => c(1),
        _ => 0,
    }
}

impl FilterInstance for MestimateFilter {
    fn name(&self) -> &str {
        "mestimate"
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
        self.filter_frame(Some(frame))?.ok_or(EAGAIN)
    }
}

// ================================================================ codecview
//
// vf_codecview.c: draws motion vectors / block partitions / QP tables over
// the frame. The drawing helpers are the C ones from this file (the MV code
// came from mpegvideo.c).

const MV_P_FOR: i32 = 1 << 0;
const MV_B_FOR: i32 = 1 << 1;
const MV_B_BACK: i32 = 1 << 2;
const MV_TYPE_FOR: i32 = 1 << 0;
const MV_TYPE_BACK: i32 = 1 << 1;
const FRAME_TYPE_I: i32 = 1 << 0;
const FRAME_TYPE_P: i32 = 1 << 1;
const FRAME_TYPE_B: i32 = 1 << 2;

/// One decoded QP table (`ff_qp_table_extract` output).
pub struct QpTable {
    /// 8-bit QP per 16x16 macroblock, raster order.
    pub table: Vec<i8>,
    /// Table width in macroblocks (`table_w`).
    pub w: i32,
    /// Table height in macroblocks (`table_h`).
    pub h: i32,
    /// `AVVideoEncParamsType` of the source parameters.
    pub qscale_type: i32,
}

/// `AVVideoEncParams` header offsets (x86-64 layout).
mod vep {
    pub const NB_BLOCKS: usize = 0;
    pub const BLOCKS_OFFSET: usize = 8;
    pub const BLOCK_SIZE: usize = 16;
    pub const TYPE: usize = 24;
    pub const QP: usize = 28;
}

fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn rd_usize(b: &[u8], o: usize) -> usize {
    usize::from_le_bytes(b[o..o + 8].try_into().expect("usize"))
}
fn rd_i32(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Parse `AVVideoEncParams` from a side data payload.
pub struct VideoEncParams<'a> {
    pub data: &'a [u8],
}

impl VideoEncParams<'_> {
    pub fn nb_blocks(&self) -> u32 {
        rd_u32(self.data, vep::NB_BLOCKS)
    }
    pub fn type_(&self) -> i32 {
        rd_i32(self.data, vep::TYPE)
    }
    pub fn qp(&self) -> i32 {
        rd_i32(self.data, vep::QP)
    }
    /// `av_video_enc_params_block(par, idx)` field access.
    pub fn block_src_x(&self, idx: u32) -> i32 {
        let off = rd_usize(self.data, vep::BLOCKS_OFFSET)
            + idx as usize * rd_usize(self.data, vep::BLOCK_SIZE);
        rd_i32(self.data, off)
    }
    pub fn block_src_y(&self, idx: u32) -> i32 {
        let off = rd_usize(self.data, vep::BLOCKS_OFFSET)
            + idx as usize * rd_usize(self.data, vep::BLOCK_SIZE);
        rd_i32(self.data, off + 4)
    }
    pub fn block_w(&self, idx: u32) -> i32 {
        let off = rd_usize(self.data, vep::BLOCKS_OFFSET)
            + idx as usize * rd_usize(self.data, vep::BLOCK_SIZE);
        rd_i32(self.data, off + 8)
    }
    pub fn block_h(&self, idx: u32) -> i32 {
        let off = rd_usize(self.data, vep::BLOCKS_OFFSET)
            + idx as usize * rd_usize(self.data, vep::BLOCK_SIZE);
        rd_i32(self.data, off + 12)
    }
    pub fn block_delta_qp(&self, idx: u32) -> i32 {
        let off = rd_usize(self.data, vep::BLOCKS_OFFSET)
            + idx as usize * rd_usize(self.data, vep::BLOCK_SIZE);
        rd_i32(self.data, off + 16)
    }
}

/// `ff_norm_qscale`.
pub fn norm_qscale(qscale: i32, type_: i32) -> i32 {
    // AV_VIDEO_ENC_PARAMS_MPEG2 == 2
    if type_ == 2 {
        qscale >> 1
    } else {
        qscale
    }
}

/// `ff_qp_table_extract`.
pub fn qp_table_extract(frame: &AVFrame) -> Result<Option<QpTable>, i32> {
    let Some(sd) = rustmpeg_util::av_frame_get_side_data(
        frame,
        rustmpeg_util::frame_side_data::VIDEO_ENC_PARAMS,
    ) else {
        return Ok(None);
    };
    let par = VideoEncParams { data: sd.data() };
    let mb_h = (frame.height + 15) / 16;
    let mb_w = (frame.width + 15) / 16;
    let nb_mb = mb_h * mb_w;
    // AV_VIDEO_ENC_PARAMS_MPEG2 == 2, AV_VIDEO_ENC_PARAMS_H264 == 1
    if (par.type_() != 2 && par.type_() != 1)
        || (par.nb_blocks() != 0 && par.nb_blocks() as i32 != nb_mb)
    {
        return Err(ENOSYS);
    }
    let mut table = vec![0i8; nb_mb.max(0) as usize];
    if par.nb_blocks() == 0 {
        for v in &mut table {
            *v = par.qp() as i8;
        }
    } else {
        for (i, v) in table.iter_mut().enumerate() {
            *v = (par.qp() + par.block_delta_qp(i as u32)) as i8;
        }
    }
    Ok(Some(QpTable {
        table,
        w: mb_w,
        h: mb_h,
        qscale_type: par.type_(),
    }))
}

/// Bounds-checked `buf[i] += v` with C `unsigned char` wrap.
#[inline]
fn put_px(buf: &mut [u8], idx: i64, v: i32) {
    if idx >= 0 && (idx as usize) < buf.len() {
        let i = idx as usize;
        buf[i] = buf[i].wrapping_add(v as u8);
    }
}

/// `clip_line`.
fn clip_line(sx: &mut i32, sy: &mut i32, ex: &mut i32, ey: &mut i32, maxx: i32) -> bool {
    if *sx > *ex {
        return clip_line(ex, ey, sx, sy, maxx);
    }
    if *sx < 0 {
        if *ex < 0 {
            return true;
        }
        *sy = (i64::from(*ey)
            + (i64::from(*sy) - i64::from(*ey)) * i64::from(*ex) / i64::from(*ex - *sx))
            as i32;
        *sx = 0;
    }
    if *ex > maxx {
        if *sx > maxx {
            return true;
        }
        *ey = (i64::from(*sy)
            + (i64::from(*ey) - i64::from(*sy)) * i64::from(maxx - *sx) / i64::from(*ex - *sx))
            as i32;
        *ex = maxx;
    }
    false
}

/// `draw_line`.
fn draw_line(
    buf: &mut [u8],
    mut sx: i32,
    mut sy: i32,
    mut ex: i32,
    mut ey: i32,
    w: i32,
    h: i32,
    stride: i32,
    color: i32,
) {
    if clip_line(&mut sx, &mut sy, &mut ex, &mut ey, w - 1) {
        return;
    }
    if clip_line(&mut sy, &mut sx, &mut ey, &mut ex, h - 1) {
        return;
    }
    sx = sx.clamp(0, w - 1);
    sy = sy.clamp(0, h - 1);
    ex = ex.clamp(0, w - 1);
    ey = ey.clamp(0, h - 1);
    let st = i64::from(stride);
    put_px(buf, i64::from(sy) * st + i64::from(sx), color);
    if (ex - sx).abs() > (ey - sy).abs() {
        let (mut sx, mut sy, mut ex, mut ey) = (sx, sy, ex, ey);
        if sx > ex {
            std::mem::swap(&mut sx, &mut ex);
            std::mem::swap(&mut sy, &mut ey);
        }
        let base = i64::from(sx) + i64::from(sy) * st;
        ex -= sx;
        let f = ((ey - sy) * (1 << 16)) / ex;
        for x in 0..=ex {
            let y = (x * f) >> 16;
            let fr = (x * f) & 0xFFFF;
            put_px(
                buf,
                base + i64::from(y) * st + i64::from(x),
                (color * (0x10000 - fr)) >> 16,
            );
            if fr != 0 {
                put_px(
                    buf,
                    base + i64::from(y + 1) * st + i64::from(x),
                    (color * fr) >> 16,
                );
            }
        }
    } else {
        let (mut sx, mut sy, mut ex, mut ey) = (sx, sy, ex, ey);
        if sy > ey {
            std::mem::swap(&mut sx, &mut ex);
            std::mem::swap(&mut sy, &mut ey);
        }
        let base = i64::from(sx) + i64::from(sy) * st;
        ey -= sy;
        let f = if ey != 0 { ((ex - sx) << 16) / ey } else { 0 };
        for y in 0..=ey {
            let x = (y * f) >> 16;
            let fr = (y * f) & 0xFFFF;
            put_px(
                buf,
                base + i64::from(y) * st + i64::from(x),
                (color * (0x10000 - fr)) >> 16,
            );
            if fr != 0 {
                put_px(
                    buf,
                    base + i64::from(y) * st + i64::from(x) + 1,
                    (color * fr) >> 16,
                );
            }
        }
    }
}

/// `draw_arrow`.
fn draw_arrow(
    buf: &mut [u8],
    mut sx: i32,
    mut sy: i32,
    mut ex: i32,
    mut ey: i32,
    w: i32,
    h: i32,
    stride: i32,
    color: i32,
    tail: i32,
    direction: i32,
) {
    if direction != 0 {
        std::mem::swap(&mut sx, &mut ex);
        std::mem::swap(&mut sy, &mut ey);
    }
    sx = sx.clamp(-100, w + 100);
    sy = sy.clamp(-100, h + 100);
    ex = ex.clamp(-100, w + 100);
    ey = ey.clamp(-100, h + 100);
    let dx = ex - sx;
    let dy = ey - sy;
    if dx * dx + dy * dy > 3 * 3 {
        let mut rx = dx + dy;
        let mut ry = -dx + dy;
        let length = ((((i64::from(rx) * i64::from(rx) + i64::from(ry) * i64::from(ry)) as u64)
            << 8) as f64)
            .sqrt() as i32;
        rx = rounded_div(rx * (3 << 4), length);
        ry = rounded_div(ry * (3 << 4), length);
        if tail != 0 {
            rx = -rx;
            ry = -ry;
        }
        draw_line(buf, sx, sy, sx + rx, sy + ry, w, h, stride, color);
        draw_line(buf, sx, sy, sx - ry, sy + rx, w, h, stride, color);
    }
    draw_line(buf, sx, sy, ex, ey, w, h, stride, color);
}

/// `draw_block_rectangle`.
fn draw_block_rectangle(buf: &mut [u8], sx: i32, sy: i32, w: i32, h: i32, stride: i32, color: i32) {
    let st = i64::from(stride);
    // the C caller passes `buf` already offset to the block's top row
    for x in sx..sx + w {
        put_px(buf, i64::from(sy) * st + i64::from(x), color);
    }
    for y in sy..sy + h {
        put_px(buf, i64::from(sx) + i64::from(y) * st, color);
        put_px(buf, i64::from(sx + w - 1) + i64::from(y) * st, color);
    }
}

/// `codecview` filter.
pub struct CodecviewFilter {
    /// `mv`: motion vectors to visualize (`pf`/`bf`/`bb`).
    pub mv: i32,
    /// `qp`: draw QP table on the chroma planes.
    pub qp: bool,
    /// `mv_type`: motion vector types (`fp`/`bp`).
    pub mv_type: i32,
    /// `frame_type`: frame types (`if`/`pf`/`bf`).
    pub frame_type: i32,
    /// `block`: draw block partitioning.
    pub block: bool,
    hsub: i32,
    vsub: i32,
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
}

impl CodecviewFilter {
    /// Parse `codecview` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            mv: 0,
            qp: false,
            mv_type: 0,
            frame_type: 0,
            block: false,
            hsub: 0,
            vsub: 0,
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_VIDEO,
                &[AV_PIX_FMT_YUV420P],
            )],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
        });
        let mv_names = [
            ("pf", f64::from(MV_P_FOR)),
            ("bf", f64::from(MV_B_FOR)),
            ("bb", f64::from(MV_B_BACK)),
        ];
        let mvt_names = [
            ("fp", f64::from(MV_TYPE_FOR)),
            ("bp", f64::from(MV_TYPE_BACK)),
        ];
        let ft_names = [
            ("if", f64::from(FRAME_TYPE_I)),
            ("pf", f64::from(FRAME_TYPE_P)),
            ("bf", f64::from(FRAME_TYPE_B)),
        ];
        walk_opts(
            args,
            &["mv", "qp", "mv_type", "frame_type", "block"],
            |k, v| match k {
                "mv" => {
                    s.mv = parse_flags_opt(&v, 0.0, &mv_names)?;
                    Ok(())
                }
                "qp" => {
                    s.qp = parse_bool_opt(&v)?;
                    Ok(())
                }
                "mv_type" | "mvt" => {
                    s.mv_type = parse_flags_opt(&v, 0.0, &mvt_names)?;
                    Ok(())
                }
                "frame_type" | "ft" => {
                    s.frame_type = parse_flags_opt(&v, 0.0, &ft_names)?;
                    Ok(())
                }
                "block" => {
                    s.block = parse_bool_opt(&v)?;
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        Ok(s)
    }

    /// `config_input`.
    pub fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if d.name != "yuv420p" {
            return Err(EINVAL);
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        Ok(())
    }

    /// `filter_frame`: draw all requested overlays in place.
    pub fn filter(&mut self, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if self.qp {
            if let Some(q) = qp_table_extract(&frame)? {
                let w = ceil_rshift(frame.width, self.hsub);
                let h = ceil_rshift(frame.height, self.vsub);
                let lzu = frame.linesize[1];
                let lzv = frame.linesize[2];
                for pi in 1..3usize {
                    let plane = frame.plane_mut(pi);
                    let ls = if pi == 1 { lzu } else { lzv };
                    for y in 0..h {
                        for x in 0..w {
                            let idx = (y >> 3) * q.w + (x >> 3);
                            let qp = norm_qscale(i32::from(q.table[idx as usize]), q.qscale_type)
                                * 128
                                / 31;
                            let pos = (y * ls + x) as usize;
                            if pos < plane.len() {
                                plane[pos] = qp as u8;
                            }
                        }
                    }
                }
            }
        }
        if self.block {
            let blocks: Vec<(i32, i32, i32, i32)> = match rustmpeg_util::av_frame_get_side_data(
                &frame,
                rustmpeg_util::frame_side_data::VIDEO_ENC_PARAMS,
            ) {
                Some(sd) => {
                    let par = VideoEncParams { data: sd.data() };
                    let mut v = Vec::new();
                    for block_idx in 0..par.nb_blocks() {
                        let mut x0 = i64::from(par.block_src_x(block_idx));
                        let mut y0 = i64::from(par.block_src_y(block_idx));
                        let mut x1 = x0 + i64::from(par.block_w(block_idx));
                        let mut y1 = y0 + i64::from(par.block_h(block_idx));
                        x0 = x0.max(0);
                        y0 = y0.max(0);
                        x1 = x1.min(i64::from(frame.width));
                        y1 = y1.min(i64::from(frame.height));
                        if x1 <= x0 || y1 <= y0 {
                            continue;
                        }
                        v.push((x0 as i32, y0 as i32, (x1 - x0) as i32, (y1 - y0) as i32));
                    }
                    v
                }
                None => Vec::new(),
            };
            let stride = frame.linesize[0];
            for (x0, y0, w, h) in blocks {
                let buf = frame.plane_mut(0);
                draw_block_rectangle(buf, x0, y0, w, h, stride, 100);
            }
        }
        if self.mv != 0 || self.mv_type != 0 {
            if let Some(sd) = rustmpeg_util::av_frame_get_side_data(
                &frame,
                rustmpeg_util::frame_side_data::MOTION_VECTORS,
            ) {
                let data = sd.data().to_vec();
                let n = data.len() / MOTION_VECTOR_SIZE;
                let is_iframe = (self.frame_type & FRAME_TYPE_I) != 0 && frame.pict_type == 1;
                let is_pframe = (self.frame_type & FRAME_TYPE_P) != 0 && frame.pict_type == 2;
                let is_bframe = (self.frame_type & FRAME_TYPE_B) != 0 && frame.pict_type == 3;
                for i in 0..n {
                    let e = &data[i * MOTION_VECTOR_SIZE..];
                    let source = read_mv_i32(e, 0);
                    let direction = i32::from(source > 0);
                    let src_x = read_mv_i16(e, 6);
                    let src_y = read_mv_i16(e, 8);
                    let dst_x = read_mv_i16(e, 10);
                    let dst_y = read_mv_i16(e, 12);
                    let draw = if self.mv_type != 0 {
                        let is_fp = direction == 0 && (self.mv_type & MV_TYPE_FOR) != 0;
                        let is_bp = direction == 1 && (self.mv_type & MV_TYPE_BACK) != 0;
                        (self.frame_type == 0 && (is_fp || is_bp))
                            || is_iframe && is_fp
                            || is_iframe && is_bp
                            || is_pframe && is_fp
                            || is_bframe && is_fp
                            || is_bframe && is_bp
                    } else {
                        (direction == 0 && (self.mv & MV_P_FOR) != 0 && frame.pict_type == 1)
                            || (direction == 0 && (self.mv & MV_B_FOR) != 0 && frame.pict_type == 3)
                            || (direction == 1
                                && (self.mv & MV_B_BACK) != 0
                                && frame.pict_type == 3)
                    };
                    if draw {
                        let w = frame.width;
                        let h = frame.height;
                        let stride = frame.linesize[0];
                        let buf = frame.plane_mut(0);
                        draw_arrow(
                            buf, dst_x, dst_y, src_x, src_y, w, h, stride, 100, 0, direction,
                        );
                    }
                }
            }
        }
        Ok(frame)
    }
}

/// `AV_OPT_TYPE_FLAGS` parsing (unit constants + expression).
fn parse_flags_opt(s: &str, default: f64, named: &[(&str, f64)]) -> Result<i32, i32> {
    Ok(llrint(eval_number(s, 0.0, f64::from(i32::MAX), named, default)?) as i32)
}

/// `AV_OPT_TYPE_BOOL` / named boolean strings (`set_string_bool()`).
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    match t.as_str() {
        "true" | "on" | "yes" | "1" => Ok(true),
        "false" | "off" | "no" | "0" => Ok(false),
        _ => Ok(llrint(eval_number(&t, 0.0, 1.0, &[], 0.0)?) != 0),
    }
}

impl FilterInstance for CodecviewFilter {
    fn name(&self) -> &str {
        "codecview"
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
        self.filter(frame)
    }
}

// ============================================================ minterpolate
//
// vf_minterpolate.c (+ scene_sad.c): motion-compensated frame interpolation.
// The OBMC weight tables are the literal upstream tables.

const ME_MODE_BIDIR: i32 = 0;
const ME_MODE_BILAT: i32 = 1;
const MC_MODE_OBMC: i32 = 0;
const MC_MODE_AOBMC: i32 = 1;
#[allow(dead_code)]
const SCD_METHOD_NONE: i32 = 0;
const SCD_METHOD_FDIFF: i32 = 1;
const NB_FRAMES: usize = 4;
const NB_PIXEL_MVS: usize = 32;
const NB_CLUSTERS: usize = 128;
const ALPHA_MAX: i32 = 1024;
const CLUSTER_THRESHOLD: i32 = 4;
const PX_WEIGHT_MAX: i32 = 255;

const OBMC_32: [u8; 1024] = [
    0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0, 0,
    0, 4, 4, 4, 8, 8, 8, 12, 12, 16, 16, 16, 20, 20, 20, 24, 24, 20, 20, 20, 16, 16, 16, 12, 12, 8,
    8, 8, 4, 4, 4, 0, 0, 4, 8, 8, 12, 12, 16, 20, 20, 24, 28, 28, 32, 32, 36, 40, 40, 36, 32, 32,
    28, 28, 24, 20, 20, 16, 12, 12, 8, 8, 4, 0, 0, 4, 8, 12, 16, 20, 24, 28, 28, 32, 36, 40, 44,
    48, 52, 56, 56, 52, 48, 44, 40, 36, 32, 28, 28, 24, 20, 16, 12, 8, 4, 0, 4, 8, 12, 16, 20, 24,
    28, 32, 40, 44, 48, 52, 56, 60, 64, 68, 68, 64, 60, 56, 52, 48, 44, 40, 32, 28, 24, 20, 16, 12,
    8, 4, 4, 8, 12, 20, 24, 32, 36, 40, 48, 52, 56, 64, 68, 76, 80, 84, 84, 80, 76, 68, 64, 56, 52,
    48, 40, 36, 32, 24, 20, 12, 8, 4, 4, 8, 16, 24, 28, 36, 44, 48, 56, 60, 68, 76, 80, 88, 96,
    100, 100, 96, 88, 80, 76, 68, 60, 56, 48, 44, 36, 28, 24, 16, 8, 4, 4, 12, 20, 28, 32, 40, 48,
    56, 64, 72, 80, 88, 92, 100, 108, 116, 116, 108, 100, 92, 88, 80, 72, 64, 56, 48, 40, 32, 28,
    20, 12, 4, 4, 12, 20, 28, 40, 48, 56, 64, 72, 80, 88, 96, 108, 116, 124, 132, 132, 124, 116,
    108, 96, 88, 80, 72, 64, 56, 48, 40, 28, 20, 12, 4, 4, 16, 24, 32, 44, 52, 60, 72, 80, 92, 100,
    108, 120, 128, 136, 148, 148, 136, 128, 120, 108, 100, 92, 80, 72, 60, 52, 44, 32, 24, 16, 4,
    4, 16, 28, 36, 48, 56, 68, 80, 88, 100, 112, 120, 132, 140, 152, 164, 164, 152, 140, 132, 120,
    112, 100, 88, 80, 68, 56, 48, 36, 28, 16, 4, 4, 16, 28, 40, 52, 64, 76, 88, 96, 108, 120, 132,
    144, 156, 168, 180, 180, 168, 156, 144, 132, 120, 108, 96, 88, 76, 64, 52, 40, 28, 16, 4, 8,
    20, 32, 44, 56, 68, 80, 92, 108, 120, 132, 144, 156, 168, 180, 192, 192, 180, 168, 156, 144,
    132, 120, 108, 92, 80, 68, 56, 44, 32, 20, 8, 8, 20, 32, 48, 60, 76, 88, 100, 116, 128, 140,
    156, 168, 184, 196, 208, 208, 196, 184, 168, 156, 140, 128, 116, 100, 88, 76, 60, 48, 32, 20,
    8, 8, 20, 36, 52, 64, 80, 96, 108, 124, 136, 152, 168, 180, 196, 212, 224, 224, 212, 196, 180,
    168, 152, 136, 124, 108, 96, 80, 64, 52, 36, 20, 8, 8, 24, 40, 56, 68, 84, 100, 116, 132, 148,
    164, 180, 192, 208, 224, 240, 240, 224, 208, 192, 180, 164, 148, 132, 116, 100, 84, 68, 56, 40,
    24, 8, 8, 24, 40, 56, 68, 84, 100, 116, 132, 148, 164, 180, 192, 208, 224, 240, 240, 224, 208,
    192, 180, 164, 148, 132, 116, 100, 84, 68, 56, 40, 24, 8, 8, 20, 36, 52, 64, 80, 96, 108, 124,
    136, 152, 168, 180, 196, 212, 224, 224, 212, 196, 180, 168, 152, 136, 124, 108, 96, 80, 64, 52,
    36, 20, 8, 8, 20, 32, 48, 60, 76, 88, 100, 116, 128, 140, 156, 168, 184, 196, 208, 208, 196,
    184, 168, 156, 140, 128, 116, 100, 88, 76, 60, 48, 32, 20, 8, 8, 20, 32, 44, 56, 68, 80, 92,
    108, 120, 132, 144, 156, 168, 180, 192, 192, 180, 168, 156, 144, 132, 120, 108, 92, 80, 68, 56,
    44, 32, 20, 8, 4, 16, 28, 40, 52, 64, 76, 88, 96, 108, 120, 132, 144, 156, 168, 180, 180, 168,
    156, 144, 132, 120, 108, 96, 88, 76, 64, 52, 40, 28, 16, 4, 4, 16, 28, 36, 48, 56, 68, 80, 88,
    100, 112, 120, 132, 140, 152, 164, 164, 152, 140, 132, 120, 112, 100, 88, 80, 68, 56, 48, 36,
    28, 16, 4, 4, 16, 24, 32, 44, 52, 60, 72, 80, 92, 100, 108, 120, 128, 136, 148, 148, 136, 128,
    120, 108, 100, 92, 80, 72, 60, 52, 44, 32, 24, 16, 4, 4, 12, 20, 28, 40, 48, 56, 64, 72, 80,
    88, 96, 108, 116, 124, 132, 132, 124, 116, 108, 96, 88, 80, 72, 64, 56, 48, 40, 28, 20, 12, 4,
    4, 12, 20, 28, 32, 40, 48, 56, 64, 72, 80, 88, 92, 100, 108, 116, 116, 108, 100, 92, 88, 80,
    72, 64, 56, 48, 40, 32, 28, 20, 12, 4, 4, 8, 16, 24, 28, 36, 44, 48, 56, 60, 68, 76, 80, 88,
    96, 100, 100, 96, 88, 80, 76, 68, 60, 56, 48, 44, 36, 28, 24, 16, 8, 4, 4, 8, 12, 20, 24, 32,
    36, 40, 48, 52, 56, 64, 68, 76, 80, 84, 84, 80, 76, 68, 64, 56, 52, 48, 40, 36, 32, 24, 20, 12,
    8, 4, 4, 8, 12, 16, 20, 24, 28, 32, 40, 44, 48, 52, 56, 60, 64, 68, 68, 64, 60, 56, 52, 48, 44,
    40, 32, 28, 24, 20, 16, 12, 8, 4, 0, 4, 8, 12, 16, 20, 24, 28, 28, 32, 36, 40, 44, 48, 52, 56,
    56, 52, 48, 44, 40, 36, 32, 28, 28, 24, 20, 16, 12, 8, 4, 0, 0, 4, 8, 8, 12, 12, 16, 20, 20,
    24, 28, 28, 32, 32, 36, 40, 40, 36, 32, 32, 28, 28, 24, 20, 20, 16, 12, 12, 8, 8, 4, 0, 0, 4,
    4, 4, 8, 8, 8, 12, 12, 16, 16, 16, 20, 20, 20, 24, 24, 20, 20, 20, 16, 16, 16, 12, 12, 8, 8, 8,
    4, 4, 4, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4,
    0, 0, 0, 0,
];

const OBMC_16: [u8; 256] = [
    0, 4, 4, 8, 8, 12, 12, 16, 16, 12, 12, 8, 8, 4, 4, 0, 4, 8, 16, 20, 28, 32, 40, 44, 44, 40, 32,
    28, 20, 16, 8, 4, 4, 16, 24, 36, 44, 56, 64, 76, 76, 64, 56, 44, 36, 24, 16, 4, 8, 20, 36, 48,
    64, 76, 92, 104, 104, 92, 76, 64, 48, 36, 20, 8, 8, 28, 44, 64, 80, 100, 116, 136, 136, 116,
    100, 80, 64, 44, 28, 8, 12, 32, 56, 76, 100, 120, 144, 164, 164, 144, 120, 100, 76, 56, 32, 12,
    12, 40, 64, 92, 116, 144, 168, 196, 196, 168, 144, 116, 92, 64, 40, 12, 16, 44, 76, 104, 136,
    164, 196, 224, 224, 196, 164, 136, 104, 76, 44, 16, 16, 44, 76, 104, 136, 164, 196, 224, 224,
    196, 164, 136, 104, 76, 44, 16, 12, 40, 64, 92, 116, 144, 168, 196, 196, 168, 144, 116, 92, 64,
    40, 12, 12, 32, 56, 76, 100, 120, 144, 164, 164, 144, 120, 100, 76, 56, 32, 12, 8, 28, 44, 64,
    80, 100, 116, 136, 136, 116, 100, 80, 64, 44, 28, 8, 8, 20, 36, 48, 64, 76, 92, 104, 104, 92,
    76, 64, 48, 36, 20, 8, 4, 16, 24, 36, 44, 56, 64, 76, 76, 64, 56, 44, 36, 24, 16, 4, 4, 8, 16,
    20, 28, 32, 40, 44, 44, 40, 32, 28, 20, 16, 8, 4, 0, 4, 4, 8, 8, 12, 12, 16, 16, 12, 12, 8, 8,
    4, 4, 0,
];

const OBMC_8: [u8; 64] = [
    4, 12, 20, 28, 28, 20, 12, 4, 12, 36, 60, 84, 84, 60, 36, 12, 20, 60, 100, 140, 140, 100, 60,
    20, 28, 84, 140, 196, 196, 140, 84, 28, 28, 84, 140, 196, 196, 140, 84, 28, 20, 60, 100, 140,
    140, 100, 60, 20, 12, 36, 60, 84, 84, 60, 36, 12, 4, 12, 20, 28, 28, 20, 12, 4,
];

const OBMC_4: [u8; 16] = [
    16, 48, 48, 16, 48, 144, 144, 48, 48, 144, 144, 48, 16, 48, 48, 16,
];

const OBMC_TAB_LINEAR: [&[u8]; 4] = [&OBMC_32, &OBMC_16, &OBMC_8, &OBMC_4];

/// `PixelMVS`.
#[derive(Clone, Copy)]
struct PixelMvs {
    mvs: [[i16; 2]; NB_PIXEL_MVS],
}

impl Default for PixelMvs {
    fn default() -> Self {
        Self {
            mvs: [[0; 2]; NB_PIXEL_MVS],
        }
    }
}

/// `PixelWeights`.
#[derive(Clone, Copy)]
struct PixelWeights {
    weights: [u32; NB_PIXEL_MVS],
}

impl Default for PixelWeights {
    fn default() -> Self {
        Self {
            weights: [0; NB_PIXEL_MVS],
        }
    }
}

/// `PixelRefs`.
#[derive(Clone, Copy)]
struct PixelRefs {
    refs: [i8; NB_PIXEL_MVS],
    nb: i32,
}

impl Default for PixelRefs {
    fn default() -> Self {
        Self {
            refs: [0; NB_PIXEL_MVS],
            nb: 0,
        }
    }
}

/// `Cluster`.
#[derive(Clone, Copy, Default)]
struct Cluster {
    sum: [i64; 2],
    nb: i32,
}

/// `Block`.
#[derive(Clone, Default)]
pub struct MiBlock {
    mvs: [[i16; 2]; 2],
    cid: i32,
    sbad: u64,
    sb: i32,
    subs: Option<Vec<MiBlock>>,
}

/// One slot of the four-frame ring.
#[derive(Default)]
struct MiFrame {
    avf: Option<AVFrame>,
    blocks: Vec<MiBlock>,
}

/// The `ADD_PIXELS` macro.
fn add_pixels(
    pixel_mvs: &mut PixelMvs,
    pixel_weights: &mut PixelWeights,
    pixel_refs: &mut PixelRefs,
    b_weight: i32,
    mv_x: i32,
    mv_y: i32,
    alpha: i32,
    x_min: i32,
    x_max: i32,
    y_min: i32,
    y_max: i32,
) {
    if b_weight == 0 || pixel_refs.nb + 1 >= NB_PIXEL_MVS as i32 {
        return;
    }
    let nb = pixel_refs.nb as usize;
    pixel_refs.refs[nb] = 1;
    pixel_weights.weights[nb] = (b_weight * (ALPHA_MAX - alpha)) as u32;
    pixel_mvs.mvs[nb][0] = (mv_x * alpha / ALPHA_MAX).clamp(x_min, x_max) as i16;
    pixel_mvs.mvs[nb][1] = (mv_y * alpha / ALPHA_MAX).clamp(y_min, y_max) as i16;
    pixel_refs.nb += 1;
    let nb = pixel_refs.nb as usize;
    pixel_refs.refs[nb] = 2;
    pixel_weights.weights[nb] = (b_weight * alpha) as u32;
    pixel_mvs.mvs[nb][0] = (-mv_x * (ALPHA_MAX - alpha) / ALPHA_MAX).clamp(x_min, x_max) as i16;
    pixel_mvs.mvs[nb][1] = (-mv_y * (ALPHA_MAX - alpha) / ALPHA_MAX).clamp(y_min, y_max) as i16;
    pixel_refs.nb += 1;
}

/// `ff_scene_sad_c` (8-bit path).
fn scene_sad(src1: &[u8], stride1: i32, src2: &[u8], stride2: i32, width: i32, height: i32) -> u64 {
    let mut sad = 0u64;
    for y in 0..height {
        for x in 0..width {
            let i1 = (y * stride1 + x) as usize;
            let i2 = (y * stride2 + x) as usize;
            sad += u64::from((i32::from(src1[i1]) - i32::from(src2[i2])).unsigned_abs());
        }
    }
    sad
}

/// `video_rate_abbrs[]` (`libavutil/parseutils.c`).
const VIDEO_RATE_ABBRS: &[(&str, AVRational)] = &[
    (
        "ntsc",
        AVRational {
            num: 30000,
            den: 1001,
        },
    ),
    ("pal", AVRational { num: 25, den: 1 }),
    (
        "qntsc",
        AVRational {
            num: 30000,
            den: 1001,
        },
    ),
    ("qpal", AVRational { num: 25, den: 1 }),
    (
        "sntsc",
        AVRational {
            num: 30000,
            den: 1001,
        },
    ),
    ("spal", AVRational { num: 25, den: 1 }),
    ("film", AVRational { num: 24, den: 1 }),
    (
        "ntsc-film",
        AVRational {
            num: 24000,
            den: 1001,
        },
    ),
];

/// `av_parse_ratio` (the `sscanf("%d:%d%c") == 2` fast path, else the
/// expression evaluator followed by `av_d2q`).
fn parse_ratio(t: &str, max: i32) -> Result<AVRational, i32> {
    if let Some((a, b)) = t.split_once(':') {
        if let (Ok(n), Ok(d)) = (a.trim().parse::<i32>(), b.trim().parse::<i32>()) {
            let (num, den, _) =
                rustmpeg_util::av_reduce(i64::from(n), i64::from(d), i64::from(max));
            return Ok(AVRational::new(num, den));
        }
    }
    let mut opaque = ();
    let d = rustmpeg_util::av_expr_parse_and_eval(t, &[], &[], &[], &[], &[], &[], &mut opaque)?;
    Ok(rustmpeg_util::av_d2q(d, max))
}

/// `av_parse_video_rate` (`AV_OPT_TYPE_VIDEO_RATE`).
fn parse_video_rate(s: &str) -> Result<AVRational, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some((_, r)) = VIDEO_RATE_ABBRS.iter().find(|(n, _)| *n == t) {
        return Ok(*r);
    }
    let mut rate = parse_ratio(t, 1_001_000)?;
    if rate.num == 0 || rate.den == 0 {
        rate = parse_ratio(t, i32::MAX)?;
    }
    if rate.num <= 0 || rate.den <= 0 {
        return Err(EINVAL);
    }
    Ok(rate)
}

/// `minterpolate` filter.
pub struct MinterpolateFilter {
    /// `fps` (output frame rate).
    pub frame_rate: AVRational,
    /// `mi_mode` (0 dup, 1 blend, 2 mci).
    pub mi_mode: i32,
    /// `mc_mode` (0 obmc, 1 aobmc).
    pub mc_mode: i32,
    /// `me_mode` (0 bidir, 1 bilat).
    pub me_mode: i32,
    /// `me` method.
    pub me_method: i32,
    /// `mb_size`.
    pub mb_size: i32,
    /// `search_param`.
    pub search_param: i32,
    /// `vsbmc`.
    pub vsbmc: i32,
    /// `scd` method.
    pub scd_method: i32,
    /// `scd_threshold`.
    pub scd_threshold: f64,

    me: MeContext,
    frames: Vec<MiFrame>,
    clusters: Vec<Cluster>,
    int_blocks: Vec<MiBlock>,
    pixel_mvs: Vec<PixelMvs>,
    pixel_weights: Vec<PixelWeights>,
    pixel_refs: Vec<PixelRefs>,
    mv_table: [Vec<[[i32; 2]; 2]>; 3],
    out_pts: i64,
    b_width: i32,
    b_height: i32,
    b_count: i32,
    log2_mb_size: i32,
    bitdepth: i32,
    scene_changed: bool,
    prev_mafd: f64,
    log2_chroma_w: i32,
    log2_chroma_h: i32,
    nb_planes: i32,
    width: i32,
    height: i32,
    format: i32,
    in_time_base: AVRational,
    out_time_base: AVRational,
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
}

/// `minterpolate` accepted formats.
pub const MINTERPOLATE_FORMATS: &[&str] = &[
    "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj444p", "yuvj440p",
    "yuvj422p", "yuvj420p", "yuvj411p", "yuva420p", "yuva422p", "yuva444p", "gray",
];

impl MinterpolateFilter {
    /// Parse `minterpolate` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            frame_rate: AVRational::new(60, 1),
            mi_mode: 2,
            mc_mode: MC_MODE_OBMC,
            me_mode: ME_MODE_BILAT,
            me_method: AV_ME_METHOD_EPZS,
            mb_size: 16,
            search_param: 32,
            vsbmc: 0,
            scd_method: SCD_METHOD_FDIFF,
            scd_threshold: 10.0,
            me: MeContext::default(),
            frames: (0..NB_FRAMES).map(|_| MiFrame::default()).collect(),
            clusters: vec![Cluster::default(); NB_CLUSTERS],
            int_blocks: Vec::new(),
            pixel_mvs: Vec::new(),
            pixel_weights: Vec::new(),
            pixel_refs: Vec::new(),
            mv_table: [Vec::new(), Vec::new(), Vec::new()],
            out_pts: 0,
            b_width: 0,
            b_height: 0,
            b_count: 0,
            log2_mb_size: 0,
            bitdepth: 8,
            scene_changed: false,
            prev_mafd: 0.0,
            log2_chroma_w: 0,
            log2_chroma_h: 0,
            nb_planes: 0,
            width: 0,
            height: 0,
            format: -1,
            in_time_base: AVRational::new(1, 25),
            out_time_base: AVRational::new(1, 60),
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_VIDEO,
                &MINTERPOLATE_FORMATS
                    .iter()
                    .filter_map(|n| av_pix_fmt_from_name(n))
                    .collect::<Vec<_>>(),
            )],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
        });
        let mi_modes = [("dup", 0.0), ("blend", 1.0), ("mci", 2.0)];
        let mc_modes = [("obmc", 0.0), ("aobmc", 1.0)];
        let me_modes = [("bidir", 0.0), ("bilat", 1.0)];
        let me_methods = [
            ("esa", f64::from(AV_ME_METHOD_ESA)),
            ("tss", f64::from(AV_ME_METHOD_TSS)),
            ("tdls", f64::from(AV_ME_METHOD_TDLS)),
            ("ntss", f64::from(AV_ME_METHOD_NTSS)),
            ("fss", f64::from(AV_ME_METHOD_FSS)),
            ("ds", f64::from(AV_ME_METHOD_DS)),
            ("hexbs", f64::from(AV_ME_METHOD_HEXBS)),
            ("epzs", f64::from(AV_ME_METHOD_EPZS)),
            ("umh", f64::from(AV_ME_METHOD_UMH)),
        ];
        let scd_methods = [("none", 0.0), ("fdiff", 1.0)];
        walk_opts(
            args,
            &[
                "fps",
                "mi_mode",
                "mc_mode",
                "me_mode",
                "me",
                "mb_size",
                "search_param",
                "vsbmc",
                "scd",
                "scd_threshold",
            ],
            |k, v| match k {
                "fps" => {
                    s.frame_rate = parse_video_rate(&v)?;
                    Ok(())
                }
                "mi_mode" => {
                    s.mi_mode = parse_int_unit(&v, 0.0, 2.0, 2.0, &mi_modes)?;
                    Ok(())
                }
                "mc_mode" => {
                    s.mc_mode = parse_int_unit(&v, 0.0, 1.0, 0.0, &mc_modes)?;
                    Ok(())
                }
                "me_mode" => {
                    s.me_mode = parse_int_unit(&v, 0.0, 1.0, 1.0, &me_modes)?;
                    Ok(())
                }
                "me" => {
                    s.me_method = parse_int_unit(&v, 1.0, 9.0, 8.0, &me_methods)?;
                    Ok(())
                }
                "mb_size" => {
                    s.mb_size = parse_int_opt(&v, 4.0, 16.0, 16.0)?;
                    Ok(())
                }
                "search_param" => {
                    s.search_param = parse_int_opt(&v, 4.0, f64::from(i32::MAX), 32.0)?;
                    Ok(())
                }
                "vsbmc" => {
                    s.vsbmc = parse_int_opt(&v, 0.0, 1.0, 0.0)?;
                    Ok(())
                }
                "scd" => {
                    s.scd_method = parse_int_unit(&v, 0.0, 1.0, 1.0, &scd_methods)?;
                    Ok(())
                }
                "scd_threshold" => {
                    s.scd_threshold = eval_number(&v, 0.0, 100.0, &[], 10.0)?;
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        Ok(s)
    }

    /// `config_input`: geometry, block tables and per-pixel motion buffers.
    pub fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !MINTERPOLATE_FORMATS.contains(&d.name) {
            return Err(EINVAL);
        }
        self.format = link.format;
        self.width = link.w;
        self.height = link.h;
        self.in_time_base = link.time_base;
        self.out_time_base = AVRational::new(self.frame_rate.den, self.frame_rate.num);
        self.log2_chroma_h = d.log2_chroma_h;
        self.log2_chroma_w = d.log2_chroma_w;
        self.bitdepth = d.comp[0].depth;
        self.nb_planes = plane_count(&d) as i32;

        self.log2_mb_size = ceil_log2(self.mb_size);
        self.mb_size = 1 << self.log2_mb_size;

        self.b_width = self.width >> self.log2_mb_size;
        self.b_height = self.height >> self.log2_mb_size;
        self.b_count = self.b_width * self.b_height;

        for frame in &mut self.frames {
            frame.blocks = vec![MiBlock::default(); self.b_count.max(0) as usize];
        }

        if self.mi_mode == 2 {
            if self.b_width < 2 || self.b_height < 2 {
                return Err(EINVAL);
            }
            self.me.init(
                self.mb_size,
                self.search_param,
                self.width,
                self.height,
                0,
                (self.b_width - 1) << self.log2_mb_size,
                0,
                (self.b_height - 1) << self.log2_mb_size,
            );
            self.me.cost = if self.me_mode == ME_MODE_BIDIR {
                MeCost::SadOb
            } else {
                MeCost::SbadOb
            };

            let npix = (self.width * self.height).max(0) as usize;
            self.pixel_mvs = vec![PixelMvs::default(); npix];
            self.pixel_weights = vec![PixelWeights::default(); npix];
            self.pixel_refs = vec![PixelRefs::default(); npix];

            if self.me_mode == ME_MODE_BILAT {
                self.int_blocks = vec![MiBlock::default(); self.b_count.max(0) as usize];
            }

            if self.me_method == AV_ME_METHOD_EPZS {
                for t in &mut self.mv_table {
                    *t = vec![[[0; 2]; 2]; self.b_count.max(0) as usize];
                }
            }
        }
        if self.scd_method == SCD_METHOD_FDIFF && self.bitdepth > 8 {
            return Err(EINVAL);
        }
        Ok(())
    }

    /// `filter_frame`: pipeline the input and emit every due output frame.
    pub fn filter_frame(&mut self, avf_in: AVFrame) -> Result<Vec<AVFrame>, i32> {
        let mut out = Vec::new();
        if avf_in.pts == rustmpeg_util::AV_NOPTS_VALUE {
            out.push(avf_in);
            return Ok(out);
        }
        let last = self.frames[NB_FRAMES - 1].avf.as_ref().map(|f| f.pts);
        if last.is_none() || avf_in.pts < last.unwrap() {
            self.out_pts =
                rustmpeg_util::av_rescale_q(avf_in.pts, self.in_time_base, self.out_time_base);
        }
        if self.frames[NB_FRAMES - 1].avf.is_none() {
            self.inject_frame(avf_in.clone_ref())?;
        }
        self.inject_frame(avf_in)?;
        if self.frames[0].avf.is_none() {
            return Ok(out);
        }
        self.scene_changed = self.detect_scene_change();
        loop {
            let f2_pts = self.frames[2].avf.as_ref().expect("frame 2").pts;
            if rustmpeg_util::av_compare_ts(
                self.out_pts,
                self.out_time_base,
                f2_pts,
                self.in_time_base,
            ) > 0
            {
                break;
            }
            let mut avf_out = alloc_video_frame(self.format, self.width, self.height)?;
            let f3 = self.frames[NB_FRAMES - 1].avf.as_ref().expect("frame 3");
            rustmpeg_util::av_frame_copy_props(&mut avf_out, f3);
            avf_out.pts = self.out_pts;
            self.out_pts += 1;
            avf_out.duration = 1;
            self.interpolate(&mut avf_out);
            out.push(avf_out);
        }
        Ok(out)
    }

    /// `inject_frame`: rotate the ring and run the configured motion search.
    fn inject_frame(&mut self, avf_in: AVFrame) -> Result<(), i32> {
        self.frames[0].avf = None;
        let mut frame_tmp = std::mem::take(&mut self.frames[0]);
        for i in 0..NB_FRAMES - 1 {
            self.frames[i] = std::mem::take(&mut self.frames[i + 1]);
        }
        self.frames[NB_FRAMES - 1] = std::mem::take(&mut frame_tmp);
        self.frames[NB_FRAMES - 1].avf = Some(avf_in);

        if self.mi_mode == 2 {
            if self.me_method == AV_ME_METHOD_EPZS {
                self.mv_table[2] = self.mv_table[1].clone();
                self.mv_table[1] = self.mv_table[0].clone();
            }

            if self.me_mode == ME_MODE_BIDIR {
                if self.frames[1].avf.is_some() {
                    let f2 = self.frames[2].avf.clone().expect("frame 2");
                    let f1 = self.frames[1].avf.clone().expect("frame 1");
                    let f3 = self.frames[3].avf.clone().expect("frame 3");
                    let mut blocks = std::mem::take(&mut self.frames[2].blocks);
                    for dir in 0..2 {
                        self.me.linesize_cur = f2.linesize[0].max(0);
                        let rf = if dir == 1 { &f3 } else { &f1 };
                        self.me.linesize_ref = rf.linesize[0].max(0);
                        self.me.cur = f2.plane(0).to_vec();
                        self.me.refr = rf.plane(0).to_vec();
                        for mb_y in 0..self.b_height {
                            for mb_x in 0..self.b_width {
                                self.search_mv(&mut blocks, mb_x, mb_y, dir);
                            }
                        }
                    }
                    self.frames[2].blocks = blocks;
                }
            } else if self.me_mode == ME_MODE_BILAT {
                if self.frames[0].avf.is_none() {
                    return Ok(());
                }
                let f1 = self.frames[1].avf.clone().expect("frame 1");
                let f2 = self.frames[2].avf.clone().expect("frame 2");
                self.me.linesize_cur = f1.linesize[0].max(0);
                self.me.linesize_ref = f2.linesize[0].max(0);
                self.me.cur = f1.plane(0).to_vec();
                self.me.refr = f2.plane(0).to_vec();

                self.bilateral_me();

                if self.mc_mode == MC_MODE_AOBMC {
                    for mb_y in 0..self.b_height {
                        for mb_x in 0..self.b_width {
                            let mb_i = (mb_x + mb_y * self.b_width) as usize;
                            let x_mb = mb_x << self.log2_mb_size;
                            let y_mb = mb_y << self.log2_mb_size;
                            let mv = self.int_blocks[mb_i].mvs[0];
                            self.int_blocks[mb_i].sbad = self.me.get_sbad(
                                x_mb,
                                y_mb,
                                x_mb + i32::from(mv[0]),
                                y_mb + i32::from(mv[1]),
                            );
                        }
                    }
                }

                if self.vsbmc != 0 {
                    for c in &mut self.clusters {
                        c.sum = [0; 2];
                        c.nb = 0;
                    }
                    for mb_y in 0..self.b_height {
                        for mb_x in 0..self.b_width {
                            let mb_i = (mb_x + mb_y * self.b_width) as usize;
                            self.clusters[0].sum[0] += i64::from(self.int_blocks[mb_i].mvs[0][0]);
                            self.clusters[0].sum[1] += i64::from(self.int_blocks[mb_i].mvs[0][1]);
                        }
                    }
                    self.clusters[0].nb = self.b_count;
                    self.cluster_mvs()?;
                }
            }
        }
        Ok(())
    }

    /// `bilateral_me`.
    fn bilateral_me(&mut self) {
        let mut blocks = std::mem::take(&mut self.int_blocks);
        for block in &mut blocks {
            block.cid = 0;
            block.sb = 0;
            block.mvs[0] = [0, 0];
        }
        for mb_y in 0..self.b_height {
            for mb_x in 0..self.b_width {
                self.search_mv(&mut blocks, mb_x, mb_y, 0);
            }
        }
        self.int_blocks = blocks;
    }

    /// `search_mv`.
    fn search_mv(&mut self, blocks: &mut [MiBlock], mb_x: i32, mb_y: i32, dir: i32) {
        let x_mb = mb_x << self.log2_mb_size;
        let y_mb = mb_y << self.log2_mb_size;
        let mb_i = (mb_x + mb_y * self.b_width) as usize;
        let mut mv = [x_mb, y_mb];
        match self.me_method {
            AV_ME_METHOD_ESA => {
                self.me.search_esa(x_mb, y_mb, &mut mv);
            }
            AV_ME_METHOD_TSS => {
                self.me.search_tss(x_mb, y_mb, &mut mv);
            }
            AV_ME_METHOD_TDLS => {
                self.me.search_tdls(x_mb, y_mb, &mut mv);
            }
            AV_ME_METHOD_NTSS => {
                self.me.search_ntss(x_mb, y_mb, &mut mv);
            }
            AV_ME_METHOD_FSS => {
                self.me.search_fss(x_mb, y_mb, &mut mv);
            }
            AV_ME_METHOD_DS => {
                self.me.search_ds(x_mb, y_mb, &mut mv);
            }
            AV_ME_METHOD_HEXBS => {
                self.me.search_hexbs(x_mb, y_mb, &mut mv);
            }
            AV_ME_METHOD_EPZS => {
                let mut preds0 = MePredictor::default();
                let mut preds1 = MePredictor::default();
                preds0.add(0, 0);
                if mb_x > 0 {
                    let p = self.mv_table[0][mb_i - 1][dir as usize];
                    preds0.add(p[0], p[1]);
                }
                if mb_y > 0 {
                    let p = self.mv_table[0][mb_i - self.b_width as usize][dir as usize];
                    preds0.add(p[0], p[1]);
                    if mb_x + 1 < self.b_width {
                        let p = self.mv_table[0][mb_i - self.b_width as usize + 1][dir as usize];
                        preds0.add(p[0], p[1]);
                    } else if mb_x > 0 {
                        let p = self.mv_table[0][mb_i - self.b_width as usize - 1][dir as usize];
                        preds0.add(p[0], p[1]);
                    }
                }
                self.me.pred_x = median_pred(&preds0, true);
                self.me.pred_y = median_pred(&preds0, false);
                let p = self.mv_table[1][mb_i][dir as usize];
                preds0.add(p[0], p[1]);
                let p2 = self.mv_table[2][mb_i][dir as usize];
                preds1.add(p[0] + (p[0] - p2[0]), p[1] + (p[1] - p2[1]));
                if mb_x > 0 {
                    let p = self.mv_table[1][mb_i - 1][dir as usize];
                    preds1.add(p[0], p[1]);
                }
                if mb_y > 0 {
                    let p = self.mv_table[1][mb_i - self.b_width as usize][dir as usize];
                    preds1.add(p[0], p[1]);
                }
                if mb_x + 1 < self.b_width {
                    let p = self.mv_table[1][mb_i + 1][dir as usize];
                    preds1.add(p[0], p[1]);
                }
                if mb_y + 1 < self.b_height {
                    let p = self.mv_table[1][mb_i + self.b_width as usize][dir as usize];
                    preds1.add(p[0], p[1]);
                }
                self.me.preds[0] = preds0;
                self.me.preds[1] = preds1;
                self.me.search_epzs(x_mb, y_mb, &mut mv);
                self.mv_table[0][mb_i][dir as usize] = [mv[0] - x_mb, mv[1] - y_mb];
            }
            AV_ME_METHOD_UMH => {
                let mut preds0 = MePredictor::default();
                preds0.add(0, 0);
                if mb_x > 0 {
                    let p = blocks[mb_i - 1].mvs[dir as usize];
                    preds0.add(i32::from(p[0]), i32::from(p[1]));
                }
                if mb_y > 0 {
                    let p = blocks[mb_i - self.b_width as usize].mvs[dir as usize];
                    preds0.add(i32::from(p[0]), i32::from(p[1]));
                    if mb_x + 1 < self.b_width {
                        let p = blocks[mb_i - self.b_width as usize + 1].mvs[dir as usize];
                        preds0.add(i32::from(p[0]), i32::from(p[1]));
                    } else if mb_x > 0 {
                        let p = blocks[mb_i - self.b_width as usize - 1].mvs[dir as usize];
                        preds0.add(i32::from(p[0]), i32::from(p[1]));
                    }
                }
                self.me.pred_x = median_pred(&preds0, true);
                self.me.pred_y = median_pred(&preds0, false);
                self.me.preds[0] = preds0;
                self.me.search_umh(x_mb, y_mb, &mut mv);
            }
            _ => {}
        }
        blocks[mb_i].mvs[dir as usize] = [(mv[0] - x_mb) as i16, (mv[1] - y_mb) as i16];
    }

    /// `var_size_bme`.
    fn var_size_bme(
        &mut self,
        block: &mut MiBlock,
        x_mb: i32,
        y_mb: i32,
        n: i32,
    ) -> Result<(), i32> {
        let mb_size = self.me.mb_size;
        let search_param = self.me.search_param;

        self.me.mb_size = 1 << n;
        let cost_old = self.me.get_cost(
            x_mb,
            y_mb,
            x_mb + i32::from(block.mvs[0][0]),
            y_mb + i32::from(block.mvs[0][1]),
        );
        self.me.mb_size = mb_size;

        if cost_old == 0 {
            block.sb = 0;
            return Ok(());
        }

        if block.subs.is_none() {
            block.subs = Some(vec![MiBlock::default(); 4]);
        }
        block.sb = 1;
        for y in 0..2 {
            for x in 0..2 {
                let (cost_sb, mv_x, mv_y);
                {
                    let sb = &mut block.subs.as_mut().expect("subs")[(x + y * 2) as usize];
                    let mut mv = [
                        x_mb + i32::from(block.mvs[0][0]),
                        y_mb + i32::from(block.mvs[0][1]),
                    ];
                    self.me.mb_size = 1 << (n - 1);
                    self.me.search_param = 2;
                    self.me.pred_x = i32::from(block.mvs[0][0]);
                    self.me.pred_y = i32::from(block.mvs[0][1]);
                    cost_sb = self.me.search_ds(
                        x_mb + i32::from(block.mvs[0][0]),
                        y_mb + i32::from(block.mvs[0][1]),
                        &mut mv,
                    );
                    mv_x = mv[0] - x_mb;
                    mv_y = mv[1] - y_mb;
                    self.me.mb_size = mb_size;
                    self.me.search_param = search_param;
                    let _ = sb;
                }
                if cost_sb < cost_old / 4 {
                    let sb = &mut block.subs.as_mut().expect("subs")[(x + y * 2) as usize];
                    sb.mvs[0][0] = mv_x as i16;
                    sb.mvs[0][1] = mv_y as i16;
                    if n > 1 {
                        self.var_size_bme(sb, x_mb + (x << (n - 1)), y_mb + (y << (n - 1)), n - 1)?;
                    } else {
                        sb.sb = 0;
                    }
                } else {
                    block.sb = 0;
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// `cluster_mvs`.
    fn cluster_mvs(&mut self) -> Result<(), i32> {
        let mut c_max = 0i32;
        loop {
            let mut changed = false;
            for mb_y in 0..self.b_height {
                for mb_x in 0..self.b_width {
                    let mb_i = (mb_x + mb_y * self.b_width) as usize;
                    let mut c = self.int_blocks[mb_i].cid;
                    let cluster = self.clusters[c as usize];
                    let mv_x = i32::from(self.int_blocks[mb_i].mvs[0][0]);
                    let mv_y = i32::from(self.int_blocks[mb_i].mvs[0][1]);
                    if cluster.nb < 2 {
                        continue;
                    }
                    let avg_x = (cluster.sum[0] / i64::from(cluster.nb)) as i32;
                    let avg_y = (cluster.sum[1] / i64::from(cluster.nb)) as i32;
                    let dx = avg_x - mv_x;
                    let dy = avg_y - mv_y;
                    if dx.abs() > CLUSTER_THRESHOLD || dy.abs() > CLUSTER_THRESHOLD {
                        for d in 1..5 {
                            for y in (mb_y - d).max(0)..(mb_y + d + 1).min(self.b_height) {
                                for x in (mb_x - d).max(0)..(mb_x + d + 1).min(self.b_width) {
                                    let nb = &self.int_blocks[(x + y * self.b_width) as usize];
                                    if nb.cid > self.int_blocks[mb_i].cid {
                                        if nb.cid < c || c == self.int_blocks[mb_i].cid {
                                            c = nb.cid;
                                        }
                                    }
                                }
                            }
                        }
                        if c == self.int_blocks[mb_i].cid {
                            c = c_max + 1;
                        }
                        if c >= NB_CLUSTERS as i32 {
                            continue;
                        }
                        let old_cid = self.int_blocks[mb_i].cid as usize;
                        let cn = self.clusters[c as usize];
                        self.clusters[c as usize].sum[0] = cn.sum[0] + i64::from(mv_x);
                        self.clusters[c as usize].sum[1] = cn.sum[1] + i64::from(mv_y);
                        self.clusters[c as usize].nb = cn.nb + 1;
                        let co = self.clusters[old_cid];
                        self.clusters[old_cid].sum[0] = co.sum[0] - i64::from(mv_x);
                        self.clusters[old_cid].sum[1] = co.sum[1] - i64::from(mv_y);
                        self.clusters[old_cid].nb = co.nb - 1;
                        c_max = c_max.max(c);
                        self.int_blocks[mb_i].cid = c;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // find boundaries
        for mb_y in 0..self.b_height {
            for mb_x in 0..self.b_width {
                let mb_i = (mb_x + mb_y * self.b_width) as usize;
                for y in (mb_y - 1).max(0)..(mb_y + 2).min(self.b_height) {
                    for x in (mb_x - 1).max(0)..(mb_x + 2).min(self.b_width) {
                        let dx = x - mb_x;
                        let dy = y - mb_y;
                        if ((x - mb_x) != 0 && (y - mb_y) != 0) || (dx == 0 && dy == 0) {
                            continue;
                        }
                        if mb_x == 0
                            || mb_y == 0
                            || mb_x == self.b_width - 1
                            || mb_y == self.b_height - 1
                        {
                            continue;
                        }
                        let cid = self.int_blocks[mb_i].cid;
                        if cid != self.int_blocks[(x + y * self.b_width) as usize].cid {
                            let cond1 = dx == 0
                                && cid
                                    == self.int_blocks[(x + (mb_y - dy) * self.b_width) as usize]
                                        .cid;
                            let cond2 = dy == 0
                                && cid
                                    == self.int_blocks[((mb_x - dx) + y * self.b_width) as usize]
                                        .cid;
                            if cond1 || cond2 {
                                let mut blocks = std::mem::take(&mut self.int_blocks);
                                let r = self.var_size_bme(
                                    &mut blocks[mb_i],
                                    mb_x << self.log2_mb_size,
                                    mb_y << self.log2_mb_size,
                                    self.log2_mb_size,
                                );
                                self.int_blocks = blocks;
                                r?;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// `var_size_bmc`.
    fn var_size_bmc(&mut self, block: &mut MiBlock, x_mb: i32, y_mb: i32, n: i32, alpha: i32) {
        let width = self.width;
        for sb_y in 0..2 {
            for sb_x in 0..2 {
                let sb = &mut block.subs.as_mut().expect("subs")[(sb_x + sb_y * 2) as usize];
                if sb.sb != 0 {
                    // Recurse: the child tree borrows from `sb`; take it out first.
                    let mut sub = std::mem::take(sb);
                    self.var_size_bmc(
                        &mut sub,
                        x_mb + (sb_x << (n - 1)),
                        y_mb + (sb_y << (n - 1)),
                        n - 1,
                        alpha,
                    );
                    block.subs.as_mut().expect("subs")[(sb_x + sb_y * 2) as usize] = sub;
                } else {
                    let mv_x = i32::from(sb.mvs[0][0]) * 2;
                    let mv_y = i32::from(sb.mvs[0][1]) * 2;
                    let start_x = x_mb + (sb_x << (n - 1));
                    let start_y = y_mb + (sb_y << (n - 1));
                    let end_x = start_x + (1 << (n - 1));
                    let end_y = start_y + (1 << (n - 1));
                    let _ = width;
                    for y in start_y..end_y {
                        let y_min = -y;
                        let y_max = self.height - y - 1;
                        for x in start_x..end_x {
                            let x_min = -x;
                            let x_max = self.width - x - 1;
                            let pi = (x + y * self.width) as usize;
                            let mut pm = self.pixel_mvs[pi];
                            let mut pw = self.pixel_weights[pi];
                            let mut pr = self.pixel_refs[pi];
                            add_pixels(
                                &mut pm,
                                &mut pw,
                                &mut pr,
                                PX_WEIGHT_MAX,
                                mv_x,
                                mv_y,
                                alpha,
                                x_min,
                                x_max,
                                y_min,
                                y_max,
                            );
                            self.pixel_mvs[pi] = pm;
                            self.pixel_weights[pi] = pw;
                            self.pixel_refs[pi] = pr;
                        }
                    }
                }
            }
        }
    }

    /// `bilateral_obmc`.
    fn bilateral_obmc(
        &mut self,
        block_mvs: [i16; 2],
        mb_x: i32,
        mb_y: i32,
        alpha: i32,
        blocks: &[MiBlock],
    ) {
        let width = self.width;
        let height = self.height;
        let mut sbads = [0u64; 9];

        let mv_x = i32::from(block_mvs[0]) * 2;
        let mv_y = i32::from(block_mvs[1]) * 2;

        if self.mc_mode == MC_MODE_AOBMC {
            for nb_y in (mb_y - 1).max(0)..(mb_y + 2).min(self.b_height) {
                for nb_x in (mb_x - 1).max(0)..(mb_x + 2).min(self.b_width) {
                    let x_nb = nb_x << self.log2_mb_size;
                    let y_nb = nb_y << self.log2_mb_size;
                    if nb_x - mb_x != 0 || nb_y - mb_y != 0 {
                        let i = (nb_x - mb_x + 1 + (nb_y - mb_y + 1) * 3) as usize;
                        sbads[i] = self.me.get_sbad(
                            x_nb,
                            y_nb,
                            x_nb + i32::from(block_mvs[0]),
                            y_nb + i32::from(block_mvs[1]),
                        );
                    }
                }
            }
        }

        let start_x = (mb_x << self.log2_mb_size) - self.mb_size / 2;
        let start_y = (mb_y << self.log2_mb_size) - self.mb_size / 2;
        let startc_x = start_x.clamp(0, width - 1);
        let startc_y = start_y.clamp(0, height - 1);
        let endc_x = (start_x + (2 << self.log2_mb_size)).clamp(0, width - 1);
        let endc_y = (start_y + (2 << self.log2_mb_size)).clamp(0, height - 1);
        let tab = OBMC_TAB_LINEAR[(4 - self.log2_mb_size) as usize];

        for y in startc_y..endc_y {
            let y_min = -y;
            let y_max = height - y - 1;
            for x in startc_x..endc_x {
                let x_min = -x;
                let x_max = width - x - 1;
                let mut obmc_weight = i32::from(
                    tab[((x - start_x) + ((y - start_y) << (self.log2_mb_size + 1))) as usize],
                );
                if self.mc_mode == MC_MODE_AOBMC {
                    let nb_x = (((x - start_x) >> (self.log2_mb_size - 1)) * 2 - 3) / 2;
                    let nb_y = (((y - start_y) >> (self.log2_mb_size - 1)) * 2 - 3) / 2;
                    if (nb_x != 0 || nb_y != 0)
                        && mb_x + nb_x < self.b_width
                        && mb_y + nb_y < self.b_height
                        && mb_x + nb_x >= 0
                        && mb_y + nb_y >= 0
                    {
                        let sbad = sbads[(nb_x + 1 + (nb_y + 1) * 3) as usize];
                        let nb = &blocks[(mb_x + nb_x + (mb_y + nb_y) * self.b_width) as usize];
                        if sbad != 0 && sbad != u64::MAX && nb.sbad != u64::MAX {
                            let phi = (i64::from(ALPHA_MAX) * nb.sbad as i64 / sbad as i64)
                                .clamp(0, i64::from(ALPHA_MAX));
                            obmc_weight =
                                (i64::from(obmc_weight) * phi / i64::from(ALPHA_MAX)) as i32;
                        }
                    }
                }
                let pi = (x + y * width) as usize;
                let mut pm = self.pixel_mvs[pi];
                let mut pw = self.pixel_weights[pi];
                let mut pr = self.pixel_refs[pi];
                add_pixels(
                    &mut pm,
                    &mut pw,
                    &mut pr,
                    obmc_weight,
                    mv_x,
                    mv_y,
                    alpha,
                    x_min,
                    x_max,
                    y_min,
                    y_max,
                );
                self.pixel_mvs[pi] = pm;
                self.pixel_weights[pi] = pw;
                self.pixel_refs[pi] = pr;
            }
        }
    }

    /// `bidirectional_obmc`.
    fn bidirectional_obmc(&mut self, alpha: i32) {
        let width = self.width;
        let height = self.height;
        for r in &mut self.pixel_refs {
            r.nb = 0;
        }
        for dir in 0..2 {
            let a = if dir != 0 { alpha } else { ALPHA_MAX - alpha };
            for mb_y in 0..self.b_height {
                for mb_x in 0..self.b_width {
                    let mb_i = (mb_x + mb_y * self.b_width) as usize;
                    let mut mv_x = i32::from(
                        self.frames[(2 - dir) as usize].blocks[mb_i].mvs[dir as usize][0],
                    );
                    let mut mv_y = i32::from(
                        self.frames[(2 - dir) as usize].blocks[mb_i].mvs[dir as usize][1],
                    );
                    let start_x =
                        (mb_x << self.log2_mb_size) - self.mb_size / 2 + mv_x * a / ALPHA_MAX;
                    let start_y =
                        (mb_y << self.log2_mb_size) - self.mb_size / 2 + mv_y * a / ALPHA_MAX;
                    let startc_x = start_x.clamp(0, width - 1);
                    let startc_y = start_y.clamp(0, height - 1);
                    let endc_x = (start_x + (2 << self.log2_mb_size)).clamp(0, width - 1);
                    let endc_y = (start_y + (2 << self.log2_mb_size)).clamp(0, height - 1);
                    if dir != 0 {
                        mv_x = -mv_x;
                        mv_y = -mv_y;
                    }
                    let tab = OBMC_TAB_LINEAR[(4 - self.log2_mb_size) as usize];
                    for y in startc_y..endc_y {
                        let y_min = -y;
                        let y_max = height - y - 1;
                        for x in startc_x..endc_x {
                            let x_min = -x;
                            let x_max = width - x - 1;
                            let obmc_weight = i32::from(
                                tab[((x - start_x) + ((y - start_y) << (self.log2_mb_size + 1)))
                                    as usize],
                            );
                            let pi = (x + y * width) as usize;
                            let mut pm = self.pixel_mvs[pi];
                            let mut pw = self.pixel_weights[pi];
                            let mut pr = self.pixel_refs[pi];
                            add_pixels(
                                &mut pm,
                                &mut pw,
                                &mut pr,
                                obmc_weight,
                                mv_x,
                                mv_y,
                                alpha,
                                x_min,
                                x_max,
                                y_min,
                                y_max,
                            );
                            self.pixel_mvs[pi] = pm;
                            self.pixel_weights[pi] = pw;
                            self.pixel_refs[pi] = pr;
                        }
                    }
                }
            }
        }
    }

    /// `set_frame_data`.
    fn set_frame_data(&mut self, alpha: i32, avf_out: &mut AVFrame) {
        let width = avf_out.width;
        let height = avf_out.height;
        for plane in 0..self.nb_planes as usize {
            let chroma = plane == 1 || plane == 2;
            for y in 0..height {
                for x in 0..width {
                    let pi = (x + y * width) as usize;
                    let pm = self.pixel_mvs[pi];
                    let pw = self.pixel_weights[pi];
                    let pr = self.pixel_refs[pi];
                    let mut weight_sum = 0u32;
                    for i in 0..pr.nb as usize {
                        weight_sum += pw.weights[i];
                    }
                    let mut pm = pm;
                    let mut pw = pw;
                    let mut pr = pr;
                    if weight_sum == 0 || pr.nb == 0 {
                        pw.weights[0] = (ALPHA_MAX - alpha) as u32;
                        pr.refs[0] = 1;
                        pm.mvs[0] = [0, 0];
                        pw.weights[1] = alpha as u32;
                        pr.refs[1] = 2;
                        pm.mvs[1] = [0, 0];
                        pr.nb = 2;
                        weight_sum = ALPHA_MAX as u32;
                    }
                    let mut val: i64 = 0;
                    if chroma {
                        for i in 0..pr.nb as usize {
                            let fi = pr.refs[i] as usize;
                            let fr = self.frames[fi].avf.as_ref().expect("ref frame");
                            let x_mv = (x >> self.log2_chroma_w)
                                + i32::from(pm.mvs[i][0]) / (1 << self.log2_chroma_w);
                            let y_mv = (y >> self.log2_chroma_h)
                                + i32::from(pm.mvs[i][1]) / (1 << self.log2_chroma_h);
                            let idx = (x_mv + y_mv * fr.linesize[plane].max(0)) as usize;
                            val += i64::from(pw.weights[i]) * i64::from(fr.plane(plane)[idx]);
                        }
                    } else {
                        for i in 0..pr.nb as usize {
                            let fi = pr.refs[i] as usize;
                            let fr = self.frames[fi].avf.as_ref().expect("ref frame");
                            let x_mv = x + i32::from(pm.mvs[i][0]);
                            let y_mv = y + i32::from(pm.mvs[i][1]);
                            let idx = (x_mv + y_mv * fr.linesize[plane].max(0)) as usize;
                            val += i64::from(pw.weights[i]) * i64::from(fr.plane(plane)[idx]);
                        }
                    }
                    let val = rounded_div(val as i32, weight_sum as i32);
                    if chroma {
                        let idx = ((x >> self.log2_chroma_w)
                            + (y >> self.log2_chroma_h) * avf_out.linesize[plane].max(0))
                            as usize;
                        let p = avf_out.plane_mut(plane);
                        if idx < p.len() {
                            p[idx] = val as u8;
                        }
                    } else {
                        let idx = (x + y * avf_out.linesize[plane].max(0)) as usize;
                        let p = avf_out.plane_mut(plane);
                        if idx < p.len() {
                            p[idx] = val as u8;
                        }
                    }
                }
            }
        }
    }

    /// `interpolate`.
    fn interpolate(&mut self, avf_out: &mut AVFrame) {
        let in_tb = self.in_time_base;
        let out_tb = self.out_time_base;
        let pts = rustmpeg_util::av_rescale(
            avf_out.pts,
            i64::from(ALPHA_MAX) * i64::from(out_tb.num) * i64::from(in_tb.den),
            i64::from(out_tb.den) * i64::from(in_tb.num),
        );
        let f1_pts = self.frames[1].avf.as_ref().expect("f1").pts;
        let f2_pts = self.frames[2].avf.as_ref().expect("f2").pts;
        let mut alpha: i32;
        if f2_pts > f1_pts {
            alpha = ((pts - f1_pts * i64::from(ALPHA_MAX)) / (f2_pts - f1_pts)) as i32;
            alpha = alpha.clamp(0, ALPHA_MAX);
        } else {
            alpha = 0;
        }

        if alpha == 0 || alpha == ALPHA_MAX {
            let src = if alpha != 0 { 2 } else { 1 };
            let f = self.frames[src].avf.as_ref().expect("src").clone();
            let _ = rustmpeg_util::av_frame_copy(avf_out, &f);
            return;
        }

        if self.scene_changed {
            let src = if alpha > ALPHA_MAX / 2 { 2 } else { 1 };
            let f = self.frames[src].avf.as_ref().expect("src").clone();
            let _ = rustmpeg_util::av_frame_copy(avf_out, &f);
            return;
        }

        match self.mi_mode {
            0 => {
                let src = if alpha > ALPHA_MAX / 2 { 2 } else { 1 };
                let f = self.frames[src].avf.as_ref().expect("src").clone();
                let _ = rustmpeg_util::av_frame_copy(avf_out, &f);
            }
            1 => {
                for plane in 0..self.nb_planes as usize {
                    let mut width = avf_out.width;
                    let mut height = avf_out.height;
                    if plane == 1 || plane == 2 {
                        width = ceil_rshift(width, self.log2_chroma_w);
                        height = ceil_rshift(height, self.log2_chroma_h);
                    }
                    let f1 = self.frames[1].avf.as_ref().expect("f1").clone();
                    let f2 = self.frames[2].avf.as_ref().expect("f2").clone();
                    let ls = avf_out.linesize[plane].max(0);
                    let out = avf_out.plane_mut(plane);
                    for y in 0..height {
                        for x in 0..width {
                            let idx = (x + y * ls) as usize;
                            if idx >= out.len() {
                                continue;
                            }
                            let a = i32::from(f2.plane(plane)[idx]);
                            let b = i32::from(f1.plane(plane)[idx]);
                            out[idx] = ((alpha * a + (ALPHA_MAX - alpha) * b + 512) >> 10) as u8;
                        }
                    }
                }
            }
            _ => {
                if self.me_mode == ME_MODE_BIDIR {
                    self.bidirectional_obmc(alpha);
                    self.set_frame_data(alpha, avf_out);
                } else if self.me_mode == ME_MODE_BILAT {
                    let width = self.width;
                    for r in &mut self.pixel_refs {
                        r.nb = 0;
                    }
                    let mut blocks = std::mem::take(&mut self.int_blocks);
                    for mb_y in 0..self.b_height {
                        for mb_x in 0..self.b_width {
                            let mb_i = (mb_x + mb_y * self.b_width) as usize;
                            if blocks[mb_i].sb != 0 {
                                let mut b = std::mem::take(&mut blocks[mb_i]);
                                self.var_size_bmc(
                                    &mut b,
                                    mb_x << self.log2_mb_size,
                                    mb_y << self.log2_mb_size,
                                    self.log2_mb_size,
                                    alpha,
                                );
                                blocks[mb_i] = b;
                            }
                            let mvs = blocks[mb_i].mvs[0];
                            self.bilateral_obmc(mvs, mb_x, mb_y, alpha, &blocks);
                            let _ = width;
                        }
                    }
                    self.int_blocks = blocks;
                    self.set_frame_data(alpha, avf_out);
                }
            }
        }
    }

    /// `detect_scene_change`.
    fn detect_scene_change(&mut self) -> bool {
        if self.scd_method == SCD_METHOD_FDIFF {
            let p1 = self.frames[1].avf.as_ref().expect("f1").clone();
            let p2 = self.frames[2].avf.as_ref().expect("f2").clone();
            let sad = scene_sad(
                &p1.plane(0),
                p1.linesize[0],
                &p2.plane(0),
                p2.linesize[0],
                self.width,
                self.height,
            );
            let mafd = sad as f64 * 100.0
                / f64::from(self.height * self.width)
                / f64::from(1i32 << self.bitdepth);
            let diff = (mafd - self.prev_mafd).abs();
            let ret = (mafd.min(diff)).max(0.0).min(100.0);
            self.prev_mafd = mafd;
            return ret >= self.scd_threshold;
        }
        false
    }
}

impl MeContext {
    /// `get_sbad` (standalone cost used by the AOBMC weight computation).
    pub fn get_sbad(&mut self, x_mb: i32, y_mb: i32, x_mv: i32, y_mv: i32) -> u64 {
        let mv_x1 = x_mv - x_mb;
        let mv_y1 = y_mv - y_mb;
        let x = x_mb.clamp(self.x_min, self.x_max);
        let y = y_mb.clamp(self.y_min, self.y_max);
        let mv_x = (x_mv - x).clamp(
            -(x - self.x_min).min(self.x_max - x),
            (x - self.x_min).min(self.x_max - x),
        );
        let mv_y = (y_mv - y).clamp(
            -(y - self.y_min).min(self.y_max - y),
            (y - self.y_min).min(self.y_max - y),
        );
        let mut sbad: u64 = 0;
        for j in 0..self.mb_size {
            for i in 0..self.mb_size {
                let a = Self::px(&self.refr, self.linesize_ref, y - mv_y + j, x - mv_x + i);
                let b = Self::px(&self.cur, self.linesize_cur, y + mv_y + j, x + mv_x + i);
                sbad += u64::from((i32::from(a) - i32::from(b)).unsigned_abs());
            }
        }
        sbad + (((mv_x1 - self.pred_x).abs() + (mv_y1 - self.pred_y).abs()) * COST_PRED_SCALE)
            as u64
    }
}

impl FilterInstance for MinterpolateFilter {
    fn name(&self) -> &str {
        "minterpolate"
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
        let mut out = self.filter_frame(frame)?;
        if out.is_empty() {
            return Err(EAGAIN);
        }
        Ok(out.remove(0))
    }
}

// ================================================================== format
//
// vf_format.c (`format` / `noformat`): a negotiation-only filter. The C
// filter constrains the pixel format plus the frame colour properties of the
// link; this crate's `Link` carries only the pixel format, so the colour
// lists are parsed, exposed and unit-tested but not propagated.

/// `AVColorSpace` values with names (`libavutil/pixdesc.c`).
pub const COLOR_SPACE_NAMES: &[(i32, &str)] = &[
    (0, "gbr"),
    (1, "bt709"),
    (2, "unknown"),
    (3, "reserved"),
    (4, "fcc"),
    (5, "bt470bg"),
    (6, "smpte170m"),
    (7, "smpte240m"),
    (8, "ycgco"),
    (9, "bt2020nc"),
    (10, "bt2020c"),
    (11, "smpte2085"),
    (12, "chroma-derived-nc"),
    (13, "chroma-derived-c"),
    (14, "ictcp"),
    (15, "ipt-c2"),
    (16, "ycgco-re"),
    (17, "ycgco-ro"),
];

/// `AVColorRange` values with names.
pub const COLOR_RANGE_NAMES: &[(i32, &str)] = &[(0, "unknown"), (1, "tv"), (2, "pc")];

/// `AVAlphaMode` values with names.
pub const ALPHA_MODE_NAMES: &[(i32, &str)] =
    &[(0, "unspecified"), (1, "premultiplied"), (2, "straight")];

/// `AVChromaLocation` values with names.
pub const CHROMA_LOCATION_NAMES: &[(i32, &str)] = &[
    (0, "unspecified"),
    (1, "left"),
    (2, "center"),
    (3, "topleft"),
    (4, "top"),
    (5, "bottomleft"),
    (6, "bottom"),
];

/// `AVCOL_RANGE_NB`, `AVCHROMA_LOC_NB`, ... (counts used by the `all` lists).
const AVCOL_SPC_NB: i32 = 18;
const AVCOL_RANGE_NB: i32 = 3;
const AVALPHA_MODE_NB: i32 = 3;
const AVCHROMA_LOC_NB: i32 = 7;

fn lookup_name(table: &[(i32, &str)], name: &str) -> i32 {
    table
        .iter()
        .find(|(_, n)| *n == name)
        .map_or(-1, |(v, _)| *v)
}

/// C `strtol(s, &tail, 0)` -> (value, consumed bytes).
fn c_strtol_base0(s: &str) -> (i64, usize) {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut sign = 1i64;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        if b[i] == b'-' {
            sign = -1;
        }
        i += 1;
    }
    let mut base = 10i64;
    if i + 1 < b.len() && b[i] == b'0' && (b[i + 1] == b'x' || b[i + 1] == b'X') {
        base = 16;
        i += 2;
    } else if i < b.len() && b[i] == b'0' {
        base = 8;
    }
    let start = i;
    let mut v = 0i64;
    while i < b.len() {
        let d = match b[i] {
            b'0'..=b'9' => i64::from(b[i] - b'0'),
            b'a'..=b'f' => i64::from(b[i] - b'a') + 10,
            b'A'..=b'F' => i64::from(b[i] - b'A') + 10,
            _ => break,
        };
        if d >= base {
            break;
        }
        v = v.wrapping_mul(base).wrapping_add(d);
        i += 1;
    }
    if i == start {
        (0, 0)
    } else {
        (sign * v, i)
    }
}

/// `DEFINE_PARSE` for pixel formats.
fn parse_pixel_format(arg: &str) -> Result<i32, i32> {
    if let Some(f) = av_pix_fmt_from_name(arg) {
        return Ok(f);
    }
    let (val, consumed) = c_strtol_base0(arg);
    let val = val as i32;
    if consumed != arg.len() || av_pix_fmt_desc_get(val).is_none() {
        return Err(EINVAL);
    }
    Ok(val)
}

/// `DEFINE_PARSE` for a named enum.
fn parse_named(arg: &str, table: &[(i32, &str)]) -> Result<i32, i32> {
    let mut val = lookup_name(table, arg);
    if val < 0 {
        let (v, consumed) = c_strtol_base0(arg);
        if consumed != arg.len() {
            return Err(EINVAL);
        }
        val = v as i32;
    }
    Ok(val)
}

/// `invert_formats`: remove every forbidden value from `all` (order kept).
fn invert_formats(selected: &[i32], all: &mut Vec<i32>) {
    for f in selected {
        let mut i = 0;
        while i < all.len() {
            if all[i] == *f {
                all.remove(i);
            } else {
                i += 1;
            }
        }
    }
}

/// The `ff_all_*` lists.
fn all_color_spaces() -> Vec<i32> {
    let mut v = vec![2]; // AVCOL_SPC_UNSPECIFIED
    for csp in 0..AVCOL_SPC_NB {
        if csp == 3 || csp == 2 {
            continue;
        }
        v.push(csp);
    }
    v
}
fn all_color_ranges() -> Vec<i32> {
    (0..AVCOL_RANGE_NB).collect()
}
fn all_alpha_modes() -> Vec<i32> {
    (0..AVALPHA_MODE_NB).collect()
}
fn all_chroma_locations() -> Vec<i32> {
    (0..AVCHROMA_LOC_NB).collect()
}
fn all_video_formats() -> Vec<i32> {
    (0..AV_PIX_FMT_NB)
        .filter(|f| av_pix_fmt_desc_get(*f).is_some())
        .collect()
}

/// `format` / `noformat` filter.
pub struct FormatSpecFilter {
    /// Raw `pix_fmts` option string.
    pub pix_fmts: Option<String>,
    /// Raw `color_spaces` option string.
    pub csps: Option<String>,
    /// Raw `color_ranges` option string.
    pub ranges: Option<String>,
    /// Raw `alpha_modes` option string.
    pub alphamodes: Option<String>,
    /// Raw `chroma_locations` option string.
    pub chromalocations: Option<String>,
    /// Parsed pixel formats.
    pub formats: Vec<i32>,
    /// Parsed colour spaces.
    pub color_spaces: Vec<i32>,
    /// Parsed colour ranges.
    pub color_ranges: Vec<i32>,
    /// Parsed alpha modes.
    pub alpha_modes: Vec<i32>,
    /// Parsed chroma locations.
    pub chroma_locations: Vec<i32>,
    /// True for the `noformat` variant.
    pub is_noformat: bool,
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
}

impl FormatSpecFilter {
    /// Parse `format`/`noformat` arguments. `is_noformat` selects the
    /// inverted variant registered from the same upstream file.
    pub fn parse(args: &str, is_noformat: bool) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            pix_fmts: None,
            csps: None,
            ranges: None,
            alphamodes: None,
            chromalocations: None,
            formats: Vec::new(),
            color_spaces: Vec::new(),
            color_ranges: Vec::new(),
            alpha_modes: Vec::new(),
            chroma_locations: Vec::new(),
            is_noformat,
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
        });
        walk_opts(
            args,
            &[
                "pix_fmts",
                "color_spaces",
                "color_ranges",
                "alpha_modes",
                "chroma_locations",
            ],
            |k, v| {
                match k {
                    "pix_fmts" => s.pix_fmts = Some(v.to_string()),
                    "color_spaces" => s.csps = Some(v.to_string()),
                    "color_ranges" => s.ranges = Some(v.to_string()),
                    "alpha_modes" => s.alphamodes = Some(v.to_string()),
                    "chroma_locations" => s.chromalocations = Some(v.to_string()),
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        s.init()?;
        Ok(s)
    }

    /// `init()`.
    fn init(&mut self) -> Result<(), i32> {
        if let Some(text) = self.pix_fmts.clone() {
            for seg in text.split('|') {
                self.formats.push(parse_pixel_format(seg)?);
            }
        }
        if let Some(text) = self.csps.clone() {
            for seg in text.split('|') {
                self.color_spaces.push(parse_named(seg, COLOR_SPACE_NAMES)?);
            }
        }
        if let Some(text) = self.ranges.clone() {
            for seg in text.split('|') {
                self.color_ranges.push(parse_named(seg, COLOR_RANGE_NAMES)?);
            }
        }
        if let Some(text) = self.alphamodes.clone() {
            for seg in text.split('|') {
                self.alpha_modes.push(parse_named(seg, ALPHA_MODE_NAMES)?);
            }
        }
        if let Some(text) = self.chromalocations.clone() {
            for seg in text.split('|') {
                self.chroma_locations
                    .push(parse_named(seg, CHROMA_LOCATION_NAMES)?);
            }
        }

        if self.is_noformat {
            if !self.chroma_locations.is_empty() {
                self.chroma_locations.push(0); // AVCHROMA_LOC_UNSPECIFIED
            }
            let mut all = all_video_formats();
            invert_formats(&self.formats, &mut all);
            self.formats = all;
            let mut all = all_color_spaces();
            invert_formats(&self.color_spaces, &mut all);
            self.color_spaces = all;
            let mut all = all_color_ranges();
            invert_formats(&self.color_ranges, &mut all);
            self.color_ranges = all;
            let mut all = all_alpha_modes();
            invert_formats(&self.alpha_modes, &mut all);
            self.alpha_modes = all;
            let mut all = all_chroma_locations();
            invert_formats(&self.chroma_locations, &mut all);
            self.chroma_locations = all;
        }
        self.in_pads[0].formats = self.formats.clone();
        self.out_pads[0].formats = self.formats.clone();
        Ok(())
    }
}

impl FilterInstance for FormatSpecFilter {
    fn name(&self) -> &str {
        if self.is_noformat {
            "noformat"
        } else {
            "format"
        }
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        if self.formats.is_empty() {
            vec![in_fmt]
        } else {
            self.formats.clone()
        }
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        Ok(frame)
    }
}

/// `create_filter` factory for this module.
pub fn create_filter(spec: &str) -> Result<Box<dyn FilterInstance>, i32> {
    let (name, args) = spec.split_once('=').unwrap_or((spec, ""));
    match name {
        "feedback" => Ok(FeedbackFilter::parse(args)? as Box<dyn FilterInstance>),
        "mestimate" => Ok(MestimateFilter::parse(args)? as Box<dyn FilterInstance>),
        "codecview" => Ok(CodecviewFilter::parse(args)? as Box<dyn FilterInstance>),
        "minterpolate" => Ok(MinterpolateFilter::parse(args)? as Box<dyn FilterInstance>),
        "format" => Ok(FormatSpecFilter::parse(args, false)? as Box<dyn FilterInstance>),
        "noformat" => Ok(FormatSpecFilter::parse(args, true)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_link() -> Link {
        let mut link = Link::new(MEDIA_VIDEO);
        link.format = AV_PIX_FMT_YUV420P;
        link.w = 64;
        link.h = 48;
        link
    }

    fn test_frame(w: i32, h: i32) -> AVFrame {
        let mut f = AVFrame::new();
        f.width = w;
        f.height = h;
        f.format = AV_PIX_FMT_YUV420P;
        rustmpeg_util::av_frame_get_buffer(&mut f, 0);
        f
    }

    fn vep_side_data(
        type_: i32,
        qp: i32,
        blocks: &[(i32, i32, i32, i32, i32)],
    ) -> rustmpeg_util::AVFrameSideData {
        let mut data = vec![0u8; 64 + blocks.len() * 20];
        data[0..4].copy_from_slice(&(blocks.len() as u32).to_le_bytes());
        data[8..16].copy_from_slice(&64usize.to_le_bytes());
        data[16..24].copy_from_slice(&20usize.to_le_bytes());
        data[24..28].copy_from_slice(&type_.to_le_bytes());
        data[28..32].copy_from_slice(&qp.to_le_bytes());
        for (i, b) in blocks.iter().enumerate() {
            let o = 64 + i * 20;
            for (j, v) in [b.0, b.1, b.2, b.3, b.4].iter().enumerate() {
                data[o + j * 4..o + j * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        rustmpeg_util::AVFrameSideData {
            type_: rustmpeg_util::frame_side_data::VIDEO_ENC_PARAMS,
            buf: rustmpeg_util::AVBuffer::from_bytes(&data),
            metadata: None,
        }
    }

    #[test]
    fn feedback_option_ranges() {
        assert!(FeedbackFilter::parse("x=8:y=4:w=16:h=8").is_ok());
        assert!(FeedbackFilter::parse("8:4:16:8").is_ok());
        assert!(FeedbackFilter::parse("x=-1").is_err());
        assert!(FeedbackFilter::parse("w=2147483648").is_err());
        assert!(FeedbackFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn codecview_option_ranges() {
        let c =
            CodecviewFilter::parse("mv=pf+bf+bb:qp=1:mv_type=fp+bp:frame_type=if+pf+bf:block=1")
                .unwrap();
        assert_eq!(c.mv, 7);
        assert!(c.qp);
        assert_eq!(c.mv_type, 3);
        assert_eq!(c.frame_type, 7);
        assert!(c.block);
        // aliases and bool spellings
        let c = CodecviewFilter::parse("mvt=bp:ft=bf:qp=on:block=true").unwrap();
        assert_eq!(c.mv_type, 2);
        assert_eq!(c.frame_type, 4);
        assert!(c.qp);
        assert!(c.block);
        // numeric flags
        assert_eq!(CodecviewFilter::parse("mv=5").unwrap().mv, 5);
        assert!(CodecviewFilter::parse("mv=bogus").is_err());
        assert!(CodecviewFilter::parse("qp=2").is_err());
    }

    #[test]
    fn codecview_qp_no_blocks() {
        let mut f = test_frame(64, 48);
        f.side_data.push(vep_side_data(2, 8, &[]));
        let mut cv = CodecviewFilter::parse("qp=1").unwrap();
        cv.config_input(&test_link()).unwrap();
        let out = cv.filter(f).unwrap();
        // ff_norm_qscale(8, MPEG2) = 4; 4 * 128 / 31 = 16
        let ls = out.linesize[1] as usize;
        let u = out.plane(1);
        for y in 0..24 {
            for x in 0..32 {
                assert_eq!(u[y * ls + x], 16, "u at {x},{y}");
            }
        }
        let ls = out.linesize[2] as usize;
        let v = out.plane(2);
        for y in 0..24 {
            for x in 0..32 {
                assert_eq!(v[y * ls + x], 16, "v at {x},{y}");
            }
        }
    }

    #[test]
    fn codecview_qp_blocks() {
        // 4x3 macroblocks of 16x16 in a 64x48 frame, one delta per block.
        let blocks: Vec<(i32, i32, i32, i32, i32)> = (0..12)
            .map(|i| ((i % 4) * 16, (i / 4) * 16, 16, 16, i))
            .collect();
        let mut f = test_frame(64, 48);
        f.side_data.push(vep_side_data(2, 10, &blocks));
        let mut cv = CodecviewFilter::parse("qp=1").unwrap();
        cv.config_input(&test_link()).unwrap();
        let out = cv.filter(f).unwrap();
        let ls = out.linesize[1] as usize;
        let u = out.plane(1);
        for mb in 0..12 {
            let want = ((10 + mb) >> 1) * 128 / 31;
            let x = (mb % 4) as usize * 8;
            let y = (mb / 4) as usize * 8;
            assert_eq!(u[y * ls + x], want as u8, "mb {mb}");
        }
    }

    #[test]
    fn codecview_qp_h264() {
        let mut f = test_frame(64, 48);
        f.side_data.push(vep_side_data(1, 20, &[]));
        let mut cv = CodecviewFilter::parse("qp=1").unwrap();
        cv.config_input(&test_link()).unwrap();
        let out = cv.filter(f).unwrap();
        // H264 is not normalized: 20 * 128 / 31 = 82
        assert_eq!(out.plane(1)[0], 82);
    }

    #[test]
    fn codecview_qp_rejects_bad_params() {
        let mut f = test_frame(64, 48);
        f.side_data.push(vep_side_data(-1, 8, &[]));
        let mut cv = CodecviewFilter::parse("qp=1").unwrap();
        assert_eq!(cv.filter(f).unwrap_err(), ENOSYS);

        let mut f = test_frame(64, 48);
        f.side_data.push(vep_side_data(2, 8, &[(0, 0, 16, 16, 0)]));
        assert_eq!(cv.filter(f).unwrap_err(), ENOSYS);
    }

    #[test]
    fn codecview_block_rectangles() {
        let mut f = test_frame(64, 48);
        f.side_data
            .push(vep_side_data(2, 8, &[(0, 0, 16, 16, 0), (20, 10, 8, 8, 0)]));
        let mut cv = CodecviewFilter::parse("block=1").unwrap();
        cv.config_input(&test_link()).unwrap();
        let out = cv.filter(f).unwrap();
        let ls = out.linesize[0] as usize;
        let y = out.plane(0);
        // first block: full top row, then left/right columns
        for x in 0..16 {
            let want = if x == 0 || x == 15 { 200 } else { 100 };
            assert_eq!(y[x], want, "top row {x}");
        }
        for r in 0..16 {
            // the corner pixel is written by the top row and the column loop
            let want = if r == 0 { 200 } else { 100 };
            assert_eq!(y[r * ls], want);
            assert_eq!(y[r * ls + 15], want);
        }
        // second block
        for x in 20..28 {
            let want = if x == 20 || x == 27 { 200 } else { 100 };
            assert_eq!(y[10 * ls + x], want);
        }
        for r in 10..18 {
            let want = if r == 10 { 200 } else { 100 };
            assert_eq!(y[r * ls + 20], want);
            assert_eq!(y[r * ls + 27], want);
        }
        // untouched interior of the first block
        assert_eq!(y[5 * ls + 5], 0);
        for r in 0..18 {
            eprintln!(
                "row {r}: {} {} {}",
                y[r * ls],
                y[r * ls + 15],
                y[r * ls + 5]
            );
        }
    }

    #[test]
    fn minterpolate_option_ranges() {
        let m = MinterpolateFilter::parse("fps=ntsc").unwrap();
        assert_eq!(m.frame_rate, AVRational::new(30000, 1001));
        let m = MinterpolateFilter::parse("fps=7.5:mi_mode=blend:mb_size=4:vsbmc=1").unwrap();
        assert_eq!(m.frame_rate, AVRational::new(15, 2));
        assert_eq!(m.mi_mode, 1);
        assert_eq!(m.mb_size, 4);
        assert_eq!(m.vsbmc, 1);
        assert_eq!(
            MinterpolateFilter::parse("fps=10:mi_mode=mci")
                .unwrap()
                .mi_mode,
            2
        );
        assert_eq!(
            MinterpolateFilter::parse("fps=10:me=umh")
                .unwrap()
                .me_method,
            9
        );
        assert!(MinterpolateFilter::parse("mb_size=3").is_err());
        assert!(MinterpolateFilter::parse("mb_size=17").is_err());
        assert!(MinterpolateFilter::parse("fps=0").is_err());
        assert!(MinterpolateFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn mestimate_option_ranges() {
        let m = MestimateFilter::parse("method=umh:mb_size=12:search_param=4").unwrap();
        assert_eq!(m.method, AV_ME_METHOD_UMH);
        assert_eq!(m.mb_size, 12);
        assert_eq!(m.search_param, 4);
        assert!(MestimateFilter::parse("mb_size=7").is_err());
        assert!(MestimateFilter::parse("search_param=3").is_err());
        assert!(MestimateFilter::parse("method=0").is_err());
    }

    #[test]
    fn format_option_parsing() {
        let f = FormatSpecFilter::parse(
            "pix_fmts=yuv420p|gray:color_spaces=bt709:color_ranges=tv:alpha_modes=straight:chroma_locations=left",
            false,
        )
        .unwrap();
        assert_eq!(f.formats, vec![AV_PIX_FMT_YUV420P, AV_PIX_FMT_GRAY8]);
        assert_eq!(f.color_spaces, vec![1]);
        assert_eq!(f.color_ranges, vec![1]);
        assert_eq!(f.alpha_modes, vec![2]);
        assert_eq!(f.chroma_locations, vec![1]);
        assert!(FormatSpecFilter::parse("pix_fmts=bogus", false).is_err());
        assert!(FormatSpecFilter::parse("color_spaces=bogus", false).is_err());
        assert!(FormatSpecFilter::parse("chroma_locations=bogus", false).is_err());
        // numeric pixel format ("format=pix_fmts=0" is yuv420p)
        assert_eq!(
            FormatSpecFilter::parse("pix_fmts=0", false)
                .unwrap()
                .formats,
            vec![AV_PIX_FMT_YUV420P]
        );
        // positional order is the AVOption table order
        let f = FormatSpecFilter::parse("gray:bt709", false).unwrap();
        assert_eq!(f.formats, vec![AV_PIX_FMT_GRAY8]);
        assert_eq!(f.color_spaces, vec![1]);
    }

    #[test]
    fn noformat_inverts_lists() {
        let f = FormatSpecFilter::parse("pix_fmts=yuv420p:chroma_locations=left", true).unwrap();
        assert!(!f.formats.contains(&AV_PIX_FMT_YUV420P));
        assert!(f.formats.contains(&AV_PIX_FMT_GRAY8));
        assert!(!f.chroma_locations.contains(&1));
        // AVCHROMA_LOC_UNSPECIFIED is appended to the forbidden list before
        // the inversion, so it is excluded too
        assert!(!f.chroma_locations.contains(&0));
        // no restriction given -> the full list
        let f = FormatSpecFilter::parse("", true).unwrap();
        assert_eq!(f.formats.len(), all_video_formats().len());
        assert_eq!(f.color_spaces, all_color_spaces());
    }

    #[test]
    fn codecview_rejects_non_420p() {
        let mut cv = CodecviewFilter::parse("").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.format = AV_PIX_FMT_YUV444P;
        link.w = 64;
        link.h = 48;
        assert_eq!(cv.configure(&link).unwrap_err(), EINVAL);
    }
}
