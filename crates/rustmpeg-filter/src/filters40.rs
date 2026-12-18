//! Filter batch 40: alphamerge, displace, freezeframes, framepack and
//! removelogo (wave-98).
//!
//! Clean-room ports of `libavfilter/vf_alphamerge.c`,
//! `libavfilter/vf_displace.c`, `libavfilter/vf_freezeframes.c`,
//! `libavfilter/vf_framepack.c` and `libavfilter/vf_removelogo.c` (with the
//! `bbox.c` bounding-box helper) against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING and no libavfilter entry is IN_PROGRESS. The system ffmpeg 9.1 on
//! PATH exposes all five filters (`alphamerge`, `displace`, `freezeframes`,
//! `framepack`, `removelogo`). None needs a GPU, an external library, a
//! neural-network backend, the libavutil FFT or a float-only pixel format,
//! and all are deterministic scalar C once `-cpuflags 0` disables SIMD.
//!
//! Earlier batches had deferred these as "two video inputs - beyond this
//! crate's single-link harness" (`vf_alphamerge.c`, `vf_displace.c`,
//! `vf_freezeframes.c`, `vf_framepack.c`) and as "needs the image loader +
//! swscale" (`vf_removelogo.c`). This batch addresses exactly those reasons:
//! the multi-input filters follow the crate's established two-input pattern
//! (`BlendFilter::filter_pair` in `filters9.rs`, `PreMultiplyFilter` in
//! `filters18.rs`) with explicit `filter_pair`/`filter_triple` entry points,
//! and `removelogo` embeds a small binary-PGM loader so a gray mask never
//! reaches swscale.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `alphamerge`: no options (`alphamerge_options` is `{ NULL }`).
//! * `displace`:
//!   - `edge` (int, default `smear` = 1, range 0..3, unit `edge`):
//!     `blank` = 0, `smear` = 1, `wrap` = 2, `mirror` = 3.
//!   - Positional: `edge`.
//! * `freezeframes`:
//!   - `first` (int64, default 0, range 0..INT64_MAX).
//!   - `last` (int64, default 0, range 0..INT64_MAX).
//!   - `replace` (int64, default 0, range 0..INT64_MAX).
//!   - Positional: `first last replace`.
//! * `framepack`:
//!   - `format` (int, default `sbs` = 1, range 0..INT_MAX, unit `format`):
//!     `sbs` = 1, `tab` = 2, `frameseq` = 3, `lines` = 6, `columns` = 7.
//!   - Positional: `format`.
//! * `removelogo`:
//!   - `filename`/`f` (string, default NULL, mandatory).
//!   - Positional: `filename`.
//!
//! # Pixel formats
//!
//! * `alphamerge`: main input `yuva444p yuva422p yuva420p gbrap rgba bgra
//!   argb abgr`; alpha input `gray`. Only the 8-bit members exist upstream.
//! * `displace`: the 8-bit members of its `pix_fmts[]` list: `yuva444p
//!   yuv444p yuv440p yuvj444p yuvj440p yuva422p yuv422p yuva420p yuv420p
//!   yuvj422p yuvj420p yuvj411p yuv411p yuv410p rgb24 bgr24 argb abgr rgba
//!   bgra 0rgb 0bgr rgb0 bgr0 gbrp gbrap gray`.
//! * `freezeframes`: no `pix_fmts[]` list (any format negotiated through the
//!   links); the port copies frames by reference and needs no depth-specific
//!   path.
//! * `framepack`: the 8-bit members of `formats_supported[]`: `gray yuv410p
//!   yuv411p yuv420p yuv422p yuv440p yuv444p yuvj420p yuvj422p yuvj440p
//!   yuvj444p yuvj411p gbrp yuva420p yuva422p yuva444p gbrap`.
//! * `removelogo`: `yuv420p` only (single pixel format upstream).
//!
//! # Port notes / limits
//!
//! * `removelogo`'s mask loader accepts binary PGM (`P5`, maxval <= 255), the
//!   one upstream input that is already GRAY8 and therefore needs no
//!   swscale conversion. Other image formats (PNG/JPEG/...) are rejected at
//!   init; upstream loads them through the image2 demuxer and converts with
//!   swscale.
//! * `removelogo` always takes the C `av_frame_is_writable()` in-place path
//!   (frames are owned by value in this crate); the non-direct path produces
//!   identical pixels because it copies the plane first and `blur_pixel()`
//!   then reads the destination buffer.
//! * `framepack`'s non-interleaved packing modes (`sbs`, `tab`, `lines`)
//!   never initialise the destination alpha plane in the C (undefined
//!   behaviour). The port leaves plane 3 untouched as well; the oracle shows
//!   the allocated alpha plane staying zero. Alpha formats are fully
//!   handled by `columns`, whose C loop walks every component.
//! * `framepack=frameseq` emits two frames per input pair; `filter_pair`
//!   returns them in a `Vec`.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting): all per-slice loops run sequentially in the C order.
//! * `process_command` runtime updates and timeline `is_disabled` handling
//!   are not modelled by this crate's filter API: options apply at
//!   configure time.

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
    clippy::missing_errors_doc,
    clippy::wildcard_imports,
    clippy::unreadable_literal,
    clippy::module_name_repetitions,
    clippy::needless_borrow,
    clippy::explicit_iter_loop,
    clippy::must_use_candidate,
    clippy::unnecessary_literal_bound,
    clippy::manual_div_ceil,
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
    clippy::semicolon_if_nothing_returned,
    clippy::while_let_on_iterator,
    clippy::mut_range_bound,
    clippy::redundant_clone,
    clippy::large_stack_arrays,
    clippy::needless_range_loop,
    clippy::manual_swap,
    clippy::manual_midpoint,
    clippy::manual_checked_ops,
    clippy::unnecessary_unwrap
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::{
    AVFrame, PixDesc, av_frame_copy_props, av_get_padded_bits_per_pixel, av_pix_fmt_count_planes,
    av_pix_fmt_desc_get,
};
use std::collections::VecDeque;

const EINVAL: i32 = -22;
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

/// `AV_OPT_TYPE_INT64` value parsing.
fn parse_int64_opt(s: &str, min: i64, max: i64) -> Result<i64, i32> {
    let v = parse_f64(s)?;
    if v < min as f64 || v > max as f64 {
        return Err(EINVAL);
    }
    Ok(v.round_ties_even() as i64)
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

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

/// 8-bit little-endian membership check (the ported template subset).
fn is_8bit(d: &PixDesc) -> bool {
    d.comp[0].depth == 8 && d.flags & rustmpeg_util::AV_PIX_FMT_FLAG_BE == 0
}

/// Format check shared by the filters: 8 bits, single byte per component.
fn check_depth8(d: &PixDesc) -> Result<(), i32> {
    if d.nb_components <= 0 {
        return Err(EINVAL);
    }
    for c in 0..d.nb_components as usize {
        if d.comp[c].depth != 8 || d.comp[c].shift != 0 {
            return Err(EINVAL);
        }
    }
    if !is_8bit(d) {
        return Err(EINVAL);
    }
    Ok(())
}

/// `AV_CEIL_RSHIFT` for non-negative values.
fn ceil_rshift(a: i32, b: i32) -> i32 {
    if b == 0 { a } else { (a + (1 << b) - 1) >> b }
}

/// Plane dimensions of a video frame (`AV_CEIL_RSHIFT` for chroma planes,
/// alpha planes excluded from subsampling).
fn plane_dims(d: &PixDesc, w: i32, h: i32, plane: usize) -> (usize, usize) {
    let alpha = d.nb_components >= 4 && d.comp[3].plane as usize == plane;
    let mut pw = w.max(0);
    let mut ph = h.max(0);
    if plane > 0 && !alpha {
        pw = ceil_rshift(pw, d.log2_chroma_w);
        ph = ceil_rshift(ph, d.log2_chroma_h);
    }
    (pw as usize, ph as usize)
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

// =============================================================== alphamerge
//
// Port of `vf_alphamerge.c`: copy the luma of the second input into the alpha
// channel of the first.

/// Main-input pixel formats (`main_fmts[]`).
pub const ALPHAMERGE_MAIN_FORMATS: &[&str] = &[
    "yuva444p", "yuva422p", "yuva420p", "gbrap", "rgba", "bgra", "argb", "abgr",
];

/// Alpha-input pixel formats (`alpha_fmts[]`).
pub const ALPHAMERGE_ALPHA_FORMATS: &[&str] = &["gray"];

/// `AVALPHA_MODE_STRAIGHT`.
pub const AVALPHA_MODE_STRAIGHT: i32 = 1;

/// `vf_alphamerge.c`.
pub struct AlphaMergeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `s->is_packed_rgb` from `config_input_main()`.
    pub is_packed_rgb: bool,
    /// `s->rgba_map[A]`.
    rgba_alpha_off: usize,
    configured: bool,
}

impl AlphaMergeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        walk_opts(args, &[], |_, _| Err(EINVAL))?;
        Ok(Box::new(Self {
            in_pads: vec![
                FilterPad::new("main", MEDIA_VIDEO),
                FilterPad::new("alpha", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            is_packed_rgb: false,
            rgba_alpha_off: 0,
            configured: false,
        }))
    }

    /// Supported main formats as pix fmt ids.
    #[must_use]
    pub fn main_formats() -> Vec<i32> {
        ALPHAMERGE_MAIN_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// Alpha input formats as pix fmt ids.
    #[must_use]
    pub fn alpha_formats() -> Vec<i32> {
        ALPHAMERGE_ALPHA_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// `config_input_main()`: packed-RGB detection via `ff_fill_rgba_map`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, ALPHAMERGE_MAIN_FORMATS) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        self.is_packed_rgb = d.flags & rustmpeg_util::AV_PIX_FMT_FLAG_RGB != 0
            && d.flags & rustmpeg_util::AV_PIX_FMT_FLAG_PLANAR == 0;
        // ff_fill_rgba_map() maps A to comp[3]'s byte offset for packed RGB.
        self.rgba_alpha_off = d.comp[3].offset as usize;
        self.configured = true;
        Ok(())
    }

    /// `do_alphamerge()` for one pair. `alpha` is `None` when the second
    /// input has no frame for this output (`ff_framesync_dualinput_get_writable`
    /// returning a NULL buffer): the main frame passes through.
    pub fn filter_pair(
        &mut self,
        main_buf: AVFrame,
        alpha_buf: Option<&AVFrame>,
    ) -> Result<AVFrame, i32> {
        let mut main_buf = main_buf;
        main_buf.alpha_mode = AVALPHA_MODE_STRAIGHT;
        let Some(alpha_buf) = alpha_buf else {
            return Ok(main_buf);
        };
        if alpha_buf.width != main_buf.width || alpha_buf.height != main_buf.height {
            return Err(EINVAL);
        }
        let main_h = main_buf.height as usize;
        if self.is_packed_rgb {
            let w = main_buf.width as usize;
            let main_ls = main_buf.linesize[0].max(0) as usize;
            let alpha_ls = alpha_buf.linesize[0].max(0) as usize;
            for y in 0..main_h {
                let pin = &alpha_buf.plane(0)[y * alpha_ls..];
                let pout = &mut main_buf.plane_mut(0)[y * main_ls..];
                for x in 0..w {
                    pout[x * 4 + self.rgba_alpha_off] = pin[x];
                }
            }
        } else {
            // av_image_copy_plane(main->data[A], main_linesize[A],
            //                     alpha->data[Y], alpha_linesize[Y],
            //                     FFMIN(main_linesize, alpha_linesize), height)
            let main_ls = main_buf.linesize[3].max(0) as usize;
            let alpha_ls = alpha_buf.linesize[0].max(0) as usize;
            let n = main_ls.min(alpha_ls);
            for y in 0..main_h {
                let src = alpha_buf.plane(0)[y * alpha_ls..y * alpha_ls + n].to_vec();
                let dst = &mut main_buf.plane_mut(3)[y * main_ls..y * main_ls + n];
                dst.copy_from_slice(&src);
            }
        }
        Ok(main_buf)
    }
}

impl FilterInstance for AlphaMergeFilter {
    fn name(&self) -> &str {
        "alphamerge"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        Self::main_formats()
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        // Single-input fallback: framesync with no alpha frame passes the main
        // frame through unchanged.
        frame.alpha_mode = AVALPHA_MODE_STRAIGHT;
        Ok(frame)
    }
}

// ================================================================= displace
//
// Port of `vf_displace.c`.

/// 8-bit members of `pix_fmts[]`.
pub const DISPLACE_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "rgb24", "bgr24", "argb",
    "abgr", "rgba", "bgra", "0rgb", "0bgr", "rgb0", "bgr0", "gbrp", "gbrap", "gray",
];

/// `enum EdgeMode`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EdgeMode {
    Blank,
    Smear,
    Wrap,
    Mirror,
}

impl EdgeMode {
    fn from_int(v: i64) -> Self {
        match v {
            0 => EdgeMode::Blank,
            1 => EdgeMode::Smear,
            2 => EdgeMode::Wrap,
            3 => EdgeMode::Mirror,
            _ => EdgeMode::Smear,
        }
    }
}

/// `vf_displace.c`.
pub struct DisplaceFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `edge` option (0..3, default smear).
    pub edge: EdgeMode,
    width: [i32; 4],
    height: [i32; 4],
    nb_planes: usize,
    nb_components: usize,
    step: usize,
    blank: [u8; 4],
    format: i32,
    configured: bool,
}

impl DisplaceFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut edge = EdgeMode::Smear;
        walk_opts(args, &["edge"], |key, val| {
            match key {
                "edge" => {
                    let v = parse_int_named(
                        val,
                        &[("blank", 0), ("smear", 1), ("wrap", 2), ("mirror", 3)],
                        0.0,
                        3.0,
                    )?;
                    edge = EdgeMode::from_int(v);
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(Self {
            in_pads: vec![
                FilterPad::new("source", MEDIA_VIDEO),
                FilterPad::new("xmap", MEDIA_VIDEO),
                FilterPad::new("ymap", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            edge,
            width: [0; 4],
            height: [0; 4],
            nb_planes: 0,
            nb_components: 0,
            step: 0,
            blank: [0; 4],
            format: -1,
            configured: false,
        }))
    }

    /// `config_input()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, DISPLACE_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)? as usize;
        self.nb_components = d.nb_components as usize;
        if !(d.flags & rustmpeg_util::AV_PIX_FMT_FLAG_RGB != 0) {
            self.blank[1] = 128;
            self.blank[2] = 128;
            self.blank[0] = 16;
        }
        self.step = (av_get_padded_bits_per_pixel(link.format) >> 3) as usize;
        self.height[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.height[2] = self.height[1];
        self.height[0] = link.h;
        self.height[3] = link.h;
        self.width[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.width[2] = self.width[1];
        self.width[0] = link.w;
        self.width[3] = link.w;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn displace_planar(&self, inp: &AVFrame, xin: &AVFrame, yin: &AVFrame, out: &mut AVFrame) {
        for plane in 0..self.nb_planes {
            let h = self.height[plane];
            let w = self.width[plane];
            let dlinesize = out.linesize[plane].max(0) as usize;
            let slinesize = inp.linesize[plane].max(0) as usize;
            let xlinesize = xin.linesize[plane].max(0) as usize;
            let ylinesize = yin.linesize[plane].max(0) as usize;
            let src = inp.plane(plane);
            let ysrc_all = yin.plane(plane);
            let xsrc_all = xin.plane(plane);
            let dst = out.plane_mut(plane);
            let blank = self.blank[plane];
            for y in 0..h as usize {
                let ysrc = &ysrc_all[y * ylinesize..];
                let xsrc = &xsrc_all[y * xlinesize..];
                match self.edge {
                    EdgeMode::Blank => {
                        for x in 0..w as usize {
                            let yy = y as i32 + ysrc[x] as i32 - 128;
                            let xx = x as i32 + xsrc[x] as i32 - 128;
                            dst[y * dlinesize + x] = if yy < 0 || yy >= h || xx < 0 || xx >= w {
                                blank
                            } else {
                                src[yy as usize * slinesize + xx as usize]
                            };
                        }
                    }
                    EdgeMode::Smear => {
                        for x in 0..w as usize {
                            let yy = (y as i32 + ysrc[x] as i32 - 128).clamp(0, h - 1);
                            let xx = (x as i32 + xsrc[x] as i32 - 128).clamp(0, w - 1);
                            dst[y * dlinesize + x] = src[yy as usize * slinesize + xx as usize];
                        }
                    }
                    EdgeMode::Wrap => {
                        for x in 0..w as usize {
                            let mut yy = (y as i32 + ysrc[x] as i32 - 128) % h;
                            let mut xx = (x as i32 + xsrc[x] as i32 - 128) % w;
                            if yy < 0 {
                                yy += h;
                            }
                            if xx < 0 {
                                xx += w;
                            }
                            dst[y * dlinesize + x] = src[yy as usize * slinesize + xx as usize];
                        }
                    }
                    EdgeMode::Mirror => {
                        for x in 0..w as usize {
                            let mut yy = y as i32 + ysrc[x] as i32 - 128;
                            let mut xx = x as i32 + xsrc[x] as i32 - 128;
                            if yy < 0 {
                                yy = (-yy) % h;
                            }
                            if xx < 0 {
                                xx = (-xx) % w;
                            }
                            if yy >= h {
                                yy = h - (yy % h) - 1;
                            }
                            if xx >= w {
                                xx = w - (xx % w) - 1;
                            }
                            dst[y * dlinesize + x] = src[yy as usize * slinesize + xx as usize];
                        }
                    }
                }
            }
        }
    }

    fn displace_packed(&self, inp: &AVFrame, xin: &AVFrame, yin: &AVFrame, out: &mut AVFrame) {
        let step = self.step;
        let h = self.height[0];
        let w = self.width[0];
        let dlinesize = out.linesize[0].max(0) as usize;
        let slinesize = inp.linesize[0].max(0) as usize;
        let xlinesize = xin.linesize[0].max(0) as usize;
        let ylinesize = yin.linesize[0].max(0) as usize;
        let src = inp.plane(0);
        let ysrc_all = yin.plane(0);
        let xsrc_all = xin.plane(0);
        let dst = out.plane_mut(0);
        let blank = self.blank;
        for y in 0..h as usize {
            let ysrc = &ysrc_all[y * ylinesize..];
            let xsrc = &xsrc_all[y * xlinesize..];
            match self.edge {
                EdgeMode::Blank => {
                    for x in 0..w as usize {
                        for c in 0..self.nb_components {
                            let yy = y as i32 + (ysrc[x * step + c] as i32 - 128);
                            let xx = x as i32 + (xsrc[x * step + c] as i32 - 128);
                            dst[y * dlinesize + x * step + c] =
                                if yy < 0 || yy >= h || xx < 0 || xx >= w {
                                    blank[c]
                                } else {
                                    src[yy as usize * slinesize + xx as usize * step + c]
                                };
                        }
                    }
                }
                EdgeMode::Smear => {
                    for x in 0..w as usize {
                        for c in 0..self.nb_components {
                            let yy = (y as i32 + (ysrc[x * step + c] as i32 - 128)).clamp(0, h - 1);
                            let xx = (x as i32 + (xsrc[x * step + c] as i32 - 128)).clamp(0, w - 1);
                            dst[y * dlinesize + x * step + c] =
                                src[yy as usize * slinesize + xx as usize * step + c];
                        }
                    }
                }
                EdgeMode::Wrap => {
                    for x in 0..w as usize {
                        for c in 0..self.nb_components {
                            let mut yy = (y as i32 + (ysrc[x * step + c] as i32 - 128)) % h;
                            let mut xx = (x as i32 + (xsrc[x * step + c] as i32 - 128)) % w;
                            if yy < 0 {
                                yy += h;
                            }
                            if xx < 0 {
                                xx += w;
                            }
                            dst[y * dlinesize + x * step + c] =
                                src[yy as usize * slinesize + xx as usize * step + c];
                        }
                    }
                }
                EdgeMode::Mirror => {
                    for x in 0..w as usize {
                        for c in 0..self.nb_components {
                            let mut yy = y as i32 + ysrc[x * step + c] as i32 - 128;
                            let mut xx = x as i32 + xsrc[x * step + c] as i32 - 128;
                            if yy < 0 {
                                yy = (-yy) % h;
                            }
                            if xx < 0 {
                                xx = (-xx) % w;
                            }
                            if yy >= h {
                                yy = h - (yy % h) - 1;
                            }
                            if xx >= w {
                                xx = w - (xx % w) - 1;
                            }
                            dst[y * dlinesize + x * step + c] =
                                src[yy as usize * slinesize + xx as usize * step + c];
                        }
                    }
                }
            }
        }
    }

    /// `process_frame()`: displace `inp` by the `xin`/`yin` maps.
    pub fn filter_triple(
        &mut self,
        inp: &AVFrame,
        xin: &AVFrame,
        yin: &AVFrame,
    ) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        if inp.width != xin.width
            || inp.height != xin.height
            || inp.width != yin.width
            || inp.height != yin.height
        {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(self.format, inp.width, inp.height)?;
        av_frame_copy_props(&mut out, inp);
        out.pts = inp.pts;
        if self.nb_planes > 1 || self.nb_components == 1 {
            self.displace_planar(inp, xin, yin, &mut out);
        } else {
            self.displace_packed(inp, xin, yin, &mut out);
        }
        Ok(out)
    }
}

impl FilterInstance for DisplaceFilter {
    fn name(&self) -> &str {
        "displace"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        DISPLACE_FORMATS8
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        // Single-input fallback: without the two maps the C framesync emits
        // no frame; the port passes the source frame through.
        Ok(frame)
    }
}

// ============================================================= freezeframes
//
// Port of `vf_freezeframes.c` (activate() driven state machine).

/// `vf_freezeframes.c`.
pub struct FreezeFramesFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `first` option (0..INT64_MAX, default 0).
    pub first: i64,
    /// `last` option (0..INT64_MAX, default 0).
    pub last: i64,
    /// `replace` option (0..INT64_MAX, default 0).
    pub replace: i64,
    replace_frame: Option<AVFrame>,
    /// Frames of input 0 waiting to be consumed (`inl0`'s FIFO).
    src_queue: VecDeque<AVFrame>,
    /// `filter_link->frame_count_out` of input 0.
    src_count: u64,
    /// `filter_link->frame_count_out` of input 1.
    rep_count: u64,
    configured: bool,
}

impl FreezeFramesFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("source", MEDIA_VIDEO),
                FilterPad::new("replace", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            first: 0,
            last: 0,
            replace: 0,
            replace_frame: None,
            src_queue: VecDeque::new(),
            src_count: 0,
            rep_count: 0,
            configured: false,
        });
        walk_opts(args, &["first", "last", "replace"], |key, val| {
            match key {
                "first" => s.first = parse_int64_opt(val, 0, i64::MAX)?,
                "last" => s.last = parse_int64_opt(val, 0, i64::MAX)?,
                "replace" => s.replace = parse_int64_opt(val, 0, i64::MAX)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// One pass of the C `activate()` loop: offer the next source frame (if
    /// any) and the next replace frame (if any), returning the frame the C
    /// would push downstream this pass.
    pub fn push(
        &mut self,
        source: Option<AVFrame>,
        replace: Option<AVFrame>,
    ) -> Result<Option<AVFrame>, i32> {
        if let Some(src) = source {
            self.src_queue.push_back(src);
        }
        let drop = self.src_count >= self.first as u64 && self.src_count <= self.last as u64;
        let replace_now = self.rep_count == self.replace as u64;
        let mut out = None;

        if drop && self.replace_frame.is_some() {
            if let Some(sf) = self.src_queue.pop_front() {
                self.src_count += 1;
                let mut nf = match self.replace_frame.as_ref() {
                    Some(rf) => rf.clone_ref(),
                    None => return Err(EINVAL),
                };
                nf.pts = sf.pts;
                out = Some(nf);
            }
        } else if !drop {
            if let Some(sf) = self.src_queue.pop_front() {
                self.src_count += 1;
                out = Some(sf);
            }
        }

        if let Some(rep) = replace {
            self.rep_count += 1;
            if replace_now {
                self.replace_frame = Some(rep);
            }
        }

        Ok(out)
    }

    /// Convenience for lockstep streams: one frame on each input.
    pub fn filter_pair(
        &mut self,
        source: AVFrame,
        replace: AVFrame,
    ) -> Result<Option<AVFrame>, i32> {
        self.push(Some(source), Some(replace))
    }
}

impl FilterInstance for FreezeFramesFilter {
    fn name(&self) -> &str {
        "freezeframes"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, _link: &Link) -> Result<(), i32> {
        self.configured = true;
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        match self.push(Some(frame), None)? {
            Some(f) => Ok(f),
            None => Err(EAGAIN),
        }
    }
}

// =============================================================== framepack
//
// Port of `vf_framepack.c`.

/// 8-bit members of `formats_supported[]`.
pub const FRAMEPACK_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "gbrp", "yuva420p", "yuva422p", "yuva444p",
    "gbrap",
];

/// `enum AVStereo3DType` values used by `framepack`.
pub const AV_STEREO3D_SIDEBYSIDE: i64 = 1;
pub const AV_STEREO3D_TOPBOTTOM: i64 = 2;
pub const AV_STEREO3D_FRAMESEQUENCE: i64 = 3;
pub const AV_STEREO3D_LINES: i64 = 6;
pub const AV_STEREO3D_COLUMNS: i64 = 7;

/// `format` unit names of `framepack`.
pub const FRAMEPACK_FORMAT_NAMES: &[(&str, i64)] = &[
    ("sbs", AV_STEREO3D_SIDEBYSIDE),
    ("tab", AV_STEREO3D_TOPBOTTOM),
    ("frameseq", AV_STEREO3D_FRAMESEQUENCE),
    ("lines", AV_STEREO3D_LINES),
    ("columns", AV_STEREO3D_COLUMNS),
];

/// `vf_framepack.c`.
pub struct FramepackFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `format` option (default sbs).
    pub pack_format: i64,
    depth: i32,
    out_w: i32,
    out_h: i32,
    out_time_base: rustmpeg_util::AVRational,
    frame_rate: rustmpeg_util::AVRational,
    format: i32,
    configured: bool,
    pending: VecDeque<AVFrame>,
    next_is_left: bool,
    left: Option<AVFrame>,
}

impl FramepackFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut pack_format = AV_STEREO3D_SIDEBYSIDE;
        walk_opts(args, &["format"], |key, val| {
            match key {
                "format" => {
                    pack_format =
                        parse_int_named(val, FRAMEPACK_FORMAT_NAMES, 0.0, i32::MAX as f64)?
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(Self {
            in_pads: vec![
                FilterPad::new("left", MEDIA_VIDEO),
                FilterPad::new("right", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("packed", MEDIA_VIDEO)],
            pack_format,
            depth: 8,
            out_w: 0,
            out_h: 0,
            out_time_base: rustmpeg_util::AVRational::new(0, 1),
            frame_rate: rustmpeg_util::AVRational::new(0, 1),
            format: -1,
            configured: false,
            pending: VecDeque::new(),
            next_is_left: true,
            left: None,
        }))
    }

    /// Override the input frame rate (the C reads it from `FilterLink`; this
    /// crate's `Link` does not carry it, so it defaults to `1/time_base`).
    pub fn set_frame_rate(&mut self, fr: rustmpeg_util::AVRational) {
        self.frame_rate = fr;
    }

    /// `config_output()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, FRAMEPACK_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        self.depth = d.comp[0].depth;
        let mut width = link.w;
        let mut height = link.h;
        let mut time_base = link.time_base;
        let mut frame_rate = self.frame_rate;
        if frame_rate.num == 0 || frame_rate.den == 0 {
            frame_rate = rustmpeg_util::AVRational::new(time_base.den, time_base.num);
        }
        match self.pack_format {
            AV_STEREO3D_FRAMESEQUENCE => {
                time_base.den *= 2;
                frame_rate.num *= 2;
            }
            AV_STEREO3D_COLUMNS | AV_STEREO3D_SIDEBYSIDE => width *= 2,
            AV_STEREO3D_LINES | AV_STEREO3D_TOPBOTTOM => height *= 2,
            _ => return Err(EINVAL),
        }
        self.out_w = width;
        self.out_h = height;
        self.out_time_base = time_base;
        self.frame_rate = frame_rate;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn horizontal_pack(
        &self,
        out: &mut AVFrame,
        left: &AVFrame,
        right: &AVFrame,
        interleaved: bool,
    ) {
        let d = av_pix_fmt_desc_get(out.format).expect("pixdesc");
        if interleaved {
            let mut length = out.width / 2;
            let mut lines = out.height;
            for plane in 0..d.nb_components as usize {
                if plane == 1 || plane == 2 {
                    length = ceil_rshift(out.width / 2, d.log2_chroma_w);
                    lines = ceil_rshift(out.height, d.log2_chroma_h);
                }
                let lls = left.linesize[plane].max(0) as usize;
                let rls = right.linesize[plane].max(0) as usize;
                let dls = out.linesize[plane].max(0) as usize;
                let lp_all = left.plane(plane);
                let rp_all = right.plane(plane);
                let dp_all = out.plane_mut(plane);
                for i in 0..lines as usize {
                    for j in 0..length as usize {
                        let lp = i * lls + j;
                        let rp = i * rls + j;
                        let dp = i * dls + 2 * j;
                        if (d.log2_chroma_w != 0 || d.log2_chroma_h != 0)
                            && (plane == 1 || plane == 2)
                        {
                            let avg = (u16::from(lp_all[lp]) + u16::from(rp_all[rp])) / 2;
                            dp_all[dp] = avg as u8;
                            dp_all[dp + 1] = avg as u8;
                        } else {
                            dp_all[dp] = lp_all[lp];
                            dp_all[dp + 1] = rp_all[rp];
                        }
                    }
                }
            }
        } else {
            let nplanes = plane_count(&d);
            for i in 0..2usize {
                let view = if i == 0 { left } else { right };
                let psize = if self.depth > 8 { 2usize } else { 1 };
                let sub_w = (psize * view.width as usize) >> d.log2_chroma_w;
                let mut dst_off = [0usize; 4];
                dst_off[0] = i * view.width as usize * psize;
                dst_off[1] = i * sub_w;
                dst_off[2] = i * sub_w;
                // Upstream never initialises dst[3]; the oracle leaves the
                // alpha plane untouched, so only planes 0..2 are copied.
                dst_off[3] = 0;
                for p in 0..nplanes.min(3) {
                    let (pw, ph) = plane_dims(&d, view.width, view.height, p);
                    let sstep = plane_step(&d, p);
                    let sls = view.linesize[p].max(0) as usize;
                    let dls = out.linesize[p].max(0) as usize;
                    for row in 0..ph {
                        let src = &view.plane(p)[row * sls..row * sls + pw * sstep];
                        let dst = &mut out.plane_mut(p)
                            [dst_off[p] + row * dls..dst_off[p] + row * dls + pw * sstep];
                        dst.copy_from_slice(src);
                    }
                }
            }
        }
    }

    fn vertical_pack(&self, out: &mut AVFrame, left: &AVFrame, right: &AVFrame, interleaved: bool) {
        let d = av_pix_fmt_desc_get(out.format).expect("pixdesc");
        let nplanes = plane_count(&d);
        for i in 0..2usize {
            let view = if i == 0 { left } else { right };
            let sub_h = view.height >> d.log2_chroma_h;
            let mut dst_off = [0usize; 4];
            let mut ls = [0i32; 4];
            for p in 0..nplanes {
                let rows = if p == 1 || p == 2 { sub_h } else { view.height };
                let off = i as i32
                    * out.linesize[p]
                    * (i32::from(interleaved) + rows * (1 - i32::from(interleaved)));
                dst_off[p] = off.max(0) as usize;
                ls[p] = out.linesize[p] * (1 + i32::from(interleaved));
            }
            // Upstream never initialises dst[3]/linesizes[3] in these modes;
            // the oracle leaves the alpha plane untouched.
            for p in 0..nplanes.min(3) {
                let (pw, ph) = plane_dims(&d, view.width, view.height, p);
                let sstep = plane_step(&d, p);
                let sls = view.linesize[p].max(0) as usize;
                let dls = ls[p].max(0) as usize;
                for row in 0..ph {
                    let src = &view.plane(p)[row * sls..row * sls + pw * sstep];
                    let dst = &mut out.plane_mut(p)
                        [dst_off[p] + row * dls..dst_off[p] + row * dls + pw * sstep];
                    dst.copy_from_slice(src);
                }
            }
        }
    }

    /// `try_push_frame()` for one input pair: one packed frame for the
    /// spatial formats, two frames for `frameseq`.
    pub fn filter_pair(&mut self, left: AVFrame, right: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        if left.width != right.width || left.height != right.height {
            return Err(EINVAL);
        }
        if left.format != right.format {
            return Err(EINVAL);
        }
        if self.pack_format == AV_STEREO3D_FRAMESEQUENCE {
            let pts = left.pts;
            let mut frames = Vec::with_capacity(2);
            for (i, mut view) in [left, right].into_iter().enumerate() {
                // set correct timestamps
                if pts != rustmpeg_util::AV_NOPTS_VALUE {
                    let dur = rustmpeg_util::av_rescale_q(
                        1,
                        rustmpeg_util::AVRational::new(self.frame_rate.den, self.frame_rate.num),
                        self.out_time_base,
                    );
                    view.pts = if i == 0 { pts * 2 } else { pts * 2 + dur };
                    view.duration = dur;
                }
                frames.push(view);
            }
            return Ok(frames);
        }

        let mut out = alloc_video_frame(self.format, self.out_w, self.out_h)?;
        let ret = av_frame_copy_props(&mut out, &left);
        if ret < 0 {
            return Err(ret);
        }
        match self.pack_format {
            AV_STEREO3D_SIDEBYSIDE => self.horizontal_pack(&mut out, &left, &right, false),
            AV_STEREO3D_COLUMNS => self.horizontal_pack(&mut out, &left, &right, true),
            AV_STEREO3D_TOPBOTTOM => self.vertical_pack(&mut out, &left, &right, false),
            AV_STEREO3D_LINES => self.vertical_pack(&mut out, &left, &right, true),
            _ => return Err(EINVAL),
        }
        Ok(vec![out])
    }
}

impl FilterInstance for FramepackFilter {
    fn name(&self) -> &str {
        "framepack"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        FRAMEPACK_FORMATS8
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }

    /// Linear fallback: successive frames alternate left/right and the
    /// packed output (if already produced) is returned.
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.setup(link)?;
        }
        if self.next_is_left {
            self.left = Some(frame);
        } else if let Some(left) = self.left.take() {
            let outs = self.filter_pair(left, frame)?;
            self.pending.extend(outs);
        }
        self.next_is_left = !self.next_is_left;
        self.pending.pop_front().ok_or(EAGAIN)
    }
}

/// Extract `comp` step for a plane from the descriptor (`max_step`).
fn plane_step(d: &PixDesc, plane: usize) -> usize {
    d.max_step[plane.min(3)].max(0) as usize
}

// =============================================================== removelogo
//
// Port of `vf_removelogo.c` + `bbox.c`.

/// `FFBoundingBox`.
#[derive(Clone, Copy, Default, Debug)]
pub struct BBox {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
}

/// `bbox_8()` from `bbox.c` (returns 0 when the image has no point above
/// `min_val`).
fn calculate_bounding_box(
    bbox: &mut BBox,
    data: &[u8],
    linesize: usize,
    w: i32,
    h: i32,
    min_val: i32,
) -> i32 {
    let w = w.max(0) as usize;
    let h = h.max(0) as usize;
    if w == 0 || h == 0 {
        return 0;
    }
    // left bound
    let mut start_x = 0usize;
    'outl: while start_x < w {
        for y in 0..h {
            if i32::from(data[y * linesize + start_x]) > min_val {
                break 'outl;
            }
        }
        start_x += 1;
    }
    if start_x == w {
        return 0;
    }
    // right bound
    let mut end_x = w - 1;
    'outr: while end_x >= start_x {
        for y in 0..h {
            if i32::from(data[y * linesize + end_x]) > min_val {
                break 'outr;
            }
        }
        if end_x == 0 {
            break;
        }
        end_x -= 1;
    }
    // top bound
    let mut start_y = 0usize;
    'outt: while start_y < h {
        for x in 0..w {
            if i32::from(data[start_y * linesize + x]) > min_val {
                break 'outt;
            }
        }
        start_y += 1;
    }
    // bottom bound
    let mut end_y = h - 1;
    'outb: while end_y >= start_y {
        for x in 0..w {
            if i32::from(data[end_y * linesize + x]) > min_val {
                break 'outb;
            }
        }
        if end_y == 0 {
            break;
        }
        end_y -= 1;
    }
    bbox.x1 = start_x as i32;
    bbox.y1 = start_y as i32;
    bbox.x2 = end_x as i32;
    bbox.y2 = end_y as i32;
    1
}

/// `apply_mask_fudge_factor()`.
fn apply_mask_fudge_factor(x: u8) -> u8 {
    (x >> 2).wrapping_add(x)
}

/// Load a binary PGM (`P5`, maxval <= 255) as GRAY8.
fn load_pgm(data: &[u8]) -> Result<(i32, i32, Vec<u8>), i32> {
    let mut pos = 0usize;

    fn skip_ws_comments(data: &[u8], pos: &mut usize) {
        loop {
            while *pos < data.len() && (data[*pos] as char).is_ascii_whitespace() {
                *pos += 1;
            }
            if *pos < data.len() && data[*pos] == b'#' {
                while *pos < data.len() && data[*pos] != b'\n' {
                    *pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn token<'a>(data: &'a [u8], pos: &mut usize) -> Result<&'a [u8], i32> {
        skip_ws_comments(data, pos);
        let start = *pos;
        while *pos < data.len() && !(data[*pos] as char).is_ascii_whitespace() {
            *pos += 1;
        }
        if start == *pos {
            return Err(EINVAL);
        }
        Ok(&data[start..*pos])
    }

    let magic = token(data, &mut pos)?;
    if magic != b"P5" {
        return Err(EINVAL);
    }
    let w: i32 = std::str::from_utf8(token(data, &mut pos)?)
        .map_err(|_| EINVAL)?
        .parse()
        .map_err(|_| EINVAL)?;
    let h: i32 = std::str::from_utf8(token(data, &mut pos)?)
        .map_err(|_| EINVAL)?
        .parse()
        .map_err(|_| EINVAL)?;
    let maxval: i32 = std::str::from_utf8(token(data, &mut pos)?)
        .map_err(|_| EINVAL)?
        .parse()
        .map_err(|_| EINVAL)?;
    if w <= 0 || h <= 0 || maxval <= 0 || maxval > 255 {
        return Err(EINVAL);
    }
    // exactly one whitespace byte separates the header from the raster
    if pos < data.len() && data[pos] == b'\r' && pos + 1 < data.len() && data[pos + 1] == b'\n' {
        pos += 2;
    } else {
        pos += 1;
    }
    let n = w as usize * h as usize;
    if data.len() < pos + n {
        return Err(EINVAL);
    }
    Ok((w, h, data[pos..pos + n].to_vec()))
}

/// Pre-process a mask image into distance information (`Manhattan`
/// distance from the logo edge, then the fudge factor).
fn convert_mask_to_strength_mask(
    data: &mut [u8],
    linesize: usize,
    w: i32,
    h: i32,
    min_val: i32,
    max_mask_size: &mut i32,
) {
    let w = w.max(0) as usize;
    let h = h.max(0) as usize;
    let mut current_pass: u8 = 0;

    for y in 0..h {
        for x in 0..w {
            data[y * linesize + x] = u8::from(i32::from(data[y * linesize + x]) > min_val);
        }
    }

    loop {
        let mut has_anything_changed = false;
        current_pass = current_pass.wrapping_add(1);
        if h < 3 || w < 3 {
            break;
        }
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let idx = y * linesize + x;
                if data[idx] >= current_pass
                    && data[idx + 1] >= current_pass
                    && data[idx - 1] >= current_pass
                    && data[idx + linesize] >= current_pass
                    && data[idx - linesize] >= current_pass
                {
                    data[idx] = data[idx].wrapping_add(1);
                    has_anything_changed = true;
                }
            }
        }
        if !has_anything_changed {
            break;
        }
    }

    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            data[y * linesize + x] = apply_mask_fudge_factor(data[y * linesize + x]);
        }
    }

    let next_pass = i32::from(current_pass) + 1;
    *max_mask_size = (next_pass >> 2) + next_pass;
}

/// `generate_half_size_image()`.
fn generate_half_size_image(
    src_data: &[u8],
    src_linesize: usize,
    dst_data: &mut [u8],
    dst_linesize: usize,
    src_w: i32,
    src_h: i32,
    max_mask_size: &mut i32,
) {
    let sw = src_w.max(0) as usize;
    let sh = src_h.max(0) as usize;
    for y in 0..sh / 2 {
        for x in 0..sw / 2 {
            let v = u8::from(
                src_data[((y << 1) * src_linesize) + (x << 1)] != 0
                    || src_data[((y << 1) * src_linesize) + (x << 1) + 1] != 0
                    || src_data[(((y << 1) + 1) * src_linesize) + (x << 1)] != 0
                    || src_data[(((y << 1) + 1) * src_linesize) + (x << 1) + 1] != 0,
            );
            dst_data[y * dst_linesize + x] = v.min(1);
        }
    }
    convert_mask_to_strength_mask(
        dst_data,
        dst_linesize,
        src_w / 2,
        src_h / 2,
        0,
        max_mask_size,
    );
}

/// `blur_pixel()`: average of the pixels inside the circular mask that are
/// outside the logo.
fn blur_pixel(
    mask: &[Vec<Vec<u8>>],
    mask_data: &[u8],
    mask_linesize: usize,
    image_data: &[u8],
    image_linesize: usize,
    w: i32,
    h: i32,
    x: i32,
    y: i32,
) -> u32 {
    let mask_size = mask_data[y as usize * mask_linesize + x as usize] as usize;
    let start_posx = 0.max(x - mask_size as i32) as usize;
    let start_posy = 0.max(y - mask_size as i32) as usize;
    let end_posx = (w - 1).min(x + mask_size as i32) as usize;
    let end_posy = (h - 1).min(y + mask_size as i32) as usize;

    let mut accumulator: u32 = 0;
    let mut divisor: u32 = 0;

    for j in start_posy..=end_posy {
        for i in start_posx..=end_posx {
            if mask_data[j * mask_linesize + i] == 0
                && mask[mask_size][i - start_posx][j - start_posy] != 0
            {
                accumulator += u32::from(image_data[j * image_linesize + i]);
                divisor += 1;
            }
        }
    }

    if divisor == 0 {
        255
    } else {
        (accumulator + divisor / 2) / divisor
    }
}

/// `blur_image()` on the in-place (writable frame) path.
fn blur_image(
    mask: &[Vec<Vec<u8>>],
    plane: &mut [u8],
    linesize: usize,
    mask_data: &[u8],
    mask_linesize: usize,
    w: i32,
    h: i32,
    bbox: &BBox,
) {
    if bbox.x2 < bbox.x1 || bbox.y2 < bbox.y1 {
        return;
    }
    for y in bbox.y1..=bbox.y2 {
        for x in bbox.x1..=bbox.x2 {
            if mask_data[y as usize * mask_linesize + x as usize] != 0 {
                let v = blur_pixel(mask, mask_data, mask_linesize, plane, linesize, w, h, x, y);
                plane[y as usize * linesize + x as usize] = v as u8;
            }
        }
    }
}

/// `vf_removelogo.c` (yuv420p, binary PGM masks).
pub struct RemoveLogoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `filename`/`f` option.
    pub filename: Option<String>,
    max_mask_size: i32,
    /// Width of the mask image.
    pub mask_w: i32,
    /// Height of the mask image.
    pub mask_h: i32,
    full_mask_data: Vec<u8>,
    full_mask_bbox: BBox,
    half_mask_data: Vec<u8>,
    half_mask_bbox: BBox,
    mask: Vec<Vec<Vec<u8>>>,
    format: i32,
    configured: bool,
}

impl RemoveLogoFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            filename: None,
            max_mask_size: 0,
            mask_w: 0,
            mask_h: 0,
            full_mask_data: Vec::new(),
            full_mask_bbox: BBox::default(),
            half_mask_data: Vec::new(),
            half_mask_bbox: BBox::default(),
            mask: Vec::new(),
            format: -1,
            configured: false,
        });
        walk_opts(args, &["filename"], |key, val| {
            match key {
                "filename" | "f" => s.filename = Some(strip_quotes(val)),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        if s.filename.is_none() {
            return Err(EINVAL);
        }
        let filename = s.filename.clone().unwrap();
        let bytes = std::fs::read(filename).map_err(|_| EINVAL)?;
        s.load_mask(&bytes)?;
        Ok(s)
    }

    /// Parse the options but take the mask image bytes directly (same PGM
    /// loader as [`Self::parse`]; used by the oracle tests).
    pub fn parse_with_mask(args: &str, mask: &[u8]) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            filename: None,
            max_mask_size: 0,
            mask_w: 0,
            mask_h: 0,
            full_mask_data: Vec::new(),
            full_mask_bbox: BBox::default(),
            half_mask_data: Vec::new(),
            half_mask_bbox: BBox::default(),
            mask: Vec::new(),
            format: -1,
            configured: false,
        });
        walk_opts(args, &["filename"], |key, val| {
            match key {
                "filename" | "f" => s.filename = Some(strip_quotes(val)),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        s.load_mask(mask)?;
        Ok(s)
    }

    /// `init()`: load the mask, build the strength images and the circular
    /// masks.
    fn load_mask(&mut self, bytes: &[u8]) -> Result<(), i32> {
        let (w, h, mut data) = load_pgm(bytes)?;
        self.mask_w = w;
        self.mask_h = h;

        let mut full_max = 0i32;
        convert_mask_to_strength_mask(&mut data, w as usize, w, h, 16, &mut full_max);
        self.full_mask_data = data;

        let mut half = vec![0u8; (w / 2).max(0) as usize * (h / 2).max(0) as usize];
        let mut half_max = 0i32;
        generate_half_size_image(
            &self.full_mask_data,
            w as usize,
            &mut half,
            (w / 2) as usize,
            w,
            h,
            &mut half_max,
        );
        self.half_mask_data = half;
        self.max_mask_size = full_max.max(half_max);

        let mut mask: Vec<Vec<Vec<u8>>> = Vec::with_capacity(self.max_mask_size as usize + 1);
        for a in 0..=self.max_mask_size as usize {
            let n = 2 * a + 1;
            let mut rows = Vec::with_capacity(n);
            for b in 0..n {
                let mut row = vec![0u8; n];
                for c in 0..n {
                    let bb = b as i32 - a as i32;
                    let cc = c as i32 - a as i32;
                    row[c] = u8::from((bb * bb) + (cc * cc) <= (a as i32) * (a as i32));
                }
                rows.push(row);
            }
            mask.push(rows);
        }
        self.mask = mask;

        calculate_bounding_box(
            &mut self.full_mask_bbox,
            &self.full_mask_data,
            w as usize,
            w,
            h,
            0,
        );
        calculate_bounding_box(
            &mut self.half_mask_bbox,
            &self.half_mask_data,
            (w / 2) as usize,
            w / 2,
            h / 2,
            0,
        );
        Ok(())
    }

    /// `config_props_input()`: the mask must match the video size.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        if link.format != rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P {
            return Err(EINVAL);
        }
        if link.w != self.mask_w || link.h != self.mask_h {
            return Err(EINVAL);
        }
        self.format = link.format;
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for RemoveLogoFilter {
    fn name(&self) -> &str {
        "removelogo"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }

    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let w = frame.width;
        let h = frame.height;
        for p in 0..3usize {
            let stride = frame.linesize[p].max(0) as usize;
            let rows = if p == 0 { h } else { h / 2 }.max(0) as usize;
            let len = stride * rows;
            let mut plane = frame.plane(p)[..len].to_vec();
            if p == 0 {
                blur_image(
                    &self.mask,
                    &mut plane,
                    stride,
                    &self.full_mask_data,
                    w as usize,
                    w,
                    h,
                    &self.full_mask_bbox,
                );
            } else {
                blur_image(
                    &self.mask,
                    &mut plane,
                    stride,
                    &self.half_mask_data,
                    (w / 2) as usize,
                    w / 2,
                    h / 2,
                    &self.half_mask_bbox,
                );
            }
            frame.plane_mut(p)[..len].copy_from_slice(&plane);
        }
        Ok(frame)
    }
}
