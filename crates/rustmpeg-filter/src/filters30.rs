//! Filter batch 30: fieldorder, framestep, lagfun, maskfun and removegrain
//! (wave-86).
//!
//! Clean-room ports of `libavfilter/vf_fieldorder.c`,
//! `libavfilter/vf_framestep.c`, `libavfilter/vf_lagfun.c`,
//! `libavfilter/vf_maskfun.c` and `libavfilter/vf_removegrain.c` (with the
//! context from `libavfilter/removegrain.h`) against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING (no libavfilter entry is IN_PROGRESS), and the system ffmpeg 9.1
//! on PATH exposes all five filters (`fieldorder`, `framestep`, `lagfun`,
//! `maskfun`, `removegrain`). All are deterministic, single-input 8-bit
//! filters.
//!
//! Rejected candidates from the wave pool: `vsrc_testsrc.c` (huge generator
//! with dozens of patterns), `vsrc_sierpinski.c`/`vsrc_life.c`/
//! `vsrc_mandelbrot.c`/`vsrc_cellauto.c` (source filters - this crate's graph
//! is input -> output), `vf_waveform.c` (3189 lines of graticule/envelope
//! machinery), `vf_vmafmotion.c` (needs libvmaf), `vf_signature.c` (hash
//! backends plus MPEG-7 lookup state), `vf_deshake.c` (motion estimation over
//! the transform helpers), `vf_find_rect.c` (loads an image file,
//! metadata-only), `vf_tonemap.c` (float-only zscale path), `vf_ciescope.c`
//! (huge constant tables), `vf_datascope.c` (pathological multi-mode
//! debugger) and `vf_tmidequalizer.c` (float histogram equalizer; deferred).
//!
//! The filters are exposed as public structs in this module (the module
//! itself is registered in `lib.rs`; the shared factory in `filters.rs` is
//! outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `fieldorder`:
//!   - `order` (int, default `tff`=1, range 0..1, unit `order`):
//!     `bff`=0, `tff`=1.
//!   - Positional: `order`.
//! * `framestep`:
//!   - `step` (int, default 1, range 1..INT_MAX).
//!   - Positional: `step`.
//! * `lagfun`:
//!   - `decay` (float, default 0.95, range 0..1).
//!   - `planes` (flags, default 0xF, range 0..0xF).
//!   - Positional: `decay planes`.
//! * `maskfun`:
//!   - `low` (int, default 10, range 0..UINT16_MAX).
//!   - `high` (int, default 10, range 0..UINT16_MAX).
//!   - `planes` (int, default 0xF, range 0..0xF).
//!   - `fill` (int, default 0, range 0..UINT16_MAX).
//!   - `sum` (int, default 10, range 0..UINT16_MAX).
//!   - Positional: `low high planes fill sum`.
//! * `removegrain`:
//!   - `m0`..`m3` (int, default 0, range 0..24) - per-plane mode.
//!   - Positional: `m0 m1 m2 m3`.
//!
//! # Pixel formats
//!
//! * `fieldorder`: every format that is not hardware-accelerated, not
//!   paletted, not a bitstream format, has components and has
//!   `log2_chroma_h == 0` (the upstream `query_formats` predicate). The
//!   transform is pure row arithmetic, so it is depth-agnostic.
//! * `framestep`: no format list (any format); frames are forwarded or
//!   dropped untouched.
//! * `lagfun`: the 8-bit members of its `pixel_fmts` list: `gray8 yuv410p
//!   yuv411p yuv420p yuv422p yuv440p yuv444p yuvj420p yuvj422p yuvj440p
//!   yuvj444p yuvj411p gbrp`.
//! * `maskfun`: the 8-bit members of its `pix_fmts` list: `yuva444p yuv444p
//!   yuv440p yuvj444p yuvj440p yuva422p yuv422p yuva420p yuv420p yuvj422p
//!   yuvj420p yuvj411p yuv411p yuv410p gbrp gbrap gray`.
//! * `removegrain`: its whole upstream list is 8-bit: `gray8 yuv420p yuv422p
//!   yuv444p yuva420p yuva422p yuva444p yuv440p yuv411p yuv410p yuvj411p
//!   yuvj420p yuvj422p yuvj440p yuvj444p gbrp gbrap`.
//!
//! # Port notes / limits
//!
//! * Only the 8-bit paths are implemented. Skipped template instantiations:
//!   `lagfun`'s `lagfun_frame16`/`lagfun_frame32` (and the disabled
//!   `framed*` variants) for the 9/10/12/14/16-bit and float formats in its
//!   list; `maskfun`'s `maskfun16`/`getsum16` (9..16-bit formats). Such
//!   formats are rejected at configure time. `fieldorder`, `framestep` and
//!   `removegrain` are 8-bit-only here by nature (removegrain upstream is
//!   8-bit-only; fieldorder/framestep are byte-row operations that work for
//!   any depth).
//! * Slice threading collapses to one job (`-filter_threads 1` is the oracle
//!   setting). `process_command` runtime updates (`lagfun` decay/planes,
//!   `maskfun` thresholds/fill/sum) and timeline `is_disabled` handling are
//!   not modelled by this crate's filter API: options apply at configure
//!   time.
//! * `framestep`'s output frame rate (`in frame_rate / step`) is not part of
//!   this crate's [`Link`]; the output rate is not modelled.
//! * `maskfun`'s `empty` frame is allocated at configure time exactly like
//!   `ff_get_video_buffer` and filled by `fill_frame`. When a frame is not
//!   writable upstream allocates a fresh output and leaves unselected planes
//!   uninitialized; this crate zero-fills fresh plane buffers, the only
//!   difference (the oracle path is writable).
//! * `removegrain`'s x86 SIMD row functions (`s->fl[i]`) are not ported: the
//!   oracle runs with `-cpuflags 0`, i.e. the scalar C reference.
//! * `framestep` keeps the frames whose 0-based input index is a multiple of
//!   `step` (the C tests `inl->frame_count_out` before the frame is
//!   forwarded), and drops the rest (`EAGAIN` on the push API).
//! * `fieldorder` works in place when the frame is writable; for the bottom
//!   direction the last line then reads a row the pass has already shifted,
//!   exactly like the C (the oracle fixture captures it). The non-writable
//!   path allocates a new frame and reads the untouched input.
//! * `maskfun`'s default `sum=10` makes the row-sum check trip on typical
//!   content, so the default output is the pre-filled `empty` frame; both
//!   the trip and the threshold paths are oracle-tested.
//! * `removegrain`'s `skip_odd`/`skip_even` are global once any plane selects
//!   mode 13/15 or 14/16 (the C keeps them in the filter context, not per
//!   plane). For a 1-pixel-wide plane the C writes one byte past the row
//!   (`dst[0] = src[0]` after the single-pixel advance); the port clamps.
//! * `fieldorder`: `frame->data[plane] && frame->linesize[plane]` terminates
//!   the plane loop; negative linesizes are not representable in this
//!   crate's top-down frames and are clamped by the copy helpers.
//! * `lagfun`/`maskfun`/`removegrain` use the float helpers exactly like the
//!   C: `lrintf` is `round_ties_even` (the default round-to-nearest-even
//!   FPU mode).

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
    clippy::field_reassign_with_default
)]

use crate::filters15::StreamFilter;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::frame_flag;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVFrame, av_frame_copy_props, av_image_fill_linesizes, av_pix_fmt_count_planes,
    av_pix_fmt_desc_get,
};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

// ------------------------------------------------------------------ args
//
// Filter argument syntax shared with the other batches: `key=value` pairs
// separated by ':', quoted values, and the AVOption positional shorthand
// (`avfilter.c:process_options` + `av_opt_set_from_string`).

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

/// `AV_OPT_TYPE_FLOAT` value parsing (range checked as a double).
fn parse_float_opt(s: &str, min: f64, max: f64) -> Result<f32, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v as f32)
}

/// `AV_OPT_TYPE_INT` with a named-constant unit.
fn parse_int_named(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some((_, v)) = names.iter().find(|(n, _)| *n == t) {
        return Ok(*v);
    }
    parse_int_opt(t, min, max)
}

/// Walk `args` segment by segment with the shorthand rules of
/// `avfilter.c:process_options`.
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

// ------------------------------------------------------- video plumbing

fn ceil_rshift(a: i32, b: i32) -> i32 {
    if b == 0 {
        a
    } else if a < 0 {
        -((-a) >> b)
    } else {
        (a + (1 << b) - 1) >> b
    }
}

fn is_alpha_plane(d: &rustmpeg_util::PixDesc, p: usize) -> bool {
    d.nb_components >= 4 && d.comp[3].plane as usize == p
}

fn plane_dims(d: &rustmpeg_util::PixDesc, w: i32, h: i32, p: usize) -> (usize, usize) {
    let (mut pw, mut ph) = (w.max(0) as usize, h.max(0) as usize);
    if p > 0 && !is_alpha_plane(d, p) {
        if d.log2_chroma_w > 0 {
            pw = (pw + (1usize << d.log2_chroma_w) - 1) >> d.log2_chroma_w;
        }
        if d.log2_chroma_h > 0 {
            ph = (ph + (1usize << d.log2_chroma_h) - 1) >> d.log2_chroma_h;
        }
    }
    (pw, ph)
}

fn plane_count(d: &rustmpeg_util::PixDesc) -> usize {
    let mut n = 1usize;
    for c in 0..d.nb_components.max(0) as usize {
        n = n.max(d.comp[c].plane as usize + 1);
    }
    n
}

fn frame_alloc_planes(f: &mut AVFrame, fmt: i32, w: i32, h: i32) -> Result<(), i32> {
    let d = av_pix_fmt_desc_get(fmt).ok_or(EINVAL)?;
    let linesizes = av_image_fill_linesizes(fmt, w).map_err(|_| EINVAL)?;
    f.width = w;
    f.height = h;
    f.format = fmt;
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, w, h, p);
        let size = linesizes[p].max(0) as usize * ph;
        f.linesize[p] = linesizes[p];
        f.buf[p] = Some(AVBuffer::from_bytes(&vec![0u8; size]));
    }
    Ok(())
}

/// Allocate a zeroed video frame with tight linesizes.
fn alloc_video_frame(fmt: i32, w: i32, h: i32) -> Result<AVFrame, i32> {
    if w <= 0 || h <= 0 {
        return Err(EINVAL);
    }
    let mut f = AVFrame::new();
    frame_alloc_planes(&mut f, fmt, w, h)?;
    Ok(f)
}

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &rustmpeg_util::PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

fn copy_plane(dst: &mut [u8], dls: usize, src: &[u8], sls: usize, row: usize, h: usize) {
    for y in 0..h {
        let so = y * sls;
        let do_ = y * dls;
        let n = row
            .min(src.len().saturating_sub(so))
            .min(dst.len().saturating_sub(do_));
        if n == 0 {
            break;
        }
        dst[do_..do_ + n].copy_from_slice(&src[so..so + n]);
    }
}

// ============================================================== fieldorder

/// Formats accepted by `vf_fieldorder.c`'s `query_formats`: not hardware
/// accelerated, not paletted, not bitstream, has components and no
/// vertically sub-sampled chroma.
fn fieldorder_format_ok(desc: &rustmpeg_util::PixDesc) -> bool {
    desc.flags & (AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PALETTE | AV_PIX_FMT_FLAG_BITSTREAM)
        == 0
        && desc.nb_components > 0
        && desc.log2_chroma_h == 0
}

/// `vf_fieldorder.c` - set the field order of an interlaced frame.
pub struct FieldOrderFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `order`: 1 = tff, 0 = bff.
    pub dst_tff: i32,
    line_size: [i32; 4],
    configured: bool,
}

impl FieldOrderFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            dst_tff: 1,
            line_size: [0; 4],
            configured: false,
        });
        walk_opts(args, &["order"], |k, v| {
            match k {
                "order" => {
                    s.dst_tff =
                        parse_int_named(v, &[("bff", 0), ("tff", 1)], 0.0, 1.0)? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_input`: active line sizes per plane.
    pub fn configure_input(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !fieldorder_format_ok(&desc) {
            return Err(EINVAL);
        }
        self.line_size = av_image_fill_linesizes(in_link.format, in_link.w).map_err(|_| EINVAL)?;
        self.configured = true;
        Ok(())
    }

    /// The upstream format list as pixel-format ids (for negotiation).
    #[must_use]
    pub fn supported_formats() -> Vec<i32> {
        let mut out = Vec::new();
        for fmt in 0..AV_PIX_FMT_NB {
            if let Some(desc) = av_pix_fmt_desc_get(fmt) {
                if fieldorder_format_ok(desc) {
                    out.push(fmt);
                }
            }
        }
        out
    }

    fn copy_row(dst: &mut [u8], do_: usize, src: &[u8], so: usize, n: usize) {
        let n = n
            .min(src.len().saturating_sub(so))
            .min(dst.len().saturating_sub(do_));
        if n > 0 {
            dst[do_..do_ + n].copy_from_slice(&src[so..so + n]);
        }
    }

    /// One plane, out-of-place, `dst_tff` = true (move every line up one
    /// line, working top to bottom; the original top line is lost and the
    /// new last line copies the penultimate line).
    fn plane_top(dst: &mut [u8], dstep: usize, src: &[u8], sstep: usize, h: usize, line_size: usize) {
        let (mut do_, mut so) = (0usize, 0usize);
        for line in 0..h {
            let s = if 1 + line < h {
                so + sstep
            } else {
                so.saturating_sub(2 * sstep)
            };
            Self::copy_row(dst, do_, src, s, line_size);
            do_ += dstep;
            so += sstep;
        }
    }

    /// One plane, out-of-place, `dst_tff` = false (move every line down one
    /// line, working bottom to top; the original bottom line is lost and the
    /// new first line copies the second line).
    fn plane_bottom(
        dst: &mut [u8],
        dstep: usize,
        src: &[u8],
        sstep: usize,
        h: usize,
        line_size: usize,
    ) {
        let mut do_ = (h - 1) * dstep;
        let mut so = (h - 1) * sstep;
        for line in (0..h).rev() {
            let s = if line > 0 {
                so.saturating_sub(sstep)
            } else {
                so + 2 * sstep
            };
            Self::copy_row(dst, do_, src, s, line_size);
            do_ = do_.saturating_sub(dstep);
            so = so.saturating_sub(sstep);
        }
    }

    /// In-place variants: `memcpy` between adjacent rows becomes
    /// `copy_within` (the C relies on non-overlapping rows; for h <= 2 the
    /// step is 0 and the copy is a no-op of a row onto itself).
    fn plane_top_inplace(data: &mut [u8], step: usize, h: usize, line_size: usize) {
        let (mut do_, mut so) = (0usize, 0usize);
        for line in 0..h {
            let s = if 1 + line < h {
                so + step
            } else {
                so.saturating_sub(2 * step)
            };
            let n = line_size
                .min(data.len().saturating_sub(s))
                .min(data.len().saturating_sub(do_));
            if n > 0 {
                data.copy_within(s..s + n, do_);
            }
            do_ += step;
            so += step;
        }
    }

    fn plane_bottom_inplace(data: &mut [u8], step: usize, h: usize, line_size: usize) {
        let mut do_ = (h - 1) * step;
        let mut so = (h - 1) * step;
        for line in (0..h).rev() {
            let s = if line > 0 {
                so.saturating_sub(step)
            } else {
                so + 2 * step
            };
            let n = line_size
                .min(data.len().saturating_sub(s))
                .min(data.len().saturating_sub(do_));
            if n > 0 {
                data.copy_within(s..s + n, do_);
            }
            do_ = do_.saturating_sub(step);
            so = so.saturating_sub(step);
        }
    }
}

impl FilterInstance for FieldOrderFilter {
    fn name(&self) -> &str {
        "fieldorder"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure_input(in_link)
    }

    /// `filter_frame`: progressive frames and frames already in the wanted
    /// field order pass through; otherwise every line moves one line up
    /// (tff) or down (bff).
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        if frame.flags & frame_flag::INTERLACED == 0
            || i32::from(frame.flags & frame_flag::TOP_FIELD_FIRST != 0) == self.dst_tff
        {
            return Ok(frame);
        }
        let h = frame.height.max(0) as usize;
        // `av_frame_is_writable`: the upstream filter then works in place,
        // so dst and src alias (visible for h <= 2 where the line step is 0).
        if frame.is_writable() {
            let mut out = frame;
            // The C loop: for (plane = 0; plane < 4 && frame->data[plane] &&
            // frame->linesize[plane]; plane++).
            for plane in 0..4 {
                if !out.plane_exists(plane) || out.linesize[plane] == 0 {
                    break;
                }
                let step = (out.linesize[plane].max(0) as usize) * usize::from(h > 2);
                let line_size = self.line_size[plane].max(0) as usize;
                if self.dst_tff != 0 {
                    Self::plane_top_inplace(out.plane_mut(plane), step, h, line_size);
                } else {
                    Self::plane_bottom_inplace(out.plane_mut(plane), step, h, line_size);
                }
            }
            if self.dst_tff != 0 {
                out.flags |= frame_flag::TOP_FIELD_FIRST;
            } else {
                out.flags &= !frame_flag::TOP_FIELD_FIRST;
            }
            return Ok(out);
        }
        let mut out = alloc_video_frame(frame.format, frame.width, frame.height)?;
        av_frame_copy_props(&mut out, &frame);
        for plane in 0..4 {
            if !frame.plane_exists(plane) || frame.linesize[plane] == 0 {
                break;
            }
            let dstep = (out.linesize[plane].max(0) as usize) * usize::from(h > 2);
            let sstep = (frame.linesize[plane].max(0) as usize) * usize::from(h > 2);
            let line_size = self.line_size[plane].max(0) as usize;
            if self.dst_tff != 0 {
                Self::plane_top(out.plane_mut(plane), dstep, frame.plane(plane), sstep, h, line_size);
            } else {
                Self::plane_bottom(
                    out.plane_mut(plane),
                    dstep,
                    frame.plane(plane),
                    sstep,
                    h,
                    line_size,
                );
            }
        }
        if self.dst_tff != 0 {
            out.flags |= frame_flag::TOP_FIELD_FIRST;
        } else {
            out.flags &= !frame_flag::TOP_FIELD_FIRST;
        }
        Ok(out)
    }
}

impl StreamFilter for FieldOrderFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ============================================================== framestep

/// `vf_framestep.c` - select one frame every N frames.
pub struct FrameStepFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `step` (1..INT_MAX).
    pub frame_step: i32,
    frame_count: i64,
}

impl FrameStepFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            frame_step: 1,
            frame_count: 0,
        });
        walk_opts(args, &["step"], |k, v| {
            match k {
                "step" => {
                    s.frame_step = parse_int_opt(v, 1.0, f64::from(i32::MAX))? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_output_props`: `out frame_rate = in frame_rate / step`.
    /// The frame rate is not part of this crate's [`Link`]; see the module
    /// notes.
    pub fn configure_output(&mut self, _in_link: &Link) -> Result<(), i32> {
        Ok(())
    }

    /// Input frames seen so far (`inl->frame_count_out`).
    #[must_use]
    pub fn frame_count(&self) -> i64 {
        self.frame_count
    }
}

impl FilterInstance for FrameStepFilter {
    fn name(&self) -> &str {
        "framestep"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure_output(in_link)
    }

    /// The C keeps a frame when `inl->frame_count_out % step == 0`; the
    /// counter is the 0-based index of the incoming frame. Dropped frames
    /// return `EAGAIN` on the push API - use the [`StreamFilter`] path.
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let keep = self.frame_count % i64::from(self.frame_step) == 0;
        self.frame_count = self.frame_count.wrapping_add(1);
        if keep { Ok(frame) } else { Err(EAGAIN) }
    }
}

impl StreamFilter for FrameStepFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        match self.filter_frame(link, frame) {
            Ok(f) => Ok(vec![f]),
            Err(EAGAIN) => Ok(Vec::new()),
            Err(e) => Err(e),
        }
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ================================================================== lagfun

/// 8-bit members of `vf_lagfun.c`'s `pixel_fmts` list.
pub const LAGFUN_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "gbrp",
];

/// `vf_lagfun.c` - slowly update darker pixels (temporal IIR).
pub struct LagfunFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `decay` (0..1, default 0.95).
    pub decay: f32,
    /// `planes` bitmask (0..0xF, default 0xF).
    pub planes: i32,
    depth: i32,
    nb_planes: usize,
    linesize: [i32; 4],
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    old: [Vec<f32>; 4],
    configured: bool,
}

impl LagfunFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            decay: 0.95,
            planes: 15,
            depth: 0,
            nb_planes: 0,
            linesize: [0; 4],
            planewidth: [0; 4],
            planeheight: [0; 4],
            old: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            configured: false,
        });
        walk_opts(args, &["decay", "planes"], |k, v| {
            match k {
                "decay" => s.decay = parse_float_opt(v, 0.0, 1.0)?,
                "planes" => s.planes = parse_int_opt(v, 0.0, 15.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_output`.
    pub fn configure_output(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, LAGFUN_FORMATS8) {
            return Err(EINVAL);
        }
        // Only the 8-bit template instantiation is ported.
        if desc.comp[0].depth != 8 || desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        self.depth = desc.comp[0].depth;
        self.nb_planes = av_pix_fmt_count_planes(in_link.format).map_err(|_| EINVAL)? as usize;
        self.linesize = av_image_fill_linesizes(in_link.format, in_link.w).map_err(|_| EINVAL)?;
        self.planewidth[1] = ceil_rshift(in_link.w, desc.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = in_link.w;
        self.planewidth[3] = in_link.w;
        self.planeheight[1] = ceil_rshift(in_link.h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = in_link.h;
        self.planeheight[3] = in_link.h;
        for p in 0..self.nb_planes {
            self.old[p] =
                vec![0f32; self.planewidth[p].max(0) as usize * self.planeheight[p].max(0) as usize];
        }
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for LagfunFilter {
    fn name(&self) -> &str {
        "lagfun"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure_output(in_link)
    }

    /// `filter_frame` (`lagfun_frame8`): `v = fmaxf(src, old * decay)`,
    /// `old = v`, `dst = lrintf(v)`; unselected planes are copied.
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(frame.format, frame.width, frame.height)?;
        av_frame_copy_props(&mut out, &frame);
        for p in 0..self.nb_planes {
            let width = self.planewidth[p].max(0) as usize;
            let height = self.planeheight[p].max(0) as usize;
            let sls = frame.linesize[p].max(0) as usize;
            let dls = out.linesize[p].max(0) as usize;
            if self.planes & (1 << p) == 0 {
                copy_plane(
                    out.plane_mut(p),
                    dls,
                    frame.plane(p),
                    sls,
                    self.linesize[p].max(0) as usize,
                    height,
                );
                continue;
            }
            let src = frame.plane(p);
            let dst = out.plane_mut(p);
            let old = &mut self.old[p];
            for y in 0..height {
                let so = y * sls;
                let do_ = y * dls;
                if so + width > src.len() || do_ + width > dst.len() {
                    return Err(EINVAL);
                }
                let oo = y * width;
                for x in 0..width {
                    let v = f32::max(f32::from(src[so + x]), old[oo + x] * self.decay);
                    old[oo + x] = v;
                    dst[do_ + x] = v.round_ties_even() as i64 as u8;
                }
            }
        }
        Ok(out)
    }
}

impl StreamFilter for LagfunFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ================================================================= maskfun

/// 8-bit members of `vf_maskfun.c`'s `pix_fmts` list.
pub const MASKFUN_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p",
    "yuva420p", "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p",
    "gbrp", "gbrap", "gray",
];

/// `vf_maskfun.c` - create a mask by thresholding.
pub struct MaskfunFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `low` threshold (0..UINT16_MAX, default 10).
    pub low: i32,
    /// `high` threshold (0..UINT16_MAX, default 10).
    pub high: i32,
    /// `planes` bitmask (0..0xF, default 0xF).
    pub planes: i32,
    /// `fill` value for the "empty" frame (0..UINT16_MAX, default 0).
    pub fill: i32,
    /// `sum` threshold multiplier (0..UINT16_MAX, default 10).
    pub sum: i32,
    depth: i32,
    max: i32,
    max_sum: u64,
    nb_planes: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    empty: Option<AVFrame>,
    configured: bool,
}

impl MaskfunFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            low: 10,
            high: 10,
            planes: 0xF,
            fill: 0,
            sum: 10,
            depth: 0,
            max: 0,
            max_sum: 0,
            nb_planes: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            empty: None,
            configured: false,
        });
        walk_opts(args, &["low", "high", "planes", "fill", "sum"], |k, v| {
            match k {
                "low" => s.low = parse_int_opt(v, 0.0, 65535.0)? as i32,
                "high" => s.high = parse_int_opt(v, 0.0, 65535.0)? as i32,
                "planes" => s.planes = parse_int_opt(v, 0.0, 15.0)? as i32,
                "fill" => s.fill = parse_int_opt(v, 0.0, 65535.0)? as i32,
                "sum" => s.sum = parse_int_opt(v, 0.0, 65535.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `fill_frame`: clamp fill to the format maximum, fill every plane.
    fn fill_frame(&mut self) {
        self.fill = self.fill.min(self.max);
        if let Some(empty) = &mut self.empty {
            let mut fill_planes: Vec<(usize, usize)> = Vec::new();
            for p in 0..self.nb_planes {
                fill_planes.push((p, self.planewidth[p].max(0) as usize));
            }
            for (p, w) in fill_planes {
                let h = self.planeheight[p].max(0) as usize;
                let ls = empty.linesize[p].max(0) as usize;
                let data = empty.plane_mut(p);
                for y in 0..h {
                    let o = y * ls;
                    let n = w.min(data.len().saturating_sub(o));
                    for b in &mut data[o..o + n] {
                        *b = self.fill as u8;
                    }
                }
            }
        }
    }

    /// `set_max_sum`.
    fn set_max_sum(&mut self) {
        self.max_sum = 0;
        for p in 0..self.nb_planes {
            if self.planes & (1 << p) == 0 {
                continue;
            }
            self.max_sum += self.sum as u64
                * self.planewidth[p].max(0) as u64
                * self.planeheight[p].max(0) as u64;
        }
    }

    /// `config_input`.
    pub fn configure_input(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, MASKFUN_FORMATS8) {
            return Err(EINVAL);
        }
        // Only the 8-bit template instantiation is ported.
        if desc.comp[0].depth != 8 || desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        self.nb_planes = av_pix_fmt_count_planes(in_link.format).map_err(|_| EINVAL)? as usize;
        self.planeheight[1] = ceil_rshift(in_link.h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = in_link.h;
        self.planeheight[3] = in_link.h;
        self.planewidth[1] = ceil_rshift(in_link.w, desc.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = in_link.w;
        self.planewidth[3] = in_link.w;
        self.depth = desc.comp[0].depth;
        self.max = (1 << self.depth) - 1;
        self.empty = Some(alloc_video_frame(in_link.format, in_link.w, in_link.h)?);
        self.fill_frame();
        self.set_max_sum();
        self.configured = true;
        Ok(())
    }

    /// `getsum8`: sum selected planes; true once `sum >= max_sum` at a row
    /// boundary.
    fn getsum(&self, frame: &AVFrame) -> bool {
        let mut sum: u64 = 0;
        for p in 0..self.nb_planes {
            if self.planes & (1 << p) == 0 {
                continue;
            }
            let w = self.planewidth[p].max(0) as usize;
            let h = self.planeheight[p].max(0) as usize;
            let ls = frame.linesize[p].max(0) as usize;
            let data = frame.plane(p);
            for y in 0..h {
                let o = y * ls;
                if o + w > data.len() {
                    return false;
                }
                for x in 0..w {
                    sum = sum.wrapping_add(u64::from(data[o + x]));
                }
                if sum >= self.max_sum {
                    return true;
                }
            }
        }
        false
    }
}

impl FilterInstance for MaskfunFilter {
    fn name(&self) -> &str {
        "maskfun"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure_input(in_link)
    }

    /// `filter_frame` (`maskfun8`): threshold selected planes; when the
    /// input sum reaches the limit, output the pre-filled empty frame.
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        if self.getsum(&frame) {
            let mut out = self.empty.clone().ok_or(EINVAL)?;
            out.pts = frame.pts;
            return Ok(out);
        }
        let mut out = if frame.is_writable() {
            frame
        } else {
            let mut o = alloc_video_frame(frame.format, frame.width, frame.height)?;
            av_frame_copy_props(&mut o, &frame);
            o
        };
        let low = self.low;
        let high = self.high;
        let max = self.max;
        for p in 0..self.nb_planes {
            if self.planes & (1 << p) == 0 {
                continue;
            }
            let w = self.planewidth[p].max(0) as usize;
            let h = self.planeheight[p].max(0) as usize;
            let ls = out.linesize[p].max(0) as usize;
            let data = out.plane_mut(p);
            for y in 0..h {
                let o = y * ls;
                if o + w > data.len() {
                    return Err(EINVAL);
                }
                for x in 0..w {
                    let mut v = data[o + x] as i32;
                    if v <= low {
                        v = 0;
                    } else if v > high {
                        v = max;
                    }
                    data[o + x] = v as u8;
                }
            }
        }
        Ok(out)
    }
}

impl StreamFilter for MaskfunFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ============================================================= removegrain

/// The upstream `pix_fmts` list of `vf_removegrain.c` (all 8-bit).
pub const REMOVEGRAIN_FORMATS8: &[&str] = &[
    "gray", "yuv420p", "yuv422p", "yuv444p", "yuva420p", "yuva422p", "yuva444p", "yuv440p",
    "yuv411p", "yuv410p", "yuvj411p", "yuvj420p", "yuvj422p", "yuvj440p", "yuvj444p", "gbrp",
    "gbrap",
];

/// `av_clip_uint16_c`.
fn av_clip_uint16(a: i32) -> i32 {
    if a & !0xFFFF != 0 {
        (a.wrapping_neg() >> 31) & 0xFFFF
    } else {
        a
    }
}

/// `av_clip_c`.
fn av_clip(c: i32, mi: i32, ma: i32) -> i32 {
    if c < mi {
        mi
    } else if c > ma {
        ma
    } else {
        c
    }
}

/// One removegrain mode: `f(c, a1..a8)` with `a1..a8` the 8 neighbours in
/// the C order (TL, T, TR, L, R, BL, B, BR).
fn rg_mode(mode: i32, c: i32, a: [i32; 8]) -> i32 {
    let [a1, a2, a3, a4, a5, a6, a7, a8] = a;
    let (ma, mi) = (
        [a1.max(a8), a2.max(a7), a3.max(a6), a4.max(a5)],
        [a1.min(a8), a2.min(a7), a3.min(a6), a4.min(a5)],
    );
    match mode {
        1 => {
            let mi1 = a.iter().copied().min().unwrap_or(c);
            let ma1 = a.iter().copied().max().unwrap_or(c);
            av_clip(c, mi1, ma1)
        }
        2..=4 => {
            let mut s = a;
            s.sort_unstable();
            match mode {
                2 => av_clip(c, s[1], s[6]),
                3 => av_clip(c, s[2], s[5]),
                _ => av_clip(c, s[3], s[4]),
            }
        }
        5 => {
            let cli = [
                av_clip(c, mi[0], ma[0]),
                av_clip(c, mi[1], ma[1]),
                av_clip(c, mi[2], ma[2]),
                av_clip(c, mi[3], ma[3]),
            ];
            let d = [
                (c - cli[0]).abs(),
                (c - cli[1]).abs(),
                (c - cli[2]).abs(),
                (c - cli[3]).abs(),
            ];
            let mind = d[0].min(d[1]).min(d[2]).min(d[3]);
            if mind == d[3] {
                cli[3]
            } else if mind == d[1] {
                cli[1]
            } else if mind == d[2] {
                cli[2]
            } else {
                cli[0]
            }
        }
        6 => {
            let d = [ma[0] - mi[0], ma[1] - mi[1], ma[2] - mi[2], ma[3] - mi[3]];
            let cli = [
                av_clip(c, mi[0], ma[0]),
                av_clip(c, mi[1], ma[1]),
                av_clip(c, mi[2], ma[2]),
                av_clip(c, mi[3], ma[3]),
            ];
            let cc = [
                av_clip_uint16(((c - cli[0]).abs() << 1) + d[0]),
                av_clip_uint16(((c - cli[1]).abs() << 1) + d[1]),
                av_clip_uint16(((c - cli[2]).abs() << 1) + d[2]),
                av_clip_uint16(((c - cli[3]).abs() << 1) + d[3]),
            ];
            let mind = cc[0].min(cc[1]).min(cc[2]).min(cc[3]);
            if mind == cc[3] {
                cli[3]
            } else if mind == cc[1] {
                cli[1]
            } else if mind == cc[2] {
                cli[2]
            } else {
                cli[0]
            }
        }
        7 => {
            let d = [ma[0] - mi[0], ma[1] - mi[1], ma[2] - mi[2], ma[3] - mi[3]];
            let cli = [
                av_clip(c, mi[0], ma[0]),
                av_clip(c, mi[1], ma[1]),
                av_clip(c, mi[2], ma[2]),
                av_clip(c, mi[3], ma[3]),
            ];
            let cc = [
                (c - cli[0]).abs() + d[0],
                (c - cli[1]).abs() + d[1],
                (c - cli[2]).abs() + d[2],
                (c - cli[3]).abs() + d[3],
            ];
            let mind = cc[0].min(cc[1]).min(cc[2]).min(cc[3]);
            if mind == cc[3] {
                cli[3]
            } else if mind == cc[1] {
                cli[1]
            } else if mind == cc[2] {
                cli[2]
            } else {
                cli[0]
            }
        }
        8 => {
            let d = [ma[0] - mi[0], ma[1] - mi[1], ma[2] - mi[2], ma[3] - mi[3]];
            let cli = [
                av_clip(c, mi[0], ma[0]),
                av_clip(c, mi[1], ma[1]),
                av_clip(c, mi[2], ma[2]),
                av_clip(c, mi[3], ma[3]),
            ];
            let cc = [
                av_clip_uint16((c - cli[0]).abs() + (d[0] << 1)),
                av_clip_uint16((c - cli[1]).abs() + (d[1] << 1)),
                av_clip_uint16((c - cli[2]).abs() + (d[2] << 1)),
                av_clip_uint16((c - cli[3]).abs() + (d[3] << 1)),
            ];
            let mind = cc[0].min(cc[1]).min(cc[2]).min(cc[3]);
            if mind == cc[3] {
                cli[3]
            } else if mind == cc[1] {
                cli[1]
            } else if mind == cc[2] {
                cli[2]
            } else {
                cli[0]
            }
        }
        9 => {
            let d = [ma[0] - mi[0], ma[1] - mi[1], ma[2] - mi[2], ma[3] - mi[3]];
            let mind = d[0].min(d[1]).min(d[2]).min(d[3]);
            if mind == d[3] {
                av_clip(c, mi[3], ma[3])
            } else if mind == d[1] {
                av_clip(c, mi[1], ma[1])
            } else if mind == d[2] {
                av_clip(c, mi[2], ma[2])
            } else {
                av_clip(c, mi[0], ma[0])
            }
        }
        10 => {
            let d = [
                (c - a1).abs(),
                (c - a2).abs(),
                (c - a3).abs(),
                (c - a4).abs(),
                (c - a5).abs(),
                (c - a6).abs(),
                (c - a7).abs(),
                (c - a8).abs(),
            ];
            let mind = d.iter().copied().min().unwrap_or(0);
            if mind == d[6] {
                a7
            } else if mind == d[7] {
                a8
            } else if mind == d[5] {
                a6
            } else if mind == d[1] {
                a2
            } else if mind == d[2] {
                a3
            } else if mind == d[0] {
                a1
            } else if mind == d[4] {
                a5
            } else {
                a4
            }
        }
        11 | 12 => (4 * c + 2 * (a2 + a4 + a5 + a7) + a1 + a3 + a6 + a8 + 8) >> 4,
        13 | 14 => {
            let d = [(a1 - a8).abs(), (a2 - a7).abs(), (a3 - a6).abs()];
            let mind = d[0].min(d[1]).min(d[2]);
            if mind == d[1] {
                (a2 + a7 + 1) >> 1
            } else if mind == d[2] {
                (a3 + a6 + 1) >> 1
            } else {
                (a1 + a8 + 1) >> 1
            }
        }
        15 | 16 => {
            let d = [(a1 - a8).abs(), (a2 - a7).abs(), (a3 - a6).abs()];
            let mind = d[0].min(d[1]).min(d[2]);
            let average = (2 * (a2 + a7) + a1 + a3 + a6 + a8 + 4) >> 3;
            if mind == d[1] {
                av_clip(average, a2.min(a7), a2.max(a7))
            } else if mind == d[2] {
                av_clip(average, a3.min(a6), a3.max(a6))
            } else {
                av_clip(average, a1.min(a8), a1.max(a8))
            }
        }
        17 => {
            let l = mi[0].max(mi[1]).max(mi[2]).max(mi[3]);
            let u = ma[0].min(ma[1]).min(ma[2]).min(ma[3]);
            av_clip(c, l.min(u), l.max(u))
        }
        18 => {
            let d = [
                (c - a1).abs().max((c - a8).abs()),
                (c - a2).abs().max((c - a7).abs()),
                (c - a3).abs().max((c - a6).abs()),
                (c - a4).abs().max((c - a5).abs()),
            ];
            let mind = d[0].min(d[1]).min(d[2]).min(d[3]);
            if mind == d[3] {
                av_clip(c, a4.min(a5), a4.max(a5))
            } else if mind == d[1] {
                av_clip(c, a2.min(a7), a2.max(a7))
            } else if mind == d[2] {
                av_clip(c, a3.min(a6), a3.max(a6))
            } else {
                av_clip(c, a1.min(a8), a1.max(a8))
            }
        }
        19 => (a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + 4) >> 3,
        20 => (a1 + a2 + a3 + a4 + c + a5 + a6 + a7 + a8 + 4) / 9,
        21 => {
            let l1l = (a1 + a8) >> 1;
            let l2l = (a2 + a7) >> 1;
            let l3l = (a3 + a6) >> 1;
            let l4l = (a4 + a5) >> 1;
            let l1h = (a1 + a8 + 1) >> 1;
            let l2h = (a2 + a7 + 1) >> 1;
            let l3h = (a3 + a6 + 1) >> 1;
            let l4h = (a4 + a5 + 1) >> 1;
            let mi1 = l1l.min(l2l).min(l3l).min(l4l);
            let ma1 = l1h.max(l2h).max(l3h).max(l4h);
            av_clip(c, mi1, ma1)
        }
        22 => {
            let l = [
                (a1 + a8 + 1) >> 1,
                (a2 + a7 + 1) >> 1,
                (a3 + a6 + 1) >> 1,
                (a4 + a5 + 1) >> 1,
            ];
            av_clip(c, l[0].min(l[1]).min(l[2]).min(l[3]), l[0].max(l[1]).max(l[2]).max(l[3]))
        }
        23 => {
            let ld = [ma[0] - mi[0], ma[1] - mi[1], ma[2] - mi[2], ma[3] - mi[3]];
            let u = [
                (c - ma[0]).min(ld[0]),
                (c - ma[1]).min(ld[1]),
                (c - ma[2]).min(ld[2]),
                (c - ma[3]).min(ld[3]),
            ];
            let u = u[0].max(u[1]).max(u[2]).max(u[3]).max(0);
            let d = [
                (mi[0] - c).min(ld[0]),
                (mi[1] - c).min(ld[1]),
                (mi[2] - c).min(ld[2]),
                (mi[3] - c).min(ld[3]),
            ];
            let d = d[0].max(d[1]).max(d[2]).max(d[3]).max(0);
            c - u + d
        }
        24 => {
            let ld = [ma[0] - mi[0], ma[1] - mi[1], ma[2] - mi[2], ma[3] - mi[3]];
            let tu = [c - ma[0], c - ma[1], c - ma[2], c - ma[3]];
            let u = [
                tu[0].min(ld[0] - tu[0]),
                tu[1].min(ld[1] - tu[1]),
                tu[2].min(ld[2] - tu[2]),
                tu[3].min(ld[3] - tu[3]),
            ];
            let u = u[0].max(u[1]).max(u[2]).max(u[3]).max(0);
            let td = [mi[0] - c, mi[1] - c, mi[2] - c, mi[3] - c];
            let d = [
                td[0].min(ld[0] - td[0]),
                td[1].min(ld[1] - td[1]),
                td[2].min(ld[2] - td[2]),
                td[3].min(ld[3] - td[3]),
            ];
            let d = d[0].max(d[1]).max(d[2]).max(d[3]).max(0);
            c - u + d
        }
        _ => c,
    }
}

/// `vf_removegrain.c` - remove grain with 24 spatial modes.
pub struct RemoveGrainFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// Per-plane modes `m0..m3` (0..24, default 0 = copy).
    pub mode: [i32; 4],
    nb_planes: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    skip_odd: bool,
    skip_even: bool,
    configured: bool,
}

impl RemoveGrainFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: [0; 4],
            nb_planes: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            skip_odd: false,
            skip_even: false,
            configured: false,
        });
        walk_opts(args, &["m0", "m1", "m2", "m3"], |k, v| {
            let idx = match k {
                "m0" => 0,
                "m1" => 1,
                "m2" => 2,
                "m3" => 3,
                _ => return Err(EINVAL),
            };
            s.mode[idx] = parse_int_opt(v, 0.0, 24.0)? as i32;
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_input`.
    pub fn configure_input(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, REMOVEGRAIN_FORMATS8) {
            return Err(EINVAL);
        }
        self.nb_planes = av_pix_fmt_count_planes(in_link.format).map_err(|_| EINVAL)? as usize;
        self.planeheight[1] = ceil_rshift(in_link.h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = in_link.h;
        self.planeheight[3] = in_link.h;
        self.planewidth[1] = ceil_rshift(in_link.w, desc.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = in_link.w;
        self.planewidth[3] = in_link.w;
        for i in 0..self.nb_planes {
            match self.mode[i] {
                13 | 15 => self.skip_odd = true,
                14 | 16 => self.skip_even = true,
                _ => {}
            }
        }
        self.configured = true;
        Ok(())
    }

    /// One plane of `filter_slice` (single job): interior rows get the
    /// 8-neighbour mode; the first and last row are copied verbatim.
    fn process_plane(&self, src: &[u8], dst: &mut [u8], sls: usize, dls: usize, p: usize) {
        let w = self.planewidth[p].max(0) as usize;
        let h = self.planeheight[p].max(0) as usize;
        if w == 0 || h == 0 {
            return;
        }
        // first row
        let n = w.min(src.len()).min(dst.len());
        dst[..n].copy_from_slice(&src[..n]);
        for y in 1..h.saturating_sub(1) {
            let so = y * sls;
            let do_ = y * dls;
            if so + w > src.len() || do_ + w > dst.len() {
                break;
            }
            if (self.skip_even && y & 1 == 0) || (self.skip_odd && y & 1 == 1) {
                dst[do_..do_ + w].copy_from_slice(&src[so..so + w]);
                continue;
            }
            dst[do_] = src[so];
            if w >= 3 {
                for x in 1..w - 1 {
                    let a = [
                        i32::from(src[so + x - sls - 1]),
                        i32::from(src[so + x - sls]),
                        i32::from(src[so + x - sls + 1]),
                        i32::from(src[so + x - 1]),
                        i32::from(src[so + x + 1]),
                        i32::from(src[so + x + sls - 1]),
                        i32::from(src[so + x + sls]),
                        i32::from(src[so + x + sls + 1]),
                    ];
                    dst[do_ + x] = rg_mode(self.mode[p], i32::from(src[so + x]), a) as u8;
                }
                dst[do_ + w - 1] = src[so + w - 1];
            } else if w == 2 {
                // C writes dst[0] = src[0] then dst[1] = src[1] (after the
                // single-byte advance); w == 1 would write one byte past the
                // row in C - clamped here.
                dst[do_ + 1] = src[so + 1];
            }
        }
        // last row
        if h > 1 {
            let so = (h - 1) * sls;
            let do_ = (h - 1) * dls;
            let n = w
                .min(src.len().saturating_sub(so))
                .min(dst.len().saturating_sub(do_));
            dst[do_..do_ + n].copy_from_slice(&src[so..so + n]);
        }
    }
}

impl FilterInstance for RemoveGrainFilter {
    fn name(&self) -> &str {
        "removegrain"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure_input(in_link)
    }

    /// `filter_frame`.
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(frame.format, frame.width, frame.height)?;
        av_frame_copy_props(&mut out, &frame);
        for i in 0..self.nb_planes {
            let sls = frame.linesize[i].max(0) as usize;
            let dls = out.linesize[i].max(0) as usize;
            if self.mode[i] == 0 {
                copy_plane(
                    out.plane_mut(i),
                    dls,
                    frame.plane(i),
                    sls,
                    self.planewidth[i].max(0) as usize,
                    self.planeheight[i].max(0) as usize,
                );
                continue;
            }
            let src = frame.plane(i).to_vec();
            self.process_plane(&src, out.plane_mut(i), sls, dls, i);
        }
        Ok(out)
    }
}

impl StreamFilter for RemoveGrainFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}
