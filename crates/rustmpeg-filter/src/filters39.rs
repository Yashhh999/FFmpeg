//! Filter batch 39: hsvkey/hsvhold, vaguedenoiser, deshake and ciescope
//! (wave-97).
//!
//! Clean-room ports of `libavfilter/vf_hsvkey.c` (which also defines
//! `hsvhold`), `libavfilter/vf_vaguedenoiser.c`, `libavfilter/vf_deshake.c`
//! (with `libavfilter/transform.c`) and `libavfilter/vf_ciescope.c` against
//! FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all four upstream files are
//! PENDING and no libavfilter entry is IN_PROGRESS. The system ffmpeg 9.1
//! on PATH exposes all five filters (`hsvkey`, `hsvhold`, `vaguedenoiser`,
//! `deshake`, `ciescope`). None needs a GPU, an external library, a neural
//! network backend or a second video input, and all are deterministic
//! scalar C once `-cpuflags 0` disables SIMD.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `hsvkey` / `hsvhold`:
//!   - `hue` (float, default 0, range -360..360).
//!   - `sat` (float, default 0, range -1..1).
//!   - `val` (float, default 0, range -1..1).
//!   - `similarity` (float, default 0.01, range 0.00001..1).
//!   - `blend` (float, default 0, range 0..1).
//!   - Positional: `hue sat val similarity blend`.
//! * `vaguedenoiser`:
//!   - `threshold` (float, default 2, range 0..DBL_MAX).
//!   - `method` (int, default `garrote` = 2, range 0..2, unit `method`):
//!     `hard` = 0, `soft` = 1, `garrote` = 2.
//!   - `nsteps` (int, default 6, range 1..32).
//!   - `percent` (float, default 85, range 0..100).
//!   - `planes` (int, default 15, range 0..15).
//!   - `type` (int, default `universal` = 0, range 0..1, unit `type`):
//!     `universal` = 0, `bayes` = 1.
//!   - Positional: `threshold method nsteps percent planes type`.
//! * `deshake`:
//!   - `x`, `y`, `w`, `h` (int, default -1, range -1..INT_MAX): search box.
//!   - `rx`, `ry` (int, default 16, range 0..64): search radius.
//!   - `edge` (int, default `mirror` = 3, range 0..3, unit `edge`):
//!     `blank` = 0, `original` = 1, `clamp` = 2, `mirror` = 3.
//!   - `blocksize` (int, default 8, range 4..128).
//!   - `contrast` (int, default 125, range 1..255).
//!   - `search` (int, default `exhaustive` = 0, range 0..1, unit `smode`):
//!     `exhaustive` = 0, `less` = 1.
//!   - `filename` (string, default NULL): motion search log file.
//!   - `opencl` (bool, default 0, range 0..1): ignored.
//!   - Positional: `x y w h rx ry edge blocksize contrast search filename
//!     opencl`.
//! * `ciescope`:
//!   - `system` (int, default `rec709` = 7, range 0..9, unit `system`):
//!     `ntsc`/`470m` = 0, `ebu`/`470bg` = 1, `smpte` = 2, `240m` = 3,
//!     `apple` = 4, `widergb` = 5, `cie1931` = 6, `hdtv`/`rec709` = 7,
//!     `uhdtv`/`rec2020` = 8, `dcip3` = 9.
//!   - `cie` (int, default `xyy` = 0, range 0..2, unit `cie`):
//!     `xyy` = 0, `ucs` = 1, `luv` = 2.
//!   - `gamuts` (flags, default 0, range 0..0xFFF): one bit per color
//!     system name above.
//!   - `size`/`s` (int, default 512, range 256..8192).
//!   - `intensity`/`i` (float, default 0.001, range 0..1).
//!   - `contrast` (float, default 0.75, range 0..1).
//!   - `corrgamma` (bool, default 1).
//!   - `showwhite` (bool, default 0).
//!   - `gamma` (double, default 2.6, range 0.1..6).
//!   - `fill` (bool, default 1).
//!   - Positional: `system cie gamuts size intensity contrast corrgamma
//!     showwhite gamma fill`.
//!
//! # Pixel formats
//!
//! * `hsvkey`: the 8-bit members of `key_pixel_fmts[]`: `yuva420p`,
//!   `yuva422p`, `yuva444p` (the 9/10/12/16-bit members are rejected at
//!   configure time).
//! * `hsvhold`: the 8-bit members of `hold_pixel_fmts[]`: `yuv420p`,
//!   `yuv422p`, `yuv444p`, `yuva420p`, `yuva422p`, `yuva444p`.
//! * `vaguedenoiser`: the 8-bit members of its `pix_fmts[]` list:
//!   `gray`, `yuv410p`, `yuv411p`, `yuv420p`, `yuv422p`, `yuv440p`,
//!   `yuv444p`, `yuvj420p`, `yuvj422p`, `yuvj440p`, `yuvj444p`,
//!   `yuvj411p`, `gbrp`, `yuva420p`, `yuva422p`, `yuva444p`, `gbrap`.
//! * `deshake`: `yuv420p yuv422p yuv444p yuv410p yuv411p yuv440p yuvj420p
//!   yuvj422p yuvj444p yuvj440p`.
//! * `ciescope`: input `rgb24 rgba rgb48 rgba64 xyz12`; output `rgba64`.
//!
//! # Port notes / limits
//!
//! * Only 8-bit paths are implemented for `hsvkey`/`hsvhold`,
//!   `vaguedenoiser` and `deshake`; higher-depth formats are rejected at
//!   configure time. `ciescope` implements the full upstream list (the
//!   `rgb24`/`rgba` paths are the 8-bit ones) and reads 16-bit samples in
//!   native endianness, so its format list names the native-endian aliases
//!   (`rgb48le`, `rgba64le`, `xyz12le` on this little-endian host).
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting): all per-slice loops run sequentially in the C order.
//! * Frames are owned by value in this crate, so the C's
//!   `av_frame_is_writable()` branch always takes the in-place path. That
//!   path produces the same pixels as the "allocate a new frame" path.
//! * `deshake` uses the scalar 16x16 SAD (`av_pixelutils_get_sad_fn(4, 4,
//!   ...)`; the aligned and unaligned variants are numerically identical)
//!   and the C `transform.c` bilinear path. `filename` is accepted, but the
//!   motion log is collected in [`DeshakeFilter::motion_log`] instead of
//!   being written to a file (the lines use the same `%f` formatting).
//! * `vaguedenoiser` clamps the derived step count at zero: on inputs
//!   smaller than 2x2 the C computes a negative `nsteps` and its
//!   `while (nsteps--)` loops never terminate; the port treats a
//!   non-positive step count as zero steps.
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
    clippy::redundant_clone,
    clippy::large_stack_arrays
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::{AVFrame, PixDesc, av_pix_fmt_desc_get};

const EINVAL: i32 = -22;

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

/// `AV_OPT_TYPE_FLOAT` value parsing: range-checked as double, stored f32.
fn parse_float_opt(s: &str, min: f64, max: f64) -> Result<f32, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v as f32)
}

/// `AV_OPT_TYPE_BOOL` value parsing (a plain int in 0..1).
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    Ok(parse_int_opt(s, 0.0, 1.0)? != 0)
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

/// Number of distinct data planes (`av_pix_fmt_count_planes` for
/// non-paletted formats).
#[allow(dead_code)]
fn plane_count(d: &PixDesc) -> usize {
    let mut n = 1usize;
    for c in 0..d.nb_components.max(0) as usize {
        n = n.max(d.comp[c].plane as usize + 1);
    }
    n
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

/// `av_clipf`.
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    if a > amax {
        amax
    } else if a < amin {
        amin
    } else {
        a
    }
}

// ================================================================ hsvkey
//
// Port of `vf_hsvkey.c`, which defines both `hsvkey` and `hsvhold`.

/// 8-bit members of `key_pixel_fmts[]`.
pub const HSVKEY_FORMATS8: &[&str] = &["yuva420p", "yuva422p", "yuva444p"];

/// 8-bit members of `hold_pixel_fmts[]`.
pub const HSVHOLD_FORMATS8: &[&str] = &[
    "yuv420p", "yuv422p", "yuv444p", "yuva420p", "yuva422p", "yuva444p",
];

/// `FFSIGN`.
fn ff_sign(x: f32) -> i32 {
    if x > 0.0 {
        1
    } else if x < 0.0 {
        -1
    } else {
        0
    }
}

/// `do_hsvkey_pixel()`.
fn do_hsvkey_pixel(
    similarity: f32,
    scale: f32,
    blend: f32,
    imax: i32,
    half: f32,
    y: i32,
    u: i32,
    v: i32,
    mut hue_key: f32,
    mut sat_key: f32,
    mut val_key: f32,
) -> i32 {
    let uf = u as f32 - half;
    let vf = v as f32 - half;
    let hue = if hue_key < 0.0 {
        -hue_key
    } else {
        (uf.atan2(vf) as f64 + std::f64::consts::PI) as f32
    };
    let sat = if sat_key < 0.0 {
        -sat_key
    } else {
        ((uf * uf + vf * vf) / (half * half * 2.0)).sqrt()
    };
    let val = if val_key < 0.0 {
        -val_key
    } else {
        scale * y as f32
    };

    hue_key = hue_key.abs();
    sat_key = sat_key.abs();
    val_key = val_key.abs();

    let sqr = |x: f32| x * x;
    let diff = (sqr(sat) * sqr(val) + sqr(sat_key) * sqr(val_key)
        - 2.0 * sat * val * sat_key * val_key * (hue_key - hue).cos()
        + sqr(val - val_key))
    .max(0.0)
    .sqrt();

    if diff < similarity {
        0
    } else if blend > f32::MIN_POSITIVE {
        (av_clipf((diff - similarity) / blend, 0.0, 1.0) * imax as f32) as i32
    } else {
        imax
    }
}

/// Which filter of `vf_hsvkey.c` this instance is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HsvKind {
    Key,
    Hold,
}

/// `vf_hsvkey.c` (8-bit).
pub struct HsvKeyFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `hue` option (-360..360, default 0).
    pub hue_opt: f32,
    /// `sat` option (-1..1, default 0).
    pub sat: f32,
    /// `val` option (-1..1, default 0).
    pub val: f32,
    /// `similarity` option (0.00001..1, default 0.01).
    pub similarity: f32,
    /// `blend` option (0..1, default 0).
    pub blend: f32,
    /// Which filter (`hsvkey` or `hsvhold`).
    pub kind: HsvKind,

    hue: f32,
    scale: f32,
    half: f32,
    max: i32,
    depth: i32,
    hsub_log2: i32,
    vsub_log2: i32,
    format: i32,
    configured: bool,
}

impl HsvKeyFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_kind(args, HsvKind::Key)
    }

    pub fn parse_hold(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_kind(args, HsvKind::Hold)
    }

    fn parse_kind(args: &str, kind: HsvKind) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            hue_opt: 0.0,
            sat: 0.0,
            val: 0.0,
            similarity: 0.01,
            blend: 0.0,
            kind,
            hue: 0.0,
            scale: 0.0,
            half: 0.0,
            max: 0,
            depth: 0,
            hsub_log2: 0,
            vsub_log2: 0,
            format: -1,
            configured: false,
        });
        walk_opts(args, &["hue", "sat", "val", "similarity", "blend"], |key, val| {
            match key {
                "hue" => {
                    s.hue_opt = parse_float_opt(val, -360.0, 360.0)?;
                }
                "sat" => s.sat = parse_float_opt(val, -1.0, 1.0)?,
                "val" => s.val = parse_float_opt(val, -1.0, 1.0)?,
                "similarity" => s.similarity = parse_float_opt(val, 0.00001, 1.0)?,
                "blend" => s.blend = parse_float_opt(val, 0.0, 1.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// Supported 8-bit formats of this kind.
    #[must_use]
    pub fn formats8(&self) -> &'static [&'static str] {
        match self.kind {
            HsvKind::Key => HSVKEY_FORMATS8,
            HsvKind::Hold => HSVHOLD_FORMATS8,
        }
    }

    /// `config_input()` + `config_output()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, self.formats8()) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;
        self.hsub_log2 = desc.log2_chroma_w;
        self.vsub_log2 = desc.log2_chroma_h;
        self.depth = desc.comp[0].depth;
        self.max = (1 << self.depth) - 1;
        self.half = 0.5 * self.max as f32;
        self.scale = 1.0 / self.max as f32;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `do_hsvkey_slice()` / `do_hsvhold_slice()` for one whole frame.
    fn process(&mut self, frame: &mut AVFrame) {
        let hsub = self.hsub_log2;
        let vsub = self.vsub_log2;
        let hue = self.hue;
        let sat = self.sat;
        let val = self.val;
        let width = frame.width;
        let height = frame.height;
        let ls0 = frame.linesize[0];
        let ls1 = frame.linesize[1];
        let ls2 = frame.linesize[2];
        let ls3 = frame.linesize[3];

        match self.kind {
            HsvKind::Key => {
                for y in 0..height {
                    for x in 0..width {
                        let yy = i32::from(
                            frame.plane(0)[(ls0 * y + x) as usize],
                        );
                        let u = i32::from(
                            frame.plane(1)[(ls1 * (y >> vsub) + (x >> hsub)) as usize],
                        );
                        let v = i32::from(
                            frame.plane(2)[(ls2 * (y >> vsub) + (x >> hsub)) as usize],
                        );
                        let t = do_hsvkey_pixel(
                            self.similarity,
                            self.scale,
                            self.blend,
                            self.max,
                            self.half,
                            yy,
                            u,
                            v,
                            hue,
                            sat,
                            val,
                        );
                        frame.plane_mut(3)[(ls3 * y + x) as usize] = t as u8;
                    }
                }
            }
            HsvKind::Hold => {
                let cw = width >> hsub;
                let ch = height >> vsub;
                for y in 0..ch {
                    for x in 0..cw {
                        let yy = i32::from(
                            frame.plane(0)[(ls0 * (y << vsub) + (x << hsub)) as usize],
                        );
                        let u = i32::from(frame.plane(1)[(ls1 * y + x) as usize]);
                        let v = i32::from(frame.plane(2)[(ls2 * y + x) as usize]);
                        let t = do_hsvkey_pixel(
                            self.similarity,
                            self.scale,
                            self.blend,
                            self.max,
                            self.half,
                            yy,
                            u,
                            v,
                            hue,
                            sat,
                            val,
                        );
                        if t > 0 {
                            let f = 1.0 - t as f32 * self.scale;
                            let nu = (128.0 + (u - 128) as f32 * f) as u8;
                            let nv = (128.0 + (v - 128) as f32 * f) as u8;
                            frame.plane_mut(1)[(ls1 * y + x) as usize] = nu;
                            frame.plane_mut(2)[(ls2 * y + x) as usize] = nv;
                        }
                    }
                }
            }
        }
    }
}

impl FilterInstance for HsvKeyFilter {
    fn name(&self) -> &str {
        match self.kind {
            HsvKind::Key => "hsvkey",
            HsvKind::Hold => "hsvhold",
        }
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        let mut v = Vec::new();
        for name in self.formats8() {
            if let Some(id) = rustmpeg_util::pixfmt::av_pix_fmt_from_name(name) {
                v.push(id);
            }
        }
        v
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        // filter_frame(): recompute the hue key once per frame.
        // FFSIGN(hue_opt) * M_PI * fmodf(526 - |hue_opt|, 360) / 180, stored f32.
        let hue = (f64::from(ff_sign(self.hue_opt))
            * std::f64::consts::PI
            * f64::from((526.0f32 - self.hue_opt.abs()) % 360.0)
            / 180.0) as f32;
        self.hue = hue;
        self.process(&mut frame);
        Ok(frame)
    }
}

// ========================================================== vaguedenoiser
//
// Port of `vf_vaguedenoiser.c` (8-bit paths). The wavelet transform is the
// 9/7 biorthogonal pair with the upstream coefficients, applied on
// symmetrically extended rows/columns exactly as in the C.

/// 8-bit members of `pix_fmts[]`.
pub const VAGUEDENOISER_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "gbrp", "yuva420p", "yuva422p", "yuva444p",
    "gbrap",
];

const NPAD: usize = 10;

const ANALYSIS_LOW: [f32; 9] = [
    0.037828455506995, -0.023849465019380, -0.110624404418423, 0.377402855612654,
    0.852698679009403, 0.377402855612654, -0.110624404418423, -0.023849465019380,
    0.037828455506995,
];

const ANALYSIS_HIGH: [f32; 7] = [
    -0.064538882628938, 0.040689417609558, 0.418092273222212, -0.788485616405664,
    0.418092273222212, 0.040689417609558, -0.064538882628938,
];

const SYNTHESIS_LOW: [f32; 7] = [
    -0.064538882628938, -0.040689417609558, 0.418092273222212, 0.788485616405664,
    0.418092273222212, -0.040689417609558, -0.064538882628938,
];

const SYNTHESIS_HIGH: [f32; 9] = [
    -0.037828455506995, -0.023849465019380, 0.110624404418423, 0.377402855612654,
    -0.852698679009403, 0.377402855612654, 0.110624404418423, -0.023849465019380,
    -0.037828455506995,
];

/// Symmetric extension of a wavelet row/column.
fn symmetric_extension(output: &mut [f32], size: usize, left_ext: i32, right_ext: i32) {
    let mut first = NPAD as i32;
    let mut last = (NPAD - 1 + size) as i32;
    let original_last = last;

    if left_ext == 2 {
        first -= 1;
        output[first as usize] = output[NPAD];
    }
    if right_ext == 2 {
        last += 1;
        output[last as usize] = output[original_last as usize];
    }

    // extend left end
    let nextend = first;
    for i in 0..nextend {
        first -= 1;
        output[first as usize] = output[NPAD + 1 + i as usize];
    }

    let idx = (NPAD + NPAD - 1 + size) as i32;

    // extend right end
    let nextend = idx - last;
    for i in 0..nextend {
        last += 1;
        output[last as usize] = output[(original_last - 1 - i) as usize];
    }
}

/// `transform_step()`: one analysis step.
fn wavelet_transform_step(input: &mut [f32], output: &mut [f32], size: usize, low_size: usize) {
    symmetric_extension(input, size, 1, 1);

    for i in NPAD..NPAD + low_size {
        let a = input[2 * i - 14] * ANALYSIS_LOW[0];
        let b = input[2 * i - 13] * ANALYSIS_LOW[1];
        let c = input[2 * i - 12] * ANALYSIS_LOW[2];
        let d = input[2 * i - 11] * ANALYSIS_LOW[3];
        let e = input[2 * i - 10] * ANALYSIS_LOW[4];
        let f = input[2 * i - 9] * ANALYSIS_LOW[3];
        let g = input[2 * i - 8] * ANALYSIS_LOW[2];
        let h = input[2 * i - 7] * ANALYSIS_LOW[1];
        let k = input[2 * i - 6] * ANALYSIS_LOW[0];

        output[i] = a + b + c + d + e + f + g + h + k;
    }

    for i in NPAD..NPAD + low_size {
        let a = input[2 * i - 12] * ANALYSIS_HIGH[0];
        let b = input[2 * i - 11] * ANALYSIS_HIGH[1];
        let c = input[2 * i - 10] * ANALYSIS_HIGH[2];
        let d = input[2 * i - 9] * ANALYSIS_HIGH[3];
        let e = input[2 * i - 8] * ANALYSIS_HIGH[2];
        let f = input[2 * i - 7] * ANALYSIS_HIGH[1];
        let g = input[2 * i - 6] * ANALYSIS_HIGH[0];

        output[i + low_size] = a + b + c + d + e + f + g;
    }
}

/// `invert_step()`: one synthesis step.
fn wavelet_invert_step(input: &[f32], output: &mut [f32], temp: &mut [f32], size: usize) {
    let low_size = (size + 1) >> 1;
    let high_size = size >> 1;
    let left_ext = 1;

    temp[NPAD..NPAD + low_size].copy_from_slice(&input[NPAD..NPAD + low_size]);

    let mut right_ext = if size % 2 == 0 { 2 } else { 1 };
    symmetric_extension(temp, low_size, left_ext, right_ext);

    for v in output[..NPAD + NPAD + size].iter_mut() {
        *v = 0.0;
    }
    let findex = (size + 2) >> 1;

    for i in 9..findex + 11 {
        let a = temp[i] * SYNTHESIS_LOW[0];
        let b = temp[i] * SYNTHESIS_LOW[1];
        let c = temp[i] * SYNTHESIS_LOW[2];
        let d = temp[i] * SYNTHESIS_LOW[3];

        output[2 * i - 13] += a;
        output[2 * i - 12] += b;
        output[2 * i - 11] += c;
        output[2 * i - 10] += d;
        output[2 * i - 9] += c;
        output[2 * i - 8] += b;
        output[2 * i - 7] += a;
    }

    temp[NPAD..NPAD + high_size]
        .copy_from_slice(&input[NPAD + low_size..NPAD + low_size + high_size]);

    right_ext = if size % 2 == 0 { 1 } else { 2 };
    symmetric_extension(temp, high_size, 2, right_ext);

    for i in 8..findex + 11 {
        let a = temp[i] * SYNTHESIS_HIGH[0];
        let b = temp[i] * SYNTHESIS_HIGH[1];
        let c = temp[i] * SYNTHESIS_HIGH[2];
        let d = temp[i] * SYNTHESIS_HIGH[3];
        let e = temp[i] * SYNTHESIS_HIGH[4];

        output[2 * i - 13] += a;
        output[2 * i - 12] += b;
        output[2 * i - 11] += c;
        output[2 * i - 10] += d;
        output[2 * i - 9] += e;
        output[2 * i - 8] += d;
        output[2 * i - 7] += c;
        output[2 * i - 6] += b;
        output[2 * i - 5] += a;
    }
}

fn hard_thresholding(block: &mut [f32], width: usize, height: usize, stride: usize,
                     threshold: f32, percent: f32) {
    let frac = 1.0 - percent * 0.01;
    for y in 0..height {
        for x in 0..width {
            if block[y * stride + x].abs() <= threshold {
                block[y * stride + x] *= frac;
            }
        }
    }
}

fn soft_thresholding(block: &mut [f32], width: usize, height: usize, stride: usize,
                     threshold: f32, percent: f32) {
    let frac = 1.0 - percent * 0.01;
    let shift = threshold * 0.01 * percent;
    for y in 0..height {
        for x in 0..width {
            let idx = y * stride + x;
            let temp = block[idx].abs();
            if temp <= threshold {
                block[idx] *= frac;
            } else {
                let sign = if block[idx] < 0.0 {
                    -1.0
                } else if block[idx] > 0.0 {
                    1.0
                } else {
                    0.0
                };
                block[idx] = sign * (temp - shift);
            }
        }
    }
}

fn qian_thresholding(block: &mut [f32], width: usize, height: usize, stride: usize,
                     threshold: f32, percent: f32) {
    let percent01 = percent * 0.01;
    let tr2 = threshold * threshold * percent01;
    let frac = 1.0 - percent01;
    for y in 0..height {
        for x in 0..width {
            let idx = y * stride + x;
            let temp = block[idx].abs();
            if temp <= threshold {
                block[idx] *= frac;
            } else {
                let tp2 = temp * temp;
                block[idx] *= (tp2 - tr2) / tp2;
            }
        }
    }
}

fn bayes_threshold(block: &[f32], width: usize, height: usize, stride: usize,
                   threshold: f32) -> f32 {
    let mut mean = 0.0f32;
    for y in 0..height {
        for x in 0..width {
            mean += block[y * stride + x] * block[y * stride + x];
        }
    }
    mean /= (width * height) as f32;
    threshold * threshold / (mean - threshold).sqrt().max(f32::EPSILON)
}

fn apply_thresholding(method: VagueMethod, percent: f32, block: &mut [f32], width: usize,
                      height: usize, stride: usize, threshold: f32) {
    match method {
        VagueMethod::Hard => hard_thresholding(block, width, height, stride, threshold, percent),
        VagueMethod::Soft => soft_thresholding(block, width, height, stride, threshold, percent),
        VagueMethod::Garrote => qian_thresholding(block, width, height, stride, threshold, percent),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VagueMethod {
    Hard,
    Soft,
    Garrote,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VagueType {
    Universal,
    Bayes,
}

/// `vf_vaguedenoiser.c` (8-bit).
pub struct VagueDenoiserFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `threshold` (0..DBL_MAX, default 2).
    pub threshold: f32,
    /// `method` (0..2, default garrote).
    pub method: VagueMethod,
    /// `nsteps` (1..32, default 6).
    pub nsteps_opt: i32,
    /// `percent` (0..100, default 85).
    pub percent: f32,
    /// `planes` (0..15, default 15).
    pub planes: i32,
    /// `type` (0..1, default universal).
    pub type_: VagueType,

    depth: i32,
    bpc: i32,
    peak: i32,
    nb_planes: usize,
    planeheight: [i32; 4],
    planewidth: [i32; 4],
    block: Vec<f32>,
    buf_in: Vec<f32>,
    buf_out: Vec<f32>,
    tmp: Vec<f32>,
    hlowsize: [[i32; 32]; 4],
    hhighsize: [[i32; 32]; 4],
    vlowsize: [[i32; 32]; 4],
    vhighsize: [[i32; 32]; 4],
    nsteps: i32,
    format: i32,
    configured: bool,
}

impl VagueDenoiserFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            threshold: 2.0,
            method: VagueMethod::Garrote,
            nsteps_opt: 6,
            percent: 85.0,
            planes: 15,
            type_: VagueType::Universal,
            depth: 0,
            bpc: 0,
            peak: 0,
            nb_planes: 0,
            planeheight: [0; 4],
            planewidth: [0; 4],
            block: Vec::new(),
            buf_in: Vec::new(),
            buf_out: Vec::new(),
            tmp: Vec::new(),
            hlowsize: [[0; 32]; 4],
            hhighsize: [[0; 32]; 4],
            vlowsize: [[0; 32]; 4],
            vhighsize: [[0; 32]; 4],
            nsteps: 0,
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &["threshold", "method", "nsteps", "percent", "planes", "type"],
            |key, val| {
                match key {
                    "threshold" => {
                        s.threshold = parse_float_opt(val, 0.0, f64::MAX)?;
                    }
                    "method" => {
                        let v = parse_int_named(
                            val,
                            &[("hard", 0), ("soft", 1), ("garrote", 2)],
                            0.0,
                            2.0,
                        )?;
                        s.method = match v {
                            0 => VagueMethod::Hard,
                            1 => VagueMethod::Soft,
                            _ => VagueMethod::Garrote,
                        };
                    }
                    "nsteps" => s.nsteps_opt = parse_int_opt(val, 1.0, 32.0)? as i32,
                    "percent" => s.percent = parse_float_opt(val, 0.0, 100.0)?,
                    "planes" => s.planes = parse_int_opt(val, 0.0, 15.0)? as i32,
                    "type" => {
                        let v = parse_int_named(
                            val,
                            &[("universal", 0), ("bayes", 1)],
                            0.0,
                            1.0,
                        )?;
                        s.type_ = if v == 0 {
                            VagueType::Universal
                        } else {
                            VagueType::Bayes
                        };
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `config_input()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, VAGUEDENOISER_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;

        self.depth = desc.comp[0].depth;
        self.bpc = (self.depth + 7) / 8;
        self.nb_planes = desc.nb_components.max(0) as usize;

        self.planeheight[1] = (link.h + (1 << desc.log2_chroma_h) - 1) >> desc.log2_chroma_h;
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planewidth[1] = (link.w + (1 << desc.log2_chroma_w) - 1) >> desc.log2_chroma_w;
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;

        let wh = (link.w * link.h).max(0) as usize;
        let maxwh = link.w.max(link.h).max(0) as usize;
        self.block = vec![0.0; wh];
        self.buf_in = vec![0.0; 32 + maxwh];
        self.buf_out = vec![0.0; 32 + maxwh];
        self.tmp = vec![0.0; 32 + maxwh];

        self.threshold *= (1 << (self.depth - 8)) as f32;
        self.peak = (1 << self.depth) - 1;

        let nsteps_width = if (self.planes & 2 != 0 || self.planes & 4 != 0) && self.nb_planes > 1 {
            self.planewidth[1]
        } else {
            self.planewidth[0]
        };
        let nsteps_height = if (self.planes & 2 != 0 || self.planes & 4 != 0) && self.nb_planes > 1 {
            self.planeheight[1]
        } else {
            self.planeheight[0]
        };

        let mut nsteps_max = 1i32;
        while nsteps_max < 15 {
            if (2.0f64.powi(nsteps_max)) >= f64::from(nsteps_width)
                || (2.0f64.powi(nsteps_max)) >= f64::from(nsteps_height)
            {
                break;
            }
            nsteps_max += 1;
        }

        self.nsteps = self.nsteps_opt.min(nsteps_max - 2);

        for p in 0..4 {
            self.hlowsize[p][0] = (self.planewidth[p] + 1) >> 1;
            self.hhighsize[p][0] = self.planewidth[p] >> 1;
            self.vlowsize[p][0] = (self.planeheight[p] + 1) >> 1;
            self.vhighsize[p][0] = self.planeheight[p] >> 1;

            for i in 1..self.nsteps.max(0) as usize {
                self.hlowsize[p][i] = (self.hlowsize[p][i - 1] + 1) >> 1;
                self.hhighsize[p][i] = self.hlowsize[p][i - 1] >> 1;
                self.vlowsize[p][i] = (self.vlowsize[p][i - 1] + 1) >> 1;
                self.vhighsize[p][i] = self.vlowsize[p][i - 1] >> 1;
            }
        }
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `filter()` for one frame (in-place, like the C writable path).
    fn process(&mut self, frame: &mut AVFrame) {
        for p in 0..self.nb_planes {
            let height = self.planeheight[p].max(0) as usize;
            let width = self.planewidth[p].max(0) as usize;
            let ls = frame.linesize[p].max(0) as usize;

            if (1 << p) & self.planes == 0 {
                // av_image_copy_plane over the same plane: no-op in place.
                continue;
            }

            // 8-bit input -> float block
            {
                let src = frame.plane(p);
                for y in 0..height {
                    for x in 0..width {
                        self.block[y * width + x] = f32::from(src[y * ls + x]);
                    }
                }
            }

            let mut h_low_size0 = width as i32;
            let mut v_low_size0 = height as i32;
            let mut nsteps_transform = self.nsteps;
            let mut nsteps_invert = self.nsteps;

            while nsteps_transform > 0 {
                nsteps_transform -= 1;
                let mut low_size = ((h_low_size0 + 1) >> 1) as usize;
                for j in 0..v_low_size0.max(0) as usize {
                    let row = j * width;
                    self.buf_in[NPAD..NPAD + h_low_size0 as usize]
                        .copy_from_slice(&self.block[row..row + h_low_size0 as usize]);
                    wavelet_transform_step(
                        &mut self.buf_in,
                        &mut self.buf_out,
                        h_low_size0 as usize,
                        low_size,
                    );
                    self.block[row..row + h_low_size0 as usize]
                        .copy_from_slice(&self.buf_out[NPAD..NPAD + h_low_size0 as usize]);
                }

                low_size = ((v_low_size0 + 1) >> 1) as usize;
                for j in 0..h_low_size0.max(0) as usize {
                    for i in 0..v_low_size0.max(0) as usize {
                        self.buf_in[NPAD + i] = self.block[i * width + j];
                    }
                    wavelet_transform_step(
                        &mut self.buf_in,
                        &mut self.buf_out,
                        v_low_size0 as usize,
                        low_size,
                    );
                    for i in 0..v_low_size0.max(0) as usize {
                        self.block[i * width + j] = self.buf_out[NPAD + i];
                    }
                }

                h_low_size0 = (h_low_size0 + 1) >> 1;
                v_low_size0 = (v_low_size0 + 1) >> 1;
            }

            match self.type_ {
                VagueType::Universal => {
                    let method = self.method;
                    let percent = self.percent;
                    let threshold = self.threshold;
                    apply_thresholding(method, percent, &mut self.block, width, height, width,
                                       threshold);
                }
                VagueType::Bayes => {
                    for n in 0..self.nsteps.max(0) as usize {
                        let method = self.method;
                        let percent = self.percent;
                        let opt_threshold = self.threshold;
                        let hlow = self.hlowsize[p][n].max(0) as usize;
                        let hhigh = self.hhighsize[p][n].max(0) as usize;
                        let vlow = self.vlowsize[p][n].max(0) as usize;
                        let vhigh = self.vhighsize[p][n].max(0) as usize;
                        if n == self.nsteps.max(0) as usize - 1 {
                            let threshold =
                                bayes_threshold(&self.block, hlow, vlow, width, opt_threshold);
                            apply_thresholding(method, percent, &mut self.block, hlow, vlow, width,
                                               threshold);
                        }
                        let mut block_off = hlow;
                        let threshold =
                            bayes_threshold(&self.block[block_off..], hhigh, vlow, width,
                                            opt_threshold);
                        apply_thresholding(method, percent, &mut self.block[block_off..], hhigh,
                                           vlow, width, threshold);
                        block_off = vlow * width;
                        let threshold =
                            bayes_threshold(&self.block[block_off..], hlow, vhigh, width,
                                            opt_threshold);
                        apply_thresholding(method, percent, &mut self.block[block_off..], hlow,
                                           vhigh, width, threshold);
                        block_off = hlow + vlow * width;
                        let threshold =
                            bayes_threshold(&self.block[block_off..], hhigh, vhigh, width,
                                            opt_threshold);
                        apply_thresholding(method, percent, &mut self.block[block_off..], hhigh,
                                           vhigh, width, threshold);
                    }
                }
            }

            while nsteps_invert > 0 {
                nsteps_invert -= 1;
                let n = nsteps_invert.max(0) as usize;
                let idx = (self.vlowsize[p][n] + self.vhighsize[p][n]).max(0) as usize;
                let idx2 = (self.hlowsize[p][n] + self.hhighsize[p][n]).max(0) as usize;
                let mut idx3 = 0usize;
                for _ in 0..idx2 {
                    for i in 0..idx {
                        self.buf_in[NPAD + i] = self.block[i * width + idx3];
                    }
                    wavelet_invert_step(&self.buf_in, &mut self.buf_out, &mut self.tmp, idx);
                    for i in 0..idx {
                        self.block[i * width + idx3] = self.buf_out[NPAD + i];
                    }
                    idx3 += 1;
                }

                idx3 = 0usize;
                for _ in 0..idx {
                    self.buf_in[NPAD..NPAD + idx2]
                        .copy_from_slice(&self.block[idx3..idx3 + idx2]);
                    wavelet_invert_step(&self.buf_in, &mut self.buf_out, &mut self.tmp, idx2);
                    self.block[idx3..idx3 + idx2]
                        .copy_from_slice(&self.buf_out[NPAD..NPAD + idx2]);
                    idx3 += width;
                }
            }

            // float block -> 8-bit output
            {
                let dst = frame.plane_mut(p);
                for y in 0..height {
                    for x in 0..width {
                        dst[y * ls + x] = rustmpeg_util::av_clip_uint8(
                            (self.block[y * width + x] + 0.5) as i32,
                        );
                    }
                }
            }
        }
    }
}

impl FilterInstance for VagueDenoiserFilter {
    fn name(&self) -> &str {
        "vaguedenoiser"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        let mut v = Vec::new();
        for name in VAGUEDENOISER_FORMATS8 {
            if let Some(id) = rustmpeg_util::pixfmt::av_pix_fmt_from_name(name) {
                v.push(id);
            }
        }
        v
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        // av_frame_is_writable(in) is always true for an owned frame.
        self.process(&mut frame);
        Ok(frame)
    }
}

// ================================================================= deshake
//
// Port of `vf_deshake.c` with `transform.c` (bilinear path) and the scalar
// `av_pixelutils` 16x16 SAD.

/// `pix_fmts[]` (all 8-bit).
pub const DESHAKE_FORMATS: &[&str] = &[
    "yuv420p", "yuv422p", "yuv444p", "yuv410p", "yuv411p", "yuv440p", "yuvj420p", "yuvj422p",
    "yuvj444p", "yuvj440p",
];

const MAX_R: i32 = 64;

// transform.h: FillMethod / InterpolateMethod
const FILL_BLANK: i32 = 0;
const FILL_ORIGINAL: i32 = 1;
const FILL_CLAMP: i32 = 2;
const FILL_MIRROR: i32 = 3;
const INTERPOLATE_NEAREST: i32 = 0;
const INTERPOLATE_BILINEAR: i32 = 1;
const INTERPOLATE_BIQUADRATIC: i32 = 2;

/// `avpriv_mirror` (libavutil/internal.h).
fn avpriv_mirror(x: i32, w: i32) -> i32 {
    if w == 0 {
        return 0;
    }
    let mut x = x;
    while (x as u32) > (w as u32) {
        x = x.wrapping_neg();
        if x < 0 {
            x += 2 * w;
        }
    }
    x
}

/// `AV_PIXELUTILS` scalar `sad_16x16` (the aligned variants are numerically
/// identical).
fn sad_16x16(src1: &[u8], off1: usize, stride1: usize, src2: &[u8], off2: usize,
             stride2: usize) -> i32 {
    let mut sum = 0i32;
    for y in 0..16 {
        for x in 0..16 {
            sum += (i32::from(src1[off1 + y * stride1 + x])
                - i32::from(src2[off2 + y * stride2 + x]))
            .abs();
        }
    }
    sum
}

/// `PIXEL()` macro of `transform.c`.
fn pixel(img: &[u8], x: i32, y: i32, w: i32, h: i32, stride: i32, def: u8) -> u8 {
    if x < 0 || y < 0 {
        def
    } else if x >= w || y >= h {
        def
    } else {
        img[(x + y * stride) as usize]
    }
}

fn interpolate_nearest(x: f32, y: f32, src: &[u8], width: i32, height: i32, stride: i32,
                       def: u8) -> u8 {
    pixel(src, (x + 0.5) as i32, (y + 0.5) as i32, width, height, stride, def)
}

fn interpolate_bilinear(x: f32, y: f32, src: &[u8], width: i32, height: i32, stride: i32,
                        def: u8) -> u8 {
    if x < -1.0 || x > width as f32 || y < -1.0 || y > height as f32 {
        return def;
    }
    let x_f = x as i32;
    let x_c = x_f + 1;
    let y_f = y as i32;
    let y_c = y_f + 1;

    let v1 = i32::from(pixel(src, x_c, y_c, width, height, stride, def));
    let v2 = i32::from(pixel(src, x_c, y_f, width, height, stride, def));
    let v3 = i32::from(pixel(src, x_f, y_c, width, height, stride, def));
    let v4 = i32::from(pixel(src, x_f, y_f, width, height, stride, def));

    (v1 as f32 * (x - x_f as f32) * (y - y_f as f32)
        + v2 as f32 * ((x - x_f as f32) * (y_c as f32 - y))
        + v3 as f32 * (x_c as f32 - x) * (y - y_f as f32)
        + v4 as f32 * ((x_c as f32 - x) * (y_c as f32 - y))) as u8
}

fn interpolate_biquadratic(x: f32, y: f32, src: &[u8], width: i32, height: i32, stride: i32,
                           def: u8) -> u8 {
    if x < -1.0 || x > width as f32 || y < -1.0 || y > height as f32 {
        return def;
    }
    let x_f = x as i32;
    let x_c = x_f + 1;
    let y_f = y as i32;
    let y_c = y_f + 1;

    let v1 = i32::from(pixel(src, x_c, y_c, width, height, stride, def));
    let v2 = i32::from(pixel(src, x_c, y_f, width, height, stride, def));
    let v3 = i32::from(pixel(src, x_f, y_c, width, height, stride, def));
    let v4 = i32::from(pixel(src, x_f, y_f, width, height, stride, def));

    let s = |a: f32, b: f32| (1.0 - f64::from(a * b).sqrt()) as f32;
    let f1 = s(x_c as f32 - x, y_c as f32 - y);
    let f2 = s(x_c as f32 - x, y - y_f as f32);
    let f3 = s(x - x_f as f32, y_c as f32 - y);
    let f4 = s(x - x_f as f32, y - y_f as f32);
    ((v1 as f32 * f1 + v2 as f32 * f2 + v3 as f32 * f3 + v4 as f32 * f4) / (f1 + f2 + f3 + f4))
        as u8
}

/// `ff_get_matrix()`.
fn get_matrix(x_shift: f32, y_shift: f32, angle: f32, scale_x: f32, scale_y: f32,
              matrix: &mut [f32; 9]) {
    matrix[0] = (f64::from(scale_x) * f64::from(angle).cos()) as f32;
    matrix[1] = -f64::from(angle).sin() as f32;
    matrix[2] = x_shift;
    matrix[3] = -matrix[1];
    matrix[4] = (f64::from(scale_y) * f64::from(angle).cos()) as f32;
    matrix[5] = y_shift;
    matrix[6] = 0.0;
    matrix[7] = 0.0;
    matrix[8] = 1.0;
}

/// `ff_affine_transform()`.
fn affine_transform(src: &[u8], dst: &mut [u8], src_stride: i32, dst_stride: i32, width: i32,
                    height: i32, matrix: &[f32; 9], interpolate: i32, fill: i32)
                    -> Result<(), i32> {
    let func: fn(f32, f32, &[u8], i32, i32, i32, u8) -> u8 = match interpolate {
        INTERPOLATE_NEAREST => interpolate_nearest,
        INTERPOLATE_BILINEAR => interpolate_bilinear,
        INTERPOLATE_BIQUADRATIC => interpolate_biquadratic,
        _ => return Err(EINVAL),
    };
    let mut def = 0u8;

    for y in 0..height {
        for x in 0..width {
            let mut x_s = x as f32 * matrix[0] + y as f32 * matrix[1] + matrix[2];
            let mut y_s = x as f32 * matrix[3] + y as f32 * matrix[4] + matrix[5];

            match fill {
                FILL_ORIGINAL => {
                    def = src[(y * src_stride + x) as usize];
                }
                FILL_CLAMP => {
                    y_s = av_clipf(y_s, 0.0, (height - 1) as f32);
                    x_s = av_clipf(x_s, 0.0, (width - 1) as f32);
                    def = src[(y_s as i32 * src_stride + x_s as i32) as usize];
                }
                FILL_MIRROR => {
                    x_s = avpriv_mirror(x_s as i32, width - 1) as f32;
                    y_s = avpriv_mirror(y_s as i32, height - 1) as f32;
                    def = src[(y_s as i32 * src_stride + x_s as i32) as usize];
                }
                _ => {}
            }

            dst[(y * dst_stride + x) as usize] = func(x_s, y_s, src, width, height, src_stride, def);
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct IntMotionVector {
    x: i32,
    y: i32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct MotionTransform {
    pub vec_x: f64,
    pub vec_y: f64,
    pub angle: f64,
    pub zoom: f64,
}

/// `vf_deshake.c` (8-bit YUV).
pub struct DeshakeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `x`, `y`, `w`, `h`: rectangular search area (default -1).
    pub cx: i32,
    pub cy: i32,
    pub cw: i32,
    pub ch: i32,
    /// `rx`, `ry`: search radius (0..64, default 16).
    pub rx: i32,
    pub ry: i32,
    /// `edge` (0..3, default mirror).
    pub edge: i32,
    /// `blocksize` (4..128, default 8; halved at init like the C).
    pub blocksize: i32,
    /// `contrast` (1..255, default 125).
    pub contrast: i32,
    /// `search` (0 exhaustive, 1 less).
    pub search: i32,
    /// `filename`: the C writes a motion log; here the lines are collected
    /// in [`DeshakeFilter::motion_log`] when a filename is given.
    pub filename: Option<String>,
    /// `opencl` (ignored by the C filter too).
    pub opencl: bool,
    /// Motion log lines (same `%f` formatting as the C file output).
    pub motion_log: Vec<String>,

    counts: Box<[[i32; 129]; 129]>,
    angles: Vec<f64>,
    ref_frame: Option<AVFrame>,
    last: MotionTransform,
    avg: MotionTransform,
    refcount: i32,
    format: i32,
    configured: bool,
}

impl DeshakeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            cx: -1,
            cy: -1,
            cw: -1,
            ch: -1,
            rx: 16,
            ry: 16,
            edge: FILL_MIRROR,
            blocksize: 8,
            contrast: 125,
            search: 0,
            filename: None,
            opencl: false,
            motion_log: Vec::new(),
            counts: Box::new([[0; 129]; 129]),
            angles: Vec::new(),
            ref_frame: None,
            last: MotionTransform::default(),
            avg: MotionTransform::default(),
            refcount: 20,
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "x", "y", "w", "h", "rx", "ry", "edge", "blocksize", "contrast", "search", "filename",
                "opencl",
            ],
            |key, val| {
                match key {
                    "x" => s.cx = parse_int_opt(val, -1.0, f64::from(i32::MAX))? as i32,
                    "y" => s.cy = parse_int_opt(val, -1.0, f64::from(i32::MAX))? as i32,
                    "w" => s.cw = parse_int_opt(val, -1.0, f64::from(i32::MAX))? as i32,
                    "h" => s.ch = parse_int_opt(val, -1.0, f64::from(i32::MAX))? as i32,
                    "rx" => s.rx = parse_int_opt(val, 0.0, f64::from(MAX_R))? as i32,
                    "ry" => s.ry = parse_int_opt(val, 0.0, f64::from(MAX_R))? as i32,
                    "edge" => {
                        s.edge = parse_int_named(
                            val,
                            &[
                                ("blank", i64::from(FILL_BLANK)),
                                ("original", i64::from(FILL_ORIGINAL)),
                                ("clamp", i64::from(FILL_CLAMP)),
                                ("mirror", i64::from(FILL_MIRROR)),
                            ],
                            f64::from(FILL_BLANK),
                            f64::from(FILL_MIRROR),
                        )? as i32
                    }
                    "blocksize" => s.blocksize = parse_int_opt(val, 4.0, 128.0)? as i32,
                    "contrast" => s.contrast = parse_int_opt(val, 1.0, 255.0)? as i32,
                    "search" => {
                        s.search = parse_int_named(
                            val,
                            &[("exhaustive", 0), ("less", 1)],
                            0.0,
                            1.0,
                        )? as i32
                    }
                    "filename" => {
                        let v = strip_quotes(val);
                        s.filename = if v.is_empty() { None } else { Some(v) };
                    }
                    "opencl" => s.opencl = parse_bool_opt(val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;

        // init()
        s.refcount = 20;
        s.blocksize /= 2;
        s.blocksize = s.blocksize.clamp(4, 128);
        if s.rx % 16 != 0 {
            return Err(rustmpeg_util::error::AVERROR_PATCHWELCOME);
        }
        if s.cx > 0 {
            s.cw += s.cx - (s.cx & !15);
            s.cx &= !15;
        }
        Ok(s)
    }

    /// `config_props()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, DESHAKE_FORMATS) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;
        self.ref_frame = None;
        self.last = MotionTransform::default();
        self.avg = MotionTransform::default();
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `find_block_motion()`.
    fn find_block_motion(&self, src1: &[u8], src2: &[u8], cx: i32, cy: i32, stride1: i32,
                         stride2: i32, mv: &mut IntMotionVector) {
        let mut smallest = i32::MAX;
        let s1 = stride1 as usize;
        let s2 = stride2 as usize;
        let base1 = (cy * stride1 + cx) as usize;

        if self.search == 0 {
            for y in -self.ry..=self.ry {
                for x in -self.rx..=self.rx {
                    let off2 = ((cy - y) * stride2 + (cx - x)) as usize;
                    let diff = sad_16x16(src1, base1, s1, src2, off2, s2);
                    if diff < smallest {
                        smallest = diff;
                        mv.x = x;
                        mv.y = y;
                    }
                }
            }
        } else if self.search == 1 {
            for y in (-self.ry + 1..self.ry).step_by(2) {
                for x in (-self.rx + 1..self.rx).step_by(2) {
                    let off2 = ((cy - y) * stride2 + (cx - x)) as usize;
                    let diff = sad_16x16(src1, base1, s1, src2, off2, s2);
                    if diff < smallest {
                        smallest = diff;
                        mv.x = x;
                        mv.y = y;
                    }
                }
            }
            let tmp = mv.x;
            let tmp2 = mv.y;
            for y in tmp2 - 1..=tmp2 + 1 {
                for x in tmp - 1..=tmp + 1 {
                    if x == tmp && y == tmp2 {
                        continue;
                    }
                    let off2 = ((cy - y) * stride2 + (cx - x)) as usize;
                    let diff = sad_16x16(src1, base1, s1, src2, off2, s2);
                    if diff < smallest {
                        smallest = diff;
                        mv.x = x;
                        mv.y = y;
                    }
                }
            }
        }

        if smallest > 512 {
            mv.x = -1;
            mv.y = -1;
        }
    }

    /// `block_contrast()`.
    fn block_contrast(src: &[u8], x: i32, y: i32, stride: i32, blocksize: i32) -> i32 {
        let mut highest = 0i32;
        let mut lowest = 255i32;
        for i in 0..=blocksize * 2 {
            for j in 0..=15 {
                let pos = ((y + i) * stride + (x + j)) as usize;
                let v = i32::from(src[pos]);
                if v < lowest {
                    lowest = v;
                } else if v > highest {
                    highest = v;
                }
            }
        }
        highest - lowest
    }

    /// `block_angle()`.
    fn block_angle(x: i32, y: i32, cx: i32, cy: i32, shift: IntMotionVector) -> f64 {
        let a1 = f64::from(y - cy).atan2(f64::from(x - cx));
        let a2 = f64::from(y - cy + shift.y).atan2(f64::from(x - cx + shift.x));
        let diff = a2 - a1;
        if diff > std::f64::consts::PI {
            diff - 2.0 * std::f64::consts::PI
        } else if diff < -std::f64::consts::PI {
            diff + 2.0 * std::f64::consts::PI
        } else {
            diff
        }
    }

    /// `find_motion()`.
    fn find_motion(&mut self, src1: &[u8], src2: &[u8], width: i32, height: i32, stride1: i32,
                   stride2: i32, t: &mut MotionTransform) {
        let mut mv = IntMotionVector::default();
        let mut count_max_value = 0i32;
        let mut center_x = 0i32;
        let mut center_y = 0i32;
        let mut pos = 0usize;

        let cap = (width * height / (16 * self.blocksize)).max(0) as usize;
        if self.angles.len() < cap {
            self.angles.resize(cap, 0.0);
        }

        for x in 0..(self.rx * 2 + 1) as usize {
            for y in 0..(self.ry * 2 + 1) as usize {
                self.counts[x][y] = 0;
            }
        }

        let mut y = self.ry;
        while y < height - self.ry - self.blocksize * 2 {
            let mut x = self.rx;
            while x < width - self.rx - 16 {
                let contrast =
                    Self::block_contrast(src2, x, y, stride2, self.blocksize);
                if contrast > self.contrast {
                    self.find_block_motion(src1, src2, x, y, stride1, stride2, &mut mv);
                    if mv.x != -1 && mv.y != -1 {
                        self.counts[(mv.x + self.rx) as usize][(mv.y + self.ry) as usize] += 1;
                        if x > self.rx && y > self.ry {
                            self.angles[pos] = Self::block_angle(x, y, 0, 0, mv);
                            pos += 1;
                        }
                        center_x += mv.x;
                        center_y += mv.y;
                    }
                }
                x += 16;
            }
            y += self.blocksize * 2;
        }

        if pos > 0 {
            center_x /= pos as i32;
            center_y /= pos as i32;
            t.angle = clean_mean(&mut self.angles, pos);
            if t.angle < 0.001 {
                t.angle = 0.0;
            }
        } else {
            t.angle = 0.0;
        }

        let mut yy = self.ry * 2;
        while yy >= 0 {
            for x in 0..(self.rx * 2 + 1) as usize {
                if self.counts[x][yy as usize] > count_max_value {
                    t.vec_x = f64::from(x as i32 - self.rx);
                    t.vec_y = f64::from(yy - self.ry);
                    count_max_value = self.counts[x][yy as usize];
                }
            }
            yy -= 1;
        }

        let p_x = f64::from(center_x) - f64::from(width) / 2.0;
        let p_y = f64::from(center_y) - f64::from(height) / 2.0;
        t.vec_x += (t.angle.cos() - 1.0) * p_x - t.angle.sin() * p_y;
        t.vec_y += t.angle.sin() * p_x + (t.angle.cos() - 1.0) * p_y;

        t.vec_x = f64::from(av_clipf(t.vec_x as f32, -(self.rx * 2) as f32, (self.rx * 2) as f32));
        t.vec_y = f64::from(av_clipf(t.vec_y as f32, -(self.ry * 2) as f32, (self.ry * 2) as f32));
        t.angle = f64::from(av_clipf(t.angle as f32, -0.1, 0.1));
    }

    /// `deshake_transform_c()`.
    fn transform_c(&self, width: i32, height: i32, cw: i32, ch: i32, matrix_y: &[f32; 9],
                   matrix_uv: &[f32; 9], interpolate: i32, fill: i32, in_frame: &AVFrame,
                   out: &mut AVFrame) -> Result<(), i32> {
        let matrixs = [matrix_y, matrix_uv, matrix_uv];
        let plane_w = [width, cw, cw];
        let plane_h = [height, ch, ch];
        for i in 0..3 {
            let ls_in = in_frame.linesize[i];
            let ls_out = out.linesize[i];
            affine_transform(
                in_frame.plane(i),
                out.plane_mut(i),
                ls_in,
                ls_out,
                plane_w[i],
                plane_h[i],
                matrixs[i],
                interpolate,
                fill,
            )?;
        }
        Ok(())
    }
}

/// `clean_mean()`: cut off 20% of the values and average the rest.
fn clean_mean(values: &mut [f64], count: usize) -> f64 {
    let cut = count / 5;
    values[..count].sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut mean = 0.0;
    for x in cut..count - cut {
        mean += values[x];
    }
    mean / (count - cut * 2) as f64
}

impl FilterInstance for DeshakeFilter {
    fn name(&self) -> &str {
        "deshake"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        let mut v = Vec::new();
        for name in DESHAKE_FORMATS {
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
        let width = frame.width;
        let height = frame.height;
        let desc = av_pix_fmt_desc_get(frame.format).ok_or(EINVAL)?;
        let chroma_w = (width + (1 << desc.log2_chroma_w) - 1) >> desc.log2_chroma_w;
        let chroma_h = (height + (1 << desc.log2_chroma_h) - 1) >> desc.log2_chroma_h;

        let mut out = alloc_video_frame(frame.format, width, height)?;
        rustmpeg_util::av_frame_copy_props(&mut out, &frame);

        let ref_frame = match self.ref_frame.take() {
            Some(r) => r,
            None => frame.clone_ref(),
        };
        let aligned = (ref_frame.plane(0).as_ptr() as usize & 15)
            | (ref_frame.linesize[0].max(0) as usize & 15);
        let _ = aligned;

        let mut t = MotionTransform::default();

        if self.cx < 0 || self.cy < 0 || self.cw < 0 || self.ch < 0 {
            let ref_plane = ref_frame.plane(0);
            let in_plane = frame.plane(0);
            self.find_motion(
                ref_plane,
                in_plane,
                width,
                height,
                ref_frame.linesize[0],
                frame.linesize[0],
                &mut t,
            );
        } else {
            self.cx = self.cx.min(width);
            self.cy = self.cy.min(height);
            if (self.cx as u32).wrapping_add(self.cw as u32) > width as u32 {
                self.cw = width - self.cx;
            }
            if (self.cy as u32).wrapping_add(self.ch as u32) > height as u32 {
                self.ch = height - self.cy;
            }
            self.cw &= !15;

            let base = (self.cy * ref_frame.linesize[0] + self.cx) as usize;
            let ref_plane = &ref_frame.plane(0)[base..];
            let in_plane = &frame.plane(0)[base..];
            let cw = self.cw;
            let ch = self.ch;
            self.find_motion(
                ref_plane,
                in_plane,
                cw,
                ch,
                ref_frame.linesize[0],
                frame.linesize[0],
                &mut t,
            );
        }

        let orig = t;
        let alpha = 2.0 / f64::from(self.refcount);
        self.avg.vec_x = alpha * t.vec_x + (1.0 - alpha) * self.avg.vec_x;
        self.avg.vec_y = alpha * t.vec_y + (1.0 - alpha) * self.avg.vec_y;
        self.avg.angle = alpha * t.angle + (1.0 - alpha) * self.avg.angle;
        self.avg.zoom = alpha * t.zoom + (1.0 - alpha) * self.avg.zoom;

        t.vec_x -= self.avg.vec_x;
        t.vec_y -= self.avg.vec_y;
        t.angle -= self.avg.angle;
        t.zoom -= self.avg.zoom;

        t.vec_x *= -1.0;
        t.vec_y *= -1.0;
        t.angle *= -1.0;

        if self.filename.is_some() {
            self.motion_log.push(format!(
                "{:.6}, {:.6}, {:.6}, {:.6}, {:.6}, {:.6}, {:.6}, {:.6}, {:.6}, {:.6}, {:.6}, {:.6}",
                orig.vec_x, self.avg.vec_x, t.vec_x, orig.vec_y, self.avg.vec_y, t.vec_y,
                orig.angle, self.avg.angle, t.angle, orig.zoom, self.avg.zoom, t.zoom
            ));
        }

        t.vec_x += self.last.vec_x;
        t.vec_y += self.last.vec_y;
        t.angle += self.last.angle;
        t.zoom += self.last.zoom;

        t.vec_x *= 0.9;
        t.vec_y *= 0.9;
        t.angle *= 0.9;

        self.last = t;

        let transform_zoom = (1.0 + t.zoom / 100.0) as f32;

        let mut matrix_y = [0f32; 9];
        get_matrix(
            t.vec_x as f32,
            t.vec_y as f32,
            t.angle as f32,
            transform_zoom,
            transform_zoom,
            &mut matrix_y,
        );
        let mut matrix_uv = [0f32; 9];
        get_matrix(
            (t.vec_x / f64::from(width / chroma_w)) as f32,
            (t.vec_y / f64::from(height / chroma_h)) as f32,
            t.angle as f32,
            transform_zoom,
            transform_zoom,
            &mut matrix_uv,
        );

        let ret = self.transform_c(
            width,
            height,
            chroma_w,
            chroma_h,
            &matrix_y,
            &matrix_uv,
            INTERPOLATE_BILINEAR,
            self.edge,
            &frame,
            &mut out,
        );

        ret?;
        self.ref_frame = Some(frame);
        Ok(out)
    }
}

// ================================================================ ciescope
//
// Port of `vf_ciescope.c` (8-bit input paths rgb24/rgba; output RGBA64).

const NB_CS: usize = 10;
const XYY: i32 = 0;
const UCS: i32 = 1;
const LUV: i32 = 2;

/// Native-endian members of `in_pix_fmts[]` on this little-endian host
/// (`AV_PIX_FMT_RGB48`/`RGBA64`/`XYZ12` are the `...LE` aliases).
pub const CIESCOPE_IN_FORMATS: &[&str] = &["rgb24", "rgba", "rgb48le", "rgba64le", "xyz12le"];
/// `out_pix_fmts[]`: `AV_PIX_FMT_RGBA64` (native endian).
pub const CIESCOPE_OUT_FORMAT: &str = "rgba64le";

#[derive(Clone, Copy)]
pub struct ColorSystem {
    pub x_red: f32,
    pub y_red: f32,
    pub x_green: f32,
    pub y_green: f32,
    pub x_blue: f32,
    pub y_blue: f32,
    pub x_white: f32,
    pub y_white: f32,
    pub gamma: f32,
}

const COLOR_SYSTEMS: [ColorSystem; 10] = [
    // NTSCsystem
    ColorSystem {
        x_red: 0.67,
        y_red: 0.33,
        x_green: 0.21,
        y_green: 0.71,
        x_blue: 0.14,
        y_blue: 0.08,
        x_white: 0.310063,
        y_white: 0.316158,
        gamma: 0.0,
    },
    // EBUsystem
    ColorSystem {
        x_red: 0.64,
        y_red: 0.33,
        x_green: 0.29,
        y_green: 0.60,
        x_blue: 0.15,
        y_blue: 0.06,
        x_white: 0.312713,
        y_white: 0.329016,
        gamma: 0.0,
    },
    // SMPTEsystem
    ColorSystem {
        x_red: 0.630,
        y_red: 0.340,
        x_green: 0.310,
        y_green: 0.595,
        x_blue: 0.155,
        y_blue: 0.070,
        x_white: 0.312713,
        y_white: 0.329016,
        gamma: 0.0,
    },
    // SMPTE240Msystem
    ColorSystem {
        x_red: 0.670,
        y_red: 0.330,
        x_green: 0.210,
        y_green: 0.710,
        x_blue: 0.150,
        y_blue: 0.060,
        x_white: 0.312713,
        y_white: 0.329016,
        gamma: 0.0,
    },
    // APPLEsystem
    ColorSystem {
        x_red: 0.625,
        y_red: 0.340,
        x_green: 0.280,
        y_green: 0.595,
        x_blue: 0.115,
        y_blue: 0.070,
        x_white: 0.312713,
        y_white: 0.329016,
        gamma: 0.0,
    },
    // wRGBsystem
    ColorSystem {
        x_red: 0.7347,
        y_red: 0.2653,
        x_green: 0.1152,
        y_green: 0.8264,
        x_blue: 0.1566,
        y_blue: 0.0177,
        x_white: 0.34570,
        y_white: 0.3585,
        gamma: 0.0,
    },
    // CIE1931system
    ColorSystem {
        x_red: 0.7347,
        y_red: 0.2653,
        x_green: 0.2738,
        y_green: 0.7174,
        x_blue: 0.1666,
        y_blue: 0.0089,
        x_white: 1.0/3.0,
        y_white: 1.0/3.0,
        gamma: 0.0,
    },
    // Rec709system
    ColorSystem {
        x_red: 0.64,
        y_red: 0.33,
        x_green: 0.30,
        y_green: 0.60,
        x_blue: 0.15,
        y_blue: 0.06,
        x_white: 0.312713,
        y_white: 0.329016,
        gamma: 0.0,
    },
    // Rec2020system
    ColorSystem {
        x_red: 0.708,
        y_red: 0.292,
        x_green: 0.170,
        y_green: 0.797,
        x_blue: 0.131,
        y_blue: 0.046,
        x_white: 0.312713,
        y_white: 0.329016,
        gamma: 0.0,
    },
    // DCIP3
    ColorSystem {
        x_red: 0.680,
        y_red: 0.320,
        x_green: 0.265,
        y_green: 0.690,
        x_blue: 0.150,
        y_blue: 0.060,
        x_white: 0.314,
        y_white: 0.351,
        gamma: 0.0,
    },
];

const SPECTRAL_CHROMATICITY: [[f32; 3]; 471] = [
    [0.175560, 0.005294, 0.819146],
    [0.175483, 0.005286, 0.819231],
    [0.175400, 0.005279, 0.819321],
    [0.175317, 0.005271, 0.819412],
    [0.175237, 0.005263, 0.819500],
    [0.175161, 0.005256, 0.819582],
    [0.175088, 0.005247, 0.819665],
    [0.175015, 0.005236, 0.819749],
    [0.174945, 0.005226, 0.819829],
    [0.174880, 0.005221, 0.819899],
    [0.174821, 0.005221, 0.819959],
    [0.174770, 0.005229, 0.820001],
    [0.174722, 0.005238, 0.820040],
    [0.174665, 0.005236, 0.820098],
    [0.174595, 0.005218, 0.820187],
    [0.174510, 0.005182, 0.820309],
    [0.174409, 0.005127, 0.820464],
    [0.174308, 0.005068, 0.820624],
    [0.174222, 0.005017, 0.820761],
    [0.174156, 0.004981, 0.820863],
    [0.174112, 0.004964, 0.820924],
    [0.174088, 0.004964, 0.820948],
    [0.174073, 0.004973, 0.820955],
    [0.174057, 0.004982, 0.820961],
    [0.174036, 0.004986, 0.820978],
    [0.174008, 0.004981, 0.821012],
    [0.173972, 0.004964, 0.821064],
    [0.173932, 0.004943, 0.821125],
    [0.173889, 0.004926, 0.821185],
    [0.173845, 0.004916, 0.821239],
    [0.173801, 0.004915, 0.821284],
    [0.173754, 0.004925, 0.821321],
    [0.173705, 0.004937, 0.821358],
    [0.173655, 0.004944, 0.821401],
    [0.173606, 0.004940, 0.821454],
    [0.173560, 0.004923, 0.821517],
    [0.173514, 0.004895, 0.821590],
    [0.173468, 0.004865, 0.821667],
    [0.173424, 0.004836, 0.821740],
    [0.173380, 0.004813, 0.821807],
    [0.173337, 0.004797, 0.821866],
    [0.173291, 0.004786, 0.821923],
    [0.173238, 0.004779, 0.821983],
    [0.173174, 0.004775, 0.822051],
    [0.173101, 0.004774, 0.822125],
    [0.173021, 0.004775, 0.822204],
    [0.172934, 0.004781, 0.822285],
    [0.172843, 0.004791, 0.822366],
    [0.172751, 0.004799, 0.822450],
    [0.172662, 0.004802, 0.822536],
    [0.172577, 0.004799, 0.822624],
    [0.172489, 0.004795, 0.822715],
    [0.172396, 0.004796, 0.822808],
    [0.172296, 0.004803, 0.822901],
    [0.172192, 0.004815, 0.822993],
    [0.172087, 0.004833, 0.823081],
    [0.171982, 0.004855, 0.823163],
    [0.171871, 0.004889, 0.823240],
    [0.171741, 0.004939, 0.823319],
    [0.171587, 0.005010, 0.823402],
    [0.171407, 0.005102, 0.823490],
    [0.171206, 0.005211, 0.823583],
    [0.170993, 0.005334, 0.823674],
    [0.170771, 0.005470, 0.823759],
    [0.170541, 0.005621, 0.823838],
    [0.170301, 0.005789, 0.823911],
    [0.170050, 0.005974, 0.823976],
    [0.169786, 0.006177, 0.824037],
    [0.169505, 0.006398, 0.824097],
    [0.169203, 0.006639, 0.824158],
    [0.168878, 0.006900, 0.824222],
    [0.168525, 0.007184, 0.824291],
    [0.168146, 0.007491, 0.824363],
    [0.167746, 0.007821, 0.824433],
    [0.167328, 0.008175, 0.824496],
    [0.166895, 0.008556, 0.824549],
    [0.166446, 0.008964, 0.824589],
    [0.165977, 0.009402, 0.824622],
    [0.165483, 0.009865, 0.824652],
    [0.164963, 0.010351, 0.824687],
    [0.164412, 0.010858, 0.824731],
    [0.163828, 0.011385, 0.824787],
    [0.163210, 0.011937, 0.824853],
    [0.162552, 0.012520, 0.824928],
    [0.161851, 0.013137, 0.825011],
    [0.161105, 0.013793, 0.825102],
    [0.160310, 0.014491, 0.825199],
    [0.159466, 0.015232, 0.825302],
    [0.158573, 0.016015, 0.825412],
    [0.157631, 0.016840, 0.825529],
    [0.156641, 0.017705, 0.825654],
    [0.155605, 0.018609, 0.825786],
    [0.154525, 0.019556, 0.825920],
    [0.153397, 0.020554, 0.826049],
    [0.152219, 0.021612, 0.826169],
    [0.150985, 0.022740, 0.826274],
    [0.149691, 0.023950, 0.826359],
    [0.148337, 0.025247, 0.826416],
    [0.146928, 0.026635, 0.826437],
    [0.145468, 0.028118, 0.826413],
    [0.143960, 0.029703, 0.826337],
    [0.142405, 0.031394, 0.826201],
    [0.140796, 0.033213, 0.825991],
    [0.139121, 0.035201, 0.825679],
    [0.137364, 0.037403, 0.825233],
    [0.135503, 0.039879, 0.824618],
    [0.133509, 0.042692, 0.823798],
    [0.131371, 0.045876, 0.822753],
    [0.129086, 0.049450, 0.821464],
    [0.126662, 0.053426, 0.819912],
    [0.124118, 0.057803, 0.818079],
    [0.121469, 0.062588, 0.815944],
    [0.118701, 0.067830, 0.813468],
    [0.115807, 0.073581, 0.810612],
    [0.112776, 0.079896, 0.807328],
    [0.109594, 0.086843, 0.803563],
    [0.106261, 0.094486, 0.799253],
    [0.102776, 0.102864, 0.794360],
    [0.099128, 0.112007, 0.788865],
    [0.095304, 0.121945, 0.782751],
    [0.091294, 0.132702, 0.776004],
    [0.087082, 0.144317, 0.768601],
    [0.082680, 0.156866, 0.760455],
    [0.078116, 0.170420, 0.751464],
    [0.073437, 0.185032, 0.741531],
    [0.068706, 0.200723, 0.730571],
    [0.063993, 0.217468, 0.718539],
    [0.059316, 0.235254, 0.705430],
    [0.054667, 0.254096, 0.691238],
    [0.050031, 0.274002, 0.675967],
    [0.045391, 0.294976, 0.659633],
    [0.040757, 0.316981, 0.642262],
    [0.036195, 0.339900, 0.623905],
    [0.031756, 0.363598, 0.604646],
    [0.027494, 0.387921, 0.584584],
    [0.023460, 0.412703, 0.563837],
    [0.019705, 0.437756, 0.542539],
    [0.016268, 0.462955, 0.520777],
    [0.013183, 0.488207, 0.498610],
    [0.010476, 0.513404, 0.476120],
    [0.008168, 0.538423, 0.453409],
    [0.006285, 0.563068, 0.430647],
    [0.004875, 0.587116, 0.408008],
    [0.003982, 0.610447, 0.385570],
    [0.003636, 0.633011, 0.363352],
    [0.003859, 0.654823, 0.341318],
    [0.004646, 0.675898, 0.319456],
    [0.006011, 0.696120, 0.297869],
    [0.007988, 0.715342, 0.276670],
    [0.010603, 0.733413, 0.255984],
    [0.013870, 0.750186, 0.235943],
    [0.017766, 0.765612, 0.216622],
    [0.022244, 0.779630, 0.198126],
    [0.027273, 0.792104, 0.180623],
    [0.032820, 0.802926, 0.164254],
    [0.038852, 0.812016, 0.149132],
    [0.045328, 0.819391, 0.135281],
    [0.052177, 0.825164, 0.122660],
    [0.059326, 0.829426, 0.111249],
    [0.066716, 0.832274, 0.101010],
    [0.074302, 0.833803, 0.091894],
    [0.082053, 0.834090, 0.083856],
    [0.089942, 0.833289, 0.076769],
    [0.097940, 0.831593, 0.070468],
    [0.106021, 0.829178, 0.064801],
    [0.114161, 0.826207, 0.059632],
    [0.122347, 0.822770, 0.054882],
    [0.130546, 0.818928, 0.050526],
    [0.138702, 0.814774, 0.046523],
    [0.146773, 0.810395, 0.042832],
    [0.154722, 0.805864, 0.039414],
    [0.162535, 0.801238, 0.036226],
    [0.170237, 0.796519, 0.033244],
    [0.177850, 0.791687, 0.030464],
    [0.185391, 0.786728, 0.027881],
    [0.192876, 0.781629, 0.025495],
    [0.200309, 0.776399, 0.023292],
    [0.207690, 0.771055, 0.021255],
    [0.215030, 0.765595, 0.019375],
    [0.222337, 0.760020, 0.017643],
    [0.229620, 0.754329, 0.016051],
    [0.236885, 0.748524, 0.014591],
    [0.244133, 0.742614, 0.013253],
    [0.251363, 0.736606, 0.012031],
    [0.258578, 0.730507, 0.010916],
    [0.265775, 0.724324, 0.009901],
    [0.272958, 0.718062, 0.008980],
    [0.280129, 0.711725, 0.008146],
    [0.287292, 0.705316, 0.007391],
    [0.294450, 0.698842, 0.006708],
    [0.301604, 0.692308, 0.006088],
    [0.308760, 0.685712, 0.005528],
    [0.315914, 0.679063, 0.005022],
    [0.323066, 0.672367, 0.004566],
    [0.330216, 0.665628, 0.004156],
    [0.337363, 0.658848, 0.003788],
    [0.344513, 0.652028, 0.003459],
    [0.351664, 0.645172, 0.003163],
    [0.358814, 0.638287, 0.002899],
    [0.365959, 0.631379, 0.002662],
    [0.373102, 0.624451, 0.002448],
    [0.380244, 0.617502, 0.002254],
    [0.387379, 0.610542, 0.002079],
    [0.394507, 0.603571, 0.001922],
    [0.401626, 0.596592, 0.001782],
    [0.408736, 0.589607, 0.001657],
    [0.415836, 0.582618, 0.001546],
    [0.422921, 0.575631, 0.001448],
    [0.429989, 0.568649, 0.001362],
    [0.437036, 0.561676, 0.001288],
    [0.444062, 0.554714, 0.001224],
    [0.451065, 0.547766, 0.001169],
    [0.458041, 0.540837, 0.001123],
    [0.464986, 0.533930, 0.001084],
    [0.471899, 0.527051, 0.001051],
    [0.478775, 0.520202, 0.001023],
    [0.485612, 0.513389, 0.001000],
    [0.492405, 0.506615, 0.000980],
    [0.499151, 0.499887, 0.000962],
    [0.505845, 0.493211, 0.000944],
    [0.512486, 0.486591, 0.000923],
    [0.519073, 0.480029, 0.000899],
    [0.525600, 0.473527, 0.000872],
    [0.532066, 0.467091, 0.000843],
    [0.538463, 0.460725, 0.000812],
    [0.544787, 0.454434, 0.000779],
    [0.551031, 0.448225, 0.000744],
    [0.557193, 0.442099, 0.000708],
    [0.563269, 0.436058, 0.000673],
    [0.569257, 0.430102, 0.000641],
    [0.575151, 0.424232, 0.000616],
    [0.580953, 0.418447, 0.000601],
    [0.586650, 0.412758, 0.000591],
    [0.592225, 0.407190, 0.000586],
    [0.597658, 0.401762, 0.000580],
    [0.602933, 0.396497, 0.000571],
    [0.608035, 0.391409, 0.000556],
    [0.612977, 0.386486, 0.000537],
    [0.617779, 0.381706, 0.000516],
    [0.622459, 0.377047, 0.000493],
    [0.627037, 0.372491, 0.000472],
    [0.631521, 0.368026, 0.000453],
    [0.635900, 0.363665, 0.000435],
    [0.640156, 0.359428, 0.000416],
    [0.644273, 0.355331, 0.000396],
    [0.648233, 0.351395, 0.000372],
    [0.652028, 0.347628, 0.000344],
    [0.655669, 0.344018, 0.000313],
    [0.659166, 0.340553, 0.000281],
    [0.662528, 0.337221, 0.000251],
    [0.665764, 0.334011, 0.000226],
    [0.668874, 0.330919, 0.000207],
    [0.671859, 0.327947, 0.000194],
    [0.674720, 0.325095, 0.000185],
    [0.677459, 0.322362, 0.000179],
    [0.680079, 0.319747, 0.000174],
    [0.682582, 0.317249, 0.000170],
    [0.684971, 0.314863, 0.000167],
    [0.687250, 0.312586, 0.000164],
    [0.689426, 0.310414, 0.000160],
    [0.691504, 0.308342, 0.000154],
    [0.693490, 0.306366, 0.000145],
    [0.695389, 0.304479, 0.000133],
    [0.697206, 0.302675, 0.000119],
    [0.698944, 0.300950, 0.000106],
    [0.700606, 0.299301, 0.000093],
    [0.702193, 0.297725, 0.000083],
    [0.703709, 0.296217, 0.000074],
    [0.705163, 0.294770, 0.000067],
    [0.706563, 0.293376, 0.000061],
    [0.707918, 0.292027, 0.000055],
    [0.709231, 0.290719, 0.000050],
    [0.710500, 0.289453, 0.000047],
    [0.711724, 0.288232, 0.000044],
    [0.712901, 0.287057, 0.000041],
    [0.714032, 0.285929, 0.000040],
    [0.715117, 0.284845, 0.000038],
    [0.716159, 0.283804, 0.000036],
    [0.717159, 0.282806, 0.000035],
    [0.718116, 0.281850, 0.000034],
    [0.719033, 0.280935, 0.000032],
    [0.719912, 0.280058, 0.000030],
    [0.720753, 0.279219, 0.000028],
    [0.721555, 0.278420, 0.000026],
    [0.722315, 0.277662, 0.000023],
    [0.723032, 0.276948, 0.000020],
    [0.723702, 0.276282, 0.000016],
    [0.724328, 0.275660, 0.000012],
    [0.724914, 0.275078, 0.000007],
    [0.725467, 0.274530, 0.000003],
    [0.725992, 0.274008, 0.000000],
    [0.726495, 0.273505, 0.000000],
    [0.726975, 0.273025, 0.000000],
    [0.727432, 0.272568, 0.000000],
    [0.727864, 0.272136, 0.000000],
    [0.728272, 0.271728, 0.000000],
    [0.728656, 0.271344, 0.000000],
    [0.729020, 0.270980, 0.000000],
    [0.729361, 0.270639, 0.000000],
    [0.729678, 0.270322, 0.000000],
    [0.729969, 0.270031, 0.000000],
    [0.730234, 0.269766, 0.000000],
    [0.730474, 0.269526, 0.000000],
    [0.730693, 0.269307, 0.000000],
    [0.730896, 0.269104, 0.000000],
    [0.731089, 0.268911, 0.000000],
    [0.731280, 0.268720, 0.000000],
    [0.731467, 0.268533, 0.000000],
    [0.731650, 0.268350, 0.000000],
    [0.731826, 0.268174, 0.000000],
    [0.731993, 0.268007, 0.000000],
    [0.732150, 0.267850, 0.000000],
    [0.732300, 0.267700, 0.000000],
    [0.732443, 0.267557, 0.000000],
    [0.732581, 0.267419, 0.000000],
    [0.732719, 0.267281, 0.000000],
    [0.732859, 0.267141, 0.000000],
    [0.733000, 0.267000, 0.000000],
    [0.733142, 0.266858, 0.000000],
    [0.733281, 0.266719, 0.000000],
    [0.733417, 0.266583, 0.000000],
    [0.733551, 0.266449, 0.000000],
    [0.733683, 0.266317, 0.000000],
    [0.733813, 0.266187, 0.000000],
    [0.733936, 0.266064, 0.000000],
    [0.734047, 0.265953, 0.000000],
    [0.734143, 0.265857, 0.000000],
    [0.734221, 0.265779, 0.000000],
    [0.734286, 0.265714, 0.000000],
    [0.734341, 0.265659, 0.000000],
    [0.734390, 0.265610, 0.000000],
    [0.734438, 0.265562, 0.000000],
    [0.734482, 0.265518, 0.000000],
    [0.734523, 0.265477, 0.000000],
    [0.734560, 0.265440, 0.000000],
    [0.734592, 0.265408, 0.000000],
    [0.734621, 0.265379, 0.000000],
    [0.734649, 0.265351, 0.000000],
    [0.734673, 0.265327, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
    [0.734690, 0.265310, 0.000000],
];

fn uv_to_xy(u: f32, v: f32) -> (f32, f32) {
    let d = 2.0f32 * u - 8.0f32 * v + 4.0f32;
    (3.0f32 * u / d, 2.0f32 * v / d)
}

fn upvp_to_xy(up: f32, vp: f32) -> (f32, f32) {
    let d = 6.0f32 * up - 16.0f32 * vp + 12.0f32;
    (9.0f32 * up / d, 4.0f32 * vp / d)
}

fn xy_to_upvp(xc: f32, yc: f32) -> (f32, f32) {
    let scale = 1.0f32 / (-2.0f32 * xc + 12.0f32 * yc + 3.0f32);
    (4.0f32 * xc * scale, 9.0f32 * yc * scale)
}

fn xy_to_uv(xc: f32, yc: f32) -> (f32, f32) {
    let scale = 1.0f32 / (-2.0f32 * xc + 12.0f32 * yc + 3.0f32);
    (4.0f32 * xc * scale, 6.0f32 * yc * scale)
}

fn xyz_to_rgb(m: &[[f32; 3]; 3], xc: f32, yc: f32, zc: f32) -> (f32, f32, f32) {
    (
        m[0][0] * xc + m[0][1] * yc + m[0][2] * zc,
        m[1][0] * xc + m[1][1] * yc + m[1][2] * zc,
        m[2][0] * xc + m[2][1] * yc + m[2][2] * zc,
    )
}

fn invert_matrix3x3(input: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let m00 = input[0][0];
    let m01 = input[0][1];
    let m02 = input[0][2];
    let m10 = input[1][0];
    let m11 = input[1][1];
    let m12 = input[1][2];
    let m20 = input[2][0];
    let m21 = input[2][1];
    let m22 = input[2][2];
    let mut out = [[0f32; 3]; 3];

    out[0][0] = m11 * m22 - m21 * m12;
    out[0][1] = -(m01 * m22 - m21 * m02);
    out[0][2] = m01 * m12 - m11 * m02;
    out[1][0] = -(m10 * m22 - m20 * m12);
    out[1][1] = m00 * m22 - m20 * m02;
    out[1][2] = -(m00 * m12 - m10 * m02);
    out[2][0] = m10 * m21 - m20 * m11;
    out[2][1] = -(m00 * m21 - m20 * m01);
    out[2][2] = m00 * m11 - m10 * m01;

    let det = m00 * out[0][0] + m10 * out[0][1] + m20 * out[0][2];
    let det = (1.0f64 / f64::from(det)) as f32;

    for i in 0..3 {
        for j in 0..3 {
            out[i][j] *= det;
        }
    }
    out
}

fn get_rgb2xyz_matrix(system: ColorSystem) -> [[f32; 3]; 3] {
    let mut m = [[0f32; 3]; 3];
    let mut s = [0f32; 3];
    let mut x = [0f32; 4];
    let mut z = [0f32; 4];

    x[0] = system.x_red / system.y_red;
    x[1] = system.x_green / system.y_green;
    x[2] = system.x_blue / system.y_blue;
    x[3] = system.x_white / system.y_white;

    z[0] = (1.0 - system.x_red - system.y_red) / system.y_red;
    z[1] = (1.0 - system.x_green - system.y_green) / system.y_green;
    z[2] = (1.0 - system.x_blue - system.y_blue) / system.y_blue;
    z[3] = (1.0 - system.x_white - system.y_white) / system.y_white;

    for i in 0..3 {
        m[0][i] = x[i];
        m[1][i] = 1.0;
        m[2][i] = z[i];
    }

    m = invert_matrix3x3(&m);

    for i in 0..3 {
        s[i] = m[i][0] * x[3] + m[i][1] * 1.0 + m[i][2] * z[3];
    }

    for i in 0..3 {
        m[0][i] = s[i] * x[i];
        m[1][i] = s[i] * 1.0;
        m[2][i] = s[i] * z[i];
    }
    m
}

fn rgb_to_xy(m: &[[f32; 3]; 3], rc: f32, gc: f32, bc: f32) -> (f32, f32) {
    let mut x = m[0][0] * rc + m[0][1] * gc + m[0][2] * bc;
    let mut y = m[1][0] * rc + m[1][1] * gc + m[1][2] * bc;
    let z = m[2][0] * rc + m[2][1] * gc + m[2][2] * bc;

    let scale = x + y + z;
    let scale = 1.0f32 / scale;
    x *= scale;
    y *= scale;
    (x, y)
}

fn constrain_rgb(r: &mut f32, g: &mut f32, b: &mut f32) -> bool {
    let mut w = if 0.0 < *r { 0.0 } else { *r };
    w = if w < *g { w } else { *g };
    w = if w < *b { w } else { *b };
    w = -w;

    if w > 0.0 {
        *r += w;
        *g += w;
        *b += w;
        return true;
    }
    false
}

fn gamma_correct(gamma: f32, c: &mut f32) {
    if gamma == 0.0 {
        // Rec. 709 gamma correction.
        let cc = 0.018f32;
        if *c < cc {
            *c = (f64::from(*c) * (1.099 * f64::from(cc).powf(0.45) - 0.099) / f64::from(cc))
                as f32;
        } else {
            *c = (1.099 * f64::from(*c).powf(0.45) - 0.099) as f32;
        }
    } else {
        *c = f64::from(*c).powf(1.0 / f64::from(gamma)) as f32;
    }
}

fn gamma_correct_rgb(gamma: f32, r: &mut f32, g: &mut f32, b: &mut f32) {
    gamma_correct(gamma, r);
    gamma_correct(gamma, g);
    gamma_correct(gamma, b);
}

fn monochrome_color_location(wavelength: i32, w: i32, h: i32, cie: i32) -> (i32, i32) {
    let ix = (wavelength - 360) as usize;
    let p_x = SPECTRAL_CHROMATICITY[ix][0];
    let p_y = SPECTRAL_CHROMATICITY[ix][1];
    let p_z = SPECTRAL_CHROMATICITY[ix][2];
    let px = p_x / (p_x + p_y + p_z);
    let py = p_y / (p_x + p_y + p_z);

    match cie {
        LUV => {
            let (up, vp) = xy_to_upvp(px, py);
            ((up * (w - 1) as f32) as i32, ((h - 1) as f32 - vp * (h - 1) as f32) as i32)
        }
        UCS => {
            let (u, v) = xy_to_uv(px, py);
            ((u * (w - 1) as f32) as i32, ((h - 1) as f32 - v * (h - 1) as f32) as i32)
        }
        _ => (
            (px * (w - 1) as f32) as i32,
            ((h - 1) as f32 - py * (h - 1) as f32) as i32,
        ),
    }
}

fn find_tongue(pixels: &[u16], w: i32, linesize: i32, row: i32) -> (bool, i32, i32) {
    let mut i = 0;
    while i < w && pixels[(row * linesize + i * 4) as usize] == 0 {
        i += 1;
    }
    if i >= w {
        (false, 0, 0)
    } else {
        let left_edge = i;
        let mut j = w - 1;
        while j >= left_edge && pixels[(row * linesize + j * 4) as usize] == 0 {
            j -= 1;
        }
        (true, left_edge, j)
    }
}

fn put_px(pixels: &mut [u16], idx: i32, v: i32) {
    if idx >= 0 && (idx as usize) < pixels.len() {
        pixels[idx as usize] = v as u16;
    }
}

fn draw_line(pixels: &mut [u16], linesize: i32, x0: i32, y0: i32, x1: i32, y1: i32,
             rgbcolor: [u16; 4]) {
    let mut x0 = x0;
    let mut y0 = y0;
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut x2;
    let mut dx = (x1 - x0).abs();
    let mut dy = (y1 - y0).abs();
    let mut err = dx * dx + dy * dy;
    let mut e2 = if err == 0 { 1 } else { 0xffffff / (dx + dy) };

    dx *= e2;
    dy *= e2;
    err = dx - dy;

    loop {
        let base = y0 * linesize + x0 * 4;
        let v = (err - dx + dy).abs() >> 8;
        put_px(pixels, base, i32::from(rgbcolor[0]) - v);
        put_px(pixels, base + 1, i32::from(rgbcolor[1]) - v);
        put_px(pixels, base + 2, i32::from(rgbcolor[2]) - v);
        put_px(pixels, base + 3, i32::from(rgbcolor[3]) - v);

        e2 = err;
        x2 = x0;
        if 2 * e2 >= -dx {
            if x0 == x1 {
                break;
            }
            if e2 + dy < 0xff0000 {
                let base = (y0 + sy) * linesize + x0 * 4;
                let v = (e2 + dy).abs() >> 8;
                put_px(pixels, base, i32::from(rgbcolor[0]) - v);
                put_px(pixels, base + 1, i32::from(rgbcolor[1]) - v);
                put_px(pixels, base + 2, i32::from(rgbcolor[2]) - v);
                put_px(pixels, base + 3, i32::from(rgbcolor[3]) - v);
            }
            err -= dy;
            x0 += sx;
        }
        if 2 * e2 <= dy {
            if y0 == y1 {
                break;
            }
            if dx - e2 < 0xff0000 {
                let base = y0 * linesize + (x2 + sx) * 4;
                let v = (dx - e2).abs() >> 8;
                put_px(pixels, base, i32::from(rgbcolor[0]) - v);
                put_px(pixels, base + 1, i32::from(rgbcolor[1]) - v);
                put_px(pixels, base + 2, i32::from(rgbcolor[2]) - v);
                put_px(pixels, base + 3, i32::from(rgbcolor[3]) - v);
            }
            err += dx;
            y0 += sy;
        }
    }
}

fn draw_rline(pixels: &mut [u16], linesize: i32, x0: i32, y0: i32, x1: i32, y1: i32) {
    let mut x0 = x0;
    let mut y0 = y0;
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = (y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = if dx > dy { dx } else { -dy } / 2;
    let mut e2;

    loop {
        let base = y0 * linesize + x0 * 4;
        if base >= 0 && (base as usize + 3) < pixels.len() {
            for k in 0..3 {
                pixels[(base + k) as usize] = 65535 - pixels[(base + k) as usize];
            }
            pixels[(base + 3) as usize] = 65535;
        }

        if x0 == x1 && y0 == y1 {
            break;
        }
        e2 = err;
        if e2 > -dx {
            err -= dy;
            x0 += sx;
        }
        if e2 < dy {
            err += dx;
            y0 += sy;
        }
    }
}

fn tongue_outline(pixels: &mut [u16], linesize: i32, w: i32, h: i32, maxval: u16, cie: i32) {
    let rgbcolor = [maxval, maxval, maxval, maxval];
    let mut lx = 0;
    let mut ly = 0;
    let mut fx = 0;
    let mut fy = 0;

    for wavelength in 360..=830 {
        let (icx, icy) = monochrome_color_location(wavelength, w, h, cie);
        if wavelength > 360 {
            draw_line(pixels, linesize, lx, ly, icx, icy, rgbcolor);
        } else {
            fx = icx;
            fy = icy;
        }
        lx = icx;
        ly = icy;
    }
    draw_line(pixels, linesize, lx, ly, fx, fy, rgbcolor);
}

fn fill_in_tongue(pixels: &mut [u16], linesize: i32, w: i32, h: i32, maxval: u16,
                  cs: &ColorSystem, m: &[[f32; 3]; 3], cie: i32, correct_gamma: bool,
                  contrast: f32) {
    for y in 0..h {
        let (present, left_edge, right_edge) = find_tongue(pixels, w, linesize, y);
        if !present {
            continue;
        }
        for x in left_edge..=right_edge {
            let (cx, cy, cz);
            match cie {
                LUV => {
                    let up = x as f32 / (w - 1) as f32;
                    let vp = 1.0 - y as f32 / (h - 1) as f32;
                    let (a, b) = upvp_to_xy(up, vp);
                    cx = a;
                    cy = b;
                    cz = 1.0 - (cx + cy);
                }
                UCS => {
                    let u = x as f32 / (w - 1) as f32;
                    let v = 1.0 - y as f32 / (h - 1) as f32;
                    let (a, b) = uv_to_xy(u, v);
                    cx = a;
                    cy = b;
                    cz = 1.0 - (cx + cy);
                }
                _ => {
                    cx = x as f32 / (w - 1) as f32;
                    cy = 1.0 - y as f32 / (h - 1) as f32;
                    cz = 1.0 - (cx + cy);
                }
            }

            let (mut jr, mut jg, mut jb) = xyz_to_rgb(m, cx, cy, cz);
            let mut mx = i32::from(maxval);

            if constrain_rgb(&mut jr, &mut jg, &mut jb) {
                mx = (mx as f32 * contrast) as i32;
            }

            let jmax = jr.max(jg).max(jb);
            if jmax > 0.0 {
                jr /= jmax;
                jg /= jmax;
                jb /= jmax;
            }
            if correct_gamma {
                gamma_correct_rgb(cs.gamma, &mut jr, &mut jg, &mut jb);
            }
            let r = (mx as f32 * jr) as i32;
            let g = (mx as f32 * jg) as i32;
            let b = (mx as f32 * jb) as i32;
            let base = (y * linesize + x * 4) as usize;
            if base + 3 < pixels.len() {
                pixels[base] = r as u16;
                pixels[base + 1] = g as u16;
                pixels[base + 2] = b as u16;
                pixels[base + 3] = 65535;
            }
        }
    }
}

fn plot_white_point(pixels: &mut [u16], linesize: i32, w: i32, h: i32, maxval: i32,
                    color_system: i32, cie: i32) {
    let cs = &COLOR_SYSTEMS[color_system as usize];
    let (wx, wy);
    match cie {
        LUV => {
            let (wup, wvp) = xy_to_upvp(cs.x_white, cs.y_white);
            wx = ((w - 1) as f32 * wup) as i32;
            wy = (h - 1) - (((h - 1) as f32 * wvp) as i32);
        }
        UCS => {
            let (wu, wv) = xy_to_uv(cs.x_white, cs.y_white);
            wx = ((w - 1) as f32 * wu) as i32;
            wy = (h - 1) - (((h - 1) as f32 * wv) as i32);
        }
        _ => {
            wx = ((w - 1) as f32 * cs.x_white) as i32;
            wy = (h - 1) - (((h - 1) as f32 * cs.y_white) as i32);
        }
    }
    let sz = |x: i32| (x * w.min(h)) / 512;
    let _ = maxval;
    draw_rline(pixels, linesize, wx + sz(3), wy, wx + sz(10), wy);
    draw_rline(pixels, linesize, wx - sz(3), wy, wx - sz(10), wy);
    draw_rline(pixels, linesize, wx, wy + sz(3), wx, wy + sz(10));
    draw_rline(pixels, linesize, wx, wy - sz(3), wx, wy - sz(10));
}

fn plot_gamuts(pixels: &mut [u16], linesize: i32, w: i32, h: i32, cie: i32, gamuts: u32) {
    for i in 0..NB_CS {
        let cs = &COLOR_SYSTEMS[i];
        if (1u32 << i) & gamuts == 0 {
            continue;
        }
        let (rx, ry, gx, gy, bx, by);
        match cie {
            LUV => {
                let (a, b) = xy_to_upvp(cs.x_red, cs.y_red);
                rx = ((w - 1) as f32 * a) as i32;
                ry = (h - 1) - (((h - 1) as f32 * b) as i32);
                let (a, b) = xy_to_upvp(cs.x_green, cs.y_green);
                gx = ((w - 1) as f32 * a) as i32;
                gy = (h - 1) - (((h - 1) as f32 * b) as i32);
                let (a, b) = xy_to_upvp(cs.x_blue, cs.y_blue);
                bx = ((w - 1) as f32 * a) as i32;
                by = (h - 1) - (((h - 1) as f32 * b) as i32);
            }
            UCS => {
                let (a, b) = xy_to_uv(cs.x_red, cs.y_red);
                rx = ((w - 1) as f32 * a) as i32;
                ry = (h - 1) - (((h - 1) as f32 * b) as i32);
                let (a, b) = xy_to_uv(cs.x_green, cs.y_green);
                gx = ((w - 1) as f32 * a) as i32;
                gy = (h - 1) - (((h - 1) as f32 * b) as i32);
                let (a, b) = xy_to_uv(cs.x_blue, cs.y_blue);
                bx = ((w - 1) as f32 * a) as i32;
                by = (h - 1) - (((h - 1) as f32 * b) as i32);
            }
            _ => {
                rx = ((w - 1) as f32 * cs.x_red) as i32;
                ry = (h - 1) - (((h - 1) as f32 * cs.y_red) as i32);
                gx = ((w - 1) as f32 * cs.x_green) as i32;
                gy = (h - 1) - (((h - 1) as f32 * cs.y_green) as i32);
                bx = ((w - 1) as f32 * cs.x_blue) as i32;
                by = (h - 1) - (((h - 1) as f32 * cs.y_blue) as i32);
            }
        }
        draw_rline(pixels, linesize, rx, ry, gx, gy);
        draw_rline(pixels, linesize, gx, gy, bx, by);
        draw_rline(pixels, linesize, bx, by, rx, ry);
    }
}

/// `vf_ciescope.c`.
pub struct CiescopeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `system` (0..9, default rec709 = 7).
    pub color_system: i32,
    /// `gamuts` flags (default 0).
    pub gamuts: u32,
    /// `size`/`s` (256..8192, default 512).
    pub size: i32,
    /// `showwhite` (default 0).
    pub show_white: bool,
    /// `corrgamma` (default 1).
    pub correct_gamma: bool,
    /// `cie` (0..2, default xyy).
    pub cie: i32,
    /// `intensity`/`i` (0..1, default 0.001).
    pub intensity: f32,
    /// `contrast` (0..1, default 0.75).
    pub contrast: f32,
    /// `fill` (default 1).
    pub fill: bool,
    /// `gamma` (0.1..6, default 2.6).
    pub igamma: f64,

    log2lin: Vec<f32>,
    i: [[f32; 3]; 3],
    m: [[f32; 3]; 3],
    background_pixels: Vec<u16>,
    background: bool,
    format: i32,
    out_format: i32,
    configured: bool,
}

impl CiescopeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            color_system: 7,
            gamuts: 0,
            size: 512,
            show_white: false,
            correct_gamma: true,
            cie: XYY,
            intensity: 0.001,
            contrast: 0.75,
            fill: true,
            igamma: 2.6,
            log2lin: Vec::new(),
            i: [[0.0; 3]; 3],
            m: [[0.0; 3]; 3],
            background_pixels: Vec::new(),
            background: false,
            format: -1,
            out_format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "system", "cie", "gamuts", "size", "intensity", "contrast", "corrgamma", "showwhite",
                "gamma", "fill",
            ],
            |key, val| {
                match key {
                    "system" => {
                        s.color_system = parse_int_named(
                            val,
                            &[
                                ("ntsc", 0),
                                ("470m", 0),
                                ("ebu", 1),
                                ("470bg", 1),
                                ("smpte", 2),
                                ("240m", 3),
                                ("apple", 4),
                                ("widergb", 5),
                                ("cie1931", 6),
                                ("hdtv", 7),
                                ("rec709", 7),
                                ("uhdtv", 8),
                                ("rec2020", 8),
                                ("dcip3", 9),
                            ],
                            0.0,
                            9.0,
                        )? as i32
                    }
                    "cie" => {
                        s.cie = parse_int_named(
                            val,
                            &[("xyy", 0), ("ucs", 1), ("luv", 2)],
                            0.0,
                            2.0,
                        )? as i32
                    }
                    "gamuts" => {
                        s.gamuts = parse_flags(
                            val,
                            &[
                                ("ntsc", 1 << 0),
                                ("470m", 1 << 0),
                                ("ebu", 1 << 1),
                                ("470bg", 1 << 1),
                                ("smpte", 1 << 2),
                                ("240m", 1 << 3),
                                ("apple", 1 << 4),
                                ("widergb", 1 << 5),
                                ("cie1931", 1 << 6),
                                ("hdtv", 1 << 7),
                                ("rec709", 1 << 7),
                                ("uhdtv", 1 << 8),
                                ("rec2020", 1 << 8),
                                ("dcip3", 1 << 9),
                            ],
                            0.0,
                            0xFFF as f64,
                        )? as u32
                    }
                    "size" | "s" => s.size = parse_int_opt(val, 256.0, 8192.0)? as i32,
                    "intensity" | "i" => s.intensity = parse_float_opt(val, 0.0, 1.0)?,
                    "contrast" => s.contrast = parse_float_opt(val, 0.0, 1.0)?,
                    "corrgamma" => s.correct_gamma = parse_bool_opt(val)?,
                    "showwhite" => s.show_white = parse_bool_opt(val)?,
                    "gamma" => s.igamma = parse_double_opt(val, 0.1, 6.0)?,
                    "fill" => s.fill = parse_bool_opt(val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `config_input()` (+ `config_output()` size bookkeeping).
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, CIESCOPE_IN_FORMATS) {
            return Err(EINVAL);
        }
        self.out_format = rustmpeg_util::pixfmt::av_pix_fmt_from_name(CIESCOPE_OUT_FORMAT)
            .ok_or(EINVAL)?;
        self.m = get_rgb2xyz_matrix(COLOR_SYSTEMS[self.color_system as usize]);
        self.i = invert_matrix3x3(&self.m);
        if self.format != link.format {
            self.log2lin = vec![0.0; 65536];
            if named_in(&desc, &["xyz12le", "xyz12be"]) {
                for i in 0..65536 {
                    self.log2lin[i] =
                        (i as f64 / 65535.0).powf(self.igamma) as f32 * 65535.0;
                }
            }
        }
        self.format = link.format;
        self.background = false;
        self.background_pixels.clear();
        self.configured = true;
        Ok(())
    }

    /// One source pixel -> chromaticity (the `filter_*` callbacks).
    fn filter_pixel(&self, plane: &[u8], linesize: usize, x: usize, y: usize) -> (f32, f32) {
        let desc = av_pix_fmt_desc_get(self.format).expect("pixdesc");
        let p = y * linesize;
        if named_in(&desc, &["xyz12le", "xyz12be"]) {
            let o = p + x * 6;
            let lx = self.log2lin[u16::from_ne_bytes([plane[o], plane[o + 1]]) as usize];
            let ly = self.log2lin[u16::from_ne_bytes([plane[o + 2], plane[o + 3]]) as usize];
            let lz = self.log2lin[u16::from_ne_bytes([plane[o + 4], plane[o + 5]]) as usize];
            let mut sum = lx + ly + lz;
            if sum == 0.0 {
                sum = 1.0;
            }
            return (lx / sum, ly / sum);
        }
        let (r, g, b);
        if named_in(&desc, &["rgb24", "bgr24"]) {
            let o = p + x * 3;
            let scale = 1.0f32 / 255.0;
            r = (f32::from(plane[o]) + 0.01) * scale;
            g = (f32::from(plane[o + 1]) + 0.01) * scale;
            b = (f32::from(plane[o + 2]) + 0.01) * scale;
        } else if named_in(&desc, &["rgba", "bgra", "argb", "abgr"]) {
            let o = p + x * 4;
            let scale = 1.0f32 / 255.0;
            r = (f32::from(plane[o]) + 0.01) * scale;
            g = (f32::from(plane[o + 1]) + 0.01) * scale;
            b = (f32::from(plane[o + 2]) + 0.01) * scale;
        } else if named_in(&desc, &["rgb48le", "rgb48be"]) {
            let o = p + x * 6;
            let scale = 1.0f32 / 65535.0;
            r = (f32::from(u16::from_ne_bytes([plane[o], plane[o + 1]])) + 0.01) * scale;
            g = (f32::from(u16::from_ne_bytes([plane[o + 2], plane[o + 3]])) + 0.01) * scale;
            b = (f32::from(u16::from_ne_bytes([plane[o + 4], plane[o + 5]])) + 0.01) * scale;
        } else {
            let o = p + x * 8;
            let scale = 1.0f32 / 65535.0;
            r = (f32::from(u16::from_ne_bytes([plane[o], plane[o + 1]])) + 0.01) * scale;
            g = (f32::from(u16::from_ne_bytes([plane[o + 2], plane[o + 3]])) + 0.01) * scale;
            b = (f32::from(u16::from_ne_bytes([plane[o + 4], plane[o + 5]])) + 0.01) * scale;
        }
        rgb_to_xy(&self.m, r, g, b)
    }

    /// `draw_background()`.
    fn draw_background(&mut self) {
        let size = self.size;
        let linesize = size * 4;
        let mut pixels = vec![0u16; (linesize * size) as usize];
        tongue_outline(&mut pixels, linesize, size, size, 65535, self.cie);
        if self.fill {
            let cs = COLOR_SYSTEMS[self.color_system as usize];
            fill_in_tongue(&mut pixels, linesize, size, size, 65535, &cs, &self.i, self.cie,
                           self.correct_gamma, self.contrast);
        }
        self.background_pixels = pixels;
        self.background = true;
    }
}

impl FilterInstance for CiescopeFilter {
    fn name(&self) -> &str {
        "ciescope"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        let mut v = Vec::new();
        for name in CIESCOPE_IN_FORMATS {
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
        let w = self.size;
        let h = self.size;
        let mut out = alloc_video_frame(self.out_format, w, h)?;
        out.pts = frame.pts;
        out.duration = frame.duration;

        if !self.background {
            self.draw_background();
        }

        let linesize = out.linesize[0].max(0) as usize / 2;
        {
            let dst = out.plane_mut(0);
            for y in 0..h as usize {
                for k in 0..(w as usize * 4) {
                    let b = (y * linesize + k) * 2;
                    dst[b] = 0;
                    dst[b + 1] = 0;
                }
            }
        }

        let intensity = (self.intensity * 65535.0) as i32;
        let w_1 = w - 1;
        let h_1 = h - 1;

        {
            let src_plane = frame.plane(0);
            let src_ls = frame.linesize[0].max(0) as usize;
            let dst = out.plane_mut(0);

            for y in 0..frame.height.max(0) as usize {
                for x in 0..frame.width.max(0) as usize {
                    let (mut cx, mut cy) = self.filter_pixel(src_plane, src_ls, x, y);

                    match self.cie {
                        LUV => {
                            let (up, vp) = xy_to_upvp(cx, cy);
                            cx = up;
                            cy = vp;
                        }
                        UCS => {
                            let (u, v) = xy_to_uv(cx, cy);
                            cx = u;
                            cy = v;
                        }
                        _ => {}
                    }

                    let wx = (w_1 as f32 * cx) as i32;
                    let wy = (h_1 as f32 - h_1 as f32 * cy) as i32;

                    if wx < 0 || wx >= w || wy < 0 || wy >= h {
                        continue;
                    }

                    let pos = (wy as usize * linesize + wx as usize * 4) * 2;
                    let r = i32::from(u16::from_ne_bytes([dst[pos], dst[pos + 1]])) + intensity;
                    let g = i32::from(u16::from_ne_bytes([dst[pos + 2], dst[pos + 3]])) + intensity;
                    let b = i32::from(u16::from_ne_bytes([dst[pos + 4], dst[pos + 5]])) + intensity;

                    let vals = [r.min(65535) as u16, g.min(65535) as u16, b.min(65535) as u16, 65535];
                    for (k, v) in vals.iter().enumerate() {
                        let bb = v.to_ne_bytes();
                        dst[pos + 2 * k] = bb[0];
                        dst[pos + 2 * k + 1] = bb[1];
                    }
                }
            }
        }

        // Copy the background wherever the plotted pixel left alpha == 0.
        {
            let dst = out.plane_mut(0);
            let bg = &self.background_pixels;
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let idx = y * linesize + x * 4;
                    let alpha = u16::from_ne_bytes([dst[(idx + 3) * 2], dst[(idx + 3) * 2 + 1]]);
                    if alpha == 0 {
                        for k in 0..4 {
                            let v = bg[idx + k].to_ne_bytes();
                            dst[(idx + k) * 2] = v[0];
                            dst[(idx + k) * 2 + 1] = v[1];
                        }
                    }
                }
            }
        }

        // Work on the u16 view of the output through byte helpers.
        let mut pixels: Vec<u16> = {
            let dst = out.plane(0);
            let mut v = vec![0u16; linesize * h as usize];
            for (i, p) in v.iter_mut().enumerate() {
                *p = u16::from_ne_bytes([dst[2 * i], dst[2 * i + 1]]);
            }
            v
        };

        if self.show_white {
            plot_white_point(&mut pixels, linesize as i32, w, h, 65535, self.color_system,
                             self.cie);
        }
        plot_gamuts(&mut pixels, linesize as i32, w, h, self.cie, self.gamuts);

        {
            let dst = out.plane_mut(0);
            for (i, p) in pixels.iter().enumerate() {
                let b = p.to_ne_bytes();
                dst[2 * i] = b[0];
                dst[2 * i + 1] = b[1];
            }
        }

        Ok(out)
    }
}

// ------------------------------------------------------------- factory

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
        "hsvkey" => Ok(HsvKeyFilter::parse(args)? as Box<dyn FilterInstance>),
        "hsvhold" => Ok(HsvKeyFilter::parse_hold(args)? as Box<dyn FilterInstance>),
        "vaguedenoiser" => Ok(VagueDenoiserFilter::parse(args)? as Box<dyn FilterInstance>),
        "deshake" => Ok(DeshakeFilter::parse(args)? as Box<dyn FilterInstance>),
        "ciescope" => Ok(CiescopeFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

// ------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hsvkey_parse() {
        let f = HsvKeyFilter::parse("hue=90:sat=0.5:val=0.25:similarity=0.1:blend=0.5").unwrap();
        assert_eq!(f.hue_opt, 90.0);
        assert_eq!(f.sat, 0.5);
        assert_eq!(f.val, 0.25);
        assert_eq!(f.similarity, 0.1);
        assert_eq!(f.blend, 0.5);
        let f = HsvKeyFilter::parse("10:0.2:0.3").unwrap();
        assert_eq!(f.hue_opt, 10.0);
        assert_eq!(f.sat, 0.2);
        assert_eq!(f.val, 0.3);
        assert!(HsvKeyFilter::parse("hue=361").is_err());
        assert!(HsvKeyFilter::parse("sat=-2").is_err());
        assert!(HsvKeyFilter::parse("similarity=0").is_err());
        assert!(HsvKeyFilter::parse("nope=1").is_err());
    }

    #[test]
    fn vaguedenoiser_parse() {
        let f = VagueDenoiserFilter::parse(
            "threshold=4.5:method=soft:nsteps=3:percent=50:planes=6:type=bayes",
        )
        .unwrap();
        assert_eq!(f.threshold, 4.5);
        assert_eq!(f.method, VagueMethod::Soft);
        assert_eq!(f.nsteps_opt, 3);
        assert_eq!(f.percent, 50.0);
        assert_eq!(f.planes, 6);
        assert_eq!(f.type_, VagueType::Bayes);
        let f = VagueDenoiserFilter::parse("1:hard:2:10:1:universal").unwrap();
        assert_eq!(f.threshold, 1.0);
        assert_eq!(f.method, VagueMethod::Hard);
        assert_eq!(f.nsteps_opt, 2);
        assert_eq!(f.type_, VagueType::Universal);
        assert!(VagueDenoiserFilter::parse("method=garrote2").is_err());
        assert!(VagueDenoiserFilter::parse("nsteps=0").is_err());
        assert!(VagueDenoiserFilter::parse("nsteps=33").is_err());
        assert!(VagueDenoiserFilter::parse("planes=16").is_err());
        assert!(VagueDenoiserFilter::parse("threshold=-1").is_err());
    }

    #[test]
    fn deshake_parse() {
        let f = DeshakeFilter::parse("").unwrap();
        assert_eq!((f.rx, f.ry, f.edge, f.blocksize, f.contrast, f.search), (16, 16, 3, 4, 125, 0));
        let f = DeshakeFilter::parse("edge=clamp:search=less:blocksize=32:contrast=200").unwrap();
        assert_eq!(f.edge, 2);
        assert_eq!(f.search, 1);
        assert_eq!(f.blocksize, 16);
        assert_eq!(f.contrast, 200);
        let f = DeshakeFilter::parse("x=32:y=0:w=64:h=64").unwrap();
        assert_eq!((f.cx, f.cy, f.cw, f.ch), (32, 0, 64, 64));
        // rx is quadword aligned in the C init check.
        assert_eq!(
            DeshakeFilter::parse("rx=8").err(),
            Some(rustmpeg_util::error::AVERROR_PATCHWELCOME)
        );
        assert!(DeshakeFilter::parse("ry=65").is_err());
        assert!(DeshakeFilter::parse("edge=nope").is_err());
        assert!(DeshakeFilter::parse("search=2").is_err());
        assert!(DeshakeFilter::parse("blocksize=3").is_err());
    }

    #[test]
    fn ciescope_parse() {
        let f = CiescopeFilter::parse("").unwrap();
        assert_eq!((f.color_system, f.cie, f.size), (7, 0, 512));
        assert_eq!((f.intensity, f.contrast, f.igamma), (0.001, 0.75, 2.6));
        assert!(f.fill && f.correct_gamma && !f.show_white);
        let f = CiescopeFilter::parse(
            "system=dcip3:cie=luv:gamuts=ntsc+rec2020:s=256:i=0.5:contrast=0.25:corrgamma=0:showwhite=1:gamma=3:fill=0",
        )
        .unwrap();
        assert_eq!(f.color_system, 9);
        assert_eq!(f.cie, 2);
        assert_eq!(f.gamuts, (1 << 0) | (1 << 8));
        assert_eq!(f.size, 256);
        assert_eq!(f.intensity, 0.5);
        assert_eq!(f.contrast, 0.25);
        assert!(!f.correct_gamma);
        assert!(f.show_white);
        assert_eq!(f.igamma, 3.0);
        assert!(!f.fill);
        assert!(CiescopeFilter::parse("size=255").is_err());
        assert!(CiescopeFilter::parse("system=10").is_err());
        assert!(CiescopeFilter::parse("cie=3").is_err());
        assert!(CiescopeFilter::parse("gamma=0.05").is_err());
        assert!(CiescopeFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn format_lists() {
        let d = rustmpeg_util::av_pix_fmt_desc_get(rustmpeg_util::pixfmt::AV_PIX_FMT_YUVA420P)
            .unwrap();
        assert!(named_in(&d, HSVKEY_FORMATS8));
        let d = rustmpeg_util::av_pix_fmt_desc_get(rustmpeg_util::pixfmt::av_pix_fmt_from_name("yuva420p10le").unwrap())
            .unwrap();
        assert!(check_depth8(&d).is_err());
        let f = create_filter("hsvhold=hue=10").unwrap();
        assert_eq!(f.name(), "hsvhold");
        let f = create_filter("vaguedenoiser").unwrap();
        assert_eq!(f.name(), "vaguedenoiser");
        assert!(create_filter("nope").is_err());
    }
}
