//! Filter batch 11: convolution, colormatrix, deband, bilateral and
//! chromashift (wave-61).
//!
//! Clean-room ports of `libavfilter/vf_convolution.c`,
//! `libavfilter/vf_colormatrix.c`, `libavfilter/vf_deband.c`,
//! `libavfilter/vf_bilateral.c` and `libavfilter/vf_chromashift.c` against
//! FFmpeg `release/9.1`.
//!
//! The filters are exposed through [`create_filter`] in this module (the
//! module itself is registered in `lib.rs`; the shared factory in
//! `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `convolution` (and the operators defined in the same C file:
//!   `prewitt`, `sobel`, `roberts`, `kirsch`, `scharr`):
//!   - convolution: `0m`..`3m` (string, default `"0 0 0 0 1 0 0 0 0"`),
//!     `0rdiv`..`3rdiv` (float, default 0, range 0..`INT_MAX`),
//!     `0bias`..`3bias` (float, default 0, range 0..`INT_MAX`),
//!     `0mode`..`3mode` (int, default `square`, range 0..2, named
//!     `square`/`row`/`column`).
//!   - operators: `planes` (int, default 15, 0..15), `scale` (float,
//!     default 1, 0..65535), `delta` (float, default 0, -65535..65535).
//!   Positional shorthand is the AVOption declaration order with aliases
//!   skipped (`ff_filter_opt_parse`): 16 values for convolution
//!   (`0m 1m 2m 3m 0rdiv .. 3mode`), 3 for the operators
//!   (`planes scale delta`).
//! * `colormatrix` — `src` (int, default -1 = none, -1..4), `dst` (int,
//!   default -1 = none, -1..4), unit `color_mode` with named constants
//!   `bt709` (0), `fcc` (1), `bt601` (2), `bt470` (2), `bt470bg` (2),
//!   `smpte170m` (2), `smpte240m` (3), `bt2020` (4). `dst` must be set and
//!   `src != dst` (`init`).
//! * `deband` — `1thr`..`4thr` (float, default 0.02, 0.00003..0.5),
//!   `range`/`r` (int, default 16, full int range), `direction`/`d` (float,
//!   default 2π, -2π..2π), `blur`/`b` (bool, default 1), `coupling`/`c`
//!   (bool, default 0). Positional: `1thr 2thr 3thr 4thr range direction
//!   blur coupling`.
//! * `bilateral` — `sigmaS` (float, default 0.1, 0..512), `sigmaR`
//!   (float, default 0.1, 0..1), `planes` (int, default 1, 0..0xF).
//! * `chromashift` (and `rgbashift` from the same file) — chromashift:
//!   `cbh`, `cbv`, `crh`, `crv` (int, default 0, -255..255), `edge` (int,
//!   default `smear`, 0..1, named `smear`/`wrap`); rgbashift: `rh`, `rv`,
//!   `gh`, `gv`, `bh`, `bv`, `ah`, `av` (same range) plus `edge`.
//!
//! # Port notes / limits
//!
//! * 8-bit paths only (one byte per sample, native endian). Every filter here
//!   also has 9..16-bit (and, for convolution's `filter16_*` variants,
//!   `uint16_t`) template instantiations upstream: `convolution`'s
//!   `filter16_3x3`/`filter16_5x5`/`filter16_7x7`/`filter16_row`/
//!   `filter16_column` and the 16-bit operator filters, `deband`'s
//!   `deband_16_c`/`deband_16_coupling_c`, `bilateral`'s `_word` macros,
//!   `chromashift`'s `smear_slice16`/`wrap_slice16`/`rgba*_slice16`. Those
//!   formats appear in the upstream `pix_fmts` lists but are rejected at
//!   configure time here. `colormatrix` has no higher-depth paths (its list
//!   is 8-bit only).
//! * Runtime option updates (`process_command`) are not exposed by this
//!   crate's filter API; `deband`'s coupling-vs-subsampling re-check is done
//!   at configure time.
//! * `convolution`: the matrix string is tokenised exactly like
//!   `av_strtok(p, " |")` + `sscanf("%d")` (a token that does not parse keeps
//!   the previous matrix entry). All four planes are parsed even when the
//!   frame has fewer planes. Frames are processed as a single slice job.
//! * `colormatrix`: `AVFrame` in this crate has no `colorspace` field, so the
//!   `src = none` fallback (`in->colorspace`) is fed from
//!   [`ColorMatrixFilter::set_input_colorspace`] (default
//!   `AVCOL_SPC_UNSPECIFIED`, which is the C error path); the destination
//!   colorspace the C writes to the output frame is exposed through
//!   [`ColorMatrixFilter::out_colorspace`]. For odd dimensions the C
//!   luma loops write one column/row past the plane; the port guards those
//!   writes (oracle fixtures are even sized).
//! * `deband`: the random offset field uses `sinf`/`cosf`/`floorf` like the
//!   C, so byte-exactness against a given libm build depends on those
//!   functions; positions are ints (float results truncated toward zero).
//!   The port runs a single slice job (upstream output is slice-independent).
//! * `bilateral`: the float pipeline (`expf`, `sqrtf`, per-pixel accumulated
//!   factors) is ported literally, including the `lrintf` output conversion
//!   (round to nearest even). Single slice job.
//! * `chromashift`: for YUV formats the C leaves the alpha plane of YUVA
//!   formats untouched (uninitialised output buffer); the port copies it
//!   unchanged instead. `rgbashift`'s alpha vertical shift uses `x` in the C
//!   wrap path (a bug) and the port keeps that. Single slice job.
//! * `av_clip`, `av_clip_uint8` come from `rustmpeg-util`; `avpriv_mirror`
//!   is reimplemented here from `libavutil/internal.h`.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_clip, av_clip_uint8, av_pix_fmt_count_planes, av_pix_fmt_desc_get, AVBuffer, AVFrame,
    PixDesc,
};

const EINVAL: i32 = -22;

// ------------------------------------------------------------------ args
//
// Filter argument syntax shared with the other batches: `key=value` pairs
// separated by ':', quoted values, and the AVOption positional shorthand
// (`ff_filter_opt_parse`/`av_opt_set_from_string`).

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

/// `key=value`, split on the first '=' outside quotes. Unlike the earlier
/// batches the key may start with a digit: convolution's options are named
/// `0m`..`3mode`.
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
                        .next()
                        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
                    && key.chars().all(|c| {
                        c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '/' || c == '.'
                    });
                if valid {
                    return Some((key.to_string(), strip_quotes(&seg[i + 1..])));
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

fn parse_i32(s: &str) -> Result<i32, i32> {
    strip_quotes(s).trim().parse::<i32>().map_err(|_| EINVAL)
}

fn parse_bool(s: &str) -> Result<bool, i32> {
    match strip_quotes(s).trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(EINVAL),
    }
}

/// Walk `args` segment by segment with the exact `ff_filter_opt_parse`
/// shorthand rules: the next non-const, distinct-offset AVOption is the
/// shorthand for a bare segment; once an explicit `key=value` segment is
/// seen all remaining shorthand is rejected.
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
        let (key, val) = match segment_kv(&seg) {
            Some((k, v)) => {
                no_more_shorthand = true;
                (k, v)
            }
            None => {
                if no_more_shorthand {
                    return Err(EINVAL);
                }
                let k = *positional.get(pos).ok_or(EINVAL)?;
                pos += 1;
                (k.to_string(), strip_quotes(&seg))
            }
        };
        set(&key, &val)?;
    }
    Ok(())
}

// ------------------------------------------------------- video plumbing

fn is_alpha_plane(d: &PixDesc, p: usize) -> bool {
    d.nb_components >= 4 && d.comp[3].plane as usize == p
}

fn plane_dims(d: &PixDesc, w: i32, h: i32, p: usize) -> (usize, usize) {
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

/// Byte step between horizontally adjacent elements of plane `p`.
fn plane_step(d: &PixDesc, p: usize) -> usize {
    let mut step = 1usize;
    for i in 0..d.nb_components.max(0) as usize {
        if d.comp[i].plane as usize == p {
            step = step.max(d.comp[i].step as usize);
        }
    }
    step
}

/// Validated view of one source plane.
struct VPlane<'a> {
    data: &'a [u8],
    linesize: usize,
    pw: usize,
    ph: usize,
    step: usize,
    /// Bytes in one active row of this plane (`av_image_fill_linesizes`).
    row: usize,
}

fn get_plane<'a>(f: &'a AVFrame, p: usize, d: &PixDesc) -> Result<VPlane<'a>, i32> {
    if f.width <= 0 || f.height <= 0 || p >= 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let (pw, ph) = plane_dims(d, f.width, f.height, p);
    let step = plane_step(d, p);
    // `av_image_get_linesize`: packed formats (e.g. uyvy422) have more
    // components per pixel than bytes per pixel, so pw * step is not the
    // row size.
    let linesizes = rustmpeg_util::av_image_fill_linesizes(f.format, f.width)
        .map_err(|_| AVERROR_INVALIDDATA)?;
    let row = linesizes[p] as usize;
    let ls_raw = f.linesize[p];
    if ls_raw < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let linesize = if ls_raw == 0 { row } else { ls_raw as usize };
    if linesize < row || f.buf[p].is_none() {
        return Err(AVERROR_INVALIDDATA);
    }
    let data = f.plane(p);
    let need = if ph == 0 {
        0
    } else {
        (ph - 1)
            .checked_mul(linesize)
            .and_then(|v| v.checked_add(row))
            .ok_or(AVERROR_INVALIDDATA)?
    };
    if data.len() < need {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(VPlane {
        data,
        linesize,
        pw,
        ph,
        step,
        row,
    })
}

fn make_video_output(
    src: &AVFrame,
    w: i32,
    h: i32,
    planes: Vec<Vec<u8>>,
    linesizes: &[i32],
) -> AVFrame {
    let mut out = AVFrame::new();
    out.width = w;
    out.height = h;
    out.format = src.format;
    out.pts = src.pts;
    out.pkt_duration = src.pkt_duration;
    out.time_base = src.time_base;
    out.flags = src.flags;
    out.channel_layout = src.channel_layout;
    out.sample_rate = src.sample_rate;
    out.channels = src.channels;
    out.nb_samples = src.nb_samples;
    for (i, buf) in planes.into_iter().enumerate() {
        if i >= 8 {
            break;
        }
        out.linesize[i] = linesizes.get(i).copied().unwrap_or(0);
        out.buf[i] = Some(AVBuffer::from_bytes(&buf));
    }
    out
}

/// 8-bit sample formats only (one byte per sample, no big-endian).
fn check_depth8(d: &PixDesc) -> Result<(), i32> {
    if d.comp[0].depth != 8 || d.flags & AV_PIX_FMT_FLAG_BE != 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Membership in an upstream `pix_fmts[]` list, by descriptor name (the
/// shared util crate does not re-export every `AV_PIX_FMT_*` constant).
fn named_in(d: &PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

/// `AV_CEIL_RSHIFT` (libavutil/common.h).
fn ceil_rshift(a: i32, b: i32) -> i32 {
    if a < 0 {
        -((-a) >> b)
    } else {
        (a + (1 << b) - 1) >> b
    }
}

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

// ================================================================ convolution

const MATRIX_SQUARE: i32 = 0;
const MATRIX_ROW: i32 = 1;
const MATRIX_COLUMN: i32 = 2;
const MATRIX_NBMODES: i32 = 3;

const DEFAULT_MATRIX: &str = "0 0 0 0 1 0 0 0 0";

const SAME_3X3: [i32; 9] = [0, 0, 0, 0, 1, 0, 0, 0, 0];
const SAME_5X5: [i32; 25] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];
const SAME_7X7: [i32; 49] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// 8-bit entries of the `pix_fmts[]` list shared by convolution and the
/// operators (the 9..16-bit entries are rejected by the depth check).
const CONVOLUTION_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

/// Which `vf_convolution.c` filter this instance is.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ConvKind {
    Convolution,
    Prewitt,
    Roberts,
    Sobel,
    Kirsch,
    Scharr,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConvSetup {
    X3,
    X5,
    X7,
    Row,
    Column,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConvFn {
    F3,
    F5,
    F7,
    Row,
    Column,
    Prewitt,
    Roberts,
    Sobel,
    Kirsch,
    Scharr,
}

/// `vf_convolution.c` convolution plus the operators defined in the same
/// file (prewitt/sobel/roberts/kirsch/scharr).
pub struct ConvolutionFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    kind: ConvKind,
    pub matrix_str: [String; 4],
    pub user_rdiv: [f32; 4],
    pub bias: [f32; 4],
    pub mode: [i32; 4],
    pub planes: i32,
    pub scale: f32,
    pub delta: f32,
    active_mode: [i32; 4],
    pub rdiv: [f32; 4],
    size: [i32; 4],
    matrix: [[i32; 49]; 4],
    pub matrix_length: [i32; 4],
    copy: [bool; 4],
    setup: [ConvSetup; 4],
    filt: [ConvFn; 4],
    depth: i32,
    max: i32,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    nb_planes: usize,
    format: i32,
    configured: bool,
}

impl ConvolutionFilter {
    pub fn parse(args: &str, kind: ConvKind) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            kind,
            matrix_str: std::array::from_fn(|_| DEFAULT_MATRIX.to_string()),
            user_rdiv: [0.0; 4],
            bias: [0.0; 4],
            mode: [MATRIX_SQUARE; 4],
            planes: 15,
            scale: 1.0,
            delta: 0.0,
            active_mode: [MATRIX_SQUARE; 4],
            rdiv: [0.0; 4],
            size: [0; 4],
            matrix: [[0; 49]; 4],
            matrix_length: [0; 4],
            copy: [false; 4],
            setup: [ConvSetup::X3; 4],
            filt: [ConvFn::F3; 4],
            depth: 8,
            max: 255,
            planewidth: [0; 4],
            planeheight: [0; 4],
            nb_planes: 0,
            format: -1,
            configured: false,
        });
        match kind {
            ConvKind::Convolution => {
                const POSITIONAL: [&str; 16] = [
                    "0m", "1m", "2m", "3m", "0rdiv", "1rdiv", "2rdiv", "3rdiv", "0bias", "1bias",
                    "2bias", "3bias", "0mode", "1mode", "2mode", "3mode",
                ];
                walk_opts(args, &POSITIONAL, |key, val| {
                    if let Some(rest) = key.strip_prefix("0m") {
                        let _ = rest;
                    }
                    match key {
                        "0m" | "1m" | "2m" | "3m" => {
                            let i = (key.as_bytes()[0] - b'0') as usize;
                            s.matrix_str[i] = val.to_string();
                        }
                        "0rdiv" | "1rdiv" | "2rdiv" | "3rdiv" => {
                            let i = (key.as_bytes()[0] - b'0') as usize;
                            let v = parse_f64(val)?;
                            if !(0.0..=i32::MAX as f64).contains(&v) {
                                return Err(EINVAL);
                            }
                            s.user_rdiv[i] = v as f32;
                        }
                        "0bias" | "1bias" | "2bias" | "3bias" => {
                            let i = (key.as_bytes()[0] - b'0') as usize;
                            let v = parse_f64(val)?;
                            if !(0.0..=i32::MAX as f64).contains(&v) {
                                return Err(EINVAL);
                            }
                            s.bias[i] = v as f32;
                        }
                        "0mode" | "1mode" | "2mode" | "3mode" => {
                            let i = (key.as_bytes()[0] - b'0') as usize;
                            let v = parse_matrix_mode(val)?;
                            s.mode[i] = v;
                        }
                        _ => return Err(EINVAL),
                    }
                    Ok(())
                })?;
            }
            _ => {
                walk_opts(args, &["planes", "scale", "delta"], |key, val| {
                    match key {
                        "planes" => {
                            let v = parse_i32(val)?;
                            if !(0..=15).contains(&v) {
                                return Err(EINVAL);
                            }
                            s.planes = v;
                        }
                        "scale" => {
                            let v = parse_f64(val)?;
                            if !(0.0..=65535.0).contains(&v) {
                                return Err(EINVAL);
                            }
                            s.scale = v as f32;
                        }
                        "delta" => {
                            let v = parse_f64(val)?;
                            if !(-65535.0..=65535.0).contains(&v) {
                                return Err(EINVAL);
                            }
                            s.delta = v as f32;
                        }
                        _ => return Err(EINVAL),
                    }
                    Ok(())
                })?;
            }
        }
        Ok(s)
    }

    /// `param_init` from `vf_convolution.c` (single-slice, 8-bit).
    fn param_init(&mut self) -> Result<(), i32> {
        if self.kind == ConvKind::Convolution {
            for i in 0..4 {
                let mut matrix = self.matrix[i];
                let (len, mut sum) = parse_matrix(&self.matrix_str[i], &mut matrix);
                self.matrix[i] = matrix;
                self.matrix_length[i] = len as i32;
                self.rdiv[i] = self.user_rdiv[i];
                if len % 2 == 0 {
                    return Err(EINVAL);
                }
                match self.mode[i] {
                    MATRIX_ROW => {
                        self.copy[i] = false;
                        self.filt[i] = ConvFn::Row;
                        self.setup[i] = ConvSetup::Row;
                        self.size[i] = len as i32;
                    }
                    MATRIX_COLUMN => {
                        self.copy[i] = false;
                        self.filt[i] = ConvFn::Column;
                        self.setup[i] = ConvSetup::Column;
                        self.size[i] = len as i32;
                    }
                    _ => match len {
                        9 => {
                            self.size[i] = 3;
                            self.filt[i] = ConvFn::F3;
                            self.copy[i] = matrix[..9] == SAME_3X3;
                            self.setup[i] = ConvSetup::X3;
                        }
                        25 => {
                            self.size[i] = 5;
                            self.filt[i] = ConvFn::F5;
                            self.copy[i] = matrix[..25] == SAME_5X5;
                            self.setup[i] = ConvSetup::X5;
                        }
                        49 => {
                            self.size[i] = 7;
                            self.filt[i] = ConvFn::F7;
                            self.copy[i] = matrix[..49] == SAME_7X7;
                            self.setup[i] = ConvSetup::X7;
                        }
                        _ => return Err(EINVAL),
                    },
                }
                self.active_mode[i] = self.mode[i];
                if sum == 0.0 {
                    sum = 1.0;
                }
                if self.rdiv[i] == 0.0 {
                    self.rdiv[i] = (1.0f64 / sum as f64) as f32;
                }
                if self.copy[i] && (self.rdiv[i] != 1.0 || self.bias[i] != 0.0) {
                    self.copy[i] = false;
                }
            }
        } else {
            for i in 0..4 {
                self.filt[i] = match self.kind {
                    ConvKind::Prewitt => ConvFn::Prewitt,
                    ConvKind::Roberts => ConvFn::Roberts,
                    ConvKind::Sobel => ConvFn::Sobel,
                    ConvKind::Kirsch => ConvFn::Kirsch,
                    ConvKind::Scharr => ConvFn::Scharr,
                    ConvKind::Convolution => unreachable!(),
                };
                self.copy[i] = (1 << i) & self.planes == 0;
                self.size[i] = 3;
                self.setup[i] = ConvSetup::X3;
                self.rdiv[i] = self.scale;
                self.bias[i] = self.delta;
            }
        }
        Ok(())
    }

    fn setup_offsets(
        &self,
        plane: usize,
        c: &mut [usize; 49],
        stride: usize,
        x: usize,
        width: usize,
        y: usize,
        height: usize,
    ) {
        let radius = self.size[plane] / 2;
        match self.setup[plane] {
            ConvSetup::X3 => {
                for i in 0..9 {
                    let xoff = avpriv_mirror(x as i32 + (i % 3) as i32 - 1, width as i32 - 1);
                    let yoff = avpriv_mirror(y as i32 + (i / 3) as i32 - 1, height as i32 - 1);
                    c[i] = xoff as usize + yoff as usize * stride;
                }
            }
            ConvSetup::X5 => {
                for i in 0..25 {
                    let xoff = avpriv_mirror(x as i32 + (i % 5) as i32 - 2, width as i32 - 1);
                    let yoff = avpriv_mirror(y as i32 + (i / 5) as i32 - 2, height as i32 - 1);
                    c[i] = xoff as usize + yoff as usize * stride;
                }
            }
            ConvSetup::X7 => {
                for i in 0..49 {
                    let xoff = avpriv_mirror(x as i32 + (i % 7) as i32 - 3, width as i32 - 1);
                    let yoff = avpriv_mirror(y as i32 + (i / 7) as i32 - 3, height as i32 - 1);
                    c[i] = xoff as usize + yoff as usize * stride;
                }
            }
            ConvSetup::Row => {
                for i in 0..(radius * 2 + 1) as usize {
                    let xoff = avpriv_mirror(x as i32 + i as i32 - radius, width as i32 - 1);
                    c[i] = xoff as usize + y * stride;
                }
            }
            ConvSetup::Column => {
                for i in 0..(radius * 2 + 1) as usize {
                    let xoff = avpriv_mirror(x as i32 + i as i32 - radius, height as i32 - 1);
                    c[i] = y + xoff as usize * stride;
                }
            }
        }
    }

    fn conv_clip(&self, plane: usize, sum: i32) -> u8 {
        av_clip_uint8(((sum as f32) * self.rdiv[plane] + self.bias[plane] + 0.5) as i32)
    }

    /// `filter_3x3` / `filter_5x5` / `filter_7x7` (8-bit).
    fn filter_square(&self, plane: usize, src: &[u8], dst: &mut [u8], c: &[usize; 49], n: usize) {
        let m = &self.matrix[plane];
        let count = match self.filt[plane] {
            ConvFn::F5 => 25,
            ConvFn::F7 => 49,
            _ => 9,
        };
        for x in 0..n {
            let mut sum: u32 = 0;
            for i in 0..count {
                sum = sum.wrapping_add((src[c[i] + x] as u32).wrapping_mul(m[i] as u32));
            }
            dst[x] = self.conv_clip(plane, sum as i32);
        }
    }

    /// `filter_row` (8-bit).
    fn filter_row(&self, plane: usize, src: &[u8], dst: &mut [u8], c: &[usize; 49], n: usize) {
        let m = &self.matrix[plane];
        let count = (self.size[plane] / 2 * 2 + 1) as usize;
        for x in 0..n {
            let mut sum: u32 = 0;
            for i in 0..count {
                sum = sum.wrapping_add((src[c[i] + x] as u32).wrapping_mul(m[i] as u32));
            }
            dst[x] = self.conv_clip(plane, sum as i32);
        }
    }

    /// `filter_column` (8-bit): `height` block rows, each up to 16 columns.
    fn filter_column(
        &self,
        plane: usize,
        src: &[u8],
        dst: &mut [u8],
        c: &[usize; 49],
        height: usize,
        size: usize,
        stride: usize,
        dstride: usize,
    ) {
        let m = &self.matrix[plane];
        let radius = self.size[plane] / 2;
        let count = (radius * 2 + 1) as usize;
        let width = size.min(16);
        for yy in 0..height {
            for off16 in 0..width {
                let mut sum: u32 = 0;
                for i in 0..count {
                    sum = sum.wrapping_add(
                        (src[c[i] + yy * stride + off16] as u32).wrapping_mul(m[i] as u32),
                    );
                }
                dst[yy * dstride + off16] = self.conv_clip(plane, sum as i32);
            }
        }
    }

    /// `filter_prewitt` (8-bit).
    fn filter_prewitt(&self, plane: usize, src: &[u8], dst: &mut [u8], c: &[usize; 49], n: usize) {
        for x in 0..n {
            let suma = (src[c[0] + x] as i32 * -1
                + src[c[1] + x] as i32 * -1
                + src[c[2] + x] as i32 * -1
                + src[c[6] + x] as i32
                + src[c[7] + x] as i32
                + src[c[8] + x] as i32) as f32;
            let sumb = (src[c[0] + x] as i32 * -1
                + src[c[2] + x] as i32
                + src[c[3] + x] as i32 * -1
                + src[c[5] + x] as i32
                + src[c[6] + x] as i32 * -1
                + src[c[8] + x] as i32) as f32;
            let v = (suma * suma + sumb * sumb).sqrt() * self.rdiv[plane] + self.bias[plane];
            dst[x] = av_clip_uint8(v as i32);
        }
    }

    /// `filter_roberts` (8-bit).
    fn filter_roberts(&self, plane: usize, src: &[u8], dst: &mut [u8], c: &[usize; 49], n: usize) {
        for x in 0..n {
            let suma = (src[c[0] + x] as i32 + src[c[1] + x] as i32 * -1) as f32;
            let sumb = (src[c[4] + x] as i32 + src[c[3] + x] as i32 * -1) as f32;
            let v = (suma * suma + sumb * sumb).sqrt() * self.rdiv[plane] + self.bias[plane];
            dst[x] = av_clip_uint8(v as i32);
        }
    }

    /// `filter_sobel` (from convolution.h, 8-bit).
    fn filter_sobel(&self, plane: usize, src: &[u8], dst: &mut [u8], c: &[usize; 49], n: usize) {
        for x in 0..n {
            let suma = (src[c[0] + x] as i32 * -1
                + src[c[1] + x] as i32 * -2
                + src[c[2] + x] as i32 * -1
                + src[c[6] + x] as i32
                + src[c[7] + x] as i32 * 2
                + src[c[8] + x] as i32) as f32;
            let sumb = (src[c[0] + x] as i32 * -1
                + src[c[2] + x] as i32
                + src[c[3] + x] as i32 * -2
                + src[c[5] + x] as i32 * 2
                + src[c[6] + x] as i32 * -1
                + src[c[8] + x] as i32) as f32;
            let v = (suma * suma + sumb * sumb).sqrt() * self.rdiv[plane] + self.bias[plane];
            dst[x] = av_clip_uint8(v as i32);
        }
    }

    /// `filter_kirsch` (8-bit).
    fn filter_kirsch(&self, plane: usize, src: &[u8], dst: &mut [u8], c: &[usize; 49], n: usize) {
        let s = |i: usize, x: usize| src[c[i] + x] as i32;
        for x in 0..n {
            let mut sum0 = s(0, x) * 5
                + s(1, x) * 5
                + s(2, x) * 5
                + s(3, x) * -3
                + s(5, x) * -3
                + s(6, x) * -3
                + s(7, x) * -3
                + s(8, x) * -3;
            let sum1 = s(0, x) * -3
                + s(1, x) * 5
                + s(2, x) * 5
                + s(3, x) * 5
                + s(5, x) * -3
                + s(6, x) * -3
                + s(7, x) * -3
                + s(8, x) * -3;
            let mut sum2 = s(0, x) * -3
                + s(1, x) * -3
                + s(2, x) * 5
                + s(3, x) * 5
                + s(5, x) * 5
                + s(6, x) * -3
                + s(7, x) * -3
                + s(8, x) * -3;
            let sum3 = s(0, x) * -3
                + s(1, x) * -3
                + s(2, x) * -3
                + s(3, x) * 5
                + s(5, x) * 5
                + s(6, x) * 5
                + s(7, x) * -3
                + s(8, x) * -3;
            let mut sum4 = s(0, x) * -3
                + s(1, x) * -3
                + s(2, x) * -3
                + s(3, x) * -3
                + s(5, x) * 5
                + s(6, x) * 5
                + s(7, x) * 5
                + s(8, x) * -3;
            let sum5 = s(0, x) * -3
                + s(1, x) * -3
                + s(2, x) * -3
                + s(3, x) * -3
                + s(5, x) * -3
                + s(6, x) * 5
                + s(7, x) * 5
                + s(8, x) * 5;
            let mut sum6 = s(0, x) * 5
                + s(1, x) * -3
                + s(2, x) * -3
                + s(3, x) * -3
                + s(5, x) * -3
                + s(6, x) * -3
                + s(7, x) * 5
                + s(8, x) * 5;
            let sum7 = s(0, x) * 5
                + s(1, x) * 5
                + s(2, x) * -3
                + s(3, x) * -3
                + s(5, x) * -3
                + s(6, x) * -3
                + s(7, x) * -3
                + s(8, x) * 5;
            sum0 = sum0.max(sum1);
            sum2 = sum2.max(sum3);
            sum4 = sum4.max(sum5);
            sum6 = sum6.max(sum7);
            sum0 = sum0.max(sum2);
            sum4 = sum4.max(sum6);
            sum0 = sum0.max(sum4);
            let v = sum0.abs() as f32 * self.rdiv[plane] + self.bias[plane];
            dst[x] = av_clip_uint8(v as i32);
        }
    }

    /// `filter_scharr` (8-bit).
    fn filter_scharr(&self, plane: usize, src: &[u8], dst: &mut [u8], c: &[usize; 49], n: usize) {
        for x in 0..n {
            let mut suma = (src[c[0] + x] as i32 * -47
                + src[c[1] + x] as i32 * -162
                + src[c[2] + x] as i32 * -47
                + src[c[6] + x] as i32 * 47
                + src[c[7] + x] as i32 * 162
                + src[c[8] + x] as i32 * 47) as f32;
            let mut sumb = (src[c[0] + x] as i32 * -47
                + src[c[2] + x] as i32 * 47
                + src[c[3] + x] as i32 * -162
                + src[c[5] + x] as i32 * 162
                + src[c[6] + x] as i32 * -47
                + src[c[8] + x] as i32 * 47) as f32;
            suma /= 256.0;
            sumb /= 256.0;
            let v = (suma * suma + sumb * sumb).sqrt() * self.rdiv[plane] + self.bias[plane];
            dst[x] = av_clip_uint8(v as i32);
        }
    }

    fn process_plane(
        &self,
        plane: usize,
        src: &[u8],
        stride: usize,
        dst: &mut [u8],
        dstride: usize,
        width: usize,
        height: usize,
    ) {
        let mode = self.active_mode[plane];
        let radius = (self.size[plane] / 2) as usize;
        let sizeh = if mode == MATRIX_COLUMN { width } else { height };
        let sizew = if mode == MATRIX_COLUMN { height } else { width };
        let slice_start = 0usize;
        let slice_end = sizeh;
        let mut c = [0usize; 49];

        if self.copy[plane] {
            for yy in 0..height {
                dst[yy * dstride..yy * dstride + width]
                    .copy_from_slice(&src[yy * stride..yy * stride + width]);
            }
            return;
        }

        let step = if mode == MATRIX_COLUMN { 16 } else { 1 };
        let mut drow = 0usize;
        let mut y = slice_start;
        while y < slice_end {
            let left = radius.min(sizew);
            let right = left.max(sizew - radius);

            for x in 0..left {
                let xo = if mode == MATRIX_COLUMN {
                    y - slice_start
                } else {
                    x
                };
                let yo = if mode == MATRIX_COLUMN {
                    x * dstride
                } else {
                    0
                };
                self.setup_offsets(plane, &mut c, stride, x, width, y, height);
                self.apply(
                    plane,
                    src,
                    &mut dst[drow + yo + xo..],
                    &c,
                    1,
                    slice_end - y,
                    stride,
                    dstride,
                );
            }

            let xo = if mode == MATRIX_COLUMN {
                y - slice_start
            } else {
                left
            };
            let yo = if mode == MATRIX_COLUMN {
                left * dstride
            } else {
                0
            };
            self.setup_offsets(plane, &mut c, stride, left, width, y, height);
            self.apply(
                plane,
                src,
                &mut dst[drow + yo + xo..],
                &c,
                right - left,
                slice_end - y,
                stride,
                dstride,
            );

            for x in right..sizew {
                let xo = if mode == MATRIX_COLUMN {
                    y - slice_start
                } else {
                    x
                };
                let yo = if mode == MATRIX_COLUMN {
                    x * dstride
                } else {
                    0
                };
                self.setup_offsets(plane, &mut c, stride, x, width, y, height);
                self.apply(
                    plane,
                    src,
                    &mut dst[drow + yo + xo..],
                    &c,
                    1,
                    slice_end - y,
                    stride,
                    dstride,
                );
            }

            if mode != MATRIX_COLUMN {
                drow += dstride;
            }
            y += step;
        }
    }

    fn apply(
        &self,
        plane: usize,
        src: &[u8],
        dst: &mut [u8],
        c: &[usize; 49],
        n: usize,
        remaining: usize,
        stride: usize,
        dstride: usize,
    ) {
        match self.filt[plane] {
            ConvFn::F3 | ConvFn::F5 | ConvFn::F7 => self.filter_square(plane, src, dst, c, n),
            ConvFn::Row => self.filter_row(plane, src, dst, c, n),
            ConvFn::Column => self.filter_column(plane, src, dst, c, n, remaining, stride, dstride),
            ConvFn::Prewitt => self.filter_prewitt(plane, src, dst, c, n),
            ConvFn::Roberts => self.filter_roberts(plane, src, dst, c, n),
            ConvFn::Sobel => self.filter_sobel(plane, src, dst, c, n),
            ConvFn::Kirsch => self.filter_kirsch(plane, src, dst, c, n),
            ConvFn::Scharr => self.filter_scharr(plane, src, dst, c, n),
        }
    }
}

impl FilterInstance for ConvolutionFilter {
    fn name(&self) -> &str {
        match self.kind {
            ConvKind::Convolution => "convolution",
            ConvKind::Prewitt => "prewitt",
            ConvKind::Roberts => "roberts",
            ConvKind::Sobel => "sobel",
            ConvKind::Kirsch => "kirsch",
            ConvKind::Scharr => "scharr",
        }
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(d, CONVOLUTION_FORMATS8) {
            return Err(EINVAL);
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        check_depth8(d)?;
        self.depth = d.comp[0].depth;
        self.max = (1 << self.depth) - 1;
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.nb_planes =
            av_pix_fmt_count_planes(link.format).map_err(|_| AVERROR_INVALIDDATA)? as usize;
        self.param_init()?;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let mut planes = Vec::with_capacity(self.nb_planes);
        let mut linesizes = Vec::with_capacity(self.nb_planes);
        for plane in 0..self.nb_planes {
            let pl = get_plane(&f, plane, d)?;
            let width = self.planewidth[plane.min(3)] as usize;
            let height = self.planeheight[plane.min(3)] as usize;
            let mut dst = vec![0u8; width.checked_mul(height).ok_or(AVERROR_INVALIDDATA)?];
            self.process_plane(plane, pl.data, pl.linesize, &mut dst, width, width, height);
            linesizes.push(i32::try_from(width).map_err(|_| AVERROR_INVALIDDATA)?);
            planes.push(dst);
        }
        Ok(make_video_output(&f, f.width, f.height, planes, &linesizes))
    }
}

fn parse_matrix_mode(s: &str) -> Result<i32, i32> {
    match strip_quotes(s).trim() {
        "square" => Ok(MATRIX_SQUARE),
        "row" => Ok(MATRIX_ROW),
        "column" => Ok(MATRIX_COLUMN),
        v => {
            let n = v.parse::<i32>().map_err(|_| EINVAL)?;
            if !(0..MATRIX_NBMODES).contains(&n) {
                return Err(EINVAL);
            }
            Ok(n)
        }
    }
}

/// `sscanf(s, "%d")`: leading whitespace, optional sign, digits. Returns
/// `None` when no conversion happens (the C leaves the destination as is).
fn sscanf_int(s: &str) -> Option<i32> {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let digits = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == digits {
        return None;
    }
    s[start..i].parse::<i32>().ok()
}

/// `av_strtok(p, " |")` + `sscanf("%d")` + `sum += matrix[length]`.
fn parse_matrix(s: &str, matrix: &mut [i32; 49]) -> (usize, f32) {
    let mut len = 0usize;
    let mut sum = 0.0f32;
    for tok in s.split([' ', '|']) {
        if tok.is_empty() {
            continue;
        }
        if len >= 49 {
            break;
        }
        if let Some(v) = sscanf_int(tok) {
            matrix[len] = v;
        }
        sum += matrix[len] as f32;
        len += 1;
    }
    (len, sum)
}

// =============================================================== colormatrix

/// `AVColorSpace` values used by `vf_colormatrix.c` (libavutil/pixfmt.h).
pub const AVCOL_SPC_BT709: i32 = 1;
pub const AVCOL_SPC_UNSPECIFIED: i32 = 2;
pub const AVCOL_SPC_FCC: i32 = 4;
pub const AVCOL_SPC_BT470BG: i32 = 5;
pub const AVCOL_SPC_SMPTE170M: i32 = 6;
pub const AVCOL_SPC_SMPTE240M: i32 = 7;
pub const AVCOL_SPC_BT2020_NCL: i32 = 9;
pub const AVCOL_SPC_BT2020_CL: i32 = 10;

const COLOR_MODE_NONE: i32 = -1;
const COLOR_MODE_BT709: i32 = 0;
const COLOR_MODE_FCC: i32 = 1;
const COLOR_MODE_BT601: i32 = 2;
const COLOR_MODE_SMPTE240M: i32 = 3;
const COLOR_MODE_BT2020: i32 = 4;
const COLOR_MODE_COUNT: i32 = 5;

/// `yuv_coeff_luma` from `vf_colormatrix.c`.
const YUV_COEFF_LUMA: [[f64; 3]; 5] = [
    [0.7152, 0.0722, 0.2126], // Rec.709
    [0.5900, 0.1100, 0.3000], // FCC
    [0.5870, 0.1140, 0.2990], // Rec.601
    [0.7010, 0.0870, 0.2120], // SMPTE 240M
    [0.6780, 0.0593, 0.2627], // Rec.2020
];

/// The `pix_fmts[]` list of `ff_vf_colormatrix`.
const COLORMATRIX_FORMATS: &[&str] = &["yuv444p", "yuv422p", "yuv420p", "uyvy422"];

/// `NS(n)`: scale by 65536 and round, with the C's asymmetric epsilon.
fn ns(n: f64) -> i32 {
    if n < 0.0 {
        (n * 65536.0 - 0.5 + f64::EPSILON) as i32
    } else {
        (n * 65536.0 + 0.5) as i32
    }
}

/// `inverse3x3` (the `ima`..`imi` macros expanded, same evaluation order).
fn inverse3x3(im: &mut [[f64; 3]; 3], m: &[[f64; 3]; 3]) {
    let ma = m[0][0];
    let mb = m[0][1];
    let mc = m[0][2];
    let md = m[1][0];
    let me = m[1][1];
    let mf = m[1][2];
    let mg = m[2][0];
    let mh = m[2][1];
    let mi = m[2][2];
    let mut det = ma * (me * mi - mf * mh) - mb * (md * mi - mf * mg) + mc * (md * mh - me * mg);
    det = 1.0 / det;
    im[0][0] = det * (me * mi - mf * mh);
    im[0][1] = det * (mc * mh - mb * mi);
    im[0][2] = det * (mb * mf - mc * me);
    im[1][0] = det * (mf * mg - md * mi);
    im[1][1] = det * (ma * mi - mc * mg);
    im[1][2] = det * (mc * md - ma * mf);
    im[2][0] = det * (md * mh - me * mg);
    im[2][1] = det * (mb * mg - ma * mh);
    im[2][2] = det * (ma * me - mb * md);
}

fn solve_coefficients(cm: &mut [[f64; 3]; 3], rgb: &[[f64; 3]; 3], yuv: &[[f64; 3]; 3]) {
    for i in 0..3 {
        for j in 0..3 {
            cm[i][j] = yuv[i][0] * rgb[0][j] + yuv[i][1] * rgb[1][j] + yuv[i][2] * rgb[2][j];
        }
    }
}

/// `vf_colormatrix.c` colormatrix.
pub struct ColorMatrixFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub source: i32,
    pub dest: i32,
    yuv_convert: [[[i32; 3]; 3]; 25],
    hsub: i32,
    vsub: i32,
    input_colorspace: i32,
    out_colorspace: i32,
    format: i32,
    configured: bool,
}

impl ColorMatrixFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            source: COLOR_MODE_NONE,
            dest: COLOR_MODE_NONE,
            yuv_convert: [[[0; 3]; 3]; 25],
            hsub: 0,
            vsub: 0,
            input_colorspace: AVCOL_SPC_UNSPECIFIED,
            out_colorspace: AVCOL_SPC_UNSPECIFIED,
            format: -1,
            configured: false,
        });
        walk_opts(args, &["src", "dst"], |key, val| {
            let mode = parse_color_mode(val)?;
            match key {
                "src" => s.source = mode,
                "dst" => s.dest = mode,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init(): destination is mandatory and must differ from the source.
        if s.dest == COLOR_MODE_NONE {
            return Err(EINVAL);
        }
        if s.source == s.dest {
            return Err(EINVAL);
        }
        s.calc_coefficients();
        Ok(s)
    }

    /// `calc_coefficients` from `vf_colormatrix.c`.
    fn calc_coefficients(&mut self) {
        let mut yuv_coeff = [[[0.0f64; 3]; 3]; 5];
        let mut rgb_coeffd = [[[0.0f64; 3]; 3]; 5];
        let mut yuv_convertd = [[[0.0f64; 3]; 3]; 25];
        for i in 0..5 {
            yuv_coeff[i][0][0] = YUV_COEFF_LUMA[i][0];
            yuv_coeff[i][0][1] = YUV_COEFF_LUMA[i][1];
            yuv_coeff[i][0][2] = YUV_COEFF_LUMA[i][2];
            let bscale = 0.5 / (yuv_coeff[i][0][1] - 1.0);
            let rscale = 0.5 / (yuv_coeff[i][0][2] - 1.0);
            yuv_coeff[i][1][0] = bscale * yuv_coeff[i][0][0];
            yuv_coeff[i][1][1] = 0.5;
            yuv_coeff[i][1][2] = bscale * yuv_coeff[i][0][2];
            yuv_coeff[i][2][0] = rscale * yuv_coeff[i][0][0];
            yuv_coeff[i][2][1] = rscale * yuv_coeff[i][0][1];
            yuv_coeff[i][2][2] = 0.5;
        }
        for i in 0..5 {
            inverse3x3(&mut rgb_coeffd[i], &yuv_coeff[i]);
        }
        let mut v = 0usize;
        for i in 0..5 {
            for j in 0..5 {
                solve_coefficients(&mut yuv_convertd[v], &rgb_coeffd[i], &yuv_coeff[j]);
                for k in 0..3 {
                    self.yuv_convert[v][k][0] = ns(yuv_convertd[v][k][0]);
                    self.yuv_convert[v][k][1] = ns(yuv_convertd[v][k][1]);
                    self.yuv_convert[v][k][2] = ns(yuv_convertd[v][k][2]);
                }
                v += 1;
            }
        }
    }

    /// `inlink->sample_aspect_ratio` is not needed here, but the C reads the
    /// input frame's `colorspace` when `src` is unset; the shared `AVFrame`
    /// has no such field, so it is provided out of band.
    pub fn set_input_colorspace(&mut self, colorspace: i32) {
        self.input_colorspace = colorspace;
    }

    /// The `AVColorSpace` the C writes to the output frame for `dst`.
    #[must_use]
    pub fn out_colorspace(&self) -> i32 {
        self.out_colorspace
    }

    /// `yuv_convert` table entry (for coefficient unit tests).
    #[must_use]
    pub fn convert_coeffs(&self, mode: usize) -> [[i32; 3]; 3] {
        self.yuv_convert[mode]
    }

    fn mode_for_colorspace(cs: i32) -> Option<i32> {
        match cs {
            AVCOL_SPC_BT709 => Some(COLOR_MODE_BT709),
            AVCOL_SPC_FCC => Some(COLOR_MODE_FCC),
            AVCOL_SPC_SMPTE240M => Some(COLOR_MODE_SMPTE240M),
            AVCOL_SPC_BT470BG => Some(COLOR_MODE_BT601),
            AVCOL_SPC_SMPTE170M => Some(COLOR_MODE_BT601),
            AVCOL_SPC_BT2020_NCL => Some(COLOR_MODE_BT2020),
            AVCOL_SPC_BT2020_CL => Some(COLOR_MODE_BT2020),
            _ => None,
        }
    }

    /// `process_slice_yuv444p` (whole frame, one job).
    fn process_yuv444p(
        &self,
        src: &AVFrame,
        d: &PixDesc,
        c: &[i32; 6],
        out: &mut [Vec<u8>],
    ) -> Result<(), i32> {
        let yp = get_plane(src, 0, d)?;
        let up = get_plane(src, 1, d)?;
        let vp = get_plane(src, 2, d)?;
        let (w, h) = (yp.pw, yp.ph);
        let (c2, c3, c4, c5, c6, c7) = (c[0], c[1], c[2], c[3], c[4], c[5]);
        for y in 0..h {
            for x in 0..w {
                let u = up.data[y * up.linesize + x] as i32 - 128;
                let v = vp.data[y * vp.linesize + x] as i32 - 128;
                let uvval = c2 * u + c3 * v + 1081344;
                let sy = yp.data[y * yp.linesize + x] as i32;
                out[0][y * w + x] = av_clip_uint8((65536 * (sy - 16) + uvval) >> 16);
                out[1][y * w + x] = av_clip_uint8((c4 * u + c5 * v + 8421376) >> 16);
                out[2][y * w + x] = av_clip_uint8((c6 * u + c7 * v + 8421376) >> 16);
            }
        }
        Ok(())
    }

    /// `process_slice_yuv422p` (whole frame, one job).
    fn process_yuv422p(
        &self,
        src: &AVFrame,
        d: &PixDesc,
        c: &[i32; 6],
        out: &mut [Vec<u8>],
    ) -> Result<(), i32> {
        let yp = get_plane(src, 0, d)?;
        let up = get_plane(src, 1, d)?;
        let vp = get_plane(src, 2, d)?;
        let (w, h) = (yp.pw, yp.ph);
        let (c2, c3, c4, c5, c6, c7) = (c[0], c[1], c[2], c[3], c[4], c[5]);
        for y in 0..h {
            let mut x = 0usize;
            while x < w {
                let u = up.data[y * up.linesize + (x >> 1)] as i32 - 128;
                let v = vp.data[y * vp.linesize + (x >> 1)] as i32 - 128;
                let uvval = c2 * u + c3 * v + 1081344;
                out[0][y * w + x] = av_clip_uint8(
                    (65536 * (yp.data[y * yp.linesize + x] as i32 - 16) + uvval) >> 16,
                );
                if x + 1 < w {
                    out[0][y * w + x + 1] = av_clip_uint8(
                        (65536 * (yp.data[y * yp.linesize + x + 1] as i32 - 16) + uvval) >> 16,
                    );
                }
                out[1][y * (w / 2 + (w & 1)) + (x >> 1)] =
                    av_clip_uint8((c4 * u + c5 * v + 8421376) >> 16);
                out[2][y * (w / 2 + (w & 1)) + (x >> 1)] =
                    av_clip_uint8((c6 * u + c7 * v + 8421376) >> 16);
                x += 2;
            }
        }
        Ok(())
    }

    /// `process_slice_yuv420p` (whole frame, one job).
    fn process_yuv420p(
        &self,
        src: &AVFrame,
        d: &PixDesc,
        c: &[i32; 6],
        out: &mut [Vec<u8>],
    ) -> Result<(), i32> {
        let yp = get_plane(src, 0, d)?;
        let up = get_plane(src, 1, d)?;
        let vp = get_plane(src, 2, d)?;
        let (w, h) = (yp.pw, yp.ph);
        let cw = up.pw;
        let (c2, c3, c4, c5, c6, c7) = (c[0], c[1], c[2], c[3], c[4], c[5]);
        let mut y = 0usize;
        while y < h {
            let mut x = 0usize;
            while x < w {
                let u = up.data[(y >> 1) * up.linesize + (x >> 1)] as i32 - 128;
                let v = vp.data[(y >> 1) * vp.linesize + (x >> 1)] as i32 - 128;
                let uvval = c2 * u + c3 * v + 1081344;
                out[0][y * w + x] = av_clip_uint8(
                    (65536 * (yp.data[y * yp.linesize + x] as i32 - 16) + uvval) >> 16,
                );
                if x + 1 < w {
                    out[0][y * w + x + 1] = av_clip_uint8(
                        (65536 * (yp.data[y * yp.linesize + x + 1] as i32 - 16) + uvval) >> 16,
                    );
                }
                if y + 1 < h {
                    out[0][(y + 1) * w + x] = av_clip_uint8(
                        (65536 * (yp.data[(y + 1) * yp.linesize + x] as i32 - 16) + uvval) >> 16,
                    );
                    if x + 1 < w {
                        out[0][(y + 1) * w + x + 1] = av_clip_uint8(
                            (65536 * (yp.data[(y + 1) * yp.linesize + x + 1] as i32 - 16) + uvval)
                                >> 16,
                        );
                    }
                }
                out[1][(y >> 1) * cw + (x >> 1)] = av_clip_uint8((c4 * u + c5 * v + 8421376) >> 16);
                out[2][(y >> 1) * cw + (x >> 1)] = av_clip_uint8((c6 * u + c7 * v + 8421376) >> 16);
                x += 2;
            }
            y += 2;
        }
        Ok(())
    }

    /// `process_slice_uyvy422` (whole frame, one job).
    fn process_uyvy422(
        &self,
        src: &AVFrame,
        d: &PixDesc,
        c: &[i32; 6],
        out: &mut [Vec<u8>],
    ) -> Result<(), i32> {
        let pl = get_plane(src, 0, d)?;
        let height = pl.ph;
        let width = src.width.max(0) as usize * 2;
        let (c2, c3, c4, c5, c6, c7) = (c[0], c[1], c[2], c[3], c[4], c[5]);
        for y in 0..height {
            let srow = y * pl.linesize;
            let drow = y * width;
            let mut x = 0usize;
            while x < width {
                let u = pl.data[srow + x] as i32 - 128;
                let v = pl.data[srow + x + 2] as i32 - 128;
                let uvval = c2 * u + c3 * v + 1081344;
                out[0][drow + x] = av_clip_uint8((c4 * u + c5 * v + 8421376) >> 16);
                out[0][drow + x + 1] =
                    av_clip_uint8((65536 * (pl.data[srow + x + 1] as i32 - 16) + uvval) >> 16);
                out[0][drow + x + 2] = av_clip_uint8((c6 * u + c7 * v + 8421376) >> 16);
                out[0][drow + x + 3] =
                    av_clip_uint8((65536 * (pl.data[srow + x + 3] as i32 - 16) + uvval) >> 16);
                x += 4;
            }
        }
        Ok(())
    }
}

impl FilterInstance for ColorMatrixFilter {
    fn name(&self) -> &str {
        "colormatrix"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(d, COLORMATRIX_FORMATS) {
            return Err(EINVAL);
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let mode = if self.source == COLOR_MODE_NONE {
            let source = Self::mode_for_colorspace(self.input_colorspace).ok_or(EINVAL)?;
            source * 5 + self.dest
        } else {
            self.source * 5 + self.dest
        };
        self.out_colorspace = match self.dest {
            COLOR_MODE_BT709 => AVCOL_SPC_BT709,
            COLOR_MODE_FCC => AVCOL_SPC_FCC,
            COLOR_MODE_SMPTE240M => AVCOL_SPC_SMPTE240M,
            COLOR_MODE_BT601 => AVCOL_SPC_BT470BG,
            COLOR_MODE_BT2020 => AVCOL_SPC_BT2020_NCL,
            _ => AVCOL_SPC_UNSPECIFIED,
        };
        let yc = self.yuv_convert[mode as usize];
        let c = [yc[0][1], yc[0][2], yc[1][1], yc[1][2], yc[2][1], yc[2][2]];

        let name = d.name;
        let (planes, linesizes): (Vec<Vec<u8>>, Vec<i32>) = if name == "yuv444p" {
            let w = f.width.max(0) as usize;
            let h = f.height.max(0) as usize;
            let mut planes = vec![vec![0u8; w * h], vec![0u8; w * h], vec![0u8; w * h]];
            self.process_yuv444p(&f, d, &c, &mut planes)?;
            (planes, vec![w as i32, w as i32, w as i32])
        } else if name == "yuv422p" {
            let w = f.width.max(0) as usize;
            let h = f.height.max(0) as usize;
            let cw = w.div_ceil(2);
            let mut planes = vec![vec![0u8; w * h], vec![0u8; cw * h], vec![0u8; cw * h]];
            self.process_yuv422p(&f, d, &c, &mut planes)?;
            (planes, vec![w as i32, cw as i32, cw as i32])
        } else if name == "yuv420p" {
            let w = f.width.max(0) as usize;
            let h = f.height.max(0) as usize;
            let cw = w.div_ceil(2);
            let ch = h.div_ceil(2);
            let mut planes = vec![vec![0u8; w * h], vec![0u8; cw * ch], vec![0u8; cw * ch]];
            self.process_yuv420p(&f, d, &c, &mut planes)?;
            (planes, vec![w as i32, cw as i32, cw as i32])
        } else {
            // UYVY422
            let row = f.width.max(0) as usize * 2;
            let h = f.height.max(0) as usize;
            let mut planes = vec![vec![0u8; row * h]];
            self.process_uyvy422(&f, d, &c, &mut planes)?;
            (planes, vec![row as i32])
        };
        Ok(make_video_output(&f, f.width, f.height, planes, &linesizes))
    }
}

fn parse_color_mode(s: &str) -> Result<i32, i32> {
    match strip_quotes(s).trim() {
        "bt709" => Ok(COLOR_MODE_BT709),
        "fcc" => Ok(COLOR_MODE_FCC),
        "bt601" | "bt470" | "bt470bg" | "smpte170m" => Ok(COLOR_MODE_BT601),
        "smpte240m" => Ok(COLOR_MODE_SMPTE240M),
        "bt2020" => Ok(COLOR_MODE_BT2020),
        v => {
            let n = v.parse::<i32>().map_err(|_| EINVAL)?;
            if !(COLOR_MODE_NONE..COLOR_MODE_COUNT).contains(&n) {
                return Err(EINVAL);
            }
            Ok(n)
        }
    }
}

// ==================================================================== deband

/// 8-bit entries of the non-coupling `pix_fmts[]` list of `vf_deband.c`.
const DEBAND_FORMATS8: &[&str] = &[
    "gray", "yuv444p", "yuv422p", "yuv420p", "yuv411p", "yuv410p", "yuv440p", "yuvj444p",
    "yuvj422p", "yuvj420p", "yuvj411p", "yuvj440p", "yuva420p", "yuva422p", "yuva444p", "gbrp",
    "gbrap",
];

/// 8-bit entries of the coupling `cpix_fmts[]` list.
const DEBAND_COUPLING_FORMATS8: &[&str] = &["yuv444p", "yuvj444p", "yuva444p", "gbrp", "gbrap"];

/// `frand` from `vf_deband.c`.
fn frand(x: i32, y: i32) -> f32 {
    let r = ((x as f32) * 12.9898f32 + (y as f32) * 78.233f32).sin() * 43758.545f32;
    r - r.floor()
}

/// `get_avg` (integer division, truncating like C).
fn get_avg(ref0: i32, ref1: i32, ref2: i32, ref3: i32) -> i32 {
    (ref0 + ref1 + ref2 + ref3) / 4
}

/// `vf_deband.c` deband.
pub struct DebandFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub coupling: bool,
    pub threshold: [f32; 4],
    pub range: i32,
    pub blur: bool,
    pub direction: f32,
    nb_components: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    shift: [i32; 2],
    thr: [i32; 4],
    x_pos: Vec<i32>,
    y_pos: Vec<i32>,
    format: i32,
    configured: bool,
}

impl DebandFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            coupling: false,
            threshold: [0.02; 4],
            range: 16,
            blur: true,
            direction: (2.0 * std::f64::consts::PI) as f32,
            nb_components: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            shift: [0; 2],
            thr: [0; 4],
            x_pos: Vec::new(),
            y_pos: Vec::new(),
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "1thr",
                "2thr",
                "3thr",
                "4thr",
                "range",
                "direction",
                "blur",
                "coupling",
            ],
            |key, val| {
                match key {
                    "1thr" | "2thr" | "3thr" | "4thr" => {
                        let i = (key.as_bytes()[0] - b'1') as usize;
                        let v = parse_f64(val)?;
                        if !(0.00003..=0.5).contains(&v) {
                            return Err(EINVAL);
                        }
                        s.threshold[i] = v as f32;
                    }
                    "range" | "r" => s.range = parse_i32(val)?,
                    "direction" | "d" => {
                        let v = parse_f64(val)?;
                        let max = 2.0 * std::f64::consts::PI;
                        if !(-max..=max).contains(&v) {
                            return Err(EINVAL);
                        }
                        s.direction = v as f32;
                    }
                    "blur" | "b" => s.blur = parse_bool(val)?,
                    "coupling" | "c" => s.coupling = parse_bool(val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `config_input` from `vf_deband.c`.
    fn config(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        let listed = if self.coupling {
            named_in(d, DEBAND_COUPLING_FORMATS8)
        } else {
            named_in(d, DEBAND_FORMATS8)
        };
        if !listed {
            return Err(EINVAL);
        }
        check_depth8(d)?;
        self.nb_components = d.nb_components.max(0) as usize;
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.shift[0] = d.log2_chroma_w;
        self.shift[1] = d.log2_chroma_h;

        for p in 0..4 {
            let depth = d.comp[p].depth;
            let peak = if depth > 0 { (1i32 << depth) - 1 } else { 0 };
            self.thr[p] = (peak as f32 * self.threshold[p]) as i32;
        }

        let w = self.planewidth[0] as usize;
        let h = self.planeheight[0] as usize;
        self.x_pos = vec![0i32; w * h];
        self.y_pos = vec![0i32; w * h];
        let direction = self.direction;
        let range = self.range;
        for y in 0..h {
            for x in 0..w {
                let r = frand(x as i32, y as i32);
                let dir = if direction < 0.0 {
                    -direction
                } else {
                    r * direction
                };
                let dist = if range < 0 {
                    range.wrapping_neg()
                } else {
                    (r * range as f32) as i32
                };
                let idx = y * w + x;
                self.x_pos[idx] = (dir.cos() * dist as f32) as i32;
                self.y_pos[idx] = (dir.sin() * dist as f32) as i32;
            }
        }
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `deband_8_c` for one plane (single slice job).
    fn deband_plane(
        &self,
        p: usize,
        src: &[u8],
        stride: usize,
        dst: &mut [u8],
        w: usize,
        h: usize,
    ) {
        let pw0 = self.planewidth[0] as usize;
        let thr = self.thr[p];
        let wm = w - 1;
        let hm = h - 1;
        for y in 0..h {
            let pos = y * pw0;
            for x in 0..w {
                let xp = self.x_pos[pos + x];
                let yp = self.y_pos[pos + x];
                let r0 = src[av_clip(y as i32 + yp, 0, hm as i32) as usize * stride
                    + av_clip(x as i32 + xp, 0, wm as i32) as usize];
                let r1 = src[av_clip(y as i32 - yp, 0, hm as i32) as usize * stride
                    + av_clip(x as i32 + xp, 0, wm as i32) as usize];
                let r2 = src[av_clip(y as i32 - yp, 0, hm as i32) as usize * stride
                    + av_clip(x as i32 - xp, 0, wm as i32) as usize];
                let r3 = src[av_clip(y as i32 + yp, 0, hm as i32) as usize * stride
                    + av_clip(x as i32 - xp, 0, wm as i32) as usize];
                let src0 = src[y * stride + x] as i32;
                let avg = get_avg(r0 as i32, r1 as i32, r2 as i32, r3 as i32);
                if self.blur {
                    let diff = (src0 - avg).abs();
                    dst[y * w + x] = if diff < thr { avg as u8 } else { src0 as u8 };
                } else {
                    let keep = (src0 - r0 as i32).abs() < thr
                        && (src0 - r1 as i32).abs() < thr
                        && (src0 - r2 as i32).abs() < thr
                        && (src0 - r3 as i32).abs() < thr;
                    dst[y * w + x] = if keep { avg as u8 } else { src0 as u8 };
                }
            }
        }
    }

    /// `deband_8_coupling_c` (single slice job).
    fn deband_coupling(&self, planes: &[(&[u8], usize)], dst: &mut [Vec<u8>], w: usize, h: usize) {
        let pw0 = self.planewidth[0] as usize;
        let nb = self.nb_components;
        for y in 0..h {
            let pos = y * pw0;
            for x in 0..w {
                let xp = self.x_pos[pos + x];
                let yp = self.y_pos[pos + x];
                let mut avg = [0i32; 4];
                let mut cmp = [false; 4];
                let mut srcv = [0i32; 4];
                for p in 0..nb {
                    let (src, stride) = planes[p];
                    let wm = self.planewidth[p] - 1;
                    let hm = self.planeheight[p] - 1;
                    let r0 = src[av_clip(y as i32 + yp, 0, hm) as usize * stride
                        + av_clip(x as i32 + xp, 0, wm) as usize];
                    let r1 = src[av_clip(y as i32 - yp, 0, hm) as usize * stride
                        + av_clip(x as i32 + xp, 0, wm) as usize];
                    let r2 = src[av_clip(y as i32 - yp, 0, hm) as usize * stride
                        + av_clip(x as i32 - xp, 0, wm) as usize];
                    let r3 = src[av_clip(y as i32 + yp, 0, hm) as usize * stride
                        + av_clip(x as i32 - xp, 0, wm) as usize];
                    let src0 = src[y * stride + x] as i32;
                    srcv[p] = src0;
                    avg[p] = get_avg(r0 as i32, r1 as i32, r2 as i32, r3 as i32);
                    if self.blur {
                        cmp[p] = (src0 - avg[p]).abs() < self.thr[p];
                    } else {
                        cmp[p] = (src0 - r0 as i32).abs() < self.thr[p]
                            && (src0 - r1 as i32).abs() < self.thr[p]
                            && (src0 - r2 as i32).abs() < self.thr[p]
                            && (src0 - r3 as i32).abs() < self.thr[p];
                    }
                }
                let all = (0..nb).all(|p| cmp[p]);
                for p in 0..nb {
                    dst[p][y * w + x] = if all { avg[p] as u8 } else { srcv[p] as u8 };
                }
            }
        }
    }
}

impl FilterInstance for DebandFilter {
    fn name(&self) -> &str {
        "deband"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.config(link)
    }

    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let mut planes: Vec<Vec<u8>> = Vec::new();
        let mut linesizes: Vec<i32> = Vec::new();
        if self.coupling {
            let mut srcs: Vec<(&[u8], usize)> = Vec::new();
            for p in 0..self.nb_components {
                let pl = get_plane(&f, p, d)?;
                srcs.push((pl.data, pl.linesize));
            }
            let w = self.planewidth[0] as usize;
            let h = self.planeheight[0] as usize;
            let mut dst: Vec<Vec<u8>> = (0..self.nb_components).map(|_| vec![0u8; w * h]).collect();
            self.deband_coupling(&srcs, &mut dst, w, h);
            for p in 0..self.nb_components {
                linesizes.push(w as i32);
                planes.push(std::mem::take(&mut dst[p]));
            }
        } else {
            for p in 0..self.nb_components {
                let pl = get_plane(&f, p, d)?;
                let w = self.planewidth[p] as usize;
                let h = self.planeheight[p] as usize;
                let mut dst = vec![0u8; w * h];
                self.deband_plane(p, pl.data, pl.linesize, &mut dst, w, h);
                linesizes.push(w as i32);
                planes.push(dst);
            }
        }
        Ok(make_video_output(&f, f.width, f.height, planes, &linesizes))
    }
}

// ================================================================= bilateral

/// 8-bit entries of the `pix_fmts[]` list of `vf_bilateral.c`.
const BILATERAL_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

/// `vf_bilateral.c` bilateral.
pub struct BilateralFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub sigma_s: f32,
    pub sigma_r: f32,
    pub planes: i32,
    depth: i32,
    nb_planes: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    alpha: f32,
    range_table: Vec<f32>,
    img_out_f: Vec<Vec<f32>>,
    img_temp: Vec<Vec<f32>>,
    map_factor_a: Vec<Vec<f32>>,
    map_factor_b: Vec<Vec<f32>>,
    slice_factor_a: Vec<Vec<f32>>,
    slice_factor_b: Vec<Vec<f32>>,
    line_factor_a: Vec<Vec<f32>>,
    line_factor_b: Vec<Vec<f32>>,
    format: i32,
    configured: bool,
}

impl BilateralFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            sigma_s: 0.1,
            sigma_r: 0.1,
            planes: 1,
            depth: 8,
            nb_planes: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            alpha: 0.0,
            range_table: Vec::new(),
            img_out_f: Vec::new(),
            img_temp: Vec::new(),
            map_factor_a: Vec::new(),
            map_factor_b: Vec::new(),
            slice_factor_a: Vec::new(),
            slice_factor_b: Vec::new(),
            line_factor_a: Vec::new(),
            line_factor_b: Vec::new(),
            format: -1,
            configured: false,
        });
        walk_opts(args, &["sigmaS", "sigmaR", "planes"], |key, val| {
            match key {
                "sigmaS" => {
                    let v = parse_f64(val)?;
                    if !(0.0..=512.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.sigma_s = v as f32;
                }
                "sigmaR" => {
                    let v = parse_f64(val)?;
                    if !(0.0..=1.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.sigma_r = v as f32;
                }
                "planes" => {
                    let v = parse_i32(val)?;
                    if !(0..=0xF).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.planes = v;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_params` from `vf_bilateral.c`.
    fn config_params(&mut self) {
        let inv_sigma_range = 1.0f32 / (self.sigma_r * (((1 << self.depth) - 1) as f32));
        self.alpha = (-2.0f32.sqrt() / self.sigma_s).exp();
        let n = 1usize << self.depth;
        self.range_table = vec![0.0f32; n];
        for (i, slot) in self.range_table.iter_mut().enumerate() {
            *slot = self.alpha * (-(i as f32) * inv_sigma_range).exp();
        }
    }

    /// `config_input` from `vf_bilateral.c`.
    fn config(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(d, BILATERAL_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(d)?;
        self.depth = d.comp[0].depth;
        self.config_params();
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.nb_planes =
            av_pix_fmt_count_planes(link.format).map_err(|_| AVERROR_INVALIDDATA)? as usize;
        for p in 0..self.nb_planes {
            let w = self.planewidth[p] as usize;
            let h = self.planeheight[p] as usize;
            self.img_out_f.push(vec![0.0; w * h]);
            self.img_temp.push(vec![0.0; w * h]);
            self.map_factor_a.push(vec![0.0; w * h]);
            self.map_factor_b.push(vec![0.0; w * h]);
            self.slice_factor_a.push(vec![0.0; w]);
            self.slice_factor_b.push(vec![0.0; w]);
            self.line_factor_a.push(vec![0.0; w]);
            self.line_factor_b.push(vec![0.0; w]);
        }
        self.format = link.format;
        self.configured = true;
        Ok(())
    }
}

/// `BILATERAL_H` for 8-bit samples (single slice job).
fn bilateral_h(
    alpha: f32,
    range_table: &[f32],
    img_temp: &mut [f32],
    map_factor_a: &mut [f32],
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
) {
    let inv_alpha = 1.0f32 - alpha;
    for y in 0..height {
        let row = y * width;
        let s = &src[y * stride..];
        let mut ypr = s[0] as f32;
        img_temp[row] = ypr;
        let mut tpr = s[0];
        map_factor_a[row] = 1.0;
        let mut fp = 1.0f32;
        for x in 1..width {
            let tcr = s[x];
            let dr = (tcr as i32 - tpr as i32).abs() as usize;
            let alpha_ = range_table[dr];
            let ycr = inv_alpha * (s[x] as f32) + alpha_ * ypr;
            img_temp[row + x] = ycr;
            tpr = tcr;
            ypr = ycr;
            let fc = inv_alpha + alpha_ * fp;
            map_factor_a[row + x] = fc;
            fp = fc;
        }
        img_temp[row + width - 1] += s[width - 1] as f32;
        tpr = s[width - 1];
        ypr = s[width - 1] as f32;
        map_factor_a[row + width - 1] += 1.0;
        fp = 1.0;
        for x in (0..width - 1).rev() {
            let tcr = s[x];
            let dr = (tcr as i32 - tpr as i32).abs() as usize;
            let alpha_ = range_table[dr];
            let ycr = inv_alpha * (s[x] as f32) + alpha_ * ypr;
            img_temp[row + x] += ycr;
            tpr = tcr;
            ypr = ycr;
            let fc = inv_alpha + alpha_ * fp;
            map_factor_a[row + x] += fc;
            fp = fc;
        }
    }
}

/// `BILATERAL_V` for 8-bit samples (single slice job, whole width).
fn bilateral_v(
    alpha: f32,
    range_table: &[f32],
    src: &[u8],
    stride: usize,
    img_out_f: &mut [f32],
    img_temp: &[f32],
    map_factor_a: &[f32],
    map_factor_b: &mut [f32],
    slice_factor_a: &mut [f32],
    slice_factor_b: &mut [f32],
    line_factor_a: &mut [f32],
    line_factor_b: &mut [f32],
    width: usize,
    height: usize,
) {
    let inv_alpha = 1.0f32 - alpha;
    let n = width;
    img_out_f[..n].copy_from_slice(&img_temp[..n]);
    map_factor_b[..n].copy_from_slice(&map_factor_a[..n]);
    for y in 1..height {
        let row = y * width;
        let prow = (y - 1) * width;
        for x in 0..n {
            let dr = (src[y * stride + x] as i32 - src[(y - 1) * stride + x] as i32).abs() as usize;
            let alpha_ = range_table[dr];
            img_out_f[row + x] = inv_alpha * img_temp[row + x] + alpha_ * img_out_f[prow + x];
            map_factor_b[row + x] =
                inv_alpha * map_factor_a[row + x] + alpha_ * map_factor_b[prow + x];
        }
    }
    let h1 = height - 1;
    line_factor_b[..n].copy_from_slice(&map_factor_a[h1 * width..h1 * width + n]);
    for x in 0..n {
        map_factor_b[h1 * width + x] += line_factor_b[x];
    }
    slice_factor_b[..n].copy_from_slice(&img_temp[h1 * width..h1 * width + n]);
    for x in 0..n {
        img_out_f[h1 * width + x] =
            (img_out_f[h1 * width + x] + slice_factor_b[x]) / map_factor_b[h1 * width + x];
    }
    for y in (0..h1).rev() {
        let row = y * width;
        for x in 0..n {
            let dr = (src[y * stride + x] as i32 - src[(y + 1) * stride + x] as i32).abs() as usize;
            let alpha_ = range_table[dr];
            let prev_line = if y == h1 - 1 {
                line_factor_b[x]
            } else {
                line_factor_a[x]
            };
            let fcc = inv_alpha * map_factor_a[row + x] + alpha_ * prev_line;
            line_factor_a[x] = fcc;
            map_factor_b[row + x] += fcc;
            let prev_slice = if y == h1 - 1 {
                slice_factor_b[x]
            } else {
                slice_factor_a[x]
            };
            let ycc = inv_alpha * img_temp[row + x] + alpha_ * prev_slice;
            slice_factor_a[x] = ycc;
            img_out_f[row + x] = (img_out_f[row + x] + ycc) / map_factor_b[row + x];
        }
    }
}

/// `BILATERAL_O` for 8-bit samples: `dst = lrintf(img_out_f)`.
fn bilateral_o(img_out_f: &[f32], dst: &mut [u8], dstride: usize, width: usize, height: usize) {
    for i in 0..height {
        for j in 0..width {
            dst[i * dstride + j] = (img_out_f[i * width + j].round_ties_even() as i64) as u8;
        }
    }
}

impl FilterInstance for BilateralFilter {
    fn name(&self) -> &str {
        "bilateral"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.config(link)
    }

    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let mut planes: Vec<Vec<u8>> = Vec::new();
        let mut linesizes: Vec<i32> = Vec::new();
        for p in 0..self.nb_planes {
            let pl = get_plane(&f, p, d)?;
            let w = self.planewidth[p] as usize;
            let h = self.planeheight[p] as usize;
            if self.planes & (1 << p) != 0 {
                let Self {
                    alpha,
                    range_table,
                    img_out_f,
                    img_temp,
                    map_factor_a,
                    map_factor_b,
                    slice_factor_a,
                    slice_factor_b,
                    line_factor_a,
                    line_factor_b,
                    ..
                } = self;
                bilateral_h(
                    *alpha,
                    range_table,
                    &mut img_temp[p],
                    &mut map_factor_a[p],
                    pl.data,
                    pl.linesize,
                    w,
                    h,
                );
                bilateral_v(
                    *alpha,
                    range_table,
                    pl.data,
                    pl.linesize,
                    &mut img_out_f[p],
                    &img_temp[p],
                    &map_factor_a[p],
                    &mut map_factor_b[p],
                    &mut slice_factor_a[p],
                    &mut slice_factor_b[p],
                    &mut line_factor_a[p],
                    &mut line_factor_b[p],
                    w,
                    h,
                );
                let mut dst = vec![0u8; w * h];
                bilateral_o(&img_out_f[p], &mut dst, w, w, h);
                linesizes.push(w as i32);
                planes.push(dst);
            } else {
                let mut dst = vec![0u8; w * h];
                for yy in 0..h {
                    dst[yy * w..yy * w + w]
                        .copy_from_slice(&pl.data[yy * pl.linesize..yy * pl.linesize + w]);
                }
                linesizes.push(w as i32);
                planes.push(dst);
            }
        }
        Ok(make_video_output(&f, f.width, f.height, planes, &linesizes))
    }
}

// ============================================================== chromashift

/// 8-bit entries of the chromashift `yuv_pix_fmts[]` list.
const CHROMASHIFT_FORMATS8: &[&str] = &[
    "yuva444p", "yuva422p", "yuva420p", "yuvj444p", "yuvj440p", "yuvj422p", "yuvj420p", "yuvj411p",
    "yuv444p", "yuv440p", "yuv422p", "yuv420p", "yuv411p", "yuv410p",
];

/// 8-bit entries of the rgbashift `rgb_pix_fmts[]` list.
const RGBASHIFT_FORMATS8: &[&str] = &["gbrp", "gbrap"];

const EDGE_SMEAR: i32 = 0;
const EDGE_WRAP: i32 = 1;

/// `vf_chromashift.c` chromashift and rgbashift (same context upstream).
pub struct ChromaShiftFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    is_rgbashift: bool,
    pub cbh: i32,
    pub cbv: i32,
    pub crh: i32,
    pub crv: i32,
    pub rh: i32,
    pub rv: i32,
    pub gh: i32,
    pub gv: i32,
    pub bh: i32,
    pub bv: i32,
    pub ah: i32,
    pub av: i32,
    pub edge: i32,
    nb_planes: usize,
    depth: i32,
    height: [i32; 4],
    width: [i32; 4],
    format: i32,
    configured: bool,
}

impl ChromaShiftFilter {
    pub fn parse(args: &str, is_rgbashift: bool) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            is_rgbashift,
            cbh: 0,
            cbv: 0,
            crh: 0,
            crv: 0,
            rh: 0,
            rv: 0,
            gh: 0,
            gv: 0,
            bh: 0,
            bv: 0,
            ah: 0,
            av: 0,
            edge: EDGE_SMEAR,
            nb_planes: 0,
            depth: 8,
            height: [0; 4],
            width: [0; 4],
            format: -1,
            configured: false,
        });
        let set_shift = |s: &mut Self, key: &str, val: &str| -> Result<(), i32> {
            let known: &[&str] = if is_rgbashift {
                &["rh", "rv", "gh", "gv", "bh", "bv", "ah", "av"]
            } else {
                &["cbh", "cbv", "crh", "crv"]
            };
            if !known.contains(&key) {
                return Err(EINVAL);
            }
            let v = parse_i32(val)?;
            if !(-255..=255).contains(&v) {
                return Err(EINVAL);
            }
            match key {
                "cbh" => s.cbh = v,
                "cbv" => s.cbv = v,
                "crh" => s.crh = v,
                "crv" => s.crv = v,
                "rh" => s.rh = v,
                "rv" => s.rv = v,
                "gh" => s.gh = v,
                "gv" => s.gv = v,
                "bh" => s.bh = v,
                "bv" => s.bv = v,
                "ah" => s.ah = v,
                "av" => s.av = v,
                _ => return Err(EINVAL),
            }
            Ok(())
        };
        if is_rgbashift {
            walk_opts(
                args,
                &["rh", "rv", "gh", "gv", "bh", "bv", "ah", "av", "edge"],
                |key, val| {
                    if key == "edge" {
                        s.edge = parse_edge(val)?;
                        Ok(())
                    } else {
                        set_shift(&mut s, key, val)
                    }
                },
            )?;
        } else {
            walk_opts(args, &["cbh", "cbv", "crh", "crv", "edge"], |key, val| {
                if key == "edge" {
                    s.edge = parse_edge(val)?;
                    Ok(())
                } else {
                    set_shift(&mut s, key, val)
                }
            })?;
        }
        Ok(s)
    }

    fn clip(v: i32, lo: i32, hi: i32) -> i32 {
        if v < lo {
            lo
        } else if v > hi {
            hi
        } else {
            v
        }
    }

    /// `smear_slice8` / `wrap_slice8` for one chroma plane (single job).
    fn shift_chroma_plane(
        &self,
        src: &[u8],
        stride: usize,
        dst: &mut [u8],
        dstride: usize,
        w: usize,
        h: usize,
        sh: i32,
        sv: i32,
        wrap: bool,
    ) {
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = if wrap {
                    let mut ux = (x as i32 - sh) % w as i32;
                    let mut uy = (y as i32 - sv) % h as i32;
                    if ux < 0 {
                        ux += w as i32;
                    }
                    if uy < 0 {
                        uy += h as i32;
                    }
                    (ux as usize, uy as usize)
                } else {
                    (
                        Self::clip(x as i32 - sh, 0, w as i32 - 1) as usize,
                        Self::clip(y as i32 - sv, 0, h as i32 - 1) as usize,
                    )
                };
                dst[y * dstride + x] = src[sy * stride + sx];
            }
        }
    }

    /// `rgbasmear_slice8` / `rgbawrap_slice8` (single job, GBRP/GBRAP plane
    /// order: 0 = G, 1 = B, 2 = R, 3 = A).
    fn shift_rgba(&self, f: &AVFrame, d: &PixDesc, out: &mut [Vec<u8>]) -> Result<(), i32> {
        let w = self.width[1] as usize;
        let h = self.height[1] as usize;
        let wrap = self.edge == EDGE_WRAP;
        let shifts = [
            (2usize, self.rh, self.rv),
            (0usize, self.gh, self.gv),
            (1usize, self.bh, self.bv),
        ];
        for (p, sh, sv) in shifts {
            let pl = get_plane(f, p, d)?;
            let dst = &mut out[p];
            for y in 0..h {
                for x in 0..w {
                    let (sx, sy) = if wrap {
                        let mut rx = (x as i32 - sh) % w as i32;
                        let mut ry = (y as i32 - sv) % h as i32;
                        if rx < 0 {
                            rx += w as i32;
                        }
                        if ry < 0 {
                            ry += h as i32;
                        }
                        (rx as usize, ry as usize)
                    } else {
                        (
                            Self::clip(x as i32 - sh, 0, w as i32 - 1) as usize,
                            Self::clip(y as i32 - sv, 0, h as i32 - 1) as usize,
                        )
                    };
                    dst[y * w + x] = pl.data[sy * pl.linesize + sx];
                }
            }
        }
        if self.nb_planes >= 4 {
            let pl = get_plane(f, 3, d)?;
            let dst = &mut out[3];
            for y in 0..h {
                for x in 0..w {
                    let (sx, sy) = if wrap {
                        let mut ax = (x as i32 - self.ah) % w as i32;
                        // C uses x for the alpha vertical shift in the wrap path
                        let mut ay = (x as i32 - self.av) % h as i32;
                        if ax < 0 {
                            ax += w as i32;
                        }
                        if ay < 0 {
                            ay += h as i32;
                        }
                        (ax as usize, ay as usize)
                    } else {
                        (
                            Self::clip(x as i32 - self.ah, 0, w as i32 - 1) as usize,
                            Self::clip(y as i32 - self.av, 0, h as i32 - 1) as usize,
                        )
                    };
                    dst[y * w + x] = pl.data[sy * pl.linesize + sx];
                }
            }
        }
        Ok(())
    }
}

impl FilterInstance for ChromaShiftFilter {
    fn name(&self) -> &str {
        if self.is_rgbashift {
            "rgbashift"
        } else {
            "chromashift"
        }
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        let listed = if self.is_rgbashift {
            named_in(d, RGBASHIFT_FORMATS8)
        } else {
            named_in(d, CHROMASHIFT_FORMATS8)
        };
        if !listed {
            return Err(EINVAL);
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        check_depth8(d)?;
        self.depth = d.comp[0].depth;
        self.nb_planes = d.nb_components.max(0) as usize;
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

    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let nplanes =
            av_pix_fmt_count_planes(self.format).map_err(|_| AVERROR_INVALIDDATA)? as usize;
        let mut planes: Vec<Vec<u8>> = Vec::new();
        let mut linesizes: Vec<i32> = Vec::new();
        if self.is_rgbashift {
            for p in 0..nplanes {
                let pl = get_plane(&f, p, d)?;
                let w = self.width[p.min(3)] as usize;
                let h = self.height[p.min(3)] as usize;
                linesizes.push(pl.row as i32);
                planes.push(vec![0u8; w * h * pl.step]);
            }
            self.shift_rgba(&f, d, &mut planes)?;
        } else {
            let wrap = self.edge == EDGE_WRAP;
            for p in 0..nplanes {
                let pl = get_plane(&f, p, d)?;
                let row = pl.row;
                let mut dst = vec![0u8; row * pl.ph];
                if p == 0 || p == 3 {
                    // C copies plane 0 only; plane 3 (alpha) is left
                    // untouched there (uninitialised) and is copied here.
                    for yy in 0..pl.ph {
                        dst[yy * row..yy * row + row]
                            .copy_from_slice(&pl.data[yy * pl.linesize..yy * pl.linesize + row]);
                    }
                } else {
                    let (sh, sv) = if p == 1 {
                        (self.cbh, self.cbv)
                    } else {
                        (self.crh, self.crv)
                    };
                    let w = self.width[1] as usize;
                    let h = self.height[1] as usize;
                    self.shift_chroma_plane(
                        pl.data,
                        pl.linesize,
                        &mut dst,
                        row,
                        w,
                        h,
                        sh,
                        sv,
                        wrap,
                    );
                }
                linesizes.push(row as i32);
                planes.push(dst);
            }
        }
        Ok(make_video_output(&f, f.width, f.height, planes, &linesizes))
    }
}

fn parse_edge(s: &str) -> Result<i32, i32> {
    match strip_quotes(s).trim() {
        "smear" => Ok(EDGE_SMEAR),
        "wrap" => Ok(EDGE_WRAP),
        v => {
            let n = v.parse::<i32>().map_err(|_| EINVAL)?;
            if !(0..=1).contains(&n) {
                return Err(EINVAL);
            }
            Ok(n)
        }
    }
}

// ==================================================================== factory

/// Factory for this batch.
pub fn create_filter(spec: &str) -> Result<Box<dyn FilterInstance>, i32> {
    let (name, args) = match spec.split_once('=') {
        Some((n, a)) => (n.trim(), a),
        None => (spec.trim(), ""),
    };
    match name {
        "convolution" => {
            Ok(ConvolutionFilter::parse(args, ConvKind::Convolution)? as Box<dyn FilterInstance>)
        }
        "prewitt" => {
            Ok(ConvolutionFilter::parse(args, ConvKind::Prewitt)? as Box<dyn FilterInstance>)
        }
        "roberts" => {
            Ok(ConvolutionFilter::parse(args, ConvKind::Roberts)? as Box<dyn FilterInstance>)
        }
        "sobel" => Ok(ConvolutionFilter::parse(args, ConvKind::Sobel)? as Box<dyn FilterInstance>),
        "kirsch" => {
            Ok(ConvolutionFilter::parse(args, ConvKind::Kirsch)? as Box<dyn FilterInstance>)
        }
        "scharr" => {
            Ok(ConvolutionFilter::parse(args, ConvKind::Scharr)? as Box<dyn FilterInstance>)
        }
        "colormatrix" => Ok(ColorMatrixFilter::parse(args)? as Box<dyn FilterInstance>),
        "deband" => Ok(DebandFilter::parse(args)? as Box<dyn FilterInstance>),
        "bilateral" => Ok(BilateralFilter::parse(args)? as Box<dyn FilterInstance>),
        "chromashift" => Ok(ChromaShiftFilter::parse(args, false)? as Box<dyn FilterInstance>),
        "rgbashift" => Ok(ChromaShiftFilter::parse(args, true)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_matches_c() {
        assert_eq!(avpriv_mirror(0, 0), 0);
        assert_eq!(avpriv_mirror(5, 0), 0);
        assert_eq!(avpriv_mirror(3, 10), 3);
        assert_eq!(avpriv_mirror(10, 10), 10);
        assert_eq!(avpriv_mirror(12, 10), 8);
        assert_eq!(avpriv_mirror(-3, 10), 3);
        assert_eq!(avpriv_mirror(-12, 10), 8);
        assert_eq!(avpriv_mirror(25, 10), 5);
    }

    #[test]
    fn matrix_parse_sscanf_semantics() {
        let mut m = [0i32; 49];
        let (len, sum) = parse_matrix("1 2 x 3", &mut m);
        assert_eq!(len, 4);
        // 'x' fails sscanf: that entry keeps its previous value
        assert_eq!(&m[..4], &[1, 2, 0, 3]);
        assert_eq!(sum, 6.0);
        let mut m = [0i32; 49];
        let (len, _) = parse_matrix("0|1|0|1|5|1|0|1|0", &mut m);
        assert_eq!(len, 9);
        assert_eq!(&m[..9], &[0, 1, 0, 1, 5, 1, 0, 1, 0]);
        // more than 49 tokens: the rest is ignored
        let mut m = [0i32; 49];
        let s = vec!["1"; 60].join(" ");
        let (len, _) = parse_matrix(&s, &mut m);
        assert_eq!(len, 49);
    }

    #[test]
    fn convolution_option_defaults() {
        let f = ConvolutionFilter::parse("", ConvKind::Convolution).unwrap();
        assert_eq!(f.matrix_str[0], DEFAULT_MATRIX);
        assert_eq!(f.user_rdiv, [0.0; 4]);
        assert_eq!(f.bias, [0.0; 4]);
        assert_eq!(f.mode, [MATRIX_SQUARE; 4]);
        assert!(ConvolutionFilter::parse("0rdiv=-1", ConvKind::Convolution).is_err());
        assert!(ConvolutionFilter::parse("0bias=-1", ConvKind::Convolution).is_err());
        assert!(ConvolutionFilter::parse("0mode=3", ConvKind::Convolution).is_err());
        assert!(ConvolutionFilter::parse("0mode=row", ConvKind::Convolution).is_ok());
        assert!(ConvolutionFilter::parse("0mode=column", ConvKind::Convolution).is_ok());
        let f = ConvolutionFilter::parse("planes=3:scale=2:delta=-4", ConvKind::Prewitt).unwrap();
        assert_eq!(f.planes, 3);
        assert_eq!(f.scale, 2.0);
        assert_eq!(f.delta, -4.0);
        assert!(ConvolutionFilter::parse("planes=16", ConvKind::Prewitt).is_err());
        assert!(ConvolutionFilter::parse("scale=-1", ConvKind::Prewitt).is_err());
        assert!(ConvolutionFilter::parse("delta=-65536", ConvKind::Prewitt).is_err());
        // convolution does not take the operators' options
        assert!(ConvolutionFilter::parse("planes=1", ConvKind::Convolution).is_err());
    }

    #[test]
    fn convolution_copy_and_rdiv() {
        let mut f = ConvolutionFilter::parse("", ConvKind::Convolution).unwrap();
        f.param_init().unwrap();
        assert!(f.copy[0]);
        assert_eq!(f.rdiv[0], 1.0);
        let mut f = ConvolutionFilter::parse("0rdiv=2", ConvKind::Convolution).unwrap();
        f.param_init().unwrap();
        assert!(!f.copy[0]);

        let mut f =
            ConvolutionFilter::parse("0m='0 1 0 1 0 1 0 1 0'", ConvKind::Convolution).unwrap();
        f.param_init().unwrap();
        assert_eq!(f.rdiv[0], 0.25); // sum = 4 -> 1/4
        assert!(!f.copy[0]);

        // even matrix length is rejected at param_init
        let mut f = ConvolutionFilter::parse("0m='1 1'", ConvKind::Convolution).unwrap();
        assert!(f.param_init().is_err());

        // identity matrix with explicit rdiv = 1 and bias = 0 stays a copy
        let mut f = ConvolutionFilter::parse("0rdiv=1:0bias=0", ConvKind::Convolution).unwrap();
        f.param_init().unwrap();
        assert!(f.copy[0]);
    }

    #[test]
    fn colormatrix_coefficients_are_consistent() {
        let f = ColorMatrixFilter::parse("bt601:bt709").unwrap();
        for v in 0..25 {
            let yc = f.convert_coeffs(v);
            assert_eq!(yc[0][0], 65536, "mode {v}");
            assert_eq!(yc[1][0], 0, "mode {v}");
            assert_eq!(yc[2][0], 0, "mode {v}");
        }
        // source == dest would be the identity (init rejects it, but the
        // table entry exists and is exact)
        let yc = f.convert_coeffs(2 * 5 + 2);
        assert_eq!(yc, [[65536, 0, 0], [0, 65536, 0], [0, 0, 65536]]);
    }

    #[test]
    fn colormatrix_options() {
        let f = ColorMatrixFilter::parse("bt601:bt709").unwrap();
        assert_eq!((f.source, f.dest), (COLOR_MODE_BT601, COLOR_MODE_BT709));
        // aliases
        for alias in ["bt601", "bt470", "bt470bg", "smpte170m"] {
            let f = ColorMatrixFilter::parse(&format!("{alias}:bt709")).unwrap();
            assert_eq!(f.source, COLOR_MODE_BT601);
        }
        assert!(ColorMatrixFilter::parse("bt470bg:bt2020").is_ok());
        assert!(ColorMatrixFilter::parse("5:bt709").is_err());
        assert!(ColorMatrixFilter::parse("bt601:5").is_err());
        assert!(ColorMatrixFilter::parse("nope:bt709").is_err());
        assert!(ColorMatrixFilter::parse("").is_err());
        assert!(ColorMatrixFilter::parse("bt601").is_err());
        assert!(ColorMatrixFilter::parse("bt601:bt601").is_err());
    }

    #[test]
    fn deband_option_defaults() {
        let f = DebandFilter::parse("").unwrap();
        assert_eq!(f.threshold, [0.02; 4]);
        assert_eq!(f.range, 16);
        assert!(f.blur);
        assert!(!f.coupling);
        assert_eq!(f.direction, (2.0 * std::f64::consts::PI) as f32);
        assert!(DebandFilter::parse("1thr=0.00001").is_err());
        assert!(DebandFilter::parse("1thr=0.6").is_err());
        assert!(DebandFilter::parse("direction=7").is_err());
        let f = DebandFilter::parse("r=-5:d=1:b=0:c=1").unwrap();
        assert_eq!(f.range, -5);
        assert_eq!(f.direction, 1.0);
        assert!(!f.blur);
        assert!(f.coupling);
    }

    #[test]
    fn deband_positions() {
        let mut f = DebandFilter::parse("range=-20").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.w = 32;
        link.h = 24;
        link.format = AV_PIX_FMT_YUV420P;
        f.configure(&link).unwrap();
        assert_eq!(f.x_pos.len(), 32 * 24);
        for (&x, &y) in f.x_pos.iter().zip(&f.y_pos) {
            assert!(x.abs() <= 20 && y.abs() <= 20);
        }

        // direction < 0: constant angle, only the distance is random
        let mut f = DebandFilter::parse("direction=-1").unwrap();
        f.configure(&link).unwrap();
        for i in 0..f.x_pos.len() {
            let r = frand((i % 32) as i32, (i / 32) as i32);
            let dist = (r * 16.0) as i32;
            let want_x = (1.0f32.cos() * dist as f32) as i32;
            let want_y = (1.0f32.sin() * dist as f32) as i32;
            assert_eq!((f.x_pos[i], f.y_pos[i]), (want_x, want_y));
        }
    }

    #[test]
    fn bilateral_option_defaults() {
        let f = BilateralFilter::parse("").unwrap();
        assert_eq!(f.sigma_s, 0.1);
        assert_eq!(f.sigma_r, 0.1);
        assert_eq!(f.planes, 1);
        assert!(BilateralFilter::parse("sigmaS=513").is_err());
        assert!(BilateralFilter::parse("sigmaR=1.5").is_err());
        assert!(BilateralFilter::parse("planes=16").is_err());
        assert!(BilateralFilter::parse("planes=15").is_ok());
    }

    #[test]
    fn chromashift_options() {
        let f = ChromaShiftFilter::parse("", false).unwrap();
        assert_eq!((f.cbh, f.cbv, f.crh, f.crv), (0, 0, 0, 0));
        assert_eq!(f.edge, EDGE_SMEAR);
        let f = ChromaShiftFilter::parse("2:-1:1:0:wrap", false).unwrap();
        assert_eq!((f.cbh, f.cbv, f.crh, f.crv), (2, -1, 1, 0));
        assert_eq!(f.edge, EDGE_WRAP);
        assert!(ChromaShiftFilter::parse("cbh=256", false).is_err());
        assert!(ChromaShiftFilter::parse("cbh=-256", false).is_err());
        assert!(ChromaShiftFilter::parse("edge=2", false).is_err());
        let f = ChromaShiftFilter::parse("rh=1:av=-2:edge=wrap", true).unwrap();
        assert_eq!((f.rh, f.av), (1, -2));
        assert_eq!(f.edge, EDGE_WRAP);
        assert!(ChromaShiftFilter::parse("cbh=1", true).is_err());
    }

    #[test]
    fn explicit_key_rejects_remaining_shorthand() {
        // ff_filter_opt_parse: once a key=value pair is seen, bare
        // positional arguments are no longer accepted.
        assert!(DebandFilter::parse("range=8:0.5").is_err());
        assert!(DebandFilter::parse("0.5:range=8").is_ok());
        assert!(DebandFilter::parse("0.02:0.02:0.02:0.02:8:1:1:1").is_ok());
    }
}
