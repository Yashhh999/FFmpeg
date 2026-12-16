//! Subtitle encoders: ASS/SSA, SubRip, WebVTT, mov_text, DVD, XSUB (wave-57c).
//!
//! Clean-room ports of FFmpeg release/9.1 `libavcodec/assenc.c`, `srtenc.c`,
//! `webvttenc.c`, `movtextenc.c`, `dvdsubenc.c` and `xsubenc.c`, together with
//! the ASS dialogue parser they share (`ass_split.c`) and the style defaults
//! from `ass.c`.
//!
//! # Input model
//!
//! There is no `AVSubtitle` in this repository yet, so this module defines the
//! same subtitle-rect model FFmpeg uses ([`Subtitle`] / [`SubtitleRect`],
//! mirroring `AVSubtitle` / `AVSubtitleRect`): text encoders consume
//! `SUBTITLE_ASS` rects (ASS dialogue lines in the exact form produced by the
//! text subtitle decoders: `readorder,layer,style,name,marginL,marginR,
//! marginV,effect,text`), and the bitmap encoders (DVD, XSUB) consume
//! `SUBTITLE_BITMAP` rects (`data[0]` = palette indices, `data[1]` = 32-bit RGBA
//! palette in host byte order, `linesize[0]`/`[1]`).
//!
//! # Scope
//!
//! These are the *codec* encoders: they produce the packet payload FFmpeg's
//! encoders produce. Container framing (SRT index/timestamps, WebVTT cue
//! timestamps, ASS `Dialogue:` timestamps, MP4 sample tables, Matroska blocks)
//! is done by the muxers and is not part of this module.

pub use rustmpeg_util::AVERROR_INVALIDDATA;

/// `AVERROR(EINVAL)` (POSIX errno 22).
pub const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(ENOMEM)` (POSIX errno 12).
pub const AVERROR_ENOMEM: i32 = -12;
/// `AVERROR(ERANGE)` (POSIX errno 34).
pub const AVERROR_ERANGE: i32 = -34;

/// Value used for an unset presentation timestamp (`AV_NOPTS_VALUE`).
pub const AV_NOPTS_VALUE: i64 = i64::MIN;

/// Rect contains no subtitle (`SUBTITLE_NONE`).
pub const SUBTITLE_NONE: i32 = 0;
/// Rect contains a bitmap (`SUBTITLE_BITMAP`).
pub const SUBTITLE_BITMAP: i32 = 1;
/// Rect contains plain text (`SUBTITLE_TEXT`).
pub const SUBTITLE_TEXT: i32 = 2;
/// Rect contains a ASS/SSA dialogue line (`SUBTITLE_ASS`).
pub const SUBTITLE_ASS: i32 = 3;

/// The subtitle must be displayed even if the user asked for forced subtitles
/// only (`AV_SUBTITLE_FLAG_FORCED`).
pub const AV_SUBTITLE_FLAG_FORCED: i32 = 0x1;

/// One subtitle rectangle, mirroring `AVSubtitleRect`.
#[derive(Clone, Debug, Default)]
pub struct SubtitleRect {
    /// One of [`SUBTITLE_NONE`], [`SUBTITLE_BITMAP`], [`SUBTITLE_TEXT`],
    /// [`SUBTITLE_ASS`].
    pub rect_type: i32,
    /// Top left corner of the displayed subtitle, in pixels.
    pub x: i32,
    pub y: i32,
    /// Width/height of the displayed subtitle.
    pub w: i32,
    pub h: i32,
    /// Number of colors in the palette (bitmap subtitles).
    pub nb_colors: i32,
    /// Bitmap data (`[0]`) and palette (`[1]`) for bitmap subtitles.
    pub data: [Vec<u8>; 4],
    pub linesize: [i32; 4],
    /// [`AV_SUBTITLE_FLAG_FORCED`] or 0.
    pub flags: i32,
    /// Text for [`SUBTITLE_TEXT`] rects.
    pub text: Option<String>,
    /// ASS dialogue line for [`SUBTITLE_ASS`] rects.
    pub ass: Option<String>,
}

impl SubtitleRect {
    /// A `SUBTITLE_ASS` rectangle carrying an ASS dialogue line.
    #[must_use]
    pub fn from_ass(ass: impl Into<String>) -> Self {
        Self {
            rect_type: SUBTITLE_ASS,
            ass: Some(ass.into()),
            ..Self::default()
        }
    }

    /// A `SUBTITLE_BITMAP` rectangle.
    #[must_use]
    pub fn from_bitmap(
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        bitmap: Vec<u8>,
        palette: Vec<u8>,
        linesize: i32,
        nb_colors: i32,
    ) -> Self {
        let mut data: [Vec<u8>; 4] = Default::default();
        data[0] = bitmap;
        data[1] = palette;
        let mut linesize_arr = [0i32; 4];
        linesize_arr[0] = linesize;
        linesize_arr[1] = 1024;
        Self {
            rect_type: SUBTITLE_BITMAP,
            x,
            y,
            w,
            h,
            nb_colors,
            data,
            linesize: linesize_arr,
            ..Self::default()
        }
    }

    fn palette(&self) -> Vec<u32> {
        self.data[1]
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}

/// A decoded subtitle, mirroring `AVSubtitle`.
#[derive(Clone, Debug, Default)]
pub struct Subtitle {
    /// `format`: 0 = graphics, 1 = text.
    pub format: u16,
    /// Start display time, in milliseconds, relative to `pts` (`start_display_time`).
    pub start_display_time: u32,
    /// End display time, in milliseconds, relative to `start_display_time`
    /// (`end_display_time`).
    pub end_display_time: u32,
    /// Presentation timestamp, in `AV_TIME_BASE` (microseconds) units.
    pub pts: i64,
    pub rects: Vec<SubtitleRect>,
}

impl Subtitle {
    #[must_use]
    pub fn new(pts: i64, end_display_time: u32, rects: Vec<SubtitleRect>) -> Self {
        Self {
            format: 0,
            start_display_time: 0,
            end_display_time,
            pts,
            rects,
        }
    }
}

// ---------------------------------------------------------------------------
// ASS parsing (libavcodec/ass_split.c)
// ---------------------------------------------------------------------------

/// Fields extracted from the `[Script Info]` section (`ASSScriptInfo`).
#[derive(Clone, Debug, Default)]
pub struct AssScriptInfo {
    pub script_type: Option<String>,
    pub collisions: Option<String>,
    pub play_res_x: i32,
    pub play_res_y: i32,
    pub timer: f32,
}

/// Fields extracted from the `[V4(+) Styles]` section (`ASSStyle`).
#[derive(Clone, Debug, Default)]
pub struct AssStyle {
    pub name: Option<String>,
    pub font_name: Option<String>,
    pub font_size: i32,
    pub primary_color: i32,
    pub secondary_color: i32,
    pub outline_color: i32,
    pub back_color: i32,
    pub bold: i32,
    pub italic: i32,
    pub underline: i32,
    pub strikeout: i32,
    pub scalex: f32,
    pub scaley: f32,
    pub spacing: f32,
    pub angle: f32,
    pub border_style: i32,
    pub outline: f32,
    pub shadow: f32,
    pub alignment: i32,
    pub margin_l: i32,
    pub margin_r: i32,
    pub margin_v: i32,
    pub alpha_level: i32,
    pub encoding: i32,
}

/// Fields extracted from `[Events]` (`ASSDialog`).
#[derive(Clone, Debug, Default)]
pub struct AssDialog {
    pub readorder: i32,
    pub layer: i32,
    pub start: i32,
    pub end: i32,
    pub style: Option<String>,
    pub name: Option<String>,
    pub margin_l: i32,
    pub margin_r: i32,
    pub margin_v: i32,
    pub effect: Option<String>,
    pub text: Option<String>,
}

/// Port of `ASSSplitContext`: the parsed ASS header.
#[derive(Clone, Debug, Default)]
pub struct AssSplitContext {
    pub script_info: AssScriptInfo,
    pub styles: Vec<AssStyle>,
    pub dialogs: Vec<AssDialog>,
    current_section: i32,
    field_number: [i32; 4],
    field_order: [Option<Vec<i32>>; 4],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AssFieldType {
    Str,
    Int,
    Flt,
    Color,
    Timestamp,
    Align,
}

#[derive(Clone, Copy)]
struct AssFieldDef {
    name: &'static str,
    #[allow(dead_code)]
    kind: AssFieldType,
}

struct AssSectionDef {
    section: &'static str,
    format_header: Option<&'static str>,
    fields_header: Option<&'static str>,
    fields: &'static [AssFieldDef],
}

macro_rules! f {
    ($n:expr, $k:ident) => {
        AssFieldDef { name: $n, kind: AssFieldType::$k }
    };
}

static ASS_SECTIONS: [AssSectionDef; 4] = [
    AssSectionDef {
        section: "Script Info",
        format_header: None,
        fields_header: None,
        fields: &[
            f!("ScriptType", Str),
            f!("Collisions", Str),
            f!("PlayResX", Int),
            f!("PlayResY", Int),
            f!("Timer", Flt),
        ],
    },
    AssSectionDef {
        section: "V4+ Styles",
        format_header: Some("Format"),
        fields_header: Some("Style"),
        fields: &[
            f!("Name", Str),
            f!("Fontname", Str),
            f!("Fontsize", Int),
            f!("PrimaryColour", Color),
            f!("SecondaryColour", Color),
            f!("OutlineColour", Color),
            f!("BackColour", Color),
            f!("Bold", Int),
            f!("Italic", Int),
            f!("Underline", Int),
            f!("StrikeOut", Int),
            f!("ScaleX", Flt),
            f!("ScaleY", Flt),
            f!("Spacing", Flt),
            f!("Angle", Flt),
            f!("BorderStyle", Int),
            f!("Outline", Flt),
            f!("Shadow", Flt),
            f!("Alignment", Int),
            f!("MarginL", Int),
            f!("MarginR", Int),
            f!("MarginV", Int),
            f!("Encoding", Int),
        ],
    },
    AssSectionDef {
        section: "V4 Styles",
        format_header: Some("Format"),
        fields_header: Some("Style"),
        fields: &[
            f!("Name", Str),
            f!("Fontname", Str),
            f!("Fontsize", Int),
            f!("PrimaryColour", Color),
            f!("SecondaryColour", Color),
            f!("TertiaryColour", Color),
            f!("BackColour", Color),
            f!("Bold", Int),
            f!("Italic", Int),
            f!("BorderStyle", Int),
            f!("Outline", Flt),
            f!("Shadow", Flt),
            f!("Alignment", Align),
            f!("MarginL", Int),
            f!("MarginR", Int),
            f!("MarginV", Int),
            f!("AlphaLevel", Int),
            f!("Encoding", Int),
        ],
    },
    AssSectionDef {
        section: "Events",
        format_header: Some("Format"),
        fields_header: Some("Dialogue"),
        fields: &[
            f!("Layer", Int),
            f!("Start", Timestamp),
            f!("End", Timestamp),
            f!("Style", Str),
            f!("Name", Str),
            f!("MarginL", Int),
            f!("MarginR", Int),
            f!("MarginV", Int),
            f!("Effect", Str),
            f!("Text", Str),
        ],
    },
];

fn at(buf: &[u8], i: usize) -> u8 {
    buf.get(i).copied().unwrap_or(0)
}

fn byte_cspn(buf: &[u8], from: usize, set: &[u8]) -> usize {
    let mut i = from;
    while i < buf.len() && !set.contains(&buf[i]) {
        i += 1;
    }
    i - from
}

fn skip_space(buf: &[u8], mut pos: usize) -> usize {
    while at(buf, pos) == b' ' {
        pos += 1;
    }
    pos
}

fn is_eol(c: u8) -> bool {
    c == b'\r' || c == b'\n' || c == 0
}

// --- sscanf-alike helpers ------------------------------------------------

fn is_scanf_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// Minimal sscanf cursor. Implements `%d`, `%u`, `%x` (with optional field
/// width), `%N[set]`, `%N[^set]` and literal matching.
struct Scan<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Scan<'a> {
    fn new(s: &'a [u8]) -> Self {
        Self { s, i: 0 }
    }

    fn peek(&self) -> u8 {
        self.s.get(self.i).copied().unwrap_or(0)
    }

    fn skip_ws(&mut self) {
        while is_scanf_space(self.peek()) {
            self.i += 1;
        }
    }

    fn lit(&mut self, c: u8) -> Option<()> {
        if self.peek() == c {
            self.i += 1;
            Some(())
        } else {
            None
        }
    }

    /// `%1[set]`: exactly one character from `set`.
    fn charset1(&mut self, set: &[u8]) -> Option<u8> {
        let c = self.peek();
        if c != 0 && set.contains(&c) {
            self.i += 1;
            Some(c)
        } else {
            None
        }
    }

    /// `%N[set]`: 1..=max characters from `set`, returns the matched slice.
    #[allow(dead_code)]
    fn charset_up_to<'b>(&'b mut self, set: &[u8], max: usize) -> Option<&'a [u8]> {
        let start = self.i;
        while self.i - start < max && self.peek() != 0 && set.contains(&self.peek()) {
            self.i += 1;
        }
        (self.i > start).then(|| &self.s[start..self.i])
    }

    /// `%N[^set]`: 1..=max characters not in `set`, returns the matched slice.
    fn charset_not_up_to<'b>(&'b mut self, set: &[u8], max: usize) -> Option<&'a [u8]> {
        let start = self.i;
        while self.i - start < max && self.peek() != 0 && !set.contains(&self.peek()) {
            self.i += 1;
        }
        (self.i > start).then(|| &self.s[start..self.i])
    }

    fn int_width(&mut self, max_digits: Option<usize>) -> Option<i32> {
        self.skip_ws();
        let save = self.i;
        let mut negative = false;
        if matches!(self.peek(), b'+' | b'-') {
            negative = self.peek() == b'-';
            self.i += 1;
        }
        let mut v: i64 = 0;
        let mut digits = 0usize;
        while self.peek().is_ascii_digit() && max_digits.is_none_or(|m| digits < m) {
            v = v.wrapping_mul(10).wrapping_add((self.peek() - b'0') as i64);
            self.i += 1;
            digits += 1;
        }
        if digits == 0 {
            self.i = save;
            return None;
        }
        Some((if negative { -v } else { v }) as i32)
    }

    fn int(&mut self) -> Option<i32> {
        self.int_width(None)
    }

    fn uint_width(&mut self, max_digits: Option<usize>) -> Option<u32> {
        self.skip_ws();
        let save = self.i;
        let mut negative = false;
        if matches!(self.peek(), b'+' | b'-') {
            negative = self.peek() == b'-';
            self.i += 1;
        }
        let mut v: u64 = 0;
        let mut digits = 0usize;
        while self.peek().is_ascii_digit() && max_digits.is_none_or(|m| digits < m) {
            v = v.wrapping_mul(10).wrapping_add((self.peek() - b'0') as u64);
            self.i += 1;
            digits += 1;
        }
        if digits == 0 {
            self.i = save;
            return None;
        }
        let v = v as u32;
        Some(if negative { v.wrapping_neg() } else { v })
    }

    fn uint(&mut self) -> Option<u32> {
        self.uint_width(None)
    }

    fn hex(&mut self, max_digits: Option<usize>) -> Option<u32> {
        self.skip_ws();
        let save = self.i;
        let mut negative = false;
        if matches!(self.peek(), b'+' | b'-') {
            negative = self.peek() == b'-';
            self.i += 1;
        }
        if self.peek() == b'0' && matches!(self.s.get(self.i + 1), Some(b'x' | b'X')) {
            self.i += 2;
        }
        let mut v: u64 = 0;
        let mut digits = 0usize;
        while let Some(d) = (self.peek() as char).to_digit(16) {
            if max_digits.is_some_and(|m| digits >= m) {
                break;
            }
            v = v.wrapping_mul(16).wrapping_add(u64::from(d));
            self.i += 1;
            digits += 1;
        }
        if digits == 0 {
            self.i = save;
            return None;
        }
        let v = v as u32;
        Some(if negative { v.wrapping_neg() } else { v })
    }
}

fn scan_int(s: &[u8]) -> Option<i32> {
    Scan::new(s).int()
}

fn scan_hex(s: &[u8], max_digits: Option<usize>) -> Option<u32> {
    Scan::new(s).hex(max_digits)
}

fn scan_float(s: &[u8]) -> Option<f32> {
    let mut sc = Scan::new(s);
    sc.skip_ws();
    let start = sc.i;
    if matches!(sc.peek(), b'+' | b'-') {
        sc.i += 1;
    }
    while sc.peek().is_ascii_digit() {
        sc.i += 1;
    }
    if sc.peek() == b'.' {
        sc.i += 1;
        while sc.peek().is_ascii_digit() {
            sc.i += 1;
        }
    }
    if matches!(sc.peek(), b'e' | b'E') {
        let save = sc.i;
        sc.i += 1;
        if matches!(sc.peek(), b'+' | b'-') {
            sc.i += 1;
        }
        if sc.peek().is_ascii_digit() {
            while sc.peek().is_ascii_digit() {
                sc.i += 1;
            }
        } else {
            sc.i = save;
        }
    }
    if sc.i == start {
        return None;
    }
    std::str::from_utf8(&s[start..sc.i]).ok()?.parse::<f32>().ok()
}

fn scan_timestamp(s: &[u8]) -> Option<i32> {
    let mut sc = Scan::new(s);
    let h = sc.int()?;
    sc.lit(b':')?;
    let m = sc.int_width(Some(2))?;
    sc.lit(b':')?;
    let sec = sc.int_width(Some(2))?;
    sc.lit(b'.')?;
    let cs = sc.int_width(Some(2))?;
    Some(360_000i32
        .wrapping_mul(h)
        .wrapping_add(6000 * m)
        .wrapping_add(100 * sec)
        .wrapping_add(cs))
}

fn scan_alignment(s: &[u8]) -> Option<i32> {
    let a = scan_int(s)?;
    // convert V4 Style alignment to V4+ Style
    Some(a + ((a & 4) >> 1) - 5 * i32::from(a & 8 != 0))
}

fn scan_color(s: &[u8]) -> Option<i32> {
    if s.starts_with(b"&H") {
        if let Some(v) = scan_hex(&s[2..], Some(8)) {
            return Some(v as i32);
        }
    }
    scan_int(s)
}

impl AssSplitContext {
    /// Port of `ff_ass_split()`: parse a full ASS header (or file).
    pub fn new(header: &str) -> Result<Self, i32> {
        let mut s = Self {
            current_section: -1,
            ..Self::default()
        };
        let buf = header.strip_prefix('\u{feff}').unwrap_or(header).as_bytes();
        s.ass_split(buf)?;
        Ok(s)
    }

    fn ass_split(&mut self, buf: &[u8]) -> Result<(), i32> {
        let mut pos = 0usize;
        if self.current_section >= 0 {
            pos = self.ass_split_section(buf, pos);
        }
        while pos < buf.len() {
            if at(buf, pos) == b'[' {
                // sscanf(buf, "[%15[0-9A-Za-z+ ]]%c", section, &c) == 2
                let mut j = pos + 1;
                while j < buf.len()
                    && (buf[j].is_ascii_alphanumeric() || buf[j] == b'+' || buf[j] == b' ')
                    && j - (pos + 1) < 15
                {
                    j += 1;
                }
                let matched = j > pos + 1 && j < buf.len();
                if matched {
                    let section = buf[pos + 1..j].to_vec();
                    pos += byte_cspn(buf, pos, b"\n");
                    if pos < buf.len() {
                        pos += 1;
                    }
                    for i in 0..ASS_SECTIONS.len() {
                        if ASS_SECTIONS[i].section.as_bytes() == section.as_slice() {
                            self.current_section = i as i32;
                            pos = self.ass_split_section(buf, pos);
                        }
                    }
                } else {
                    pos += byte_cspn(buf, pos, b"\n");
                    if pos < buf.len() {
                        pos += 1;
                    }
                }
            } else {
                pos += byte_cspn(buf, pos, b"\n");
                if pos < buf.len() {
                    pos += 1;
                }
            }
        }
        Ok(())
    }

    fn ass_split_section(&mut self, buf: &[u8], mut pos: usize) -> usize {
        let mut section = self.current_section.max(0) as usize;
        let mut number = self.field_number[section];
        let mut order = self.field_order[section].clone();

        while pos < buf.len() && at(buf, pos) != 0 {
            if at(buf, pos) == b'[' {
                self.current_section = -1;
                break;
            }
            if at(buf, pos) == b';' || (at(buf, pos) == b'!' && at(buf, pos + 1) == b':') {
                pos += byte_cspn(buf, pos, b"\n");
                if pos < buf.len() {
                    pos += 1;
                }
                continue;
            }
            let len = byte_cspn(buf, pos, b":\r\n");
            if at(buf, pos + len) == b':' {
                let is_fields_header = ASS_SECTIONS[section]
                    .fields_header
                    .is_some_and(|fh| fh.as_bytes() == &buf[pos..pos + len]);
                if !is_fields_header {
                    for i in 0..ASS_SECTIONS.len() {
                        if let Some(fh) = ASS_SECTIONS[i].fields_header {
                            if fh.as_bytes() == &buf[pos..pos + len] {
                                self.current_section = i as i32;
                                section = i;
                                number = self.field_number[i];
                                order = self.field_order[i].clone();
                                break;
                            }
                        }
                    }
                }
            }

            let mut handled = false;
            if let Some(fmt) = ASS_SECTIONS[section].format_header {
                if order.is_none() {
                    let fl = fmt.len();
                    if buf[pos..].starts_with(fmt.as_bytes()) && at(buf, pos + fl) == b':' {
                        let mut p = pos + fl + 1;
                        let mut ord: Vec<i32> = Vec::new();
                        while p < buf.len() && !is_eol(at(buf, p)) {
                            p = skip_space(buf, p);
                            let l = byte_cspn(buf, p, b", \r\n");
                            let mut idx = -1i32;
                            for (fi, fd) in ASS_SECTIONS[section].fields.iter().enumerate() {
                                if fd.name.as_bytes() == &buf[p..p + l] {
                                    idx = fi as i32;
                                    break;
                                }
                            }
                            ord.push(idx);
                            number += 1;
                            p = skip_space(buf, p + l + usize::from(at(buf, p + l) == b','));
                        }
                        order = Some(ord);
                        self.field_number[section] = number;
                        self.field_order[section] = order.clone();
                        pos += byte_cspn(buf, pos, b"\n");
                        if pos < buf.len() {
                            pos += 1;
                        }
                        handled = true;
                    }
                }
            }
            if handled {
                continue;
            }

            if let Some(fh) = ASS_SECTIONS[section].fields_header {
                let fl = fh.len();
                if buf[pos..].starts_with(fh.as_bytes()) && at(buf, pos + fl) == b':' {
                    match section {
                        1 | 2 => self.styles.push(AssStyle::default()),
                        3 => self.dialogs.push(AssDialog::default()),
                        _ => {}
                    }
                    if order.is_none() {
                        let n = ASS_SECTIONS[section].fields.len();
                        order = Some((0..n as i32).collect());
                        number = n as i32;
                        self.field_number[section] = number;
                        self.field_order[section] = order.clone();
                    }
                    let ord = order.as_ref().unwrap();
                    let mut p = pos + fl + 1;
                    for i in 0..number as usize {
                        if is_eol(at(buf, p)) {
                            break;
                        }
                        let last = i == number as usize - 1;
                        p = skip_space(buf, p);
                        let l = byte_cspn(buf, p, if last { b"\r\n" } else { b",\r\n" });
                        if ord[i] >= 0 {
                            self.set_field(section, ord[i] as usize, &buf[p..p + l]);
                        }
                        p += l;
                        if !last && at(buf, p) != 0 {
                            p += 1;
                        }
                        p = skip_space(buf, p);
                    }
                }
            } else if at(buf, pos + len) == b':' {
                for (fi, fd) in ASS_SECTIONS[section].fields.iter().enumerate() {
                    if fd.name.as_bytes() == &buf[pos..pos + len] {
                        let p = skip_space(buf, pos + len + 1);
                        let l = byte_cspn(buf, p, b"\r\n");
                        self.set_field(section, fi, &buf[p..p + l]);
                        break;
                    }
                }
            }

            pos += byte_cspn(buf, pos, b"\n");
            if pos < buf.len() {
                pos += 1;
            }
        }
        pos
    }

    fn set_field(&mut self, section: usize, field: usize, val: &[u8]) {
        let text = || String::from_utf8_lossy(val).into_owned();
        match section {
            0 => match field {
                0 => self.script_info.script_type = Some(text()),
                1 => self.script_info.collisions = Some(text()),
                2 => {
                    self.script_info.play_res_x =
                        scan_int(val).unwrap_or(self.script_info.play_res_x);
                }
                3 => {
                    self.script_info.play_res_y =
                        scan_int(val).unwrap_or(self.script_info.play_res_y);
                }
                4 => {
                    self.script_info.timer = scan_float(val).unwrap_or(self.script_info.timer);
                }
                _ => {}
            },
            1 | 2 => {
                let Some(st) = self.styles.last_mut() else {
                    return;
                };
                let int = |cur: i32| scan_int(val).unwrap_or(cur);
                let flt = |cur: f32| scan_float(val).unwrap_or(cur);
                let col = |cur: i32| scan_color(val).unwrap_or(cur);
                match (section, field) {
                    (1, 0) | (2, 0) => st.name = Some(text()),
                    (1, 1) | (2, 1) => st.font_name = Some(text()),
                    (1, 2) | (2, 2) => st.font_size = int(st.font_size),
                    (1, 3) | (2, 3) => st.primary_color = col(st.primary_color),
                    (1, 4) | (2, 4) => st.secondary_color = col(st.secondary_color),
                    (1, 5) => st.outline_color = col(st.outline_color),
                    (2, 5) => st.outline_color = col(st.outline_color),
                    (1, 6) | (2, 6) => st.back_color = col(st.back_color),
                    (1, 7) | (2, 7) => st.bold = int(st.bold),
                    (1, 8) | (2, 8) => st.italic = int(st.italic),
                    (1, 9) => st.underline = int(st.underline),
                    (1, 10) => st.strikeout = int(st.strikeout),
                    (1, 11) => st.scalex = flt(st.scalex),
                    (1, 12) => st.scaley = flt(st.scaley),
                    (1, 13) => st.spacing = flt(st.spacing),
                    (1, 14) => st.angle = flt(st.angle),
                    (1, 15) | (2, 9) => st.border_style = int(st.border_style),
                    (1, 16) | (2, 10) => st.outline = flt(st.outline),
                    (1, 17) | (2, 11) => st.shadow = flt(st.shadow),
                    (1, 18) => st.alignment = int(st.alignment),
                    (2, 12) => st.alignment = scan_alignment(val).unwrap_or(st.alignment),
                    (1, 19) | (2, 13) => st.margin_l = int(st.margin_l),
                    (1, 20) | (2, 14) => st.margin_r = int(st.margin_r),
                    (1, 21) | (2, 15) => st.margin_v = int(st.margin_v),
                    (2, 16) => st.alpha_level = int(st.alpha_level),
                    (1, 22) | (2, 17) => st.encoding = int(st.encoding),
                    _ => {}
                }
            }
            3 => {
                let Some(d) = self.dialogs.last_mut() else {
                    return;
                };
                let int = |cur: i32| scan_int(val).unwrap_or(cur);
                match field {
                    0 => d.layer = int(d.layer),
                    1 => d.start = scan_timestamp(val).unwrap_or(d.start),
                    2 => d.end = scan_timestamp(val).unwrap_or(d.end),
                    3 => d.style = Some(text()),
                    4 => d.name = Some(text()),
                    5 => d.margin_l = int(d.margin_l),
                    6 => d.margin_r = int(d.margin_r),
                    7 => d.margin_v = int(d.margin_v),
                    8 => d.effect = Some(text()),
                    9 => d.text = Some(text()),
                    _ => {}
                }
            }
            _ => {}
        }
    }

    /// Port of `ff_ass_style_get()`.
    #[must_use]
    pub fn style_get(&self, style: Option<&str>) -> Option<&AssStyle> {
        let style = match style {
            Some(s) if !s.is_empty() => s,
            _ => "Default",
        };
        self.styles.iter().find(|st| st.name.as_deref() == Some(style))
    }

    /// Port of `ff_ass_split_dialog()`.
    #[must_use]
    pub fn split_dialog(&self, buf: &str) -> AssDialog {
        let bytes = buf.as_bytes();
        let mut pos = 0usize;
        let mut d = AssDialog::default();
        for i in 0..9usize {
            let last = i == 8;
            pos = skip_space(bytes, pos).min(bytes.len());
            let len = if last {
                bytes.len() - pos
            } else {
                byte_cspn(bytes, pos, b",")
            };
            let field = &bytes[pos..(pos + len).min(bytes.len())];
            let sval = || String::from_utf8_lossy(field).into_owned();
            match i {
                0 => d.readorder = scan_int(field).unwrap_or(0),
                1 => d.layer = scan_int(field).unwrap_or(0),
                2 => d.style = Some(sval()),
                3 => d.name = Some(sval()),
                4 => d.margin_l = scan_int(field).unwrap_or(0),
                5 => d.margin_r = scan_int(field).unwrap_or(0),
                6 => d.margin_v = scan_int(field).unwrap_or(0),
                7 => d.effect = Some(sval()),
                _ => d.text = Some(sval()),
            }
            pos += len;
            if pos < bytes.len() {
                pos += 1;
            }
        }
        d
    }
}

// ---------------------------------------------------------------------------
// ASS override-code splitting (ass_split.c, ff_ass_split_override_codes)
// ---------------------------------------------------------------------------

/// Callbacks invoked while walking ASS override codes, mirroring
/// `ASSCodesCallbacks`. Unsupported codes simply use the default no-op.
pub trait AssCodesCallbacks {
    fn text(&mut self, _text: &[u8]) {}
    fn new_line(&mut self, _forced: bool) {}
    fn style(&mut self, _style: u8, _close: i32) {}
    fn color(&mut self, _color: u32, _color_id: u32) {}
    fn alpha(&mut self, _alpha: i32, _alpha_id: u32) {}
    fn font_name(&mut self, _name: Option<&str>) {}
    fn font_size(&mut self, _size: i32) {}
    fn alignment(&mut self, _alignment: i32) {}
    fn cancel_overrides(&mut self, _style: &str) {}
    fn move_(&mut self, _x1: i32, _y1: i32, _x2: i32, _y2: i32, _t1: i32, _t2: i32) {}
    fn origin(&mut self, _x: i32, _y: i32) {}
    fn karaoke(&mut self, _duration: u32) {}
    fn end(&mut self) {}
}

// --- individual sscanf pattern ports -------------------------------------

fn pat_style(s: &[u8]) -> Option<(usize, u8, u8)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    let style = sc.charset1(b"bisu")?;
    let c = sc.charset1(b"01\\}")?;
    Some((sc.i, style, c))
}

fn pat_color_plain(s: &[u8]) -> Option<(usize, u32, u32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.lit(b'c')?;
    sc.charset1(b"\\}")?;
    Some((sc.i, 0xFFFF_FFFF, 0))
}

fn pat_color_hex(s: &[u8]) -> Option<(usize, u32, u32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.lit(b'c')?;
    sc.lit(b'&')?;
    sc.lit(b'H')?;
    let v = sc.hex(None)?;
    sc.lit(b'&')?;
    sc.charset1(b"\\}")?;
    Some((sc.i, v, 0))
}

fn pat_color_num(s: &[u8]) -> Option<(usize, u32, u32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    let n = sc.charset1(b"1234")?;
    sc.lit(b'c')?;
    sc.charset1(b"\\}")?;
    Some((sc.i, 0xFFFF_FFFF, u32::from(n - b'0')))
}

fn pat_color_num_hex(s: &[u8]) -> Option<(usize, u32, u32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    let n = sc.charset1(b"1234")?;
    sc.lit(b'c')?;
    sc.lit(b'&')?;
    sc.lit(b'H')?;
    let v = sc.hex(None)?;
    sc.lit(b'&')?;
    sc.charset1(b"\\}")?;
    Some((sc.i, v, u32::from(n - b'0')))
}

fn pat_alpha_plain(s: &[u8]) -> Option<(usize, i32, u32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    for c in b"alpha" {
        sc.lit(*c)?;
    }
    sc.charset1(b"\\}")?;
    Some((sc.i, -1, 0))
}

fn pat_alpha_hex(s: &[u8]) -> Option<(usize, i32, u32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    for c in b"alpha&H" {
        sc.lit(*c)?;
    }
    let v = sc.hex(Some(2))?;
    sc.lit(b'&')?;
    sc.charset1(b"\\}")?;
    Some((sc.i, v as i32, 0))
}

fn pat_alpha_num(s: &[u8]) -> Option<(usize, i32, u32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    let n = sc.charset1(b"1234")?;
    sc.lit(b'a')?;
    sc.charset1(b"\\}")?;
    Some((sc.i, -1, u32::from(n - b'0')))
}

fn pat_alpha_num_hex(s: &[u8]) -> Option<(usize, i32, u32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    let n = sc.charset1(b"1234")?;
    sc.lit(b'a')?;
    sc.lit(b'&')?;
    sc.lit(b'H')?;
    let v = sc.hex(Some(2))?;
    sc.lit(b'&')?;
    sc.charset1(b"\\}")?;
    Some((sc.i, v as i32, u32::from(n - b'0')))
}

fn pat_fn_plain(s: &[u8]) -> Option<(usize, Option<String>)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.lit(b'f')?;
    sc.lit(b'n')?;
    sc.charset1(b"\\}")?;
    Some((sc.i, None))
}

fn pat_fn_name(s: &[u8]) -> Option<(usize, Option<String>)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.lit(b'f')?;
    sc.lit(b'n')?;
    let name = sc.charset_not_up_to(b"\\}", 127)?;
    let name = String::from_utf8_lossy(name).into_owned();
    sc.charset1(b"\\}")?;
    Some((sc.i, Some(name)))
}

fn pat_fs_plain(s: &[u8]) -> Option<usize> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.lit(b'f')?;
    sc.lit(b's')?;
    sc.charset1(b"\\}")?;
    Some(sc.i)
}

fn pat_fs_num(s: &[u8]) -> Option<(usize, i32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.lit(b'f')?;
    sc.lit(b's')?;
    let v = sc.uint()?;
    sc.charset1(b"\\}")?;
    Some((sc.i, v as i32))
}

fn pat_a_plain(s: &[u8]) -> Option<usize> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.lit(b'a')?;
    sc.charset1(b"\\}")?;
    Some(sc.i)
}

fn pat_a_num(s: &[u8]) -> Option<(usize, i32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.lit(b'a')?;
    let v = sc.uint_width(Some(2))?;
    sc.charset1(b"\\}")?;
    Some((sc.i, v as i32))
}

fn pat_an_plain(s: &[u8]) -> Option<usize> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.lit(b'a')?;
    sc.lit(b'n')?;
    sc.charset1(b"\\}")?;
    Some(sc.i)
}

fn pat_an_num(s: &[u8]) -> Option<(usize, i32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.lit(b'a')?;
    sc.lit(b'n')?;
    let v = sc.uint_width(Some(1))?;
    sc.charset1(b"\\}")?;
    Some((sc.i, v as i32))
}

fn pat_r_plain(s: &[u8]) -> Option<usize> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.lit(b'r')?;
    sc.charset1(b"\\}")?;
    Some(sc.i)
}

fn pat_r_name(s: &[u8]) -> Option<(usize, String)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.lit(b'r')?;
    let name = sc.charset_not_up_to(b"\\}", 127)?;
    let name = String::from_utf8_lossy(name).into_owned();
    sc.charset1(b"\\}")?;
    Some((sc.i, name))
}

fn pat_move(s: &[u8], n: usize) -> Option<(usize, [i32; 6])> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    for c in b"move(" {
        sc.lit(*c)?;
    }
    let mut v = [-1i32; 6];
    for (k, slot) in v.iter_mut().enumerate() {
        if k >= n {
            break;
        }
        *slot = sc.int()?;
        if k + 1 < n {
            sc.lit(b',')?;
        }
    }
    sc.lit(b')')?;
    sc.charset1(b"\\}")?;
    Some((sc.i, v))
}

fn pat_pos(s: &[u8]) -> Option<(usize, i32, i32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    for c in b"pos(" {
        sc.lit(*c)?;
    }
    let x = sc.int()?;
    sc.lit(b',')?;
    let y = sc.int()?;
    sc.lit(b')')?;
    sc.charset1(b"\\}")?;
    Some((sc.i, x, y))
}

fn pat_org(s: &[u8]) -> Option<(usize, i32, i32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    for c in b"org(" {
        sc.lit(*c)?;
    }
    let x = sc.int()?;
    sc.lit(b',')?;
    let y = sc.int()?;
    sc.lit(b')')?;
    sc.charset1(b"\\}")?;
    Some((sc.i, x, y))
}

fn pat_kf(s: &[u8]) -> Option<(usize, u32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.lit(b'k')?;
    sc.lit(b'f')?;
    let v = sc.uint()?;
    sc.charset1(b"\\}")?;
    Some((sc.i, v))
}

fn pat_ko(s: &[u8]) -> Option<(usize, u32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.lit(b'k')?;
    sc.lit(b'o')?;
    let v = sc.uint()?;
    sc.charset1(b"\\}")?;
    Some((sc.i, v))
}

fn pat_k(s: &[u8]) -> Option<(usize, u32)> {
    let mut sc = Scan::new(s);
    sc.lit(b'\\')?;
    sc.charset1(b"kK")?;
    let v = sc.uint()?;
    sc.charset1(b"\\}")?;
    Some((sc.i, v))
}

/// Port of `ff_ass_split_override_codes()`.
pub fn split_override_codes<C: AssCodesCallbacks>(
    callbacks: &mut C,
    buf: &[u8],
) -> Result<(), i32> {
    let mut pos = 0usize;
    let mut text_start: Option<usize> = None;
    let mut text_len = 0usize;

    while pos < buf.len() && buf[pos] != 0 {
        let is_newline = buf[pos] == b'\\' && matches!(buf.get(pos + 1), Some(b'n' | b'N'));
        let is_block = buf[pos] == b'{' && buf.get(pos + 1) == Some(&b'\\');
        if text_start.is_some() && (is_newline || is_block) {
            callbacks.text(&buf[text_start.unwrap()..text_start.unwrap() + text_len]);
            text_start = None;
            text_len = 0;
        }
        if is_newline {
            callbacks.new_line(buf[pos + 1] == b'N');
            pos += 2;
        } else if is_block {
            pos += 1; // skip '{'
            while buf.get(pos) == Some(&b'\\') {
                let rest = &buf[pos..];
                let mut len;
                if let Some((l, style, c)) = pat_style(rest) {
                    len = l;
                    let close = if c == b'0' {
                        1
                    } else if c == b'1' {
                        0
                    } else {
                        -1
                    };
                    if close != -1 {
                        len += 1;
                    }
                    callbacks.style(style, close);
                } else if let Some((l, color, id)) = pat_color_plain(rest)
                    .or_else(|| pat_color_hex(rest))
                    .or_else(|| pat_color_num(rest))
                    .or_else(|| pat_color_num_hex(rest))
                {
                    len = l;
                    callbacks.color(color, id);
                } else if let Some((l, alpha, id)) = pat_alpha_plain(rest)
                    .or_else(|| pat_alpha_hex(rest))
                    .or_else(|| pat_alpha_num(rest))
                    .or_else(|| pat_alpha_num_hex(rest))
                {
                    len = l;
                    callbacks.alpha(alpha, id);
                } else if let Some((l, name)) = pat_fn_plain(rest).or_else(|| pat_fn_name(rest)) {
                    len = l;
                    callbacks.font_name(name.as_deref());
                } else if let Some(l) = pat_fs_plain(rest) {
                    len = l;
                    callbacks.font_size(-1);
                } else if let Some((l, size)) = pat_fs_num(rest) {
                    len = l;
                    callbacks.font_size(size);
                } else if let Some(l) = pat_a_plain(rest) {
                    len = l;
                    callbacks.alignment(-1);
                } else if let Some((l, an)) = pat_a_num(rest) {
                    len = l;
                    let an = if buf.get(pos + 2) != Some(&b'n') {
                        (an & 3) + if an & 4 != 0 { 6 } else if an & 8 != 0 { 3 } else { 0 }
                    } else {
                        an
                    };
                    callbacks.alignment(an);
                } else if let Some(l) = pat_an_plain(rest) {
                    len = l;
                    callbacks.alignment(-1);
                } else if let Some((l, an)) = pat_an_num(rest) {
                    len = l;
                    callbacks.alignment(an);
                } else if let Some(l) = pat_r_plain(rest) {
                    len = l;
                    callbacks.cancel_overrides("");
                } else if let Some((l, name)) = pat_r_name(rest) {
                    len = l;
                    callbacks.cancel_overrides(&name);
                } else if let Some((l, v)) = pat_move(rest, 4) {
                    len = l;
                    callbacks.move_(v[0], v[1], v[2], v[3], -1, -1);
                } else if let Some((l, v)) = pat_move(rest, 6) {
                    len = l;
                    callbacks.move_(v[0], v[1], v[2], v[3], v[4], v[5]);
                } else if let Some((l, x, y)) = pat_pos(rest) {
                    len = l;
                    callbacks.move_(x, y, x, y, -1, -1);
                } else if let Some((l, x, y)) = pat_org(rest) {
                    len = l;
                    callbacks.origin(x, y);
                } else if let Some((l, dur)) = pat_kf(rest).or_else(|| pat_ko(rest)).or_else(|| pat_k(rest)) {
                    len = l;
                    callbacks.karaoke(dur);
                } else {
                    len = byte_cspn(buf, pos + 1, b"\\}") + 2;
                }
                pos += len - 1;
            }
            if buf.get(pos) != Some(&b'}') {
                return Err(AVERROR_INVALIDDATA);
            }
            pos += 1;
        } else {
            if text_start.is_none() {
                text_start = Some(pos);
                text_len = 0;
            }
            text_len += 1;
            pos += 1;
        }
    }
    if let Some(start) = text_start {
        callbacks.text(&buf[start..start + text_len]);
    }
    callbacks.end();
    Ok(())
}

// ---------------------------------------------------------------------------
// ASS/SSA encoder (assenc.c)
// ---------------------------------------------------------------------------

/// Port of `ass_encode_init`: the extradata is the subtitle header verbatim.
#[must_use]
pub fn ass_encode_init(subtitle_header: &[u8]) -> Vec<u8> {
    subtitle_header.to_vec()
}

/// Port of `ass_encode_frame`: copy the single ASS rect verbatim.
pub fn ass_encode(sub: &Subtitle) -> Result<Vec<u8>, i32> {
    if sub.rects.len() != 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    let rect = &sub.rects[0];
    if rect.rect_type != SUBTITLE_ASS {
        return Err(AVERROR_EINVAL);
    }
    Ok(rect.ass.clone().unwrap_or_default().into_bytes())
}

// ---------------------------------------------------------------------------
// SubRip / text encoder (srtenc.c)
// ---------------------------------------------------------------------------

const SRT_STACK_SIZE: usize = 64;

/// Port of the SubRip (`subrip`) and raw text (`text`) encoders.
#[derive(Debug)]
pub struct SrtEncoder {
    pub ass_ctx: AssSplitContext,
    buffer: Vec<u8>,
    stack: [u8; SRT_STACK_SIZE],
    stack_ptr: usize,
    alignment_applied: bool,
    /// `AV_CODEC_ID_SUBRIP` behaviour (style application) when true.
    apply_style: bool,
}

impl SrtEncoder {
    pub fn new(subtitle_header: &str) -> Result<Self, i32> {
        Ok(Self {
            ass_ctx: AssSplitContext::new(subtitle_header)?,
            buffer: Vec::new(),
            stack: [0; SRT_STACK_SIZE],
            stack_ptr: 0,
            alignment_applied: false,
            apply_style: true,
        })
    }

    /// The `text` encoder: identical callbacks minus style application.
    pub fn new_text(subtitle_header: &str) -> Result<Self, i32> {
        let mut s = Self::new(subtitle_header)?;
        s.apply_style = false;
        Ok(s)
    }

    fn print(&mut self, s: &str) {
        self.buffer.extend_from_slice(s.as_bytes());
    }

    fn stack_push(&mut self, c: u8) -> bool {
        if self.stack_ptr >= SRT_STACK_SIZE {
            return false;
        }
        self.stack[self.stack_ptr] = c;
        self.stack_ptr += 1;
        true
    }

    fn stack_pop(&mut self) -> u8 {
        if self.stack_ptr == 0 {
            return 0;
        }
        self.stack_ptr -= 1;
        self.stack[self.stack_ptr]
    }

    fn stack_find(&self, c: u8) -> Option<usize> {
        (0..self.stack_ptr).rev().find(|&i| self.stack[i] == c)
    }

    fn close_tag(&mut self, tag: u8) {
        let extra = if tag == b'f' { "ont" } else { "" };
        self.print(&format!("</{}{}>", tag as char, extra));
    }

    fn stack_push_pop(&mut self, c: u8, close: bool) {
        if close {
            let i = if c != 0 { self.stack_find(c) } else { Some(0) };
            let Some(i) = i else { return };
            while self.stack_ptr != i {
                let t = self.stack_pop();
                self.close_tag(t);
            }
        } else if !self.stack_push(c) {
            // "tag stack overflow" - no output
        }
    }

    fn style_apply(&mut self, style: Option<&str>) {
        let Some(st) = self.ass_ctx.style_get(style).cloned() else {
            return;
        };
        let c = st.primary_color & 0x00FF_FFFF;
        if (st.font_name.as_deref().is_some_and(|f| f != "Arial"))
            || st.font_size != 16
            || c != 0x00FF_FFFF
        {
            self.print("<font");
            if let Some(face) = st.font_name.as_deref() {
                if face != "Arial" {
                    self.print(&format!(" face=\"{face}\""));
                }
            }
            if st.font_size != 16 {
                self.print(&format!(" size=\"{}\"", st.font_size));
            }
            if c != 0x00FF_FFFF {
                let swapped = ((c & 0xFF0000) >> 16) | (c & 0xFF00) | ((c & 0xFF) << 16);
                self.print(&format!(" color=\"#{swapped:06x}\""));
            }
            self.print(">");
            self.stack_push(b'f');
        }
        if st.bold != 0 {
            self.print("<b>");
            self.stack_push(b'b');
        }
        if st.italic != 0 {
            self.print("<i>");
            self.stack_push(b'i');
        }
        if st.underline != 0 {
            self.print("<u>");
            self.stack_push(b'u');
        }
        if st.alignment != 2 {
            self.print(&format!("{{\\an{}}}", st.alignment));
            self.alignment_applied = true;
        }
    }

    /// Port of `srt_encode_frame` / `text_encode_frame`.
    pub fn encode(&mut self, sub: &Subtitle) -> Result<Vec<u8>, i32> {
        self.buffer.clear();
        self.stack_ptr = 0;
        for rect in &sub.rects {
            if rect.rect_type != SUBTITLE_ASS {
                return Err(AVERROR_EINVAL);
            }
            let dialog = self.ass_ctx.split_dialog(rect.ass.as_deref().unwrap_or(""));
            self.alignment_applied = false;
            if self.apply_style {
                self.style_apply(dialog.style.as_deref());
            }
            let text = dialog.text.clone().unwrap_or_default();
            split_override_codes(self, text.as_bytes())?;
        }
        if self.buffer.is_empty() {
            return Ok(Vec::new());
        }
        Ok(std::mem::take(&mut self.buffer))
    }
}

impl AssCodesCallbacks for SrtEncoder {
    fn text(&mut self, text: &[u8]) {
        self.buffer.extend_from_slice(text);
    }

    fn new_line(&mut self, _forced: bool) {
        self.print("\n");
    }

    fn style(&mut self, style: u8, close: i32) {
        if !self.apply_style {
            return;
        }
        self.stack_push_pop(style, close != 0);
        if close == 0 {
            self.print(&format!("<{}>", style as char));
        }
    }

    fn color(&mut self, color: u32, color_id: u32) {
        if !self.apply_style {
            return;
        }
        if color_id > 1 {
            return;
        }
        self.stack_push_pop(b'f', color == 0xFFFF_FFFF);
        if color != 0xFFFF_FFFF {
            let swapped = ((color & 0xFF0000) >> 16) | (color & 0xFF00) | ((color & 0xFF) << 16);
            self.print(&format!("<font color=\"#{swapped:06x}\">"));
        }
    }

    fn font_name(&mut self, name: Option<&str>) {
        if !self.apply_style {
            return;
        }
        self.stack_push_pop(b'f', name.is_none());
        if let Some(name) = name {
            self.print(&format!("<font face=\"{name}\">"));
        }
    }

    fn font_size(&mut self, size: i32) {
        if !self.apply_style {
            return;
        }
        self.stack_push_pop(b'f', size < 0);
        if size >= 0 {
            self.print(&format!("<font size=\"{size}\">"));
        }
    }

    fn alignment(&mut self, alignment: i32) {
        if !self.apply_style {
            return;
        }
        if !self.alignment_applied && alignment >= 0 {
            self.print(&format!("{{\\an{alignment}}}"));
            self.alignment_applied = true;
        }
    }

    fn cancel_overrides(&mut self, style: &str) {
        if !self.apply_style {
            return;
        }
        self.stack_push_pop(0, true);
        self.style_apply(Some(style));
    }

    fn move_(&mut self, _x1: i32, _y1: i32, _x2: i32, _y2: i32, _t1: i32, _t2: i32) {
        // TODO upstream: add AV_PKT_DATA_SUBTITLE_POSITION side data.
    }

    fn end(&mut self) {
        if self.apply_style {
            self.stack_push_pop(0, true);
        }
    }
}

// ---------------------------------------------------------------------------
// WebVTT encoder (webvttenc.c)
// ---------------------------------------------------------------------------

const WEBVTT_STACK_SIZE: usize = 64;

/// Port of the WebVTT encoder.
#[derive(Debug)]
pub struct WebVttEncoder {
    pub ass_ctx: AssSplitContext,
    buffer: Vec<u8>,
    cue_start_ms: i64,
    cue_end_ms: i64,
    current_time_ms: i64,
    last_timestamp_ms: i64,
    pending_duration_ms: i64,
    stack: [u8; WEBVTT_STACK_SIZE],
    stack_ptr: usize,
}

impl WebVttEncoder {
    pub fn new(subtitle_header: &str) -> Result<Self, i32> {
        Ok(Self {
            ass_ctx: AssSplitContext::new(subtitle_header)?,
            buffer: Vec::new(),
            cue_start_ms: 0,
            cue_end_ms: 0,
            current_time_ms: 0,
            last_timestamp_ms: -1,
            pending_duration_ms: 0,
            stack: [0; WEBVTT_STACK_SIZE],
            stack_ptr: 0,
        })
    }

    fn print(&mut self, s: &str) {
        self.buffer.extend_from_slice(s.as_bytes());
    }

    fn stack_push(&mut self, c: u8) -> bool {
        if self.stack_ptr >= WEBVTT_STACK_SIZE {
            return false;
        }
        self.stack[self.stack_ptr] = c;
        self.stack_ptr += 1;
        true
    }

    fn stack_pop(&mut self) -> u8 {
        if self.stack_ptr == 0 {
            return 0;
        }
        self.stack_ptr -= 1;
        self.stack[self.stack_ptr]
    }

    fn stack_find(&self, c: u8) -> Option<usize> {
        (0..self.stack_ptr).rev().find(|&i| self.stack[i] == c)
    }

    fn close_tag(&mut self, tag: u8) {
        self.print(&format!("</{}>", tag as char));
    }

    fn stack_push_pop(&mut self, c: u8, close: bool) {
        if close {
            let i = if c != 0 { self.stack_find(c) } else { Some(0) };
            let Some(i) = i else { return };
            while self.stack_ptr != i {
                let t = self.stack_pop();
                self.close_tag(t);
            }
        } else if !self.stack_push(c) {
            // "tag stack overflow"
        }
    }

    fn style_apply(&mut self, style: Option<&str>) {
        let Some(st) = self.ass_ctx.style_get(style).cloned() else {
            return;
        };
        if st.bold != 0 {
            self.print("<b>");
            self.stack_push(b'b');
        }
        if st.italic != 0 {
            self.print("<i>");
            self.stack_push(b'i');
        }
        if st.underline != 0 {
            self.print("<u>");
            self.stack_push(b'u');
        }
    }

    fn print_timestamp(&mut self, mut millisec: i64) {
        let mut sec = millisec / 1000;
        millisec %= 1000;
        let mut min = sec / 60;
        sec %= 60;
        let hour = min / 60;
        min %= 60;
        if hour > 0 {
            self.print(&format!("<{hour:02}:{min:02}:{sec:02}.{millisec:03}>"));
        } else {
            self.print(&format!("<{min:02}:{sec:02}.{millisec:03}>"));
        }
    }

    fn flush_karaoke_timestamp(&mut self) {
        if self.pending_duration_ms <= 0 {
            return;
        }
        let next_ts = if self.current_time_ms <= i64::MAX - self.pending_duration_ms {
            self.current_time_ms + self.pending_duration_ms
        } else {
            i64::MAX
        };
        if next_ts > self.cue_start_ms
            && next_ts < self.cue_end_ms
            && next_ts > self.last_timestamp_ms
        {
            self.print_timestamp(next_ts);
            self.last_timestamp_ms = next_ts;
        }
        self.current_time_ms = next_ts;
        self.pending_duration_ms = 0;
    }

    /// Port of `webvtt_encode_frame`.
    ///
    /// `sub.pts` is in microseconds; the cue window is derived exactly like
    /// `av_rescale_q(sub->pts, AV_TIME_BASE_Q, {1,1000})` (round half away from
    /// zero).
    pub fn encode(&mut self, sub: &Subtitle) -> Result<Vec<u8>, i32> {
        self.buffer.clear();
        self.stack_ptr = 0;
        if sub.pts != AV_NOPTS_VALUE && sub.rects.len() == 1 {
            self.cue_start_ms = av_rescale_q_us_to_ms(sub.pts);
            self.cue_end_ms = self.cue_start_ms + i64::from(sub.end_display_time);
        } else {
            self.cue_start_ms = 0;
            self.cue_end_ms = 0;
        }
        self.current_time_ms = self.cue_start_ms;
        self.last_timestamp_ms = -1;
        self.pending_duration_ms = 0;

        for rect in &sub.rects {
            if rect.rect_type != SUBTITLE_ASS {
                return Err(AVERROR_EINVAL);
            }
            let dialog = self.ass_ctx.split_dialog(rect.ass.as_deref().unwrap_or(""));
            self.style_apply(dialog.style.as_deref());
            let text = dialog.text.clone().unwrap_or_default();
            split_override_codes(self, text.as_bytes())?;
        }
        if self.buffer.is_empty() {
            return Ok(Vec::new());
        }
        Ok(std::mem::take(&mut self.buffer))
    }
}

impl AssCodesCallbacks for WebVttEncoder {
    fn text(&mut self, text: &[u8]) {
        self.buffer.extend_from_slice(text);
    }

    fn new_line(&mut self, _forced: bool) {
        self.print("\n");
    }

    fn style(&mut self, style: u8, close: i32) {
        if style == b's' {
            return; // strikethrough unsupported
        }
        self.stack_push_pop(style, close != 0);
        if close == 0 {
            self.print(&format!("<{}>", style as char));
        }
    }

    fn cancel_overrides(&mut self, style: &str) {
        self.stack_push_pop(0, true);
        self.style_apply(Some(style));
    }

    fn karaoke(&mut self, duration: u32) {
        self.flush_karaoke_timestamp();
        self.pending_duration_ms = i64::from(duration) * 10;
    }

    fn end(&mut self) {
        self.flush_karaoke_timestamp();
        self.stack_push_pop(0, true);
    }
}

/// `av_rescale_q(a, {1,1000000}, {1,1000})` with `AV_ROUND_NEAR_INF`.
fn av_rescale_q_us_to_ms(a: i64) -> i64 {
    use rustmpeg_util::rational::AVRational;
    rustmpeg_util::av_rescale_q(
        a,
        AVRational { num: 1, den: 1_000_000 },
        AVRational { num: 1, den: 1000 },
    )
}

// ---------------------------------------------------------------------------
// mov_text encoder (movtextenc.c)
// ---------------------------------------------------------------------------

const STYLE_FLAG_BOLD: u8 = 1 << 0;
const STYLE_FLAG_ITALIC: u8 = 1 << 1;
const STYLE_FLAG_UNDERLINE: u8 = 1 << 2;
const STYLE_RECORD_SIZE: u32 = 12;
const SIZE_ADD: u32 = 10;
const STYL_BOX: u8 = 1 << 0;
const HLIT_BOX: u8 = 1 << 1;
const HCLR_BOX: u8 = 1 << 2;
const DEFAULT_STYLE_FONT_ID: u16 = 0x01;
const DEFAULT_STYLE_FONTSIZE: u8 = 0x12;
const DEFAULT_STYLE_COLOR: u32 = 0xFFFF_FFFF;
const DEFAULT_STYLE_FLAG: u8 = 0x00;

#[derive(Clone, Copy, Debug, Default)]
struct MtStyleBox {
    start: u16,
    end: u16,
    flag: u8,
    font_id: u16,
    fontsize: u8,
    color: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct HighlightBox {
    start: u16,
    end: u16,
}

#[derive(Clone, Copy, Debug, Default)]
struct HighlightColorBox {
    color: u32,
}

fn bgr_to_rgb(c: u32) -> u32 {
    ((c & 0xFF) << 16) | (c & 0xFF00) | ((c >> 16) & 0xFF)
}

fn fontsize_scale(scale: f64, fs: i32) -> u8 {
    (f64::from(fs) * scale + 0.5) as u8
}

fn mov_text_style_to_flag(style: char) -> u8 {
    match style {
        'b' => STYLE_FLAG_BOLD,
        'i' => STYLE_FLAG_ITALIC,
        'u' => STYLE_FLAG_UNDERLINE,
        _ => 0,
    }
}

/// Port of the 3GPP Timed Text (mov_text) encoder.
#[derive(Debug)]
pub struct MovTextEncoder {
    pub ass_ctx: AssSplitContext,
    ass_dialog_style: Option<AssStyle>,
    style_attributes: Vec<MtStyleBox>,
    temp: MtStyleBox,
    buffer: Vec<u8>,
    hlit: HighlightBox,
    hclr: HighlightColorBox,
    box_flags: u8,
    d: MtStyleBox,
    text_pos: u16,
    fonts: Vec<String>,
    font_scale_factor: f64,
    frame_height: i32,
    extradata: Vec<u8>,
}

impl MovTextEncoder {
    /// Port of `mov_text_encode_init` + `encode_sample_description`.
    pub fn new(subtitle_header: &str, frame_height: i32) -> Result<Self, i32> {
        let mut s = Self {
            ass_ctx: AssSplitContext::new(subtitle_header)?,
            ass_dialog_style: None,
            style_attributes: Vec::new(),
            temp: MtStyleBox::default(),
            buffer: Vec::new(),
            hlit: HighlightBox::default(),
            hclr: HighlightColorBox::default(),
            box_flags: 0,
            d: MtStyleBox::default(),
            text_pos: 0,
            fonts: Vec::new(),
            font_scale_factor: 1.0,
            frame_height,
            extradata: Vec::new(),
        };
        s.encode_sample_description()?;
        Ok(s)
    }

    /// The `tx3g` sample description produced at init.
    #[must_use]
    pub fn extradata(&self) -> &[u8] {
        &self.extradata
    }

    fn encode_sample_description(&mut self) -> Result<(), i32> {
        let ass = &self.ass_ctx;
        self.font_scale_factor = if self.frame_height != 0 && ass.script_info.play_res_y != 0 {
            f64::from(self.frame_height) / f64::from(ass.script_info.play_res_y)
        } else {
            1.0
        };
        let style = ass
            .style_get(Some("Default"))
            .cloned()
            .or_else(|| ass.styles.first().cloned());
        let mut back_color: u32 = 0;
        self.d.font_id = DEFAULT_STYLE_FONT_ID;
        self.d.fontsize = DEFAULT_STYLE_FONTSIZE;
        self.d.color = DEFAULT_STYLE_COLOR;
        self.d.flag = DEFAULT_STYLE_FLAG;
        if let Some(st) = &style {
            self.d.fontsize = fontsize_scale(self.font_scale_factor, st.font_size);
            self.d.color = (bgr_to_rgb((st.primary_color & 0x00FF_FFFF) as u32) << 8)
                | 255u32.wrapping_sub((st.primary_color as u32) >> 24);
            self.d.flag = u8::from(st.bold != 0) * STYLE_FLAG_BOLD
                | u8::from(st.italic != 0) * STYLE_FLAG_ITALIC
                | u8::from(st.underline != 0) * STYLE_FLAG_UNDERLINE;
            back_color = (bgr_to_rgb((st.back_color & 0x00FF_FFFF) as u32) << 8)
                | 255u32.wrapping_sub((st.back_color as u32) >> 24);
        }

        let mut buf: Vec<u8> = Vec::with_capacity(30);
        buf.extend_from_slice(&0u32.to_be_bytes()); // displayFlags
        buf.extend_from_slice(&[0x01, 0xFF]); // horizontal/vertical justification
        buf.extend_from_slice(&back_color.to_be_bytes());
        buf.extend_from_slice(&[0u8; 8]); // BoxRecord
        buf.extend_from_slice(&self.d.start.to_be_bytes());
        buf.extend_from_slice(&self.d.end.to_be_bytes());
        buf.extend_from_slice(&self.d.font_id.to_be_bytes());
        buf.push(self.d.flag);
        buf.push(self.d.fontsize);
        buf.extend_from_slice(&self.d.color.to_be_bytes());

        // Build font table (unique font names from the ASS header).
        if style.is_some() && !self.ass_ctx.styles.is_empty() {
            if let Some(f) = &style.as_ref().unwrap().font_name {
                if !self.fonts.contains(f) {
                    self.fonts.push(f.clone());
                }
            }
            for st in &self.ass_ctx.styles {
                if let Some(f) = &st.font_name {
                    if !self.fonts.contains(f) {
                        self.fonts.push(f.clone());
                    }
                }
            }
        } else {
            self.fonts.push("Serif".to_string());
        }

        let total_len: usize = self.fonts.iter().map(String::len).sum();
        let count = self.fonts.len();
        buf.extend_from_slice(&(SIZE_ADD + 3 * count as u32 + total_len as u32).to_be_bytes());
        buf.extend_from_slice(b"ftab");
        buf.extend_from_slice(&(count as u16).to_be_bytes());
        for (i, f) in self.fonts.iter().enumerate() {
            buf.extend_from_slice(&((i as u16) + 1).to_be_bytes());
            buf.push(f.len() as u8);
            buf.extend_from_slice(f.as_bytes());
        }
        self.extradata = buf;
        Ok(())
    }

    fn find_font_id(&self, name: Option<&str>) -> u16 {
        let Some(name) = name else {
            return 1;
        };
        for (i, f) in self.fonts.iter().enumerate() {
            if f == name {
                return i as u16 + 1;
            }
        }
        1
    }

    fn mov_text_style_start(&mut self) -> bool {
        if self.temp.start == self.text_pos {
            return true;
        }
        if self.temp.flag != self.d.flag
            || self.temp.color != self.d.color
            || self.temp.font_id != self.d.font_id
            || self.temp.fontsize != self.d.fontsize
        {
            self.temp.end = self.text_pos;
            self.style_attributes.push(self.temp);
            self.box_flags |= STYL_BOX;
        }
        self.temp = self.d;
        self.temp.start = self.text_pos;
        true
    }

    fn mov_text_style_set(&mut self, style_flags: u8) {
        if (self.temp.flag & style_flags) ^ style_flags == 0 {
            return;
        }
        if self.mov_text_style_start() {
            self.temp.flag |= style_flags;
        }
    }

    fn mov_text_color_set(&mut self, color: u32) {
        if (self.temp.color & 0xFFFF_FF00) == color {
            return;
        }
        if self.mov_text_style_start() {
            self.temp.color = (color & 0xFFFF_FF00) | (self.temp.color & 0xFF);
        }
    }

    fn mov_text_alpha_set(&mut self, alpha: u8) {
        if (self.temp.color & 0xFF) == u32::from(alpha) {
            return;
        }
        if self.mov_text_style_start() {
            self.temp.color = (self.temp.color & 0xFFFF_FF00) | u32::from(alpha);
        }
    }

    fn mov_text_font_size_set(&mut self, size: i32) {
        let size = fontsize_scale(self.font_scale_factor, size);
        if self.temp.fontsize == size {
            return;
        }
        if self.mov_text_style_start() {
            self.temp.fontsize = size;
        }
    }

    fn mov_text_font_name_set(&mut self, name: Option<&str>) {
        let font_id = self.find_font_id(name);
        if self.temp.font_id == font_id {
            return;
        }
        if self.mov_text_style_start() {
            self.temp.font_id = font_id;
        }
    }

    fn mov_text_ass_style_set(&mut self, style: Option<&AssStyle>) {
        if let Some(st) = style {
            let style_flags = u8::from(st.bold != 0) * STYLE_FLAG_BOLD
                | u8::from(st.italic != 0) * STYLE_FLAG_ITALIC
                | u8::from(st.underline != 0) * STYLE_FLAG_UNDERLINE;
            self.mov_text_style_set(style_flags);
            let color = bgr_to_rgb((st.primary_color & 0x00FF_FFFF) as u32) << 8;
            self.mov_text_color_set(color);
            let alpha = 255u32.wrapping_sub((st.primary_color as u32) >> 24) as u8;
            self.mov_text_alpha_set(alpha);
            self.mov_text_font_size_set(st.font_size);
            let name = st.font_name.clone();
            self.mov_text_font_name_set(name.as_deref());
        } else {
            self.mov_text_style_start();
        }
    }

    fn mov_text_dialog(&mut self, dialog: &AssDialog) {
        let style = self.ass_ctx.style_get(dialog.style.as_deref()).cloned();
        self.ass_dialog_style = style.clone();
        self.mov_text_ass_style_set(style.as_ref());
    }

    fn utf8_strlen(text: &[u8]) -> usize {
        let mut i = 0usize;
        let mut ret = 0usize;
        while i < text.len() {
            let c = text[i];
            if c & 0x80 == 0 {
                i += 1;
            } else if c & 0xE0 == 0xC0 {
                i += 2;
            } else if c & 0xF0 == 0xE0 {
                i += 3;
            } else if c & 0xF8 == 0xF0 {
                i += 4;
            } else {
                return 0;
            }
            ret += 1;
        }
        ret
    }

    fn encode_styl(&mut self) {
        if (self.box_flags & STYL_BOX) != 0 && !self.style_attributes.is_empty() {
            let count = self.style_attributes.len() as u16;
            self.buffer
                .extend_from_slice(&(u32::from(count) * STYLE_RECORD_SIZE + SIZE_ADD).to_be_bytes());
            self.buffer.extend_from_slice(b"styl");
            self.buffer.extend_from_slice(&count.to_be_bytes());
            for style in &self.style_attributes {
                self.buffer.extend_from_slice(&style.start.to_be_bytes());
                self.buffer.extend_from_slice(&style.end.to_be_bytes());
                self.buffer.extend_from_slice(&style.font_id.to_be_bytes());
                self.buffer.push(style.flag);
                self.buffer.push(style.fontsize);
                self.buffer.extend_from_slice(&style.color.to_be_bytes());
            }
        }
        // mov_text_cleanup
        self.style_attributes.clear();
        self.temp = self.d;
    }

    fn encode_hlit(&mut self) {
        if (self.box_flags & HLIT_BOX) != 0 {
            self.buffer.extend_from_slice(&12u32.to_be_bytes());
            self.buffer.extend_from_slice(b"hlit");
            self.buffer.extend_from_slice(&self.hlit.start.to_be_bytes());
            self.buffer.extend_from_slice(&self.hlit.end.to_be_bytes());
        }
    }

    fn encode_hclr(&mut self) {
        if (self.box_flags & HCLR_BOX) != 0 {
            self.buffer.extend_from_slice(&12u32.to_be_bytes());
            self.buffer.extend_from_slice(b"hclr");
            self.buffer.extend_from_slice(&self.hclr.color.to_be_bytes());
        }
    }

    /// Port of `mov_text_encode_frame`.
    pub fn encode(&mut self, sub: &Subtitle) -> Result<Vec<u8>, i32> {
        self.text_pos = 0;
        self.style_attributes.clear();
        self.box_flags = 0;
        self.buffer.clear();
        for rect in &sub.rects {
            if rect.rect_type != SUBTITLE_ASS {
                return Err(AVERROR_EINVAL);
            }
            let dialog = self.ass_ctx.split_dialog(rect.ass.as_deref().unwrap_or(""));
            self.mov_text_dialog(&dialog);
            let text = dialog.text.clone().unwrap_or_default();
            split_override_codes(self, text.as_bytes())?;
        }
        if self.buffer.len() > u16::MAX as usize {
            return Err(AVERROR_ERANGE);
        }
        let text_len = self.buffer.len() as u16;
        self.encode_styl();
        self.encode_hlit();
        self.encode_hclr();
        if self.buffer.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(2 + self.buffer.len());
        out.extend_from_slice(&text_len.to_be_bytes());
        out.extend_from_slice(&self.buffer);
        Ok(out)
    }
}

impl AssCodesCallbacks for MovTextEncoder {
    fn text(&mut self, text: &[u8]) {
        let utf8_len = Self::utf8_strlen(text);
        self.buffer.extend_from_slice(text);
        let n = if utf8_len != 0 { utf8_len } else { text.len() };
        self.text_pos = self.text_pos.wrapping_add(n as u16);
    }

    fn new_line(&mut self, _forced: bool) {
        self.text_pos = self.text_pos.wrapping_add(1);
        self.buffer.push(b'\n');
    }

    fn style(&mut self, style: u8, close: i32) {
        let style_flag = mov_text_style_to_flag(style as char);
        if i32::from(self.temp.flag & style_flag != 0) != close {
            return;
        }
        if self.mov_text_style_start() {
            if close == 0 {
                self.temp.flag |= style_flag;
            } else {
                self.temp.flag &= !style_flag;
            }
        }
    }

    fn color(&mut self, color: u32, color_id: u32) {
        let color = bgr_to_rgb(color) << 8;
        if color_id == 1 {
            self.mov_text_color_set(color);
        } else if color_id == 2 {
            if (self.box_flags & HCLR_BOX) == 0 {
                self.hclr.color = self.temp.color;
            }
            if (self.box_flags & HLIT_BOX) == 0 || self.hlit.start == self.text_pos {
                self.box_flags |= HCLR_BOX;
                self.box_flags |= HLIT_BOX;
                self.hlit.start = self.text_pos;
                self.hclr.color = color | (self.hclr.color & 0xFF);
            } else {
                self.hlit.end = self.text_pos;
            }
        }
    }

    fn alpha(&mut self, alpha: i32, alpha_id: u32) {
        let alpha = (255 - alpha) as u8;
        if alpha_id == 1 {
            self.mov_text_alpha_set(alpha);
        } else if alpha_id == 2 {
            if (self.box_flags & HCLR_BOX) == 0 {
                self.hclr.color = self.temp.color;
            }
            if (self.box_flags & HLIT_BOX) == 0 || self.hlit.start == self.text_pos {
                self.box_flags |= HCLR_BOX;
                self.box_flags |= HLIT_BOX;
                self.hlit.start = self.text_pos;
                self.hclr.color = (self.hclr.color & 0xFFFF_FF00) | u32::from(alpha);
            } else {
                self.hlit.end = self.text_pos;
            }
        }
    }

    fn font_name(&mut self, name: Option<&str>) {
        let name = name.map(str::to_string);
        self.mov_text_font_name_set(name.as_deref());
    }

    fn font_size(&mut self, size: i32) {
        self.mov_text_font_size_set(size);
    }

    fn cancel_overrides(&mut self, style_name: &str) {
        let style = if style_name.is_empty() {
            self.ass_dialog_style.clone()
        } else {
            self.ass_ctx.style_get(Some(style_name)).cloned()
        };
        self.mov_text_ass_style_set(style.as_ref());
    }

    fn end(&mut self) {
        self.mov_text_style_start();
    }
}

// ---------------------------------------------------------------------------
// DVD subtitle encoder (dvdsubenc.c)
// ---------------------------------------------------------------------------

/// The 16-entry global palette used by the DVD subtitle encoder
/// (`default_palette` in dvdsubenc.c).
pub const DVD_DEFAULT_PALETTE: [u32; 16] = [
    0x000000, 0x0000FF, 0x00FF00, 0xFF0000, 0xFFFF00, 0xFF00FF, 0x00FFFF, 0xFFFFFF, 0x808000, 0x8080FF,
    0x800080, 0x80FF80, 0x008080, 0xFF8080, 0x555555, 0xAAAAAA,
];

/// Options for [`DvdSubEncoder`] (the `palette` and `even_rows_fix` options,
/// plus the canvas size used for validation).
#[derive(Clone, Debug)]
pub struct DvdSubEncodeOptions {
    pub global_palette: [u32; 16],
    pub even_rows_fix: bool,
    pub canvas_width: i32,
    pub canvas_height: i32,
}

impl Default for DvdSubEncodeOptions {
    fn default() -> Self {
        Self {
            global_palette: DVD_DEFAULT_PALETTE,
            even_rows_fix: false,
            canvas_width: 0,
            canvas_height: 0,
        }
    }
}

impl DvdSubEncodeOptions {
    /// Parse a `palette` option string with the same rules as
    /// `ff_dvdsub_parse_palette` (`strtoul(p, &p, 16)`, separators `,`/space).
    #[must_use]
    pub fn parse_palette(mut p: &str) -> [u32; 16] {
        let mut palette = [0u32; 16];
        for slot in &mut palette {
            let bytes = p.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() && is_scanf_space(bytes[i]) {
                i += 1;
            }
            let mut neg = false;
            if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                neg = bytes[i] == b'-';
                i += 1;
            }
            if i + 1 < bytes.len() && bytes[i] == b'0' && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
            {
                i += 2;
            }
            let mut v: u64 = 0;
            let mut digits = 0;
            while i < bytes.len() {
                let Some(d) = (bytes[i] as char).to_digit(16) else {
                    break;
                };
                v = v.wrapping_mul(16).wrapping_add(u64::from(d));
                i += 1;
                digits += 1;
            }
            if digits == 0 {
                *slot = 0;
                p = "";
            } else {
                let v = v as u32;
                *slot = if neg { v.wrapping_neg() } else { v };
                p = &p[i..];
            }
            while let Some(c) = p.chars().next() {
                if c == ',' || c.is_whitespace() {
                    p = &p[c.len_utf8()..];
                } else {
                    break;
                }
            }
        }
        palette
    }
}

fn color_distance(a: u32, b: u32) -> i32 {
    let mut r: i32 = 0;
    let mut alpha_a: i32 = 8;
    let mut alpha_b: i32 = 8;
    let mut shift = 24i32;
    while shift >= 0 {
        let d = alpha_a
            .wrapping_mul(((a >> shift) & 0xFF) as i32)
            .wrapping_sub(alpha_b.wrapping_mul(((b >> shift) & 0xFF) as i32));
        r = r.wrapping_add(d.wrapping_mul(d));
        alpha_a = (a >> 28) as i32;
        alpha_b = (b >> 28) as i32;
        shift -= 8;
    }
    r
}

/// Port of the DVD subtitles (SPU) encoder.
#[derive(Clone, Debug, Default)]
pub struct DvdSubEncoder {
    opts: DvdSubEncodeOptions,
}

impl DvdSubEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self { opts: DvdSubEncodeOptions::default() }
    }

    #[must_use]
    pub fn with_options(opts: DvdSubEncodeOptions) -> Self {
        Self { opts }
    }

    /// The `dvdsub_init` extradata: `size: WxH\npalette: ...\n`.
    #[must_use]
    pub fn extradata(&self, width: i32, height: i32) -> Vec<u8> {
        let mut s = String::new();
        if width != 0 && height != 0 {
            s.push_str(&format!("size: {width}x{height}\n"));
        }
        s.push_str("palette:");
        for (i, c) in self.opts.global_palette.iter().enumerate() {
            s.push_str(&format!(" {:06x}{}", c & 0xFFFFFF, if i < 15 { ',' } else { '\n' }));
        }
        s.into_bytes()
    }

    fn count_colors(&self, hits: &mut [u32; 33], r: &SubtitleRect) {
        let mut count = [0u32; 256];
        let p = &r.data[0];
        let ls = r.linesize[0].max(0) as usize;
        let w = r.w.max(0) as usize;
        let h = r.h.max(0) as usize;
        for y in 0..h {
            for x in 0..w {
                if let Some(&px) = p.get(y * ls + x) {
                    count[px as usize] = count[px as usize].wrapping_add(1);
                }
            }
        }
        let palette = r.palette();
        for i in 0..256 {
            if count[i] == 0 {
                continue;
            }
            let color = palette.get(i).copied().unwrap_or(0);
            let mut m: usize = if color < 0x3300_0000 {
                0
            } else if color < 0xCC00_0000 {
                1
            } else {
                17
            };
            if m != 0 {
                let mut best_d = i32::MAX;
                let mut best_j = 0usize;
                for j in 0..16 {
                    let d = color_distance(
                        0xFF00_0000 | color,
                        0xFF00_0000 | self.opts.global_palette[j],
                    );
                    if d < best_d {
                        best_d = d;
                        best_j = j;
                    }
                }
                m += best_j;
            }
            hits[m] = hits[m].wrapping_add(count[i]);
        }
    }

    fn select_palette(&self, hits: &mut [u32; 33]) -> ([i32; 4], [u32; 4]) {
        let mut out_palette = [0i32; 4];
        let mut out_alpha = [0u32; 4];
        let mut selected = [0usize; 4];
        let mut pseudopal = [0u32; 33];
        let refcolor = [0x0000_0000u32, 0xFFFF_FFFF, 0xFF00_0000];

        hits[0] = hits[0].wrapping_mul(16);
        for i in 0..16 {
            if hits[1 + i].wrapping_add(hits[17 + i]) == 0 {
                continue;
            }
            let mut color = self.opts.global_palette[i];
            let mut bright = 0i32;
            for _ in 0..3 {
                let c = (color & 0xFF) as i32;
                if c < 0x40 || c >= 0xC0 {
                    bright += 1;
                }
                color >>= 8;
            }
            let mult = 2 + bright.min(2);
            hits[1 + i] = hits[1 + i].wrapping_mul(mult as u32);
            hits[17 + i] = hits[17 + i].wrapping_mul(mult as u32);
        }

        for i in 0..4 {
            for j in 0..33 {
                if hits[j] > hits[selected[i]] {
                    selected[i] = j;
                }
            }
            hits[selected[i]] = 0;
        }

        for i in 0..16 {
            pseudopal[1 + i] = 0x8000_0000 | self.opts.global_palette[i];
            pseudopal[17 + i] = 0xFF00_0000 | self.opts.global_palette[i];
        }
        for i in 0..3 {
            let mut best_d = color_distance(refcolor[i], pseudopal[selected[i]]);
            for j in (i + 1)..4 {
                let d = color_distance(refcolor[i], pseudopal[selected[j]]);
                if d < best_d {
                    selected.swap(i, j);
                    best_d = d;
                }
            }
        }

        for i in 0..4 {
            out_palette[i] = if selected[i] != 0 { ((selected[i] - 1) & 0xF) as i32 } else { 0 };
            out_alpha[i] = if selected[i] == 0 {
                0
            } else if selected[i] < 17 {
                0x80
            } else {
                0xFF
            };
        }
        (out_palette, out_alpha)
    }

    fn build_color_map(
        &self,
        palette: &[u32],
        out_palette: &[i32; 4],
        out_alpha: &[u32; 4],
    ) -> [i32; 256] {
        let mut cmap = [0i32; 256];
        let mut pseudopal = [0u32; 4];
        for i in 0..4 {
            pseudopal[i] = (out_alpha[i] << 24)
                | self.opts.global_palette[(out_palette[i] as usize) & 0xF];
        }
        for i in 0..256 {
            let mut best_d = i32::MAX;
            for j in 0..4 {
                let d = color_distance(pseudopal[j], palette.get(i).copied().unwrap_or(0));
                if d < best_d {
                    cmap[i] = j as i32;
                    best_d = d;
                }
            }
        }
        cmap
    }

    /// Port of `dvdsub_encode`.
    pub fn encode(&self, sub: &Subtitle) -> Result<Vec<u8>, i32> {
        if sub.rects.is_empty() {
            return Err(AVERROR_EINVAL);
        }
        for r in &sub.rects {
            if r.rect_type != SUBTITLE_BITMAP {
                return Err(AVERROR_EINVAL);
            }
        }
        let forced = sub
            .rects
            .iter()
            .any(|r| r.flags & AV_SUBTITLE_FLAG_FORCED != 0);

        let mut vrect = sub.rects[0].clone();
        let mut hits = [0u32; 33];
        let mut cmap = [0i32; 256];

        if sub.rects.len() > 1 {
            let mut xmin = sub.rects[0].x;
            let mut xmax = xmin + sub.rects[0].w;
            let mut ymin = sub.rects[0].y;
            let mut ymax = ymin + sub.rects[0].h;
            for r in &sub.rects[1..] {
                xmin = xmin.min(r.x);
                ymin = ymin.min(r.y);
                xmax = xmax.max(r.x + r.w);
                ymax = ymax.max(r.y + r.h);
            }
            vrect.x = xmin;
            vrect.y = ymin;
            vrect.w = xmax - xmin;
            vrect.h = ymax - ymin;
            image_check_size(vrect.w, vrect.h)?;
            hits[0] = (vrect.w as u32).wrapping_mul(vrect.h as u32);
            for r in &sub.rects {
                hits[0] = hits[0].wrapping_sub((r.w as u32).wrapping_mul(r.h as u32));
            }
        }

        for r in &sub.rects {
            self.count_colors(&mut hits, r);
        }
        let (out_palette, out_alpha) = self.select_palette(&mut hits);

        if sub.rects.len() > 1 {
            let mut data = vec![0u8; (vrect.w.max(0) * vrect.h.max(0)) as usize];
            vrect.linesize[0] = vrect.w;
            for r in &sub.rects {
                let cm = self.build_color_map(&r.palette(), &out_palette, &out_alpha);
                copy_rectangle(&mut data, vrect.w as usize, vrect.x, vrect.y, r, &cm);
            }
            vrect.data[0] = data;
            for i in 0..4 {
                cmap[i] = i as i32;
            }
        } else {
            cmap = self.build_color_map(&sub.rects[0].palette(), &out_palette, &out_alpha);
        }

        let w = vrect.w.max(0) as usize;
        let mut h = vrect.h.max(0) as usize;

        let mut out: Vec<u8> = vec![0u8; 4];
        let offset1 = out.len();
        dvd_encode_rle(&mut out, &vrect.data[0], 0, w * 2, w, (h + 1) >> 1, &cmap);
        let offset2 = out.len();
        dvd_encode_rle(&mut out, &vrect.data[0], w, w * 2, w, h >> 1, &cmap);

        if self.opts.even_rows_fix && (h & 1) != 0 {
            h += 1;
            out.push(0x00);
            out.push(0x00);
        }

        // Control offset.
        let control_offset = out.len();
        out[2..4].copy_from_slice(&(control_offset as u16).to_be_bytes());

        // Start display command.
        be16(&mut out, ((sub.start_display_time.wrapping_mul(90)) >> 10) as u16);
        let next_seq = (out.len() + 8 + 12 + 2) as u16;
        be16(&mut out, next_seq);
        out.push(0x03); // palette - 4 nibbles
        out.push(((out_palette[3] << 4) | out_palette[2]) as u8);
        out.push(((out_palette[1] << 4) | out_palette[0]) as u8);
        out.push(0x04); // alpha - 4 nibbles
        out.push(((out_alpha[3] & 0xF0) | (out_alpha[2] >> 4)) as u8);
        out.push(((out_alpha[1] & 0xF0) | (out_alpha[0] >> 4)) as u8);

        let x2 = vrect.x + vrect.w - 1;
        // `even_rows_fix` increments the stored height before the rect command.
        let y2 = vrect.y + h as i32 - 1;
        if (self.opts.canvas_width > 0 && x2 > self.opts.canvas_width)
            || (self.opts.canvas_height > 0 && y2 > self.opts.canvas_height)
        {
            return Err(AVERROR_EINVAL);
        }
        out.push(0x05);
        out.push((vrect.x >> 4) as u8);
        out.push(((vrect.x << 4) | ((x2 >> 8) & 0xF)) as u8);
        out.push(x2 as u8);
        out.push((vrect.y >> 4) as u8);
        out.push(((vrect.y << 4) | ((y2 >> 8) & 0xF)) as u8);
        out.push(y2 as u8);
        out.push(0x06);
        be16(&mut out, (offset1 & 0xFFFF) as u16);
        be16(&mut out, (offset2 & 0xFFFF) as u16);
        out.push(if forced { 0x00 } else { 0x01 });
        out.push(0xFF);

        // Stop display command.
        be16(&mut out, ((sub.end_display_time.wrapping_mul(90)) >> 10) as u16);
        let stop_pos = (out.len() - 2) as u16;
        be16(&mut out, stop_pos);
        out.push(0x02);
        out.push(0xFF);

        let size = out.len() as u16;
        out[0..2].copy_from_slice(&size.to_be_bytes());
        Ok(out)
    }
}

fn be16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn image_check_size(w: i32, h: i32) -> Result<(), i32> {
    if w <= 0 || h <= 0 || w > i32::MAX - 128 || h > i32::MAX - 128 {
        return Err(AVERROR_EINVAL);
    }
    if (w as u64) * (h as u64) > i32::MAX as u64 {
        return Err(AVERROR_EINVAL);
    }
    Ok(())
}

fn copy_rectangle(
    dst: &mut [u8],
    dst_ls: usize,
    dst_x: i32,
    dst_y: i32,
    src: &SubtitleRect,
    cmap: &[i32; 256],
) {
    let p = &src.data[0];
    let sls = src.linesize[0].max(0) as usize;
    let w = src.w.max(0) as usize;
    let h = src.h.max(0) as usize;
    for y in 0..h {
        for x in 0..w {
            let si = y * sls + x;
            let di = (src.y - dst_y) as usize * dst_ls + (src.x - dst_x) as usize + y * dst_ls + x;
            if si < p.len() && di < dst.len() {
                dst[di] = cmap[p[si] as usize] as u8;
            }
        }
    }
}

/// Port of `dvd_encode_rle` from dvdsubenc.c.
fn dvd_encode_rle(
    out: &mut Vec<u8>,
    bitmap: &[u8],
    start: usize,
    linesize: usize,
    w: usize,
    h: usize,
    cmap: &[i32; 256],
) {
    let mut bitbuf: u8 = 0;
    for y in 0..h {
        let row = start + y * linesize;
        let mut ncnt = 0usize;
        let mut x = 0usize;
        macro_rules! putnibble {
            ($val:expr) => {{
                let val = $val as u8;
                if ncnt & 1 == 1 {
                    out.push(bitbuf | (val & 0x0F));
                } else {
                    bitbuf = val << 4;
                }
                ncnt += 1;
            }};
        }
        while x < w {
            let color = bitmap.get(row + x).copied().unwrap_or(0);
            let mut len = 1usize;
            while x + len < w && bitmap.get(row + x + len).copied().unwrap_or(0) == color {
                len += 1;
            }
            let color = cmap[color as usize];
            if len < 0x04 {
                putnibble!((len << 2) | color as usize);
            } else if len < 0x10 {
                putnibble!(len >> 2);
                putnibble!((len << 2) | color as usize);
            } else if len < 0x40 {
                putnibble!(0);
                putnibble!(len >> 2);
                putnibble!((len << 2) | color as usize);
            } else if x + len == w {
                putnibble!(0);
                putnibble!(0);
                putnibble!(0);
                putnibble!(color as usize);
            } else {
                if len > 0xFF {
                    len = 0xFF;
                }
                putnibble!(0);
                putnibble!(len >> 6);
                putnibble!(len >> 2);
                putnibble!((len << 2) | color as usize);
            }
            x += len;
        }
        // end of line
        if ncnt & 1 == 1 {
            putnibble!(0);
        }
        // C's PUTNIBBLE post-increments ncnt; the final value is unobservable.
        let _ = ncnt;
    }
}

// ---------------------------------------------------------------------------
// XSUB encoder (xsubenc.c)
// ---------------------------------------------------------------------------

const PADDING: usize = 0;
const PADDING_COLOR: u8 = 0;

fn log2_tab(v: u32) -> u32 {
    if v == 0 { 0 } else { 31 - v.leading_zeros() }
}

#[derive(Debug, Default)]
struct BitWriter {
    out: Vec<u8>,
    acc: u32,
    nbits: u32,
    bytes: usize,
}

impl BitWriter {
    fn put_bits(&mut self, n: u32, value: u32) {
        let mask = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        self.acc = (self.acc << n) | (value & mask);
        self.nbits += n;
        while self.nbits >= 8 {
            self.nbits -= 8;
            let b = ((self.acc >> self.nbits) & 0xFF) as u8;
            self.out.push(b);
            self.bytes += 1;
        }
    }

    fn align(&mut self) {
        if self.nbits > 0 {
            let pad = 8 - self.nbits;
            self.put_bits(pad, 0);
        }
    }

    fn bytes_written(&self) -> usize {
        self.bytes
    }
}

fn put_xsub_rle(bw: &mut BitWriter, len: usize, color: u8) {
    if len <= 255 {
        let lg = log2_tab(len as u32);
        bw.put_bits(2 + ((lg >> 1) << 2), len as u32);
    } else {
        bw.put_bits(14, 0);
    }
    bw.put_bits(2, u32::from(color));
}

fn xsub_encode_rle(
    bw: &mut BitWriter,
    bitmap: &[u8],
    start: usize,
    linesize: usize,
    w: usize,
    h: usize,
) {
    for y in 0..h {
        let row = start + y * linesize;
        let mut x0 = 0usize;
        let mut color = PADDING_COLOR;
        while x0 < w {
            let mut x1 = x0;
            color = bitmap.get(row + x1).copied().unwrap_or(0) & 3;
            x1 += 1;
            while x1 < w && (bitmap.get(row + x1).copied().unwrap_or(0) & 3) == color {
                x1 += 1;
            }
            let mut len = x1 - x0;
            if PADDING != 0 && x0 == 0 {
                if color == PADDING_COLOR {
                    len += PADDING;
                } else {
                    put_xsub_rle(bw, PADDING, PADDING_COLOR);
                }
            }
            if x1 == w && color == PADDING_COLOR {
                len += PADDING + (w & 1);
            } else {
                len = len.min(255);
            }
            put_xsub_rle(bw, len, color);
            x0 += len;
        }
        if color != PADDING_COLOR && (PADDING + (w & 1)) != 0 {
            put_xsub_rle(bw, PADDING + (w & 1), PADDING_COLOR);
        }
        bw.align();
    }
}

fn make_tc(mut ms: u64, tc: &mut [i32; 4]) -> bool {
    const TC_DIVS: [u64; 3] = [1000, 60, 60];
    for i in 0..3 {
        tc[i] = (ms % TC_DIVS[i]) as i32;
        ms /= TC_DIVS[i];
    }
    tc[3] = ms as i32;
    ms > 99
}

/// Port of the DivX (XSUB) subtitle encoder.
#[derive(Clone, Debug, Default)]
pub struct XsubEncoder;

impl XsubEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Port of `xsub_encode`.
    pub fn encode(&self, sub: &Subtitle) -> Result<Vec<u8>, i32> {
        let start_time = (sub.pts / 1000) as u64;
        let end_time = start_time
            .wrapping_add(u64::from(sub.end_display_time))
            .wrapping_sub(u64::from(sub.start_display_time));
        let mut start_tc = [0i32; 4];
        let mut end_tc = [0i32; 4];

        if sub.rects.is_empty() {
            return Err(AVERROR_EINVAL);
        }
        let rect = &sub.rects[0];
        if rect.data[0].is_empty() || rect.data[1].is_empty() {
            return Err(AVERROR_EINVAL);
        }
        if make_tc(start_time, &mut start_tc) || make_tc(end_time, &mut end_tc) {
            return Err(AVERROR_EINVAL);
        }

        let mut out = Vec::new();
        out.extend_from_slice(
            format!(
                "[{:02}:{:02}:{:02}.{:03}-{:02}:{:02}:{:02}.{:03}]",
                start_tc[3], start_tc[2], start_tc[1], start_tc[0], end_tc[3], end_tc[2], end_tc[1],
                end_tc[0]
            )
            .as_bytes(),
        );

        let width = ((rect.w + 1) & !1) as u16;
        let height = ((rect.h + 1) & !1) as u16;
        out.extend_from_slice(&width.to_le_bytes());
        out.extend_from_slice(&height.to_le_bytes());
        out.extend_from_slice(&(rect.x as u16).to_le_bytes());
        out.extend_from_slice(&(rect.y as u16).to_le_bytes());
        out.extend_from_slice(&((rect.x as u16).wrapping_add(width).wrapping_sub(1)).to_le_bytes());
        out.extend_from_slice(&((rect.y as u16).wrapping_add(height).wrapping_sub(1)).to_le_bytes());

        let rlelen_pos = out.len();
        out.extend_from_slice(&[0, 0]);

        // Palette.
        let palette = rect.palette();
        for i in 0..4 {
            let c = palette.get(i).copied().unwrap_or(0);
            out.push((c >> 16) as u8);
            out.push((c >> 8) as u8);
            out.push(c as u8);
        }

        // Bitmap.
        let mut bw = BitWriter::default();
        let ls = rect.linesize[0].max(0) as usize;
        let w = rect.w.max(0) as usize;
        let h = rect.h.max(0) as usize;
        xsub_encode_rle(&mut bw, &rect.data[0], 0, ls * 2, w, (h + 1) >> 1);
        let rle_len = bw.bytes_written();
        out[rlelen_pos..rlelen_pos + 2].copy_from_slice(&(rle_len as u16).to_le_bytes());
        xsub_encode_rle(&mut bw, &rect.data[0], ls, ls * 2, w, h >> 1);

        // Enforce total height to be a multiple of 2.
        if rect.h & 1 != 0 {
            put_xsub_rle(&mut bw, w, PADDING_COLOR);
        }
        bw.align();
        out.extend_from_slice(&bw.out);

        Ok(out)
    }
}

