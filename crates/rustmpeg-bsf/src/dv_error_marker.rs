//! `dv_error_marker` bitstream filter
//! (`libavcodec/bsf/dv_error_marker.c`, release/9.1).
//!
//! Replaces the 76-byte payload of every DV video block whose 3-byte header
//! reports an error status selected by the `sta` option with a synthetic
//! "marked" block painted in the `color` option's colour.
//!
//! The DV frame is scanned in 80-byte blocks: a block is a candidate when
//! `block[0] >> 4 == 9` and bit `block[3] >> 4` is set in `sta`.  For every
//! match `block[4..80]` is overwritten with the marked block built by
//! `setdc` (a DC-only macroblock: luma DC 0x06, chroma DC 0x16, one luma and
//! then two chroma blocks per pass, exactly like C).
//!
//! Options (`AVOption` in C; builder methods here):
//! * `color` - `AV_OPT_TYPE_COLOR`, default `"yellow"`; parsed with the
//!   semantics of `av_parse_color` (CSS colour names, `#RRGGBB[AA]`,
//!   `0xRRGGBB[AA]`, bare hex, optional `@alpha`).
//! * `sta` - `AV_OPT_TYPE_FLAGS`, default `0xFFFE`; the named constants are
//!   in [`dv_error_marker::sta`].

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{error::averror, AVPacket};

/// Named values of the `sta` option (`dv_error_marker.c`).
pub mod dv_error_marker {
    pub const OK: i32 = 0x0001;
    pub const AA: i32 = 0x0004;
    pub const BA: i32 = 0x0010;
    pub const CA: i32 = 0x0040;
    pub const ERRI: i32 = 0x0080;
    pub const ERRU: i32 = 0x8000;
    pub const ERR: i32 = 0x8080;
    pub const AB: i32 = 0x0400;
    pub const BB: i32 = 0x1000;
    pub const CB: i32 = 0x4000;
    pub const A: i32 = 0x0404;
    pub const B: i32 = 0x1010;
    pub const C: i32 = 0x4040;
    pub const A_LOWER: i32 = 0x0054;
    pub const B_LOWER: i32 = 0x5400;
    pub const RES: i32 = 0x2B2A;
    pub const NOTOK: i32 = 0xD4D4;
    pub const NOTRES: i32 = 0xD4D5;
}

// ---------------------------------------------------------------------------
// libavutil/colorspace.h
// ---------------------------------------------------------------------------

const SCALEBITS: i32 = 10;
const ONE_HALF: i32 = 1 << (SCALEBITS - 1);

/// `FIX(x) = (int)(x * (1 << SCALEBITS) + 0.5)` for the constants used by the
/// JPEG RGB->YUV macros (values pre-computed with the C rounding).
const FIX_0_299: i32 = 306;
const FIX_0_587: i32 = 601;
const FIX_0_114: i32 = 117;
const FIX_0_16874: i32 = 173;
const FIX_0_33126: i32 = 339;
const FIX_0_5: i32 = 512;
const FIX_0_41869: i32 = 429;
const FIX_0_08131: i32 = 83;

/// `RGB_TO_Y_JPEG`.
fn rgb_to_y_jpeg(r: i32, g: i32, b: i32) -> i32 {
    ((FIX_0_299 * r + FIX_0_587 * g + FIX_0_114 * b + ONE_HALF) >> SCALEBITS).min(255)
}

/// `RGB_TO_U_JPEG`.
fn rgb_to_u_jpeg(r: i32, g: i32, b: i32) -> i32 {
    ((-FIX_0_16874 * r - FIX_0_33126 * g + FIX_0_5 * b + ONE_HALF - 1) >> SCALEBITS) + 128
}

/// `RGB_TO_V_JPEG`.
fn rgb_to_v_jpeg(r: i32, g: i32, b: i32) -> i32 {
    ((FIX_0_5 * r - FIX_0_41869 * g - FIX_0_08131 * b + ONE_HALF - 1) >> SCALEBITS) + 128
}

/// `setdc()` from the C filter.  `b` is the marked block, `pos` the write
/// position (the C pointer).  Writes are plain `uint8_t` stores (C wraps on
/// the `+ 128` / `- 128`).
fn setdc(
    b: &mut [u8; 76],
    color_rgba: [u8; 4],
    cblocks: i32,
    y_step: usize,
    v_step: usize,
    u_step: usize,
) {
    let r = i32::from(color_rgba[0]);
    let g = i32::from(color_rgba[1]);
    let bl = i32::from(color_rgba[2]);
    let mut pos = 0usize;
    for _ in 0..4 {
        b[pos] = (rgb_to_y_jpeg(r, g, bl) + 128) as u8;
        b[pos + 1] = 0x06;
        pos += y_step;
    }
    for _ in 0..cblocks {
        b[pos] = (rgb_to_v_jpeg(r, g, bl) - 128) as u8;
        b[pos + 1] = 0x16;
        pos += v_step;
    }
    for _ in 0..cblocks {
        b[pos] = (rgb_to_u_jpeg(r, g, bl) - 128) as u8;
        b[pos + 1] = 0x16;
        pos += u_step;
    }
}

// ---------------------------------------------------------------------------
// av_parse_color (libavutil/parseutils.c)
// ---------------------------------------------------------------------------

/// `ColorEntry color_table[]` (`libavutil/parseutils.c`), sorted like C.
const COLOR_TABLE: &[(&str, [u8; 3])] = &[
    ("AliceBlue", [0xF0, 0xF8, 0xFF]),
    ("AntiqueWhite", [0xFA, 0xEB, 0xD7]),
    ("Aqua", [0x00, 0xFF, 0xFF]),
    ("Aquamarine", [0x7F, 0xFF, 0xD4]),
    ("Azure", [0xF0, 0xFF, 0xFF]),
    ("Beige", [0xF5, 0xF5, 0xDC]),
    ("Bisque", [0xFF, 0xE4, 0xC4]),
    ("Black", [0x00, 0x00, 0x00]),
    ("BlanchedAlmond", [0xFF, 0xEB, 0xCD]),
    ("Blue", [0x00, 0x00, 0xFF]),
    ("BlueViolet", [0x8A, 0x2B, 0xE2]),
    ("Brown", [0xA5, 0x2A, 0x2A]),
    ("BurlyWood", [0xDE, 0xB8, 0x87]),
    ("CadetBlue", [0x5F, 0x9E, 0xA0]),
    ("Chartreuse", [0x7F, 0xFF, 0x00]),
    ("Chocolate", [0xD2, 0x69, 0x1E]),
    ("Coral", [0xFF, 0x7F, 0x50]),
    ("CornflowerBlue", [0x64, 0x95, 0xED]),
    ("Cornsilk", [0xFF, 0xF8, 0xDC]),
    ("Crimson", [0xDC, 0x14, 0x3C]),
    ("Cyan", [0x00, 0xFF, 0xFF]),
    ("DarkBlue", [0x00, 0x00, 0x8B]),
    ("DarkCyan", [0x00, 0x8B, 0x8B]),
    ("DarkGoldenRod", [0xB8, 0x86, 0x0B]),
    ("DarkGray", [0xA9, 0xA9, 0xA9]),
    ("DarkGreen", [0x00, 0x64, 0x00]),
    ("DarkKhaki", [0xBD, 0xB7, 0x6B]),
    ("DarkMagenta", [0x8B, 0x00, 0x8B]),
    ("DarkOliveGreen", [0x55, 0x6B, 0x2F]),
    ("Darkorange", [0xFF, 0x8C, 0x00]),
    ("DarkOrchid", [0x99, 0x32, 0xCC]),
    ("DarkRed", [0x8B, 0x00, 0x00]),
    ("DarkSalmon", [0xE9, 0x96, 0x7A]),
    ("DarkSeaGreen", [0x8F, 0xBC, 0x8F]),
    ("DarkSlateBlue", [0x48, 0x3D, 0x8B]),
    ("DarkSlateGray", [0x2F, 0x4F, 0x4F]),
    ("DarkTurquoise", [0x00, 0xCE, 0xD1]),
    ("DarkViolet", [0x94, 0x00, 0xD3]),
    ("DeepPink", [0xFF, 0x14, 0x93]),
    ("DeepSkyBlue", [0x00, 0xBF, 0xFF]),
    ("DimGray", [0x69, 0x69, 0x69]),
    ("DodgerBlue", [0x1E, 0x90, 0xFF]),
    ("FireBrick", [0xB2, 0x22, 0x22]),
    ("FloralWhite", [0xFF, 0xFA, 0xF0]),
    ("ForestGreen", [0x22, 0x8B, 0x22]),
    ("Fuchsia", [0xFF, 0x00, 0xFF]),
    ("Gainsboro", [0xDC, 0xDC, 0xDC]),
    ("GhostWhite", [0xF8, 0xF8, 0xFF]),
    ("Gold", [0xFF, 0xD7, 0x00]),
    ("GoldenRod", [0xDA, 0xA5, 0x20]),
    ("Gray", [0x80, 0x80, 0x80]),
    ("Green", [0x00, 0x80, 0x00]),
    ("GreenYellow", [0xAD, 0xFF, 0x2F]),
    ("HoneyDew", [0xF0, 0xFF, 0xF0]),
    ("HotPink", [0xFF, 0x69, 0xB4]),
    ("IndianRed", [0xCD, 0x5C, 0x5C]),
    ("Indigo", [0x4B, 0x00, 0x82]),
    ("Ivory", [0xFF, 0xFF, 0xF0]),
    ("Khaki", [0xF0, 0xE6, 0x8C]),
    ("Lavender", [0xE6, 0xE6, 0xFA]),
    ("LavenderBlush", [0xFF, 0xF0, 0xF5]),
    ("LawnGreen", [0x7C, 0xFC, 0x00]),
    ("LemonChiffon", [0xFF, 0xFA, 0xCD]),
    ("LightBlue", [0xAD, 0xD8, 0xE6]),
    ("LightCoral", [0xF0, 0x80, 0x80]),
    ("LightCyan", [0xE0, 0xFF, 0xFF]),
    ("LightGoldenRodYellow", [0xFA, 0xFA, 0xD2]),
    ("LightGreen", [0x90, 0xEE, 0x90]),
    ("LightGrey", [0xD3, 0xD3, 0xD3]),
    ("LightPink", [0xFF, 0xB6, 0xC1]),
    ("LightSalmon", [0xFF, 0xA0, 0x7A]),
    ("LightSeaGreen", [0x20, 0xB2, 0xAA]),
    ("LightSkyBlue", [0x87, 0xCE, 0xFA]),
    ("LightSlateGray", [0x77, 0x88, 0x99]),
    ("LightSteelBlue", [0xB0, 0xC4, 0xDE]),
    ("LightYellow", [0xFF, 0xFF, 0xE0]),
    ("Lime", [0x00, 0xFF, 0x00]),
    ("LimeGreen", [0x32, 0xCD, 0x32]),
    ("Linen", [0xFA, 0xF0, 0xE6]),
    ("Magenta", [0xFF, 0x00, 0xFF]),
    ("Maroon", [0x80, 0x00, 0x00]),
    ("MediumAquaMarine", [0x66, 0xCD, 0xAA]),
    ("MediumBlue", [0x00, 0x00, 0xCD]),
    ("MediumOrchid", [0xBA, 0x55, 0xD3]),
    ("MediumPurple", [0x93, 0x70, 0xD8]),
    ("MediumSeaGreen", [0x3C, 0xB3, 0x71]),
    ("MediumSlateBlue", [0x7B, 0x68, 0xEE]),
    ("MediumSpringGreen", [0x00, 0xFA, 0x9A]),
    ("MediumTurquoise", [0x48, 0xD1, 0xCC]),
    ("MediumVioletRed", [0xC7, 0x15, 0x85]),
    ("MidnightBlue", [0x19, 0x19, 0x70]),
    ("MintCream", [0xF5, 0xFF, 0xFA]),
    ("MistyRose", [0xFF, 0xE4, 0xE1]),
    ("Moccasin", [0xFF, 0xE4, 0xB5]),
    ("NavajoWhite", [0xFF, 0xDE, 0xAD]),
    ("Navy", [0x00, 0x00, 0x80]),
    ("OldLace", [0xFD, 0xF5, 0xE6]),
    ("Olive", [0x80, 0x80, 0x00]),
    ("OliveDrab", [0x6B, 0x8E, 0x23]),
    ("Orange", [0xFF, 0xA5, 0x00]),
    ("OrangeRed", [0xFF, 0x45, 0x00]),
    ("Orchid", [0xDA, 0x70, 0xD6]),
    ("PaleGoldenRod", [0xEE, 0xE8, 0xAA]),
    ("PaleGreen", [0x98, 0xFB, 0x98]),
    ("PaleTurquoise", [0xAF, 0xEE, 0xEE]),
    ("PaleVioletRed", [0xD8, 0x70, 0x93]),
    ("PapayaWhip", [0xFF, 0xEF, 0xD5]),
    ("PeachPuff", [0xFF, 0xDA, 0xB9]),
    ("Peru", [0xCD, 0x85, 0x3F]),
    ("Pink", [0xFF, 0xC0, 0xCB]),
    ("Plum", [0xDD, 0xA0, 0xDD]),
    ("PowderBlue", [0xB0, 0xE0, 0xE6]),
    ("Purple", [0x80, 0x00, 0x80]),
    ("Red", [0xFF, 0x00, 0x00]),
    ("RosyBrown", [0xBC, 0x8F, 0x8F]),
    ("RoyalBlue", [0x41, 0x69, 0xE1]),
    ("SaddleBrown", [0x8B, 0x45, 0x13]),
    ("Salmon", [0xFA, 0x80, 0x72]),
    ("SandyBrown", [0xF4, 0xA4, 0x60]),
    ("SeaGreen", [0x2E, 0x8B, 0x57]),
    ("SeaShell", [0xFF, 0xF5, 0xEE]),
    ("Sienna", [0xA0, 0x52, 0x2D]),
    ("Silver", [0xC0, 0xC0, 0xC0]),
    ("SkyBlue", [0x87, 0xCE, 0xEB]),
    ("SlateBlue", [0x6A, 0x5A, 0xCD]),
    ("SlateGray", [0x70, 0x80, 0x90]),
    ("Snow", [0xFF, 0xFA, 0xFA]),
    ("SpringGreen", [0x00, 0xFF, 0x7F]),
    ("SteelBlue", [0x46, 0x82, 0xB4]),
    ("Tan", [0xD2, 0xB4, 0x8C]),
    ("Teal", [0x00, 0x80, 0x80]),
    ("Thistle", [0xD8, 0xBF, 0xD8]),
    ("Tomato", [0xFF, 0x63, 0x47]),
    ("Turquoise", [0x40, 0xE0, 0xD0]),
    ("Violet", [0xEE, 0x82, 0xEE]),
    ("Wheat", [0xF5, 0xDE, 0xB3]),
    ("White", [0xFF, 0xFF, 0xFF]),
    ("WhiteSmoke", [0xF5, 0xF5, 0xF5]),
    ("Yellow", [0xFF, 0xFF, 0x00]),
    ("YellowGreen", [0x9A, 0xCD, 0x32]),
];

/// `av_strcasecmp` equality.
fn strcasecmp_eq(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .all(|(x, y)| x.to_ascii_lowercase() == y.to_ascii_lowercase())
}

/// `strspn(color_string2, "0123456789ABCDEFabcdef") == len`.
fn is_all_hex(s: &str) -> bool {
    s.bytes().all(|c| c.is_ascii_hexdigit())
}

/// `av_parse_color`: parses `color_string` into RGBA.
///
/// Documented limits: `random` / `bikeshed` (which call
/// `av_get_random_seed`) are not reproducible and are rejected; the
/// `@alpha` suffix only supports the decimal (`strtod`) form.  Everything
/// else follows the C algorithm, including `strtoul` accepting only plain
/// hex here (the C version also accepts leading whitespace and a sign).
pub fn av_parse_color(color_string: &str) -> Result<[u8; 4], i32> {
    let hex_offset = if color_string.starts_with('#') {
        1
    } else if color_string.starts_with("0x") {
        2
    } else {
        0
    };

    // av_strlcpy(color_string2, color_string + hex_offset, ...)
    let mut color_string2: String = color_string.chars().skip(hex_offset).take(127).collect();
    let mut tail: Option<String> = None;
    if let Some(i) = color_string2.find('@') {
        tail = Some(color_string2[i + 1..].to_owned());
        color_string2.truncate(i);
    }
    let len = color_string2.len();
    let mut rgba = [0u8, 0, 0, 255];

    if strcasecmp_eq(&color_string2, "random") || strcasecmp_eq(&color_string2, "bikeshed") {
        // av_get_random_seed() is not reproducible; not supported.
        return Err(averror(22));
    } else if hex_offset != 0 || is_all_hex(&color_string2) {
        if len != 6 && len != 8 {
            return Err(averror(22));
        }
        let rgba_val = u32::from_str_radix(&color_string2, 16).map_err(|_| averror(22))?;
        let mut v = rgba_val;
        if len == 8 {
            rgba[3] = v as u8;
            v >>= 8;
        }
        rgba[0] = (v >> 16) as u8;
        rgba[1] = (v >> 8) as u8;
        rgba[2] = v as u8;
    } else {
        match COLOR_TABLE
            .iter()
            .find(|(name, _)| strcasecmp_eq(name, &color_string2))
        {
            Some((_, rgb)) => rgba[..3].copy_from_slice(rgb),
            None => return Err(averror(22)),
        }
    }

    if let Some(alpha_string) = tail {
        let alpha: f64 = if let Some(hex) = alpha_string.strip_prefix("0x") {
            u32::from_str_radix(hex, 16).map_err(|_| averror(22))? as f64
        } else {
            let norm: f64 = alpha_string.parse().map_err(|_| averror(22))?;
            if !(0.0..=1.0).contains(&norm) {
                256.0
            } else {
                255.0 * norm
            }
        };
        if !(0.0..=255.0).contains(&alpha) {
            return Err(averror(22));
        }
        rgba[3] = alpha as u8;
    }

    Ok(rgba)
}

// ---------------------------------------------------------------------------
// The filter
// ---------------------------------------------------------------------------

/// The `dv_error_marker` bitstream filter.
#[derive(Debug, Clone)]
pub struct DvErrorMarkerBsf {
    color_rgba: [u8; 4],
    /// The `color` option failed to parse (`av_opt_set` would have failed).
    color_invalid: bool,
    sta: i32,
    marked_block: [u8; 76],
}

impl Default for DvErrorMarkerBsf {
    fn default() -> Self {
        Self {
            color_rgba: [255, 255, 0, 255], // "yellow"
            color_invalid: false,
            sta: 0xFFFE,
            marked_block: [0xFF; 76],
        }
    }
}

impl DvErrorMarkerBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `color` option (`AV_OPT_TYPE_COLOR`, default `"yellow"`).
    /// An invalid value makes `init` fail with `AVERROR(EINVAL)`, like
    /// `av_opt_set` failing in the CLI.
    #[must_use]
    pub fn color(mut self, color: &str) -> Self {
        match av_parse_color(color) {
            Ok(rgba) => self.color_rgba = rgba,
            Err(_) => self.color_invalid = true,
        }
        self
    }

    /// `sta` option (`AV_OPT_TYPE_FLAGS`, default `0xFFFE`).
    #[must_use]
    pub fn sta(mut self, sta: i32) -> Self {
        self.sta = sta;
        self
    }
}

impl BitstreamFilter for DvErrorMarkerBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if self.color_invalid {
            return Err(averror(22)); // AVERROR(EINVAL) from av_parse_color
        }
        if par.codec_id != AV_CODEC_ID_DVVIDEO {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        // dv_error_marker_init:
        //   memset(s->marked_block, -1, 76);
        //   setdc(s->marked_block, s->color_rgba, 1, 14, 10, 10);
        //   setdc(s->marked_block, s->color_rgba, 2, 10, 10,  8);
        self.marked_block = [0xFF; 76];
        let color = self.color_rgba;
        setdc(&mut self.marked_block, color, 1, 14, 10, 10);
        setdc(&mut self.marked_block, color, 2, 10, 10, 8);
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let data = packet.data();
        let stamask = self.sta;
        let mut out: Option<Vec<u8>> = None;
        let size = data.len();
        let mut i = 0usize;
        // C: for (i = 0; i < pkt->size - 79; i += 80) -- int arithmetic; with
        // size < 79 the signed bound is negative and the loop does not run.
        while (i as i64) < size as i64 - 79 {
            if (data[i] >> 4) == 9 && ((stamask >> (data[i + 3] >> 4)) & 1) != 0 {
                let buf = out.get_or_insert_with(|| data.to_vec());
                buf[i + 4..i + 80].copy_from_slice(&self.marked_block);
            }
            i += 80;
        }
        Ok(Some(match out {
            Some(bytes) => crate::packet_with_data(packet, bytes),
            None => packet.clone(),
        }))
    }

    fn name(&self) -> &'static str {
        "dv_error_marker"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;

    #[test]
    fn parse_color_variants() {
        assert_eq!(av_parse_color("yellow").unwrap(), [0xFF, 0xFF, 0x00, 0xFF]);
        assert_eq!(av_parse_color("Yellow").unwrap(), [0xFF, 0xFF, 0x00, 0xFF]);
        assert_eq!(av_parse_color("red").unwrap(), [0xFF, 0x00, 0x00, 0xFF]);
        assert_eq!(av_parse_color("#102030").unwrap(), [0x10, 0x20, 0x30, 0xFF]);
        assert_eq!(
            av_parse_color("0x102030").unwrap(),
            [0x10, 0x20, 0x30, 0xFF]
        );
        assert_eq!(
            av_parse_color("10203040").unwrap(),
            [0x10, 0x20, 0x30, 0x40]
        );
        assert_eq!(
            av_parse_color("red@0x80").unwrap(),
            [0xFF, 0x00, 0x00, 0x80]
        );
        assert_eq!(av_parse_color("red@0.5").unwrap(), [0xFF, 0x00, 0x00, 127]);
        assert!(av_parse_color("notacolor").is_err());
        assert!(av_parse_color("123456").is_ok());
        assert!(av_parse_color("12345").is_err());
        // random is not reproducible and is rejected
        assert!(av_parse_color("random").is_err());
    }

    #[test]
    fn marks_matching_blocks() {
        let mut bsf = DvErrorMarkerBsf::new();
        bsf.init(&AVCodecParameters::new(0, AV_CODEC_ID_DVVIDEO))
            .unwrap();
        let mut data = vec![0u8; 160];
        data[0] = 0x90;
        data[3] = 0xA0; // status nibble A -> matched by 0xFFFE
        data[80] = 0x90;
        data[83] = 0x00; // status nibble 0 -> not matched by 0xFFFE
        let out = bsf.filter(&AVPacket::new(&data)).unwrap().unwrap();
        assert_ne!(&out.data()[4..80], &[0u8; 76], "first block replaced");
        assert_eq!(&out.data()[84..160], &[0u8; 76], "second block kept");
        // Non-matching sta for the first block (status A) but matching for
        // the second (status 0).
        let mut bsf = DvErrorMarkerBsf::new().sta(dv_error_marker::OK);
        bsf.init(&AVCodecParameters::new(0, AV_CODEC_ID_DVVIDEO))
            .unwrap();
        let out2 = bsf.filter(&AVPacket::new(&data)).unwrap().unwrap();
        assert_eq!(
            &out2.data()[4..80],
            &[0u8; 76],
            "status A not matched by ok"
        );
        assert_ne!(&out2.data()[84..160], &[0u8; 76], "status 0 matched by ok");
    }

    #[test]
    fn short_packet_is_untouched() {
        let mut bsf = DvErrorMarkerBsf::new();
        bsf.init(&AVCodecParameters::new(0, AV_CODEC_ID_DVVIDEO))
            .unwrap();
        let data = [0x90u8; 79];
        let out = bsf.filter(&AVPacket::new(&data)).unwrap().unwrap();
        assert_eq!(out.data(), &data);
    }

    #[test]
    fn invalid_color_fails_init() {
        let mut bsf = DvErrorMarkerBsf::new().color("notacolor");
        let err = bsf
            .init(&AVCodecParameters::new(0, AV_CODEC_ID_DVVIDEO))
            .unwrap_err();
        assert_eq!(err, averror(22));
    }

    #[test]
    fn wrong_codec_is_rejected() {
        let mut bsf = DvErrorMarkerBsf::new();
        let p = AVCodecParameters::new(0, AV_CODEC_ID_H264);
        assert_eq!(bsf.init(&p), Err(averror(22)));
    }
}
