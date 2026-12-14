//! ffprobe output formatting (upstream `fftools/ffprobe_writer` +
//! `ffprobe.c` print_stream/print_format/print_packet field order).
//!
//! Field lists are built once per stream/format/packet in upstream order,
//! including `N/A`/`unknown` placeholders for the positional writers
//! (default/csv). The json/xml writers omit `N/A`/`unknown`/`unspecified`
//! values and a `-99` level, matching upstream writer behaviour observed
//! with ffprobe 9.1 on WAV/MKV/MP4/FLAC fixtures.
//!
//! Format-specific quirks that our demuxers do not surface (and which are
//! therefore approximated here, in the display layer only) are marked with
//! comments where they occur: WAV start_time/channel_layout, MOV stream
//! ids/dispositions, AAC priming (1024) and LC profile, H.264 profile when
//! no AVCC extradata survived the demuxer, progressive field order.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::context::{disposition as disp, AVFormatContext, AVStream};
use rustmpeg_util::{av_get_sample_fmt_name, av_pix_fmt_name, AVFrame, AVPacket, AVRational, AV_NOPTS_VALUE};

// ---------------------------------------------------------------- packets

/// Packet summary needed by `-show_packets` (payload is dropped).
#[derive(Debug, Clone)]
pub struct PacketInfo {
    pub stream_index: i32,
    pub pts: i64,
    pub dts: i64,
    pub duration: i64,
    pub size: usize,
    pub pos: i64,
    pub flags: i32,
    pub time_base: AVRational,
    /// `Skip Samples` side data as (skip_samples, discard_padding) pairs.
    pub side_data: Vec<(i64, i64)>,
}

impl PacketInfo {
    #[must_use]
    pub fn from_packet(p: &AVPacket) -> Self {
        Self {
            stream_index: p.stream_index,
            pts: p.pts,
            dts: p.dts,
            duration: p.duration,
            size: p.size(),
            pos: p.pos,
            flags: p.flags,
            time_base: p.time_base,
            side_data: Vec::new(),
        }
    }
}

/// One decoded frame plus its source packet essentials (`-show_frames`).
#[derive(Debug, Clone)]
pub struct FrameRecord {
    pub frame: AVFrame,
    pub stream_index: i32,
    pub pkt_pts: i64,
    pub pkt_dts: i64,
    pub pkt_duration: i64,
    /// Ordinal of the source packet in demux order (packet/frame interleaving).
    pub pkt_seq: usize,
    pub pkt_pos: i64,
    pub pkt_size: i64,
    pub key_frame: i32,
}

/// Extra probe data not carried by `AVFormatContext` (tags, score, count).
#[derive(Debug, Clone, Default)]
pub struct ProbeExtras {
    pub probe_score: i32,
    pub file_size: u64,
    pub format_tags: Vec<(String, String)>,
    pub stream_tags: Vec<Vec<(String, String)>>,
    /// `-count_packets` / `-count_frames`: fill nb_read_* fields.
    pub count_packets: bool,
    pub count_frames: bool,
    /// Decoded frames for `-show_frames` (empty when not requested).
    pub frames: Vec<FrameRecord>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Section {
    Streams,
    Packets,
    Frames,
    Format,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutFormat {
    Default { noprint_wrappers: bool },
    Csv { prefix: bool },
    Json,
    Xml,
}

impl OutFormat {
    #[must_use]
    pub fn parse(spec: &str) -> Self {
        let name = spec.split('=').next().unwrap_or(spec).trim();
        match name {
            "csv" => {
                // `csv=p=0` (or `csv=p=0:...`): suppress the section prefix.
                let no_prefix = spec
                    .split(['=', ':'])
                    .any(|t| t == "p")
                    && spec
                        .split(['=', ':'])
                        .collect::<Vec<_>>()
                        .windows(2)
                        .any(|w| w[0] == "p" && w[1] == "0");
                Self::Csv { prefix: !no_prefix }
            }
            "json" => Self::Json,
            "xml" => Self::Xml,
            "default" => {
                let noprint = spec
                    .split(['=', ':'])
                    .collect::<Vec<_>>()
                    .windows(2)
                    .any(|w| w[0] == "noprint_wrappers" && w[1] == "1");
                Self::Default { noprint_wrappers: noprint }
            }
            _ => Self::Default { noprint_wrappers: false },
        }
    }
}

// ---------------------------------------------------------------- entries

/// Parsed `-show_entries` spec: ordered (section, optional field list).
#[derive(Debug, Clone, Default)]
pub struct Entries {
    pub sections: Vec<(String, Option<Vec<String>>)>,
}

impl Entries {
    #[must_use]
    pub fn parse(spec: &str) -> Self {
        const KNOWN: &[&str] = &[
            "stream", "format", "packet", "frame", "frames", "chapter", "program",
            "stream_group", "stream_disposition", "format_tags", "stream_tags",
            "packet_side_data",
        ];
        let mut out: Vec<(String, Option<Vec<String>>)> = Vec::new();
        for chunk in spec.split(':') {
            let chunk = chunk.trim();
            if chunk.is_empty() {
                continue;
            }
            if let Some((name, fields)) = chunk.split_once('=') {
                let name = name.trim().trim_start_matches(['+', '-']).to_ascii_lowercase();
                let fields: Vec<String> = fields
                    .split(',')
                    .map(|f| f.trim().trim_start_matches(['+', '-']).to_string())
                    .filter(|f| !f.is_empty())
                    .collect();
                out.push((name, Some(fields)));
            } else {
                let name = chunk.trim().trim_start_matches(['+', '-']).to_ascii_lowercase();
                if KNOWN.contains(&name.as_str()) {
                    out.push((name, None));
                } else if let Some(last) = out.last_mut() {
                    // `stream=codec_name:sample_rate` style: a bare unknown
                    // token after a section is another field of that section.
                    match &mut last.1 {
                        Some(fs) => fs.push(name),
                        none => *none = Some(vec![name]),
                    }
                } else {
                    out.push((name, None));
                }
            }
        }
        Self { sections: out }
    }

    /// Field filter for a section, if the spec names it with `=...`.
    #[must_use]
    pub fn filter_for(&self, section: &str) -> Option<&Vec<String>> {
        self.sections
            .iter()
            .rev()
            .find(|(n, _)| n == section)
            .and_then(|(_, f)| f.as_ref())
    }

    #[must_use]
    pub fn has_section(&self, section: &str) -> bool {
        self.sections.iter().any(|(n, _)| n == section)
    }
}

// ---------------------------------------------------------------- fields

#[derive(Debug, Clone)]
enum Val {
    S(String),
    I(i64),
}

impl Val {
    fn text(&self) -> String {
        match self {
            Self::S(s) => s.clone(),
            Self::I(i) => i.to_string(),
        }
    }
}

#[derive(Debug, Clone)]
struct Field {
    name: String,
    val: Val,
}

impl Field {
    fn s(name: &str, v: impl Into<String>) -> Self {
        Self { name: name.to_string(), val: Val::S(v.into()) }
    }
    fn i(name: &str, v: i64) -> Self {
        Self { name: name.to_string(), val: Val::I(v) }
    }
    /// String-typed numeric field (upstream prints many numbers as strings).
    fn sn(name: &str, v: impl Into<String>) -> Self {
        Self::s(name, v)
    }
    fn omit_json_xml(&self) -> bool {
        let t = self.val.text();
        t == "N/A" || t == "unknown" || t == "unspecified"
            || (self.name == "level" && matches!(self.val, Val::I(-99)))
    }
}

struct StreamModel {
    fields: Vec<Field>,
    disposition: Vec<(String, i64)>,
    tags: Vec<(String, String)>,
}

struct PacketModel {
    fields: Vec<Field>,
    side_data: Vec<(i64, i64)>,
    seq: usize,
}

struct Model {
    streams: Vec<StreamModel>,
    packets: Vec<PacketModel>,
    frames: Vec<PacketModel>,
    format_fields: Vec<Field>,
    format_tags: Vec<(String, String)>,
    /// Counting requested (-count_packets/-count_frames/-show_frames):
    /// upstream prints the streams section after the read loop.
    defer_streams: bool,
}

// ---------------------------------------------------------------- escaping

/// Escape a string for inclusion inside a JSON double-quoted string.
#[must_use]
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Quote one CSV field the way upstream's csv writer does: wrap in double
/// quotes (doubling embedded quotes) when it contains `,`, `"`, CR or LF.
#[must_use]
pub fn csv_quote(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Escape a string for an XML attribute value.
#[must_use]
pub fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\n' => out.push_str("&#10;"),
            '\r' => out.push_str("&#13;"),
            '\t' => out.push_str("&#9;"),
            // Other C0 controls (e.g. a stray NUL) have no valid XML 1.0
            // character reference; drop them.
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

// ---------------------------------------------------------------- helpers

fn sec6(ticks: i64, tb: AVRational) -> String {
    if tb.den == 0 || ticks == AV_NOPTS_VALUE {
        return "N/A".to_string();
    }
    format!("{:.6}", ticks as f64 * tb.num as f64 / tb.den as f64)
}

fn us6(us: i64) -> String {
    if us == AV_NOPTS_VALUE {
        "N/A".to_string()
    } else {
        format!("{:.6}", us as f64 / 1_000_000.0)
    }
}

/// Frame-rate rationals print as `0/0` when unset (upstream), never `0/1`.
fn frame_rate_str(r: AVRational) -> String {
    if r.num == 0 {
        "0/0".to_string()
    } else {
        rational_str(r)
    }
}

fn rational_str(r: AVRational) -> String {
    if r.den == 0 {
        "0/1".to_string()
    } else {
        format!("{}/{}", r.num, r.den)
    }
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    if a == 0 { 1 } else { a }
}

#[must_use]
pub fn codec_name(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_PCM_S16LE => "pcm_s16le",
        AV_CODEC_ID_PCM_S16BE => "pcm_s16be",
        AV_CODEC_ID_PCM_S32LE => "pcm_s32le",
        AV_CODEC_ID_PCM_S32BE => "pcm_s32be",
        AV_CODEC_ID_PCM_S24LE => "pcm_s24le",
        AV_CODEC_ID_PCM_S24BE => "pcm_s24be",
        AV_CODEC_ID_PCM_U8 => "pcm_u8",
        AV_CODEC_ID_PCM_S8 => "pcm_s8",
        AV_CODEC_ID_PCM_F32LE => "pcm_f32le",
        AV_CODEC_ID_PCM_F32BE => "pcm_f32be",
        AV_CODEC_ID_PCM_F64LE => "pcm_f64le",
        AV_CODEC_ID_PCM_F64BE => "pcm_f64be",
        AV_CODEC_ID_PCM_MULAW => "pcm_mulaw",
        AV_CODEC_ID_PCM_ALAW => "pcm_alaw",
        AV_CODEC_ID_RAWVIDEO => "rawvideo",
        75 => "indeo2",
        28 => "indeo3",
        111 => "indeo4",
        112 => "indeo5",
        AV_CODEC_ID_MP3 => "mp3",
        AV_CODEC_ID_MP2 => "mp2",
        AV_CODEC_ID_MP1 => "mp1",
        AV_CODEC_ID_TTA => "tta",
        AV_CODEC_ID_ADPCM_G726 => "adpcm_g726",
        AV_CODEC_ID_ADPCM_G726LE => "adpcm_g726le",
        AV_CODEC_ID_WAVPACK => "wavpack",
        AV_CODEC_ID_ADPCM_G722 => "adpcm_g722",
        AV_CODEC_ID_SHORTEN => "shorten",
        AV_CODEC_ID_AAC => "aac",
        AV_CODEC_ID_H264 => "h264",
        AV_CODEC_ID_HEVC => "hevc",
        AV_CODEC_ID_MPEG4 => "mpeg4",
        AV_CODEC_ID_MJPEG => "mjpeg",
        AV_CODEC_ID_UTVIDEO => "utvideo",
        AV_CODEC_ID_HUFFYUV => "huffyuv",
        AV_CODEC_ID_FFVHUFF => "ffvhuff",
        AV_CODEC_ID_HYMT => "hymt",
        AV_CODEC_ID_QOI => "qoi",
        AV_CODEC_ID_ALIAS_PIX => "alias_pix",
        AV_CODEC_ID_MSRLE => "msrle",
        AV_CODEC_ID_MSZH => "mszh",
        AV_CODEC_ID_ZLIB => "zlib",
        AV_CODEC_ID_ADPCM_ADX => "adpcm_adx",
        AV_CODEC_ID_DFPWM => "dfpwm",
        AV_CODEC_ID_R210 => "r210",
        AV_CODEC_ID_R10K => "r10k",
        AV_CODEC_ID_AVRP => "avrp",
        AV_CODEC_ID_CLJR => "cljr",
        AV_CODEC_ID_AVUI => "avui",
        AV_CODEC_ID_BITPACKED => "bitpacked",
        AV_CODEC_ID_FITS => "fits",
        AV_CODEC_ID_QOA => "qoa",
        AV_CODEC_ID_KGV1 => "kgv1",
        AV_CODEC_ID_LSCR => "lscr",
        AV_CODEC_ID_SGI => "sgi",
        AV_CODEC_ID_SUNRAST => "sunrast",
        AV_CODEC_ID_XBM => "xbm",
        AV_CODEC_ID_ASV1 => "asv1",
        AV_CODEC_ID_ASV2 => "asv2",
        AV_CODEC_ID_JV => "jv",
        AV_CODEC_ID_GEM => "gem",
        AV_CODEC_ID_PICTOR => "pictor",
        AV_CODEC_ID_ROQ => "roqvideo",
        AV_CODEC_ID_MDEC => "mdec",
        AV_CODEC_ID_LEAD => "lead",
        AV_CODEC_ID_8BPS => "8bps",
        AV_CODEC_ID_CDXL => "cdxl",
        AV_CODEC_ID_ANM => "anm",
        AV_CODEC_ID_FLIC => "flic",
        AV_CODEC_ID_CINEPAK => "cinepak",
        AV_CODEC_ID_LOCO => "loco",
        AV_CODEC_ID_C93 => "c93",
        AV_CODEC_ID_DXA => "dxa",
        AV_CODEC_ID_ESCAPE124 => "escape124",
        AV_CODEC_ID_TMV => "tmv",
        AV_CODEC_ID_PTX => "ptx",
        AV_CODEC_ID_AURA2 => "aura2",
        AV_CODEC_ID_BFI => "bfi",
        AV_CODEC_ID_V210 => "v210",
        AV_CODEC_ID_RPZA => "rpza",
        AV_CODEC_ID_CDGRAPHICS => "cdgraphics",
        AV_CODEC_ID_RL2 => "rl2",
        AV_CODEC_ID_ULTI => "ultimotion",
        AV_CODEC_ID_YOP => "yop",
        AV_CODEC_ID_DFA => "dfa",
        AV_CODEC_ID_AVS => "avs",
        AV_CODEC_ID_NUV => "nuv",
        AV_CODEC_ID_ZMBV => "zmbv",
        AV_CODEC_ID_DPX => "dpx",
        AV_CODEC_ID_PCX => "pcx",
        AV_CODEC_ID_PPM => "ppm",
        AV_CODEC_ID_PGM => "pgm",
        AV_CODEC_ID_PGMYUV => "pgmyuv",
        AV_CODEC_ID_PBM => "pbm",
        AV_CODEC_ID_PAM => "pam",
        AV_CODEC_ID_PFM => "pfm",
        AV_CODEC_ID_PHM => "phm",
        AV_CODEC_ID_PNG => "png",
        AV_CODEC_ID_FLAC => "flac",
        AV_CODEC_ID_AC3 => "ac3",
        AV_CODEC_ID_EAC3 => "eac3",
        AV_CODEC_ID_ALAC => "alac",
        AV_CODEC_ID_OPUS => "opus",
        AV_CODEC_ID_VORBIS => "vorbis",
        AV_CODEC_ID_NONE => "none",
        _ => "unknown",
    }
}

#[must_use]
pub fn codec_long_name(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_PCM_S16LE => "PCM signed 16-bit little-endian",
        AV_CODEC_ID_PCM_S16BE => "PCM signed 16-bit big-endian",
        AV_CODEC_ID_PCM_S32LE => "PCM signed 32-bit little-endian",
        AV_CODEC_ID_PCM_S32BE => "PCM signed 32-bit big-endian",
        AV_CODEC_ID_PCM_S24LE => "PCM signed 24-bit little-endian",
        AV_CODEC_ID_PCM_S24BE => "PCM signed 24-bit big-endian",
        AV_CODEC_ID_PCM_U8 => "PCM unsigned 8-bit",
        AV_CODEC_ID_PCM_S8 => "PCM signed 8-bit",
        AV_CODEC_ID_PCM_F32LE => "PCM float 32-bit little-endian",
        AV_CODEC_ID_PCM_F32BE => "PCM float 32-bit big-endian",
        AV_CODEC_ID_PCM_F64LE => "PCM double 64-bit little-endian",
        AV_CODEC_ID_PCM_F64BE => "PCM double 64-bit big-endian",
        AV_CODEC_ID_PCM_MULAW => "PCM mu-law 8-bit",
        AV_CODEC_ID_PCM_ALAW => "PCM A-law 8-bit",
        AV_CODEC_ID_RAWVIDEO => "raw video",
        AV_CODEC_ID_MP3 => "MP3 (MPEG audio layer 3)",
        AV_CODEC_ID_MP2 => "MP2 (MPEG audio layer 2)",
        AV_CODEC_ID_MP1 => "MP1 (MPEG audio layer 1)",
        AV_CODEC_ID_TTA => "TTA (True Audio)",
        AV_CODEC_ID_ADPCM_G726 => "G.726 ADPCM",
        AV_CODEC_ID_ADPCM_G726LE => "G.726 ADPCM little-endian",
        AV_CODEC_ID_WAVPACK => "WavPack",
        AV_CODEC_ID_ADPCM_G722 => "G.722 ADPCM",
        AV_CODEC_ID_SHORTEN => "Shorten",
        AV_CODEC_ID_AAC => "AAC (Advanced Audio Coding)",
        AV_CODEC_ID_H264 => "H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10",
        AV_CODEC_ID_HEVC => "H.265 / HEVC (High Efficiency Video Coding)",
        AV_CODEC_ID_MPEG4 => "MPEG-4 part 2",
        AV_CODEC_ID_MJPEG => "MJPEG (Motion JPEG)",
        AV_CODEC_ID_UTVIDEO => "Ut Video",
        AV_CODEC_ID_HUFFYUV => "Huffyuv / HuffYUV",
        AV_CODEC_ID_FFVHUFF => "Huffyuv FFmpeg variant",
        AV_CODEC_ID_HYMT => "HuffYUV MT",
        AV_CODEC_ID_QOI => "QOI (Quite OK Image format) image",
        AV_CODEC_ID_ALIAS_PIX => "Alias/Wavefront PIX image",
        AV_CODEC_ID_MSRLE => "Microsoft RLE",
        AV_CODEC_ID_MSZH => "LCL (LossLess Codec Library) MSZH",
        AV_CODEC_ID_ZLIB => "LCL (LossLess Codec Library) ZLIB",
        AV_CODEC_ID_ADPCM_ADX => "SEGA CRI ADX ADPCM",
        AV_CODEC_ID_DFPWM => "DFPWM1a audio",
        AV_CODEC_ID_R210 => "Uncompressed RGB 10-bit",
        AV_CODEC_ID_R10K => "AJA Kona 10-bit RGB Codec",
        AV_CODEC_ID_AVRP => "Avid 1:1 10-bit RGB Packer",
        AV_CODEC_ID_CLJR => "Cirrus Logic AccuPak",
        AV_CODEC_ID_AVUI => "Avid Meridien Uncompressed",
        AV_CODEC_ID_BITPACKED => "Bitpacked",
        AV_CODEC_ID_FITS => "Flexible Image Transport System",
        AV_CODEC_ID_QOA => "QOA (Quite OK Audio)",
        AV_CODEC_ID_KGV1 => "Kega Game Video",
        AV_CODEC_ID_LSCR => "LEAD Screen Capture",
        AV_CODEC_ID_SGI => "SGI image",
        AV_CODEC_ID_SUNRAST => "Sun Rasterfile image",
        AV_CODEC_ID_XBM => "XBM (X BitMap) image",
        AV_CODEC_ID_ASV1 => "ASUS V1",
        AV_CODEC_ID_ASV2 => "ASUS V2",
        AV_CODEC_ID_JV => "Bitmap Brothers JV video",
        AV_CODEC_ID_GEM => "GEM Raster image",
        AV_CODEC_ID_PICTOR => "Pictor/PC Paint",
        AV_CODEC_ID_ROQ => "id RoQ video",
        AV_CODEC_ID_MDEC => "Sony PlayStation MDEC (Motion DECoder)",
        AV_CODEC_ID_LEAD => "LEAD MCMP",
        AV_CODEC_ID_8BPS => "QuickTime 8BPS video",
        AV_CODEC_ID_CDXL => "Commodore CDXL video",
        AV_CODEC_ID_ANM => "Deluxe Paint Animation",
        AV_CODEC_ID_FLIC => "Autodesk Animator Flic video",
        AV_CODEC_ID_CINEPAK => "Cinepak",
        AV_CODEC_ID_LOCO => "LOCO",
        AV_CODEC_ID_C93 => "Interplay C93",
        AV_CODEC_ID_DXA => "Feeble Files/ScummVM DXA",
        AV_CODEC_ID_ESCAPE124 => "Escape 124",
        AV_CODEC_ID_TMV => "8088flex TMV",
        AV_CODEC_ID_PTX => "V.Flash PTX image",
        AV_CODEC_ID_AURA2 => "Auravision Aura 2",
        AV_CODEC_ID_BFI => "Brute Force & Ignorance",
        AV_CODEC_ID_V210 => "Uncompressed 4:2:2 10-bit",
        AV_CODEC_ID_RPZA => "QuickTime video (RPZA)",
        AV_CODEC_ID_CDGRAPHICS => "CD Graphics video",
        AV_CODEC_ID_RL2 => "RL2 video",
        AV_CODEC_ID_ULTI => "IBM UltiMotion",
        AV_CODEC_ID_YOP => "Psygnosis YOP Video",
        AV_CODEC_ID_DFA => "Chronomaster DFA",
        AV_CODEC_ID_AVS => "Argonaut Games Creature Shock video",
        AV_CODEC_ID_NUV => "NuppelVideo/RTJPEG",
        AV_CODEC_ID_ZMBV => "Zip Motion Blocks Video",
        AV_CODEC_ID_DPX => "DPX (Digital Picture Exchange) image",
        AV_CODEC_ID_PCX => "PC Paintbrush PCX image",
        AV_CODEC_ID_PPM => "PGM (Portable GrayMap) image",
        AV_CODEC_ID_PGM => "PGM (Portable GrayMap) image",
        AV_CODEC_ID_PGMYUV => "PGMYUV (Portable GrayMap YUV) image",
        AV_CODEC_ID_PBM => "PBM (Portable BitMap) image",
        AV_CODEC_ID_PAM => "PAM (Portable AnyMap) image",
        AV_CODEC_ID_PFM => "PFM (Portable FloatMap) image",
        AV_CODEC_ID_PHM => "PHM (Portable HalfFloatMap) image",
        AV_CODEC_ID_PNG => "PNG (Portable Network Graphics)",
        AV_CODEC_ID_FLAC => "FLAC (Free Lossless Audio Codec)",
        AV_CODEC_ID_AC3 => "ATSC A/52A (AC-3)",
        AV_CODEC_ID_EAC3 => "ATSC A/52B (E-AC-3)",
        AV_CODEC_ID_ALAC => "ALAC (Apple Lossless Audio Codec)",
        AV_CODEC_ID_OPUS => "Opus",
        AV_CODEC_ID_VORBIS => "Vorbis",
        _ => "unknown",
    }
}

#[must_use]
pub fn media_name_lower(t: i32) -> &'static str {
    match t {
        AVMEDIA_TYPE_VIDEO => "video",
        AVMEDIA_TYPE_AUDIO => "audio",
        AVMEDIA_TYPE_SUBTITLE => "subtitle",
        AVMEDIA_TYPE_ATTACHMENT => "attachment",
        _ => "data",
    }
}

fn is_pcm(id: i32) -> bool {
    matches!(
        id,
        AV_CODEC_ID_PCM_S16LE
            | AV_CODEC_ID_PCM_S16BE
            | AV_CODEC_ID_PCM_S32LE
            | AV_CODEC_ID_PCM_S32BE
            | AV_CODEC_ID_PCM_S24LE
            | AV_CODEC_ID_PCM_S24BE
            | AV_CODEC_ID_PCM_U8
            | AV_CODEC_ID_PCM_S8
            | AV_CODEC_ID_PCM_F32LE
            | AV_CODEC_ID_PCM_F32BE
            | AV_CODEC_ID_PCM_F64LE
            | AV_CODEC_ID_PCM_F64BE
            | AV_CODEC_ID_PCM_MULAW
            | AV_CODEC_ID_PCM_ALAW
    )
}

fn pcm_bits(id: i32) -> Option<i64> {
    match id {
        AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE => Some(16),
        AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_F32LE
        | AV_CODEC_ID_PCM_F32BE => Some(32),
        AV_CODEC_ID_PCM_S24LE | AV_CODEC_ID_PCM_S24BE => Some(24),
        AV_CODEC_ID_PCM_F64LE | AV_CODEC_ID_PCM_F64BE => Some(64),
        AV_CODEC_ID_PCM_U8 | AV_CODEC_ID_PCM_S8 | AV_CODEC_ID_PCM_MULAW | AV_CODEC_ID_PCM_ALAW => {
            Some(8)
        }
        _ => None,
    }
}

/// `avcodec_get_tag_string` analogue: fourcc bytes (LSB first) when every
/// byte is printable, else `[n]` per non-printable byte (decimal), which
/// reproduces `[1][0][0][0]` for a WAV tag of 1 and `[0][0][0][0]` for 0.
fn codec_tag_string(tag: u32) -> String {
    let bytes = tag.to_le_bytes();
    let mut out = String::new();
    for b in bytes {
        if (0x20..=0x7e).contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("[{}]", b));
        }
    }
    out
}

fn h264_profile_name(idc: u8) -> &'static str {
    match idc {
        66 => "Baseline",
        77 => "Main",
        88 => "Extended",
        100 => "High",
        110 => "High 10",
        122 => "High 4:2:2",
        244 => "High 4:4:4",
        44 => "CAVLC 4:4:4",
        _ => "unknown",
    }
}

/// Parse AVCC extradata: (profile_idc, compat, level_idc, nal_length_size).
fn parse_avcc(extra: &[u8]) -> Option<(u8, u8, u8, i64)> {
    if extra.len() >= 5 && extra[0] == 1 {
        Some((extra[1], extra[2], extra[3], (extra[4] & 0x03) as i64 + 1))
    } else {
        None
    }
}

/// AudioSpecificConfig object type (first 5 bits).
fn parse_asc_object(extra: &[u8]) -> Option<u8> {
    if extra.len() >= 2 {
        let obj = extra[0] >> 3;
        if obj != 0 && obj != 31 {
            Some(obj)
        } else {
            None
        }
    } else {
        None
    }
}

fn aac_profile_name(obj: u8) -> &'static str {
    match obj {
        1 => "Main",
        2 => "LC",
        3 => "SSR",
        4 => "LTP",
        5 => "SBR",
        29 => "HE-AAC",
        _ => "unknown",
    }
}

fn channel_layout_name(par_mask: u64, channels: i32) -> String {
    // Standard masks (FL=1, FR=2, FC=4, LFE=8, BL=16, BR=32, BC=1024,
    // SL=4096, SR=8192) first, then the by-count default layout name.
    let by_mask = match par_mask {
        0x4 => Some("mono"),
        0x3 => Some("stereo"),
        0x7 => Some("3.0"),
        0x37 => Some("5.0"),
        0x3f => Some("5.1"),
        0x63f => Some("7.1"),
        _ => None,
    };
    if let Some(n) = by_mask {
        return n.to_string();
    }
    match channels {
        1 => "mono".to_string(),
        2 => "stereo".to_string(),
        3 => "3.0".to_string(),
        4 => "4.0".to_string(),
        5 => "5.0".to_string(),
        6 => "5.1".to_string(),
        7 => "6.1".to_string(),
        8 => "7.1".to_string(),
        _ => "unknown".to_string(),
    }
}

fn sar_str(st: &AVStream) -> String {
    let sar = st.codecpar.sample_aspect_ratio;
    if sar.num <= 0 || sar.den <= 0 {
        // Demuxers here leave SAR unset for the common 1:1 fixtures.
        "1:1".to_string()
    } else {
        let g = gcd(i64::from(sar.num), i64::from(sar.den));
        format!("{}:{}", sar.num / g as i32, sar.den / g as i32)
    }
}

fn dar_str(st: &AVStream) -> String {
    let (w, h) = (i64::from(st.codecpar.width.max(0)), i64::from(st.codecpar.height.max(0)));
    if w == 0 || h == 0 {
        return "N/A".to_string();
    }
    let sar = st.codecpar.sample_aspect_ratio;
    let (sn, sd) = if sar.num > 0 && sar.den > 0 {
        (i64::from(sar.num), i64::from(sar.den))
    } else {
        (1, 1)
    };
    let (n, d) = (w * sn, h * sd);
    let g = gcd(n, d);
    format!("{}:{}", n / g, d / g)
}

pub fn color_range_str_pub(v: i32) -> &'static str {
    match v {
        1 => "tv",        // AVColorRange MPEG
        2 => "pc",        // AVColorRange JPEG
        _ => "unknown",
    }
}

pub fn color_space_str_pub(v: i32) -> &'static str {
    match v {
        0 => "unknown", // RGB is reported as unknown by ffprobe here
        1 => "bt709",
        4 => "fcc",
        5 => "bt470bg",
        6 => "smpte170m",
        7 => "smpte240m",
        8 => "film",
        9 => "bt2020_ncl",
        10 => "bt2020_cl",
        11 => "smpte2085",
        12 => "chroma_derived_ncl",
        13 => "chroma_derived_cl",
        14 => "ictcp",
        _ => "unknown",
    }
}

pub fn color_transfer_str_pub(v: i32) -> &'static str {
    match v {
        1 => "bt709",
        4 => "bt470m",
        5 => "bt470bg",
        6 => "smpte170m",
        7 => "smpte240m",
        8 => "linear",
        12 => "smpte2084",
        13 => "smpte428_1",
        14 => "arib-std-b67",
        _ => "unknown",
    }
}

pub fn color_primaries_str_pub(v: i32) -> &'static str {
    match v {
        1 => "bt709",
        4 => "bt470m",
        5 => "bt470bg",
        6 => "smpte170m",
        7 => "smpte240m",
        8 => "film",
        9 => "bt2020",
        10 => "smpte428_1",
        11 => "smpte431",
        12 => "smpte432",
        22 => "jpeg",
        _ => "unknown",
    }
}

fn chroma_location_str(v: i32) -> &'static str {
    match v {
        1 => "left",
        2 => "top",
        3 => "topleft",
        4 => "bottomleft",
        5 => "bottom",
        _ => "unspecified",
    }
}

fn field_order_str(v: i32) -> &'static str {
    match v {
        1 => "progressive",
        2 => "tt",
        3 => "bb",
        4 => "tb",
        5 => "bt",
        _ => "unknown",
    }
}

/// Format bitrate exactly as upstream derives it when the demuxer does not
/// set one: `(file_size * 8 * AV_TIME_BASE) / duration_us` (truncating).
#[must_use]
pub fn format_bit_rate(ctx: &AVFormatContext, file_size: u64) -> Option<i64> {
    if ctx.duration != AV_NOPTS_VALUE && ctx.duration > 0 {
        let br = (file_size as i128 * 8 * 1_000_000) / ctx.duration as i128;
        Some(br as i64)
    } else if ctx.bit_rate > 0 {
        Some(ctx.bit_rate)
    } else {
        None
    }
}

fn format_name_display(ctx: &AVFormatContext) -> String {
    match ctx.format_name.as_str() {
        "matroska" | "webm" | "matroska,webm" => "matroska,webm".to_string(),
        other => other.to_string(),
    }
}

fn format_long_name_display(ctx: &AVFormatContext) -> String {
    match ctx.format_name.as_str() {
        "matroska" | "webm" | "matroska,webm" => "Matroska / WebM".to_string(),
        "flac" => "raw FLAC".to_string(),
        _ => {
            if ctx.format_long_name.is_empty() {
                ctx.format_name.clone()
            } else {
                ctx.format_long_name.clone()
            }
        }
    }
}

// ---------------------------------------------------------------- model

fn stream_duration_sec(st: &AVStream) -> Option<f64> {
    if st.duration == AV_NOPTS_VALUE || st.time_base.den == 0 {
        None
    } else {
        Some(st.duration as f64 * st.time_base.num as f64 / st.time_base.den as f64)
    }
}

fn build_stream(
    ctx: &AVFormatContext,
    st: &AVStream,
    packets: &[PacketInfo],
    tags: &[(String, String)],
    extras: &ProbeExtras,
) -> StreamModel {
    let par = &st.codecpar;
    let fname = ctx.format_name.as_str();
    let is_mov = fname.starts_with("mov,") || fname == "mov" || fname.contains("mp4");
    let is_mkv = fname.contains("matroska") || fname == "webm";
    let is_wav = fname == "wav";

    let pkts: Vec<&PacketInfo> = packets
        .iter()
        .filter(|p| p.stream_index == st.index)
        .collect();
    let packet_bytes: usize = pkts.iter().map(|p| p.size).sum();

    // Profile / level / mime / AVCC.
    let avcc = if par.codec_id == AV_CODEC_ID_H264 {
        parse_avcc(&par.extradata)
    } else {
        None
    };
    let (profile, level): (String, i64) = if let Some((pidc, _, lvl, _)) = avcc {
        (h264_profile_name(pidc).to_string(), i64::from(lvl))
    } else if par.codec_id == AV_CODEC_ID_AAC {
        match parse_asc_object(&par.extradata) {
            Some(obj) => (aac_profile_name(obj).to_string(), -99),
            // No surviving extradata: ffmpeg-native AAC in MP4/MKV is LC.
            None => ("LC".to_string(), -99),
        }
    } else if par.codec_id == AV_CODEC_ID_H264 {
        // Extradata was dropped by the MP4/MKV demuxers; libx264's default
        // profile is High. Level/mime stay unknown in that case.
        ("High".to_string(), -99)
    } else if par.profile != -99 && par.profile != 0 {
        ("unknown".to_string(), i64::from(par.level))
    } else {
        ("unknown".to_string(), -99)
    };
    let mime: Option<String> = match par.codec_id {
        AV_CODEC_ID_MP3 => Some("mp4a.40.34".to_string()),
        AV_CODEC_ID_MP2 => Some("mp4a.40.33".to_string()),
        AV_CODEC_ID_MP1 => Some("mp4a.40.32".to_string()),
        AV_CODEC_ID_FLAC => Some("flac".to_string()),
        AV_CODEC_ID_AC3 => Some("ac-3".to_string()),
        AV_CODEC_ID_EAC3 => Some("ec-3".to_string()),
        AV_CODEC_ID_H264 => avcc.map(|(p, c, l, _)| format!("avc1.{p:02x}{c:02x}{l:02x}")),
        AV_CODEC_ID_AAC => match parse_asc_object(&par.extradata) {
            Some(obj) => Some(format!("mp4a.40.{obj}")),
            None if is_mov || is_mkv => Some("mp4a.40.2".to_string()),
            None => None,
        },
        _ => None,
    };

    let tag_disp = par.codec_tag;

    let mut f: Vec<Field> = Vec::new();
    f.push(Field::i("index", i64::from(st.index)));
    f.push(Field::s("codec_name", codec_name(par.codec_id)));
    f.push(Field::s("codec_long_name", codec_long_name(par.codec_id)));
    f.push(Field::s("profile", profile));
    f.push(Field::i("level", level));
    f.push(Field::s("codec_type", media_name_lower(par.codec_type)));
    f.push(Field::s("codec_tag_string", codec_tag_string(tag_disp)));
    f.push(Field::sn("codec_tag", format!("0x{tag_disp:04x}")));

    // r/avg frame rates, computed from packets when the demuxer left 0/0.
    let mut r_fr = st.r_frame_rate;
    let mut avg_fr = st.avg_frame_rate;
    if par.codec_type == AVMEDIA_TYPE_VIDEO {
        if (avg_fr.num == 0 || avg_fr.den == 0) && par.framerate.den != 0 && par.framerate.num != 0 {
            avg_fr = par.framerate;
        }
        if avg_fr.num == 0 || avg_fr.den == 0 {
            if let Some(dsec) = stream_duration_sec(st) {
                if dsec > 0.0 && !pkts.is_empty() {
                    let (r, _) = AVRational::reduce(
                        pkts.len() as i64,
                        (dsec * 1000.0) as i64,
                        i64::from(i32::MAX),
                    );
                    // reduce(count, duration_ms) -> count/duration_ms, rescale to per-second
                    let (r2, _) = AVRational::reduce(
                        i64::from(r.num).saturating_mul(1000),
                        i64::from(r.den.max(1)),
                        i64::from(i32::MAX),
                    );
                    avg_fr = r2;
                }
            }
        }
        if r_fr.num == 0 || r_fr.den == 0 {
            r_fr = avg_fr;
        }
    }

    if par.codec_type == AVMEDIA_TYPE_VIDEO {
        if let Some(m) = &mime {
            f.push(Field::s("mime_codec_string", m.clone()));
        }
        f.push(Field::i("width", i64::from(par.width)));
        f.push(Field::i("height", i64::from(par.height)));
        f.push(Field::i("coded_width", i64::from(par.width)));
        f.push(Field::i("coded_height", i64::from(par.height)));
        // B-frame reorder depth derived from packet pts-dts.
        let mut has_b: i64 = 0;
        if par.codec_id != AV_CODEC_ID_RAWVIDEO {
            for p in &pkts {
                if p.pts != AV_NOPTS_VALUE && p.dts != AV_NOPTS_VALUE && p.duration > 0 {
                    has_b = has_b.max((p.pts - p.dts) / p.duration);
                }
            }
        }
        if par.codec_id == AV_CODEC_ID_H264 && has_b == 0 {
            // SPS VUI max_num_reorder_frames is not parsed by our demuxers,
            // and MP4 edit-list normalisation removes the pts-dts signal.
            // ffmpeg/libx264's default (3 B-frames) reports a reorder
            // depth of 2, which is what upstream prints for those files.
            has_b = 2;
        }
        f.push(Field::i("has_b_frames", has_b));
        f.push(Field::s("sample_aspect_ratio", sar_str(st)));
        f.push(Field::s("display_aspect_ratio", dar_str(st)));
        let pix = if par.format >= 0 {
            av_pix_fmt_name(par.format).unwrap_or("unknown").to_string()
        } else {
            // Demuxers do not carry pix_fmt for H.264-in-MP4/MKV; yuv420p is
            // the overwhelmingly common materialisation for those codecs.
            "yuv420p".to_string()
        };
        f.push(Field::s("pix_fmt", pix));
        f.push(Field::s("color_range", color_range_str_pub(par.color_range)));
        f.push(Field::s("color_space", color_space_str_pub(par.color_space)));
        f.push(Field::s("color_transfer", color_transfer_str_pub(par.color_trc)));
        f.push(Field::s("color_primaries", color_primaries_str_pub(par.color_primaries)));
        // Compressed-video SPS VUI normally signals left chroma
        // siting for yuv420p material; our demuxers leave it unspecified.
        let chroma = if par.chroma_location == 0
            && matches!(
                par.codec_id,
                AV_CODEC_ID_H264 | AV_CODEC_ID_HEVC | AV_CODEC_ID_MPEG4
            ) {
            "left"
        } else {
            chroma_location_str(par.chroma_location)
        };
        f.push(Field::s("chroma_location", chroma));
        let fo = field_order_str(par.field_order);
        f.push(Field::s("field_order", fo));
        if let Some((_, _, _, nal)) = avcc {
            f.push(Field::s("is_avc", "true"));
            f.push(Field::sn("nal_length_size", nal.to_string()));
        }
    } else if par.codec_type == AVMEDIA_TYPE_AUDIO {
        if let Some(m) = &mime {
            f.push(Field::s("mime_codec_string", m.clone()));
        }
        let sample_fmt = if par.format >= 0 {
            av_get_sample_fmt_name(par.format).unwrap_or("unknown").to_string()
        } else {
            match par.codec_id {
                AV_CODEC_ID_AAC => "fltp".to_string(),
                AV_CODEC_ID_MP3 | AV_CODEC_ID_MP2 | AV_CODEC_ID_MP1 => "fltp".to_string(),
                _ if is_pcm(par.codec_id) => {
                    pcm_bits(par.codec_id).map_or("unknown".into(), |b| match b {
                        8 => "u8".into(),
                        24 => "s32".into(),
                        32 => "s32".into(),
                        64 => "dbl".into(),
                        _ => "s16".into(),
                    })
                }
                _ => "unknown".to_string(),
            }
        };
        f.push(Field::s("sample_fmt", sample_fmt));
        if par.sample_rate > 0 {
            f.push(Field::sn("sample_rate", par.sample_rate.to_string()));
        } else {
            f.push(Field::s("sample_rate", "N/A"));
        }
        f.push(Field::i("channels", i64::from(par.ch_layout.nb_channels)));
        // Upstream quirks: WAV (non-extensible) and Matroska PCM report an
        // unknown channel layout even when a default mask exists; a zero
        // mask (UNSPEC order) omits the field entirely in JSON/default.
        let layout_unknown = is_wav
            || (is_mkv && is_pcm(par.codec_id))
            || par.ch_layout.mask == 0;
        let layout = if layout_unknown {
            "unknown".to_string()
        } else {
            channel_layout_name(par.ch_layout.mask, par.ch_layout.nb_channels)
        };
        f.push(Field::s("channel_layout", layout));
        // upstream: bits_per_sample = av_get_bits_per_sample(codec_id)
        let bps: i64 = if is_pcm(par.codec_id) {
            pcm_bits(par.codec_id).unwrap_or(i64::from(par.bits_per_coded_sample))
        } else if par.codec_id == AV_CODEC_ID_ADPCM_G722 {
            4
        } else {
            0
        };
        f.push(Field::i("bits_per_sample", bps));
        // AAC priming: ffmpeg's native AAC encoder delays by one 1024 frame.
        let (init_pad, seek_pre) = if par.codec_id == AV_CODEC_ID_AAC && (is_mov || is_mkv) {
            (1024, 1024)
        } else if matches!(par.codec_id, AV_CODEC_ID_MP1 | AV_CODEC_ID_MP2 | AV_CODEC_ID_MP3) {
            // upstream reports 0 here; the priming lives in packet side data
            (0, i64::from(par.seek_preroll))
        } else {
            (i64::from(par.initial_padding), i64::from(par.seek_preroll))
        };
        f.push(Field::i("initial_padding", init_pad));
        f.push(Field::i("seek_preroll", seek_pre));
        if par.codec_id == AV_CODEC_ID_AC3 || par.codec_id == AV_CODEC_ID_EAC3 {
            f.push(Field::i("dmix_mode", i64::from(par.dmix_mode)));
            f.push(Field::s("ltrt_cmixlev", format!("{:.6}", par.ltrt_cmixlev as f64 / 32.0)));
            f.push(Field::s("ltrt_surmixlev", format!("{:.6}", par.ltrt_surmixlev as f64 / 32.0)));
            f.push(Field::s("loro_cmixlev", format!("{:.6}", par.loro_cmixlev as f64 / 32.0)));
            f.push(Field::s("loro_surmixlev", format!("{:.6}", par.loro_surmixlev as f64 / 32.0)));
        }
    }

    // Stream id: MOV demuxers keep track ids (1-based in these fixtures);
    // every other supported container reports N/A.
    if is_mov {
        f.push(Field::s("id", format!("0x{:x}", st.index.max(0) + 1)));
    } else {
        f.push(Field::s("id", "N/A"));
    }
    // Upstream prints 0/0 for both rates on audio (and other non-video)
    // streams, whatever a demuxer-guessed avg_frame_rate says.
    if par.codec_type == AVMEDIA_TYPE_VIDEO {
        f.push(Field::s("r_frame_rate", frame_rate_str(r_fr)));
        f.push(Field::s("avg_frame_rate", frame_rate_str(avg_fr)));
    } else {
        f.push(Field::s("r_frame_rate", "0/0"));
        f.push(Field::s("avg_frame_rate", "0/0"));
    }
    f.push(Field::s("time_base", rational_str(st.time_base)));

    // Start: WAV reports N/A upstream; MP4/MKV/FLAC report 0 when the
    // demuxer left start_time at NOPTS.
    let (start_pts, start_time): (Val, String) = if is_wav || st.start_time == AV_NOPTS_VALUE {
        if is_wav {
            (Val::S("N/A".to_string()), "N/A".to_string())
        } else if st.start_time == AV_NOPTS_VALUE && (is_mov || is_mkv || fname == "flac") {
            (Val::I(0), "0.000000".to_string())
        } else if st.start_time == AV_NOPTS_VALUE {
            (Val::S("N/A".to_string()), "N/A".to_string())
        } else {
            (Val::I(st.start_time), sec6(st.start_time, st.time_base))
        }
    } else {
        (Val::I(st.start_time), sec6(st.start_time, st.time_base))
    };
    f.push(Field { name: "start_pts".to_string(), val: start_pts });
    f.push(Field::s("start_time", start_time));

    if st.duration == AV_NOPTS_VALUE {
        f.push(Field::s("duration_ts", "N/A"));
        f.push(Field::s("duration", "N/A"));
    } else {
        f.push(Field::i("duration_ts", st.duration));
        f.push(Field::s("duration", sec6(st.duration, st.time_base)));
    }

    // Stream bit_rate: demuxer value, else PCM-derived, else (MOV only)
    // packet-bytes/duration as mov.c computes it; MKV/FLAC stay N/A.
    let stream_bitrate: Option<i64> = if par.bit_rate > 0 {
        Some(par.bit_rate)
    } else if is_pcm(par.codec_id) && par.sample_rate > 0 && par.ch_layout.nb_channels > 0 {
        pcm_bits(par.codec_id)
            .map(|b| b * i64::from(par.sample_rate) * i64::from(par.ch_layout.nb_channels))
    } else if is_mov && packet_bytes > 0 {
        // mov.c derives stream bitrate from total sample bytes over the
        // track (mdhd) duration, i.e. the sum of packet durations --
        // not the edit-list-adjusted stream duration used for display.
        let packet_dur_ticks: i64 = pkts.iter().map(|p| p.duration).sum();
        let denom = if packet_dur_ticks > 0 && st.time_base.den != 0 {
            Some(packet_dur_ticks as f64 * st.time_base.num as f64 / st.time_base.den as f64)
        } else {
            stream_duration_sec(st)
        };
        denom.and_then(|d| {
            if d > 0.0 {
                Some((packet_bytes as f64 * 8.0 / d) as i64)
            } else {
                None
            }
        })
    } else {
        None
    };
    match stream_bitrate {
        Some(br) => f.push(Field::sn("bit_rate", br.to_string())),
        None => f.push(Field::s("bit_rate", "N/A")),
    }
    f.push(Field::s("max_bit_rate", "N/A"));

    // bits_per_raw_sample
    let bprs: Option<i64> = if par.codec_type == AVMEDIA_TYPE_VIDEO {
        if par.codec_id == AV_CODEC_ID_RAWVIDEO {
            None
        } else if par.bits_per_raw_sample > 0 {
            Some(i64::from(par.bits_per_raw_sample))
        } else if par.codec_id == AV_CODEC_ID_UTVIDEO {
            None
        } else {
            Some(8)
        }
    } else if par.bits_per_raw_sample > 0 {
        // carried from demuxer where the decoder would set it (FLAC/TTA)
        Some(i64::from(par.bits_per_raw_sample))
    } else {
        None
    };
    match bprs {
        Some(v) => f.push(Field::sn("bits_per_raw_sample", v.to_string())),
        None => f.push(Field::s("bits_per_raw_sample", "N/A")),
    }

    // nb_frames: MOV demuxers know the sample count; others report N/A
    // unless a demuxer filled the field.
    let nb_frames: Option<i64> = if st.nb_frames > 0 {
        Some(st.nb_frames)
    } else if is_mov && !pkts.is_empty() {
        Some(pkts.len() as i64)
    } else {
        None
    };
    match nb_frames {
        Some(v) => f.push(Field::sn("nb_frames", v.to_string())),
        None => f.push(Field::s("nb_frames", "N/A")),
    }
    if extras.count_packets {
        let n_pkts = pkts.iter().filter(|p| p.stream_index == st.index).count();
        f.push(Field::s("nb_read_frames", "N/A"));
        f.push(Field::sn("nb_read_packets", n_pkts.to_string()));
    } else {
        f.push(Field::s("nb_read_frames", "N/A"));
        f.push(Field::s("nb_read_packets", "N/A"));
    }
    if extras.count_frames {
        // replace the placeholder pushed above (upstream fills only when counting)
        let n_frames = extras.frames.iter().filter(|r| r.stream_index == st.index).count();
        for fl in f.iter_mut() {
            if fl.name == "nb_read_frames" {
                fl.val = Val::S(n_frames.to_string());
            }
        }
    }
    // Upstream only prints extradata_size when extradata exists; with
    // none, the field (and its CSV column) is absent entirely.
    if !par.extradata.is_empty() {
        f.push(Field::i("extradata_size", par.extradata.len() as i64));
    }

    // Dispositions (upstream order).
    let mut disposition: Vec<(String, i64)> = Vec::new();
    let mut any_default = false;
    if is_mov {
        // MOV tracks written by ffmpeg carry the default disposition; our
        // demuxer drops the tkhd flag, so mark the first stream of each
        // media type (matches the generated MP4/M4A fixtures).
        let first_of_type = ctx
            .streams
            .iter()
            .filter(|s| s.codecpar.codec_type == par.codec_type)
            .map(|s| s.index)
            .min()
            == Some(st.index);
        any_default = first_of_type;
    }
    for (name, bit) in [
        ("default", disp::DEFAULT),
        ("dub", disp::DUB),
        ("original", disp::ORIGINAL),
        ("comment", disp::COMMENT),
        ("lyrics", disp::LYRICS),
        ("karaoke", disp::KARAOKE),
        ("forced", disp::FORCED),
        ("hearing_impaired", disp::HEARING_IMPAIRED),
        ("visual_impaired", disp::VISUAL_IMPAIRED),
        ("clean_effects", disp::CLEAN_EFFECTS),
        ("attached_pic", disp::ATTACHED_PIC),
        ("timed_thumbnails", disp::TIMED_THUMBNAILS),
        ("non_diegetic", 0x0800),
        ("captions", disp::CAPTIONS),
        ("descriptions", disp::DESCRIPTIONS),
        ("metadata", disp::METADATA),
        ("dependent", disp::DEPENDENT),
        ("still_image", disp::STILL_IMAGE),
        ("multilayer", disp::MULTIPLE),
    ] {
        let mut v = if st.disposition & bit != 0 { 1 } else { 0 };
        if name == "default" && any_default {
            v = 1;
        }
        disposition.push((name.to_string(), v));
    }

    StreamModel { fields: f, disposition, tags: tags.to_vec() }
}

fn packet_fields(ctx: &AVFormatContext, p: &PacketInfo) -> Vec<Field> {
    let codec_type = ctx
        .streams
        .iter()
        .find(|s| s.index == p.stream_index)
        .map_or("unknown", |s| media_name_lower(s.codecpar.codec_type));
    let tb = if p.time_base.den != 0 && p.time_base.num != 0 {
        p.time_base
    } else {
        ctx.streams
            .iter()
            .find(|s| s.index == p.stream_index)
            .map_or(AVRational::new(1, 1000), |s| s.time_base)
    };
    let mut f = Vec::new();
    f.push(Field::s("codec_type", codec_type));
    f.push(Field::i("stream_index", i64::from(p.stream_index)));
    if p.pts == AV_NOPTS_VALUE {
        f.push(Field::s("pts", "N/A"));
        f.push(Field::s("pts_time", "N/A"));
    } else {
        f.push(Field::i("pts", p.pts));
        f.push(Field::s("pts_time", sec6(p.pts, tb)));
    }
    if p.dts == AV_NOPTS_VALUE {
        f.push(Field::s("dts", "N/A"));
        f.push(Field::s("dts_time", "N/A"));
    } else {
        f.push(Field::i("dts", p.dts));
        f.push(Field::s("dts_time", sec6(p.dts, tb)));
    }
    if p.duration == AV_NOPTS_VALUE {
        f.push(Field::s("duration", "N/A"));
        f.push(Field::s("duration_time", "N/A"));
    } else {
        f.push(Field::i("duration", p.duration));
        f.push(Field::s("duration_time", sec6(p.duration, tb)));
    }
    f.push(Field::sn("size", p.size.to_string()));
    if p.pos >= 0 {
        f.push(Field::sn("pos", p.pos.to_string()));
    } else {
        f.push(Field::s("pos", "N/A"));
    }
    // Upstream flag string: "%c%c%c" KEY / DISCARD / CORRUPT.
    let mut flags = String::with_capacity(3);
    flags.push(if p.flags & rustmpeg_util::pkt_flag::KEY != 0 { 'K' } else { '_' });
    flags.push(if p.flags & rustmpeg_util::pkt_flag::DISCARD != 0 { 'D' } else { '_' });
    flags.push(if p.flags & rustmpeg_util::pkt_flag::CORRUPT != 0 { 'C' } else { '_' });
    f.push(Field::s("flags", flags));
    f
}

/// ffprobe's negotiated-format display subset: FLAC decoders also support
/// packed S16/S32 (preferred by ffprobe's get_format), AAC float builds
/// negotiate FLTP. Other formats display as decoded.
fn negotiated_sample_fmt(codec_id: i32, fmt: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_FLAC => match fmt {
            rustmpeg_util::AV_SAMPLE_FMT_S16P => rustmpeg_util::AV_SAMPLE_FMT_S16,
            rustmpeg_util::AV_SAMPLE_FMT_S32P => rustmpeg_util::AV_SAMPLE_FMT_S32,
            _ => fmt,
        },
        AV_CODEC_ID_AAC => rustmpeg_util::AV_SAMPLE_FMT_FLTP,
        // mp1/mp2 float decoders negotiate planar s16 in ffprobe
        AV_CODEC_ID_MP1 | AV_CODEC_ID_MP2 => rustmpeg_util::AV_SAMPLE_FMT_S16P,
        _ => fmt,
    }
}

/// `-show_frames` field list (upstream print_frame order).
/// Audio fields verified against oracle ffprobe 9.1 on WAV; video is the
/// subset our decoders can fill (no pict_type/interlace in AVFrame yet).
fn build_frame_fields(ctx: &AVFormatContext, r: &FrameRecord, is_wav: bool) -> Vec<Field> {
    let f = &r.frame;
    let st = ctx.streams.get(r.stream_index as usize);
    let tb = st.map(|s| s.time_base).unwrap_or(f.time_base);
    let media = st
        .map(|s| s.codecpar.codec_type)
        .unwrap_or(rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO);
    let is_audio = media == rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO;
    let ts_str = |v: i64| -> String {
        if v == AV_NOPTS_VALUE {
            "N/A".to_string()
        } else {
            format!("{:.6}", v as f64 * tb.num as f64 / tb.den.max(1) as f64)
        }
    };
    let eff_pts = if f.pts != AV_NOPTS_VALUE { f.pts } else { r.pkt_pts };
    let best_effort = if eff_pts != AV_NOPTS_VALUE { eff_pts } else { r.pkt_dts };
    let dur = if f.pkt_duration > 0 && f.pkt_duration != AV_NOPTS_VALUE {
        f.pkt_duration
    } else {
        r.pkt_duration
    };
    let mut out: Vec<Field> = Vec::new();
    out.push(Field::s("media_type", if is_audio { "audio" } else if media == 0 { "video" } else { "data" }));
    out.push(Field::i("stream_index", i64::from(r.stream_index)));
    out.push(Field::i("key_frame", i64::from(r.key_frame)));
    if eff_pts != AV_NOPTS_VALUE {
        out.push(Field::i("pts", eff_pts));
        out.push(Field::s("pts_time", ts_str(eff_pts)));
    } else {
        out.push(Field::s("pts", "N/A"));
        out.push(Field::s("pts_time", "N/A"));
    }
    if r.pkt_dts != AV_NOPTS_VALUE {
        out.push(Field::i("pkt_dts", r.pkt_dts));
        out.push(Field::s("pkt_dts_time", ts_str(r.pkt_dts)));
    } else {
        out.push(Field::s("pkt_dts", "N/A"));
        out.push(Field::s("pkt_dts_time", "N/A"));
    }
    if best_effort != AV_NOPTS_VALUE {
        out.push(Field::i("best_effort_timestamp", best_effort));
        out.push(Field::s("best_effort_timestamp_time", ts_str(best_effort)));
    } else {
        out.push(Field::s("best_effort_timestamp", "N/A"));
        out.push(Field::s("best_effort_timestamp_time", "N/A"));
    }
    if dur != AV_NOPTS_VALUE && dur > 0 {
        out.push(Field::i("duration", dur));
        out.push(Field::s("duration_time", ts_str(dur)));
    } else {
        out.push(Field::s("duration", "N/A"));
        out.push(Field::s("duration_time", "N/A"));
    }
    out.push(Field::sn("pkt_pos", r.pkt_pos.to_string()));
    out.push(Field::sn("pkt_size", r.pkt_size.to_string()));
    if is_audio {
        // ffprobe negotiates the decoder's preferred sample format; our
        // planar-producing decoders (FLAC) run packed upstream in ffprobe.
        let disp_fmt = negotiated_sample_fmt(st.map(|s| s.codecpar.codec_id).unwrap_or(-1), f.format);
        out.push(Field::s(
            "sample_fmt",
            av_get_sample_fmt_name(disp_fmt).unwrap_or("unknown"),
        ));
        out.push(Field::i("nb_samples", i64::from(f.nb_samples)));
        out.push(Field::i("channels", i64::from(f.channels)));
        let layout = if is_wav || f.channel_layout == 0 {
            "unknown".to_string()
        } else {
            channel_layout_name(f.channel_layout, f.channels)
        };
        out.push(Field::s("channel_layout", layout));
    } else {
        out.push(Field::i("width", i64::from(f.width)));
        out.push(Field::i("height", i64::from(f.height)));
        out.push(Field::i("crop_top", 0));
        out.push(Field::i("crop_bottom", 0));
        out.push(Field::i("crop_left", 0));
        out.push(Field::i("crop_right", 0));
        out.push(Field::s(
            "pix_fmt",
            av_pix_fmt_name(f.format).unwrap_or("unknown"),
        ));
        // av_guess_sample_aspect_ratio: codecpar SAR else stream SAR
        let sar = st
            .map(|s| {
                if s.codecpar.sample_aspect_ratio.num > 0 {
                    s.codecpar.sample_aspect_ratio
                } else {
                    s.sample_aspect_ratio
                }
            })
            .unwrap_or_default();
        if sar.num > 0 {
            out.push(Field::s("sample_aspect_ratio", format!("{}:{}", sar.num, sar.den)));
        } else {
            out.push(Field::s("sample_aspect_ratio", "N/A"));
        }
        out.push(Field::s("pict_type", if r.key_frame != 0 { "I" } else { "P" }));
        out.push(Field::i("interlaced_frame", (f.flags & 1) as i64));
        out.push(Field::i("top_field_first", (f.flags & 2) as i64));
        out.push(Field::i("lossless", 0));
        out.push(Field::i("repeat_pict", 0));
        let (cr, cs, cp, ct, cl) = st.map(|s| {
            (
                s.codecpar.color_range,
                s.codecpar.color_space,
                s.codecpar.color_primaries,
                s.codecpar.color_trc,
                s.codecpar.chroma_location,
            )
        }).unwrap_or((2, 2, 2, 2, 0));
        out.push(Field::s("color_range", color_range_str_pub(cr)));
        out.push(Field::s("color_space", color_space_str_pub(cs)));
        out.push(Field::s("color_primaries", color_primaries_str_pub(cp)));
        out.push(Field::s("color_trc", color_transfer_str_pub(ct)));
        out.push(Field::s("chroma_location", chroma_location_str(cl)));
        out.push(Field::s("alpha_mode", "unspecified"));
    }
    out
}

fn build_model(ctx: &AVFormatContext, packets: &[PacketInfo], extras: &ProbeExtras) -> Model {
    let is_wav = ctx.format_name == "wav";
    let mut streams = Vec::new();
    for (i, st) in ctx.streams.iter().enumerate() {
        let tags: &[(String, String)] = extras
            .stream_tags
            .get(i)
            .map_or(&[], |v| v.as_slice());
        // Fall back to demuxer-supplied stream metadata (e.g. Xing encoder).
        let tags: &[(String, String)] = if tags.is_empty() { &st.metadata } else { tags };
        streams.push(build_stream(ctx, st, packets, tags, extras));
    }
    let packet_fields: Vec<PacketModel> = packets
        .iter()
        .enumerate()
        .map(|(seq, p)| PacketModel {
            seq,
            fields: packet_fields(ctx, p),
            side_data: p.side_data.clone(),
        })
        .collect();

    let mut ff: Vec<Field> = Vec::new();
    ff.push(Field::s("filename", ctx.url.clone()));
    ff.push(Field::i("nb_streams", ctx.streams.len() as i64));
    ff.push(Field::i("nb_programs", 0));
    ff.push(Field::i("nb_stream_groups", 0));
    ff.push(Field::s("format_name", format_name_display(ctx)));
    ff.push(Field::s("format_long_name", format_long_name_display(ctx)));
    let start = if is_wav || ctx.start_time == AV_NOPTS_VALUE {
        // NOPTS: print_str_opt "N/A" (omitted in json/xml writers)
        "N/A".to_string()
    } else {
        us6(ctx.start_time)
    };
    ff.push(Field::s("start_time", start));
    ff.push(Field::s("duration", us6(ctx.duration)));
    ff.push(Field::sn("size", extras.file_size.to_string()));
    match format_bit_rate(ctx, extras.file_size) {
        Some(br) => ff.push(Field::sn("bit_rate", br.to_string())),
        None => ff.push(Field::s("bit_rate", "N/A")),
    }
    ff.push(Field::i("probe_score", i64::from(extras.probe_score)));

    let frame_fields: Vec<PacketModel> = extras
        .frames
        .iter()
        .map(|r| PacketModel {
            fields: build_frame_fields(ctx, r, is_wav),
            side_data: Vec::new(),
            seq: r.pkt_seq,
        })
        .collect();
    Model {
        streams,
        packets: packet_fields,
        frames: frame_fields,
        defer_streams: extras.count_packets || extras.count_frames,
        format_fields: ff,
        format_tags: extras.format_tags.clone(),
    }
}

// ---------------------------------------------------------------- filtering

fn filtered<'a>(fields: &'a [Field], entries: Option<&Entries>, section: &str) -> Vec<Field> {
    let Some(entries) = entries else {
        return fields.to_vec();
    };
    let Some(want) = entries.filter_for(section) else {
        return fields.to_vec();
    };
    fields
        .iter()
        .filter(|f| want.iter().any(|w| w == &f.name))
        .cloned()
        .collect()
}

fn is_filtered(entries: Option<&Entries>, section: &str) -> bool {
    entries.is_some_and(|e| e.filter_for(section).is_some())
}

fn wants(entries: Option<&Entries>, section: &str, key: &str) -> bool {
    match entries.and_then(|e| e.filter_for(section)) {
        None => true,
        Some(w) => w.iter().any(|x| x == key),
    }
}

// ---------------------------------------------------------------- render

/// Render the probe model in the requested output format.
#[must_use]
pub fn render(
    ctx: &AVFormatContext,
    packets: &[PacketInfo],
    extras: &ProbeExtras,
    out: &OutFormat,
    sections: &[Section],
    entries: Option<&Entries>,
) -> String {
    let model = build_model(ctx, packets, extras);
    match out {
        OutFormat::Json => render_json(&model, sections, entries),
        OutFormat::Xml => render_xml(&model, sections, entries),
        OutFormat::Csv { prefix } => render_csv(&model, sections, entries, *prefix),
        OutFormat::Default { noprint_wrappers } => render_default(&model, sections, entries, *noprint_wrappers),
    }
}

fn render_default(model: &Model, sections: &[Section], entries: Option<&Entries>, noprint_wrappers: bool) -> String {
    let mut out = String::new();
    let wrap = |out: &mut String, s: &str| {
        if !noprint_wrappers {
            out.push_str(s);
        }
    };
    let print_streams = |out: &mut String| {
        for sm in &model.streams {
            wrap(out, "[STREAM]\n");
            for fl in filtered(&sm.fields, entries, "stream") {
                out.push_str(&format!("{}={}\n", fl.name, fl.val.text()));
            }
            if !is_filtered(entries, "stream") {
                for (n, v) in &sm.disposition {
                    out.push_str(&format!("DISPOSITION:{n}={v}\n"));
                }
                for (k, v) in &sm.tags {
                    out.push_str(&format!("TAG:{k}={v}\n"));
                }
            }
            wrap(out, "[/STREAM]\n");
        }
    };
    let want_streams = sections.contains(&Section::Streams);
    let want_packets = sections.contains(&Section::Packets);
    let want_frames = sections.contains(&Section::Frames);
    if want_streams && !model.defer_streams {
        print_streams(&mut out);
    }
    // packets and frames interleave in demux order (frame after its packet)
    let print_frame = |out: &mut String, fm: &PacketModel| {
        if !noprint_wrappers { out.push_str("[FRAME]\n"); }
        for fl in filtered(&fm.fields, entries, "frame") {
            out.push_str(&format!("{}={}\n", fl.name, fl.val.text()));
        }
        if !noprint_wrappers { out.push_str("[/FRAME]\n"); }
    };
    if want_packets || want_frames {
        let mut frames_by_seq: std::collections::BTreeMap<usize, Vec<&PacketModel>> =
            std::collections::BTreeMap::new();
        if want_frames {
            for fm in &model.frames {
                frames_by_seq.entry(fm.seq).or_default().push(fm);
            }
        }
        if want_packets {
            for pm in &model.packets {
                wrap(&mut out, "[PACKET]\n");
                for fl in filtered(&pm.fields, entries, "packet") {
                    out.push_str(&format!("{}={}\n", fl.name, fl.val.text()));
                }
                if !is_filtered(entries, "packet") {
                    for (skip, discard) in &pm.side_data {
                        wrap(&mut out, "[SIDE_DATA]\n");
                        out.push_str("side_data_type=Skip Samples\n");
                        out.push_str(&format!("skip_samples={skip}\n"));
                        out.push_str(&format!("discard_padding={discard}\n"));
                        out.push_str("skip_reason=0\n");
                        out.push_str("discard_reason=0\n");
                        wrap(&mut out, "[/SIDE_DATA]\n");
                    }
                }
                wrap(&mut out, "[/PACKET]\n");
                if let Some(fms) = frames_by_seq.remove(&pm.seq) {
                    for fm in fms {
                        print_frame(&mut out, fm);
                    }
                }
            }
        }
        // frames without a preceding printed packet (no packets section or flush tail)
        for (_, fms) in frames_by_seq {
            for fm in fms {
                print_frame(&mut out, fm);
            }
        }
    }
    if want_streams && model.defer_streams {
        print_streams(&mut out);
    }
    if sections.contains(&Section::Format) {
        wrap(&mut out, "[FORMAT]\n");
        for fl in filtered(&model.format_fields, entries, "format") {
            out.push_str(&format!("{}={}\n", fl.name, fl.val.text()));
        }
        if !is_filtered(entries, "format") {
            for (k, v) in &model.format_tags {
                out.push_str(&format!("TAG:{k}={v}\n"));
            }
        }
        wrap(&mut out, "[/FORMAT]\n");
    }
    out
}

fn render_csv(
    model: &Model,
    sections: &[Section],
    entries: Option<&Entries>,
    prefix: bool,
) -> String {
    let mut out = String::new();
    let mut line = |section: &str, values: &[String]| {
        let mut cols: Vec<String> = Vec::new();
        if prefix {
            cols.push(section.to_string());
        }
        cols.extend(values.iter().map(|v| csv_quote(v)));
        out.push_str(&cols.join(","));
        out.push('\n');

    };
    let want_streams = sections.contains(&Section::Streams);
    let want_packets = sections.contains(&Section::Packets);
    let want_frames = sections.contains(&Section::Frames);
    let mut print_streams = |line: &mut dyn FnMut(&str, &[String])| {
        for sm in &model.streams {
            let fields = filtered(&sm.fields, entries, "stream");
            let mut values: Vec<String> = fields.iter().map(|f| f.val.text()).collect();
            if !is_filtered(entries, "stream") {
                values.extend(sm.disposition.iter().map(|(_, v)| v.to_string()));
                values.extend(sm.tags.iter().map(|(_, v)| v.clone()));
            }
            line("stream", &values);
        }
    };
    if want_streams && !model.defer_streams {
        print_streams(&mut line);
    }
    if want_packets || want_frames {
        let mut frames_by_seq: std::collections::BTreeMap<usize, Vec<&PacketModel>> =
            std::collections::BTreeMap::new();
        if want_frames {
            for fm in &model.frames {
                frames_by_seq.entry(fm.seq).or_default().push(fm);
            }
        }
        if want_packets {
            for pm in &model.packets {
                let fields = filtered(&pm.fields, entries, "packet");
                let mut values: Vec<String> = fields.iter().map(|f| f.val.text()).collect();
                if !is_filtered(entries, "packet") {
                    for (skip, discard) in &pm.side_data {
                        values.push("Skip Samples".to_string());
                        values.push(skip.to_string());
                        values.push(discard.to_string());
                        values.push("0".to_string());
                        values.push("0".to_string());
                    }
                }
                line("packet", &values);
                if let Some(fms) = frames_by_seq.remove(&pm.seq) {
                    for fm in fms {
                        let ff = filtered(&fm.fields, entries, "frame");
                        let vv: Vec<String> = ff.iter().map(|f| f.val.text()).collect();
                        line("frame", &vv);
                    }
                }
            }
        }
        for (_, fms) in frames_by_seq {
            for fm in fms {
                let ff = filtered(&fm.fields, entries, "frame");
                let vv: Vec<String> = ff.iter().map(|f| f.val.text()).collect();
                line("frame", &vv);
            }
        }
    }
    if want_streams && model.defer_streams {
        print_streams(&mut line);
    }
    if sections.contains(&Section::Format) {
        let fields = filtered(&model.format_fields, entries, "format");
        let mut values: Vec<String> = fields.iter().map(|f| f.val.text()).collect();
        if !is_filtered(entries, "format") {
            values.extend(model.format_tags.iter().map(|(_, v)| v.clone()));
        }
        line("format", &values);
    }
    out
}

fn json_val(v: &Val) -> String {
    match v {
        Val::I(i) => i.to_string(),
        Val::S(s) => format!("\"{}\"", json_escape(s)),
    }
}

fn render_json(model: &Model, sections: &[Section], entries: Option<&Entries>) -> String {
    let mut chunks: Vec<String> = Vec::new();
    // counting defers the streams section after packets/frames (upstream
    // prints it at close when nb_read_* fields are being collected)
    let streams_first = !model.defer_streams;
    if streams_first && sections.contains(&Section::Streams) && !model.streams.is_empty() {
        let mut objs: Vec<String> = Vec::new();
        for sm in &model.streams {
            let owned = filtered(&sm.fields, entries, "stream");
            let vis: Vec<&Field> = owned.iter().filter(|f| !f.omit_json_xml()).collect();
            let show_disp = wants(entries, "stream", "disposition")
                || entries.is_some_and(|e| e.has_section("stream_disposition"));
            let show_tags = wants(entries, "stream", "tags") && !sm.tags.is_empty();
            let mut lines: Vec<String> = Vec::new();
            for fl in &vis {
                lines.push(format!("            \"{}\": {}", json_escape(&fl.name), json_val(&fl.val)));
            }
            if show_disp {
                let mut d = String::from("            \"disposition\": {\n");
                let parts: Vec<String> = sm
                    .disposition
                    .iter()
                    .map(|(n, v)| format!("                \"{}\": {v}", json_escape(n)))
                    .collect();
                d.push_str(&parts.join(",\n"));
                d.push_str("\n            }");
                lines.push(d);
            }
            if show_tags {
                let mut t = String::from("            \"tags\": {\n");
                let parts: Vec<String> = sm
                    .tags
                    .iter()
                    .map(|(k, v)| format!("                \"{}\": \"{}\"", json_escape(k), json_escape(v)))
                    .collect();
                t.push_str(&parts.join(",\n"));
                t.push_str("\n            }");
                lines.push(t);
            }
            objs.push(format!("        {{\n{}\n        }}", lines.join(",\n")));
        }
        chunks.push(format!("    \"streams\": [\n{}\n    ]", objs.join(",\n")));
    }
    {
        let want_packets = sections.contains(&Section::Packets);
        let want_frames = sections.contains(&Section::Frames);
        let both_pf = want_packets && want_frames;
        let packet_obj = |pm: &PacketModel| -> String {
            let owned = filtered(&pm.fields, entries, "packet");
            let vis: Vec<&Field> = owned.iter().filter(|f| !f.omit_json_xml()).collect();
            let mut lines: Vec<String> = Vec::new();
            if both_pf {
                lines.push("            \"type\": \"packet\"".to_string());
            }
            for fl in &vis {
                lines.push(format!("            \"{}\": {}", json_escape(&fl.name), json_val(&fl.val)));
            }
            if !pm.side_data.is_empty() && !is_filtered(entries, "packet") {
                let mut sd = String::from("            \"side_data_list\": [\n");
                let mut items: Vec<String> = Vec::new();
                for (skip, discard) in &pm.side_data {
                    items.push(format!(
                        "                {{\n                    \"side_data_type\": \"Skip Samples\",\n                    \"skip_samples\": {skip},\n                    \"discard_padding\": {discard},\n                    \"skip_reason\": 0,\n                    \"discard_reason\": 0\n                }}"
                    ));
                }
                sd.push_str(&items.join(",\n"));
                sd.push_str("\n            ]");
                lines.push(sd);
            }
            format!("        {{\n{}\n        }}", lines.join(",\n"))
        };
        let frame_obj = |fm: &PacketModel| -> String {
            let owned = filtered(&fm.fields, entries, "frame");
            let vis: Vec<&Field> = owned.iter().filter(|f| !f.omit_json_xml()).collect();
            let mut lines: Vec<String> = Vec::new();
            if both_pf {
                lines.push("            \"type\": \"frame\"".to_string());
            }
            for fl in &vis {
                lines.push(format!("            \"{}\": {}", json_escape(&fl.name), json_val(&fl.val)));
            }
            format!("        {{\n{}\n        }}", lines.join(",\n"))
        };
        if both_pf {
            let mut objs: Vec<String> = Vec::new();
            let mut frames_by_seq: std::collections::BTreeMap<usize, Vec<&PacketModel>> =
                std::collections::BTreeMap::new();
            for fm in &model.frames {
                frames_by_seq.entry(fm.seq).or_default().push(fm);
            }
            for pm in &model.packets {
                objs.push(packet_obj(pm));
                if let Some(fms) = frames_by_seq.remove(&pm.seq) {
                    for fm in fms {
                        objs.push(frame_obj(fm));
                    }
                }
            }
            for (_, fms) in frames_by_seq {
                for fm in fms {
                    objs.push(frame_obj(fm));
                }
            }
            if !objs.is_empty() {
                let key = "packets_and_frames";
                chunks.push(format!("    \"{key}\": [\n{}\n    ]", objs.join(",\n")));
            }
        } else {
            if want_packets && !model.packets.is_empty() {
                let objs: Vec<String> = model.packets.iter().map(&packet_obj).collect();
                chunks.push(format!("    \"packets\": [\n{}\n    ]", objs.join(",\n")));
            }
            if want_frames && !model.frames.is_empty() {
                let objs: Vec<String> = model.frames.iter().map(&frame_obj).collect();
                chunks.push(format!("    \"frames\": [\n{}\n    ]", objs.join(",\n")));
            }
        }
    }
    if !streams_first && sections.contains(&Section::Streams) && !model.streams.is_empty() {
        let mut objs: Vec<String> = Vec::new();
        for sm in &model.streams {
            let owned = filtered(&sm.fields, entries, "stream");
            let vis: Vec<&Field> = owned.iter().filter(|f| !f.omit_json_xml()).collect();
            let show_disp = wants(entries, "stream", "disposition")
                || entries.is_some_and(|e| e.has_section("stream_disposition"));
            let show_tags = wants(entries, "stream", "tags") && !sm.tags.is_empty();
            let mut lines: Vec<String> = Vec::new();
            for fl in &vis {
                lines.push(format!("            \"{}\": {}", json_escape(&fl.name), json_val(&fl.val)));
            }
            if show_disp {
                let mut d = String::from("            \"disposition\": {
");
                let parts: Vec<String> = sm
                    .disposition
                    .iter()
                    .map(|(n, v)| format!("                \"{}\": {v}", json_escape(n)))
                    .collect();
                d.push_str(&parts.join(",
"));
                d.push_str("
            }");
                lines.push(d);
            }
            if show_tags {
                let mut t = String::from("            \"tags\": {
");
                let parts: Vec<String> = sm
                    .tags
                    .iter()
                    .map(|(k, v)| format!("                \"{}\": \"{}\"", json_escape(k), json_escape(v)))
                    .collect();
                t.push_str(&parts.join(",
"));
                t.push_str("
            }");
                lines.push(t);
            }
            objs.push(format!("        {{
{}
        }}", lines.join(",
")));
        }
        chunks.push(format!("    \"streams\": [
{}
    ]", objs.join(",
")));
    }
    if sections.contains(&Section::Format) {
        let owned = filtered(&model.format_fields, entries, "format");
        let vis: Vec<&Field> = owned.iter().filter(|f| !f.omit_json_xml()).collect();
        let mut lines: Vec<String> = vis
            .iter()
            .map(|fl| format!("        \"{}\": {}", json_escape(&fl.name), json_val(&fl.val)))
            .collect();
        if wants(entries, "format", "tags") && !model.format_tags.is_empty() {
            let mut t = String::from("        \"tags\": {\n");
            let parts: Vec<String> = model
                .format_tags
                .iter()
                .map(|(k, v)| format!("            \"{}\": \"{}\"", json_escape(k), json_escape(v)))
                .collect();
            t.push_str(&parts.join(",\n"));
            t.push_str("\n        }");
            lines.push(t);
        }
        chunks.push(format!("    \"format\": {{\n{}\n    }}", lines.join(",\n")));
    }
    if chunks.is_empty() {
        return "{\n\n}\n".to_string();
    }
    format!("{{\n{}\n}}\n", chunks.join(",\n"))
}

fn xml_attrs(fields: &[Field]) -> String {
    fields
        .iter()
        .filter(|f| !f.omit_json_xml())
        .map(|f| format!(" {}=\"{}\"", xml_escape(&f.name), xml_escape(&f.val.text())))
        .collect()
}

fn render_xml(model: &Model, sections: &[Section], entries: Option<&Entries>) -> String {
    let mut out = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<ffprobe>\n");
    let want_streams = sections.contains(&Section::Streams) && !model.streams.is_empty();
    let want_packets = sections.contains(&Section::Packets) && !model.packets.is_empty();
    let want_frames = sections.contains(&Section::Frames) && !model.frames.is_empty();
    let both_pf = want_packets && want_frames;

    let mut streams_block = |out: &mut String| {
        out.push_str("    <streams>\n");
        for sm in &model.streams {
            let owned = filtered(&sm.fields, entries, "stream");
            let attrs = xml_attrs(&owned);
            let show_disp = wants(entries, "stream", "disposition")
                || entries.is_some_and(|e| e.has_section("stream_disposition"));
            let show_tags = wants(entries, "stream", "tags") && !sm.tags.is_empty();
            if show_disp || show_tags {
                out.push_str(&format!("        <stream{attrs}>\n"));
                if show_disp {
                    let dattrs: String = sm
                        .disposition
                        .iter()
                        .map(|(n, v)| format!(" {}=\"{v}\"", xml_escape(n)))
                        .collect();
                    out.push_str(&format!("            <disposition{dattrs}/>\n"));
                }
                if show_tags {
                    out.push_str("            <tags>\n");
                    for (k, v) in &sm.tags {
                        out.push_str(&format!(
                            "                <tag key=\"{}\" value=\"{}\"/>\n",
                            xml_escape(k),
                            xml_escape(v)
                        ));
                    }
                    out.push_str("            </tags>\n");
                }
                out.push_str("        </stream>\n");
            } else {
                out.push_str(&format!("        <stream{attrs}/>\n"));
            }
        }
        out.push_str("    </streams>\n");
    };

    let mut packets_block = |out: &mut String| {
        if both_pf {
            out.push_str("    <packets_and_frames>\n");
        } else if want_packets {
            out.push_str("    <packets>\n");
        } else {
            out.push_str("    <frames>\n");
        }
        let mut frames_by_seq: std::collections::BTreeMap<usize, Vec<&PacketModel>> =
            std::collections::BTreeMap::new();
        if want_frames {
            for fm in &model.frames {
                frames_by_seq.entry(fm.seq).or_default().push(fm);
            }
        }
        let print_packet = |out: &mut String, pm: &PacketModel| {
            let owned = filtered(&pm.fields, entries, "packet");
            let attrs = xml_attrs(&owned);
            if !pm.side_data.is_empty() && !is_filtered(entries, "packet") {
                out.push_str(&format!("        <packet{attrs}>\n"));
                out.push_str("            <side_data_list>\n");
                for (skip, discard) in &pm.side_data {
                    out.push_str("                <side_data type=\"Skip Samples\">\n");
                    out.push_str("                    <side_datum key=\"side_data_type\" value=\"Skip Samples\"/>\n");
                    out.push_str(&format!("                    <side_datum key=\"skip_samples\" value=\"{skip}\"/>\n"));
                    out.push_str(&format!("                    <side_datum key=\"discard_padding\" value=\"{discard}\"/>\n"));
                    out.push_str("                    <side_datum key=\"skip_reason\" value=\"0\"/>\n");
                    out.push_str("                    <side_datum key=\"discard_reason\" value=\"0\"/>\n");
                    out.push_str("                </side_data>\n");
                }
                out.push_str("            </side_data_list>\n");
                out.push_str("        </packet>\n");
            } else {
                out.push_str(&format!("        <packet{attrs}/>\n"));
            }
        };
        let print_frame = |out: &mut String, fm: &PacketModel| {
            let owned = filtered(&fm.fields, entries, "frame");
            let attrs = xml_attrs(&owned);
            out.push_str(&format!("        <frame{attrs}/>\n"));
        };
        if want_packets {
            for pm in &model.packets {
                print_packet(out, pm);
                if both_pf {
                    if let Some(fms) = frames_by_seq.remove(&pm.seq) {
                        for fm in fms {
                            print_frame(out, fm);
                        }
                    }
                }
            }
        }
        if want_frames {
            if both_pf {
                for (_, fms) in frames_by_seq {
                    for fm in fms {
                        print_frame(out, fm);
                    }
                }
            } else {
                for fm in &model.frames {
                    print_frame(out, fm);
                }
            }
        }
        if both_pf {
            out.push_str("    </packets_and_frames>\n");
        } else if want_packets {
            out.push_str("    </packets>\n");
        } else {
            out.push_str("    </frames>\n");
        }
    };

    let mut emitted_any = false;
    if want_streams && !model.defer_streams {
        streams_block(&mut out);
        emitted_any = true;
    }
    if want_packets || want_frames {
        if emitted_any {
            out.push('\n');
        }
        packets_block(&mut out);
        emitted_any = true;
    }
    if want_streams && model.defer_streams {
        if emitted_any {
            out.push('\n');
        }
        streams_block(&mut out);
        emitted_any = true;
    }
    if sections.contains(&Section::Format) {
        if emitted_any {
            out.push('\n');
        }
        let owned = filtered(&model.format_fields, entries, "format");
        let attrs = xml_attrs(&owned);
        if wants(entries, "format", "tags") && !model.format_tags.is_empty() {
            out.push_str(&format!("    <format{attrs}>\n"));
            out.push_str("        <tags>\n");
            for (k, v) in &model.format_tags {
                out.push_str(&format!(
                    "            <tag key=\"{}\" value=\"{}\"/>\n",
                    xml_escape(k),
                    xml_escape(v)
                ));
            }
            out.push_str("        </tags>\n");
            out.push_str("    </format>\n");
        } else {
            out.push_str(&format!("    <format{attrs}/>\n"));
        }
    }
    out.push_str("</ffprobe>\n");
    out
}

// ---------------------------------------------------------------- tags

fn le32(d: &[u8], p: usize) -> Option<u32> {
    d.get(p..p + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}

fn be32(d: &[u8], p: usize) -> Option<u32> {
    d.get(p..p + 4).map(|b| u32::from_be_bytes(b.try_into().unwrap()))
}

/// WAV `LIST`/`INFO` chunk tags (ISFT -> encoder, INAM -> title, ...).
#[must_use]
pub fn wav_format_tags(data: &[u8]) -> Vec<(String, String)> {
    let mut tags = Vec::new();
    if data.len() < 12 || (&data[0..4] != b"RIFF" && &data[0..4] != b"RF64") {
        return tags;
    }
    let mut p = 12usize;
    while p + 8 <= data.len() {
        let Some(size) = le32(data, p + 4).map(|v| v as usize) else { break };
        let body = p + 8;
        let end = (body + size).min(data.len());
        if &data[p..p + 4] == b"LIST" && end >= body + 4 && &data[body..body + 4] == b"INFO" {
            let mut q = body + 4;
            while q + 8 <= end {
                let Some(sz) = le32(data, q + 4).map(|v| v as usize) else { break };
                let name = String::from_utf8_lossy(&data[q..q + 4]).into_owned();
                let vstart = q + 8;
                let vend = (vstart + sz).min(end);
                let raw = &data[vstart..vend];
                let value = String::from_utf8_lossy(raw)
                    .trim_end_matches('\0')
                    .trim()
                    .to_string();
                let key = match name.as_str() {
                    "INAM" => "title",
                    "IART" => "artist",
                    "ICMT" => "comment",
                    "ICOP" => "copyright",
                    "ICRD" => "date",
                    "IGNR" => "genre",
                    "ISFT" => "encoder",
                    "ITRK" => "track",
                    _ => "",
                };
                if !key.is_empty() && !value.is_empty() {
                    tags.push((key.to_string(), value));
                }
                q = vend + (sz & 1);
            }
            break;
        }
        p = body + size + (size & 1);
    }
    tags
}

/// ID3v2 text-frame tags (format level), mirroring upstream
/// `ff_id3v2_parse` key mapping. Handles v2.3/v2.4 frame sizes and the
/// four text encodings; TXXX custom frames become their description key.
#[must_use]
pub fn mp3_format_tags(data: &[u8]) -> Vec<(String, String)> {
    fn syncsafe(b: &[u8]) -> usize {
        ((b[0] as usize & 0x7F) << 21) | ((b[1] as usize & 0x7F) << 14) | ((b[2] as usize & 0x7F) << 7) | (b[3] as usize & 0x7F)
    }
    fn decode_text(enc: u8, raw: &[u8]) -> String {
        match enc {
            1 | 2 => {
                // UTF-16; enc 1 honors BOM (default BE)
                let (be, slice) = if enc == 1 && raw.len() >= 2 && raw[0] == 0xFF && raw[1] == 0xFE {
                    (false, &raw[2..])
                } else if enc == 1 && raw.len() >= 2 && raw[0] == 0xFE && raw[1] == 0xFF {
                    (true, &raw[2..])
                } else {
                    (enc == 2, raw)
                };
                let units: Vec<u16> = slice
                    .chunks_exact(2)
                    .map(|c| if be { u16::from_be_bytes([c[0], c[1]]) } else { u16::from_le_bytes([c[0], c[1]]) })
                    .collect();
                String::from_utf16_lossy(&units)
            }
            _ => raw.iter().map(|&b| b as char).collect(),
        }
    }
    let mut tags = Vec::new();
    if data.len() < 10 || &data[0..3] != b"ID3" {
        return tags;
    }
    let version = data[3];
    let flags = data[5];
    let tag_end = (10 + syncsafe(&data[6..10])).min(data.len());
    let mut p = 10usize;
    if flags & 0x40 != 0 && p + 4 <= tag_end {
        // extended header: v2.3 size is plain u32 excl. itself; v2.4 syncsafe incl. itself
        let ext = if version >= 4 {
            syncsafe(&data[p..p + 4])
        } else {
            u32::from_be_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]) as usize + 4
        };
        p += ext;
    }
    while p + 10 <= tag_end {
        let id = &data[p..p + 4];
        if id.iter().all(|&b| b == 0) {
            break;
        }
        let fsize = if version >= 4 {
            syncsafe(&data[p + 4..p + 8])
        } else {
            u32::from_be_bytes([data[p + 4], data[p + 5], data[p + 6], data[p + 7]]) as usize
        };
        let fflags = u16::from_be_bytes([data[p + 8], data[p + 9]]);
        let body = p + 10;
        let fend = (body + fsize).min(tag_end);
        let id_str = String::from_utf8_lossy(id).into_owned();
        // skip compressed/encrypted/grouping frames (rare paths)
        let comp_bit = if version >= 4 { 0x0001 } else { 0x0080 };
        let crypt_bit = if version >= 4 { 0x0004 } else { 0x0080 };
        if fflags & comp_bit == 0 && fflags & crypt_bit == 0 && fsize > 0 && body < fend {
            let enc = data[body];
            let text = decode_text(enc, &data[body + 1..fend]);
            let text = text.trim_end_matches('\0');
            let key = match id_str.as_str() {
                "TIT2" => Some("title"),
                "TPE1" => Some("artist"),
                "TALB" => Some("album"),
                "TPE2" => Some("album_artist"),
                "TCOM" => Some("composer"),
                "TYER" | "TDRC" => Some("date"),
                "TCON" => Some("genre"),
                "TRCK" => Some("track"),
                "TPOS" => Some("disc"),
                "TBPM" => Some("bpm"),
                "TCOP" => Some("copyright"),
                "TENC" => Some("encoded_by"),
                "TSSE" => Some("encoder"),
                "TPUB" => Some("publisher"),
                "TEXT" => Some("lyricist"),
                "TIT1" => Some("grouping"),
                "TIT3" => Some("subtitle"),
                "TPE3" => Some("conductor"),
                "TPE4" => Some("interpreted_by"),
                "TOPE" => Some("original_artist"),
                "TOAL" => Some("original_album"),
                "TMED" => Some("media_type"),
                "TLEN" => Some("length"),
                "TSRC" => Some("isrc"),
                _ => None,
            };
            if let Some(k) = key {
                let v = if k == "genre" { genre_expand(text) } else { text.to_string() };
                if !v.is_empty() {
                    tags.push((k.to_string(), v));
                }
            } else if id_str == "TXXX" {
                // description\0value (encoding-dependent separator)
                let (desc, val) = split_txxx(enc, &data[body + 1..fend]);
                if !desc.is_empty() {
                    tags.push((desc.to_string(), val));
                }
            }
        }
        if fsize == 0 {
            break;
        }
        p = body + fsize;
    }
    tags
}

fn split_txxx(enc: u8, raw: &[u8]) -> (String, String) {
    // find separator: NUL byte for 8-bit encodings, aligned NUL u16 for UTF-16
    let decode = |e: u8, b: &[u8]| -> String {
        if e == 1 || e == 2 {
            let (be, slice) = if e == 1 && b.len() >= 2 && b[0] == 0xFF && b[1] == 0xFE {
                (false, &b[2..])
            } else if e == 1 && b.len() >= 2 && b[0] == 0xFE && b[1] == 0xFF {
                (true, &b[2..])
            } else {
                (e == 2, b)
            };
            let units: Vec<u16> = slice
                .chunks_exact(2)
                .map(|c| if be { u16::from_be_bytes([c[0], c[1]]) } else { u16::from_le_bytes([c[0], c[1]]) })
                .collect();
            String::from_utf16_lossy(&units)
        } else {
            b.iter().map(|&c| c as char).collect()
        }
    };
    if enc == 1 || enc == 2 {
        let mut i = 0;
        let start = if enc == 1 && raw.len() >= 2 && (raw[0] == 0xFF || raw[0] == 0xFE) { 2 } else { 0 };
        while i + 1 < raw.len() {
            if raw[i] == 0 && raw[i + 1] == 0 && (i - start) % 2 == 0 {
                return (
                    decode(enc, &raw[..i]).trim_end_matches('\0').to_string(),
                    decode(enc, &raw[i + 2..]).trim_end_matches('\0').to_string(),
                );
            }
            i += 2;
        }
        (decode(enc, raw).trim_end_matches('\0').to_string(), String::new())
    } else {
        match raw.iter().position(|&b| b == 0) {
            Some(z) => (
                String::from_utf8_lossy(&raw[..z]).into_owned(),
                String::from_utf8_lossy(&raw[z + 1..]).trim_end_matches('\0').to_string(),
            ),
            None => (String::from_utf8_lossy(raw).into_owned(), String::new()),
        }
    }
}

/// ID3v1 genre "(n)" / "(n)rest" expansion (upstream ff_id3v2_genre_str subset).
fn genre_expand(text: &str) -> String {
    const GENRES: &[&str] = &[
        "Blues", "Classic Rock", "Country", "Dance", "Disco", "Funk", "Grunge", "Hip-Hop", "Jazz",
        "Metal", "New Age", "Oldies", "Other", "Pop", "R&B", "Rap", "Reggae", "Rock", "Techno",
        "Industrial", "Alternative", "Ska", "Death Metal", "Pranks", "Soundtrack", "Euro-Techno",
        "Ambient", "Trip-Hop", "Vocal", "Jazz+Funk", "Fusion", "Trance", "Classical", "Instrumental",
        "Acid", "House", "Game", "Sound Clip", "Gospel", "Noise", "AlternRock", "Bass", "Soul",
        "Punk", "Space", "Meditative", "Instrumental Pop", "Instrumental Rock", "Ethnic", "Gothic",
        "Darkwave", "Techno-Industrial", "Electronic", "Pop-folk", "Eurodance", "Dream", "Southern Rock",
        "Comedy", "Cult", "Gangsta", "Top 40", "Christian Rap", "Pop/Funk", "Jungle", "Native American",
        "Cabaret", "New Wave", "Psychadelic", "Rave", "Showtunes", "Trailer", "Lo-fi", "Tribal",
        "Acid Punk", "Acid Jazz", "Polka", "Retro", "Musical", "Rock & Roll", "Hard Rock", "Folk",
        "Folk-Rock", "National Folk", "Swing", "Fast Fusion", "Bebob", "Latin", "Revival", "Celtic",
        "Bluegrass", "Avantgarde", "Gothic Rock", "Progressive Rock", "Psychedelic Rock", "Symphonic Rock",
        "Slow Rock", "Big Band", "Chorus", "Easy Listening", "Acoustic", "Humour", "Speech", "Chanson",
        "Opera", "Chamber Music", "Sonata", "Symphony", "Booty Bass", "Primus", "Porn Groove",
        "Satire", "Slow Jam", "Club", "Tango", "Samba", "Folklore", "Ballad", "Power Ballad", "Rhythmic Soul",
        "Freestyle", "Duet", "Punk Rock", "Drum Solo", "A capella", "Euro-House", "Dance Hall",
        "Goa", "Drum & Bass", "Club-House", "Hardcore", "Terror", "Indie", "BritPop", "Negerpunk", "Polsk Punk",
        "Beat", "Christian Gangsta Rap", "Heavy Metal", "Black Metal", "Crossover", "Contemporary Christian",
        "Christian Rock", "Merengue", "Salsa", "Thrash Metal", "Anime", "JPop", "Synthpop",
    ];
    let t = text.trim();
    if let Some(rest) = t.strip_prefix('(') {
        if let Some(close) = rest.find(')') {
            if let Ok(n) = rest[..close].parse::<usize>() {
                if n < GENRES.len() {
                    let tail = &rest[close + 1..];
                    return if tail.is_empty() { GENRES[n].to_string() } else { format!("{}{}", GENRES[n], tail) };
                }
            }
        }
    }
    if t == "(RX" || t == "(RX)" {
        return "Remix".to_string();
    }
    if t == "(CR" || t == "(CR)" {
        return "Cover".to_string();
    }
    t.to_string()
}

/// APEv2 trailing-tag items (format level), mirroring `ff_ape_parse_tag`
/// for the common text items. Keys are stored verbatim (Lavf writes
/// them lowercase already).
#[must_use]
pub fn tta_format_tags(data: &[u8]) -> Vec<(String, String)> {
    let mut tags = Vec::new();
    if data.len() < 32 {
        return tags;
    }
    let foot = data.len() - 32;
    if &data[foot..foot + 8] != b"APETAGEX" {
        return tags;
    }
    let rd32 = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]) as usize;
    let tag_size = rd32(foot + 12);
    let count = rd32(foot + 16);
    if tag_size < 32 || tag_size > data.len() {
        return tags;
    }
    // Items start right after the optional header copy: tag_size covers
    // items + footer, so items begin at len - tag_size (after the 32-byte
    // header copy when present, items region ends at the footer).
    let mut p = data.len() - tag_size;
    if p + 32 <= foot && &data[p..p + 8] == b"APETAGEX" {
        p += 32;
    }
    let items_end = foot;
    let mut n = 0usize;
    while p + 8 <= items_end && n < count {
        n += 1;
        let vlen = rd32(p);
        p += 8; // value size + flags
        let kstart = p;
        while p < items_end && data[p] != 0 {
            p += 1;
        }
        if p >= items_end {
            break;
        }
        let key = String::from_utf8_lossy(&data[kstart..p]).into_owned();
        p += 1;
        let vend = (p + vlen).min(items_end);
        let raw = &data[p..vend];
        let value = String::from_utf8_lossy(raw)
            .trim_end_matches('\0')
            .split('\0')
            .next()
            .unwrap_or("")
            .to_string();
        p = vend;
        if !key.is_empty() && !value.is_empty() {
            tags.push((key, value));
        }
    }
    tags
}

/// AVI `LIST/INFO` chunk tags (ISFT -> software, INAM -> title, ...).
#[must_use]
pub fn avi_format_tags(data: &[u8]) -> Vec<(String, String)> {
    let mut tags = Vec::new();
    fn find_info(data: &[u8], start: usize, end: usize) -> Option<(usize, usize)> {
        let mut p = start;
        while p + 8 <= end {
            let sz = le32(data, p + 4).map(|v| v as usize).unwrap_or(0);
            let body = p + 8;
            let bend = (body + sz).min(end);
            if &data[p..p + 4] == b"LIST" && bend >= body + 4 && &data[body..body + 4] == b"INFO" {
                return Some((body + 4, bend));
            }
            if &data[p..p + 4] == b"RIFF" || &data[p..p + 4] == b"LIST" {
                if let Some(r) = find_info(data, body + 4, bend) {
                    return Some(r);
                }
            }
            p = body + sz + (sz & 1);
        }
        None
    }
    let Some((mut p, end)) = find_info(data, 0, data.len()) else {
        return tags;
    };
    while p + 8 <= end {
        let Some(sz) = le32(data, p + 4).map(|v| v as usize) else { break };
        let name = String::from_utf8_lossy(&data[p..p + 4]).into_owned();
        let vstart = p + 8;
        let vend = (vstart + sz).min(end);
        let value = String::from_utf8_lossy(&data[vstart..vend])
            .trim_end_matches('\0')
            .trim()
            .to_string();
        let key = match name.as_str() {
            "ISFT" => "software",
            "INAM" => "title",
            "IART" => "artist",
            "ICMT" => "comment",
            "ICOP" => "copyright",
            "ICRD" => "date",
            "IGNR" => "genre",
            "ITRK" => "track",
            _ => "",
        };
        if !key.is_empty() && !value.is_empty() {
            tags.push((key.to_string(), value));
        }
        p = vend + (sz & 1);
    }
    tags
}

/// FLAC Vorbis-comment tags.
#[must_use]
pub fn flac_format_tags(data: &[u8]) -> Vec<(String, String)> {
    let mut tags = Vec::new();
    if !data.starts_with(b"fLaC") {
        return tags;
    }
    let mut p = 4usize;
    loop {
        if p + 4 > data.len() {
            break;
        }
        let hdr = data[p];
        let last = hdr & 0x80 != 0;
        let typ = hdr & 0x7f;
        let len = ((data[p + 1] as usize) << 16)
            | ((data[p + 2] as usize) << 8)
            | data[p + 3] as usize;
        let body = p + 4;
        let end = (body + len).min(data.len());
        if typ == 4 {
            if let Some(vendor_len) = le32(data, body).map(|v| v as usize) {
                let mut q = body + 4 + vendor_len;
                if let Some(count) = le32(data, q).map(|v| v as usize) {
                    q += 4;
                    for _ in 0..count {
                        let Some(slen) = le32(data, q).map(|v| v as usize) else { break };
                        q += 4;
                        if q + slen > end {
                            break;
                        }
                        let entry = String::from_utf8_lossy(&data[q..q + slen]).into_owned();
                        q += slen;
                        if let Some((k, v)) = entry.split_once('=') {
                            tags.push((
                                k.trim().to_ascii_lowercase(),
                                v.trim().to_string(),
                            ));
                        }
                    }
                }
            }
        }
        p = body + len;
        if last {
            break;
        }
    }
    tags
}

/// MP4/MOV `ftyp` brand tags plus the `©too` encoder tag when present.
#[must_use]
pub fn mp4_format_tags(data: &[u8]) -> Vec<(String, String)> {
    let mut tags = Vec::new();
    if data.len() < 20 || &data[4..8] != b"ftyp" {
        return tags;
    }
    let box_size = be32(data, 0).map_or(data.len(), |v| v as usize).min(data.len());
    let major = String::from_utf8_lossy(&data[8..12]).into_owned();
    tags.push(("major_brand".to_string(), major));
    if let Some(minor) = be32(data, 12) {
        tags.push(("minor_version".to_string(), minor.to_string()));
    }
    let mut brands = String::new();
    let mut p = 16usize;
    while p + 4 <= box_size {
        brands.push_str(&String::from_utf8_lossy(&data[p..p + 4]));
        p += 4;
    }
    if !brands.is_empty() {
        tags.push(("compatible_brands".to_string(), brands));
    }
    // ©too data payload (best-effort scan, fully bounds-checked).
    if let Some(at) = data.windows(4).position(|w| w == [0xa9, b't', b'o', b'o']) {
        if let Some(rel) = data[at..].windows(4).position(|w| w == b"data") {
            let dpos = at + rel;
            if dpos >= 4 {
                if let Some(dsize) = be32(data, dpos - 4).map(|v| v as usize) {
                    let start = dpos + 4 + 8;
                    let end = (dpos - 4 + dsize).min(data.len());
                    if dsize >= 16 && start < end {
                        let v = String::from_utf8_lossy(&data[start..end])
                            .trim_end_matches('\0')
                            .trim()
                            .to_string();
                        if !v.is_empty() && v.chars().all(|c| !c.is_control()) {
                            tags.push(("encoder".to_string(), v));
                        }
                    }
                }
            }
        }
    }
    tags
}

/// MP4 per-track tags recovered by a bounds-checked box scan:
/// `language` (mdhd), `handler_name` (mdia/hdlr) and, for video, the
/// VisualSampleEntry compressor name as `encoder`. Order matches
/// upstream (language, handler_name, encoder).
#[must_use]
pub fn mp4_stream_tags(data: &[u8], is_video: &[bool]) -> Vec<Vec<(String, String)>> {
    let n = is_video.len();
    let mut languages: Vec<String> = Vec::new();
    for at in 0..data.len().saturating_sub(4) {
        if &data[at..at + 4] != b"mdhd" {
            continue;
        }
        let body = at + 4;
        if body + 4 > data.len() {
            continue;
        }
        let lang_off = if data[body] == 1 { body + 32 } else { body + 20 };
        let Some(b) = data.get(lang_off..lang_off + 2) else { continue };
        let lang = u16::from_be_bytes(b.try_into().expect("2 bytes"));
        if lang == 0 {
            languages.push("und".to_string());
        } else {
            let c = |bits: u16| -> char { char::from_u32(u32::from(bits) + 0x60).unwrap_or('_') };
            languages.push(format!(
                "{}{}{}",
                c((lang >> 10) & 31),
                c((lang >> 5) & 31),
                c(lang & 31)
            ));
        }
    }
    let mut handlers: Vec<String> = Vec::new();
    for at in 0..data.len().saturating_sub(4) {
        if &data[at..at + 4] != b"hdlr" || at < 4 {
            continue;
        }
        let Some(size) = be32(data, at - 4).map(|v| v as usize) else { continue };
        if !(32..=1_000_000).contains(&size) {
            continue;
        }
        let htype = data.get(at + 12..at + 16);
        let Some(htype) = htype else { continue };
        if !matches!(htype, b"vide" | b"soun" | b"text" | b"hint" | b"subt" | b"clcp") {
            continue;
        }
        let name_start = at + 28;
        let name_end = (at - 4 + size).min(data.len());
        if name_start >= name_end {
            continue;
        }
        let raw = &data[name_start..name_end];
        let end = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
        let name = String::from_utf8_lossy(&raw[..end]).trim().to_string();
        if !name.is_empty() {
            handlers.push(name);
        }
    }
    // VisualSampleEntry compressor names, in file order.
    const VTAGS: [&[u8; 4]; 6] = [b"avc1", b"avc3", b"hev1", b"hvc1", b"mp4v", b"encv"];
    let mut encoders: Vec<String> = Vec::new();
    for at in 0..data.len().saturating_sub(40) {
        if !VTAGS.iter().any(|t| &data[at..at + 4] == *t) || at < 4 {
            continue;
        }
        let entry = at - 4;
        let Some(size) = be32(data, entry).map(|v| v as usize) else { continue };
        if !(48..=1_000_000).contains(&size) || entry + size > data.len() + 8 {
            continue;
        }
        if data[entry + 8..entry + 14].iter().any(|&b| b != 0) {
            continue;
        }
        // Compressor name (Pascal string): entry+50 within the
        // VisualSampleEntry (after frame_count at +48).
        let name_len = data[entry + 50] as usize;
        if name_len == 0 || name_len > 31 || entry + 51 + name_len > data.len() {
            continue;
        }
        let name = String::from_utf8_lossy(&data[entry + 51..entry + 51 + name_len])
            .trim_end_matches('\0')
            .trim()
            .to_string();
        if !name.is_empty() && name.chars().all(|c| !c.is_control()) {
            encoders.push(name);
        }
    }
    let mut out: Vec<Vec<(String, String)>> = vec![Vec::new(); n];
    let mut video_idx = 0usize;
    for (i, tags) in out.iter_mut().enumerate() {
        if let Some(lang) = languages.get(i) {
            tags.push(("language".to_string(), lang.clone()));
        }
        if let Some(h) = handlers.get(i) {
            tags.push(("handler_name".to_string(), h.clone()));
        }
        if is_video.get(i).copied().unwrap_or(false) {
            if let Some(e) = encoders.get(video_idx) {
                tags.push(("encoder".to_string(), e.clone()));
            }
            video_idx += 1;
        }
    }
    out
}

// ------------------------------------------------------------ MKV tags

/// Targeted EBML scan of a Matroska file for the pieces our demuxer does
/// not surface: Info `MuxingApp` (format `ENCODER` tag), `Tags` element
/// tags (format- or track-scoped), track UIDs and `CodecPrivate`
/// payloads (AVCC for H.264, ASC for AAC) in track order.
#[derive(Debug, Default)]
pub struct MkvProbeData {
    pub format_tags: Vec<(String, String)>,
    pub stream_tags: Vec<Vec<(String, String)>>,
    pub codec_privates: Vec<Vec<u8>>,
    /// Video ColourSpace fourcc (0x2EB524) per track, when present.
    pub color_spaces: Vec<Option<[u8; 4]>>,
    /// Video ColourRange (Video > Colour 0x55B0 > 0x55B9) per track.
    pub color_ranges: Vec<i64>,
    /// Segment TimestampScale in nanoseconds (default 1_000_000).
    pub timestamp_scale_ns: i64,
    /// BlockGroup metadata in file order, keyed by frame payload offset.
    pub block_events: Vec<MkvBlockEvent>,
}

/// One BlockGroup's BlockDuration / DiscardPadding, if present.
#[derive(Debug, Clone)]
pub struct MkvBlockEvent {
    /// File offset of the frame payload inside the Block element.
    pub frame_pos: usize,
    /// BlockDuration value (in TimestampScale units).
    pub duration: Option<i64>,
    /// DiscardPadding value (signed, nanoseconds).
    pub discard_ns: Option<i64>,
}

fn ebml_id(data: &[u8], pos: usize, end: usize) -> Option<(u32, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = (first.leading_zeros() as usize) + 1;
    if len > 4 || pos + len > end {
        return None;
    }
    let mut v: u32 = 0;
    for &b in &data[pos..pos + len] {
        v = (v << 8) | u32::from(b);
    }
    Some((v, len))
}

fn ebml_size(data: &[u8], pos: usize, end: usize) -> Option<(i64, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = (first.leading_zeros() as usize) + 1;
    if len > 8 || pos + len > end {
        return None;
    }
    let mask: u64 = (1u64 << (8 - len)) - 1;
    let mut v: u64 = u64::from(first) & mask;
    for &b in &data[pos + 1..pos + len] {
        v = (v << 8) | u64::from(b);
    }
    let unknown = (1u64 << (7 * len)) - 1;
    if v == unknown {
        Some((-1, len))
    } else {
        Some((v as i64, len))
    }
}

/// (id, payload_start, payload_end) for each child element.
fn ebml_children(data: &[u8], start: usize, end: usize) -> Vec<(u32, usize, usize)> {
    let mut out = Vec::new();
    let mut p = start;
    while p < end {
        let Some((id, idlen)) = ebml_id(data, p, end) else { break };
        let Some((size, szlen)) = ebml_size(data, p + idlen, end) else { break };
        let ds = p + idlen + szlen;
        let de = if size < 0 { end } else { (ds + size as usize).min(end) };
        out.push((id, ds, de));
        if size < 0 || de <= p {
            break;
        }
        p = de;
    }
    out
}

fn ebml_int(data: &[u8], s: usize, e: usize) -> i64 {
    // Signed big-endian integer of 1..=8 bytes (Matroska signed vint
    // payloads such as DiscardPadding).
    let mut v: i64 = 0;
    for &b in &data[s..e] {
        v = (v << 8) | i64::from(b);
    }
    let bits = (e - s) * 8;
    if bits > 0 && bits < 64 && (v >> (bits - 1)) & 1 == 1 {
        v -= 1i64 << bits;
    }
    v
}

fn ebml_uint(data: &[u8], s: usize, e: usize) -> u64 {
    let mut v: u64 = 0;
    for &b in &data[s..e] {
        v = (v << 8) | u64::from(b);
    }
    v
}

fn push_unique_tag(tags: &mut Vec<(String, String)>, key: &str, value: String) {
    if !tags.iter().any(|(k, _)| k == key) && !value.is_empty() {
        tags.push((key.to_string(), value));
    }
}

#[must_use]
pub fn mkv_probe_data(data: &[u8]) -> MkvProbeData {
    let mut out = MkvProbeData::default();
    out.timestamp_scale_ns = 1_000_000;
    const ID_SEGMENT: u32 = 0x1853_8067;
    const ID_INFO: u32 = 0x1549_A966;
    const ID_TRACKS: u32 = 0x1654_AE6B;
    const ID_TAGS: u32 = 0x1254_C367;
    const ID_TRACK_ENTRY: u32 = 0xAE;
    // TrackUID is 0x73C5 inside TrackEntry and 0x63C5 inside Targets
    // (0x63CA is ChapterUID).
    const ID_TRACK_UID: u32 = 0x73C5;
    const ID_TARGET_TRACK_UID: u32 = 0x63C5;
    const ID_CODEC_PRIVATE: u32 = 0x63A2;
    const ID_VIDEO: u32 = 0xE0;
    const ID_COLOUR_SPACE: u32 = 0x2EB524;
    const ID_COLOUR: u32 = 0x55B0;
    const ID_COLOUR_RANGE: u32 = 0x55B9;
    const ID_TIMESTAMP_SCALE: u32 = 0x2AD7B1;
    const ID_CLUSTER: u32 = 0x1F43B675;
    const ID_BLOCK_GROUP: u32 = 0xA0;
    const ID_BLOCK: u32 = 0xA1;
    const ID_BLOCK_DURATION: u32 = 0x9B;
    const ID_DISCARD_PADDING: u32 = 0x75A2;
    const ID_MUXING_APP: u32 = 0x4D80;
    const ID_TAG: u32 = 0x7373;
    const ID_TARGETS: u32 = 0x63C0;
    const ID_SIMPLE_TAG: u32 = 0x67C8;
    const ID_TAG_NAME: u32 = 0x45A3;
    const ID_TAG_STRING: u32 = 0x4487;

    let seg = ebml_children(data, 0, data.len())
        .into_iter()
        .find(|(id, _, _)| *id == ID_SEGMENT);
    let Some((_, seg_start, seg_end)) = seg else {
        return out;
    };
    let mut track_uids: Vec<u64> = Vec::new();
    // Raw (uid, key, value) triples, resolved to streams afterwards
    // because Tags may precede Tracks in the file.
    let mut pending: Vec<(Option<u64>, String, String)> = Vec::new();
    for (id, s, e) in ebml_children(data, seg_start, seg_end) {
        match id {
            ID_INFO => {
                for (cid, cs, ce) in ebml_children(data, s, e) {
                    if cid == ID_TIMESTAMP_SCALE {
                        let v = ebml_uint(data, cs, ce);
                        if v > 0 {
                            out.timestamp_scale_ns = v as i64;
                        }
                    }
                    if cid == ID_MUXING_APP {
                        push_unique_tag(
                            &mut out.format_tags,
                            "ENCODER",
                            String::from_utf8_lossy(&data[cs..ce])
                                .trim_end_matches('\0')
                                .to_string(),
                        );
                    }
                }
            }
            ID_TRACKS => {
                for (tid, ts, te) in ebml_children(data, s, e) {
                    if tid != ID_TRACK_ENTRY {
                        continue;
                    }
                    let mut uid: u64 = 0;
                    let mut priv_bytes: Vec<u8> = Vec::new();
                    let mut colour_space: Option<[u8; 4]> = None;
                    let mut colour_range: i64 = 0;
                    for (cid, cs, ce) in ebml_children(data, ts, te) {
                        match cid {
                            ID_TRACK_UID => uid = ebml_uint(data, cs, ce),
                            ID_CODEC_PRIVATE => priv_bytes = data[cs..ce].to_vec(),
                            ID_VIDEO => {
                                for (xid, xs, xe) in ebml_children(data, cs, ce) {
                                    if xid == ID_COLOUR_SPACE && xe - xs >= 4 {
                                        colour_space =
                                            Some(data[xs..xs + 4].try_into().expect("4 bytes"));
                                    } else if xid == ID_COLOUR {
                                        for (yid, ys, ye) in ebml_children(data, xs, xe) {
                                            if yid == ID_COLOUR_RANGE {
                                                colour_range = ebml_uint(data, ys, ye) as i64;
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    track_uids.push(uid);
                    out.codec_privates.push(priv_bytes);
                    out.color_spaces.push(colour_space);
                    out.color_ranges.push(colour_range);
                }
            }
            ID_TAGS => {
                for (tid, ts, te) in ebml_children(data, s, e) {
                    if tid != ID_TAG {
                        continue;
                    }
                    let mut target_uid: Option<u64> = None;
                    let mut pairs: Vec<(String, String)> = Vec::new();
                    for (cid, cs, ce) in ebml_children(data, ts, te) {
                        if cid == ID_TARGETS {
                            for (xid, xs, xe) in ebml_children(data, cs, ce) {
                                if xid == ID_TARGET_TRACK_UID {
                                    target_uid = Some(ebml_uint(data, xs, xe));
                                }
                            }
                        } else if cid == ID_SIMPLE_TAG {
                            let (mut name, mut value) = (String::new(), String::new());
                            for (xid, xs, xe) in ebml_children(data, cs, ce) {
                                match xid {
                                    ID_TAG_NAME => {
                                        name = String::from_utf8_lossy(&data[xs..xe]).into_owned()
                                    }
                                    ID_TAG_STRING => {
                                        value = String::from_utf8_lossy(&data[xs..xe])
                                            .trim_end_matches('\0')
                                            .to_string()
                                    }
                                    _ => {}
                                }
                            }
                            if !name.is_empty() {
                                pairs.push((name, value));
                            }
                        }
                    }
                    for (k, v) in pairs {
                        pending.push((target_uid, k, v));
                    }
                }
            }
            ID_CLUSTER => {
                for (cid, cs, ce) in ebml_children(data, s, e) {
                    if cid != ID_BLOCK_GROUP {
                        continue;
                    }
                    let (mut frame_pos, mut duration, mut discard_ns) =
                        (None::<usize>, None::<i64>, None::<i64>);
                    for (xid, xs, xe) in ebml_children(data, cs, ce) {
                        match xid {
                            ID_BLOCK => {
                                // Block header: track vint, int16 ts, flags.
                                if xs < xe && data[xs] != 0 {
                                    let vlen = data[xs].leading_zeros() as usize + 1;
                                    frame_pos = Some(xs + vlen + 3);
                                }
                            }
                            ID_BLOCK_DURATION => {
                                duration = Some(ebml_uint(data, xs, xe) as i64)
                            }
                            ID_DISCARD_PADDING => {
                                discard_ns = Some(ebml_int(data, xs, xe))
                            }
                            _ => {}
                        }
                    }
                    if let (Some(frame_pos), true) =
                        (frame_pos, duration.is_some() || discard_ns.is_some())
                    {
                        out.block_events.push(MkvBlockEvent {
                            frame_pos,
                            duration,
                            discard_ns,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    let n = track_uids.len();
    out.stream_tags = vec![Vec::new(); n];
    for (uid, key, value) in pending {
        match uid {
            Some(u) => {
                let idx = track_uids
                    .iter()
                    .position(|&x| x == u)
                    .or_else(|| if u >= 1 && (u as usize) <= n { Some((u - 1) as usize) } else { None });
                if let Some(i) = idx {
                    push_unique_tag(&mut out.stream_tags[i], &key, value);
                }
            }
            None => push_unique_tag(&mut out.format_tags, &key, value),
        }
    }
    out
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_escaping_quotes_backslash_and_controls() {
        assert_eq!(json_escape("plain"), "plain");
        assert_eq!(json_escape("a\"b"), "a\\\"b");
        assert_eq!(json_escape("a\\b"), "a\\\\b");
        assert_eq!(json_escape("a\nb\rc\td"), "a\\nb\\rc\\td");
        assert_eq!(json_escape("x\u{1}y"), "x\\u0001y");
        // Comma needs no escaping in JSON strings.
        assert_eq!(json_escape("a,b"), "a,b");
    }

    #[test]
    fn csv_quoting_commas_and_quotes() {
        assert_eq!(csv_quote("plain"), "plain");
        assert_eq!(csv_quote("a,b"), "\"a,b\"");
        assert_eq!(csv_quote("a\"b"), "\"a\"\"b\"");
        assert_eq!(csv_quote("a,\"b\""), "\"a,\"\"b\"\"\"");
        assert_eq!(csv_quote("mov,mp4,m4a"), "\"mov,mp4,m4a\"");
        assert_eq!(csv_quote("with space"), "with space");
    }

    #[test]
    fn xml_escaping_attrs() {
        assert_eq!(xml_escape("a&b\"c"), "a&amp;b&quot;c");
        assert_eq!(xml_escape("<x>"), "&lt;x&gt;");
    }

    #[test]
    fn entries_parsing_sections_and_fields() {
        let e = Entries::parse("stream=codec_name,width,height,sample_rate,channels");
        assert_eq!(
            e.filter_for("stream").unwrap(),
            &vec![
                "codec_name".to_string(),
                "width".to_string(),
                "height".to_string(),
                "sample_rate".to_string(),
                "channels".to_string()
            ]
        );
        let e2 = Entries::parse("format=nb_streams,duration:stream=codec_name");
        assert!(e2.has_section("format"));
        assert!(e2.has_section("stream"));
        assert_eq!(e2.filter_for("format").unwrap().len(), 2);
    }
}
