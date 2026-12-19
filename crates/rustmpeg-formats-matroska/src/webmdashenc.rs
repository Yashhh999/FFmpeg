//! WebM DASH Manifest XML muxer - literal port of `libavformat/webmdashenc.c`
//! (FFmpeg release/9.1).
//!
//! The muxer consumes the stream metadata produced by the `webm_dash_manifest`
//! demuxer mode of `matroskadec.c` (`webm_dash_manifest_*` keys) plus codec
//! parameters, and writes a DASH MPD manifest (`application/xml`). It writes
//! no media packets: `write_packet` returns [`AVERROR_EOF`] exactly like
//! upstream.
//!
//! Ported functions: `get_codec_name`, `get_duration`, `write_header`,
//! `write_footer`, `subsegment_alignment`, `bitstream_switching`,
//! `write_representation`, `check_matching_width/height/sample_rate`,
//! `free_adaptation_sets`, `split_filename`, `write_adaptation_set`,
//! `parse_adaptation_sets`, `webm_dash_manifest_write_header`,
//! `webm_dash_manifest_write_packet` and the AVOption defaults.
//!
//! Mapping notes:
//! * `AVDictionary` stream metadata is the `Vec<(String, String)>` on
//!   [`AVStream`](rustmpeg_format_core::context::AVStream); it is converted to
//!   an `AVDictionary` so `av_dict_get`/`av_dict_iterate` keep the upstream
//!   case-insensitive first-match and multi-key semantics.
//! * `avio_printf` is a local formatter: Rust `{}` for `%s`/`%d` and
//!   [`format_g`] (C `%g`, precision 6) for `%g`.
//! * `atof` is ported as the C prefix parser (`c_atof`): "00:00:12.003" parses
//!   as 0, a plain "12003" as 12003 - this is observable in `get_duration`.
//! * `gmtime_r`/`strftime` for the live `availabilityStartTime` use the
//!   UTC civil-calendar conversion plus the shared `strftime` port.

use rustmpeg_codec_core::codec_desc::avcodec_descriptor_get;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, OutputFormat, flags};
use rustmpeg_util::AVERROR_EOF;
use rustmpeg_util::avstring::{AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES, AVEscapeMode, av_escape};
use rustmpeg_util::bprint::strftime;
use rustmpeg_util::error::averror;
use rustmpeg_util::opt::{
    AV_DICT_MULTIKEY, AVDictionary, av_dict_get, av_dict_iterate, av_dict_set, format_g,
};
use rustmpeg_util::parseutils::Tm;

/// `webm_dash_manifest_duration` (matroska.h `DURATION`).
const DURATION: &str = "webm_dash_manifest_duration";
/// `webm_dash_manifest_file_name` (`FILENAME`).
const FILENAME: &str = "webm_dash_manifest_file_name";
/// `webm_dash_manifest_track_number` (`TRACK_NUMBER`).
const TRACK_NUMBER: &str = "webm_dash_manifest_track_number";
/// `webm_dash_manifest_cues_start` (`CUES_START`).
const CUES_START: &str = "webm_dash_manifest_cues_start";
/// `webm_dash_manifest_cues_end` (`CUES_END`).
const CUES_END: &str = "webm_dash_manifest_cues_end";
/// `webm_dash_manifest_bandwidth` (`BANDWIDTH`).
const BANDWIDTH: &str = "webm_dash_manifest_bandwidth";
/// `webm_dash_manifest_initialization_range` (`INITIALIZATION_RANGE`).
const INITIALIZATION_RANGE: &str = "webm_dash_manifest_initialization_range";
/// `webm_dash_manifest_cluster_keyframe` (`CLUSTER_KEYFRAME`).
const CLUSTER_KEYFRAME: &str = "webm_dash_manifest_cluster_keyframe";
/// `webm_dash_manifest_cue_timestamps` (`CUE_TIMESTAMPS`).
const CUE_TIMESTAMPS: &str = "webm_dash_manifest_cue_timestamps";

const EINVAL: i32 = 22;

/// One `<AdaptationSet>` grouping (`AdaptationSet` in webmdashenc.c: `id` is
/// `char[10]` upstream).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AdaptationSet {
    /// Set identifier from `id=`.
    pub id: String,
    /// Stream indices from `streams=`.
    pub streams: Vec<i32>,
}

/// WebM DASH Manifest muxer state (`WebMDashMuxContext` + AVOptions).
#[derive(Debug)]
pub struct WebmDashManifestMuxer {
    /// `adaptation_sets` option: `id=0,streams=0,1 id=1,streams=2`.
    pub adaptation_sets: Option<String>,
    /// `live` option (bool, default 0).
    pub is_live: bool,
    /// `chunk_start_index` option (default 0).
    pub chunk_start_index: i32,
    /// `chunk_duration_ms` option (default 1000).
    pub chunk_duration: i32,
    /// `utc_timing_url` option.
    pub utc_timing_url: Option<String>,
    /// `time_shift_buffer_depth` option (default 60.0).
    pub time_shift_buffer_depth: f64,
    /// `minimum_update_period` option (default 0).
    pub minimum_update_period: i32,
    /// Parsed adaptation sets (`as`, `nb_as`).
    as_sets: Vec<AdaptationSet>,
    /// Running representation id for non-live manifests.
    representation_id: i32,
    /// XML-escaped stream metadata (`escaped_metadata`).
    escaped_metadata: Vec<AVDictionary>,
}

impl Default for WebmDashManifestMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl WebmDashManifestMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            adaptation_sets: None,
            is_live: false,
            chunk_start_index: 0,
            chunk_duration: 1000,
            utc_timing_url: None,
            time_shift_buffer_depth: 60.0,
            minimum_update_period: 0,
            as_sets: Vec::new(),
            representation_id: 0,
            escaped_metadata: Vec::new(),
        }
    }

    /// Parsed adaptation sets (upstream `w->as`).
    #[must_use]
    pub fn adaptation_set_list(&self) -> &[AdaptationSet] {
        &self.as_sets
    }
}

/// `avio_printf()`: formatted text into an AVIO write context.
fn printf(io: &mut dyn AvioWrite, args: std::fmt::Arguments<'_>) -> Result<(), i32> {
    let s = format!("{args}");
    io.avio_write(s.as_bytes()).map(|_| ())
}

/// `avcodec_descriptor_get(codec_id)->name`. Upstream dereferences the
/// descriptor unconditionally; the manifest muxer only accepts VP8/VP9/AV1/
/// Vorbis/Opus, which all have descriptors here, so the fallback is unreachable
/// for accepted input.
fn get_codec_name(codec_id: i32) -> &'static str {
    avcodec_descriptor_get(codec_id).map_or("unknown_codec", |d| d.name)
}

/// `atof()`: parse the longest valid C floating-point prefix, 0.0 if none.
fn c_atof(s: &str) -> f64 {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
        i += 1;
    }
    let start = i;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let mut digits = 0usize;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return 0.0;
    }
    let mut end = i;
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        let mut exp_digits = 0usize;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
            exp_digits += 1;
        }
        if exp_digits > 0 {
            end = j;
        }
    }
    // Normalize the C-legal forms Rust's f64 parser rejects: "12." / ".5".
    let mut text = s[start..end].to_string();
    if text.ends_with('.') {
        text.push('0');
    }
    let sign_len = usize::from(text.starts_with(['+', '-']));
    if text[sign_len..].starts_with('.') {
        text.insert(sign_len, '0');
    }
    text.parse::<f64>().unwrap_or(0.0)
}

/// `get_duration()`: the largest non-negative stream `DURATION` tag, in
/// seconds (values are milliseconds).
fn get_duration(ctx: &AVFormatContext) -> f64 {
    let mut max = 0.0f64;
    for st in &ctx.streams {
        let md = metadata_dict(st);
        let Some(duration) = av_dict_get(Some(&md), DURATION, None, 0) else {
            continue;
        };
        let v = c_atof(duration.value.as_deref().unwrap_or(""));
        if v < 0.0 {
            continue;
        }
        if v > max {
            max = v;
        }
    }
    max / 1000.0
}

/// Convert an `AVStream.metadata` list into an `AVDictionary`, preserving
/// duplicates (`AV_DICT_MULTIKEY`) and insertion order.
fn metadata_dict(st: &AVStream) -> AVDictionary {
    let mut d: Option<AVDictionary> = None;
    for (k, v) in &st.metadata {
        av_dict_set(&mut d, Some(k), Some(v), AV_DICT_MULTIKEY);
    }
    d.unwrap_or_default()
}

/// `av_strstart(s, prefix, NULL)` for the non-NULL-ptr use here.
fn av_strstart(s: &str, prefix: &str) -> bool {
    s.starts_with(prefix)
}

/// `strftime("%Y-%m-%dT%H:%M:%SZ", gmtime_r(t))`: the exact 20-byte ISO form
/// (C returns 0 - an error - only when the buffer is too small).
fn format_utc_iso(t: i64) -> String {
    let days = t.div_euclid(86400);
    let secs = t.rem_euclid(86400);
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    let tm = Tm {
        tm_sec: (secs % 60) as i32,
        tm_min: ((secs / 60) % 60) as i32,
        tm_hour: (secs / 3600) as i32,
        tm_mday: d as i32,
        tm_mon: (m - 1) as i32,
        tm_year: (year - 1900) as i32,
        tm_wday: ((days + 4).rem_euclid(7)) as i32,
        tm_yday: 0,
        tm_isdst: 0,
    };
    strftime("%Y-%m-%dT%H:%M:%SZ", &tm)
}

impl WebmDashManifestMuxer {
    /// `write_header()` (the MPD prologue).
    fn write_mpd_header(&self, ctx: &AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        let min_buffer_time = 1.0;
        printf(
            io,
            format_args!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"),
        )?;
        printf(io, format_args!("<MPD\n"))?;
        printf(
            io,
            format_args!("  xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\"\n"),
        )?;
        printf(
            io,
            format_args!("  xmlns=\"urn:mpeg:DASH:schema:MPD:2011\"\n"),
        )?;
        printf(
            io,
            format_args!("  xsi:schemaLocation=\"urn:mpeg:DASH:schema:MPD:2011\"\n"),
        )?;
        printf(
            io,
            format_args!(
                "  type=\"{}\"\n",
                if self.is_live { "dynamic" } else { "static" }
            ),
        )?;
        if !self.is_live {
            printf(
                io,
                format_args!(
                    "  mediaPresentationDuration=\"PT{}S\"\n",
                    format_g(get_duration(ctx))
                ),
            )?;
        }
        printf(
            io,
            format_args!("  minBufferTime=\"PT{}S\"\n", format_g(min_buffer_time)),
        )?;
        let profiles = if self.is_live {
            "urn:mpeg:dash:profile:isoff-live:2011"
        } else {
            "urn:mpeg:dash:profile:webm-on-demand:2012"
        };
        printf(
            io,
            format_args!(
                "  profiles=\"{}\"{}",
                profiles,
                if self.is_live { "\n" } else { ">\n" }
            ),
        )?;
        if self.is_live {
            let local_time = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            let mut gmt_iso = format_utc_iso(local_time);
            if ctx.flags & flags::BITEXACT != 0 {
                gmt_iso.clear();
            }
            printf(
                io,
                format_args!("  availabilityStartTime=\"{}\"\n", gmt_iso),
            )?;
            printf(
                io,
                format_args!(
                    "  timeShiftBufferDepth=\"PT{}S\"\n",
                    format_g(self.time_shift_buffer_depth)
                ),
            )?;
            printf(
                io,
                format_args!(
                    "  minimumUpdatePeriod=\"PT{}S\"",
                    self.minimum_update_period
                ),
            )?;
            printf(io, format_args!(">\n"))?;
            if let Some(url) = &self.utc_timing_url {
                printf(io, format_args!("<UTCTiming\n"))?;
                printf(
                    io,
                    format_args!("  schemeIdUri=\"urn:mpeg:dash:utc:http-iso:2014\"\n"),
                )?;
                printf(io, format_args!("  value=\"{}\"/>\n", url))?;
            }
        }
        Ok(())
    }

    /// `write_footer()`.
    fn write_mpd_footer(io: &mut dyn AvioWrite) -> Result<(), i32> {
        printf(io, format_args!("</MPD>\n"))
    }

    /// `subsegment_alignment()`: all streams of the set share the cue
    /// timestamp prefix of the first one.
    fn subsegment_alignment(&self, ctx: &AVFormatContext, aset: &AdaptationSet) -> bool {
        let first = &ctx.streams[aset.streams[0] as usize];
        let gold_md = metadata_dict(first);
        let Some(gold) = av_dict_get(Some(&gold_md), CUE_TIMESTAMPS, None, 0) else {
            return false;
        };
        let gold = gold.value.clone().unwrap_or_default();
        for &idx in &aset.streams[1..] {
            let md = metadata_dict(&ctx.streams[idx as usize]);
            let Some(ts) = av_dict_get(Some(&md), CUE_TIMESTAMPS, None, 0) else {
                return false;
            };
            if !av_strstart(ts.value.as_deref().unwrap_or(""), &gold) {
                return false;
            }
        }
        true
    }

    /// `bitstream_switching()`: identical track-number prefix, codec id and
    /// extradata across the set.
    fn bitstream_switching(&self, ctx: &AVFormatContext, aset: &AdaptationSet) -> bool {
        let gold_st = &ctx.streams[aset.streams[0] as usize];
        let gold_md = metadata_dict(gold_st);
        let Some(gold_track_num) = av_dict_get(Some(&gold_md), TRACK_NUMBER, None, 0) else {
            return false;
        };
        let gold_track_num = gold_track_num.value.clone().unwrap_or_default();
        let gold_par = &gold_st.codecpar;
        for &idx in &aset.streams[1..] {
            let st = &ctx.streams[idx as usize];
            let md = metadata_dict(st);
            let Some(track_num) = av_dict_get(Some(&md), TRACK_NUMBER, None, 0) else {
                return false;
            };
            let par = &st.codecpar;
            if !av_strstart(track_num.value.as_deref().unwrap_or(""), &gold_track_num)
                || gold_par.codec_id != par.codec_id
                || gold_par.extradata.len() != par.extradata.len()
                || (!par.extradata.is_empty() && gold_par.extradata != par.extradata)
            {
                return false;
            }
        }
        true
    }

    /// `check_matching_width()`.
    fn check_matching_width(ctx: &AVFormatContext, aset: &AdaptationSet) -> bool {
        if aset.streams.len() < 2 {
            return true;
        }
        let first = ctx.streams[aset.streams[0] as usize].codecpar.width;
        aset.streams[1..]
            .iter()
            .all(|&i| first == ctx.streams[i as usize].codecpar.width)
    }

    /// `check_matching_height()`.
    fn check_matching_height(ctx: &AVFormatContext, aset: &AdaptationSet) -> bool {
        if aset.streams.len() < 2 {
            return true;
        }
        let first = ctx.streams[aset.streams[0] as usize].codecpar.height;
        aset.streams[1..]
            .iter()
            .all(|&i| first == ctx.streams[i as usize].codecpar.height)
    }

    /// `check_matching_sample_rate()`.
    fn check_matching_sample_rate(ctx: &AVFormatContext, aset: &AdaptationSet) -> bool {
        if aset.streams.len() < 2 {
            return true;
        }
        let first = ctx.streams[aset.streams[0] as usize].codecpar.sample_rate;
        aset.streams[1..]
            .iter()
            .all(|&i| first == ctx.streams[i as usize].codecpar.sample_rate)
    }

    /// `write_representation()`.
    fn write_representation(
        &self,
        io: &mut dyn AvioWrite,
        st: &AVStream,
        id: &str,
        output_width: bool,
        output_height: bool,
        output_sample_rate: bool,
    ) -> Result<(), i32> {
        let par = &st.codecpar;
        let metadata = &self.escaped_metadata[st.index as usize];
        let bandwidth = av_dict_get(Some(metadata), BANDWIDTH, None, 0);
        printf(io, format_args!("<Representation id=\"{}\"", id))?;
        let bandwidth_str: String = if let Some(b) = bandwidth {
            b.value.clone().unwrap_or_default()
        } else if self.is_live {
            // Default when live bandwidth was not provided.
            if par.codec_type == AVMEDIA_TYPE_AUDIO {
                "128000".to_string()
            } else {
                "1000000".to_string()
            }
        } else {
            return Err(averror(EINVAL));
        };
        printf(io, format_args!(" bandwidth=\"{}\"", bandwidth_str))?;
        if par.codec_type == AVMEDIA_TYPE_VIDEO && output_width {
            printf(io, format_args!(" width=\"{}\"", par.width))?;
        }
        if par.codec_type == AVMEDIA_TYPE_VIDEO && output_height {
            printf(io, format_args!(" height=\"{}\"", par.height))?;
        }
        if par.codec_type == AVMEDIA_TYPE_AUDIO && output_sample_rate {
            printf(
                io,
                format_args!(" audioSamplingRate=\"{}\"", par.sample_rate),
            )?;
        }
        if self.is_live {
            printf(
                io,
                format_args!(" codecs=\"{}\"", get_codec_name(par.codec_id)),
            )?;
            printf(
                io,
                format_args!(
                    " mimeType=\"{}/webm\"",
                    if par.codec_type == AVMEDIA_TYPE_VIDEO {
                        "video"
                    } else {
                        "audio"
                    }
                ),
            )?;
            printf(io, format_args!(" startsWithSAP=\"1\""))?;
            printf(io, format_args!(">"))?;
        } else {
            let irange = av_dict_get(Some(metadata), INITIALIZATION_RANGE, None, 0);
            let cues_start = av_dict_get(Some(metadata), CUES_START, None, 0);
            let cues_end = av_dict_get(Some(metadata), CUES_END, None, 0);
            let filename = av_dict_get(Some(metadata), FILENAME, None, 0);
            let (Some(irange), Some(cues_start), Some(cues_end), Some(filename)) =
                (irange, cues_start, cues_end, filename)
            else {
                return Err(averror(EINVAL));
            };
            let val =
                |e: &rustmpeg_util::opt::AVDictionaryEntry| e.value.clone().unwrap_or_default();
            printf(io, format_args!(">\n"))?;
            printf(io, format_args!("<BaseURL>{}</BaseURL>\n", val(filename)))?;
            printf(io, format_args!("<SegmentBase\n"))?;
            printf(
                io,
                format_args!("  indexRange=\"{}-{}\">\n", val(cues_start), val(cues_end)),
            )?;
            printf(io, format_args!("<Initialization\n"))?;
            printf(io, format_args!("  range=\"0-{}\" />\n", val(irange)))?;
            printf(io, format_args!("</SegmentBase>\n"))?;
        }
        printf(io, format_args!("</Representation>\n"))
    }

    /// Splits `<file_description>_<representation_id>.hdr` at the last `_`
    /// and the following `.` (`split_filename`); returns byte positions.
    fn split_filename(filename: &str) -> Result<(usize, usize), i32> {
        let underscore = filename.rfind('_').ok_or_else(|| averror(EINVAL))?;
        let period = filename[underscore..]
            .find('.')
            .map(|i| underscore + i)
            .ok_or_else(|| averror(EINVAL))?;
        Ok((underscore, period))
    }

    /// `write_adaptation_set()`.
    fn write_adaptation_set(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut dyn AvioWrite,
        as_index: usize,
    ) -> Result<(), i32> {
        let aset = self.as_sets[as_index].clone();
        let first_st = &ctx.streams[aset.streams[0] as usize];
        let par = first_st.codecpar.clone();
        let boolean = ["false", "true"];
        let mut subsegment_starts_with_sap = true;

        // Width/height/sample rate go into the AdaptationSet tag when equal
        // across the set; otherwise per Representation. Live always puts
        // them in the Representation tag.
        let mut width_in_as = true;
        let mut height_in_as = true;
        let mut sample_rate_in_as = true;
        if par.codec_type == AVMEDIA_TYPE_VIDEO {
            width_in_as = !self.is_live && Self::check_matching_width(ctx, &aset);
            height_in_as = !self.is_live && Self::check_matching_height(ctx, &aset);
        } else {
            sample_rate_in_as = !self.is_live && Self::check_matching_sample_rate(ctx, &aset);
        }

        printf(io, format_args!("<AdaptationSet id=\"{}\"", aset.id))?;
        printf(
            io,
            format_args!(
                " mimeType=\"{}/webm\"",
                if par.codec_type == AVMEDIA_TYPE_VIDEO {
                    "video"
                } else {
                    "audio"
                }
            ),
        )?;
        printf(
            io,
            format_args!(" codecs=\"{}\"", get_codec_name(par.codec_id)),
        )?;

        let md0 = &self.escaped_metadata[first_st.index as usize];
        if let Some(lang) = av_dict_get(Some(md0), "language", None, 0) {
            printf(
                io,
                format_args!(" lang=\"{}\"", lang.value.clone().unwrap_or_default()),
            )?;
        }

        if par.codec_type == AVMEDIA_TYPE_VIDEO && width_in_as {
            printf(io, format_args!(" width=\"{}\"", par.width))?;
        }
        if par.codec_type == AVMEDIA_TYPE_VIDEO && height_in_as {
            printf(io, format_args!(" height=\"{}\"", par.height))?;
        }
        if par.codec_type == AVMEDIA_TYPE_AUDIO && sample_rate_in_as {
            printf(
                io,
                format_args!(" audioSamplingRate=\"{}\"", par.sample_rate),
            )?;
        }

        printf(
            io,
            format_args!(
                " bitstreamSwitching=\"{}\"",
                boolean[usize::from(self.bitstream_switching(ctx, &aset))]
            ),
        )?;
        printf(
            io,
            format_args!(
                " subsegmentAlignment=\"{}\"",
                boolean[usize::from(self.is_live || self.subsegment_alignment(ctx, &aset))]
            ),
        )?;

        for &idx in &aset.streams {
            let st = &ctx.streams[idx as usize];
            let md = metadata_dict(st);
            if !self.is_live {
                let kf = av_dict_get(Some(&md), CLUSTER_KEYFRAME, None, 0);
                let missing_or_zero = match kf {
                    None => true,
                    Some(kf) => kf.value.as_deref().unwrap_or("").starts_with('0'),
                };
                if missing_or_zero {
                    subsegment_starts_with_sap = false;
                }
            }
        }
        printf(
            io,
            format_args!(
                " subsegmentStartsWithSAP=\"{}\"",
                i32::from(subsegment_starts_with_sap)
            ),
        )?;
        printf(io, format_args!(">\n"))?;

        if self.is_live {
            let md = &self.escaped_metadata[first_st.index as usize];
            let Some(filename) = av_dict_get(Some(md), FILENAME, None, 0) else {
                return Err(averror(EINVAL));
            };
            let filename = filename.value.clone().unwrap_or_default();
            let (underscore, _period) = Self::split_filename(&filename)?;
            let stem = &filename[..underscore];
            printf(
                io,
                format_args!(
                    "<ContentComponent id=\"1\" type=\"{}\"/>\n",
                    if par.codec_type == AVMEDIA_TYPE_VIDEO {
                        "video"
                    } else {
                        "audio"
                    }
                ),
            )?;
            printf(io, format_args!("<SegmentTemplate"))?;
            printf(io, format_args!(" timescale=\"1000\""))?;
            printf(io, format_args!(" duration=\"{}\"", self.chunk_duration))?;
            printf(
                io,
                format_args!(" media=\"{}_$RepresentationID$_$Number$.chk\"", stem),
            )?;
            printf(
                io,
                format_args!(" startNumber=\"{}\"", self.chunk_start_index),
            )?;
            printf(
                io,
                format_args!(" initialization=\"{}_$RepresentationID$.hdr\"", stem),
            )?;
            printf(io, format_args!("/>\n"))?;
        }

        for &idx in &aset.streams {
            let st = &ctx.streams[idx as usize];
            let representation_id: String = if self.is_live {
                let md = &self.escaped_metadata[st.index as usize];
                let Some(filename) = av_dict_get(Some(md), FILENAME, None, 0) else {
                    return Err(averror(EINVAL));
                };
                let filename = filename.value.clone().unwrap_or_default();
                let (underscore, period) = Self::split_filename(&filename)?;
                filename[underscore + 1..period].to_string()
            } else {
                let id = self.representation_id.to_string();
                self.representation_id += 1;
                id
            };
            self.write_representation(
                io,
                st,
                &representation_id,
                !width_in_as,
                !height_in_as,
                !sample_rate_in_as,
            )?;
        }
        printf(io, format_args!("</AdaptationSet>\n"))
    }

    /// `webm_dash_manifest_write_header()` body: validate codecs, escape
    /// metadata, parse adaptation sets and write the manifest.
    fn write_manifest(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Only the codecs the WebM DASH specification lists are accepted.
        for st in &ctx.streams {
            let codec_id = st.codecpar.codec_id;
            if codec_id != AV_CODEC_ID_VP8
                && codec_id != AV_CODEC_ID_VP9
                && codec_id != AV_CODEC_ID_AV1
                && codec_id != AV_CODEC_ID_VORBIS
                && codec_id != AV_CODEC_ID_OPUS
            {
                return Err(averror(EINVAL));
            }
        }
        // Escape every stream metadata value (XML mode with double quotes).
        self.escaped_metadata = ctx
            .streams
            .iter()
            .map(|st| {
                let src = metadata_dict(st);
                let mut d: Option<AVDictionary> = None;
                let mut prev = None;
                while let Some(entry) = av_dict_iterate(Some(&src), prev) {
                    prev = Some(entry);
                    let value = entry.value.clone().unwrap_or_default();
                    let escaped = av_escape(
                        &value,
                        None,
                        AVEscapeMode::Xml,
                        AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES,
                    );
                    av_dict_set(&mut d, Some(&entry.key), Some(&escaped), AV_DICT_MULTIKEY);
                }
                d.unwrap_or_default()
            })
            .collect();
        self.parse_adaptation_sets(ctx)?;
        self.write_mpd_header(ctx, io)?;
        printf(io, format_args!("<Period id=\"0\""))?;
        printf(io, format_args!(" start=\"PT{}S\"", format_g(0.0)))?;
        if !self.is_live {
            printf(
                io,
                format_args!(" duration=\"PT{}S\"", format_g(get_duration(ctx))),
            )?;
        }
        printf(io, format_args!(" >\n"))?;
        for i in 0..self.as_sets.len() {
            self.write_adaptation_set(ctx, io, i)?;
        }
        printf(io, format_args!("</Period>\n"))?;
        Self::write_mpd_footer(io)
    }

    /// `parse_adaptation_sets()`: `id=0,streams=0,1,2 id=1,streams=3,4`.
    fn parse_adaptation_sets(&mut self, ctx: &AVFormatContext) -> Result<(), i32> {
        #[derive(PartialEq, Eq, Clone, Copy)]
        enum State {
            NewSet,
            ParsedId,
            ParsingStreams,
        }
        let Some(spec) = self.adaptation_sets.clone() else {
            return Err(averror(EINVAL));
        };
        let b = spec.as_bytes();
        let mut p = 0usize;
        let mut state = State::NewSet;
        loop {
            if p >= b.len() {
                // *p == '\0'
                if state == State::NewSet {
                    break;
                }
                return Err(averror(EINVAL));
            } else if state == State::NewSet && b[p] == b' ' {
                p += 1;
                continue;
            } else if state == State::NewSet && spec[p..].starts_with("id=") {
                p += 3; // consume "id="
                let Some(comma_rel) = spec[p..].find(',') else {
                    return Err(averror(EINVAL));
                };
                let comma = p + comma_rel;
                if comma - p >= 10 {
                    // char id[10]
                    return Err(averror(EINVAL));
                }
                self.as_sets.push(AdaptationSet {
                    id: spec[p..comma].to_string(),
                    streams: Vec::new(),
                });
                p = comma + 1;
                state = State::ParsedId;
            } else if state == State::ParsedId && spec[p..].starts_with("streams=") {
                p += 8; // consume "streams="
                state = State::ParsingStreams;
            } else if state == State::ParsingStreams {
                let (num, q) = strtoll(&spec, p);
                if !b.get(p).is_some_and(u8::is_ascii_digit)
                    || !(q >= b.len() || matches!(b[q], b' ' | b',' | 0))
                    || num < 0
                    || num >= ctx.streams.len() as i64
                {
                    return Err(averror(EINVAL));
                }
                let set = self.as_sets.last_mut().unwrap();
                set.streams.push(num as i32);
                if q >= b.len() {
                    break;
                }
                if b[q] == b' ' {
                    state = State::NewSet;
                }
                p = q + 1;
            } else {
                return Err(-1);
            }
        }
        Ok(())
    }
}

/// C `strtoll(s + pos, &q, 10)`: returns (value, end index). Saturates on
/// overflow like C; `q` stays at `pos` when no conversion happened.
fn strtoll(s: &str, pos: usize) -> (i64, usize) {
    let b = s.as_bytes();
    let mut i = pos;
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let digits_start = i;
    let mut v: i64 = 0;
    let mut overflow = false;
    while i < b.len() && b[i].is_ascii_digit() {
        let d = i64::from(b[i] - b'0');
        match v.checked_mul(10).and_then(|x| x.checked_add(d)) {
            Some(nv) => v = nv,
            None => overflow = true,
        }
        i += 1;
    }
    if i == digits_start {
        return (0, pos);
    }
    let v = if overflow {
        i64::MAX
    } else if neg {
        -v
    } else {
        v
    };
    (v, i)
}

impl OutputFormat for WebmDashManifestMuxer {
    fn name(&self) -> &'static str {
        "webm_dash_manifest"
    }

    fn long_name(&self) -> &'static str {
        "WebM DASH Manifest"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let ret = self.write_manifest(ctx, io);
        // fail: free_adaptation_sets() + escaped metadata on every exit.
        self.as_sets.clear();
        self.escaped_metadata.clear();
        ret
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
        _pkt: &rustmpeg_util::AVPacket,
    ) -> Result<(), i32> {
        Err(AVERROR_EOF)
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atof_is_c_prefix_parser() {
        assert_eq!(c_atof("12003"), 12003.0);
        assert_eq!(c_atof("00:00:12.003000000"), 0.0);
        assert_eq!(c_atof("12.5ms"), 12.5);
        assert_eq!(c_atof("  -3e2xyz"), -300.0);
        assert_eq!(c_atof("abc"), 0.0);
        assert_eq!(c_atof(".5"), 0.5);
        assert_eq!(c_atof("7."), 7.0);
    }

    #[test]
    fn split_filename_last_underscore() {
        assert_eq!(
            WebmDashManifestMuxer::split_filename("chunk_0.webm"),
            Ok((5, 7))
        );
        assert_eq!(
            WebmDashManifestMuxer::split_filename("a_b_c.hdr"),
            Ok((3, 5))
        );
        assert_eq!(
            WebmDashManifestMuxer::split_filename("noextension_hdr"),
            Err(averror(EINVAL))
        );
        assert_eq!(
            WebmDashManifestMuxer::split_filename("plain.hdr"),
            Err(averror(EINVAL))
        );
    }

    #[test]
    fn utc_iso_format() {
        // 2020-01-02T03:04:05Z
        assert_eq!(format_utc_iso(1_577_934_245), "2020-01-02T03:04:05Z");
        assert_eq!(format_utc_iso(0), "1970-01-01T00:00:00Z");
    }

    #[test]
    fn strtoll_matches_c() {
        assert_eq!(strtoll("12,3", 0), (12, 2));
        assert_eq!(strtoll("  -7 x", 0), (-7, 4));
        assert_eq!(strtoll("abc", 0), (0, 0));
        assert_eq!(strtoll("99999999999999999999999", 0).0, i64::MAX);
    }
}
