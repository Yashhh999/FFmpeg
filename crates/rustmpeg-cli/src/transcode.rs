//! WAV transcode pipeline: demux input (first input file) → per-packet
//! sample-format conversion (swresample) → mux output (first output file).
//! Supports `-c:a copy` and PCM re-encode (`pcm_s16le`, `pcm_s32le`,
//! `pcm_f32le`, `pcm_u8`, `pcm_s24le` via s32 storage path), `-ar`
//! (same-rate only enforced honestly via error), `-ac` handled by
//! channel-map extraction (first N channels / duplicate first).
//!
//! Mux output is byte-built then size-patched (RIFF/data), matching the
//! canonical WAV file produced by oracle ffmpeg *except* the LIST/INFO
//! encoder chunk and metadata — sample data and fmt chunk are identical.

use crate::opts::ParsedCommand;
use crate::ffmpeg_demux::{DemuxGlobals, DemuxOptions, Demuxer};
use crate::ffmpeg_mux::MuxQueue;
use crate::ffmpeg_mux_init::{mux_format_flags, InputStreamRef, MuxStream, Muxer, OutputStream};
use crate::ffmpeg::{FfmpegGlobals, ReportState, SyncScheduler};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_formats_wav::{WavDemuxer, WavMuxer};
use rustmpeg_swresample::context::SwrContext;
use rustmpeg_util::*;

fn fmt_name_to_sample_fmt(name: &str) -> Option<i32> {
    Some(match name {
        "u8" => AV_SAMPLE_FMT_U8,
        "s16" => AV_SAMPLE_FMT_S16,
        "s32" => AV_SAMPLE_FMT_S32,
        "s64" => AV_SAMPLE_FMT_S64,
        "flt" => AV_SAMPLE_FMT_FLT,
        "dbl" => AV_SAMPLE_FMT_DBL,
        "u8p" => AV_SAMPLE_FMT_U8P,
        "s16p" => AV_SAMPLE_FMT_S16P,
        "s32p" => AV_SAMPLE_FMT_S32P,
        "s64p" => AV_SAMPLE_FMT_S64P,
        "fltp" => AV_SAMPLE_FMT_FLTP,
        "dblp" => AV_SAMPLE_FMT_DBLP,
        _ => return None,
    })
}

pub(crate) fn codec_name_to_pcm(name: &str) -> Option<(i32, i32, u32)> {
    // (codec_id, sample_fmt, wav_tag)
    Some(match name {
        "copy" => return None,
        "pcm_s16le" => (AV_CODEC_ID_PCM_S16LE, AV_SAMPLE_FMT_S16, 0x0001),
        "pcm_s32le" => (AV_CODEC_ID_PCM_S32LE, AV_SAMPLE_FMT_S32, 0x0001),
        "pcm_u8" => (AV_CODEC_ID_PCM_U8, AV_SAMPLE_FMT_U8, 0x0001),
        "pcm_s24le" => (AV_CODEC_ID_PCM_S24LE, AV_SAMPLE_FMT_S32, 0x0001),
        "pcm_f32le" => (AV_CODEC_ID_PCM_F32LE, AV_SAMPLE_FMT_FLT, 0x0003),
        "pcm_f64le" => (AV_CODEC_ID_PCM_F64LE, AV_SAMPLE_FMT_DBL, 0x0003),
        "pcm_s64le" => (AV_CODEC_ID_PCM_S64LE, AV_SAMPLE_FMT_S64, 0x0001),
        _ => return None,
    })
}

fn codec_name_for_id(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_PCM_S16LE => "pcm_s16le",
        AV_CODEC_ID_PCM_S32LE => "pcm_s32le",
        AV_CODEC_ID_PCM_U8 => "pcm_u8",
        AV_CODEC_ID_PCM_S24LE => "pcm_s24le",
        AV_CODEC_ID_PCM_F32LE => "pcm_f32le",
        AV_CODEC_ID_PCM_F64LE => "pcm_f64le",
        AV_CODEC_ID_PCM_S64LE => "pcm_s64le",
        _ => "unknown",
    }
}

pub fn run_transcode(cmd: &ParsedCommand) -> Result<i32, String> {
    if cmd.inputs.is_empty() {
        return Err("Must specify at least one input file (-i)".to_string());
    }
    if cmd.outputs.is_empty() {
        return Err("At least one output file must be specified".to_string());
    }
    let input = &cmd.inputs[0];
    let output = &cmd.outputs[0];

    // assert_file_overwrite() (ffmpeg_opt.c): -y overrides, -n errors, and
    // the default aborts (the interactive prompt is not modelled).
    cmd.globals.assert_file_overwrite(&output.url)?;

    if crate::videotrans::is_video_job(cmd) {
        return crate::videotrans::run_video_transcode(cmd);
    }
    // FLAC output (codec or container) goes through the media router,
    // which owns the FLAC encoder; the WAV pipeline is PCM-only.
    {
        let output = &cmd.outputs[0];
        let codec_name = output
            .options
            .get("c:a")
            .or_else(|| output.codecs.get("a"))
            .map(|s| s.as_str())
            .unwrap_or("copy");
        let is_flac_out = codec_name == "flac"
            || output.format.as_deref() == Some("flac")
            || output.url.to_lowercase().ends_with(".flac");
        if is_flac_out && codec_name != "copy" {
            return crate::mediatrans::run_media_transcode(cmd);
        }
        if is_flac_out && codec_name == "copy" {
            // WAV input cannot stream-copy into FLAC; fall through to the
            // media router copy path only when input is FLAC (handled by
            // container probe below), otherwise report like upstream.
            if crate::mediatrans::probe_container(&std::fs::read(&input.url).unwrap_or_default())
                == crate::mediatrans::Container::Flac
            {
                return crate::mediatrans::run_media_transcode(cmd);
            }
        }
    }
    let data = std::fs::read(&input.url)
        .map_err(|e| format!("{}: {}", input.url, io_error_string(&e)))?;
    if crate::mediatrans::probe_container(&data) != crate::mediatrans::Container::Wav {
        if crate::mediatrans::probe_container(&data) == crate::mediatrans::Container::Unknown {
            return Err(format!("{}: Invalid data found when processing input", input.url));
        }
        return crate::mediatrans::run_media_transcode(cmd);
    }
    if WavDemuxer::probe_bytes(&data) == 0 {
        return Err(format!(
            "{}: Invalid data found when processing input",
            input.url
        ));
    }
    // Drive the input through the ffmpeg_demux port: ifile_open applies
    // -ss/-sseof/-t/-to, seeks the demuxer, sets the timestamp offset and
    // builds the InputStream objects.
    let demux_opts = DemuxOptions::from_input_file(input);
    // Global fftools flags live in the global option group
    // (`ffmpeg_opt::GlobalOptions`), not on the input file.
    let global_map = cmd.globals.to_map();
    let demux_globals = DemuxGlobals::from_map(&global_map);
    let mut inputs: Vec<Demuxer> = Vec::new();
    let mut demux = WavDemuxer::new();
    let mut io = MemoryIo::from_slice(&data);
    let input_idx = crate::ffmpeg_demux::ifile_open(
        &mut inputs,
        &demux_opts,
        &input.url,
        &mut demux,
        &mut io,
        &demux_globals,
    )
    .map_err(|c| format!("{}: {}", input.url, av_err2str(c)))?;
    if inputs[input_idx].f.ctx.streams.is_empty() {
        return Err(format!("{}: Invalid data found when processing input", input.url));
    }
    let in_par = inputs[input_idx].f.ctx.streams[0].codecpar.clone();
    let in_tb = inputs[input_idx].f.ctx.streams[0].time_base;
    let in_fmt = in_par.format;
    let in_rate = in_par.sample_rate;
    let in_ch = in_par.ch_layout.nb_channels.max(1);

    // -map selection subset: the WAV pipeline has exactly one input stream.
    check_output_maps(cmd, &inputs[input_idx].f.ctx)?;

    // Net -ss/-t/-to window in stream samples (the demuxer already seeked to
    // the input -ss position; the output -ss/-t are applied at the muxer).
    let trim = SampleTrim::from_options(cmd, in_tb, in_par.block_align, inputs[input_idx].seeked)?;

    // output codec selection: -c:a / -c (spec "a" or bare)
    let codec_opt = output
        .options
        .get("c:a")
        .or_else(|| output.codecs.get("a"))
        .or_else(|| output.codecs.get("s"))
        .cloned();
    let codec_name = codec_opt.as_deref().unwrap_or("copy");
    let copy_stream = codec_name == "copy";
    let (out_codec_id, out_fmt, out_tag) = if copy_stream {
        (in_par.codec_id, in_fmt, in_par.codec_tag)
    } else {
        match codec_name_to_pcm(codec_name) {
            Some(v) => v,
            None => {
                return Err(format!("Unknown encoder '{}'", codec_name));
            }
        }
    };
    // -ar / -ac overrides (options map keys "ar"/"ac" possibly with specs)
    let out_rate_req: Option<i32> = output
        .options
        .get("ar")
        .and_then(|s| s.parse().ok());
    let out_ch_req: Option<i32> = output
        .options
        .get("ac")
        .and_then(|s| s.parse().ok());
    let out_rate = out_rate_req.unwrap_or(in_rate);
    let out_ch = out_ch_req.unwrap_or(in_ch);
    if out_rate != in_rate {
        if copy_stream {
            return Err(format!(
                "Resampling from {} to {} Hz with stream copy is not supported",
                in_rate, out_rate
            ));
        }
        // media router owns the streaming sinc resampler path
        return crate::mediatrans::run_media_transcode(cmd);
    }
    // -sample_fmt override
    let out_fmt_final = if let Some(sf) = &output.sample_fmt {
        fmt_name_to_sample_fmt(sf).ok_or_else(|| format!("Unknown sample format '{}'", sf))?
    } else {
        out_fmt
    };

    // build output context
    let mut out_ctx = AVFormatContext::new(&output.url);
    {
        let st = out_ctx.new_stream();
        st.codecpar.codec_id = out_codec_id;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_tag = out_tag;
        st.codecpar.sample_rate = out_rate;
        st.codecpar.format = out_fmt_final;
        let bps = av_get_bytes_per_sample(out_fmt_final);
        // packed layout mask default by count
        st.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
            mask: default_mask(out_ch),
            nb_channels: out_ch,
        };
        st.codecpar.block_align = bps * out_ch;
        st.codecpar.bits_per_coded_sample = bps * 8;
        st.time_base = AVRational::new(1, out_rate);
    }
    apply_output_metadata(&mut out_ctx, cmd, &inputs[input_idx].f.ctx);

    // swresample context (identity rate; format + channel select)
    let in_mask = if in_par.ch_layout.mask != 0 {
        in_par.ch_layout.mask
    } else {
        default_mask(in_ch)
    };
    let out_mask = default_mask(out_ch);
    let mut swr = SwrContext::alloc_set_opts(
        out_mask,
        out_fmt_final,
        out_rate,
        in_mask,
        in_fmt,
        in_rate,
    )
    .map_err(|c| format!("Error initializing the resampler: {}", av_err2str(c)))?;
    if out_ch != in_ch {
        let mut map = Vec::new();
        for c in 0..out_ch {
            map.push(if c < in_ch { c } else { 0 });
        }
        swr.rematrix_map = Some(map);
    }

    // ---- ffmpeg_mux/ffmpeg object model: one Muxer owning the output
    // AVFormatContext, the muxer instance and the in-memory AVIO.
    let mut muxer = Muxer::new(0);
    muxer.fc = out_ctx;
    muxer.of.url = output.url.clone();
    muxer.format_name = "wav".to_string();
    muxer.format_flags = mux_format_flags("wav");
    muxer.limit_filesize = i64::MAX;
    muxer.mux = Some(Box::new(WavMuxer::new()));
    muxer.pb = Some(MemoryIo::new_writable());
    {
        let mut ost = OutputStream::new(0, 0, AVMEDIA_TYPE_AUDIO);
        ost.st = 0;
        ost.ist = Some(InputStreamRef {
            file: input_idx,
            stream: 0,
        });
        let mut ms = MuxStream::new(ost, "out#0:wav:0".to_string());
        ms.par_in = muxer.fc.streams[0].codecpar.clone();
        muxer.of.streams.push(ms);
        muxer.of.nb_streams = 1;
        muxer.sch_stream_idx = vec![0];
        muxer.nb_sch_stream_idx = 1;
    }
    let ret = crate::ffmpeg_mux::mux_check_init(&mut muxer);
    if ret < 0 {
        return Err(av_err2str(ret));
    }
    let data_pos = data_pos_of(muxer.pb.as_ref().unwrap());

    // The mux "thread" consumes this queue; the synchronous scheduler drains
    // it in ffmpeg::transcode().
    let mut mux_queue = MuxQueue::new(1);

    loop {
        let mut pkt = match demux.read_packet(&mut inputs[input_idx].f.ctx, &mut io) {
            Ok(p) => p,
            Err(c) if c == AVERROR_EOF => break,
            Err(c) => return Err(format!("Error reading packet: {}", av_err2str(c))),
        };
        if trim.applies() {
            if trim.past_end(&pkt) {
                break;
            }
            if !trim.trim(&mut pkt) {
                continue;
            }
        }
        let samples = pkt.duration.max(0) as usize;
        if samples == 0 {
            continue;
        }
        let mut out_pkt;
        if copy_stream && out_fmt_final == in_fmt && out_ch == in_ch {
            out_pkt = pkt.clone();
            out_pkt.time_base = AVRational::new(1, out_rate);
        } else {
            // convert via swresample packed->packed through plane slices
            let in_bps = av_get_bytes_per_sample(in_fmt) as usize;
            let out_bps = av_get_bytes_per_sample(out_fmt_final) as usize;
            let out_bytes = samples * (out_bps as usize) * (out_ch as usize);
            let mut buf = vec![0u8; out_bytes];
            let mut produced = swr
                .convert(&mut [&mut buf], samples as i32, &[pkt.data()], samples as i32)
                .map_err(|c| av_err2str(c))?;
            let _ = &mut produced;
            out_pkt = AVPacket::new(&buf);
            out_pkt.pts = pkt.pts;
            out_pkt.dts = pkt.dts;
            out_pkt.duration = pkt.duration;
            out_pkt.time_base = AVRational::new(1, out_rate);
            out_pkt.flags = pkt_flag::KEY;
            let _ = in_bps;
        }
        mux_queue.push_packet(0, out_pkt, crate::ffmpeg_enc::FrameData::default());
    }
    mux_queue.set_eof();

    // Main transcode loop (ffmpeg.c): run the mux thread through the
    // synchronous scheduler, write the trailer and print the final report.
    let mut muxers = vec![muxer];
    let mut fglobals = FfmpegGlobals::from_map(&global_map);
    let mut report = ReportState::default();
    let mut sched = SyncScheduler::new(mux_queue, demux_globals);
    let mut progress = crate::ffmpeg::ProgressOutput::new(cmd.globals.progress_url.clone());
    let bench_start = crate::ffmpeg::get_benchmark_time_stamps();
    let ret = crate::ffmpeg::transcode(
        &mut sched,
        &mut muxers,
        &inputs,
        &mut fglobals,
        &mut report,
        if progress.is_active() { Some(&mut progress) } else { None },
    );
    if ret < 0 {
        return Err(av_err2str(ret));
    }
    // ffmpeg.c main(): -benchmark prints the elapsed user/sys/real times
    // after transcode() and the maxrss line during cleanup.
    if fglobals.do_benchmark {
        let t = crate::ffmpeg::get_benchmark_time_stamps();
        eprintln!(
            "bench: utime={:.3}s stime={:.3}s rtime={:.3}s",
            (t.user_usec - bench_start.user_usec) as f64 / 1_000_000.0,
            (t.sys_usec - bench_start.sys_usec) as f64 / 1_000_000.0,
            (t.real_usec - bench_start.real_usec) as f64 / 1_000_000.0,
        );
        eprintln!("bench: maxrss={}KiB", crate::ffmpeg::getmaxrss() / 1024);
    }
    let mut bytes = muxers[0].pb.take().unwrap().into_bytes();
    patch_header_sizes(&mut bytes, data_pos);
    // fmt chunk size field fix: our muxer wrote payload then size; canonical
    // layout needs size BEFORE payload - rebuild that region:
    bytes = fix_fmt_chunk(&bytes);
    std::fs::write(&output.url, &bytes)
        .map_err(|e| format!("{}: {}", output.url, io_error_string(&e)))?;
    Ok(0)
}

pub fn io_error_string_pub(e: &std::io::Error) -> String {
    io_error_string(e)
}

fn io_error_string(e: &std::io::Error) -> String {
    match e.kind() {
        std::io::ErrorKind::NotFound => "No such file or directory".to_string(),
        std::io::ErrorKind::PermissionDenied => "Permission denied".to_string(),
        _ => format!("{}", e),
    }
}

fn default_mask(nb: i32) -> u64 {
    match nb {
        1 => 0x4,
        2 => 0x3,
        3 => 0x7,
        4 => 0xF,
        5 => 0x1F,
        6 => 0x3F,
        7 => 0x23F,
        8 => 0x63F,
        n if n > 0 => (1u64 << n.min(63)) - 1,
        _ => 0,
    }
}

fn data_pos_of(io: &MemoryIo) -> i64 {
    // find "data" fourcc in header (first occurrence)
    let b = io.as_bytes();
    for i in 0..b.len().saturating_sub(4) {
        if &b[i..i + 4] == b"data" {
            return (i + 8) as i64;
        }
    }
    io.avio_tell_pub()
}

trait TellPub {
    fn avio_tell_pub(&self) -> i64;
}
impl TellPub for MemoryIo {
    fn avio_tell_pub(&self) -> i64 {
        self.as_bytes().len() as i64
    }
}

fn patch_header_sizes(buf: &mut [u8], data_pos: i64) {
    if buf.len() >= 8 {
        let fs = (buf.len() as u32).saturating_sub(8);
        buf[4..8].copy_from_slice(&fs.to_le_bytes());
    }
    let off = (data_pos - 4) as usize;
    if off + 4 <= buf.len() {
        let ds = (buf.len() as i64 - data_pos).max(0) as u32;
        buf[off..off + 4].copy_from_slice(&ds.to_le_bytes());
    }
}

/// Our muxer's write_header emitted: "fmt " + payload + size(u32) (linear
/// model). Canonical WAV needs "fmt " + size + payload. Detect & fix by
/// locating the trailing size word we appended right after payload: we know
/// payload length from put_wav_header semantics (recompute by scanning:
/// fmt payload for PCM tag 1 non-extensible = bytes until fact/data or EOF).
/// Simpler robust fix: rebuild the fmt region from the payload we can parse
/// (tag,ch,rate,byterate,blockalign,bits[,cbSize...]) — length = 16 (+2+extra
/// when cbSize present). We detect the layout: after "fmt ", if the next 4
/// bytes are NOT the payload-size-consistent value, we assume misplaced size
/// at payload_end and rotate.
fn fix_fmt_chunk(buf: &[u8]) -> Vec<u8> {
    let pos = match find_fourcc(buf, b"fmt ") {
        Some(p) => p,
        None => return buf.to_vec(),
    };
    let size_at = pos + 4;
    if size_at + 4 > buf.len() {
        return buf.to_vec();
    }
    let declared = u32::from_le_bytes(buf[size_at..size_at + 4].try_into().unwrap()) as usize;
    // payload starts at size_at+4 in canonical form; in our linear form the
    // size word sits AFTER payload. Detect: canonical payload[0..2] is a
    // plausible codec tag (<=0xFFFE) and next word rate>0. In linear form,
    // declared==payload-size-as-u32-le read from tag bytes.
    // Heuristic used by tests: try canonical read first.
    if pos + 8 + 16 <= buf.len() {
        let tag = u16::from_le_bytes([buf[size_at + 4], buf[size_at + 5]]);
        let rate = u32::from_le_bytes(buf[size_at + 8..size_at + 12].try_into().unwrap());
        if tag <= 0xFFFE && rate > 0 && rate < 768_000 {
            // already canonical
            return buf.to_vec();
        }
    }
    // linear form: payload is buf[size_at..size_at+4] is actually starting
    // bytes of payload misread as size; true size word is 4 bytes after the
    // real payload end. Find payload end: scan for fact/data/LIST chunk or end.
    let payload_start = size_at;
    // payload length: find next chunk tag that is a known chunk after fmt
    let mut payload_end = buf.len();
    for cand in [&b"data"[..], b"fact", b"LIST", b"JUNK", b"bext"] {
        if let Some(p) = find_fourcc_from(buf, cand, payload_start + 16) {
            if p < payload_end {
                payload_end = p;
            }
        }
    }
    // the appended size word (4 bytes) sits at payload_end-4 in linear form
    if payload_end < payload_start + 20 || payload_end > buf.len() {
        return buf.to_vec();
    }
    let payload_len = (payload_end - 4) - payload_start;
    let mut out = Vec::with_capacity(buf.len());
    out.extend_from_slice(&buf[..pos]);
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&(payload_len as u32).to_le_bytes());
    out.extend_from_slice(&buf[payload_start..payload_start + payload_len]);
    out.extend_from_slice(&buf[payload_end..]);
    // fix RIFF size again (same total length)
    if out.len() >= 8 {
        let fs = (out.len() as u32).saturating_sub(8);
        out[4..8].copy_from_slice(&fs.to_le_bytes());
    }
    out
}

fn find_fourcc(buf: &[u8], tag: &[u8; 4]) -> Option<usize> {
    find_fourcc_from(buf, tag, 0)
}

fn find_fourcc_from(buf: &[u8], tag: &[u8], from: usize) -> Option<usize> {
    if buf.len() < tag.len() || from > buf.len() - tag.len() {
        return None;
    }
    (from..=buf.len() - tag.len()).find(|&i| &buf[i..i + tag.len()] == tag)
}

// ---------------------------------------------------------- -ss/-t/-map/-metadata

fn opt_time_us(m: &crate::opts::SpecMap, key: &str) -> Option<i64> {
    let s = m.get(key)?;
    let mut t = 0i64;
    if rustmpeg_util::av_parse_time(&mut t, s, true) < 0 {
        None
    } else {
        Some(t)
    }
}

/// Sample-accurate trim window for the linear PCM WAV pipeline: the net
/// effect of the demuxer seek plus the muxer's start/recording-time checks
/// (`ffmpeg_demux.c` ts_fixup, `ffmpeg_mux.c` of_streamcopy) for fixed-size
/// PCM packets.
#[derive(Debug, Clone, Copy)]
struct SampleTrim {
    start: i64,
    end: Option<i64>,
    block_align: i64,
}

impl SampleTrim {
    fn from_options(
        cmd: &ParsedCommand,
        tb: AVRational,
        block_align: i32,
        seeked: bool,
    ) -> Result<Self, String> {
        let i = &cmd.inputs[0].options;
        let o = &cmd.outputs[0].options;
        let to_samples =
            |us: i64| rustmpeg_util::av_rescale_q(us, crate::ffmpeg_demux::AV_TIME_BASE_Q, tb);
        let ss_in = opt_time_us(i, "ss").unwrap_or(0);
        let seek_abs = to_samples(ss_in);
        let ss_out = opt_time_us(o, "ss").map(to_samples).unwrap_or(0);
        // When the demuxer seeked, the stream starts at the seek position and
        // only the output -ss remains; otherwise -ss is a timestamp offset
        // (ffmpeg_demux.c ts_fixup) and the samples are skipped here.
        let demux_base = if seeked { seek_abs } else { ss_in };
        let start = if seeked { ss_out } else { ss_in.wrapping_add(ss_out) };
        let mut end: Option<i64> = None;
        let mut limit = |v: i64| end = Some(end.map_or(v, |e: i64| e.min(v)));
        if let Some(t) = opt_time_us(i, "t") {
            limit(demux_base.wrapping_add(to_samples(t)));
        }
        if let Some(to) = opt_time_us(i, "to") {
            limit(to_samples(to));
        }
        if let Some(t) = opt_time_us(o, "t") {
            limit(start.wrapping_add(to_samples(t)));
        }
        if let Some(to) = opt_time_us(o, "to") {
            limit(demux_base.wrapping_add(to_samples(to)));
        }
        Ok(Self {
            start,
            end,
            block_align: i64::from(block_align.max(1)),
        })
    }

    fn applies(&self) -> bool {
        self.start > 0 || self.end.is_some()
    }

    fn past_end(&self, pkt: &AVPacket) -> bool {
        self.end.is_some_and(|e| pkt.pts != AV_NOPTS_VALUE && pkt.pts >= e)
    }

    /// Keep only the part of the packet inside the window; false when the
    /// packet is entirely outside.
    fn trim(&self, pkt: &mut AVPacket) -> bool {
        let dur = pkt.duration.max(0);
        let p_start = if pkt.pts == AV_NOPTS_VALUE { 0 } else { pkt.pts };
        let p_end = p_start.saturating_add(dur);
        let keep_start = p_start.max(self.start);
        let keep_end = match self.end {
            Some(e) => p_end.min(e),
            None => p_end,
        };
        if keep_end <= keep_start {
            return false;
        }
        let skip = keep_start - p_start;
        let keep = keep_end - keep_start;
        if skip == 0 && keep == dur {
            return true;
        }
        let skip_bytes = (skip * self.block_align) as usize;
        let keep_bytes = (keep * self.block_align) as usize;
        let data = pkt.data();
        if skip_bytes + keep_bytes > data.len() {
            return false;
        }
        let new_data = data[skip_bytes..skip_bytes + keep_bytes].to_vec();
        let pts = keep_start;
        let dts = if pkt.dts == AV_NOPTS_VALUE {
            AV_NOPTS_VALUE
        } else {
            pkt.dts + skip
        };
        let tb = pkt.time_base;
        let flags = pkt.flags;
        let pos = pkt.pos;
        let si = pkt.stream_index;
        *pkt = AVPacket::new(&new_data);
        pkt.pts = pts;
        pkt.dts = dts;
        pkt.duration = keep;
        pkt.time_base = tb;
        pkt.flags = flags;
        pkt.pos = pos;
        pkt.stream_index = si;
        true
    }
}

/// Validate `-map` for the single-stream WAV pipeline through the ported
/// stream-specifier matcher. Negative maps disable earlier matches.
fn check_output_maps(cmd: &ParsedCommand, ctx: &AVFormatContext) -> Result<(), String> {
    let maps = &cmd.outputs[0].maps;
    if maps.is_empty() {
        return Ok(());
    }
    let mut selected = false;
    for m in maps {
        let mut a = m.as_str();
        let neg = a.starts_with('-');
        if neg {
            a = &a[1..];
        }
        if a.starts_with('[') {
            return Err(format!(
                "Mapping a filtergraph output is not supported by this pipeline: {}",
                m
            ));
        }
        let (file_idx, used) = crate::ffmpeg_demux::c_strtol(a, 0);
        if file_idx != 0 {
            return Err(format!("Invalid input file index: {}.", file_idx));
        }
        let spec = a[used..].trim_start_matches(':');
        let spec = spec.strip_suffix('?').unwrap_or(spec);
        match crate::ffmpeg_demux::check_stream_specifier(ctx, 0, spec) {
            Ok(v) if v > 0 => selected = !neg,
            Ok(_) => {}
            Err(_) => return Err(format!("Invalid stream specifier: {}", spec)),
        }
    }
    if !selected {
        return Err("Output file does not contain any stream".to_string());
    }
    Ok(())
}

/// Apply `-map_metadata`/`-metadata` to the output context the way
/// `copy_meta()` + `of_add_metadata()` do for streams. Format-level metadata
/// has no field on the local `AVFormatContext`; that half lives in
/// `ffmpeg_mux_init::{copy_meta, of_add_metadata}` and is unit-tested there.
/// The WAV muxer does not write metadata, so this only seeds the model.
fn apply_output_metadata(
    out_ctx: &mut AVFormatContext,
    cmd: &ParsedCommand,
    in_ctx: &AVFormatContext,
) {
    use crate::ffmpeg_mux_init::{dict_to_metadata, metadata_to_dict, parse_meta_type};
    use rustmpeg_util::opt::AV_DICT_DONT_OVERWRITE;

    let streams_manual = cmd.outputs[0]
        .options
        .keys()
        .any(|k| k == "map_metadata" || k.starts_with("map_metadata:s"));

    // copy_meta(): stream metadata is copied from the input by default.
    if !streams_manual {
        for j in 0..out_ctx.streams.len() {
            if let Some(in_st) = in_ctx.streams.get(j) {
                let mut d = metadata_to_dict(&out_ctx.streams[j].metadata);
                let src = metadata_to_dict(&in_st.metadata);
                rustmpeg_util::av_dict_copy(&mut d, src.as_ref(), AV_DICT_DONT_OVERWRITE);
                out_ctx.streams[j].metadata = dict_to_metadata(&d);
            }
        }
    }

    // -map_metadata 0:s[:spec]
    for (k, v) in &cmd.outputs[0].options {
        if k != "map_metadata" && !k.starts_with("map_metadata:") {
            continue;
        }
        let spec = k["map_metadata".len()..].trim_start_matches(':');
        let parsed = parse_meta_type(spec).ok();
        if !parsed.as_ref().is_some_and(|p| p.type_ == 's') {
            continue;
        }
        let (file_idx, _used) = crate::ffmpeg_demux::c_strtol(v, 0);
        if file_idx != 0 {
            continue;
        }
        for j in 0..out_ctx.streams.len() {
            if crate::ffmpeg_demux::check_stream_specifier(
                out_ctx,
                j,
                parsed.as_ref().map(|p| p.stream_spec.as_str()).unwrap_or(""),
            )
            .unwrap_or(0)
                > 0
            {
                if let Some(in_st) = in_ctx.streams.get(j) {
                    let mut d = metadata_to_dict(&out_ctx.streams[j].metadata);
                    let src = metadata_to_dict(&in_st.metadata);
                    rustmpeg_util::av_dict_copy(&mut d, src.as_ref(), AV_DICT_DONT_OVERWRITE);
                    out_ctx.streams[j].metadata = dict_to_metadata(&d);
                }
            }
        }
    }

    // of_add_metadata(): -metadata[:spec] key=value
    for meta in &cmd.outputs[0].metadata {
        let Ok(pt) = parse_meta_type(&meta.spec) else {
            continue;
        };
        let Some((key, val)) = meta.raw.split_once('=') else {
            continue;
        };
        let val = if val.is_empty() { None } else { Some(val) };
        if pt.type_ == 's' {
            for j in 0..out_ctx.streams.len() {
                if crate::ffmpeg_demux::check_stream_specifier(out_ctx, j, &pt.stream_spec)
                    .unwrap_or(0)
                    > 0
                {
                    let mut d = metadata_to_dict(&out_ctx.streams[j].metadata);
                    rustmpeg_util::av_dict_set(&mut d, Some(key), val, 0);
                    out_ctx.streams[j].metadata = dict_to_metadata(&d);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codec_selection() {
        assert_eq!(codec_name_to_pcm("pcm_s16le").unwrap().0, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(codec_name_to_pcm("pcm_f32le").unwrap().2, 0x0003);
        assert!(codec_name_to_pcm("copy").is_none());
        assert_eq!(codec_name_for_id(AV_CODEC_ID_PCM_S16LE), "pcm_s16le");
    }

    #[test]
    fn sample_trim_cuts_partial_packets() {
        // 4 stereo s16 samples per packet, block_align 4.
        let mut pkt = AVPacket::new(&[0u8; 16]);
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 4;
        let trim = SampleTrim {
            start: 2,
            end: Some(3),
            block_align: 4,
        };
        assert!(trim.trim(&mut pkt));
        assert_eq!(pkt.pts, 2);
        assert_eq!(pkt.duration, 1);
        assert_eq!(pkt.size(), 4);

        // Packet entirely before the window is dropped.
        let trim2 = SampleTrim {
            start: 5,
            end: None,
            block_align: 4,
        };
        let mut pkt = AVPacket::new(&[0u8; 16]);
        pkt.pts = 0;
        pkt.duration = 4;
        assert!(!trim2.trim(&mut pkt));

        // Packet entirely after the window is past the end.
        let mut pkt = AVPacket::new(&[0u8; 16]);
        pkt.pts = 8;
        pkt.duration = 4;
        assert!(trim.past_end(&pkt));
    }
}
