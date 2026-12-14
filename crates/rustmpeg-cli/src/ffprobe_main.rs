//! `ffprobe` binary: stream/format probing for WAV (and extensible to
//! rawvideo via -f rawvideo with -pix_fmt/-s/-r options subset).
//! Output formats: default human (Input #0 banner like upstream),
//! `-show_entries`, `-of csv|json|default` subsets used by oracle tests.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_formats_wav::WavDemuxer;
use rustmpeg_util::*;

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(run(&argv));
}

struct ProbeOpts {
    url: String,
    show_entries: Option<String>,
    of: String,
    hide_banner: bool,
    frames: bool,
}

fn parse(args: &[String]) -> Result<ProbeOpts, String> {
    let mut o = ProbeOpts {
        url: String::new(),
        show_entries: None,
        of: "default".to_string(),
        hide_banner: false,
        frames: false,
    };
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].clone();
        i += 1;
        match a.as_str() {
            "-hide_banner" => o.hide_banner = true,
            "-show_entries" => {
                if i >= args.len() { return Err("Missing argument for option 'show_entries'".into()); }
                o.show_entries = Some(args[i].clone());
                i += 1;
            }
            "-of" => {
                if i >= args.len() { return Err("Missing argument for option 'of'".into()); }
                o.of = args[i].clone();
                i += 1;
            }
            "-show_frames" | "-count_frames" => o.frames = true,
            "-version" => {
                println!("ffprobe version {} Copyright (c) 2007-2026 the FFmpeg developers", rustmpeg_util::VERSION_FOR_PROBE);
                return Err("exit0".into());
            }
            s if s.starts_with('-') => {
                return Err(format!("Unrecognized option '{}'.", s.trim_start_matches('-')));
            }
            s => o.url = s.to_string(),
        }
    }
    if o.url.is_empty() {
        return Err("You have to specify one input file.\nusage: ffprobe [options] [input_file]".into());
    }
    Ok(o)
}

pub fn run(args: &[String]) -> i32 {
    let opts = match parse(args) {
        Ok(o) => o,
        Err(e) => {
            if e == "exit0" {
                return 0;
            }
            eprintln!("{}", e);
            return 1;
        }
    };
    let data = match std::fs::read(&opts.url) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("{}: {}", opts.url, match e.kind() {
                std::io::ErrorKind::NotFound => "No such file or directory",
                _ => "Input/output error",
            });
            return 1;
        }
    };
    let is_mkv = rustmpeg_formats_matroska::demux::MatroskaDemuxer::probe_bytes(&data) > 0;
    let is_wav = WavDemuxer::probe_bytes(&data) > 0;
    let is_mp4 = rustmpeg_formats_mp4::demux::MovDemuxer::probe_bytes(&data) > 0;
    if !is_wav && !is_mkv && !is_mp4 {
        eprintln!("{}: Invalid data found when processing input", opts.url);
        return 1;
    }
    let mut ctx = AVFormatContext::new(&opts.url);
    let mut npackets = 0i64;
    if is_mp4 {
        let mut demux = rustmpeg_formats_mp4::MovDemuxer::new();
        use rustmpeg_format_core::context::InputFormat as _;
        let mut io = MemoryIo::from_slice(&data);
        if let Err(c) = demux.read_header(&mut ctx, &mut io) {
            eprintln!("{}: {}", opts.url, av_err2str(c));
            return 1;
        }
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(_) => npackets += 1,
                Err(c) if c == AVERROR_EOF => break,
                Err(_) => break,
            }
        }
    } else if is_mkv {
        let mut demux = rustmpeg_formats_matroska::MatroskaDemuxer::new();
        use rustmpeg_format_core::context::InputFormat as _;
        let mut io = MemoryIo::from_slice(&data);
        if let Err(c) = demux.read_header(&mut ctx, &mut io) {
            eprintln!("{}: {}", opts.url, av_err2str(c));
            return 1;
        }
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(_) => npackets += 1,
                Err(c) if c == AVERROR_EOF => break,
                Err(_) => break,
            }
        }
    } else {
        let mut demux = WavDemuxer::new();
        let mut io = MemoryIo::from_slice(&data);
        if let Err(c) = demux.read_header(&mut ctx, &mut io) {
            eprintln!("{}: {}", opts.url, av_err2str(c));
            return 1;
        }
        ctx.deduce_timing();
        let mut total_samples = 0i64;
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => {
                    npackets += 1;
                    total_samples += p.duration;
                }
                Err(c) if c == AVERROR_EOF => break,
                Err(_) => break,
            }
        }
        if !ctx.streams.is_empty() && (ctx.streams[0].duration == AV_NOPTS_VALUE || ctx.streams[0].duration == 0) {
            ctx.streams[0].duration = total_samples;
        }
        ctx.deduce_timing();
    }

    if !opts.hide_banner {
        print_banner(&opts.url, &ctx);
    }
    let st = &ctx.streams[0];
    let par = &st.codecpar;
    if opts.of == "csv" {
        for (si, s) in ctx.streams.iter().enumerate() {
            let fields = csv_fields_for(s, &opts);
            if fields.is_empty() {
                println!("stream,{}", codec_name(s.codecpar.codec_id));
            } else {
                println!("stream,{}", fields);
            }
            let _ = si;
        }
        if opts.show_entries.as_deref().map(|s| s.contains("format")).unwrap_or(false) {
            println!("format,,{},{}", ctx.format_name, ctx.duration);
        }
        return 0;
    }
    if opts.of == "json" {
        println!("{{\"streams\":[{{\"codec_name\":\"{}\",\"sample_rate\":{},\"channels\":{},\"duration\":\"{}\",\"nb_frames\":\"{}\"}}],\"format\":{{\"filename\":\"{}\",\"format_name\":\"{}\",\"duration\":\"{}\",\"size\":\"{}\",\"bit_rate\":\"{}\"}}}}",
            codec_name(par.codec_id), par.sample_rate, par.ch_layout.nb_channels,
            fmt_duration(st), npackets, opts.url, ctx.format_name,
            fmt_duration_ctx(&ctx), data.len(), ctx.bit_rate.max(par.bit_rate));
        return 0;
    }
    // default text
    if let Some(entries) = &opts.show_entries {
        for e in entries.split(',') {
            let e = e.trim();
            if e == "stream" || e.starts_with("stream=") {
                for s in &ctx.streams {
                    print_stream_default(s, &ctx);
                }
            } else if e == "format" || e.starts_with("format=") {
                println!("[FORMAT]");
                println!("filename={}", opts.url);
                println!("format_name={}", ctx.format_name);
                println!("duration={}", fmt_duration_ctx(&ctx));
                println!("size={}", data.len());
                println!("bit_rate={}", ctx.bit_rate.max(par.bit_rate));
                println!("[/FORMAT]");
            }
        }
    } else {
        for s in &ctx.streams {
            print_stream_default(s, &ctx);
        }
    }
    0
}

fn print_banner(url: &str, ctx: &AVFormatContext) {
    eprintln!("Input #0, {}, from '{}':", ctx.format_name, url);
    eprintln!("  Duration: {}, bitrate: {} kb/s", fmt_duration_h(&ctx), duration_bitrate_kbps(ctx));
    for (i, st) in ctx.streams.iter().enumerate() {
        eprintln!(
            "  Stream #0:{}: {}: {}",
            i,
            media_name(st.codecpar.codec_type),
            stream_desc(st)
        );
    }
}

fn stream_desc(st: &rustmpeg_format_core::context::AVStream) -> String {
    let p = &st.codecpar;
    if p.codec_type == AVMEDIA_TYPE_AUDIO {
        format!(
            "{}{} ([1][0][0][0] / 0x{:04x}), {} Hz, {} channels, {}, {} kb/s",
            codec_name(p.codec_id),
            tag_suffix(p),
            p.codec_tag,
            p.sample_rate,
            p.ch_layout.nb_channels,
            sample_fmt_name(p.format),
            p.bit_rate / 1000
        )
    } else if p.codec_type == AVMEDIA_TYPE_VIDEO {
        format!(
            "{} ({}), {}x{}, {} fps",
            codec_name(p.codec_id),
            pix_fmt_short(p.format),
            p.width,
            p.height,
            st.avg_frame_rate.num
        )
    } else {
        codec_name(p.codec_id).to_string()
    }
}

fn tag_suffix(p: &rustmpeg_codec_core::codec_par::AVCodecParameters) -> &'static str {
    if p.codec_tag == 0x0001 && p.codec_id == AV_CODEC_ID_PCM_S16LE {
        " "
    } else {
        ""
    }
}

fn print_stream_default(st: &rustmpeg_format_core::context::AVStream, ctx: &AVFormatContext) {
    println!("[STREAM]");
    println!("index={}", st.index);
    println!("codec_name={}", codec_name(st.codecpar.codec_id));
    println!("codec_type={}", media_name(st.codecpar.codec_type));
    println!("sample_rate={}", st.codecpar.sample_rate);
    println!("channels={}", st.codecpar.ch_layout.nb_channels);
    println!("sample_fmt={}", sample_fmt_name(st.codecpar.format));
    println!("duration={}", fmt_duration_stream(st));
    println!("nb_frames={}", "N/A");
    let _ = ctx;
    println!("[/STREAM]");
}

fn media_name(t: i32) -> &'static str {
    match t {
        AVMEDIA_TYPE_VIDEO => "Video",
        AVMEDIA_TYPE_AUDIO => "Audio",
        AVMEDIA_TYPE_SUBTITLE => "Subtitle",
        AVMEDIA_TYPE_ATTACHMENT => "Attachment",
        _ => "Data",
    }
}

fn codec_name(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_PCM_S16LE => "pcm_s16le",
        AV_CODEC_ID_PCM_S16BE => "pcm_s16be",
        AV_CODEC_ID_PCM_S32LE => "pcm_s32le",
        AV_CODEC_ID_PCM_U8 => "pcm_u8",
        AV_CODEC_ID_PCM_S24LE => "pcm_s24le",
        AV_CODEC_ID_PCM_F32LE => "pcm_f32le",
        AV_CODEC_ID_RAWVIDEO => "rawvideo",
        AV_CODEC_ID_MP3 => "mp3",
        AV_CODEC_ID_AAC => "aac",
        AV_CODEC_ID_H264 => "h264",
        AV_CODEC_ID_NONE => "none",
        _ => "unknown",
    }
}

fn sample_fmt_name(fmt: i32) -> String {
    av_get_sample_fmt_name(fmt).unwrap_or("unknown").to_string()
}

fn pix_fmt_short(fmt: i32) -> String {
    av_pix_fmt_name(fmt).unwrap_or("unknown").to_string()
}

fn fmt_duration(st: &rustmpeg_format_core::context::AVStream) -> String {
    fmt_duration_stream(st)
}
fn fmt_duration_stream(st: &rustmpeg_format_core::context::AVStream) -> String {
    let d = st.duration_timebase();
    if d == AV_NOPTS_VALUE {
        "N/A".to_string()
    } else {
        format!("{:.6}", d as f64 / 1_000_000.0)
    }
}
fn fmt_duration_ctx(ctx: &AVFormatContext) -> String {
    if ctx.duration == AV_NOPTS_VALUE {
        "N/A".to_string()
    } else {
        format!("{:.6}", ctx.duration as f64 / 1_000_000.0)
    }
}
fn fmt_duration_h(ctx: &AVFormatContext) -> String {
    if ctx.duration == AV_NOPTS_VALUE {
        return "N/A".to_string();
    }
    let s = ctx.duration as f64 / 1_000_000.0;
    let hh = (s / 3600.0) as i64;
    let mm = ((s / 60.0) as i64) % 60;
    let ss = s % 60.0;
    format!("{:02}:{:02}:{:05.2}", hh, mm, ss)
}
fn duration_bitrate_kbps(ctx: &AVFormatContext) -> i64 {
    // upstream: format bit_rate (byte_rate*8 for wav) else derived
    if ctx.bit_rate > 0 {
        ctx.bit_rate / 1000
    } else if !ctx.streams.is_empty() {
        ctx.streams[0].codecpar.bit_rate / 1000
    } else {
        0
    }
}

fn csv_stream_fields(ctx: &AVFormatContext, opts: &ProbeOpts) -> String {
    let st = &ctx.streams[0];
    let p = &st.codecpar;
    let entries = opts.show_entries.as_deref().unwrap_or("");
    // emit in requested order (subset)
    let mut parts: Vec<String> = Vec::new();
    for key in entries.split(',') {
        let key = key.trim().trim_start_matches("stream=").trim_start_matches("stream:");
        match key {
            "codec_name" => parts.push(codec_name(p.codec_id).to_string()),
            "width" => { if p.codec_type == AVMEDIA_TYPE_VIDEO { parts.push(format!("{}", p.width)); } }
            "height" => { if p.codec_type == AVMEDIA_TYPE_VIDEO { parts.push(format!("{}", p.height)); } }
            "sample_rate" => { if p.codec_type == AVMEDIA_TYPE_AUDIO { parts.push(format!("{}", p.sample_rate)); } }
            "channels" => { if p.codec_type == AVMEDIA_TYPE_AUDIO { parts.push(format!("{}", p.ch_layout.nb_channels)); } }
            "codec_type" => parts.push(media_name(p.codec_type).to_lowercase()),
            _ => {}
        }
    }
    parts.join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_oracle_wav_csv() {
        let code = run(&[
            "-hide_banner".into(),
            "-show_entries".into(),
            "stream=codec_name,width,height,sample_rate,channels".into(),
            "-of".into(),
            "csv".into(),
            {
                let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .and_then(|p| p.parent())
                    .expect("workspace root");
                root.join("crates/rustmpeg-formats-wav/tests/stereo_oracle.wav")
                    .to_string_lossy()
                    .into_owned()
            },
        ]);
        assert_eq!(code, 0);
    }
}


fn csv_fields_for(st: &rustmpeg_format_core::context::AVStream, opts: &ProbeOpts) -> String {
    let p = &st.codecpar;
    let entries = opts.show_entries.as_deref().unwrap_or("");
    let mut parts: Vec<String> = Vec::new();
    for key in entries.split(',') {
        let key = key.trim().trim_start_matches("stream=").trim_start_matches("stream:");
        match key {
            "codec_name" => parts.push(codec_name(p.codec_id).to_string()),
            "width" => { if p.codec_type == AVMEDIA_TYPE_VIDEO { parts.push(format!("{}", p.width)); } }
            "height" => { if p.codec_type == AVMEDIA_TYPE_VIDEO { parts.push(format!("{}", p.height)); } }
            "sample_rate" => { if p.codec_type == AVMEDIA_TYPE_AUDIO { parts.push(format!("{}", p.sample_rate)); } }
            "channels" => { if p.codec_type == AVMEDIA_TYPE_AUDIO { parts.push(format!("{}", p.ch_layout.nb_channels)); } }
            "codec_type" => parts.push(media_name(p.codec_type).to_lowercase()),
            "sample_fmt" => parts.push(sample_fmt_name(p.format)),
            _ => {}
        }
    }
    parts.join(",")
}
