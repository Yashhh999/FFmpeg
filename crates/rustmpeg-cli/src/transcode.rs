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

fn codec_name_to_pcm(name: &str) -> Option<(i32, i32, u32)> {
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

    // overwrite guard (upstream prompt semantics: -y overrides, -n errors, default prompts)
    let out_path = std::path::Path::new(&output.url);
    if out_path.exists() && !cmd.overwrite {
        if cmd.never_overwrite {
            return Err(format!(
                "{}: File exists, aborting.\nTo overwrite, use '-y' option.",
                output.url
            ));
        }
        // non-interactive: treat as abort like upstream without tty yes
        return Err(format!(
            "{}: File exists, aborting.\nTo overwrite, use '-y' option.",
            output.url
        ));
    }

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
    let mut demux = WavDemuxer::new();
    let mut in_ctx = AVFormatContext::new(&input.url);
    let mut io = MemoryIo::from_slice(&data);
    demux
        .read_header(&mut in_ctx, &mut io)
        .map_err(|c| format!("{}: {}", input.url, av_err2str(c)))?;
    if in_ctx.streams.is_empty() {
        return Err(format!("{}: Invalid data found when processing input", input.url));
    }
    let in_par = in_ctx.streams[0].codecpar.clone();
    let in_fmt = in_par.format;
    let in_rate = in_par.sample_rate;
    let in_ch = in_par.ch_layout.nb_channels.max(1);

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

    // mux header into memory buffer (linear model; sizes patched below)
    let mut out_io = MemoryIo::new_writable();
    let mut mux = WavMuxer::new();
    mux.write_header(&mut out_ctx, &mut out_io)
        .map_err(|c| format!("Error opening output file {}: {}", output.url, av_err2str(c)))?;
    let data_pos = data_pos_of(&out_io);

    let mut frames_written: i64 = 0;
    loop {
        let pkt = match demux.read_packet(&mut in_ctx, &mut io) {
            Ok(p) => p,
            Err(c) if c == AVERROR_EOF => break,
            Err(c) => return Err(format!("Error reading packet: {}", av_err2str(c))),
        };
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
        mux.write_packet(&mut out_ctx, &mut out_io, &out_pkt)
            .map_err(|c| av_err2str(c))?;
        frames_written += out_pkt.duration.max(0);
    }
    mux.write_trailer(&mut out_ctx, &mut out_io).map_err(|c| av_err2str(c))?;
    let mut bytes = out_io.into_bytes();
    patch_header_sizes(&mut bytes, data_pos);
    // fmt chunk size field fix: our muxer wrote payload then size; canonical
    // layout needs size BEFORE payload - rebuild that region:
    bytes = fix_fmt_chunk(&bytes);
    std::fs::write(&output.url, &bytes)
        .map_err(|e| format!("{}: {}", output.url, io_error_string(&e)))?;

    // progress line (upstream-shaped, to stderr like fftools status)
    let secs = if out_rate > 0 {
        frames_written as f64 / out_rate as f64
    } else {
        0.0
    };
    let size_kib = bytes.len() as f64 / 1024.0;
    let bitrate = if secs > 0.0 {
        (bytes.len() as f64 * 8.0 / secs / 1000.0) as i64
    } else {
        0
    };
    eprintln!(
        "frame=    1 fps=0.0 q=-0.0 Lsize={:>7}kB time={:02}:{:02}:{:05.2} bitrate={:>7}.{}kbits/s speed=   0x",
        size_kib,
        (secs / 3600.0) as i64,
        ((secs / 60.0) as i64) % 60,
        secs % 60.0,
        bitrate / 10,
        bitrate % 10
    );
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
}
