//! Video transcode pipeline (wave-7): rawvideo demux (-f rawvideo with
//! -pix_fmt/-s/-r input options, or format inference by extension for
//! .yuv/.ppm inputs) → decode → filter_complex/-vf chain → encode:
//! - PPM stills via image2 pipe format (`-f image2` + .ppm single frame,
//!   or `-f ppm` alias accepted like fftools format guessing by extension),
//! - rawvideo output (`-f rawvideo` / .yuv),
//! - PNG single-frame (`-f image2` + .png via png encoder).
//!
//! Stream selection mirrors ffmpeg_opt auto-selection subset: first video
//! stream of first input goes to first video output.

use crate::opts::ParsedCommand;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder};
use rustmpeg_codecs_video::RawvideoDecoder;
use rustmpeg_filter::graph::{FilterGraph, Link, MEDIA_VIDEO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_formats_raw::ppm::ppm_mux_packet;
use rustmpeg_formats_raw::RawvideoDemuxer;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{av_pix_fmt_from_name, AVRational, AVFrame};

fn parse_size(s: &str) -> Option<(i32, i32)> {
    let (w, h) = s.split_once('x')?;
    Some((w.parse().ok()?, h.parse().ok()?))
}

fn parse_fps(s: &str) -> AVRational {
    if let Some((n, d)) = s.split_once('/') {
        if let (Ok(n), Ok(d)) = (n.parse::<i32>(), d.parse::<i32>()) {
            return AVRational::new(n, d);
        }
    }
    if let Ok(v) = s.parse::<f64>() {
        if v > 0.0 {
            return AVRational::new((v * 1000.0) as i32, 1000);
        }
    }
    AVRational::new(25, 1)
}

fn input_video_params(cmd: &ParsedCommand) -> (i32, i32, i32, AVRational) {
    let inp = &cmd.inputs[0];
    let pix = inp
        .options
        .get("pix_fmt")
        .and_then(|s| av_pix_fmt_from_name(s))
        .unwrap_or(AV_PIX_FMT_YUV420P);
    let (w, h) = inp
        .options
        .get("s")
        .and_then(|s| parse_size(s))
        .unwrap_or((0, 0));
    let fps_str = inp.options.get("r").cloned().unwrap_or_else(|| "25".to_string());
    let fps = parse_fps(&fps_str);
    (pix, w, h, fps)
}

pub fn is_video_job(cmd: &ParsedCommand) -> bool {
    // video when input format is rawvideo/image2 or output asks video codec/pix_fmt/filter
    let inp = &cmd.inputs[0];
    let out = &cmd.outputs[0];
    let in_fmt = inp.format.as_deref().unwrap_or("");
    let out_fmt = out.format.as_deref().unwrap_or("");
    let in_is_video_fmt = matches!(in_fmt, "rawvideo" | "image2" | "image2pipe" | "ppm");
    let out_is_video_fmt = matches!(out_fmt, "rawvideo" | "image2" | "image2pipe" | "ppm" | "png");
    let out_codec_video = out
        .codecs
        .values()
        .any(|c| matches!(c.as_str(), "rawvideo" | "png" | "ppm"));
    let has_vf = !out.filters.is_empty() || out.filter_complex.is_some();
    if in_is_video_fmt || out_is_video_fmt || out_codec_video {
        return true;
    }
    if has_vf {
        // -vf implies video job unless input is wav-probeable audio
        return false;
    }
    // extension heuristics: .yuv input or .ppm/.png output
    let in_url = inp.url.to_lowercase();
    let out_url = out.url.to_lowercase();
    if in_url.ends_with(".yuv") || out_url.ends_with(".ppm") || out_url.ends_with(".png") {
        return true;
    }
    false
}

pub fn run_video_transcode(cmd: &ParsedCommand) -> Result<i32, String> {
    let input = &cmd.inputs[0];
    let output = &cmd.outputs[0];
    let out_path = std::path::Path::new(&output.url);
    if out_path.exists() && !cmd.overwrite {
        return Err(format!(
            "{}: File exists, aborting.\nTo overwrite, use '-y' option.",
            output.url
        ));
    }
    let data = std::fs::read(&input.url)
        .map_err(|e| format!("{}: {}", input.url, crate::transcode::io_error_string_pub(&e)))?;
    let (pix_fmt, w, h, fps) = input_video_params(cmd);
    if w <= 0 || h <= 0 {
        return Err(format!("{}: Invalid data found when processing input", input.url));
    }
    let max_frames: Option<i64> = output
        .options
        .get("frames:v")
        .or_else(|| output.options.get("frames"))
        .and_then(|s| s.parse().ok());

    let mut demux = RawvideoDemuxer::new(pix_fmt, w, h, fps);
    let mut in_ctx = AVFormatContext::new(&input.url);
    let mut io = MemoryIo::from_slice(&data);
    demux
        .read_header(&mut in_ctx, &mut io)
        .map_err(|c| format!("{}: {}", input.url, rustmpeg_util::av_err2str(c)))?;

    // decode first frame(s) through rawvideo decoder
    let mut dec = RawvideoDecoder::new();
    dec.open(&in_ctx.streams[0].codecpar).unwrap();

    // build filter graph: -vf chain or -filter_complex (single-chain subset)
    let chain_spec: Option<String> = if let Some(fc) = &output.filter_complex {
        Some(fc.clone())
    } else if !output.filters.is_empty() {
        Some(output.filters.join(","))
    } else {
        None
    };
    let out_pix_name = output.pix_fmt.clone();
    let out_pix: Option<i32> = out_pix_name.as_deref().and_then(av_pix_fmt_from_name);

    let mut frames_out: Vec<AVFrame> = Vec::new();
    let mut n = 0i64;
    loop {
        if let Some(mf) = max_frames {
            if n >= mf {
                break;
            }
        }
        let pkt = match demux.read_packet(&mut in_ctx, &mut io) {
            Ok(p) => p,
            Err(c) if c == rustmpeg_util::AVERROR_EOF => break,
            Err(c) => return Err(format!("Error reading packet: {}", rustmpeg_util::av_err2str(c))),
        };
        dec.send_packet(Some(&pkt)).map_err(|c| rustmpeg_util::av_err2str(c))?;
        let mut frame = dec.receive_frame().map_err(|c| rustmpeg_util::av_err2str(c))?;
        // filter chain
        if let Some(spec) = &chain_spec {
            let mut seed = Link::new(MEDIA_VIDEO);
            seed.format = frame.format;
            seed.w = frame.width;
            seed.h = frame.height;
            seed.time_base = frame.time_base;
            let mut graph = rustmpeg_filter::parse_chain(spec, seed)
                .map_err(|_| format!("Error initializing complex filters"))?;
            // seed first link dims already in nodes via config; run
            frame = graph.push_frame(frame).map_err(|c| rustmpeg_util::av_err2str(c))?;
        }
        if let Some(dst_fmt) = out_pix {
            if frame.format != dst_fmt {
                frame = rustmpeg_swscale::convert_frame(&frame, dst_fmt)
                    .map_err(|_| "Error converting frame".to_string())?;
            }
        }
        frames_out.push(frame);
        n += 1;
    }
    if frames_out.is_empty() {
        return Err(format!("{}: Invalid data found when processing input", input.url));
    }

    // output routing
    let out_fmt_name = output.format.clone().unwrap_or_default();
    let out_url_l = output.url.to_lowercase();
    let is_ppm = out_fmt_name == "ppm" || out_url_l.ends_with(".ppm");
    let is_png = out_url_l.ends_with(".png");
    let mut bytes: Vec<u8> = Vec::new();
    if is_ppm {
        // PPM requires rgb24
        let f0 = &frames_out[0];
        let rgb = if f0.format == AV_PIX_FMT_RGB24 {
            f0.clone_ref()
        } else {
            rustmpeg_swscale::convert_frame(f0, AV_PIX_FMT_RGB24)
                .map_err(|_| "Error converting to rgb24".to_string())?
        };
        bytes = ppm_mux_packet(&rgb);
    } else if is_png {
        let f0 = &frames_out[0];
        bytes = rustmpeg_codecs_image::encode_png(f0).map_err(|c| rustmpeg_util::av_err2str(c))?;
    } else {
        // rawvideo: pack planes tight per frame via RawvideoEncoder logic inline
        use rustmpeg_codecs_video::RawvideoEncoder;
        let mut enc_par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
        enc_par.width = frames_out[0].width;
        enc_par.height = frames_out[0].height;
        enc_par.format = frames_out[0].format;
        let mut enc = RawvideoEncoder::new();
        use rustmpeg_codec_core::traits::Encoder as _;
        enc.open(&enc_par).unwrap();
        for f in &frames_out {
            enc.send_frame(Some(f)).map_err(|c| rustmpeg_util::av_err2str(c))?;
            loop {
                match enc.receive_packet() {
                    Ok(p) => bytes.extend_from_slice(p.data()),
                    Err(e) if e == rustmpeg_util::AVERROR_EOF => break,
                    Err(e) if e == rustmpeg_codec_core::traits::AVERROR_EAGAIN => break,
                    Err(e) => return Err(rustmpeg_util::av_err2str(e)),
                }
            }
        }
    }
    std::fs::write(&output.url, &bytes)
        .map_err(|e| format!("{}: {}", output.url, crate::transcode::io_error_string_pub(&e)))?;
    Ok(0)
}

/// Link construction helper for graph seed (kept for tests).
pub fn seed_link(frame: &AVFrame) -> Link {
    let mut l = Link::new(MEDIA_VIDEO);
    l.format = frame.format;
    l.w = frame.width;
    l.h = frame.height;
    l.time_base = frame.time_base;
    l
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_and_fps_parse() {
        assert_eq!(parse_size("64x48"), Some((64, 48)));
        assert_eq!(parse_fps("30000/1001"), AVRational::new(30000, 1001));
        assert_eq!(parse_fps("10"), AVRational::new(10000, 1000));
    }
}
