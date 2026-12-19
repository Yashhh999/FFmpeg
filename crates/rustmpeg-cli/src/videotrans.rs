//! Video transcode pipeline (wave-7): rawvideo demux (-f rawvideo with
//! -pix_fmt/-s/-r input options, or format inference by extension for
//! .yuv/.ppm inputs) → decode → filter_complex/-vf chain → encode:
//! - PPM stills via image2 pipe format (`-f image2` + .ppm single frame,
//!   or `-f ppm` alias accepted like fftools format guessing by extension),
//! - rawvideo output (`-f rawvideo` / .yuv),
//! - PNG single-frame (`-f image2` + .png via png encoder).
//!
//! The filtergraph and encoder stages are driven by the fftools ports in
//! [`crate::ffmpeg_filter`] (`configure_filtergraph`, `send_frame`,
//! `fg_output_frame`, `video_sync_process`) and [`crate::ffmpeg_enc`]
//! (`enc_open`, `frame_encode`, `flush_encoder`), mirroring
//! fftools/ffmpeg_filter.c and fftools/ffmpeg_enc.c.
//!
//! Stream selection mirrors ffmpeg_opt auto-selection subset: first video
//! stream of first input goes to first video output.

use crate::ffmpeg_enc::{self, KeyframeForceCtx};
use crate::ffmpeg_filter::{self, FilterGraphThread, FilterStep};
use crate::opts::ParsedCommand;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::RawvideoDecoder;
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::RawvideoDemuxer;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVRational, av_pix_fmt_from_name};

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
    let fps_str = inp
        .options
        .get("r")
        .cloned()
        .unwrap_or_else(|| "25".to_string());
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
    let out_is_video_fmt = matches!(
        out_fmt,
        "rawvideo" | "image2" | "image2pipe" | "ppm" | "png"
    );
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

/// Encoder pixel formats, in upstream `AVCodec::pix_fmts` order.
pub(crate) fn encoder_pix_fmts(codec_id: i32) -> Vec<i32> {
    match codec_id {
        AV_CODEC_ID_PNG => vec![
            AV_PIX_FMT_RGB24,
            AV_PIX_FMT_RGBA,
            AV_PIX_FMT_RGB48BE,
            AV_PIX_FMT_RGBA64BE,
            AV_PIX_FMT_PAL8,
            AV_PIX_FMT_GRAY8,
            AV_PIX_FMT_GRAY16BE,
        ],
        AV_CODEC_ID_PPM => vec![AV_PIX_FMT_RGB24],
        _ => Vec::new(),
    }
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
    let data = std::fs::read(&input.url).map_err(|e| {
        format!(
            "{}: {}",
            input.url,
            crate::transcode::io_error_string_pub(&e)
        )
    })?;
    let (pix_fmt, w, h, fps) = input_video_params(cmd);
    if w <= 0 || h <= 0 {
        return Err(format!(
            "{}: Invalid data found when processing input",
            input.url
        ));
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

    // decode through rawvideo decoder
    let mut dec = RawvideoDecoder::new();
    dec.open(&in_ctx.streams[0].codecpar)
        .map_err(|c| rustmpeg_util::av_err2str(c))?;

    // ---------------- output configuration (ffmpeg_enc / ffmpeg_filter) ---
    let out_fmt_name = output.format.clone().unwrap_or_default();
    let out_url_l = output.url.to_lowercase();
    let is_ppm = out_fmt_name == "ppm" || out_url_l.ends_with(".ppm");
    let is_png = out_url_l.ends_with(".png");
    let codec_id = if is_png {
        AV_CODEC_ID_PNG
    } else if is_ppm {
        AV_CODEC_ID_PPM
    } else {
        AV_CODEC_ID_RAWVIDEO
    };

    let mut enc =
        ffmpeg_enc::Encoder::alloc(codec_id, "enc").map_err(|c| rustmpeg_util::av_err2str(c))?;
    let mut kf = KeyframeForceCtx::default();

    // -vf chain or -filter_complex (single-chain subset), like fg_create_simple
    let chain_spec: String = if let Some(fc) = &output.filter_complex {
        fc.clone()
    } else {
        output.filters.join(",")
    };
    let mut fg = ffmpeg_filter::fg_create_simple(&chain_spec, MEDIA_VIDEO, MEDIA_VIDEO)
        .map_err(|c| rustmpeg_util::av_err2str(c))?;
    {
        let par = &in_ctx.streams[0].codecpar;
        let ifp = &mut fg.inputs[0];
        ifp.opts.name = "in".to_string();
        ifp.format = par.format;
        ifp.width = par.width;
        ifp.height = par.height;
        ifp.sample_aspect_ratio = par.sample_aspect_ratio;
        ifp.time_base = in_ctx.streams[0].time_base;
        ifp.type_ = MEDIA_VIDEO;
        ifp.type_src = MEDIA_VIDEO;
    }
    {
        let ofp = &mut fg.outputs[0];
        ofp.output_name = "out".to_string();
        ofp.type_ = MEDIA_VIDEO;
        ofp.enc_timebase = AVRational::new(0, 1);
        ofp.flags |= ffmpeg_filter::OFILTER_FLAG_AUTOSCALE;
        // -pix_fmt on the output forces ofp->format, else the encoder's
        // pix_fmts list is negotiated by the graph (choose_pix_fmts).
        if let Some(pf) = &output.pix_fmt {
            ofp.format = av_pix_fmt_from_name(pf)
                .ok_or_else(|| format!("Unknown pixel format requested: {}", pf))?;
        } else {
            ofp.pix_fmts = encoder_pix_fmts(codec_id);
        }
        // -s on the output maps to ofp->width/height (scale auto-insert).
        if let Some((ow, oh)) = output.options.get("s").and_then(|s| parse_size(s)) {
            ofp.width = ow;
            ofp.height = oh;
        }
        // VSYNC_AUTO resolution lives in ffmpeg_opt.c (not ported); the
        // previous CLI behaviour is equivalent to PASSTHROUGH.
        ofp.fps.vsync_method = ffmpeg_filter::VSYNC_PASSTHROUGH;
    }

    let mut fgt = FilterGraphThread::new(&fg);
    let stream_tb = in_ctx.streams[0].time_base;
    let mut n_in = 0i64;
    let mut got_any = false;

    // Pull frames out of the filtergraph through fg_output_frame and into
    // the encoder, mirroring the read_frames -> sch_filter_send path.
    macro_rules! drain_and_encode {
        () => {{
            loop {
                match ffmpeg_filter::receive_frame(&mut fgt) {
                    Ok(frame) => {
                        if !enc.opened {
                            enc.enc_open(Some(&frame))
                                .map_err(|c| rustmpeg_util::av_err2str(c))?;
                        }
                        let mut frame = frame;
                        match enc.frame_encode(Some(&mut frame), &mut kf, None) {
                            Ok(()) => {}
                            Err(e) if e == rustmpeg_util::AVERROR_EOF => break,
                            Err(e) => return Err(rustmpeg_util::av_err2str(e)),
                        }
                        got_any = true;
                    }
                    Err(e) if e == rustmpeg_util::AVERROR_EOF => break,
                    Err(e) => return Err(rustmpeg_util::av_err2str(e)),
                }
            }
        }};
    }

    loop {
        if let Some(mf) = max_frames {
            if n_in >= mf {
                break;
            }
        }
        let pkt = match demux.read_packet(&mut in_ctx, &mut io) {
            Ok(p) => p,
            Err(c) if c == rustmpeg_util::AVERROR_EOF => break,
            Err(c) => {
                return Err(format!(
                    "Error reading packet: {}",
                    rustmpeg_util::av_err2str(c)
                ));
            }
        };
        dec.send_packet(Some(&pkt))
            .map_err(|c| rustmpeg_util::av_err2str(c))?;
        let mut frame = dec
            .receive_frame()
            .map_err(|c| rustmpeg_util::av_err2str(c))?;
        // 9.1 uses frame->duration; the local decoder fills the legacy
        // pkt_duration name for the same value.
        frame.duration = frame.pkt_duration;
        if frame.time_base.num == 0 || frame.time_base.den == 0 {
            frame.time_base = stream_tb;
        }
        match fgt.filter_thread(&mut fg, Some(frame)) {
            Ok(FilterStep::Frame) | Ok(FilterStep::Eof) => {}
            Ok(FilterStep::Done) => break,
            Err(e) => return Err(rustmpeg_util::av_err2str(e)),
        }
        drain_and_encode!();
        n_in += 1;
    }

    // EOF through the filtergraph, then flush the encoder
    match fgt.filter_thread(&mut fg, None) {
        Ok(FilterStep::Frame) | Ok(FilterStep::Eof) | Ok(FilterStep::Done) => {}
        Err(e) => return Err(rustmpeg_util::av_err2str(e)),
    }
    drain_and_encode!();
    if !enc.opened {
        return Err(format!(
            "{}: Invalid data found when processing input",
            input.url
        ));
    }
    enc.flush_encoder()
        .map_err(|c| rustmpeg_util::av_err2str(c))?;
    if !got_any {
        return Err(format!(
            "{}: Invalid data found when processing input",
            input.url
        ));
    }

    // mux: rawvideo concatenates packets; image outputs write the first
    // frame (single-image behavior kept from the previous CLI).
    let mut bytes: Vec<u8> = Vec::new();
    if is_png || is_ppm {
        if let Some(p) = enc.packets.first() {
            bytes.extend_from_slice(p.data());
        }
    } else {
        for p in &enc.packets {
            bytes.extend_from_slice(p.data());
        }
    }
    std::fs::write(&output.url, &bytes).map_err(|e| {
        format!(
            "{}: {}",
            output.url,
            crate::transcode::io_error_string_pub(&e)
        )
    })?;
    Ok(0)
}

/// Link construction helper for graph seed (kept for tests).
pub fn seed_link(frame: &rustmpeg_util::AVFrame) -> Link {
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

    #[test]
    fn encoder_pix_fmts_upstream_order() {
        let png = encoder_pix_fmts(AV_CODEC_ID_PNG);
        assert_eq!(png[0], AV_PIX_FMT_RGB24);
        assert_eq!(encoder_pix_fmts(AV_CODEC_ID_RAWVIDEO), Vec::<i32>::new());
    }

    #[test]
    fn seed_link_carries_frame_params() {
        let mut f = rustmpeg_util::AVFrame::new();
        f.width = 8;
        f.height = 6;
        f.format = AV_PIX_FMT_YUV420P;
        f.time_base = AVRational::new(1, 5);
        let l = seed_link(&f);
        assert_eq!((l.w, l.h, l.format), (8, 6, AV_PIX_FMT_YUV420P));
        assert_eq!(l.time_base, AVRational::new(1, 5));
        assert_eq!(l.media_type, MEDIA_VIDEO);
    }
}
