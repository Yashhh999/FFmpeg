//! `ffprobe` binary: stream/format probing for WAV/MKV/MP4/FLAC.
//! Supports `-show_format`, `-show_streams`, `-show_packets` and
//! `-show_entries` in the `default`, `csv`, `json` and `xml` output
//! formats, with field names/values following system ffprobe 9.1 as
//! closely as the underlying demuxers allow. Formatting lives in
//! `ffprobe_fmt` (see that module for the field-order/omission rules and
//! the container-specific approximations that remain).
//!
//! There is no FLAC demuxer crate in this workspace, so the minimal
//! native-FLAC header/frame scan needed for probing lives here.

mod ffprobe_fmt;

use ffprobe_fmt::{Entries, OutFormat, PacketInfo, ProbeExtras, Section};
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
    count_frames: bool,
    count_packets: bool,
    show_format: bool,
    show_streams: bool,
    show_packets: bool,
    /// Any `-show_*` option was seen (including ones we do not render,
    /// such as `-show_chapters`, so the no-show fallback stays off).
    any_show: bool,
    /// Forced input format (`-f`), upstream ffprobe input option.
    input_format: Option<String>,
    /// Raw-demuxer tuning options seen before the input (`-code_size`,
    /// `-sample_rate`/`-ar`).
    code_size: Option<String>,
    sample_rate_opt: Option<String>,
}

fn parse(args: &[String]) -> Result<ProbeOpts, String> {
    let mut o = ProbeOpts {
        url: String::new(),
        show_entries: None,
        of: "default".to_string(),
        hide_banner: false,
        frames: false,
        count_frames: false,
        count_packets: false,
        show_format: false,
        show_streams: false,
        show_packets: false,
        any_show: false,
        input_format: None,
        code_size: None,
        sample_rate_opt: None,
    };
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].clone();
        i += 1;
        let take_next = |o_name: &str, args: &[String], i: &mut usize| -> Result<String, String> {
            if *i >= args.len() {
                return Err(format!("Missing argument for option '{o_name}'"));
            }
            let v = args[*i].clone();
            *i += 1;
            Ok(v)
        };
        match a.as_str() {
            "-hide_banner" => o.hide_banner = true,
            "-show_entries" => {
                o.any_show = true;
                o.show_entries = Some(take_next("show_entries", args, &mut i)?);
            }
            "-show_format" => {
                o.any_show = true;
                o.show_format = true;
            }
            "-show_streams" => {
                o.any_show = true;
                o.show_streams = true;
            }
            "-show_packets" => {
                o.any_show = true;
                o.show_packets = true;
            }
            "-show_frames" => {
                o.any_show = true;
                o.frames = true;
            }
            "-count_frames" => {
                o.any_show = true;
                o.count_frames = true;
            }
            "-count_packets" => {
                o.any_show = true;
                o.count_packets = true;
            }
            "-show_chapters" | "-show_programs" | "-show_stream_groups" => {
                o.any_show = true;
            }
            "-of" | "-print_format" => {
                o.of = take_next("of", args, &mut i)?;
            }
            "-f" => {
                o.input_format = Some(take_next("f", args, &mut i)?);
            }
            "-code_size" => {
                o.code_size = Some(take_next("code_size", args, &mut i)?);
            }
            "-sample_rate" | "-ar" => {
                o.sample_rate_opt = Some(take_next("sample_rate", args, &mut i)?);
            }
            "-loglevel" | "-v" | "-probesize" | "-analyzeduration" | "-max_duration"
            | "-readrate" | "-select_streams" | "-user_agent" | "-seek_timestamp"
            | "-threads" => {
                // Accepted for upstream compatibility. Demuxing here always
                // scans the whole in-memory input, so probe-size and
                // stream-selection options do not change the outcome; this
                // is a known gap for `-select_streams`.
                let _ = take_next(a.trim_start_matches('-'), args, &mut i)?;
            }
            "-i" => {
                // upstream ffprobe: -i pushes a new input; next positional is the URL
            }
            "-version" => {
                println!("ffprobe version {} Copyright (c) 2007-2026 the FFmpeg developers", rustmpeg_util::VERSION_FOR_PROBE);
                return Err("exit0".into());
            }
            "-h" | "-help" | "--help" => {
                println!("Simple media prober: ffprobe [options] input_file");
                println!("Options include -show_format, -show_streams, -show_packets,");
                println!("-show_entries SEP, -of FORMAT (default|csv|json|xml), -hide_banner.");
                return Err("exit0".into());
            }
            s if s.starts_with("-of=") => {
                o.of = s.trim_start_matches("-of=").to_string();
            }
            s if s.starts_with("-print_format=") => {
                o.of = s.trim_start_matches("-print_format=").to_string();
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
    let mkv_score = rustmpeg_formats_matroska::demux::MatroskaDemuxer::probe_bytes(&data);
    let wav_score = WavDemuxer::probe_bytes(&data);
    let mp4_score = rustmpeg_formats_mp4::demux::MovDemuxer::probe_bytes(&data);
    let flac_hdr = parse_flac_header(&data);
    let is_wav = wav_score > 0;
    let is_mkv = mkv_score > 0;
    let is_mp4 = mp4_score > 0;
    let is_flac = flac_hdr.is_some();
    let is_ac3 = rustmpeg_formats_ac3::Ac3Demuxer::probe_bytes(&data) > 0;
    let is_mp3 = rustmpeg_formats_mp3::probe_bytes(&data) > 0;
    let is_tta = rustmpeg_formats_tta::probe_bytes(&data) > 0;
    let is_wv = rustmpeg_formats_wavpack::probe_bytes(&data) > 0;
    let is_g726 = matches!(opts.input_format.as_deref(), Some("g726" | "g726le"));
    let is_g722 = opts.input_format.as_deref() == Some("g722");
    let is_shn = rustmpeg_formats_raw::shorten::probe_bytes(&data) > 0;
    let is_avi = rustmpeg_formats_avi::AviDemuxer::probe_bytes(&data) > 0;
    // Forced raw format (-f g726) overrides content probing entirely.
    let raw_forced = is_g726 || is_g722;
    let (is_wav, is_mkv, is_mp4, is_flac, is_ac3, is_mp3, is_tta) = if raw_forced {
        (false, false, false, false, false, false, false)
    } else {
        (is_wav, is_mkv, is_mp4, is_flac, is_ac3, is_mp3, is_tta)
    };
    let is_wv = is_wv && !raw_forced;
    let is_shn = is_shn && !raw_forced;
    let is_avi = is_avi && !raw_forced && !is_wv;
    // wvpk magic is exact (score 100): never let the loose mp3 probe win.
    let is_mp3 = is_mp3 && !is_wv;
    let g726_le = opts.input_format.as_deref() == Some("g726le");
    let g726_code_size: i32 = opts.code_size.as_deref().and_then(|v| v.parse().ok()).unwrap_or(4);
    let g726_sample_rate: i32 = opts.sample_rate_opt.as_deref().and_then(|v| v.parse().ok()).unwrap_or(8000);
    if !is_wav && !is_mkv && !is_mp4 && !is_flac && !is_ac3 && !is_mp3 && !is_tta && !is_g726 && !is_wv && !is_g722 && !is_shn && !is_avi {
        eprintln!("{}: Invalid data found when processing input", opts.url);
        return 1;
    }
    let probe_score = if is_mp4 {
        mp4_score
    } else if is_mkv {
        mkv_score
    } else if is_wav {
        wav_score
    } else if is_ac3 {
        rustmpeg_formats_ac3::Ac3Demuxer::probe_bytes(&data)
    } else if is_mp3 {
        rustmpeg_formats_mp3::probe_bytes(&data)
    } else if is_tta {
        rustmpeg_formats_tta::probe_bytes(&data)
    } else if is_wv {
        rustmpeg_formats_wavpack::probe_bytes(&data)
    } else if is_shn {
        rustmpeg_formats_raw::shorten::probe_bytes(&data)
    } else if is_avi {
        rustmpeg_formats_avi::AviDemuxer::probe_bytes(&data)
    } else if is_g726 || is_g722 {
        0 // forced raw demuxer: upstream reports probe_score 0
    } else {
        100
    };

    let mut ctx = AVFormatContext::new(&opts.url);
    let mut packets: Vec<PacketInfo> = Vec::new();
    // Tag extraction straight from the container bytes (the demuxers do
    // not surface metadata).
    let mkv_info = if is_mkv {
        ffprobe_fmt::mkv_probe_data(&data)
    } else {
        ffprobe_fmt::MkvProbeData::default()
    };
    let format_tags = if is_wav {
        ffprobe_fmt::wav_format_tags(&data)
    } else if is_mp4 {
        ffprobe_fmt::mp4_format_tags(&data)
    } else if is_flac {
        ffprobe_fmt::flac_format_tags(&data)
    } else if is_mp3 {
        ffprobe_fmt::mp3_format_tags(&data)
    } else if is_tta {
        ffprobe_fmt::tta_format_tags(&data)
    } else if is_wv {
        ffprobe_fmt::tta_format_tags(&data)
    } else if is_avi {
        ffprobe_fmt::avi_format_tags(&data)
    } else if is_mkv {
        mkv_info.format_tags.clone()
    } else {
        Vec::new()
    };

    if is_mp4 {
        let mut demux = rustmpeg_formats_mp4::MovDemuxer::new();
        let mut io = MemoryIo::from_slice(&data);
        if let Err(c) = demux.read_header(&mut ctx, &mut io) {
            eprintln!("{}: {}", opts.url, av_err2str(c));
            return 1;
        }
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(PacketInfo::from_packet(&p)),
                Err(c) if c == AVERROR_EOF => break,
                Err(_) => break,
            }
        }
        assign_mp4_avcc(&mut ctx, &data);
        assign_mp4_video_dims(&mut ctx, &data);
        apply_mp4_edit_lists(&mut ctx, &mut packets, &data);
    } else if is_mkv {
        let mut demux = rustmpeg_formats_matroska::MatroskaDemuxer::new();
        let mut io = MemoryIo::from_slice(&data);
        if let Err(c) = demux.read_header(&mut ctx, &mut io) {
            eprintln!("{}: {}", opts.url, av_err2str(c));
            return 1;
        }
        // The MKV demuxer drops CodecPrivate; recover it (AVCC/ASC) so
        // profile/level/mime/extradata_size match upstream, and recover
        // packet positions (the demuxer leaves pos = -1) by locating
        // each payload in file order.
        for (si, st) in ctx.streams.iter_mut().enumerate() {
            if let Some(cr) = mkv_info.color_ranges.get(si) {
                if *cr == 1 || *cr == 2 {
                    st.codecpar.color_range = *cr as i32;
                }
            }
            let priv_bytes = mkv_info.codec_privates.get(si);
            if st.codecpar.codec_id == AV_CODEC_ID_RAWVIDEO {
                // Upstream reports the ColourSpace fourcc (or the
                // BITMAPINFOHEADER compression field) as codec_tag.
                let fcc = mkv_info
                    .color_spaces
                    .get(si)
                    .copied()
                    .flatten()
                    .filter(|f| f.iter().any(|&b| b != 0))
                    .or_else(|| {
                        priv_bytes
                            .filter(|p| p.len() >= 20)
                            .map(|p| <[u8; 4]>::try_from(&p[16..20]).expect("4 bytes"))
                            .filter(|f| f.iter().all(|&b| (0x20..=0x7e).contains(&b)))
                    });
                if let Some(fcc) = fcc {
                    if st.codecpar.codec_tag == 0 {
                        st.codecpar.codec_tag = u32::from_le_bytes(fcc);
                    }
                }
                continue;
            }
            if st.codecpar.extradata.is_empty() {
                if let Some(priv_bytes) = priv_bytes {
                    if !priv_bytes.is_empty() {
                        st.codecpar.extradata = priv_bytes.clone();
                    }
                }
            }
        }
        let mut search_from = 0usize;
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(mut p) => {
                    let payload = p.data().to_vec();
                    if !payload.is_empty() && search_from < data.len() {
                        let limit = (search_from + 8_388_608).min(data.len());
                        if let Some(rel) = data[search_from..limit]
                            .windows(payload.len())
                            .position(|w| w == payload.as_slice())
                        {
                            // Upstream pos points at the Block data
                            // start (track/ts/flags header, 4 bytes
                            // before an unlaced frame payload).
                            p.pos = (search_from + rel).saturating_sub(4) as i64;
                            search_from = search_from + rel + payload.len();
                        }
                    }
                    // The MKV demuxer marks every SimpleBlock packet as
                    // a keyframe; for H.264/HEVC the keyframe flag
                    // upstream follows the block flag written by the
                    // muxer, which tracks IDR NAL units. Recover that
                    // from the payload itself.
                    let codec_id = ctx
                        .streams
                        .iter()
                        .find(|s| s.index == p.stream_index)
                        .map(|s| s.codecpar.codec_id)
                        .unwrap_or(0);
                    // Audio packets are always keyframes upstream; the
                    // demuxer only sets the flag on SimpleBlock packets.
                    let is_audio = ctx
                        .streams
                        .iter()
                        .find(|s| s.index == p.stream_index)
                        .is_some_and(|s| s.codecpar.codec_type == AVMEDIA_TYPE_AUDIO);
                    if is_audio {
                        p.flags |= rustmpeg_util::pkt_flag::KEY;
                    }
                    if codec_id == AV_CODEC_ID_H264 || codec_id == AV_CODEC_ID_HEVC {
                        let nal_len = ctx
                            .streams
                            .iter()
                            .find(|s| s.index == p.stream_index)
                            .and_then(|s| {
                                if codec_id == AV_CODEC_ID_H264 && s.codecpar.extradata.len() >= 5 {
                                    Some((s.codecpar.extradata[4] & 0x03) as usize + 1)
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(4);
                        if let Some(key) = nal_is_keyframe(&payload, codec_id, nal_len) {
                            if key {
                                p.flags |= rustmpeg_util::pkt_flag::KEY;
                            } else {
                                p.flags &= !rustmpeg_util::pkt_flag::KEY;
                            }
                        }
                    }
                    packets.push(PacketInfo::from_packet(&p));
                }
                Err(c) if c == AVERROR_EOF => break,
                Err(_) => break,
            }
        }
        synthesize_mkv_packet_durations(&ctx, &mut packets);
        apply_mkv_aac_priming(&ctx, &mut packets);
        apply_mkv_block_events(&ctx, &mut packets, &mkv_info);
        // Upstream Matroska packets for compressed video carry pts
        // only (dts is not derivable from block timestamps when frames
        // may be reordered). Stream duration is deliberately left
        // unset: ffprobe 9.1 only occasionally fills it for such
        // streams (via find_stream_info estimation on very short
        // files), and guessing the segment duration here would be
        // wrong for the common cases verified against the oracle.
        const COMPRESSED_VIDEO: [i32; 6] = [
            AV_CODEC_ID_H264,
            AV_CODEC_ID_HEVC,
            AV_CODEC_ID_MPEG4,
            AV_CODEC_ID_VP8,
            AV_CODEC_ID_VP9,
            AV_CODEC_ID_AV1,
        ];
        for p in packets.iter_mut() {
            let compressed = ctx
                .streams
                .iter()
                .find(|s| s.index == p.stream_index)
                .is_some_and(|s| COMPRESSED_VIDEO.contains(&s.codecpar.codec_id));
            if compressed {
                p.dts = AV_NOPTS_VALUE;
            }
        }
    } else if is_flac {
        let hdr = flac_hdr.expect("flac header probed above");
        packets = build_flac_ctx(&mut ctx, &data, &hdr);
        // Derive duration from the frame scan when STREAMINFO left the
        // total sample count unknown (0), as upstream does from packets.
        let total: i64 = packets.iter().map(|p| p.duration).sum();
        if total > 0 {
            let st = &mut ctx.streams[0];
            if st.duration == AV_NOPTS_VALUE || st.duration == 0 {
                st.duration = total;
            }
            if ctx.duration == AV_NOPTS_VALUE || ctx.duration == 0 {
                if st.codecpar.sample_rate > 0 {
                    ctx.duration = (total as i128 * 1_000_000
                        / i128::from(st.codecpar.sample_rate)) as i64;
                }
            }
        }
    } else if is_ac3 {
        let mut demux = rustmpeg_formats_ac3::Ac3Demuxer::new();
        let mut io = MemoryIo::from_slice(&data);
        if let Err(c) = demux.read_header(&mut ctx, &mut io) {
            eprintln!("{}: {}", opts.url, av_err2str(c));
            return 1;
        }
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(PacketInfo::from_packet(&p)),
                Err(c) if c == AVERROR_EOF => break,
                Err(_) => break,
            }
        }
    } else if is_mp3 {
        let mut demux = rustmpeg_formats_mp3::Mp3Demuxer::new();
        let mut io = MemoryIo::from_slice(&data);
        if let Err(c) = demux.read_header(&mut ctx, &mut io) {
            eprintln!("{}: {}", opts.url, av_err2str(c));
            return 1;
        }
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(PacketInfo::from_packet(&p)),
                Err(c) if c == AVERROR_EOF => break,
                Err(_) => break,
            }
        }
        // LAME gapless padding -> Skip Samples side data (upstream parser).
        let (lead, trail) = ctx
            .streams
            .first()
            .map(|st| (st.codecpar.initial_padding, st.codecpar.trailing_padding))
            .unwrap_or((0, 0));
        if lead > 0 || trail > 0 {
            if let Some(first) = packets.first_mut() {
                first.side_data.push((i64::from(lead), 0));
            }
            if trail > 0 {
                if let Some(last) = packets.last_mut() {
                    if let Some(existing) = last.side_data.first_mut() {
                        existing.1 = i64::from(trail);
                    } else {
                        last.side_data.push((0, i64::from(trail)));
                    }
                }
            }
        }
    } else if is_tta {
        let mut demux = rustmpeg_formats_tta::TtaDemuxer::new();
        let mut io = MemoryIo::from_slice(&data);
        if let Err(c) = demux.read_header(&mut ctx, &mut io) {
            eprintln!("{}: {}", opts.url, av_err2str(c));
            return 1;
        }
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(PacketInfo::from_packet(&p)),
                Err(c) if c == AVERROR_EOF => break,
                Err(_) => break,
            }
        }
    } else if is_g726 {
        let mut demux = rustmpeg_formats_raw::G726Demuxer::new(g726_code_size, g726_sample_rate, g726_le);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(c) = demux.read_header(&mut ctx, &mut io) {
            eprintln!("{}: {}", opts.url, av_err2str(c));
            return 1;
        }
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(PacketInfo::from_packet(&p)),
                Err(c) if c == AVERROR_EOF => break,
                Err(_) => break,
            }
        }
    } else if is_wv {
        let mut demux = rustmpeg_formats_wavpack::WavpackDemuxer::new();
        let mut io = MemoryIo::from_slice(&data);
        if let Err(c) = demux.read_header(&mut ctx, &mut io) {
            eprintln!("{}: {}", opts.url, av_err2str(c));
            return 1;
        }
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(PacketInfo::from_packet(&p)),
                Err(c) if c == AVERROR_EOF => break,
                Err(_) => break,
            }
        }
    } else if is_g722 {
        let mut demux = rustmpeg_formats_raw::G722Demuxer::new();
        let mut io = MemoryIo::from_slice(&data);
        if let Err(c) = demux.read_header(&mut ctx, &mut io) {
            eprintln!("{}: {}", opts.url, av_err2str(c));
            return 1;
        }
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(PacketInfo::from_packet(&p)),
                Err(c) if c == AVERROR_EOF => break,
                Err(_) => break,
            }
        }
    } else if is_avi {
        let mut demux = rustmpeg_formats_avi::AviDemuxer::new();
        let mut io = MemoryIo::from_slice(&data);
        if let Err(c) = demux.read_header(&mut ctx, &mut io) {
            eprintln!("{}: {}", opts.url, av_err2str(c));
            return 1;
        }
        // UtVideo fourcc determines pix_fmt/colorspace in the decoder
        // (decode_init); mirror into codecpar like find_stream_info does.
        for st in ctx.streams.iter_mut() {
            if st.codecpar.codec_id == AV_CODEC_ID_UTVIDEO {
                let tag = st.codecpar.codec_tag;
                let mktag = |a: u8, b: u8, c: u8, d: u8| u32::from_le_bytes([a, b, c, d]);
                let (pf, cs) = match tag {
                    x if x == mktag(b'U', b'L', b'R', b'G') || x == mktag(b'U', b'M', b'R', b'G') => (AV_PIX_FMT_GBRP, 0),
                    x if x == mktag(b'U', b'L', b'R', b'A') || x == mktag(b'U', b'M', b'R', b'A') => (AV_PIX_FMT_GBRAP, 0),
                    x if x == mktag(b'U', b'L', b'Y', b'0') || x == mktag(b'U', b'M', b'Y', b'2') => (AV_PIX_FMT_YUV420P, 5),
                    x if x == mktag(b'U', b'L', b'Y', b'2') => (AV_PIX_FMT_YUV422P, 5),
                    x if x == mktag(b'U', b'L', b'Y', b'4') || x == mktag(b'U', b'M', b'Y', b'4') => (AV_PIX_FMT_YUV444P, 5),
                    x if x == mktag(b'U', b'L', b'H', b'0') => (AV_PIX_FMT_YUV420P, 1),
                    x if x == mktag(b'U', b'L', b'H', b'2') || x == mktag(b'U', b'M', b'H', b'2') => (AV_PIX_FMT_YUV422P, 1),
                    x if x == mktag(b'U', b'L', b'H', b'4') || x == mktag(b'U', b'M', b'H', b'4') => (AV_PIX_FMT_YUV444P, 1),
                    x if x == mktag(b'U', b'Q', b'Y', b'0') => (AV_PIX_FMT_YUV420P10LE, 0),
                    x if x == mktag(b'U', b'Q', b'Y', b'2') => (AV_PIX_FMT_YUV422P10LE, 0),
                    x if x == mktag(b'U', b'Q', b'R', b'G') => (AV_PIX_FMT_GBRP10LE, 0),
                    x if x == mktag(b'U', b'Q', b'R', b'A') => (AV_PIX_FMT_GBRAP10LE, 0),
                    _ => (st.codecpar.format, st.codecpar.color_space),
                };
                st.codecpar.format = pf;
                if cs != 0 {
                    st.codecpar.color_space = cs;
                }
            }
        }
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(PacketInfo::from_packet(&p)),
                Err(c) if c == AVERROR_EOF => break,
                Err(_) => break,
            }
        }
    } else if is_shn {
        let mut demux = rustmpeg_formats_raw::ShortenDemuxer::new();
        let mut io = MemoryIo::from_slice(&data);
        if let Err(c) = demux.read_header(&mut ctx, &mut io) {
            eprintln!("{}: {}", opts.url, av_err2str(c));
            return 1;
        }
        let mut raw_pkts: Vec<rustmpeg_util::AVPacket> = Vec::new();
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => raw_pkts.push(p),
                Err(c) if c == AVERROR_EOF => break,
                Err(_) => break,
            }
        }
        // find_stream_info opens the decoder: copy first-frame params
        // (sample rate / channels / format) into codecpar.
        if let (Some(st), Some(mut dec)) = (
            ctx.streams.first_mut(),
            make_frame_decoder(AV_CODEC_ID_SHORTEN),
        ) {
            let par = st.codecpar.clone();
            if dec.open(&par).is_ok() {
                use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
                'fill: for p in &raw_pkts {
                    if dec.send_packet(Some(p)).is_err() {
                        break;
                    }
                    loop {
                        match dec.receive_frame() {
                            Ok(f) => {
                                st.codecpar.sample_rate = f.sample_rate;
                                st.codecpar.ch_layout.nb_channels = f.channels;
                                st.codecpar.format = f.format;
                                break 'fill;
                            }
                            Err(e) if e == AVERROR_EAGAIN => break,
                            Err(_) => break 'fill,
                        }
                    }
                }
            }
        }
        for p in &raw_pkts {
            packets.push(PacketInfo::from_packet(p));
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
                    total_samples += p.duration;
                    packets.push(PacketInfo::from_packet(&p));
                }
                Err(c) if c == AVERROR_EOF => break,
                Err(_) => break,
            }
        }
        if !ctx.streams.is_empty()
            && (ctx.streams[0].duration == AV_NOPTS_VALUE || ctx.streams[0].duration == 0)
        {
            ctx.streams[0].duration = total_samples;
        }
        ctx.deduce_timing();
    }

    // avformat_find_stream_info-style estimation for fields the demuxers
    // leave unset: avg/r frame rate (packet count over duration) and
    // stream bit_rate (packet bytes over duration).
    estimate_stream_fields(&mut ctx, &packets);

    // Per-stream tags (MP4 hdlr/meta, MKV) feed both the banner
    // stream Metadata blocks and -show_streams tags.
    let mut stream_tags: Vec<Vec<(String, String)>> = vec![Vec::new(); ctx.streams.len()];
    if is_mp4 {
        let is_video: Vec<bool> = ctx
            .streams
            .iter()
            .map(|s| s.codecpar.codec_type == AVMEDIA_TYPE_VIDEO)
            .collect();
        stream_tags = ffprobe_fmt::mp4_stream_tags(&data, &is_video);
        stream_tags.resize(ctx.streams.len(), Vec::new());
    } else if is_mkv {
        for (i, t) in mkv_info.stream_tags.iter().enumerate() {
            if i < stream_tags.len() {
                stream_tags[i] = t.clone();
            }
        }
    }

    // upstream: -hide_banner suppresses only the version header; the
    // Input/Duration/Stream block always prints.
    print_banner(&opts.url, &ctx, data.len() as u64, &format_tags, &stream_tags);

    let out_format = OutFormat::parse(&opts.of);
    let entries = opts.show_entries.as_ref().map(|s| Entries::parse(s));
    let mut sections: Vec<Section> = if opts.any_show {
        let mut v: Vec<Section> = Vec::new();
        let has = |name: &str| {
            entries.as_ref().is_some_and(|e| e.has_section(name))
        };
        if opts.show_streams || has("stream") || has("stream_disposition") || has("stream_tags") {
            v.push(Section::Streams);
        }
        if opts.show_packets || has("packet") || has("packet_side_data") {
            v.push(Section::Packets);
        }
        if opts.show_format || has("format") || has("format_tags") {
            v.push(Section::Format);
        }
        v
    } else {
        // No -show_* requested: upstream prints no sections (empty json
        // object, bare banner only for default/csv writers).
        Vec::new()
    };

    // -show_frames/-count_frames: decode via a second demux pass.
    let want_frames = opts.frames
        || entries.as_ref().is_some_and(|e| e.has_section("frame") || e.has_section("frames"));
    let frame_records: Vec<ffprobe_fmt::FrameRecord> = if want_frames || opts.count_frames {
        collect_frames(&data, &ctx, is_mp4, is_mkv, is_wav, is_flac, is_ac3, is_mp3, is_tta, is_g726, g726_code_size, g726_sample_rate, g726_le, is_wv, is_g722, is_shn, is_avi)
    } else {
        Vec::new()
    };
    if want_frames {
        let pos = sections.iter().position(|x| *x == Section::Format).unwrap_or(sections.len());
        sections.insert(pos, Section::Frames);
    }
    let extras = ProbeExtras {
        probe_score,
        file_size: data.len() as u64,
        format_tags,
        stream_tags,
        count_packets: opts.count_packets || opts.show_packets,
        count_frames: opts.frames || opts.count_frames,
        frames: frame_records,
    };
    let rendered = ffprobe_fmt::render(&ctx, &packets, &extras, &out_format, &sections, entries.as_ref());
    print!("{rendered}");
    0
}

// ------------------------------------------------------------ MP4 avcC

/// The MOV demuxer drops `avcC`/`hvcC` extradata; recover it with a
/// bounds-checked box scan so profile/level/mime/extradata_size work.
fn assign_mp4_avcc(ctx: &mut AVFormatContext, data: &[u8]) {
    for (codec, tag) in [(AV_CODEC_ID_H264, &b"avcC"[..]), (AV_CODEC_ID_HEVC, &b"hvcC"[..])] {
        let mut found: Vec<Vec<u8>> = Vec::new();
        for at in data.windows(4).enumerate().filter_map(|(at, w)| (w == tag).then_some(at)) {
            if at < 4 {
                continue;
            }
            let size = u32::from_be_bytes(
                data[at - 4..at].try_into().expect("4 bytes"),
            ) as usize;
            if size < 12 || size > 1_000_000 {
                continue;
            }
            let start = at + 4;
            let end = (at - 4 + size).min(data.len());
            if end <= start || data[start] != 1 {
                continue;
            }
            found.push(data[start..end].to_vec());
        }
        let mut it = found.into_iter();
        for st in ctx.streams.iter_mut() {
            if st.codecpar.codec_id == codec && st.codecpar.extradata.is_empty() {
                if let Some(extra) = it.next() {
                    st.codecpar.extradata = extra;
                }
            }
        }
    }
}

/// Whether an AVCC/Annex-B payload contains an IDR slice (H.264 NAL
/// type 5; HEVC types 19/20). `None` when no NAL unit could be parsed.
fn nal_is_keyframe(payload: &[u8], codec_id: i32, nal_len: usize) -> Option<bool> {
    let is_key_type = |t: u8| -> bool {
        if codec_id == AV_CODEC_ID_HEVC {
            t == 19 || t == 20
        } else {
            t == 5
        }
    };
    let nal_type = |b: u8| -> u8 {
        if codec_id == AV_CODEC_ID_HEVC {
            (b >> 1) & 0x3f
        } else {
            b & 0x1f
        }
    };
    // Annex-B start codes.
    if payload.starts_with(&[0, 0, 0, 1]) || payload.starts_with(&[0, 0, 1]) {
        let mut i = 0usize;
        let mut seen = false;
        while i + 3 < payload.len() {
            let sc_len = if payload[i..].starts_with(&[0, 0, 0, 1]) {
                4
            } else if payload[i..].starts_with(&[0, 0, 1]) {
                3
            } else {
                i += 1;
                continue;
            };
            if i + sc_len >= payload.len() {
                break;
            }
            seen = true;
            if is_key_type(nal_type(payload[i + sc_len])) {
                return Some(true);
            }
            i += sc_len + 1;
        }
        return seen.then_some(false);
    }
    if !(1..=4).contains(&nal_len) {
        return None;
    }
    let mut off = 0usize;
    let mut seen = false;
    while off + nal_len <= payload.len() {
        let mut sz: usize = 0;
        for &b in &payload[off..off + nal_len] {
            sz = (sz << 8) | usize::from(b);
        }
        let start = off + nal_len;
        if sz == 0 || start >= payload.len() {
            break;
        }
        seen = true;
        if is_key_type(nal_type(payload[start])) {
            return Some(true);
        }
        off = start + sz.min(payload.len() - start);
    }
    seen.then_some(false)
}

/// Matroska AAC packets carry the encoder priming in their timestamps:
/// upstream shifts every AAC packet by -1024 samples (converted to the
/// stream time base) and marks the first with Skip Samples side data.
/// Our demuxer reports unshifted block timestamps, so apply the same
/// shift here (1024 samples is ffmpeg's native AAC priming).
fn apply_mkv_aac_priming(ctx: &AVFormatContext, packets: &mut [PacketInfo]) {
    for st in &ctx.streams {
        if st.codecpar.codec_id != AV_CODEC_ID_AAC || st.codecpar.sample_rate <= 0 {
            continue;
        }
        let tb = st.time_base;
        if tb.den == 0 || tb.num == 0 {
            continue;
        }
        // ticks = 1024 samples * tb_den / (sample_rate * tb_num), rounded.
        let num = 1024i128 * i128::from(tb.den);
        let den = i128::from(st.codecpar.sample_rate) * i128::from(tb.num);
        let shift = ((num + den / 2) / den) as i64;
        if shift <= 0 {
            continue;
        }
        let mut first = true;
        for p in packets.iter_mut().filter(|p| p.stream_index == st.index) {
            if p.pts != AV_NOPTS_VALUE {
                p.pts -= shift;
            }
            if p.dts != AV_NOPTS_VALUE {
                p.dts -= shift;
            }
            if first {
                // Unlike MOV, Matroska packets keep the K__ flag here;
                // only the side data is attached upstream.
                p.side_data.push((1024, 0));
                first = false;
            }
        }
    }
}

/// Apply BlockGroup BlockDuration/DiscardPadding recovered by the EBML
/// scan: duration replaces the synthesized one for its packet, and
/// DiscardPadding (nanoseconds) becomes trailing Skip Samples for
/// audio packets (converted to samples).
fn apply_mkv_block_events(
    ctx: &AVFormatContext,
    packets: &mut [PacketInfo],
    info: &ffprobe_fmt::MkvProbeData,
) {
    for ev in &info.block_events {
        let Some(p) = packets
            .iter_mut()
            .find(|p| p.pos >= 0 && (p.pos as usize + 4) == ev.frame_pos)
        else {
            continue;
        };
        let Some(st) = ctx.streams.iter().find(|s| s.index == p.stream_index) else {
            continue;
        };
        if let Some(dur_val) = ev.duration {
            let tb = p.time_base;
            if tb.den > 0 && tb.num > 0 && info.timestamp_scale_ns > 0 {
                p.duration = (dur_val as i128 * info.timestamp_scale_ns as i128
                    * i128::from(tb.den)
                    / (1_000_000_000i128 * i128::from(tb.num))) as i64;
            }
        }
        if let Some(ns) = ev.discard_ns {
            if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO && st.codecpar.sample_rate > 0 {
                let samples = (ns as i128 * i128::from(st.codecpar.sample_rate)
                    + 500_000_000)
                    / 1_000_000_000;
                let samples = samples as i64;
                if samples > 0 {
                    if let Some(existing) = p.side_data.first_mut() {
                        existing.1 = existing.1.max(samples);
                    } else {
                        p.side_data.push((0, samples));
                    }
                }
            }
        }
    }
}

/// Matroska SimpleBlocks carry no duration; upstream derives packet
/// durations from the next timestamp on the same stream. Do the same for
/// the demuxer's zero durations (last packet reuses the previous delta).
fn synthesize_mkv_packet_durations(ctx: &AVFormatContext, packets: &mut [PacketInfo]) {
    let mut by_stream: std::collections::HashMap<i32, Vec<usize>> = std::collections::HashMap::new();
    for (i, p) in packets.iter().enumerate() {
        by_stream.entry(p.stream_index).or_default().push(i);
    }
    for idxs in by_stream.values() {
        let st = ctx.streams.iter().find(|s| {
            packets.get(idxs.first().copied().unwrap_or(0)).is_some_and(|p| p.stream_index == s.index)
        });
        let is_audio = st.is_some_and(|s| s.codecpar.codec_type == AVMEDIA_TYPE_AUDIO);
        // For audio the BlockDuration upstream writes is the (truncated)
        // frame duration in track ticks, not the delta to the next
        // rounded millisecond timestamp. PCM durations come straight
        // from the payload size; other audio (AAC) uses the modal
        // timestamp delta, which equals the truncated frame duration
        // for constant-frame-size codecs.
        let mode_delta: i64 = {
            let mut deltas: Vec<i64> = Vec::new();
            for w in 0..idxs.len().saturating_sub(1) {
                let (a, b) = (packets[idxs[w]].pts, packets[idxs[w + 1]].pts);
                if a != AV_NOPTS_VALUE && b != AV_NOPTS_VALUE && b > a {
                    deltas.push(b - a);
                }
            }
            let mut best = (0i64, 0usize);
            for d in &deltas {
                let c = deltas.iter().filter(|x| *x == d).count();
                if c > best.1 || (c == best.1 && *d < best.0) {
                    best = (*d, c);
                }
            }
            best.0
        };
        for w in 0..idxs.len() {
            let i = idxs[w];
            if packets[i].duration != 0 {
                continue;
            }
            let mut dur = 0i64;
            if is_audio {
                if let Some(st) = st {
                    let par = &st.codecpar;
                    let bps = match par.codec_id {
                        AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE => 16i64,
                        AV_CODEC_ID_PCM_S32LE | AV_CODEC_ID_PCM_S32BE => 32,
                        AV_CODEC_ID_PCM_S24LE | AV_CODEC_ID_PCM_S24BE => 24,
                        AV_CODEC_ID_PCM_F32LE => 32,
                        AV_CODEC_ID_PCM_F64LE => 64,
                        AV_CODEC_ID_PCM_U8 | AV_CODEC_ID_PCM_S8 => 8,
                        _ => 0,
                    };
                    let tb = packets[i].time_base;
                    if bps > 0
                        && par.ch_layout.nb_channels > 0
                        && par.sample_rate > 0
                        && tb.den > 0
                        && tb.num > 0
                    {
                        let samples = packets[i].size as i128
                            / (i128::from(par.ch_layout.nb_channels) * (bps / 8) as i128);
                        dur = (samples * i128::from(tb.den)
                            / (i128::from(par.sample_rate) * i128::from(tb.num)))
                            as i64;
                    }
                }
                if dur == 0 {
                    dur = mode_delta;
                }
            }
            if dur == 0 && w + 1 < idxs.len() {
                let (a, b) = (packets[i].pts, packets[idxs[w + 1]].pts);
                if a != AV_NOPTS_VALUE && b != AV_NOPTS_VALUE && b > a {
                    dur = b - a;
                }
            }
            if dur == 0 && w > 0 && packets[idxs[w - 1]].duration > 0 {
                dur = packets[idxs[w - 1]].duration;
            }
            packets[i].duration = dur;
        }
    }
}

// ------------------------------------------------------------ MP4 boxes

fn mp4_be32(data: &[u8], p: usize) -> Option<u32> {
    data.get(p..p + 4)
        .map(|b| u32::from_be_bytes(b.try_into().expect("4 bytes")))
}

struct Mp4Box {
    typ: [u8; 4],
    start: usize,
    size: usize,
    header: usize,
}

fn mp4_box(data: &[u8], pos: usize, limit: usize) -> Option<Mp4Box> {
    let size32 = mp4_be32(data, pos)?;
    let typ: [u8; 4] = data.get(pos + 4..pos + 8)?.try_into().ok()?;
    let (size, header) = if size32 == 1 {
        let hi = mp4_be32(data, pos + 8)? as usize;
        let lo = mp4_be32(data, pos + 12)? as usize;
        (hi.checked_shl(32)? + lo, 16usize)
    } else if size32 == 0 {
        (limit - pos, 8usize)
    } else {
        (size32 as usize, 8usize)
    };
    if size < header || pos + size > data.len() + 0 && size32 != 0 {
        // Tolerate a truncated final box by clamping to the limit.
        if pos >= limit {
            return None;
        }
    }
    Some(Mp4Box { typ, start: pos, size: size.min(limit - pos).max(header), header })
}

fn mp4_children(data: &[u8], start: usize, end: usize) -> Vec<Mp4Box> {
    let mut out = Vec::new();
    let mut p = start;
    while p + 8 <= end {
        let Some(b) = mp4_box(data, p, end) else { break };
        let next = b.start + b.size;
        out.push(b);
        if next <= p {
            break;
        }
        p = next;
    }
    out
}

/// The MOV demuxer misses VisualSampleEntry width/height for codec tags
/// such as `avc1` (its video-tag list only covers raw fourccs). Recover
/// the dimensions with a bounds-checked sample-entry scan.
fn assign_mp4_video_dims(ctx: &mut AVFormatContext, data: &[u8]) {
    const TAGS: [&[u8; 4]; 6] = [b"avc1", b"avc3", b"hev1", b"hvc1", b"mp4v", b"encv"];
    let mut dims: Vec<(i32, i32)> = Vec::new();
    for at in 0..data.len().saturating_sub(40) {
        if !TAGS.iter().any(|t| &data[at..at + 4] == *t) || at < 4 {
            continue;
        }
        let entry = at - 4;
        let Some(size) = mp4_be32(data, entry).map(|v| v as usize) else { continue };
        if !(36..=1_000_000).contains(&size) || entry + size > data.len() + 8 {
            continue;
        }
        if data[entry + 8..entry + 14].iter().any(|&b| b != 0) {
            continue;
        }
        let Some(w) = data.get(entry + 32..entry + 34) else { continue };
        let Some(h) = data.get(entry + 34..entry + 36) else { continue };
        let w = i32::from(u16::from_be_bytes(w.try_into().expect("2 bytes")));
        let h = i32::from(u16::from_be_bytes(h.try_into().expect("2 bytes")));
        if w > 0 && h > 0 && w < 16384 && h < 16384 {
            dims.push((w, h));
        }
    }
    let mut it = dims.into_iter();
    for st in ctx.streams.iter_mut() {
        if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO && st.codecpar.width == 0 {
            if let Some((w, h)) = it.next() {
                st.codecpar.width = w;
                st.codecpar.height = h;
            }
        }
    }
}

/// Per-track edit-list entries: (segment_duration in movie timescale,
/// media_time in track timescale), in `trak` order, plus movie timescale.
fn parse_mp4_edit_lists(data: &[u8]) -> (i64, Vec<Option<(i64, i64)>>) {
    let mut movie_timescale: i64 = 1000;
    let mut edits: Vec<Option<(i64, i64)>> = Vec::new();
    let top = mp4_children(data, 0, data.len());
    let Some(moov) = top.iter().find(|b| &b.typ == b"moov") else {
        return (movie_timescale, edits);
    };
    let children = mp4_children(data, moov.start + moov.header, moov.start + moov.size);
    for child in &children {
        if &child.typ == b"mvhd" {
            let body = child.start + child.header;
            if body < data.len() {
                let off = body + if data[body] == 1 { 20 } else { 12 };
                if let Some(ts) = mp4_be32(data, off) {
                    if ts > 0 {
                        movie_timescale = i64::from(ts);
                    }
                }
            }
        } else if &child.typ == b"trak" {
            let mut found: Option<(i64, i64)> = None;
            for sub in mp4_children(data, child.start + child.header, child.start + child.size) {
                if &sub.typ != b"edts" {
                    continue;
                }
                for el in mp4_children(data, sub.start + sub.header, sub.start + sub.size) {
                    if &el.typ != b"elst" {
                        continue;
                    }
                    let body = el.start + el.header;
                    if body + 8 > data.len() {
                        continue;
                    }
                    let seg = mp4_be32(data, body + 8).map_or(0, i64::from);
                    let media = if data[body] == 1 {
                        let hi = mp4_be32(data, body + 12).unwrap_or(0) as u64;
                        let lo = mp4_be32(data, body + 16).unwrap_or(0) as u64;
                        ((hi << 32) | lo) as i64
                    } else {
                        mp4_be32(data, body + 12).map_or(0, |v| i64::from(v as i32))
                    };
                    found = Some((seg, media));
                    break;
                }
            }
            edits.push(found);
        }
    }
    (movie_timescale, edits)
}

/// Apply edit lists the way mov.c does for the fields ffprobe prints:
/// stream duration from the segment duration, packet timestamps shifted
/// by media_time (AAC priming), Skip Samples side data at both ends, and
/// packets returned in (adjusted) dts order.
fn apply_mp4_edit_lists(ctx: &mut AVFormatContext, packets: &mut Vec<PacketInfo>, data: &[u8]) {
    let (movie_tb, edits) = parse_mp4_edit_lists(data);
    if movie_tb <= 0 || edits.is_empty() {
        return;
    }
    for (si, edit) in edits.iter().enumerate() {
        let Some((seg_movie, media_time)) = *edit else { continue };
        let Some(st) = ctx.streams.get_mut(si) else { continue };
        let tb_num = i64::from(st.time_base.num.max(1));
        let tb_den = i64::from(st.time_base.den.max(1));
        let seg_ticks = seg_movie * tb_den / (movie_tb * tb_num);
        if seg_ticks <= 0 {
            continue;
        }
        st.duration = seg_ticks;
        let idxs: Vec<usize> = packets
            .iter()
            .enumerate()
            .filter(|(_, p)| p.stream_index == ctx.streams[si].index)
            .map(|(i, _)| i)
            .collect();
        if idxs.is_empty() {
            continue;
        }
        let total: i64 = idxs.iter().map(|&i| packets[i].duration).sum();
        let trailing = (total - media_time.max(0) - seg_ticks).max(0);
        let first = idxs
            .iter()
            .min_by_key(|&&i| if packets[i].dts == AV_NOPTS_VALUE { i64::MAX } else { packets[i].dts })
            .copied();
        let last = idxs
            .iter()
            .max_by_key(|&&i| if packets[i].dts == AV_NOPTS_VALUE { i64::MIN } else { packets[i].dts })
            .copied();
        if media_time > 0 {
            for &i in &idxs {
                if packets[i].pts != AV_NOPTS_VALUE {
                    packets[i].pts -= media_time;
                }
                if packets[i].dts != AV_NOPTS_VALUE {
                    packets[i].dts -= media_time;
                }
            }
        }
        if media_time > 0 || trailing > 0 {
            for (which, skip, discard) in [(first, media_time.max(0), 0), (last, 0, trailing)] {
                let Some(i) = which else { continue };
                if skip == 0 && discard == 0 {
                    continue;
                }
                // Merge when the same packet is both first and last.
                if let Some(existing) = packets[i].side_data.first_mut() {
                    existing.0 = existing.0.max(skip);
                    existing.1 = existing.1.max(discard);
                } else {
                    packets[i].side_data.push((skip, discard));
                }
                if skip > 0 {
                    packets[i].flags |= rustmpeg_util::pkt_flag::DISCARD;
                }
            }
        }
    }
    // Stable sort by dts rescaled to microseconds (streams have
    // different time bases, so raw tick comparison would interleave
    // the tracks incorrectly).
    let to_us = |p: &PacketInfo| -> i128 {
        if p.dts == AV_NOPTS_VALUE || p.time_base.den == 0 {
            i128::MAX
        } else {
            p.dts as i128 * i128::from(p.time_base.num.max(1)) * 1_000_000
                / i128::from(p.time_base.den.max(1))
        }
    };
    packets.sort_by(|a, b| to_us(a).cmp(&to_us(b)));
}

// ------------------------------------------------------------ FLAC probe

struct FlacHeader {
    sample_rate: i32,
    channels: i32,
    bps: i32,
    total_samples: i64,
    streaminfo: Vec<u8>,
    frames_start: usize,
}

fn parse_flac_header(data: &[u8]) -> Option<FlacHeader> {
    if !data.starts_with(b"fLaC") {
        return None;
    }
    let mut p = 4usize;
    let mut out: Option<FlacHeader> = None;
    loop {
        if p + 4 > data.len() {
            return out;
        }
        let hdr = data[p];
        let last = hdr & 0x80 != 0;
        let typ = hdr & 0x7f;
        let len = ((data[p + 1] as usize) << 16)
            | ((data[p + 2] as usize) << 8)
            | data[p + 3] as usize;
        let body = p + 4;
        if body + len > data.len() {
            return out;
        }
        if typ == 0 && out.is_none() {
            if len < 18 {
                return None;
            }
            let s = &data[body..body + len];
            let sample_rate = ((s[10] as i32) << 12) | ((s[11] as i32) << 4) | ((s[12] as i32) >> 4);
            let channels = ((s[12] >> 1) & 0x7) as i32 + 1;
            let bps = (((s[12] & 1) as i32) << 4 | (s[13] as i32) >> 4) + 1;
            let total_samples = (((s[13] & 0x0f) as i64) << 32)
                | ((s[14] as i64) << 24)
                | ((s[15] as i64) << 16)
                | ((s[16] as i64) << 8)
                | s[17] as i64;
            out = Some(FlacHeader {
                sample_rate,
                channels,
                bps,
                total_samples,
                streaminfo: s.to_vec(),
                frames_start: 0,
            });
        }
        p = body + len;
        if last {
            break;
        }
    }
    if let Some(h) = &mut out {
        h.frames_start = p;
        if h.sample_rate <= 0 {
            return None;
        }
    }
    out
}

fn flac_crc8(data: &[u8]) -> u8 {
    let mut crc: u8 = 0;
    for &b in data {
        crc ^= b;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// Scan FLAC frames after the metadata blocks. A candidate sync is only
/// accepted when its header CRC-8 validates and its coded number matches
/// the expected cumulative sample/frame count, which keeps payload byte
/// patterns from being mistaken for frame starts.
fn flac_packets(data: &[u8], hdr: &FlacHeader) -> Vec<PacketInfo> {
    let mut starts: Vec<(usize, i64, i64)> = Vec::new(); // pos, blocksize, pts
    let mut cum_samples: i64 = 0;
    let mut cum_frames: i64 = 0;
    let mut i = hdr.frames_start;
    while i + 6 < data.len() {
        if data[i] != 0xff || data[i + 1] & 0xfe != 0xf8 {
            i += 1;
            continue;
        }
        let strategy = data[i + 1] & 1;
        let bs_code = data[i + 2] >> 4;
        let sr_code = data[i + 2] & 0x0f;
        let chan_code = data[i + 3] >> 4;
        let samp_code = (data[i + 3] >> 1) & 0x7;
        if bs_code == 0 || samp_code == 3 || data[i + 3] & 1 != 0 {
            i += 1;
            continue;
        }
        let frame_channels = if chan_code <= 7 { i32::from(chan_code) + 1 } else { 2 };
        if frame_channels != hdr.channels {
            i += 1;
            continue;
        }
        // UTF-8 coded frame/sample number.
        let first = data[i + 4];
        let utf8_len: usize = if first < 0x80 {
            1
        } else if first & 0xe0 == 0xc0 {
            2
        } else if first & 0xf0 == 0xe0 {
            3
        } else if first & 0xf8 == 0xf0 {
            4
        } else if first & 0xfc == 0xf8 {
            5
        } else if first & 0xfe == 0xfc {
            6
        } else if first == 0xfe {
            7
        } else {
            0
        };
        if utf8_len == 0 || i + 4 + utf8_len > data.len() {
            i += 1;
            continue;
        }
        let mut value: i64 = if utf8_len == 1 {
            i64::from(first & 0x7f)
        } else {
            let mask: i64 = (1i64 << (7 - utf8_len)) - 1;
            i64::from(first) & mask
        };
        let mut ok = true;
        for k in 1..utf8_len {
            let b = data[i + 4 + k];
            if b & 0xc0 != 0x80 {
                ok = false;
                break;
            }
            value = (value << 6) | i64::from(b & 0x3f);
        }
        if !ok {
            i += 1;
            continue;
        }
        let extra_bs: usize = match bs_code {
            6 => 1,
            7 => 2,
            _ => 0,
        };
        let extra_sr: usize = match sr_code {
            12 => 1,
            13 | 14 => 2,
            _ => 0,
        };
        let crc_pos = i + 4 + utf8_len + extra_bs + extra_sr;
        if crc_pos >= data.len() || flac_crc8(&data[i..crc_pos]) != data[crc_pos] {
            i += 1;
            continue;
        }
        // Blocking strategy 0: coded number is the frame index.
        // Strategy 1: coded number is the sample number of the first sample.
        let number_ok = if strategy == 0 {
            value == cum_frames
        } else {
            value == cum_samples
        };
        if !number_ok {
            i += 1;
            continue;
        }
        let blocksize: i64 = match bs_code {
            1 => 192,
            2 => 576,
            3 => 1152,
            4 => 2304,
            5 => 4608,
            6 => i64::from(data[i + 4 + utf8_len]) + 1,
            7 => i64::from(u16::from_be_bytes([
                data[i + 4 + utf8_len],
                data[i + 4 + utf8_len + 1],
            ])) + 1,
            8 => 256,
            9 => 512,
            10 => 1024,
            11 => 2048,
            12 => 4096,
            13 => 8192,
            14 => 16384,
            _ => 32768,
        };
        starts.push((i, blocksize, cum_samples));
        cum_samples += blocksize;
        cum_frames += 1;
        i = crc_pos + 1;
    }
    let tb = AVRational::new(1, hdr.sample_rate.max(1));
    let mut out = Vec::with_capacity(starts.len());
    for (idx, &(pos, blocksize, pts)) in starts.iter().enumerate() {
        let end = starts.get(idx + 1).map_or(data.len(), |s| s.0);
        out.push(PacketInfo {
            stream_index: 0,
            pts,
            dts: pts,
            duration: blocksize,
            size: end - pos,
            pos: pos as i64,
            flags: rustmpeg_util::pkt_flag::KEY,
            time_base: tb,
            side_data: Vec::new(),
        });
    }
    out
}

fn build_flac_ctx(ctx: &mut AVFormatContext, data: &[u8], hdr: &FlacHeader) -> Vec<PacketInfo> {
    use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
    let st = ctx.new_stream();
    st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_FLAC);
    st.codecpar.sample_rate = hdr.sample_rate;
    let mask: u64 = match hdr.channels {
        1 => 0x4,
        2 => 0x3,
        3 => 0x7,
        4 => 0xf,
        5 => 0x1f,
        6 => 0x3f,
        7 => 0x63f,
        8 => 0x63f,
        n if n > 0 => (1u64 << n.min(63)) - 1,
        _ => 0,
    };
    st.codecpar.ch_layout = ChannelLayout { mask, nb_channels: hdr.channels };
    st.codecpar.bits_per_raw_sample = hdr.bps;
    st.codecpar.bits_per_coded_sample = 0;
    st.codecpar.format = match hdr.bps {
        ..=8 => rustmpeg_util::AV_SAMPLE_FMT_U8,
        ..=16 => rustmpeg_util::AV_SAMPLE_FMT_S16,
        ..=24 => rustmpeg_util::AV_SAMPLE_FMT_S32,
        _ => rustmpeg_util::AV_SAMPLE_FMT_S64,
    };
    st.codecpar.extradata = hdr.streaminfo.clone();
    st.time_base = AVRational::new(1, hdr.sample_rate.max(1));
    st.start_time = 0;
    st.duration = if hdr.total_samples > 0 {
        hdr.total_samples
    } else {
        AV_NOPTS_VALUE
    };
    ctx.format_name = "flac".to_string();
    ctx.format_long_name = "raw FLAC".to_string();
    ctx.start_time = 0;
    ctx.duration = if hdr.total_samples > 0 && hdr.sample_rate > 0 {
        (hdr.total_samples as i128 * 1_000_000 / i128::from(hdr.sample_rate)) as i64
    } else {
        AV_NOPTS_VALUE
    };
    flac_packets(data, hdr)
}

// ------------------------------------------------------------ banner

/// Decoder factory for `-show_frames` (mirrors mediatrans::make_decoder;
/// the ffprobe binary is a separate crate root without that module).
fn make_frame_decoder(codec_id: i32) -> Option<Box<dyn rustmpeg_codec_core::traits::Decoder>> {
    use rustmpeg_codec_core::codec_id::*;
    use rustmpeg_codec_core::traits::Decoder;
    match codec_id {
        AV_CODEC_ID_AAC => Some(Box::new(rustmpeg_codecs_audio::aac::AacDecoder::new())),
        AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE | AV_CODEC_ID_PCM_S32LE | AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_U8 | AV_CODEC_ID_PCM_F32LE | AV_CODEC_ID_PCM_F32BE | AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S24BE | AV_CODEC_ID_PCM_S64LE | AV_CODEC_ID_PCM_S64BE
        | AV_CODEC_ID_PCM_S16LE_PLANAR | AV_CODEC_ID_PCM_S32LE_PLANAR => {
            rustmpeg_codecs_audio::pcm::PcmDecoder::new(codec_id)
                .map(|d| Box::new(d) as Box<dyn Decoder>)
        }
        AV_CODEC_ID_ADPCM_IMA_WAV | AV_CODEC_ID_ADPCM_IMA_QT | AV_CODEC_ID_ADPCM_MS
        | AV_CODEC_ID_ADPCM_YAMAHA => {
            Some(Box::new(rustmpeg_codecs_audio::adpcm::AdpcmDecoder::new(codec_id)))
        }
        AV_CODEC_ID_PCM_ALAW | AV_CODEC_ID_PCM_MULAW => {
            Some(Box::new(rustmpeg_codecs_audio::g711::G711Decoder::new(codec_id)))
        }
        AV_CODEC_ID_FLAC => Some(Box::new(rustmpeg_codecs_audio::flac::FlacDecoder::new())),
        AV_CODEC_ID_AC3 => Some(Box::new(rustmpeg_codecs_audio::ac3::Ac3Decoder::new())),
        AV_CODEC_ID_EAC3 => Some(Box::new(rustmpeg_codecs_audio::ac3::Ac3Decoder::new_eac3())),
        AV_CODEC_ID_ILBC => Some(Box::new(rustmpeg_codecs_audio::ilbcdec::IlbcDecoder::new())),
        AV_CODEC_ID_MP3 | AV_CODEC_ID_MP2 | AV_CODEC_ID_MP1 => Some(Box::new(rustmpeg_codecs_audio::mp3::Mp3Decoder::new())),
        AV_CODEC_ID_TTA => Some(Box::new(rustmpeg_codecs_audio::tta::TtaDecoder::new())),
        AV_CODEC_ID_ADPCM_G726 | AV_CODEC_ID_ADPCM_G726LE => Some(Box::new(rustmpeg_codecs_audio::g726::G726Decoder::new(codec_id))),
        AV_CODEC_ID_WAVPACK => Some(Box::new(rustmpeg_codecs_audio::wavpack::WavpackDecoder::new())),
        AV_CODEC_ID_SBC => Some(Box::new(rustmpeg_codecs_audio::sbc::SbcDecoder::new())),
        AV_CODEC_ID_RA_144 => Some(Box::new(rustmpeg_codecs_audio::ra144::Ra144Decoder::new())),
        AV_CODEC_ID_G728 => Some(Box::new(rustmpeg_codecs_audio::g728::G728Decoder::new())),
        AV_CODEC_ID_NELLYMOSER => Some(Box::new(rustmpeg_codecs_audio::nellymoser::NellymoserDecoder::new())),
        AV_CODEC_ID_TWINVQ => Some(Box::new(rustmpeg_codecs_audio::twinvq::TwinVqDecoder::new())),
        AV_CODEC_ID_8SVX_FIB => Some(Box::new(rustmpeg_codecs_audio::eightsvx::EightSvxDecoder::new())),
        AV_CODEC_ID_INTERPLAY_ACM => Some(Box::new(rustmpeg_codecs_audio::interplayacm::InterplayAcmDecoder::new())),
        AV_CODEC_ID_EVRC => Some(Box::new(rustmpeg_codecs_audio::evrc::EvrcDecoder::new())),
        AV_CODEC_ID_G729 => Some(Box::new(rustmpeg_codecs_audio::g729::G729Decoder::new())),
        AV_CODEC_ID_QCELP => Some(Box::new(rustmpeg_codecs_audio::qcelp::QcelpDecoder::new())),
        AV_CODEC_ID_SIPR => Some(Box::new(rustmpeg_codecs_audio::sipr::SiprDecoder::new())),
        AV_CODEC_ID_ATRAC1 => Some(Box::new(rustmpeg_codecs_audio::atrac1::Atrac1Decoder::new())),
        AV_CODEC_ID_AMR_NB => Some(Box::new(rustmpeg_codecs_audio::amrnb::AmrNbDecoder::new())),
        AV_CODEC_ID_G723_1 => Some(Box::new(rustmpeg_codecs_audio::g723_1::G723Decoder::new())),
        AV_CODEC_ID_APTX => Some(Box::new(rustmpeg_codecs_audio::aptx::AptxDecoder::new())),
        AV_CODEC_ID_APTX_HD => Some(Box::new(rustmpeg_codecs_audio::aptx::AptxDecoder::new())),
        AV_CODEC_ID_COMFORT_NOISE => Some(Box::new(rustmpeg_codecs_audio::cng::CngDecoder::new())),
        AV_CODEC_ID_DSD_MSBF => Some(Box::new(rustmpeg_codecs_audio::dsd::DsdDecoder::new())),
        AV_CODEC_ID_GSM => Some(Box::new(rustmpeg_codecs_audio::gsm::GsmDecoder::new())),
        AV_CODEC_ID_GSM_MS => Some(Box::new(rustmpeg_codecs_audio::gsm::GsmDecoder::new())),
        AV_CODEC_ID_ADPCM_G722 => Some(Box::new(rustmpeg_codecs_audio::g722::G722Decoder::new())),
        AV_CODEC_ID_SHORTEN => Some(Box::new(rustmpeg_codecs_audio::shorten::ShortenDecoder::new())),
        AV_CODEC_ID_MJPEG => Some(Box::new(rustmpeg_codecs_video::MjpegDecoder::new())),
        AV_CODEC_ID_SP5X => Some(Box::new(rustmpeg_codecs_video::sp5x::Sp5xDecoder::new())),
        AV_CODEC_ID_ESCAPE130 => Some(Box::new(rustmpeg_codecs_video::escape130::Escape130Decoder::new())),
        AV_CODEC_ID_MOTIONPIXELS => Some(Box::new(rustmpeg_codecs_video::motionpixels::MotionPixelsDecoder::new())),
        AV_CODEC_ID_XAN_WC4 => Some(Box::new(rustmpeg_codecs_video::xxan::XxanDecoder::new())),
        AV_CODEC_ID_AMV => Some(Box::new(rustmpeg_codecs_video::sp5x::Sp5xDecoder::new())),
        AV_CODEC_ID_UTVIDEO => Some(Box::new(rustmpeg_codecs_video::utvideo::UtvideoDecoder::new())),
        AV_CODEC_ID_HUFFYUV | AV_CODEC_ID_FFVHUFF | AV_CODEC_ID_HYMT => Some(Box::new(rustmpeg_codecs_video::huffyuv::HuffyuvDecoder::new(codec_id))),
        AV_CODEC_ID_QOI => Some(Box::new(rustmpeg_codecs_video::qoi::QoiDecoder::new())),
        AV_CODEC_ID_ALIAS_PIX => Some(Box::new(rustmpeg_codecs_video::aliaspix::AliasPixDecoder::new())),
        AV_CODEC_ID_MSRLE => Some(Box::new(rustmpeg_codecs_video::msrle::MsrleDecoder::new())),
        AV_CODEC_ID_MSZH | AV_CODEC_ID_ZLIB => Some(Box::new(rustmpeg_codecs_video::lcl::LclDecoder::new(codec_id))),
        AV_CODEC_ID_ADPCM_ADX => Some(Box::new(rustmpeg_codecs_audio::adx::AdxDecoder::new())),
        AV_CODEC_ID_DFPWM => Some(Box::new(rustmpeg_codecs_audio::dfpwm::DfpwmDecoder::new())),
        AV_CODEC_ID_R210 | AV_CODEC_ID_R10K | AV_CODEC_ID_AVRP => Some(Box::new(rustmpeg_codecs_video::r210::R210Decoder::new(codec_id))),
        AV_CODEC_ID_CLJR => Some(Box::new(rustmpeg_codecs_video::cljr::CljrDecoder::new())),
        AV_CODEC_ID_AVUI => Some(Box::new(rustmpeg_codecs_video::avui::AvuiDecoder::new())),
        AV_CODEC_ID_BITPACKED => Some(Box::new(rustmpeg_codecs_video::bitpacked::BitpackedDecoder::new())),
        AV_CODEC_ID_FITS => Some(Box::new(rustmpeg_codecs_video::fits::FitsDecoder::new())),
        AV_CODEC_ID_QOA => Some(Box::new(rustmpeg_codecs_audio::qoa::QoaDecoder::new())),
        AV_CODEC_ID_DVAUDIO => Some(Box::new(rustmpeg_codecs_audio::dvaudio::DvAudioDecoder::new())),
        AV_CODEC_ID_AMR_WB => Some(Box::new(rustmpeg_codecs_audio::amrwb::AmrWbDecoder::new())),
        AV_CODEC_ID_DST => Some(Box::new(rustmpeg_codecs_audio::dst::DstDecoder::new())),
        AV_CODEC_ID_TAK => Some(Box::new(rustmpeg_codecs_audio::tak::TakDecoder::new())),
        AV_CODEC_ID_KGV1 => Some(Box::new(rustmpeg_codecs_video::kgv1::Kgv1Decoder::new())),
        AV_CODEC_ID_LSCR => Some(Box::new(rustmpeg_codecs_video::lscr::LscrDecoder::new())),
        AV_CODEC_ID_ASV1 | AV_CODEC_ID_ASV2 => Some(Box::new(rustmpeg_codecs_video::asv::AsvDecoder::new(codec_id))),
        AV_CODEC_ID_JV => Some(Box::new(rustmpeg_codecs_video::jv::JvDecoder::new())),
        AV_CODEC_ID_GEM => Some(Box::new(rustmpeg_codecs_video::gem::GemDecoder::new())),
        AV_CODEC_ID_PICTOR => Some(Box::new(rustmpeg_codecs_video::pictor::PictorDecoder::new())),
        AV_CODEC_ID_ROQ => Some(Box::new(rustmpeg_codecs_video::roq::RoqDecoder::new())),
        AV_CODEC_ID_MDEC => Some(Box::new(rustmpeg_codecs_video::mdec::MdecDecoder::new())),
        AV_CODEC_ID_LEAD => Some(Box::new(rustmpeg_codecs_video::lead::LeadDecoder::new())),
        AV_CODEC_ID_8BPS => Some(Box::new(rustmpeg_codecs_video::eightbps::EightBpsDecoder::new())),
        AV_CODEC_ID_CDXL => Some(Box::new(rustmpeg_codecs_video::cdxl::CdxlDecoder::new())),
        AV_CODEC_ID_ANM => Some(Box::new(rustmpeg_codecs_video::anm::AnmDecoder::new())),
        AV_CODEC_ID_FLIC => Some(Box::new(rustmpeg_codecs_video::flic::FlicDecoder::new())),
        AV_CODEC_ID_CINEPAK => Some(Box::new(rustmpeg_codecs_video::cinepak::CinepakDecoder::new())),
        AV_CODEC_ID_LOCO => Some(Box::new(rustmpeg_codecs_video::loco::LocoDecoder::new())),
        AV_CODEC_ID_C93 => Some(Box::new(rustmpeg_codecs_video::c93::C93Decoder::new())),
        AV_CODEC_ID_DXA => Some(Box::new(rustmpeg_codecs_video::dxa::DxaDecoder::new())),
        AV_CODEC_ID_ESCAPE124 => Some(Box::new(rustmpeg_codecs_video::escape124::Escape124Decoder::new())),
        AV_CODEC_ID_TMV => Some(Box::new(rustmpeg_codecs_video::tmv::TmvDecoder::new())),
        AV_CODEC_ID_PTX => Some(Box::new(rustmpeg_codecs_video::ptx::PtxDecoder::new())),
        AV_CODEC_ID_AURA2 => Some(Box::new(rustmpeg_codecs_video::aura2::Aura2Decoder::new())),
        AV_CODEC_ID_BFI => Some(Box::new(rustmpeg_codecs_video::bfi::BfiDecoder::new())),
        AV_CODEC_ID_V210 => Some(Box::new(rustmpeg_codecs_video::v210::V210Decoder::new())),
        AV_CODEC_ID_RPZA => Some(Box::new(rustmpeg_codecs_video::rpza::RpzaDecoder::new())),
        AV_CODEC_ID_CDGRAPHICS => Some(Box::new(rustmpeg_codecs_video::cdg::CdgDecoder::new())),
        AV_CODEC_ID_RL2 => Some(Box::new(rustmpeg_codecs_video::rl2::Rl2Decoder::new())),
        AV_CODEC_ID_ULTI => Some(Box::new(rustmpeg_codecs_video::ulti::UltiDecoder::new())),
        AV_CODEC_ID_YOP => Some(Box::new(rustmpeg_codecs_video::yop::YopDecoder::new())),
        AV_CODEC_ID_DFA => Some(Box::new(rustmpeg_codecs_video::dfa::DfaDecoder::new())),
        AV_CODEC_ID_AVS => Some(Box::new(rustmpeg_codecs_video::avs::AvsDecoder::new())),
        AV_CODEC_ID_NUV => Some(Box::new(rustmpeg_codecs_video::nuv::NuvDecoder::new())),
        AV_CODEC_ID_ZMBV => Some(Box::new(rustmpeg_codecs_video::zmbv::ZmbvDecoder::new())),
        AV_CODEC_ID_PRORES => Some(Box::new(rustmpeg_codecs_video::prores::ProresDecoder::new())),
        AV_CODEC_ID_MAGICYUV => Some(Box::new(rustmpeg_codecs_video::magicyuv::MagicyuvDecoder::new())),
        AV_CODEC_ID_DXV => Some(Box::new(rustmpeg_codecs_video::dxv::DxvDecoder::new())),
        AV_CODEC_ID_FRAPS => Some(Box::new(rustmpeg_codecs_video::fraps::FrapsDecoder::new())),
        AV_CODEC_ID_TSCC => Some(Box::new(rustmpeg_codecs_video::tscc::TsccDecoder::new())),
        AV_CODEC_ID_LAGARITH => Some(Box::new(rustmpeg_codecs_video::lagarith::LagarithDecoder::new())),
        AV_CODEC_ID_DNXHD => Some(Box::new(rustmpeg_codecs_video::dnxhd::DnxhdDecoder::new())),
        AV_CODEC_ID_XAN_WC3 => Some(Box::new(rustmpeg_codecs_video::xan::XanDecoder::new())),
        AV_CODEC_ID_HNM4_VIDEO => Some(Box::new(rustmpeg_codecs_video::hnm4::Hnm4Decoder::new())),
        AV_CODEC_ID_VMDVIDEO => Some(Box::new(rustmpeg_codecs_video::vmd::VmdDecoder::new())),
        AV_CODEC_ID_INDEO3 => Some(Box::new(rustmpeg_codecs_video::indeo3::Indeo3Decoder::new())),
        AV_CODEC_ID_SMACKVIDEO => Some(Box::new(rustmpeg_codecs_video::smacker::SmackerDecoder::new())),
        AV_CODEC_ID_FFV1 => Some(Box::new(rustmpeg_codecs_video::ffv1dec::Ffv1Decoder::new())),
        AV_CODEC_ID_4XM => Some(Box::new(rustmpeg_codecs_video::fourxm::FourXDecoder::new())),
        AV_CODEC_ID_HAP => Some(Box::new(rustmpeg_codecs_video::hap::HapDecoder::new())),
        AV_CODEC_ID_012V => Some(Box::new(rustmpeg_codecs_video::zero12v::Zero12vDecoder::new())),
        AV_CODEC_ID_TSCC2 => Some(Box::new(rustmpeg_codecs_video::tscc2::Tscc2Decoder::new())),
        AV_CODEC_ID_BINKVIDEO => Some(Box::new(rustmpeg_codecs_video::bink::BinkDecoder::new())),
        AV_CODEC_ID_AASC => Some(Box::new(rustmpeg_codecs_video::aasc::AascDecoder::new())),
        AV_CODEC_ID_WNV1 => Some(Box::new(rustmpeg_codecs_video::wnv1::Wnv1Decoder::new())),
        AV_CODEC_ID_ZEROCODEC => Some(Box::new(rustmpeg_codecs_video::zerocodec::ZeroCodecDecoder::new())),
        AV_CODEC_ID_MMVIDEO => Some(Box::new(rustmpeg_codecs_video::mmvideo::MmVideoDecoder::new())),
        AV_CODEC_ID_MSS1 => Some(Box::new(rustmpeg_codecs_video::mss1::Mss1Decoder::new())),
        AV_CODEC_ID_BINTEXT => Some(Box::new(rustmpeg_codecs_video::bintext::BinTextDecoder::new())),
        AV_CODEC_ID_XBIN => Some(Box::new(rustmpeg_codecs_video::bintext::BinTextDecoder::new())),
        AV_CODEC_ID_IDF => Some(Box::new(rustmpeg_codecs_video::bintext::BinTextDecoder::new())),
        AV_CODEC_ID_SCREENPRESSO => Some(Box::new(rustmpeg_codecs_video::screenpresso::ScreenpressoDecoder::new())),
        AV_CODEC_ID_PGX => Some(Box::new(rustmpeg_codecs_video::pgx::PgxDecoder::new())),
        AV_CODEC_ID_RADIANCE_HDR => Some(Box::new(rustmpeg_codecs_video::hdr::HdrDecoder::new())),
        AV_CODEC_ID_MXPEG => Some(Box::new(rustmpeg_codecs_video::mxpeg::MxpegDecoder::new())),
        AV_CODEC_ID_MSP2 => Some(Box::new(rustmpeg_codecs_video::msp2::Msp2Decoder::new())),
        AV_CODEC_ID_VMIX => Some(Box::new(rustmpeg_codecs_video::vmix::VmixDecoder::new())),
        AV_CODEC_ID_EIA_608 => Some(Box::new(rustmpeg_codecs_video::subtitles::CcDecoder::new())),
        AV_CODEC_ID_TEXT => Some(Box::new(rustmpeg_codecs_video::subtitles::TextFamilyDecoder::new())),
        AV_CODEC_ID_VPLAYER => Some(Box::new(rustmpeg_codecs_video::subtitles::TextFamilyDecoder::with_id(AV_CODEC_ID_VPLAYER))),
        AV_CODEC_ID_STL => Some(Box::new(rustmpeg_codecs_video::subtitles::TextFamilyDecoder::with_id(AV_CODEC_ID_STL))),
        AV_CODEC_ID_PJS => Some(Box::new(rustmpeg_codecs_video::subtitles::TextFamilyDecoder::with_id(AV_CODEC_ID_PJS))),
        AV_CODEC_ID_SUBVIEWER1 => Some(Box::new(rustmpeg_codecs_video::subtitles::TextFamilyDecoder::with_id(AV_CODEC_ID_SUBVIEWER1))),
        AV_CODEC_ID_HDMV_PGS_SUBTITLE => Some(Box::new(rustmpeg_codecs_video::pgssub::PgsSubDecoder::new())),
        AV_CODEC_ID_DVB_SUBTITLE => Some(Box::new(rustmpeg_codecs_video::dvbsub::DvbSubDecoder::new())),
        AV_CODEC_ID_DVD_SUBTITLE => Some(Box::new(rustmpeg_codecs_video::dvdsub::DvdSubDecoder::new())),
        AV_CODEC_ID_MOV_TEXT => Some(Box::new(rustmpeg_codecs_video::movtext::MovTextDecoder::new())),
        AV_CODEC_ID_XSUB => Some(Box::new(rustmpeg_codecs_video::xsub::XsubDecoder::new())),
        AV_CODEC_ID_YUV4 => Some(Box::new(rustmpeg_codecs_video::yuv4dec::Yuv4Decoder::new())),
        AV_CODEC_ID_PDV => Some(Box::new(rustmpeg_codecs_video::pdvdec::PdvDecoder::new())),
        AV_CODEC_ID_DDS => Some(Box::new(rustmpeg_codecs_video::dds::DdsDecoder::new())),
        AV_CODEC_ID_VMNC => Some(Box::new(rustmpeg_codecs_video::vmnc::VmncDecoder::new())),
        AV_CODEC_ID_TDSC => Some(Box::new(rustmpeg_codecs_video::tdsc::TdscDecoder::new())),
        AV_CODEC_ID_TARGA => Some(Box::new(rustmpeg_codecs_video::targa::TargaDecoder::new())),
        AV_CODEC_ID_XPM => Some(Box::new(rustmpeg_codecs_video::xpm::XpmDecoder::new())),
        AV_CODEC_ID_ASS => Some(Box::new(rustmpeg_codecs_video::subtitles::AssSubtitleDecoder::new())),
        AV_CODEC_ID_SUBVIEWER => Some(Box::new(rustmpeg_codecs_video::subtitles::SubViewerDecoder::new())),
        AV_CODEC_ID_REALTEXT => Some(Box::new(rustmpeg_codecs_video::subtitles::RealTextDecoder::new())),
        AV_CODEC_ID_MPL2 => Some(Box::new(rustmpeg_codecs_video::subtitles::Mpl2Decoder::new())),
        AV_CODEC_ID_SUBRIP => Some(Box::new(rustmpeg_codecs_video::subtitles::SrtSubtitleDecoder::new())),
        AV_CODEC_ID_MICRODVD => Some(Box::new(rustmpeg_codecs_video::subtitles::MicroDvdDecoder::new())),
        AV_CODEC_ID_WEBVTT => Some(Box::new(rustmpeg_codecs_video::subtitles::WebVttDecoder::new())),
        AV_CODEC_ID_JACOSUB => Some(Box::new(rustmpeg_codecs_video::subtitles::JacoSubDecoder::new())),
        AV_CODEC_ID_SAMI => Some(Box::new(rustmpeg_codecs_video::subtitles::SamiDecoder::new())),
        AV_CODEC_ID_CLEARVIDEO => Some(Box::new(rustmpeg_codecs_video::clearvideo::ClearVideoDecoder::new())),
        AV_CODEC_ID_INTERPLAY_VIDEO => Some(Box::new(rustmpeg_codecs_video::interplay::InterplayDecoder::new())),
        AV_CODEC_ID_TARGA_Y216 => Some(Box::new(rustmpeg_codecs_video::y216::Y216Decoder::new())),
        AV_CODEC_ID_Y41P => Some(Box::new(rustmpeg_codecs_video::y41p::Y41pDecoder::new())),
        AV_CODEC_ID_AVRN => Some(Box::new(rustmpeg_codecs_video::avrn::AvrnDecoder::new())),
        AV_CODEC_ID_SGIRLE => Some(Box::new(rustmpeg_codecs_video::sgirle::SgiRleDecoder::new())),
        AV_CODEC_ID_BETHSOFTVID => Some(Box::new(rustmpeg_codecs_video::bethsoft::BethsoftDecoder::new())),
        AV_CODEC_ID_FLASHSV => Some(Box::new(rustmpeg_codecs_video::flashsv::FlashSvDecoder::new())),
        AV_CODEC_ID_FLASHSV2 => Some(Box::new(rustmpeg_codecs_video::flashsv::FlashSvDecoder::new_v2())),
        AV_CODEC_ID_INDEO2 => Some(Box::new(rustmpeg_codecs_video::indeo2::Indeo2Decoder::new())),
        AV_CODEC_ID_INDEO4 => Some(Box::new(rustmpeg_codecs_video::indeo4::Indeo4Decoder::new())),
        AV_CODEC_ID_INDEO5 => Some(Box::new(rustmpeg_codecs_video::indeo5::Indeo5Decoder::new())),
        AV_CODEC_ID_RAWVIDEO => Some(Box::new(rustmpeg_codecs_video::RawvideoDecoder::new())),
        AV_CODEC_ID_APE => Some(Box::new(rustmpeg_codecs_audio::ApeDecoder::new())),
        AV_CODEC_ID_VORBIS => Some(Box::new(rustmpeg_codecs_audio::vorbis::VorbisDecoder::new())),
        AV_CODEC_ID_WMAV1 | AV_CODEC_ID_WMAV2 => {
            Some(Box::new(rustmpeg_codecs_audio::wma::WmaDecoder::new()))
        }
        AV_CODEC_ID_DTS => Some(Box::new(rustmpeg_codecs_audio::dca::DcaDecoder::new())),
        AV_CODEC_ID_H263 | AV_CODEC_ID_H263P => {
            Some(Box::new(rustmpeg_codecs_video::h263::H263Decoder::new()))
        }
        AV_CODEC_ID_H261 => Some(Box::new(rustmpeg_codecs_video::h261::H261Decoder::new())),
        AV_CODEC_ID_JPEG2000 => Some(Box::new(rustmpeg_codecs_image::jpeg2000::Jpeg2000Decoder::new())),
        AV_CODEC_ID_MPEG1VIDEO | AV_CODEC_ID_MPEG2VIDEO => {
            Some(Box::new(rustmpeg_codecs_video::mpeg12::Mpeg12Decoder::new()))
        }
        AV_CODEC_ID_MPEG4 => Some(Box::new(rustmpeg_codecs_video::mpeg4::Mpeg4Decoder::new())),
        AV_CODEC_ID_WMAPRO => Some(Box::new(rustmpeg_codecs_audio::wmapro::WmaProDecoder::new())),
        AV_CODEC_ID_ALAC => Some(Box::new(rustmpeg_codecs_audio::alac::AlacDecoder::new())),
        AV_CODEC_ID_SPEEDHQ => Some(Box::new(rustmpeg_codecs_video::speedhq::SpeedHqDecoder::new())),
        AV_CODEC_ID_JPEGLS => Some(Box::new(rustmpeg_codecs_video::jpegls::JpegLsDecoder::new())),
        AV_CODEC_ID_EXR => Some(Box::new(rustmpeg_codecs_image::exr::ExrDecoder::new())),
        AV_CODEC_ID_TIFF => Some(Box::new(rustmpeg_codecs_image::tiff::TiffDecoder::new())),
        AV_CODEC_ID_THEORA | AV_CODEC_ID_VP3 | AV_CODEC_ID_VP4 => {
            Some(Box::new(rustmpeg_codecs_video::vp3::Vp3Decoder::new()))
        }
        AV_CODEC_ID_MLP | AV_CODEC_ID_TRUEHD => {
            Some(Box::new(rustmpeg_codecs_audio::mlp::MlpDecoder::new()))
        }
        _ => None,
    }
}

fn drain_frames(
    dec: &mut Box<dyn rustmpeg_codec_core::traits::Decoder>,
    records: &mut Vec<ffprobe_fmt::FrameRecord>,
    stream_index: i32,
    last: Option<(i64, i64, i64, i64, i64, i32, usize)>,
) {
    use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
    loop {
        match dec.receive_frame() {
            Ok(fr) => {
                let (pts, dts, pdur, pos, size, key, seq) = last.unwrap_or((AV_NOPTS_VALUE, AV_NOPTS_VALUE, AV_NOPTS_VALUE, -1, 0, 1, usize::MAX));
                records.push(ffprobe_fmt::FrameRecord {
                    frame: fr,
                    stream_index,
                    pkt_pts: pts,
                    pkt_dts: dts,
                    pkt_duration: pdur,
                    pkt_seq: seq,
                    pkt_pos: pos,
                    pkt_size: size,
                    key_frame: key,
                });
            }
            Err(e) if e == AVERROR_EAGAIN => break,
            Err(_) => break,
        }
    }
}

/// Second demux pass collecting real packets, then decode each stream
/// with the shared decoder factory (for `-show_frames`).
fn collect_frames(
    data: &[u8],
    ctx: &AVFormatContext,
    is_mp4: bool,
    is_mkv: bool,
    is_wav: bool,
    _is_flac: bool,
    is_ac3: bool,
    is_mp3: bool,
    is_tta: bool,
    is_g726: bool,
    g726_code_size: i32,
    g726_sample_rate: i32,
    g726_le: bool,
    is_wv: bool,
    is_g722: bool,
    is_shn: bool,
    is_avi: bool,
) -> Vec<ffprobe_fmt::FrameRecord> {
    use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
    use rustmpeg_format_core::context::InputFormat as _;
    let mut raw: Vec<AVPacket> = Vec::new();
    let mut sctx = AVFormatContext::new("probe-frames");
    let mut io = MemoryIo::from_slice(data);
    let ok = if is_mp4 {
        let mut d = rustmpeg_formats_mp4::MovDemuxer::new();
        match d.read_header(&mut sctx, &mut io) {
            Ok(()) => loop {
                match d.read_packet(&mut sctx, &mut io) {
                    Ok(p) => raw.push(p),
                    Err(_) => break,
                }
            },
            Err(_) => {}
        }
        true
    } else if is_mkv {
        let mut d = rustmpeg_formats_matroska::MatroskaDemuxer::new();
        match d.read_header(&mut sctx, &mut io) {
            Ok(()) => loop {
                match d.read_packet(&mut sctx, &mut io) {
                    Ok(p) => raw.push(p),
                    Err(_) => break,
                }
            },
            Err(_) => {}
        }
        true
    } else if is_wav {
        let mut d = WavDemuxer::new();
        match d.read_header(&mut sctx, &mut io) {
            Ok(()) => loop {
                match d.read_packet(&mut sctx, &mut io) {
                    Ok(p) => raw.push(p),
                    Err(_) => break,
                }
            },
            Err(_) => {}
        }
        true
    } else if is_ac3 {
        let mut d = rustmpeg_formats_ac3::Ac3Demuxer::new();
        match d.read_header(&mut sctx, &mut io) {
            Ok(()) => loop {
                match d.read_packet(&mut sctx, &mut io) {
                    Ok(p) => raw.push(p),
                    Err(_) => break,
                }
            },
            Err(_) => {}
        }
        true
    } else if is_mp3 {
        let mut d = rustmpeg_formats_mp3::Mp3Demuxer::new();
        match d.read_header(&mut sctx, &mut io) {
            Ok(()) => loop {
                match d.read_packet(&mut sctx, &mut io) {
                    Ok(p) => raw.push(p),
                    Err(_) => break,
                }
            },
            Err(_) => {}
        }
        true
    } else if is_tta {
        let mut d = rustmpeg_formats_tta::TtaDemuxer::new();
        match d.read_header(&mut sctx, &mut io) {
            Ok(()) => loop {
                match d.read_packet(&mut sctx, &mut io) {
                    Ok(p) => raw.push(p),
                    Err(_) => break,
                }
            },
            Err(_) => {}
        }
        true
    } else if is_g726 {
        let mut d = rustmpeg_formats_raw::G726Demuxer::new(g726_code_size, g726_sample_rate, g726_le);
        match d.read_header(&mut sctx, &mut io) {
            Ok(()) => loop {
                match d.read_packet(&mut sctx, &mut io) {
                    Ok(p) => raw.push(p),
                    Err(_) => break,
                }
            },
            Err(_) => {}
        }
        true
    } else if is_wv {
        let mut d = rustmpeg_formats_wavpack::WavpackDemuxer::new();
        match d.read_header(&mut sctx, &mut io) {
            Ok(()) => loop {
                match d.read_packet(&mut sctx, &mut io) {
                    Ok(p) => raw.push(p),
                    Err(_) => break,
                }
            },
            Err(_) => {}
        }
        true
    } else if is_g722 {
        let mut d = rustmpeg_formats_raw::G722Demuxer::new();
        match d.read_header(&mut sctx, &mut io) {
            Ok(()) => loop {
                match d.read_packet(&mut sctx, &mut io) {
                    Ok(p) => raw.push(p),
                    Err(_) => break,
                }
            },
            Err(_) => {}
        }
        true
    } else if is_shn {
        let mut d = rustmpeg_formats_raw::ShortenDemuxer::new();
        match d.read_header(&mut sctx, &mut io) {
            Ok(()) => loop {
                match d.read_packet(&mut sctx, &mut io) {
                    Ok(p) => raw.push(p),
                    Err(_) => break,
                }
            },
            Err(_) => {}
        }
        true
    } else if is_avi {
        let mut d = rustmpeg_formats_avi::AviDemuxer::new();
        match d.read_header(&mut sctx, &mut io) {
            Ok(()) => loop {
                match d.read_packet(&mut sctx, &mut io) {
                    Ok(p) => raw.push(p),
                    Err(_) => break,
                }
            },
            Err(_) => {}
        }
        true
    } else {
        let mut d = rustmpeg_formats_flac::FlacDemuxer::new();
        match d.read_header(&mut sctx, &mut io) {
            Ok(()) => loop {
                match d.read_packet(&mut sctx, &mut io) {
                    Ok(p) => raw.push(p),
                    Err(_) => break,
                }
            },
            Err(_) => {}
        }
        true
    };
    if !ok {
        return Vec::new();
    }
    let mut records: Vec<ffprobe_fmt::FrameRecord> = Vec::new();
    for st in &ctx.streams {
        let Some(mut dec) = make_frame_decoder(st.codecpar.codec_id) else {
            continue;
        };
        if dec.open(&st.codecpar).is_err() {
            continue;
        }
        let mut last: Option<(i64, i64, i64, i64, i64, i32, usize)> = None; // (pts, dts, pkt_dur, pos, size, key, seq)
        for (seq, p) in raw.iter().enumerate().filter(|(_, p)| p.stream_index == st.index) {
            last = Some((p.pts, p.dts, p.duration, p.pos, p.size() as i64, if p.flags & rustmpeg_util::pkt_flag::KEY != 0 { 1 } else { 0 }, seq));
            if dec.send_packet(Some(p)).is_err() {
                continue;
            }
            drain_frames(&mut dec, &mut records, st.index, last);
        }
        let _ = dec.send_packet(None);
        drain_frames(&mut dec, &mut records, st.index, last);
    }
    // Priming/trailing trim (e.g. MP3 LAME gapless): upstream decoders
    // apply skip_samples, so first/last frames shrink and timestamps
    // shift by the skipped amount.
    for st in &ctx.streams {
        let lead = st.codecpar.initial_padding;
        let trail = st.codecpar.trailing_padding;
        if lead <= 0 && trail <= 0 {
            continue;
        }
        let sr = st.codecpar.sample_rate.max(1) as i128;
        let to_tb = |samples: i64| -> i64 {
            // ticks = samples * tb.den / (sr * tb.num)
            let den = i128::from(st.time_base.den.max(1));
            let num = i128::from(st.time_base.num.max(1));
            (samples as i128 * den / (sr * num)) as i64
        };
        let mut idxs: Vec<usize> = records
            .iter()
            .enumerate()
            .filter(|(_, r)| r.stream_index == st.index)
            .map(|(i, _)| i)
            .collect();
        if idxs.is_empty() {
            continue;
        }
        let first = idxs[0];
        let last = *idxs.last().unwrap();
        if lead > 0 {
            let r = &mut records[first];
            trim_frame_front(&mut r.frame, lead);
            if r.pkt_pts != AV_NOPTS_VALUE {
                r.pkt_pts += to_tb(i64::from(lead));
            }
            if r.pkt_dts != AV_NOPTS_VALUE {
                r.pkt_dts += to_tb(i64::from(lead));
            }
            r.pkt_duration = to_tb(i64::from(r.frame.nb_samples));
        }
        if trail > 0 {
            let r = &mut records[last];
            let n = trail.min(r.frame.nb_samples);
            r.frame.nb_samples -= n;
            r.pkt_duration = to_tb(i64::from(r.frame.nb_samples));
        }
        idxs.clear();
    }
    records
}

/// Drop `n` samples from the front of an audio frame (offset bump).
fn trim_frame_front(f: &mut rustmpeg_util::AVFrame, n: i32) {
    let n = n.min(f.nb_samples);
    if n <= 0 {
        return;
    }
    let bps = rustmpeg_util::av_get_bytes_per_sample(f.format).max(1) as usize;
    let planar = rustmpeg_util::av_sample_fmt_is_planar(f.format);
    let nch = f.channels.max(1) as usize;
    for p in 0..8 {
        if f.buf[p].is_some() {
            f.data_offset[p] += n as usize * bps * if planar { 1 } else { nch };
        }
    }
    f.nb_samples -= n;
}

/// Fill avg/r_frame_rate and bit_rate from drained packet statistics
/// (upstream: avformat_find_stream_info estimation), only where unset.
fn estimate_stream_fields(ctx: &mut AVFormatContext, packets: &[PacketInfo]) {
    for st in ctx.streams.iter_mut() {
        let mine: Vec<&PacketInfo> = packets
            .iter()
            .filter(|p| p.stream_index == st.index)
            .collect();
        if mine.is_empty() {
            continue;
        }
        let dur_sec = {
            let d = st.duration_timebase();
            let f = ctx.duration;
            let v = if d != AV_NOPTS_VALUE && d > 0 {
                d as f64 / 1_000_000.0
            } else if f != AV_NOPTS_VALUE && f > 0 {
                f as f64 / 1_000_000.0
            } else {
                0.0
            };
            v
        };
        if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
            if (st.avg_frame_rate.num == 0 || st.avg_frame_rate.den == 0) && dur_sec > 0.0 {
                let (r, _) = AVRational::reduce(
                    mine.len() as i64 * 1_000_000,
                    (dur_sec * 1_000_000.0) as i64,
                    i64::from(i32::MAX),
                );
                st.avg_frame_rate = r;
            }
            if st.r_frame_rate.num == 0 || st.r_frame_rate.den == 0 {
                st.r_frame_rate = st.avg_frame_rate;
            }
        }
        // Upstream estimates stream bit_rate only for MOV-family inputs;
        // FLAC/TTA/MP3-parsed streams report N/A when unset.
        let is_mov = ctx.format_name.starts_with("mov") || ctx.format_name.starts_with("mp4");
        if st.codecpar.bit_rate == 0 && dur_sec > 0.0 && is_mov {
            let total_bytes: i64 = mine.iter().map(|p| p.size as i64).sum();
            st.codecpar.bit_rate = (total_bytes as f64 * 8.0 / dur_sec) as i64;
        }
    }
}

fn print_banner(url: &str, ctx: &AVFormatContext, file_size: u64, format_tags: &[(String, String)], stream_tags: &[Vec<(String, String)>]) {
    eprintln!("Input #0, {}, from '{}':", ctx.format_name, url);
    if !format_tags.is_empty() {
        eprintln!("  Metadata:");
        for (k2, v) in format_tags {
            eprintln!("    {:<16}: {}", k2, v);
        }
    }
    let bitrate = ffprobe_fmt::format_bit_rate(ctx, file_size)
        .filter(|b| *b > 0)
        .or_else(|| {
            ctx.streams
                .first()
                .and_then(|s| if s.codecpar.bit_rate > 0 { Some(s.codecpar.bit_rate) } else { None })
        });
    let bitrate_part = match bitrate {
        Some(b) => format!("{} kb/s", b / 1000),
        None => "N/A".to_string(),
    };
    let start_part = if ctx.start_time != AV_NOPTS_VALUE && ctx.format_name != "wav" {
        format!(", start: {:.6}", ctx.start_time as f64 / 1_000_000.0)
    } else {
        String::new()
    };
    eprintln!("  Duration: {}{}, bitrate: {}", fmt_duration_h(&ctx), start_part, bitrate_part);
    let show_ids = ctx.format_name.starts_with("mov");
    for (i, st) in ctx.streams.iter().enumerate() {
        let id_part = if show_ids {
            format!("[{:#x}]", st.id)
        } else {
            String::new()
        };
        let lang_part = match st.metadata.iter().find(|(k, _)| k == "language") {
            Some((_, v)) => format!("({})", v),
            None => String::new(),
        };
        eprintln!(
            "  Stream #0:{}{}{}: {}: {}",
            i,
            id_part,
            lang_part,
            banner_media_name(st.codecpar.codec_type),
            stream_desc(st)
        );
        // Per-stream metadata block (upstream dump_metadata, indent 4,
        // language key excluded from the block listing). Extractor tags
        // (MP4/MKV) take precedence over demuxer metadata.
        let extra_tags: &[(String, String)] = stream_tags.get(i).map_or(&[], |v| v.as_slice());
        let visible: Vec<&(String, String)> = if !extra_tags.is_empty() {
            extra_tags.iter().filter(|(k, _)| k != "language").collect()
        } else {
            st.metadata.iter().filter(|(k, _)| k != "language").collect()
        };
        if !visible.is_empty() {
            eprintln!("    Metadata:");
            for (k2, v) in visible {
                eprintln!("      {:<16}: {}", k2, v);
            }
        }
    }
}

fn banner_media_name(t: i32) -> &'static str {
    match t {
        AVMEDIA_TYPE_VIDEO => "Video",
        AVMEDIA_TYPE_AUDIO => "Audio",
        AVMEDIA_TYPE_SUBTITLE => "Subtitle",
        AVMEDIA_TYPE_ATTACHMENT => "Attachment",
        _ => "Data",
    }
}

fn stream_desc(st: &rustmpeg_format_core::context::AVStream) -> String {
    let p = &st.codecpar;
    if p.codec_type == AVMEDIA_TYPE_AUDIO {
        let name = ffprobe_fmt::codec_name(p.codec_id);
        // fourcc bracket only when a nonzero codec tag exists (upstream
        // print_stream); tag bytes display reversed ([1][0][0][0] for 0x0001)
        let tag_part = if p.codec_tag != 0 {
            format!(" ({} / 0x{:04X})", fourcc_make_string(p.codec_tag), p.codec_tag)
        } else {
            String::new()
        };
        let ch_desc = channel_layout_name(p.ch_layout.mask, p.ch_layout.nb_channels);
        let br_part = if p.bit_rate > 0 {
            format!(", {} kb/s", p.bit_rate / 1000)
        } else {
            String::new()
        };
        let bps_part = {
            let fmt_bps = rustmpeg_util::av_get_bytes_per_sample(p.format) * 8;
            if p.bits_per_raw_sample > 0 && p.bits_per_raw_sample != fmt_bps {
                format!(" ({} bit)", p.bits_per_raw_sample)
            } else {
                String::new()
            }
        };
        // avcodec_string: decoder name in parens when it differs from the
        // codec descriptor name (e.g. mp3 -> mp3float on float builds).
        let dec_part = match p.codec_id {
            AV_CODEC_ID_MP3 | AV_CODEC_ID_MP2 | AV_CODEC_ID_MP1 => " (mp3float)",
            AV_CODEC_ID_ADPCM_G726 => " (g726)",
            AV_CODEC_ID_ADPCM_G726LE => " (g726le)",
            AV_CODEC_ID_ADPCM_G722 => " (g722)",
            _ => "",
        };
        // dump_stream_format: ", start %.6f" when start_time set and nonzero.
        let start_part = if st.start_time != AV_NOPTS_VALUE && st.start_time != 0 && st.time_base.den != 0 && st.time_base.num != 0 {
            let secs = f64::from(st.time_base.num) / f64::from(st.time_base.den) * st.start_time as f64;
            format!(", start {secs:.6}")
        } else {
            String::new()
        };
        format!(
            "{}{}{}, {} Hz, {}, {}{}{}{}",
            name,
            dec_part,
            tag_part,
            p.sample_rate,
            ch_desc,
            sample_fmt_name(p.format),
            bps_part,
            br_part,
            start_part
        )
    } else if p.codec_type == AVMEDIA_TYPE_VIDEO {
        // avcodec_string video branch + dump_stream_format fps/tbr/tbn
        let name = ffprobe_fmt::codec_name(p.codec_id);
        let profile_part = match profile_name(p.codec_id, p.profile) {
            Some(pr) => format!(" ({})", pr),
            None => String::new(),
        };
        let tag_part = if p.codec_tag != 0 {
            format!(" ({} / 0x{:04X})", fourcc_make_string(p.codec_tag), p.codec_tag)
        } else {
            String::new()
        };
        let pix = if p.format < 0 {
            "none".to_string()
        } else {
            pix_fmt_short(p.format)
        };
        // avcodec_string parenthetical: [range, ] [cs/pri/trc | cs, ]
        // [field_order] — one paren group, comma-separated.
        let mut paren_parts: Vec<String> = Vec::new();
        if p.color_range != 0 {
            paren_parts.push(ffprobe_fmt::color_range_str_pub(p.color_range).to_string());
        }
        if p.color_space != 2 || (p.color_primaries != 2 && p.color_primaries != 0) || (p.color_trc != 2 && p.color_trc != 0) {
            let col = ffprobe_fmt::color_space_str_pub(p.color_space);
            let pri = ffprobe_fmt::color_primaries_str_pub(p.color_primaries);
            let trc = ffprobe_fmt::color_transfer_str_pub(p.color_trc);
            if col != pri || col != trc {
                paren_parts.push(format!("{col}/{pri}/{trc}"));
            } else if col != "unknown" {
                paren_parts.push(col.to_string());
            }
        }
        match p.field_order {
            1 => paren_parts.push("progressive".to_string()),
            2 => paren_parts.push("top first".to_string()),
            3 => paren_parts.push("bottom first".to_string()),
            4 => paren_parts.push("top coded first (swapped)".to_string()),
            5 => paren_parts.push("bottom coded first (swapped)".to_string()),
            _ => {}
        }
        let paren_part = if paren_parts.is_empty() {
            String::new()
        } else {
            format!("({})", paren_parts.join(", "))
        };
        let mut out = format!(
            "{}{}{}, {}{}",
            name, profile_part, tag_part, pix, paren_part
        );
        if p.width > 0 {
            out.push_str(&format!(", {}x{}", p.width, p.height));
            // avcodec_string bracket form when codecpar SAR is set;
            // dump.c comma form when only the stream SAR guess exists.
            let (sar, bracket) = if p.sample_aspect_ratio.num > 0 {
                (p.sample_aspect_ratio, true)
            } else if st.sample_aspect_ratio.num > 0 {
                (st.sample_aspect_ratio, false)
            } else {
                (p.sample_aspect_ratio, true)
            };
            if sar.num > 0 && sar.den > 0 {
                let (dn, dd, _) = rustmpeg_util::av_reduce(
                    p.width as i64 * sar.num as i64,
                    p.height as i64 * sar.den as i64,
                    1024 * 1024,
                );
                if bracket {
                    out.push_str(&format!(
                        " [SAR {}:{} DAR {}:{}]",
                        sar.num, sar.den, dn, dd
                    ));
                } else {
                    out.push_str(&format!(
                        ", SAR {}:{} DAR {}:{}",
                        sar.num, sar.den, dn, dd
                    ));
                }
            }
        }
        if p.bit_rate > 0 {
            out.push_str(&format!(", {} kb/s", p.bit_rate / 1000));
        }
        // fps / tbr / tbn (dump_stream_format print_fps)
        let fps_ok = st.avg_frame_rate.num != 0 && st.avg_frame_rate.den != 0;
        let tbr_ok = st.r_frame_rate.num != 0 && st.r_frame_rate.den != 0;
        let tbn_ok = st.time_base.num != 0 && st.time_base.den != 0;
        let mut parts: Vec<String> = Vec::new();
        if fps_ok {
            parts.push(print_fps(rational_to_double(st.avg_frame_rate), "fps"));
        }
        if tbr_ok {
            parts.push(print_fps(rational_to_double(st.r_frame_rate), "tbr"));
        }
        if tbn_ok {
            parts.push(print_fps(1.0 / rational_to_double(st.time_base), "tbn"));
        }
        if !parts.is_empty() {
            out.push_str(", ");
            out.push_str(&parts.join(", "));
        }
        if st.disposition & 1 != 0 {
            out.push_str(" (default)");
        }
        out
    } else {
        ffprobe_fmt::codec_name(p.codec_id).to_string()
    }
}

/// `print_fps` (libavformat/dump.c): lrint(d*100) tiered formatting.
fn print_fps(d: f64, postfix: &str) -> String {
    let v = (d * 100.0).round() as i64;
    if v == 0 {
        format!("{:.4} {}", d, postfix)
    } else if v % 100 != 0 {
        format!("{:.2} {}", d, postfix)
    } else if v % (100 * 1000) != 0 {
        format!("{:.0} {}", d, postfix)
    } else {
        format!("{:.0}k {}", d / 1000.0, postfix)
    }
}

fn rational_to_double(q: AVRational) -> f64 {
    if q.den == 0 {
        0.0
    } else {
        q.num as f64 / q.den as f64
    }
}

/// `avcodec_profile_name` subset for common codecs (unknown -> None).
fn profile_name(codec_id: i32, profile: i32) -> Option<&'static str> {
    match (codec_id, profile) {
        (AV_CODEC_ID_H264, 66) => Some("Baseline"),
        (AV_CODEC_ID_H264, 77) => Some("Main"),
        (AV_CODEC_ID_H264, 88) => Some("Extended"),
        (AV_CODEC_ID_H264, 100) => Some("High"),
        (AV_CODEC_ID_H264, 110) => Some("High 10"),
        (AV_CODEC_ID_H264, 122) => Some("High 4:2:2"),
        (AV_CODEC_ID_H264, 244) => Some("High 4:4:4 Predictive"),
        (AV_CODEC_ID_HEVC, 1) => Some("Main"),
        (AV_CODEC_ID_HEVC, 2) => Some("Main 10"),
        (AV_CODEC_ID_MPEG4, 0) => Some("Simple Profile"),
        (AV_CODEC_ID_MPEG4, 1) => Some("Simple Scalable Profile"),
        (AV_CODEC_ID_MPEG4, 2) => Some("Main Profile"),
        (AV_CODEC_ID_MPEG4, 3) => Some("Main Scalable Profile"),
        (AV_CODEC_ID_MPEG4, 4) => Some("Advanced Simple Profile"),
        (AV_CODEC_ID_AAC, 1) => Some("LC"),
        (AV_CODEC_ID_AAC, 28) => Some("HE-AAC"),
        (AV_CODEC_ID_MJPEG, 0) => None,
        _ => None,
    }
}

/// `av_fourcc_make_string` (libavutil/utils.c): printable bytes as chars,
/// others as `[<decimal>]`, low byte first.
fn fourcc_make_string(mut fourcc: u32) -> String {
    let mut out = String::new();
    for _ in 0..4 {
        let c = (fourcc & 0xFF) as i32;
        let printable = (c >= b'0' as i32 && c <= b'9' as i32)
            || (c >= b'a' as i32 && c <= b'z' as i32)
            || (c >= b'A' as i32 && c <= b'Z' as i32)
            || (c != 0 && matches!(c as u8, b'.' | b' ' | b'-' | b'_'));
        if printable {
            out.push(c as u8 as char);
        } else {
            out.push_str(&format!("[{}]", c));
        }
        fourcc >>= 8;
    }
    out
}

/// `av_channel_layout_describe` name subset for the standard layouts;
/// falls back to "{nb} channels" like upstream for unknown masks.
fn channel_layout_name(mask: u64, nb: i32) -> String {
    let name = match (mask, nb) {
        (0x4, 1) => Some("mono"),
        (0x3, 2) => Some("stereo"),
        (0x7, 3) => Some("3.0"),
        (0x33, 4) => Some("4.0"),
        (0x37, 5) => Some("5.0"),
        (0x3F, 6) => Some("5.1"),
        (0x13F, 7) => Some("6.1"),
        (0x63F, 8) => Some("7.1"),
        _ => None,
    };
    match name {
        Some(n) => n.to_string(),
        None => format!("{} channels", nb),
    }
}


fn sample_fmt_name(fmt: i32) -> String {
    av_get_sample_fmt_name(fmt).unwrap_or("unknown").to_string()
}

fn pix_fmt_short(fmt: i32) -> String {
    av_pix_fmt_name(fmt).unwrap_or("unknown").to_string()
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

    #[test]
    fn json_escaping_and_csv_quoting_of_comma_values() {
        // JSON: quotes/backslashes/control chars are escaped, commas are not.
        assert_eq!(ffprobe_fmt::json_escape("a,\"b\"\\c\nd"), "a,\\\"b\\\"\\\\c\\nd");
        assert!(ffprobe_fmt::json_escape("x\u{2}y") == "x\\u0002y");
        // CSV: a value containing commas must be wrapped in double quotes
        // (this is what keeps `format_name=mov,mp4,...` a single field).
        assert_eq!(ffprobe_fmt::csv_quote("mov,mp4,m4a"), "\"mov,mp4,m4a\"");
        assert_eq!(ffprobe_fmt::csv_quote("a,\"b\""), "\"a,\"\"b\"\"\"");
        assert_eq!(ffprobe_fmt::csv_quote("plain.wav"), "plain.wav");
    }

    #[test]
    fn render_escapes_filename_in_json_and_quotes_format_name_in_csv() {
        let mut ctx = AVFormatContext::new("weird\"path,with,comma.mp4");
        ctx.format_name = "mov,mp4,m4a,3gp,3g2,mj2".to_string();
        ctx.format_long_name = "QuickTime / MOV".to_string();
        ctx.duration = 500_000;
        ctx.start_time = 0;
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_AAC;
            st.codecpar.sample_rate = 44100;
            st.codecpar.ch_layout.nb_channels = 1;
            st.time_base = AVRational::new(1, 44100);
            st.start_time = 0;
            st.duration = 22050;
        }
        let extras = ProbeExtras {
            probe_score: 100,
            file_size: 6509,
            format_tags: vec![("encoder".to_string(), "Lavf63.16.100".to_string())],
            stream_tags: vec![Vec::new()],
            count_packets: false,
            ..Default::default()
        };
        let sections = vec![Section::Streams, Section::Format];

        let json = ffprobe_fmt::render(
            &ctx,
            &[],
            &extras,
            &OutFormat::Json,
            &sections,
            None,
        );
        assert!(json.contains("weird\\\"path,with,comma.mp4"), "json filename not escaped: {json}");
        assert!(json.contains("\"codec_name\": \"aac\""), "{json}");
        assert!(json.contains("\"nb_streams\": 1"), "{json}");
        assert!(json.contains("\"format_name\": \"mov,mp4,m4a,3gp,3g2,mj2\""), "{json}");

        let csv = ffprobe_fmt::render(
            &ctx,
            &[],
            &extras,
            &OutFormat::Csv { prefix: true },
            &sections,
            None,
        );
        assert!(csv.contains("\"mov,mp4,m4a,3gp,3g2,mj2\""), "csv format_name not quoted: {csv}");
        assert!(csv.starts_with("stream,0,aac,"), "{csv}");
        assert!(csv.contains("\nformat,"), "{csv}");
    }

    #[test]
    fn parse_recognises_show_flags_and_print_format() {
        let o = parse(&[
            "-hide_banner".into(),
            "-show_format".into(),
            "-show_streams".into(),
            "-print_format".into(),
            "json".into(),
            "in.wav".into(),
        ])
        .expect("parse");
        assert!(o.show_format && o.show_streams && !o.show_packets);
        assert_eq!(o.of, "json");
        assert_eq!(o.url, "in.wav");
    }
}
