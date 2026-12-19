//! Oracle tests for the IAMF container family against FFmpeg 9.1.
//!
//! Fixtures live in `tests/iamf/` and were produced by the system ffmpeg 9.1
//! (`ffmpeg ... -f iamf out.iamf`, `-f mp4` for the `iacb` box). The
//! `*.ffprobe.txt` files next to them are the `ffprobe 9.1` stream dumps
//! (`-show_entries stream=index,codec_name,sample_rate,channels,
//! channel_layout,id,time_base,seek_preroll,extradata_size -of compact`) and
//! are checked field by field against our demuxer.
//!
//! The muxer is exercised as a strict round trip: demux the oracle fixture
//! with [`IamfDemuxer`], rebuild the muxer input from the resulting streams,
//! stream groups and packets, mux, and require the output to be
//! byte-identical to the oracle file (where upstream muxing is deterministic
//! from demuxed data - see the Opus note in `demux_opus_stereo`).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_mp4::iamf::{AVIAMFParamSubblock, StreamGroup, StreamGroupParams};
use rustmpeg_formats_mp4::iamf_mp4::{mov_read_iacb, mov_write_iacb_tag};
use rustmpeg_formats_mp4::iamfdec::IamfDemuxer;
use rustmpeg_formats_mp4::iamfenc::IamfMuxer;
use rustmpeg_util::{AVERROR_EOF, AVRational, AVPacket};

fn fixture(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("iamf")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
}

/// Demux `data` completely: context, stream groups and packets.
fn demux_all(data: &[u8]) -> (AVFormatContext, Vec<StreamGroup>, Vec<AVPacket>) {
    let mut dmx = IamfDemuxer::new();
    let mut ctx = AVFormatContext::new("in.iamf");
    let mut io = MemoryIo::from_slice(data);
    dmx.read_header(&mut ctx, &mut io).unwrap();
    let groups = dmx.stream_groups().to_vec();
    let mut packets = Vec::new();
    loop {
        match dmx.read_packet(&mut ctx, &mut io) {
            Ok(pkt) => packets.push(pkt),
            Err(AVERROR_EOF) => break,
            Err(e) => panic!("read_packet failed: {e}"),
        }
    }
    (ctx, groups, packets)
}

/// Mux `packets` back with the stream groups from the demuxed context.
fn mux_all(ctx: &mut AVFormatContext, groups: Vec<StreamGroup>, packets: &[AVPacket]) -> Vec<u8> {
    let mut mux = IamfMuxer::new_buffered(groups);
    let mut io = MemoryIo::new_writable();
    mux.write_header(ctx, &mut io).unwrap();
    for pkt in packets {
        mux.write_packet(ctx, &mut io, pkt).unwrap();
    }
    mux.write_trailer(ctx, &mut io).unwrap();
    io.into_bytes()
}

/// Compare our streams against the embedded `ffprobe` dump.
fn check_streams_against_ffprobe(ctx: &AVFormatContext, expected_name: &str) {
    let text = String::from_utf8(fixture(expected_name)).unwrap();
    let mut count = 0;
    for line in text.lines() {
        let mut it = line.split('|');
        assert_eq!(it.next(), Some("stream"), "unexpected line {line}");
        let fields: Vec<(String, String)> = it
            .map(|kv| {
                let (k, v) = kv.split_once('=').unwrap();
                (k.to_string(), v.to_string())
            })
            .collect();
        let index: usize = fields
            .iter()
            .find(|(k, _)| k == "index")
            .unwrap()
            .1
            .parse()
            .unwrap();
        let st = &ctx.streams[index];
        for (k, v) in &fields {
            match k.as_str() {
                "index" => {}
                "codec_name" => {
                    let id = match v.as_str() {
                        "pcm_s16le" => AV_CODEC_ID_PCM_S16LE,
                        "opus" => AV_CODEC_ID_OPUS,
                        "flac" => AV_CODEC_ID_FLAC,
                        "aac" => AV_CODEC_ID_AAC,
                        other => panic!("unmapped codec name {other}"),
                    };
                    assert_eq!(st.codecpar.codec_id, id, "{expected_name}: codec");
                }
                "sample_rate" => {
                    assert_eq!(st.codecpar.sample_rate, v.parse::<i32>().unwrap());
                }
                "channels" => {
                    assert_eq!(st.codecpar.ch_layout.nb_channels, v.parse::<i32>().unwrap());
                }
                "channel_layout" => {
                    // Native layouts referenced by the IAMF tables.
                    let mask = match v.as_str() {
                        "mono" => 0x4,
                        "stereo" => 0x3,
                        other => panic!("unmapped layout {other}"),
                    };
                    assert_eq!(st.codecpar.ch_layout.mask, mask);
                }
                "seek_preroll" => {
                    assert_eq!(st.codecpar.seek_preroll, v.parse::<i32>().unwrap());
                }
                "extradata_size" => {
                    assert_eq!(st.codecpar.extradata.len(), v.parse::<usize>().unwrap());
                }
                "id" => {
                    let id = i32::from_str_radix(v.trim_start_matches("0x"), 16).unwrap();
                    assert_eq!(st.id, id, "{expected_name}: stream id");
                }
                "time_base" => {
                    let (num, den) = v.split_once('/').unwrap();
                    assert_eq!(
                        st.time_base,
                        AVRational::new(num.parse().unwrap(), den.parse().unwrap())
                    );
                }
                other => panic!("unhandled ffprobe field {other}"),
            }
        }
        count += 1;
    }
    assert_eq!(ctx.streams.len(), count, "{expected_name}: stream count");
}

#[test]
fn demux_pcm_stereo() {
    let data = fixture("pcm_stereo.iamf");
    let mut dmx = IamfDemuxer::new();
    assert_eq!(
        dmx.probe(&data),
        rustmpeg_format_core::context::probe_score::DEFAULT + 1
    );
    let mut ctx = AVFormatContext::new("pcm_stereo.iamf");
    let mut io = MemoryIo::from_slice(&data);
    dmx.read_header(&mut ctx, &mut io).unwrap();

    check_streams_against_ffprobe(&ctx, "pcm_stereo.ffprobe.txt");
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.frame_size, 1024);
    assert_eq!(st.disposition, rustmpeg_format_core::context::disposition::DEFAULT);

    let groups = dmx.stream_groups();
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].id, 1);
    assert_eq!(groups[0].stream_indexes, vec![0]);
    assert_eq!(
        groups[0].type_,
        rustmpeg_formats_mp4::iamf::AV_STREAM_GROUP_PARAMS_IAMF_AUDIO_ELEMENT
    );
    assert_eq!(groups[1].id, 2);
    assert_eq!(
        groups[1].type_,
        rustmpeg_formats_mp4::iamf::AV_STREAM_GROUP_PARAMS_IAMF_MIX_PRESENTATION
    );

    let mut sizes = Vec::new();
    let mut side_entries = Vec::new();
    loop {
        match dmx.read_packet(&mut ctx, &mut io) {
            Ok(pkt) => {
                assert_eq!(pkt.stream_index, 0);
                assert_eq!(pkt.pts, rustmpeg_util::AV_NOPTS_VALUE);
                assert_eq!(pkt.dts, rustmpeg_util::AV_NOPTS_VALUE);
                assert_eq!(pkt.time_base, AVRational::new(1, 44100));
                side_entries.push(
                    pkt.side_data
                        .iter()
                        .map(|s| (s.0, s.1.clone()))
                        .collect::<Vec<_>>(),
                );
                sizes.push(pkt.size());
            }
            Err(AVERROR_EOF) => break,
            Err(e) => panic!("read_packet failed: {e}"),
        }
    }
    assert_eq!(sizes.len(), 44);
    assert!(sizes.iter().all(|&s| s == 4096));
    // The last frame carries the trailing-padding side data (upstream pads the
    // final PCM frame; the muxer turns it into the OBU trimming fields).
    for (i, side) in side_entries.iter().enumerate() {
        if i + 1 == side_entries.len() {
            assert_eq!(side.len(), 1);
            assert_eq!(
                side[0].0,
                rustmpeg_codec_core::avcodec::AV_PKT_DATA_SKIP_SAMPLES as i32
            );
            assert_eq!(side[0].1.len(), 10);
            let skip = u32::from_le_bytes(side[0].1[0..4].try_into().unwrap());
            let discard = u32::from_le_bytes(side[0].1[4..8].try_into().unwrap());
            assert_eq!((skip, discard), (0, 956));
        } else {
            assert!(side.is_empty(), "packet {i} has unexpected side data");
        }
    }
}

#[test]
fn demux_pcm_51() {
    let data = fixture("pcm_51.iamf");
    let (ctx, groups, packets) = demux_all(&data);
    check_streams_against_ffprobe(&ctx, "pcm_51.ffprobe.txt");

    // Every stream is marked dependent (multiple substreams in the element).
    for st in &ctx.streams {
        assert_eq!(
            st.disposition,
            rustmpeg_format_core::context::disposition::DEPENDENT
        );
    }

    assert_eq!(groups.len(), 2);
    match &groups[0].params {
        StreamGroupParams::IamfAudioElement(el) => {
            assert_eq!(el.layers.len(), 1);
            assert_eq!(el.layers[0].ch_layout.nb_channels, 6);
            assert_eq!(el.layers[0].ch_layout.subset(u64::MAX), 0x60F);
        }
        _ => panic!("expected an audio element group"),
    }
    assert_eq!(groups[0].stream_indexes, vec![0, 1, 2, 3]);
    assert_eq!(groups[1].stream_indexes, vec![0, 1, 2, 3]);

    // ffprobe [SUBCOMPONENT] demixing_info: id/rate/duration/constant/short.
    let dmx_param = {
        let mut dmx = IamfDemuxer::new();
        let mut fctx = AVFormatContext::new("pcm_51.iamf");
        let mut io = MemoryIo::from_slice(&data);
        dmx.read_header(&mut fctx, &mut io).unwrap();
        dmx.iamf()
            .get_param_definition(1)
            .cloned()
            .expect("demixing parameter definition")
    };
    assert_eq!(dmx_param.param.type_, 1); // AV_IAMF_PARAMETER_DEFINITION_DEMIXING
    assert_eq!(dmx_param.param.parameter_rate, 44100);
    assert_eq!(dmx_param.param.duration, 1024);
    assert_eq!(dmx_param.param.constant_subblock_duration, 1024);
    assert_eq!(dmx_param.mode, 1);
    assert_eq!(dmx_param.audio_element, Some(0));
    match &dmx_param.param.subblocks[0] {
        AVIAMFParamSubblock::Demixing(d) => {
            assert_eq!(d.subblock_duration, 1024);
            assert_eq!(d.dmixp_mode, 0);
        }
        _ => panic!("expected demixing subblock"),
    }

    // ffprobe: stream 0/1: 44 x 4096, stream 2/3: 44 x 2048.
    let expected = [(44usize, 180_224usize), (44, 180_224), (44, 90_112), (44, 90_112)];
    for (si, (n, total)) in expected.iter().enumerate() {
        let sizes: Vec<usize> = packets
            .iter()
            .filter(|p| p.stream_index == si as i32)
            .map(|p| p.size())
            .collect();
        assert_eq!(sizes.len(), *n);
        assert_eq!(sizes.iter().sum::<usize>(), *total);
    }
}

#[test]
fn demux_opus_stereo() {
    let data = fixture("opus_stereo.iamf");
    let (mut ctx, groups, packets) = demux_all(&data);
    check_streams_against_ffprobe(&ctx, "opus_stereo.ffprobe.txt");
    assert_eq!(ctx.streams[0].codecpar.frame_size, 960);

    // ffprobe: 51 packets, 14200 bytes, 270..453.
    assert_eq!(packets.len(), 51);
    assert_eq!(packets.iter().map(|p| p.size()).sum::<usize>(), 14_200);
    assert_eq!(packets.iter().map(|p| p.size()).min(), Some(270));
    assert_eq!(packets.iter().map(|p| p.size()).max(), Some(453));
    // No parameter blocks in this file: no IAMF side data.
    // No parameter blocks in this file: the only side data is the OBU
    // trimming converted to AV_PKT_DATA_SKIP_SAMPLES (first packet pre-skip,
    // last packet discard padding).
    let expected_trim = [(312u32, 0u32), (0, 648)];
    let mut trim = Vec::new();
    for p in &packets {
        for s in &p.side_data {
            assert_eq!(
                s.0,
                rustmpeg_codec_core::avcodec::AV_PKT_DATA_SKIP_SAMPLES as i32
            );
            assert_eq!(s.1.len(), 10);
            trim.push((
                u32::from_le_bytes(s.1[0..4].try_into().unwrap()),
                u32::from_le_bytes(s.1[4..8].try_into().unwrap()),
            ));
        }
    }
    assert_eq!(trim, expected_trim);

    // Remuxing is intentionally not asserted byte-identical: upstream's Opus
    // trim computation uses the packet DTS (`pkt->dts < 0`), and the IAMF
    // demuxer is AVFMT_NOTIMESTAMPS (DTS = AV_NOPTS_VALUE), so every remuxed
    // packet gets trimming fields. The oracle CLI cannot remux this file
    // without re-declaring stream groups either. The descriptor region (all
    // OBUs before the first audio frame OBU at offset 80) is byte-identical.
    let out = mux_all(&mut ctx, groups, &packets);
    assert_eq!(&out[..80], &data[..80], "descriptor region differs");
    assert_ne!(out, data);
}

#[test]
fn demux_flac_stereo() {
    let data = fixture("flac_stereo.iamf");
    let (ctx, _groups, packets) = demux_all(&data);
    check_streams_against_ffprobe(&ctx, "flac_stereo.ffprobe.txt");

    // ffprobe: 44 packets, 15697 bytes, 224..394.
    assert_eq!(packets.len(), 44);
    assert_eq!(packets.iter().map(|p| p.size()).sum::<usize>(), 15_697);
    assert_eq!(packets.iter().map(|p| p.size()).min(), Some(224));
    assert_eq!(packets.iter().map(|p| p.size()).max(), Some(394));
}

#[test]
fn demux_truncated_fails_cleanly() {
    let data = fixture("truncated.iamf");
    let mut dmx = IamfDemuxer::new();
    let mut ctx = AVFormatContext::new("truncated.iamf");
    let mut io = MemoryIo::from_slice(&data);
    // 80 bytes: complete descriptors, then a cut audio frame OBU header.
    match dmx.read_header(&mut ctx, &mut io) {
        Ok(()) => {
            let err = dmx.read_packet(&mut ctx, &mut io).unwrap_err();
            assert!(err < 0);
        }
        Err(err) => {
            assert!(err < 0);
            // No partial descriptors survive a failed parse
            // (ff_iamfdec_read_descriptors calls ff_iamf_uninit_context).
            assert!(dmx.iamf().audio_elements.is_empty());
            assert!(dmx.iamf().codec_configs.is_empty());
        }
    }
}

#[test]
fn mux_roundtrip_pcm_stereo_is_byte_identical() {
    let data = fixture("pcm_stereo.iamf");
    let (mut ctx, groups, packets) = demux_all(&data);
    let out = mux_all(&mut ctx, groups, &packets);
    assert_eq!(out.len(), data.len(), "muxed size differs from oracle");
    assert_eq!(out, data, "muxed bytes differ from oracle");
}

#[test]
fn mux_roundtrip_pcm_51_is_byte_identical() {
    let data = fixture("pcm_51.iamf");
    let (mut ctx, groups, packets) = demux_all(&data);
    let out = mux_all(&mut ctx, groups, &packets);
    assert_eq!(out.len(), data.len(), "muxed size differs from oracle");
    assert_eq!(out, data, "muxed bytes differ from oracle");
}

#[test]
fn mux_roundtrip_flac_stereo_is_byte_identical() {
    let data = fixture("flac_stereo.iamf");
    let (mut ctx, groups, packets) = demux_all(&data);
    let out = mux_all(&mut ctx, groups, &packets);
    assert_eq!(out.len(), data.len(), "muxed size differs from oracle");
    assert_eq!(out, data, "muxed bytes differ from oracle");
}

/// Two-layer scalable element: 5.1(side) base + 7.1 enhancement, with demixing
/// and recon gain parameter definitions. The fixture was written by this
/// crate's muxer and validated by the FFmpeg 9.1 reader (`ffprobe` produced
/// the embedded dump: layer 0 "6 channels (FL+FR+SL+SR+FC+LFE)", layer 1
/// "8 channels (...+BL+BR)") - the multi-layer CLI path of upstream cannot
/// produce a readable file because its always-allocated demixing parameter
/// collides with the mix gain parameter id.
#[test]
fn demux_scalable_2layers() {
    let data = fixture("scalable_2layers.iamf");
    let (ctx, groups, packets) = demux_all(&data);
    check_streams_against_ffprobe(&ctx, "scalable_2layers.ffprobe.txt");

    assert_eq!(ctx.streams.len(), 5);
    assert_eq!(groups.len(), 2);
    match &groups[0].params {
        StreamGroupParams::IamfAudioElement(el) => {
            assert_eq!(el.layers.len(), 2);
            assert_eq!(el.layers[0].ch_layout.subset(u64::MAX), 0x60F); // 5.1(side)
            assert_eq!(el.layers[1].ch_layout.subset(u64::MAX), 0x63F); // 7.1
        }
        _ => panic!("expected an audio element group"),
    }

    // demixing parameter definition and substream split survive in the context
    let mut dmx = IamfDemuxer::new();
    let mut fctx = AVFormatContext::new("scalable_2layers.iamf");
    let mut io = MemoryIo::from_slice(&data);
    dmx.read_header(&mut fctx, &mut io).unwrap();
    let el = &dmx.iamf().audio_elements[0];
    assert_eq!(el.layers[0].substream_count, 4);
    assert_eq!(el.layers[0].coupled_substream_count, 2);
    assert_eq!(el.layers[1].substream_count, 1);
    assert_eq!(el.layers[1].coupled_substream_count, 1);
    let p = dmx.iamf().get_param_definition(1).unwrap();
    assert_eq!(p.param.type_, 1);
    assert_eq!(p.param.parameter_rate, 44100);
    match &p.param.subblocks[0] {
        AVIAMFParamSubblock::Demixing(d) => {
            assert_eq!(d.dmixp_mode, 1);
            assert_eq!(d.subblock_duration, 1024);
        }
        _ => panic!("expected demixing"),
    }

    assert_eq!(packets.len(), 10); // 2 frames x 5 streams
}

#[test]
fn mux_roundtrip_scalable_2layers_is_byte_identical() {
    let data = fixture("scalable_2layers.iamf");
    let (mut ctx, groups, packets) = demux_all(&data);
    let out = mux_all(&mut ctx, groups, &packets);
    assert_eq!(out.len(), data.len(), "muxed size differs");
    assert_eq!(out, data, "muxed bytes differ");
}

#[test]
fn parameter_block_roundtrip() {
    use rustmpeg_formats_mp4::iamf::{
        AVIAMFAudioElement, AVIAMFMixPresentation, AVIAMFParamDefinition, AVIAMFParamSubblock,
        AV_IAMF_ANIMATION_TYPE_BEZIER, AV_IAMF_PARAMETER_DEFINITION_MIX_GAIN,
        av_iamf_param_definition_alloc, channel_layout_from_mask, AV_CH_LAYOUT_STEREO,
        StreamGroupParams, AV_STREAM_GROUP_PARAMS_IAMF_AUDIO_ELEMENT,
        AV_STREAM_GROUP_PARAMS_IAMF_MIX_PRESENTATION,
    };

    let mut param =
        av_iamf_param_definition_alloc(AV_IAMF_PARAMETER_DEFINITION_MIX_GAIN, 1).unwrap();
    param.parameter_rate = 44100;
    param.duration = 1024;
    param.constant_subblock_duration = 1024;
    if let AVIAMFParamSubblock::MixGain(m) = &mut param.subblocks[0] {
        m.animation_type = AV_IAMF_ANIMATION_TYPE_BEZIER as i32;
        m.start_point_value = AVRational::new(-2, 8);
        m.end_point_value = AVRational::new(3, 8);
        m.control_point_value = AVRational::new(1, 8);
        m.control_point_relative_time = AVRational::new(1, 2);
    }

    let mut audio_element = AVIAMFAudioElement::default();
    audio_element.add_layer().ch_layout = channel_layout_from_mask(AV_CH_LAYOUT_STEREO);
    let mut mix = AVIAMFMixPresentation::default();
    {
        let submix = mix.add_submix();
        submix.output_mix_config = Some(param.clone());
        let element = submix.add_element();
        element.audio_element_id = 1;
        element.element_mix_config = Some(param.clone());
    }

    let mut stg_audio = StreamGroup::new(
        0,
        AV_STREAM_GROUP_PARAMS_IAMF_AUDIO_ELEMENT,
        StreamGroupParams::IamfAudioElement(audio_element),
    );
    stg_audio.id = 1;
    stg_audio.add_stream(0).unwrap();
    let mut stg_mix = StreamGroup::new(
        1,
        AV_STREAM_GROUP_PARAMS_IAMF_MIX_PRESENTATION,
        StreamGroupParams::IamfMixPresentation(mix),
    );
    stg_mix.id = 2;
    stg_mix.add_stream(0).unwrap();

    let mut ctx = AVFormatContext::new("param.iamf");
    {
        let st = ctx.new_stream();
        st.id = 0;
        st.codecpar.codec_type = rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
        st.codecpar.sample_rate = 44100;
        st.codecpar.frame_size = 1024;
        st.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(0x3);
    }

    let mut mux = IamfMuxer::new_buffered(vec![stg_audio, stg_mix]);
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();

    let mut pkt = AVPacket::new(&[0xAA; 32]);
    pkt.stream_index = 0;
    pkt.side_data.push((
        rustmpeg_codec_core::avcodec::AV_PKT_DATA_IAMF_MIX_GAIN_PARAM as i32,
        param.to_side_data(),
    ));
    mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
    mux.write_trailer(&mut ctx, &mut io).unwrap();
    let bytes = io.into_bytes();

    let mut dmx = IamfDemuxer::new();
    let mut dctx = AVFormatContext::new("param.iamf");
    let mut dio = MemoryIo::from_slice(&bytes);
    dmx.read_header(&mut dctx, &mut dio).unwrap();
    let pkt = dmx.read_packet(&mut dctx, &mut dio).unwrap();
    assert_eq!(pkt.stream_index, 0);
    assert_eq!(pkt.data(), &[0xAA; 32]);
    let sd = pkt
        .side_data
        .iter()
        .find(|s| s.0 == rustmpeg_codec_core::avcodec::AV_PKT_DATA_IAMF_MIX_GAIN_PARAM as i32)
        .expect("mix gain side data");
    let parsed = AVIAMFParamDefinition::from_side_data(&sd.1).unwrap();
    assert_eq!(parsed.parameter_id, 0);
    assert_eq!(parsed.parameter_rate, 44100);
    assert_eq!(parsed.duration, 1024);
    assert_eq!(parsed.constant_subblock_duration, 1024);
    assert_eq!(parsed.nb_subblocks, 1);
    match &parsed.subblocks[0] {
        AVIAMFParamSubblock::MixGain(m) => {
            assert_eq!(m.animation_type, AV_IAMF_ANIMATION_TYPE_BEZIER as i32);
            // quantized to 1/256 on the wire, not reduced (av_make_q)
            assert_eq!(m.start_point_value, AVRational::new(-64, 256));
            assert_eq!(m.end_point_value, AVRational::new(96, 256));
            assert_eq!(m.control_point_value, AVRational::new(32, 256));
            assert_eq!(m.control_point_relative_time, AVRational::new(128, 256));
        }
        _ => panic!("expected mix gain"),
    }
}

#[test]
fn mp4_iacb_box_roundtrip() {
    // The iacb box payload extracted from the oracle MP4 (same stream groups
    // as pcm_stereo.iamf).
    let payload = fixture("mp4_iacb.bin");
    let iamf = mov_read_iacb(&payload).unwrap();

    let raw = fixture("pcm_stereo.iamf");
    let mut dmx = IamfDemuxer::new();
    let mut fctx = AVFormatContext::new("in.iamf");
    let mut io = MemoryIo::from_slice(&raw);
    dmx.read_header(&mut fctx, &mut io).unwrap();

    assert_eq!(&iamf, dmx.iamf(), "iacb descriptors differ from raw IAMF");

    // The iacb writer runs from a muxer context, where codec tags have been
    // assigned from the muxer table (init_muxer), like mov_write_iacb_tag().
    let groups = dmx.stream_groups().to_vec();
    let mut mux = IamfMuxer::new_buffered(groups);
    let mut out_io = MemoryIo::new_writable();
    mux.write_header(&mut fctx, &mut out_io).unwrap();

    let bx = mov_write_iacb_tag(mux.iamf()).unwrap();
    assert_eq!(&bx[..4], &((payload.len() + 8) as u32).to_be_bytes());
    assert_eq!(&bx[4..8], b"iacb");
    assert_eq!(&bx[8..], &payload[..]);
}

#[test]
fn mux_streaming_mode_pcm_stereo_is_byte_identical() {
    let data = fixture("pcm_stereo.iamf");
    let (mut ctx, groups, packets) = demux_all(&data);
    // Streaming mode flushes after each call and cannot seek back in the
    // trailer; the PCM fixture needs no descriptor rewrite.
    let mut mux = IamfMuxer::new(groups);
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    for pkt in &packets {
        mux.write_packet(&mut ctx, &mut io, pkt).unwrap();
    }
    mux.write_trailer(&mut ctx, &mut io).unwrap();
    assert_eq!(io.into_bytes(), data);
}

#[test]
fn mux_trailer_rewrites_descriptors_for_new_extradata() {
    // Opus stream: the first packet is an empty "new extradata" packet, which
    // sets `update_extradata`; the trailer must rewrite the descriptor region
    // in the seekable (buffered) output.
    let data = fixture("opus_stereo.iamf");
    let (mut ctx, groups, packets) = demux_all(&data);
    let e0 = ctx.streams[0].codecpar.extradata.clone();
    assert_eq!(e0.len(), 19);
    let mut e1 = e0.clone();
    // change the pre-skip (bytes 10..12, big endian) so the written config
    // differs from the header-time one
    e1[10] = 0x01;
    e1[11] = 0x23;

    // Muxer 1: header with E0, then an extradata update to E1.
    let mut mux1 = IamfMuxer::new_buffered(groups.clone());
    let mut io1 = MemoryIo::new_writable();
    mux1.write_header(&mut ctx, &mut io1).unwrap();
    let mut update = AVPacket::default();
    update.stream_index = 0;
    update.side_data.push((
        rustmpeg_codec_core::avcodec::AV_PKT_DATA_NEW_EXTRADATA as i32,
        e1.clone(),
    ));
    mux1.write_packet(&mut ctx, &mut io1, &update).unwrap();
    for pkt in &packets {
        mux1.write_packet(&mut ctx, &mut io1, pkt).unwrap();
    }
    mux1.write_trailer(&mut ctx, &mut io1).unwrap();
    let out1 = io1.into_bytes();

    // Muxer 2: header with E1 from the start, no update.
    let mut ctx2 = AVFormatContext::new("in.iamf");
    let mut dmx2 = IamfDemuxer::new();
    let mut in_io = MemoryIo::from_slice(&data);
    dmx2.read_header(&mut ctx2, &mut in_io).unwrap();
    let groups2 = dmx2.stream_groups().to_vec();
    let (_, _, packets2) = demux_all(&data);
    ctx2.streams[0].codecpar.extradata = e1.clone();
    let mut mux2 = IamfMuxer::new_buffered(groups2);
    let mut io2 = MemoryIo::new_writable();
    mux2.write_header(&mut ctx2, &mut io2).unwrap();
    for pkt in &packets2 {
        mux2.write_packet(&mut ctx2, &mut io2, pkt).unwrap();
    }
    mux2.write_trailer(&mut ctx2, &mut io2).unwrap();
    let out2 = io2.into_bytes();

    assert_eq!(out1, out2, "trailer rewrite did not reproduce the final descriptors");
}

#[test]
fn truncated_inputs_never_panic() {
    let data = fixture("pcm_stereo.iamf");
    let mut lengths: Vec<usize> = (0..=130).collect();
    lengths.extend([200, 500, 1000, 4096, 8192, 100_000]);
    for len in lengths {
        let part = &data[..len.min(data.len())];
        let mut dmx = IamfDemuxer::new();
        let mut ctx = AVFormatContext::new("trunc.iamf");
        let mut io = MemoryIo::from_slice(part);
        if dmx.read_header(&mut ctx, &mut io).is_ok() {
            // drain until error; must not panic
            while dmx.read_packet(&mut ctx, &mut io).is_ok() {}
        }
    }
}
