//! Differential tests against the FFmpeg 9.1 (Gyan build) ffprobe oracle.
//!
//! `tests/fixtures/oracle_ape.txt` was generated once with ffprobe over every
//! `.ape` fixture (see the header lines in that file) and is embedded here, so
//! the tests run standalone without ffmpeg installed. `decoder_packets.hex`
//! is the packet list consumed by `rustmpeg-codecs-audio`'s APE decoder test
//! (`[nblocks LE][skip LE][frame data]`).

mod common;

use std::collections::BTreeMap;

use common::{build_v3990, demux_all, fixture, hex_bytes, Demuxed};
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_APE};
use rustmpeg_format_core::context::AV_TIME_BASE_Q;
use rustmpeg_util::{av_rescale_q, pkt_flag, AVPacket};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct StreamRec {
    codec: String,
    sample_rate: i32,
    channels: i32,
    bits: i32,
    time_base: String,
    start_pts: i64,
    duration_ts: i64,
    nb_frames: i64,
    extra_size: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: i64,
    dts: i64,
    size: usize,
    duration: i64,
    key: bool,
}

#[derive(Debug, Clone, Default)]
struct Oracle {
    probe: i32,
    stream: StreamRec,
    extra: Vec<u8>,
    packets: Vec<PktRec>,
    tags: Vec<(String, String)>,
}

fn load_oracle() -> BTreeMap<String, Oracle> {
    let text = include_str!("fixtures/oracle_ape.txt");
    let mut map = BTreeMap::new();
    let mut name = String::new();
    let mut cur = Oracle::default();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('|').collect();
        match f[0] {
            "FILE" => {
                name = f[1].to_string();
                cur = Oracle::default();
            }
            "PROBE" => cur.probe = f[1].parse().expect("probe score"),
            "STREAM" => {
                cur.stream = StreamRec {
                    codec: f[1].to_string(),
                    sample_rate: f[2].parse().expect("sample rate"),
                    channels: f[3].parse().expect("channels"),
                    bits: f[4].parse().expect("bits"),
                    time_base: f[5].to_string(),
                    start_pts: f[6].parse().expect("start pts"),
                    duration_ts: f[7].parse().expect("duration ts"),
                    nb_frames: f[8].parse().expect("nb frames"),
                    extra_size: f[9].parse().expect("extradata size"),
                };
            }
            "EXTRA" => cur.extra = hex_bytes(f[1]),
            "PACKET" => cur.packets.push(PktRec {
                stream: f[1].parse().expect("stream"),
                pts: f[2].parse().expect("pts"),
                dts: f[3].parse().expect("dts"),
                size: f[4].parse().expect("size"),
                duration: f[5].parse().expect("duration"),
                key: f[6] == "K",
            }),
            "TAGS" => {
                cur.tags = if f[1].is_empty() {
                    Vec::new()
                } else {
                    f[1].split(';')
                        .map(|kv| {
                            let (k, v) = kv.split_once('=').expect("key=value");
                            (k.to_string(), v.to_string())
                        })
                        .collect()
                };
            }
            "END" => {
                map.insert(std::mem::take(&mut name), std::mem::take(&mut cur));
            }
            other => panic!("unknown oracle line kind {other}"),
        }
    }
    map
}

fn rec_of(p: &AVPacket) -> PktRec {
    PktRec {
        stream: p.stream_index,
        pts: p.pts,
        dts: p.dts,
        size: p.size(),
        duration: p.duration,
        key: p.flags & pkt_flag::KEY != 0,
    }
}

fn sorted_tags(mut tags: Vec<(String, String)>) -> Vec<(String, String)> {
    tags.sort();
    tags
}

#[test]
fn demux_matches_ffprobe_oracle() {
    let oracle = load_oracle();
    assert!(oracle.len() >= 30, "expected all fixtures, got {}", oracle.len());
    for (name, o) in &oracle {
        let data = fixture(name);
        assert_eq!(
            rustmpeg_formats_ape::ApeDemuxer::probe_bytes(&data),
            o.probe,
            "{name}: probe score"
        );
        let Demuxed {
            demux,
            ctx,
            packets,
        } = demux_all(&data);
        assert_eq!(ctx.format_name, "ape", "{name}: format name");
        assert_eq!(ctx.format_long_name, "Monkey's Audio", "{name}: long name");
        assert_eq!(ctx.streams.len(), 1, "{name}: stream count");
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_APE, "{name}: codec id");
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{name}: codec type");
        assert_eq!(
            st.codecpar.codec_tag,
            u32::from_le_bytes(*b"APE "),
            "{name}: codec tag"
        );
        assert_eq!(o.stream.codec, "ape");
        assert_eq!(st.codecpar.sample_rate, o.stream.sample_rate, "{name}: sample rate");
        assert_eq!(
            st.codecpar.ch_layout.nb_channels, o.stream.channels,
            "{name}: channels"
        );
        assert_eq!(
            st.codecpar.bits_per_coded_sample, o.stream.bits,
            "{name}: bits"
        );
        assert_eq!(
            format!("{}/{}", st.time_base.num, st.time_base.den),
            o.stream.time_base,
            "{name}: time base"
        );
        assert_eq!(st.start_time, o.stream.start_pts, "{name}: start pts");
        assert_eq!(st.duration, o.stream.duration_ts, "{name}: duration ts");
        assert_eq!(st.nb_frames, o.stream.nb_frames, "{name}: nb_frames");
        assert_eq!(st.codecpar.extradata, o.extra, "{name}: extradata");
        assert_eq!(
            st.codecpar.extradata.len(),
            o.stream.extra_size,
            "{name}: extradata size"
        );
        assert_eq!(ctx.start_time, 0, "{name}: ctx start time");
        assert_eq!(
            ctx.duration,
            av_rescale_q(st.duration, st.time_base, AV_TIME_BASE_Q),
            "{name}: ctx duration"
        );

        let ours: Vec<PktRec> = packets.iter().map(rec_of).collect();
        assert_eq!(ours, o.packets, "{name}: packet records");
        assert_eq!(
            sorted_tags(demux.tags().to_vec()),
            sorted_tags(o.tags.clone()),
            "{name}: APE tag metadata"
        );
    }
}

#[test]
fn packet_payload_matches_file_layout() {
    for (name, o) in load_oracle() {
        let data = fixture(&name);
        let d = demux_all(&data);
        let h = d.demux.header().clone();
        assert_eq!(d.demux.frames().len(), h.totalframes as usize, "{name}: frames");
        assert_eq!(d.packets.len(), o.packets.len(), "{name}: packet count");
        let mut pts = 0i64;
        for (i, f) in d.demux.frames().iter().enumerate() {
            assert_eq!(f.pts, pts, "{name}: frame {i} pts");
            pts += i64::from(h.blocksperframe);
        }
        for (i, p) in d.packets.iter().enumerate() {
            let f = d.demux.frames()[i];
            let nblocks = if i + 1 == d.packets.len() {
                h.finalframeblocks as i32
            } else {
                h.blocksperframe as i32
            };
            assert_eq!(&p.data()[0..4], &nblocks.to_le_bytes(), "{name}: pkt {i} nblocks");
            assert_eq!(&p.data()[4..8], &f.skip.to_le_bytes(), "{name}: pkt {i} skip");
            let start = usize::try_from(f.pos).expect("non-negative frame pos");
            let end = usize::try_from(f.pos + f.size).expect("non-negative end").min(data.len());
            assert_eq!(&p.data()[8..], &data[start..end], "{name}: pkt {i} payload");
            assert_eq!(p.pts, f.pts, "{name}: pkt {i} pts");
            assert_eq!(p.duration, i64::from(nblocks), "{name}: pkt {i} duration");
        }
    }
}

#[test]
fn demuxed_packets_match_decoder_expectations() {
    let text = include_str!("fixtures/decoder_packets.hex");
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    assert_eq!(lines.len(), 4, "decoder fixture packet count");
    for line in lines {
        let pkt = hex_bytes(line);
        assert!(pkt.len() > 8);
        let nblocks = u32::from_le_bytes(pkt[0..4].try_into().unwrap());
        let skip = u32::from_le_bytes(pkt[4..8].try_into().unwrap());
        assert_eq!(skip, 0, "decoder fixture uses byte-aligned frames");
        let data = &pkt[8..];
        // Wrap the decoder input frame into a one-frame v3.99 container and
        // check the demuxer hands the decoder exactly the same packet back.
        let file = build_v3990(&[data.to_vec()], nblocks, nblocks, &[], &[], &[]);
        let d = demux_all(&file);
        assert_eq!(d.packets.len(), 1);
        assert_eq!(d.packets[0].data(), &pkt[..], "nblocks {nblocks}");
        assert_eq!(d.packets[0].duration, i64::from(nblocks));
        assert_eq!(d.packets[0].pts, 0);
    }
}
