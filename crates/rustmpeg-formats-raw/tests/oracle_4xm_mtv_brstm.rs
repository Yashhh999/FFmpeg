//! Differential oracle tests against `FFmpeg` 9.1 (Gyan full build) for
//! small demuxers ported from release/9.1: 4X Technologies (`4xm.c`),
//! MTV (`mtv.c`), BRSTM/BFSTM (`brstm.c`) and the NC camera feed
//! (`ncdec.c`).
//!
//! Fixture bytes are embedded as hex under `tests/4xm`, `tests/mtv` and
//! `tests/brstm`; the matching `*.ffprobe.txt` files are real ffprobe 9.1
//! output captured at dev time (`ffprobe -show_format -show_streams
//! -show_packets`, with the input auto-probed so `probe_score` is included).
//!
//! What the demuxer owns vs. what demux.c adds:
//! * ffprobe packet `pts`/`dts`/`duration` are interpolated by
//!   `compute_pkt_fields()` unless the demuxer sets them. 4xm sets pts for
//!   every packet; BRSTM ADPCM sets duration; BRSTM PCM and MTV set neither.
//!   Only demuxer-owned packet fields are compared, the rest are asserted to
//!   stay at their packet defaults.
//! * The KEY flag shown by ffprobe for audio packets is added by demux.c
//!   (intra-only audio), not by these demuxers.
//! * Stream `start_pts`/`duration_ts`/`bit_rate` are partly deduced by
//!   `avformat_find_stream_info`; only header-owned values are compared.
//! * MTV audio goes through the MP3 parser (`need_parsing = FULL`), which is
//!   a demux.c consumer layer, not the demuxer: ffprobe reports one merged
//!   packet whose pos is the first demuxer packet's pos and whose size is
//!   the sum of the demuxer packets' sizes (asserted below). MTV video is
//!   rawvideo (no parser) and is compared packet by packet.
//!
//! No `FFmpeg` muxer writes 4xm, mtv or brstm, so all fixtures are crafted
//! from the C header logic; the ffprobe references are the oracle.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_4XM, AV_CODEC_ID_ADPCM_4XM, AV_CODEC_ID_ADPCM_THP, AV_CODEC_ID_ADPCM_THP_LE,
    AV_CODEC_ID_MP3, AV_CODEC_ID_PCM_S16BE_PLANAR, AV_CODEC_ID_PCM_S16LE_PLANAR,
    AV_CODEC_ID_PCM_U8, AV_CODEC_ID_RAWVIDEO, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::{BrstmDemuxer, FourxmDemuxer, MtvDemuxer, NcDemuxer};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational,
};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

// ---------------------------------------------------------------------------
// ffprobe reference parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct RefPacket {
    stream_index: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    pos: Option<i64>,
    flags: String,
    /// Payload from ffprobe `-show_data` hexdumps.
    data: Vec<u8>,
}

impl RefPacket {
    fn key(&self) -> bool {
        self.flags.contains('K')
    }

    fn corrupt(&self) -> bool {
        self.flags.contains('C')
    }
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    rc: Option<i32>,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

fn parse_reference(path: &str) -> Reference {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut r = Reference::default();
    #[derive(PartialEq)]
    enum Mode {
        None,
        Packet,
        Stream,
        Format,
    }
    let mut mode = Mode::None;
    let mut pkt = RefPacket::default();
    let mut stream: Vec<(String, String)> = Vec::new();
    let mut in_data = false;
    for line in text.lines() {
        match line {
            "[PACKET]" => {
                pkt = RefPacket::default();
                mode = Mode::Packet;
            }
            "[/PACKET]" => {
                r.packets.push(std::mem::take(&mut pkt));
                mode = Mode::None;
                in_data = false;
            }
            "[STREAM]" => {
                stream.clear();
                mode = Mode::Stream;
            }
            "[/STREAM]" => {
                r.streams.push(std::mem::take(&mut stream));
                mode = Mode::None;
            }
            "[FORMAT]" => {
                r.format.clear();
                mode = Mode::Format;
            }
            "[/FORMAT]" => mode = Mode::None,
            _ => {
                if let Some(rc) = line.strip_prefix("[rc=").and_then(|s| s.strip_suffix(']')) {
                    r.rc = Some(rc.parse().unwrap());
                } else if line == "data=" {
                    in_data = true;
                } else if in_data {
                    // ffprobe -show_data hexdump: "00000000: 0000 0010  ......"
                    let parsed = line.split_once(": ").and_then(|(offset, rest)| {
                        if offset.len() == 8 && offset.chars().all(|c| c.is_ascii_hexdigit()) {
                            let hex = rest.split("  ").next().unwrap_or("").replace(' ', "");
                            let mut bytes = Vec::new();
                            for i in (0..hex.len()).step_by(2) {
                                bytes.push(u8::from_str_radix(&hex[i..i + 2], 16).unwrap());
                            }
                            Some(bytes)
                        } else {
                            None
                        }
                    });
                    if let Some(bytes) = parsed {
                        pkt.data.extend_from_slice(&bytes);
                    } else {
                        in_data = false;
                    }
                } else if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "stream_index" => pkt.stream_index = v.parse().unwrap(),
                            "pts" => pkt.pts = parse_num(v),
                            "dts" => pkt.dts = parse_num(v),
                            "duration" => pkt.duration = parse_num(v),
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" => pkt.pos = parse_num(v),
                            "flags" => pkt.flags = v.to_string(),
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
                        Mode::None => {}
                    }
                }
            }
        }
    }
    r
}

impl Reference {
    fn stream_field(&self, idx: usize, key: &str) -> Option<&str> {
        self.streams
            .get(idx)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn stream_field_i64(&self, idx: usize, key: &str) -> Option<i64> {
        self.stream_field(idx, key).and_then(parse_num)
    }

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn time_base(&self, idx: usize) -> AVRational {
        let tb = self.stream_field(idx, "time_base").unwrap();
        let (n, d) = tb.split_once('/').unwrap();
        AVRational::new(n.parse().unwrap(), d.parse().unwrap())
    }
}

/// Result of draining a demuxer: header context, demuxer packets, end error.
struct Demuxed {
    ctx: AVFormatContext,
    packets: Vec<AVPacket>,
    end: i32,
}

/// Run probe + read_header + read_packet loop.
fn demux_all(
    label: &str,
    demux: &mut dyn InputFormat,
    data: &[u8],
    probe: i32,
    header_error: Option<i32>,
) -> Option<Demuxed> {
    assert_eq!(demux.probe(data), probe, "{label}: probe");
    let mut ctx = AVFormatContext::new(label);
    let mut io = MemoryIo::from_slice(data);
    if let Err(e) = demux.read_header(&mut ctx, &mut io) {
        assert_eq!(Some(e), header_error, "{label}: header error");
        return None;
    }
    assert_eq!(header_error, None, "{label}: unexpected header success");
    let mut packets = Vec::new();
    let end = loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => break e,
        }
    };
    Some(Demuxed { ctx, packets, end })
}

fn assert_probe_score(label: &str, r: &Reference, probe: i32) {
    if let Some(score) = r.format_field("probe_score") {
        assert_eq!(score.parse::<i32>().unwrap(), probe, "{label}: probe score");
    }
}

// ---------------------------------------------------------------------------
// 4xm
// ---------------------------------------------------------------------------

struct FourxmFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
}

const FOURXM_FIXTURES: &[FourxmFixture] = &[
    FourxmFixture {
        name: "4xm_basic",
        input: "tests/4xm/4xm_basic.4xm.hex",
        reference: "tests/4xm/4xm_basic.4xm.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    FourxmFixture {
        name: "4xm_adpcm",
        input: "tests/4xm/4xm_adpcm.4xm.hex",
        reference: "tests/4xm/4xm_adpcm.4xm.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    FourxmFixture {
        name: "4xm_8bit",
        input: "tests/4xm/4xm_8bit.4xm.hex",
        reference: "tests/4xm/4xm_8bit.4xm.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    FourxmFixture {
        name: "4xm_bad_vtrk",
        input: "tests/4xm/4xm_bad_vtrk.4xm.hex",
        reference: "tests/4xm/4xm_bad_vtrk.4xm.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    FourxmFixture {
        name: "4xm_trunc",
        input: "tests/4xm/4xm_trunc.4xm.hex",
        reference: "tests/4xm/4xm_trunc.4xm.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    FourxmFixture {
        name: "4xm_no_movi",
        input: "tests/4xm/4xm_no_movi.4xm.hex",
        reference: "tests/4xm/4xm_no_movi.4xm.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    FourxmFixture {
        name: "4xm_bits_bad",
        input: "tests/4xm/4xm_bits_bad.4xm.hex",
        reference: "tests/4xm/4xm_bits_bad.4xm.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    FourxmFixture {
        name: "4xm_track_big",
        input: "tests/4xm/4xm_track_big.4xm.hex",
        reference: "tests/4xm/4xm_track_big.4xm.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
];

#[test]
fn oracle_4xm_demux() {
    for f in FOURXM_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = FourxmDemuxer::new();
        let r = parse_reference(f.reference);
        assert_probe_score(f.name, &r, f.probe);
        let Some(d) = demux_all(f.name, &mut demux, &data, f.probe, f.header_error) else {
            assert_eq!(r.rc, Some(1), "{}: ffprobe must have failed too", f.name);
            continue;
        };

        assert_eq!(d.ctx.format_name, "4xm", "{}: format name", f.name);
        assert_eq!(
            d.ctx.format_long_name,
            r.format_field("format_long_name").unwrap(),
            "{}: long name",
            f.name
        );
        assert_eq!(
            d.ctx.streams.len(),
            r.format_field("nb_streams")
                .unwrap()
                .parse::<usize>()
                .unwrap(),
            "{}: stream count",
            f.name
        );

        // Video stream.
        let v = &d.ctx.streams[0];
        assert_eq!(
            v.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
            "{}: video type",
            f.name
        );
        assert_eq!(
            v.codecpar.codec_id, AV_CODEC_ID_4XM,
            "{}: video codec",
            f.name
        );
        assert_eq!(
            v.codecpar.width,
            r.stream_field_i64(0, "width").unwrap() as i32,
            "{}: width",
            f.name
        );
        assert_eq!(
            v.codecpar.height,
            r.stream_field_i64(0, "height").unwrap() as i32,
            "{}: height",
            f.name
        );
        assert_eq!(v.time_base, r.time_base(0), "{}: video time base", f.name);
        assert_eq!(
            v.codecpar.extradata.len(),
            r.stream_field_i64(0, "extradata_size").unwrap() as usize,
            "{}: extradata size",
            f.name
        );
        assert_eq!(
            v.start_time, AV_NOPTS_VALUE,
            "{}: start time left to demux.c",
            f.name
        );

        // Audio stream.
        let a = &d.ctx.streams[1];
        assert_eq!(
            a.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: audio type",
            f.name
        );
        let expected_codec = match r.stream_field(1, "codec_name").unwrap() {
            "adpcm_4xm" => AV_CODEC_ID_ADPCM_4XM,
            "pcm_u8" => AV_CODEC_ID_PCM_U8,
            "pcm_s16le" => rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_S16LE,
            other => panic!("{}: unexpected audio codec {other}", f.name),
        };
        assert_eq!(
            a.codecpar.codec_id, expected_codec,
            "{}: audio codec",
            f.name
        );
        assert_eq!(
            a.codecpar.sample_rate,
            r.stream_field_i64(1, "sample_rate").unwrap() as i32,
            "{}: audio rate",
            f.name
        );
        assert_eq!(
            a.codecpar.ch_layout.nb_channels,
            r.stream_field_i64(1, "channels").unwrap() as i32,
            "{}: audio channels",
            f.name
        );
        // bits_per_coded_sample is demuxer-owned; ffprobe's bits_per_sample
        // reflects the opened decoder, which reports 0 for ADPCM.
        let ff_bits = r.stream_field_i64(1, "bits_per_sample").unwrap() as i32;
        if expected_codec == AV_CODEC_ID_ADPCM_4XM {
            assert_eq!(
                a.codecpar.bits_per_coded_sample, 4,
                "{}: adpcm bits",
                f.name
            );
        } else {
            assert_eq!(
                a.codecpar.bits_per_coded_sample, ff_bits,
                "{}: audio bits",
                f.name
            );
        }
        assert_eq!(
            a.codecpar.bit_rate,
            r.stream_field_i64(1, "bit_rate").unwrap(),
            "{}: audio bit rate",
            f.name
        );
        assert_eq!(a.time_base, r.time_base(1), "{}: audio time base", f.name);
        assert_eq!(a.id, 0, "{}: track id", f.name);

        // Packets.
        assert_eq!(d.packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(Some(p.pts), rp.pts, "{}: pkt {idx} pts", f.name);
            // duration is interpolated by demux.c.
            assert_eq!(
                p.duration, 0,
                "{}: pkt {idx} duration left to demux.c",
                f.name
            );
            assert_eq!(
                p.flags & rustmpeg_util::pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt",
                f.name
            );
            // The KEY flag on audio packets is added by demux.c.
            assert_eq!(
                p.flags & rustmpeg_util::pkt_flag::KEY,
                0,
                "{}: pkt {idx} key",
                f.name
            );
            // Payload oracle (ffprobe -show_data): exact demuxer bytes.
            assert_eq!(p.data(), rp.data, "{}: pkt {idx} payload", f.name);
        }
        assert_eq!(d.end, AVERROR_EOF, "{}: end", f.name);
    }
}

// ---------------------------------------------------------------------------
// MTV
// ---------------------------------------------------------------------------

struct MtvFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
}

const MTV_FIXTURES: &[MtvFixture] = &[
    MtvFixture {
        name: "mtv_basic",
        input: "tests/mtv/mtv_basic.mtv.hex",
        reference: "tests/mtv/mtv_basic.mtv.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    MtvFixture {
        name: "mtv_derived_width",
        input: "tests/mtv/mtv_derived_width.mtv.hex",
        reference: "tests/mtv/mtv_derived_width.mtv.ffprobe.txt",
        probe: 50,
        header_error: None,
    },
    MtvFixture {
        name: "mtv_bpp8",
        input: "tests/mtv/mtv_bpp8.mtv.hex",
        reference: "tests/mtv/mtv_bpp8.mtv.ffprobe.txt",
        probe: 25,
        header_error: None,
    },
    MtvFixture {
        name: "mtv_no_audio",
        input: "tests/mtv/mtv_no_audio.mtv.hex",
        reference: "tests/mtv/mtv_no_audio.mtv.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_PATCHWELCOME),
    },
    MtvFixture {
        name: "mtv_fps0",
        input: "tests/mtv/mtv_fps0.mtv.hex",
        reference: "tests/mtv/mtv_fps0.mtv.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    MtvFixture {
        name: "mtv_bad_dims",
        input: "tests/mtv/mtv_bad_dims.mtv.hex",
        reference: "tests/mtv/mtv_bad_dims.mtv.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
    },
];

#[test]
fn oracle_mtv_demux() {
    for f in MTV_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = MtvDemuxer::new();
        let r = parse_reference(f.reference);
        assert_probe_score(f.name, &r, f.probe);
        let Some(d) = demux_all(f.name, &mut demux, &data, f.probe, f.header_error) else {
            assert_eq!(r.rc, Some(1), "{}: ffprobe must have failed too", f.name);
            continue;
        };

        assert_eq!(d.ctx.format_name, "mtv", "{}: format name", f.name);
        assert_eq!(d.ctx.streams.len(), 2, "{}: stream count", f.name);

        // Video stream: raw RGB565BE.
        let v = &d.ctx.streams[0];
        assert_eq!(
            v.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
            "{}: video type",
            f.name
        );
        assert_eq!(
            v.codecpar.codec_id, AV_CODEC_ID_RAWVIDEO,
            "{}: video codec",
            f.name
        );
        assert_eq!(v.codecpar.format, 36, "{}: pix fmt RGB565BE", f.name);
        assert_eq!(
            r.stream_field(0, "pix_fmt").unwrap(),
            "rgb565be",
            "{}: ffprobe pix fmt",
            f.name
        );
        assert_eq!(
            v.codecpar.width,
            r.stream_field_i64(0, "width").unwrap() as i32,
            "{}: width",
            f.name
        );
        assert_eq!(
            v.codecpar.height,
            r.stream_field_i64(0, "height").unwrap() as i32,
            "{}: height",
            f.name
        );
        assert_eq!(v.time_base, r.time_base(0), "{}: video time base", f.name);
        assert_eq!(v.codecpar.extradata, b"BottomUp\0", "{}: extradata", f.name);

        // Audio stream: MP3.
        let a = &d.ctx.streams[1];
        assert_eq!(
            a.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: audio type",
            f.name
        );
        assert_eq!(
            a.codecpar.codec_id, AV_CODEC_ID_MP3,
            "{}: audio codec",
            f.name
        );
        assert_eq!(a.time_base, r.time_base(1), "{}: audio time base", f.name);
        assert_eq!(
            a.codecpar.bit_rate,
            r.stream_field_i64(1, "bit_rate").unwrap_or(0),
            "{}: audio bit rate",
            f.name
        );
        // The demuxer never fills the MP3 stream parameters.
        assert_eq!(a.codecpar.sample_rate, 0, "{}: audio rate unfilled", f.name);
        assert_eq!(
            a.codecpar.ch_layout.nb_channels, 0,
            "{}: channels unfilled",
            f.name
        );

        // Video packets: rawvideo has no parser, so they map 1:1.
        let local_video: Vec<&AVPacket> =
            d.packets.iter().filter(|p| p.stream_index == 0).collect();
        let ref_video: Vec<&RefPacket> = r.packets.iter().filter(|p| p.stream_index == 0).collect();
        assert_eq!(
            local_video.len(),
            ref_video.len(),
            "{}: video packets",
            f.name
        );
        for (idx, (p, rp)) in local_video.iter().zip(&ref_video).enumerate() {
            assert_eq!(p.size(), rp.size, "{}: video pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: video pkt {idx} pos", f.name);
            assert_eq!(p.data(), rp.data, "{}: video pkt {idx} payload", f.name);
            // pts is interpolated from the time base by demux.c.
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: video pkt {idx} pts", f.name);
            assert_eq!(p.duration, 0, "{}: video pkt {idx} duration", f.name);
        }

        // Audio packets: the MP3 parser merges them into one ffprobe packet.
        let local_audio: Vec<&AVPacket> =
            d.packets.iter().filter(|p| p.stream_index == 1).collect();
        let ref_audio: Vec<&RefPacket> = r.packets.iter().filter(|p| p.stream_index == 1).collect();
        assert!(!local_audio.is_empty(), "{}: local audio packets", f.name);
        assert_eq!(ref_audio.len(), 1, "{}: ffprobe audio packets", f.name);
        assert_eq!(
            Some(local_audio[0].pos),
            ref_audio[0].pos,
            "{}: merged audio pos = first demuxer pos",
            f.name
        );
        assert_eq!(
            local_audio.iter().map(|p| p.size()).sum::<usize>(),
            ref_audio[0].size,
            "{}: merged audio size = sum of demuxer sizes",
            f.name
        );
        for (idx, p) in local_audio.iter().enumerate() {
            assert_eq!(p.size(), 500, "{}: audio pkt {idx} fixed size", f.name);
            // 12 bytes of padding precede each 500-byte audio payload.
            assert_eq!(
                p.data(),
                &data[(p.pos + 12) as usize..(p.pos + 12) as usize + p.size()]
            );
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: audio pkt {idx} pts", f.name);
        }
        // The parser output payload is the concatenation of the demuxer
        // payloads (ffprobe -show_data).
        let local_audio_data: Vec<u8> = local_audio
            .iter()
            .flat_map(|p| p.data().iter().copied())
            .collect();
        assert_eq!(
            local_audio_data, ref_audio[0].data,
            "{}: merged audio payload",
            f.name
        );
        assert_eq!(d.end, AVERROR_EOF, "{}: end", f.name);
    }
}

// ---------------------------------------------------------------------------
// NC camera feed
// ---------------------------------------------------------------------------

struct NcFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    /// Expected demuxer packets (payload size) and end error.
    packets: &'static [usize],
    end: i32,
}

const NC_FIXTURES: &[NcFixture] = &[
    NcFixture {
        name: "nc_basic",
        input: "tests/nc/nc_basic.nc.hex",
        reference: "tests/nc/nc_basic.nc.ffprobe.txt",
        probe: 100,
        header_error: None,
        packets: &[20, 20],
        end: AVERROR_INVALIDDATA,
    },
    NcFixture {
        name: "nc_size0",
        input: "tests/nc/nc_size0.nc.hex",
        reference: "tests/nc/nc_size0.nc.ffprobe.txt",
        probe: 25,
        header_error: None,
        packets: &[],
        end: -11, // AVERROR(EAGAIN)
    },
];

#[test]
fn oracle_nc_demux() {
    for f in NC_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = NcDemuxer::new();
        let r = parse_reference(f.reference);
        assert_probe_score(f.name, &r, f.probe);
        let Some(d) = demux_all(f.name, &mut demux, &data, f.probe, f.header_error) else {
            assert_eq!(r.rc, Some(1), "{}: ffprobe must have failed too", f.name);
            continue;
        };

        assert_eq!(d.ctx.format_name, "nc", "{}: format name", f.name);
        assert_eq!(
            d.ctx.format_long_name, "NC camera feed",
            "{}: long name",
            f.name
        );
        assert_eq!(d.ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &d.ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
            "{}: type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4
        );
        assert_eq!(st.time_base, r.time_base(0), "{}: time base", f.name);
        assert_eq!(st.codecpar.width, 0, "{}: width unset", f.name);
        assert_eq!(st.codecpar.height, 0, "{}: height unset", f.name);
        // need_parsing = FULL is a demux.c consumer concern.

        assert_eq!(
            d.packets.len(),
            f.packets.len(),
            "{}: demuxer packet count",
            f.name
        );
        for (idx, (p, size)) in d.packets.iter().zip(f.packets).enumerate() {
            assert_eq!(p.size(), *size, "{}: pkt {idx} size", f.name);
            assert_eq!(p.stream_index, 0, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.flags, 0, "{}: pkt {idx} flags", f.name);
        }

        // The MPEG-4 parser (demux.c layer) concatenates the packets: one
        // ffprobe packet at the first demuxer pos with the summed size.
        if let Some(first) = d.packets.first() {
            assert_eq!(r.packets.len(), 1, "{}: merged ffprobe packet", f.name);
            assert_eq!(Some(first.pos), r.packets[0].pos, "{}: merged pos", f.name);
            assert_eq!(
                d.packets.iter().map(|p| p.size()).sum::<usize>(),
                r.packets[0].size,
                "{}: merged size",
                f.name
            );
            let local_data: Vec<u8> = d
                .packets
                .iter()
                .flat_map(|p| p.data().iter().copied())
                .collect();
            assert_eq!(local_data, r.packets[0].data, "{}: merged payload", f.name);
        } else {
            assert!(r.packets.is_empty(), "{}: ffprobe packets", f.name);
        }
        assert_eq!(d.end, f.end, "{}: end", f.name);
    }
}

struct BrstmFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    bfstm: bool,
    probe: i32,
    header_error: Option<i32>,
}

const BRSTM_FIXTURES: &[BrstmFixture] = &[
    BrstmFixture {
        name: "brstm_pcm16_be",
        input: "tests/brstm/brstm_pcm16_be.brstm.hex",
        reference: "tests/brstm/brstm_pcm16_be.brstm.ffprobe.txt",
        bfstm: false,
        probe: 66,
        header_error: None,
    },
    BrstmFixture {
        name: "brstm_pcm16_le",
        input: "tests/brstm/brstm_pcm16_le.brstm.hex",
        reference: "tests/brstm/brstm_pcm16_le.brstm.ffprobe.txt",
        bfstm: false,
        probe: 66,
        header_error: None,
    },
    BrstmFixture {
        name: "brstm_pcm_loop",
        input: "tests/brstm/brstm_pcm_loop.brstm.hex",
        reference: "tests/brstm/brstm_pcm_loop.brstm.ffprobe.txt",
        bfstm: false,
        probe: 66,
        header_error: None,
    },
    BrstmFixture {
        name: "brstm_adpcm_be",
        input: "tests/brstm/brstm_adpcm_be.brstm.hex",
        reference: "tests/brstm/brstm_adpcm_be.brstm.ffprobe.txt",
        bfstm: false,
        probe: 66,
        header_error: None,
    },
    BrstmFixture {
        name: "brstm_adpcm_le",
        input: "tests/brstm/brstm_adpcm_le.brstm.hex",
        reference: "tests/brstm/brstm_adpcm_le.brstm.ffprobe.txt",
        bfstm: false,
        probe: 66,
        header_error: None,
    },
    BrstmFixture {
        name: "bfstm_pcm16_le",
        input: "tests/brstm/bfstm_pcm16_le.bfstm.hex",
        reference: "tests/brstm/bfstm_pcm16_le.bfstm.ffprobe.txt",
        bfstm: true,
        probe: 66,
        header_error: None,
    },
    BrstmFixture {
        name: "bfstm_adpcm_be",
        input: "tests/brstm/bfstm_adpcm_be.bfstm.hex",
        reference: "tests/brstm/bfstm_adpcm_be.bfstm.ffprobe.txt",
        bfstm: true,
        probe: 66,
        header_error: None,
    },
    BrstmFixture {
        name: "brstm_bom_bad",
        input: "tests/brstm/brstm_bom_bad.brstm.hex",
        reference: "tests/brstm/brstm_bom_bad.brstm.ffprobe.txt",
        bfstm: false,
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    BrstmFixture {
        name: "brstm_codec_bad",
        input: "tests/brstm/brstm_codec_bad.brstm.hex",
        reference: "tests/brstm/brstm_codec_bad.brstm.ffprobe.txt",
        bfstm: false,
        probe: 66,
        header_error: Some(AVERROR_PATCHWELCOME),
    },
    BrstmFixture {
        name: "brstm_size_small",
        input: "tests/brstm/brstm_size_small.brstm.hex",
        reference: "tests/brstm/brstm_size_small.brstm.ffprobe.txt",
        bfstm: false,
        probe: 66,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    BrstmFixture {
        name: "brstm_h1_big",
        input: "tests/brstm/brstm_h1_big.brstm.hex",
        reference: "tests/brstm/brstm_h1_big.brstm.ffprobe.txt",
        bfstm: false,
        probe: 66,
        header_error: Some(AVERROR_INVALIDDATA),
    },
];

#[test]
fn oracle_brstm_demux() {
    for f in BRSTM_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = if f.bfstm {
            BrstmDemuxer::new_bfstm()
        } else {
            BrstmDemuxer::new()
        };
        let r = parse_reference(f.reference);
        assert_probe_score(f.name, &r, f.probe);
        let Some(d) = demux_all(f.name, &mut demux, &data, f.probe, f.header_error) else {
            assert_eq!(r.rc, Some(1), "{}: ffprobe must have failed too", f.name);
            continue;
        };

        assert_eq!(
            d.ctx.format_name,
            if f.bfstm { "bfstm" } else { "brstm" },
            "{}: format name",
            f.name
        );
        assert_eq!(
            d.ctx.format_long_name,
            r.format_field("format_long_name").unwrap(),
            "{}: long name",
            f.name
        );
        assert_eq!(d.ctx.streams.len(), 1, "{}: stream count", f.name);

        let st = &d.ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: type",
            f.name
        );
        let expected_codec = match r.stream_field(0, "codec_name").unwrap() {
            "pcm_s16be_planar" => AV_CODEC_ID_PCM_S16BE_PLANAR,
            "pcm_s16le_planar" => AV_CODEC_ID_PCM_S16LE_PLANAR,
            "adpcm_thp" => AV_CODEC_ID_ADPCM_THP,
            "adpcm_thp_le" => AV_CODEC_ID_ADPCM_THP_LE,
            other => panic!("{}: unexpected codec {other}", f.name),
        };
        assert_eq!(st.codecpar.codec_id, expected_codec, "{}: codec", f.name);
        assert_eq!(
            st.codecpar.sample_rate,
            r.stream_field_i64(0, "sample_rate").unwrap() as i32,
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.nb_channels,
            r.stream_field_i64(0, "channels").unwrap() as i32,
            "{}: channels",
            f.name
        );
        // The demuxer only stores the count; upstream leaves the layout
        // to av_channel_layout_default (ffprobe: "unknown").
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: layout mask", f.name);
        assert_eq!(st.time_base, r.time_base(0), "{}: time base", f.name);
        assert_eq!(st.start_time, 0, "{}: start time", f.name);
        assert_eq!(
            st.duration,
            r.stream_field_i64(0, "duration_ts").unwrap(),
            "{}: duration",
            f.name
        );

        let is_adpcm =
            expected_codec == AV_CODEC_ID_ADPCM_THP || expected_codec == AV_CODEC_ID_ADPCM_THP_LE;
        assert_eq!(d.packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(
                p.flags & rustmpeg_util::pkt_flag::KEY,
                0,
                "{}: pkt {idx} key left to demux.c",
                f.name
            );
            assert_eq!(
                p.pts, AV_NOPTS_VALUE,
                "{}: pkt {idx} pts left to demux.c",
                f.name
            );
            if is_adpcm {
                // The ADPCM packet is synthesized: pos is N/A upstream too.
                assert_eq!(p.pos, -1, "{}: pkt {idx} pos", f.name);
                assert_eq!(rp.pos, None, "{}: pkt {idx} ffprobe pos", f.name);
                // duration is demuxer-owned for ADPCM.
                assert_eq!(
                    Some(p.duration),
                    rp.duration,
                    "{}: pkt {idx} duration",
                    f.name
                );
            } else {
                assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
                assert_eq!(
                    p.duration, 0,
                    "{}: pkt {idx} duration left to demux.c",
                    f.name
                );
                assert_eq!(
                    p.data(),
                    &data[p.pos as usize..p.pos as usize + p.size()],
                    "{}: pkt {idx} payload",
                    f.name
                );
            }
            // Payload oracle (ffprobe -show_data).
            assert_eq!(p.data(), rp.data, "{}: pkt {idx} payload", f.name);
        }
        // loop_start is format metadata upstream; it is kept on the demuxer.
        let ref_loop = r
            .format
            .iter()
            .find(|(k, _)| k == "TAG:loop_start")
            .map(|(_, v)| v.parse::<i64>().unwrap());
        assert_eq!(demux.loop_start, ref_loop, "{}: loop_start", f.name);
        assert_eq!(d.end, AVERROR_EOF, "{}: end", f.name);
    }
}

/// `brstm_read_seek` seeks to `data_start + block * block_size * channels`
/// and clamps out-of-range timestamps to the last block.
#[test]
fn brstm_read_seek_matches_c_math() {
    let data = load_hex("tests/brstm/brstm_adpcm_be.brstm.hex");
    let mut demux = BrstmDemuxer::new();
    let mut ctx = AVFormatContext::new("brstm_adpcm_be");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();

    // samples_per_block = 14, so ts 14 lands on block 1 (the last one).
    demux.read_seek(&mut ctx, &mut io, 14, false).unwrap();
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.size(), 52, "last block packet size");
    assert_eq!(pkt.duration, 14, "last block samples");
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "all blocks consumed"
    );

    // Out-of-range timestamps clamp to block_count - 1.
    demux.read_seek(&mut ctx, &mut io, i64::MAX, false).unwrap();
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.size(), 52, "clamped seek packet size");
}
