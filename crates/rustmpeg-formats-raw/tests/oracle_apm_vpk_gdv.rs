//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for three
//! small libavformat formats ported from release/9.1:
//!
//! * `apm` - `libavformat/apm.c` (Ubisoft Rayman 2 APM), demuxer and muxer
//! * `vpk` - `libavformat/vpk.c` (Sony PS2 VPK)
//! * `gdv` - `libavformat/gdv.c` (Gremlin Digital Video)
//!
//! Fixture bytes are embedded as hex under `tests/<fmt>/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -hide_banner -show_format -show_streams -show_packets -f <fmt>`)
//! by each directory's `gen_fixtures.py`. For APM the `*_remux.apm.hex`
//! references are the output of the real FFmpeg 9.1 muxer
//! (`ffmpeg -f apm -i <input> -c copy`), so the Rust muxer is required to be
//! byte-identical.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * packet `pts`/`dts`, the `K` flag on audio packets and duration
//!   interpolation happen in libavformat/demux.c. The tests assert the
//!   demuxers leave pts/dts = AV_NOPTS_VALUE, never set KEY on audio, and
//!   leave duration 0, except APM which fills `pkt->duration` itself and GDV
//!   which owns the KEY flag of the first video packet (palette side data).
//! * the CORRUPT flag is compared bit for bit for every packet.
//! * stream fields the demuxer sets are cross-checked against the reference.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_IMA_APM, AV_CODEC_ID_ADPCM_PSX, AV_CODEC_ID_GDV,
    AV_CODEC_ID_GREMLIN_DPCM, AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_PCM_U8,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{ApmDemuxer, ApmMuxer, GdvDemuxer, VpkDemuxer};
use rustmpeg_util::{
    pkt_flag, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AV_NOPTS_VALUE, AVRational,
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
// ffprobe reference parsing (default writer sections)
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
    side_data: Vec<String>,
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    rc: i32,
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
        SideData,
    }
    let mut mode = Mode::None;
    let mut pkt = RefPacket::default();
    let mut stream: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        match line {
            "[PACKET]" => {
                pkt = RefPacket::default();
                mode = Mode::Packet;
            }
            "[/PACKET]" => {
                r.packets.push(std::mem::take(&mut pkt));
                mode = Mode::None;
            }
            "[STREAM]" => {
                stream.clear();
                mode = Mode::Stream;
            }
            "[/STREAM]" => {
                r.streams.push(std::mem::take(&mut stream));
                mode = Mode::None;
            }
            "[FORMAT]" => mode = Mode::Format,
            "[SIDE_DATA]" => mode = Mode::SideData,
            "[/SIDE_DATA]" => mode = Mode::Packet,
            "[/FORMAT]" | "[stderr]" => mode = Mode::None,
            _ if line.starts_with("[rc=") => {
                r.rc = line[4..line.len() - 1].parse().unwrap();
            }
            _ => {
                if let Some((k, v)) = line.split_once('=') {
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
                        Mode::SideData => {
                            if k == "side_data_type" {
                                pkt.side_data.push(v.to_string());
                            }
                        }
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

    /// `codec_tag` as printed by ffprobe (`0x%08x`).
    fn codec_tag(&self, idx: usize) -> u32 {
        u32::from_str_radix(
            self.stream_field(idx, "codec_tag")
                .unwrap()
                .trim_start_matches("0x"),
            16,
        )
        .unwrap()
    }
}

// ---------------------------------------------------------------------------
// Shared packet checks
// ---------------------------------------------------------------------------

fn check_common(
    name: &str,
    idx: usize,
    p: &rustmpeg_util::AVPacket,
    rp: &RefPacket,
    ctx: &AVFormatContext,
    duration_owned: bool,
) {
    assert_eq!(p.stream_index, rp.stream_index, "{name}: pkt {idx} stream");
    assert_eq!(p.size(), rp.size, "{name}: pkt {idx} size");
    match rp.pos {
        Some(pos) => assert_eq!(p.pos, pos, "{name}: pkt {idx} pos"),
        None => assert_eq!(p.pos, -1, "{name}: pkt {idx} pos N/A"),
    }
    assert_eq!(
        p.flags & pkt_flag::CORRUPT != 0,
        rp.flags.contains('C'),
        "{name}: pkt {idx} corrupt (ffprobe {:?})",
        rp.flags
    );
    assert_eq!(
        p.pts, AV_NOPTS_VALUE,
        "{name}: pkt {idx} pts left to demux.c"
    );
    assert_eq!(
        p.dts, AV_NOPTS_VALUE,
        "{name}: pkt {idx} dts left to demux.c"
    );
    assert_eq!(
        p.time_base,
        ctx.streams[p.stream_index as usize].time_base,
        "{name}: pkt {idx} time base"
    );
    if duration_owned {
        assert_eq!(
            p.duration,
            rp.duration.unwrap_or(0),
            "{name}: pkt {idx} demuxer-owned duration"
        );
    } else {
        assert_eq!(
            p.duration, 0,
            "{name}: pkt {idx} duration left to demux.c"
        );
    }
}

/// Read all packets, then compare the end error.
fn read_all(
    demux: &mut dyn InputFormat,
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
) -> (Vec<rustmpeg_util::AVPacket>, i32) {
    let mut out = Vec::new();
    loop {
        match demux.read_packet(ctx, io) {
            Ok(p) => out.push(p),
            Err(e) => return (out, e),
        }
    }
}

// ---------------------------------------------------------------------------
// APM
// ---------------------------------------------------------------------------

struct ApmFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    channels: i32,
    layout_mask: u64,
    sample_rate: i32,
    block_align: i32,
    time_base: Option<(i32, i32)>,
    duration: i64,
    /// ffprobe could not open the stream (rate 0): no sections to compare.
    no_sections: bool,
    end: i32,
}

const APM_FIXTURES: &[ApmFixture] = &[
    ApmFixture {
        name: "apm_mono_basic",
        input: "tests/apm/apm_mono_basic.apm.hex",
        reference: "tests/apm/apm_mono_basic.ffprobe.txt",
        probe: 99,
        header_error: None,
        channels: 1,
        layout_mask: 0x4,
        sample_rate: 22050,
        block_align: 8,
        time_base: Some((1, 22050)),
        duration: 64,
        no_sections: false,
        end: AVERROR_EOF,
    },
    ApmFixture {
        name: "apm_stereo_basic",
        input: "tests/apm/apm_stereo_basic.apm.hex",
        reference: "tests/apm/apm_stereo_basic.ffprobe.txt",
        probe: 99,
        header_error: None,
        channels: 2,
        layout_mask: 0x3,
        sample_rate: 44100,
        block_align: 16,
        time_base: Some((1, 44100)),
        duration: 64,
        no_sections: false,
        end: AVERROR_EOF,
    },
    ApmFixture {
        name: "apm_partial",
        input: "tests/apm/apm_partial.apm.hex",
        reference: "tests/apm/apm_partial.ffprobe.txt",
        probe: 99,
        header_error: None,
        channels: 1,
        layout_mask: 0x4,
        sample_rate: 22050,
        block_align: 8,
        time_base: Some((1, 22050)),
        duration: 20,
        no_sections: false,
        end: AVERROR_EOF,
    },
    ApmFixture {
        name: "apm_multi_packet",
        input: "tests/apm/apm_multi_packet.apm.hex",
        reference: "tests/apm/apm_multi_packet.ffprobe.txt",
        probe: 99,
        header_error: None,
        channels: 1,
        layout_mask: 0x4,
        sample_rate: 22050,
        block_align: 8,
        time_base: Some((1, 22050)),
        duration: 8200,
        no_sections: false,
        end: AVERROR_EOF,
    },
    ApmFixture {
        // Header succeeds with time_base 0/1; the decoder rejects rate 0.
        name: "apm_rate0",
        input: "tests/apm/apm_rate0.apm.hex",
        reference: "tests/apm/apm_rate0.ffprobe.txt",
        probe: 99,
        header_error: None,
        channels: 1,
        layout_mask: 0x4,
        sample_rate: 0,
        block_align: 8,
        time_base: Some((0, 1)),
        duration: 32,
        no_sections: true,
        end: AVERROR_EOF,
    },
    ApmFixture {
        name: "apm_saved",
        input: "tests/apm/apm_saved.apm.hex",
        reference: "tests/apm/apm_saved.ffprobe.txt",
        probe: 99,
        header_error: Some(AVERROR_PATCHWELCOME),
        channels: 0,
        layout_mask: 0,
        sample_rate: 0,
        block_align: 0,
        time_base: None,
        duration: 0,
        no_sections: true,
        end: 0,
    },
    ApmFixture {
        name: "apm_bad_magic",
        input: "tests/apm/apm_bad_magic.apm.hex",
        reference: "tests/apm/apm_bad_magic.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 0,
        layout_mask: 0,
        sample_rate: 0,
        block_align: 0,
        time_base: None,
        duration: 0,
        no_sections: true,
        end: 0,
    },
    ApmFixture {
        name: "apm_bad_data_tag",
        input: "tests/apm/apm_bad_data_tag.apm.hex",
        reference: "tests/apm/apm_bad_data_tag.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 0,
        layout_mask: 0,
        sample_rate: 0,
        block_align: 0,
        time_base: None,
        duration: 0,
        no_sections: true,
        end: 0,
    },
    ApmFixture {
        name: "apm_bits8",
        input: "tests/apm/apm_bits8.apm.hex",
        reference: "tests/apm/apm_bits8.ffprobe.txt",
        probe: 99,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 0,
        layout_mask: 0,
        sample_rate: 0,
        block_align: 0,
        time_base: None,
        duration: 0,
        no_sections: true,
        end: 0,
    },
    ApmFixture {
        name: "apm_ch0",
        input: "tests/apm/apm_ch0.apm.hex",
        reference: "tests/apm/apm_ch0.ffprobe.txt",
        probe: 99,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 0,
        layout_mask: 0,
        sample_rate: 0,
        block_align: 0,
        time_base: None,
        duration: 0,
        no_sections: true,
        end: 0,
    },
    ApmFixture {
        name: "apm_ch3",
        input: "tests/apm/apm_ch3.apm.hex",
        reference: "tests/apm/apm_ch3.ffprobe.txt",
        probe: 99,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 0,
        layout_mask: 0,
        sample_rate: 0,
        block_align: 0,
        time_base: None,
        duration: 0,
        no_sections: true,
        end: 0,
    },
    ApmFixture {
        name: "apm_trunc_extradata",
        input: "tests/apm/apm_trunc_extradata.apm.hex",
        reference: "tests/apm/apm_trunc_extradata.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 0,
        layout_mask: 0,
        sample_rate: 0,
        block_align: 0,
        time_base: None,
        duration: 0,
        no_sections: true,
        end: 0,
    },
    ApmFixture {
        name: "apm_empty",
        input: "tests/apm/apm_empty.apm.hex",
        reference: "tests/apm/apm_empty.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 0,
        layout_mask: 0,
        sample_rate: 0,
        block_align: 0,
        time_base: None,
        duration: 0,
        no_sections: true,
        end: 0,
    },
];

#[test]
fn oracle_apm_demux() {
    for f in APM_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = ApmDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: reference rc", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ADPCM_IMA_APM, "{}: codec", f.name);
        assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{}: channels", f.name);
        assert_eq!(st.codecpar.ch_layout.mask, f.layout_mask, "{}: layout mask", f.name);
        assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{}: rate", f.name);
        assert_eq!(st.codecpar.block_align, f.block_align, "{}: block align", f.name);
        assert_eq!(st.codecpar.bits_per_coded_sample, 4, "{}: bits", f.name);
        assert_eq!(
            st.codecpar.bit_rate,
            i64::from(f.channels) * i64::from(f.sample_rate) * 4,
            "{}: bit rate",
            f.name
        );
        assert_eq!(st.codecpar.extradata.len(), 28, "{}: extradata", f.name);
        assert_eq!(st.start_time, 0, "{}: start_time", f.name);
        assert_eq!(st.duration, f.duration, "{}: duration", f.name);
        if let Some((n, d)) = f.time_base {
            assert_eq!(st.time_base, AVRational::new(n, d), "{}: time base", f.name);
        }

        if f.no_sections {
            // ffprobe failed in avformat_find_stream_info before printing
            // any section (rate 0).
            assert!(r.streams.is_empty() && r.format.is_empty(), "{}: ref", f.name);
            continue;
        }

        // Cross-check the demuxer-owned stream fields ffprobe prints.
        assert_eq!(
            i64::from(st.codecpar.sample_rate),
            r.stream_field(0, "sample_rate").unwrap().parse::<i64>().unwrap(),
            "{}: oracle rate",
            f.name
        );
        assert_eq!(
            i64::from(st.codecpar.ch_layout.nb_channels),
            r.stream_field(0, "channels").unwrap().parse::<i64>().unwrap(),
            "{}: oracle channels",
            f.name
        );
        assert_eq!(
            st.duration,
            r.stream_field(0, "duration_ts").unwrap().parse::<i64>().unwrap(),
            "{}: oracle duration",
            f.name
        );
        assert_eq!(st.time_base, r.time_base(0), "{}: oracle time base", f.name);
        assert_eq!(st.codecpar.codec_tag, r.codec_tag(0), "{}: oracle codec tag", f.name);
        assert_eq!(
            r.stream_field(0, "extradata_size").unwrap(),
            "28",
            "{}: oracle extradata",
            f.name
        );
        assert_eq!(
            ctx.format_name,
            r.format_field("format_name").unwrap(),
            "{}: oracle format",
            f.name
        );
        assert_eq!(
            ctx.format_long_name,
            r.format_field("format_long_name").unwrap(),
            "{}: oracle long format",
            f.name
        );

        let (pkts, end) = read_all(&mut demux, &mut ctx, &mut io);
        assert_eq!(pkts.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in pkts.iter().zip(r.packets.iter()).enumerate() {
            check_common(f.name, idx, p, rp, &ctx, true);
            assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key left to demux.c", f.name);
            let start = p.pos as usize;
            assert_eq!(
                p.data(),
                &data[start..start + p.size()],
                "{}: pkt {idx} payload",
                f.name
            );
        }
        assert_eq!(end, f.end, "{}: end error", f.name);
    }
}

#[test]
fn oracle_apm_mux() {
    // (input, reference remux produced by the real FFmpeg 9.1 muxer)
    let cases = [
        ("tests/apm/apm_mono_basic.apm.hex", "tests/apm/apm_mono_basic_remux.apm.hex"),
        ("tests/apm/apm_stereo_basic.apm.hex", "tests/apm/apm_stereo_basic_remux.apm.hex"),
        ("tests/apm/apm_multi_packet.apm.hex", "tests/apm/apm_multi_packet_remux.apm.hex"),
    ];
    for (input, expected) in cases {
        let data = load_hex(input);
        let mut demux = ApmDemuxer::new();
        let mut ctx = AVFormatContext::new("in.apm");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let mut pkts = Vec::new();
        while let Ok(p) = demux.read_packet(&mut ctx, &mut io) {
            pkts.push(p);
        }

        let expected = load_hex(expected);
        let mut mux = ApmMuxer::new();

        // Seekable trailer path (AvioWriteSeek).
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        for p in &pkts {
            mux.write_packet(&mut ctx, &mut out, p).unwrap();
        }
        mux.write_trailer_seekable(&mut out).unwrap();
        assert_eq!(out.as_bytes(), expected.as_slice(), "{input}: seekable mux");

        // Buffer-patching path (write_trailer + patch_header).
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        for p in &pkts {
            mux.write_packet(&mut ctx, &mut out, p).unwrap();
        }
        mux.write_trailer(&mut ctx, &mut out).unwrap();
        let mut bytes = out.into_bytes();
        mux.patch_header(&mut bytes).unwrap();
        assert_eq!(bytes, expected, "{input}: patched mux");
    }
}

#[test]
fn apm_probe_and_init_heuristics() {
    // Probe needs 100 bytes, the codec tag, "vs12" at 20 and "DATA" at 96.
    let mut hdr = vec![0u8; 100];
    hdr[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
    hdr[20..24].copy_from_slice(b"vs12");
    hdr[96..100].copy_from_slice(b"DATA");
    assert_eq!(ApmDemuxer::new().probe(&hdr), 99);
    assert_eq!(ApmDemuxer::new().probe(&hdr[..99]), 0);
    hdr[0..2].copy_from_slice(&0x2001u16.to_le_bytes());
    assert_eq!(ApmDemuxer::new().probe(&hdr), 0);
    hdr[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
    hdr[96..100].copy_from_slice(b"DATB");
    assert_eq!(ApmDemuxer::new().probe(&hdr), 0);
    assert_eq!(ApmDemuxer::new().probe(&[]), 0);

    // Muxer init rejects >2 channels / wrong extradata.
    let mut mux = ApmMuxer::new();
    let mut ctx = AVFormatContext::new("x");
    {
        let st = ctx.new_stream();
        st.codecpar.ch_layout.nb_channels = 3;
        st.codecpar.sample_rate = 22050;
        st.codecpar.extradata = vec![0; 28];
    }
    let mut out = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut out).unwrap_err(), -22);

    let mut ctx = AVFormatContext::new("x");
    {
        let st = ctx.new_stream();
        st.codecpar.ch_layout.nb_channels = 1;
        st.codecpar.sample_rate = 22050;
        st.codecpar.extradata = vec![0; 20];
    }
    assert_eq!(mux.write_header(&mut ctx, &mut out).unwrap_err(), -22);
}

// ---------------------------------------------------------------------------
// VPK
// ---------------------------------------------------------------------------

struct VpkFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    sample_rate: i32,
    channels: i32,
    block_align: i32,
    time_base: Option<(i32, i32)>,
    duration: i64,
    data_start: u32,
    end: i32,
}

const VPK_FIXTURES: &[VpkFixture] = &[
    VpkFixture {
        name: "vpk_basic",
        input: "tests/vpk/vpk_basic.vpk.hex",
        reference: "tests/vpk/vpk_basic.ffprobe.txt",
        probe: 0, // "VPK " bytes score 0 (upstream LE/BE tag trap)
        header_error: None,
        sample_rate: 32000,
        channels: 2,
        block_align: 512,
        time_base: Some((1, 32000)),
        duration: 1750,
        data_start: 0x20,
        end: AVERROR_EOF,
    },
    VpkFixture {
        name: "vpk_mono",
        input: "tests/vpk/vpk_mono.vpk.hex",
        reference: "tests/vpk/vpk_mono.ffprobe.txt",
        probe: 0,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        block_align: 256,
        time_base: Some((1, 22050)),
        duration: 875,
        data_start: 0x20,
        end: AVERROR_EOF,
    },
    VpkFixture {
        name: "vpk_one_block",
        input: "tests/vpk/vpk_one_block.vpk.hex",
        reference: "tests/vpk/vpk_one_block.ffprobe.txt",
        probe: 0,
        header_error: None,
        sample_rate: 32000,
        channels: 2,
        block_align: 512,
        time_base: Some((1, 32000)),
        duration: 700,
        data_start: 0x20,
        end: AVERROR_EOF,
    },
    VpkFixture {
        name: "vpk_trunc",
        input: "tests/vpk/vpk_trunc.vpk.hex",
        reference: "tests/vpk/vpk_trunc.ffprobe.txt",
        probe: 0,
        header_error: None,
        sample_rate: 32000,
        channels: 2,
        block_align: 512,
        time_base: Some((1, 32000)),
        duration: 1750,
        data_start: 0x20,
        end: AVERROR_EOF,
    },
    VpkFixture {
        name: "vpk_rate0",
        input: "tests/vpk/vpk_rate0.vpk.hex",
        reference: "tests/vpk/vpk_rate0.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        time_base: None,
        duration: 0,
        data_start: 0,
        end: 0,
    },
    VpkFixture {
        name: "vpk_align0",
        input: "tests/vpk/vpk_align0.vpk.hex",
        reference: "tests/vpk/vpk_align0.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        time_base: None,
        duration: 0,
        data_start: 0,
        end: 0,
    },
    VpkFixture {
        name: "vpk_ch0",
        input: "tests/vpk/vpk_ch0.vpk.hex",
        reference: "tests/vpk/vpk_ch0.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        time_base: None,
        duration: 0,
        data_start: 0,
        end: 0,
    },
    VpkFixture {
        name: "vpk_offset_bad",
        input: "tests/vpk/vpk_offset_bad.vpk.hex",
        reference: "tests/vpk/vpk_offset_bad.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        time_base: None,
        duration: 0,
        data_start: 0,
        end: 0,
    },
    VpkFixture {
        name: "vpk_empty",
        input: "tests/vpk/vpk_empty.vpk.hex",
        reference: "tests/vpk/vpk_empty.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        time_base: None,
        duration: 0,
        data_start: 0,
        end: 0,
    },
];

/// Recompute the demuxer's block layout from the stream fields and return
/// the expected payload of packet `idx` (the last block is assembled per
/// channel with the tail skipped).
fn vpk_expected_payload(data: &[u8], st: &AVStream, data_start: u32, idx: usize) -> Vec<u8> {
    let channels = st.codecpar.ch_layout.nb_channels as u32;
    let samples_per_block =
        (st.codecpar.block_align as i64 / i64::from(channels)) * 28 / 16;
    let block_count = ((st.duration + samples_per_block - 1) / samples_per_block) as u32;
    let last_block_size = ((st.duration - (i64::from(block_count) - 1) * samples_per_block) * 16
        / 28
        * i64::from(channels)) as u32;

    if (idx as u32) + 1 < block_count {
        let start = data_start as usize + idx * st.codecpar.block_align as usize;
        return data[start..start + st.codecpar.block_align as usize].to_vec();
    }
    // Last block: read `size` bytes per channel, skip the unused tail.
    let size = (last_block_size / channels) as usize;
    let skip = ((st.codecpar.block_align as u32).wrapping_sub(last_block_size) / channels) as usize;
    let mut cursor = data_start as usize + (block_count as usize - 1) * st.codecpar.block_align as usize;
    let mut out = Vec::with_capacity(last_block_size as usize);
    for _ in 0..channels {
        out.extend_from_slice(&data[cursor..cursor + size]);
        cursor += size + skip;
    }
    out
}

#[test]
fn oracle_vpk_demux() {
    for f in VPK_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = VpkDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: reference rc", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ADPCM_PSX, "{}: codec", f.name);
        assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{}: rate", f.name);
        assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{}: channels", f.name);
        assert_eq!(st.codecpar.block_align, f.block_align, "{}: block align", f.name);
        assert_eq!(st.duration, f.duration, "{}: duration", f.name);
        if let Some((n, d)) = f.time_base {
            assert_eq!(st.time_base, AVRational::new(n, d), "{}: time base", f.name);
        }

        assert_eq!(
            i64::from(st.codecpar.sample_rate),
            r.stream_field(0, "sample_rate").unwrap().parse::<i64>().unwrap(),
            "{}: oracle rate",
            f.name
        );
        assert_eq!(
            i64::from(st.codecpar.ch_layout.nb_channels),
            r.stream_field(0, "channels").unwrap().parse::<i64>().unwrap(),
            "{}: oracle channels",
            f.name
        );
        assert_eq!(
            st.duration,
            r.stream_field(0, "duration_ts").unwrap().parse::<i64>().unwrap(),
            "{}: oracle duration",
            f.name
        );
        assert_eq!(st.time_base, r.time_base(0), "{}: oracle time base", f.name);
        assert_eq!(st.codecpar.codec_tag, r.codec_tag(0), "{}: oracle codec tag", f.name);
        assert_eq!(
            ctx.format_name,
            r.format_field("format_name").unwrap(),
            "{}: oracle format",
            f.name
        );
        assert_eq!(
            ctx.format_long_name,
            r.format_field("format_long_name").unwrap(),
            "{}: oracle long format",
            f.name
        );

        let (pkts, end) = read_all(&mut demux, &mut ctx, &mut io);
        assert_eq!(pkts.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in pkts.iter().zip(r.packets.iter()).enumerate() {
            check_common(f.name, idx, p, rp, &ctx, false);
            assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key left to demux.c", f.name);
            assert_eq!(
                p.data(),
                vpk_expected_payload(&data, &ctx.streams[0], f.data_start, idx),
                "{}: pkt {idx} payload",
                f.name
            );
        }
        assert_eq!(end, f.end, "{}: end error", f.name);

        // Seek: the timestamp is divided by the ADPCM PSX samples per block
        // and the position is data_start + block * block_align.
        let mut io2 = MemoryIo::from_slice(&data);
        demux.read_seek(&mut ctx, &mut io2, 448, false).unwrap();
        assert_eq!(
            AvioRead::avio_tell(&mut io2),
            i64::from(f.data_start) + i64::from(f.block_align),
            "{}: seek",
            f.name
        );
    }
}

#[test]
fn vpk_probe_heuristics() {
    // The upstream probe compares a little-endian read with a big-endian
    // tag: "VPK " scores 0, the byte-swapped magic (" KPV") scores 66.
    assert_eq!(VpkDemuxer::new().probe(b"VPK "), 0);
    assert_eq!(VpkDemuxer::new().probe(b" KPV"), 66);
    assert_eq!(VpkDemuxer::new().probe(b"VPK"), 0);
    assert_eq!(VpkDemuxer::new().probe(b"VPKX"), 0);
    assert_eq!(VpkDemuxer::new().probe(&[]), 0);
}

// ---------------------------------------------------------------------------
// GDV
// ---------------------------------------------------------------------------

struct GdvAudio {
    codec_id: i32,
    channels: i32,
    sample_rate: i32,
}

struct GdvFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    width: i32,
    height: i32,
    fps: i32,
    nb_frames: i64,
    audio: Option<GdvAudio>,
    palette: bool,
    end: i32,
}

const GDV_FIXTURES: &[GdvFixture] = &[
    GdvFixture {
        name: "gdv_video_only",
        input: "tests/gdv/gdv_video_only.gdv.hex",
        reference: "tests/gdv/gdv_video_only.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 200,
        fps: 12,
        nb_frames: 2,
        audio: None,
        palette: false,
        end: AVERROR_INVALIDDATA,
    },
    GdvFixture {
        name: "gdv_audio_video",
        input: "tests/gdv/gdv_audio_video.gdv.hex",
        reference: "tests/gdv/gdv_audio_video.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 200,
        fps: 12,
        nb_frames: 2,
        audio: Some(GdvAudio {
            codec_id: AV_CODEC_ID_PCM_U8,
            channels: 1,
            sample_rate: 1200,
        }),
        palette: false,
        end: AVERROR_EOF,
    },
    GdvFixture {
        name: "gdv_8bit_pal",
        input: "tests/gdv/gdv_8bit_pal.gdv.hex",
        reference: "tests/gdv/gdv_8bit_pal.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 200,
        fps: 12,
        nb_frames: 2,
        audio: None,
        palette: true,
        end: AVERROR_INVALIDDATA,
    },
    GdvFixture {
        name: "gdv_fixed_size",
        input: "tests/gdv/gdv_fixed_size.gdv.hex",
        reference: "tests/gdv/gdv_fixed_size.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 167,
        fps: 12,
        nb_frames: 2,
        audio: None,
        palette: false,
        end: AVERROR_INVALIDDATA,
    },
    GdvFixture {
        name: "gdv_fixed_unknown",
        input: "tests/gdv/gdv_fixed_unknown.gdv.hex",
        reference: "tests/gdv/gdv_fixed_unknown.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 240,
        fps: 12,
        nb_frames: 2,
        audio: None,
        palette: false,
        end: AVERROR_INVALIDDATA,
    },
    GdvFixture {
        name: "gdv_s16_audio",
        input: "tests/gdv/gdv_s16_audio.gdv.hex",
        reference: "tests/gdv/gdv_s16_audio.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 200,
        fps: 12,
        nb_frames: 2,
        audio: Some(GdvAudio {
            codec_id: AV_CODEC_ID_PCM_S16LE,
            channels: 1,
            sample_rate: 1200,
        }),
        palette: false,
        end: AVERROR_EOF,
    },
    GdvFixture {
        name: "gdv_dpcm_audio",
        input: "tests/gdv/gdv_dpcm_audio.gdv.hex",
        reference: "tests/gdv/gdv_dpcm_audio.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 200,
        fps: 12,
        nb_frames: 2,
        audio: Some(GdvAudio {
            codec_id: AV_CODEC_ID_GREMLIN_DPCM,
            channels: 1,
            sample_rate: 1200,
        }),
        palette: false,
        end: AVERROR_EOF,
    },
    GdvFixture {
        name: "gdv_chunk_short",
        input: "tests/gdv/gdv_chunk_short.gdv.hex",
        reference: "tests/gdv/gdv_chunk_short.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 200,
        fps: 12,
        nb_frames: 2,
        audio: None,
        palette: false,
        end: AVERROR_EOF,
    },
    GdvFixture {
        name: "gdv_fps0",
        input: "tests/gdv/gdv_fps0.gdv.hex",
        reference: "tests/gdv/gdv_fps0.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        width: 0,
        height: 0,
        fps: 0,
        nb_frames: 0,
        audio: None,
        palette: false,
        end: 0,
    },
    GdvFixture {
        // Header is fine; the first chunk magic is wrong.
        name: "gdv_bad_chunk",
        input: "tests/gdv/gdv_bad_chunk.gdv.hex",
        reference: "tests/gdv/gdv_bad_chunk.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 200,
        fps: 12,
        nb_frames: 2,
        audio: None,
        palette: false,
        end: AVERROR_INVALIDDATA,
    },
    GdvFixture {
        name: "gdv_empty",
        input: "tests/gdv/gdv_empty.gdv.hex",
        reference: "tests/gdv/gdv_empty.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        width: 0,
        height: 0,
        fps: 0,
        nb_frames: 0,
        audio: None,
        palette: false,
        end: 0,
    },
];

#[test]
fn oracle_gdv_demux() {
    for f in GDV_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = GdvDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: reference rc", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{}: vtype", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_GDV, "{}: vcodec", f.name);
        assert_eq!(st.codecpar.width, f.width, "{}: width", f.name);
        assert_eq!(st.codecpar.height, f.height, "{}: height", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: vtag", f.name);
        assert_eq!(st.start_time, 0, "{}: vstart", f.name);
        assert_eq!(st.nb_frames, f.nb_frames, "{}: nb_frames", f.name);
        assert_eq!(st.duration, f.nb_frames, "{}: duration", f.name);
        assert_eq!(st.time_base, AVRational::new(1, f.fps), "{}: vtime base", f.name);

        // Cross-check against ffprobe's stream section.
        assert_eq!(
            st.codecpar.width,
            r.stream_field(0, "width").unwrap().parse::<i32>().unwrap(),
            "{}: oracle width",
            f.name
        );
        assert_eq!(
            st.codecpar.height,
            r.stream_field(0, "height").unwrap().parse::<i32>().unwrap(),
            "{}: oracle height",
            f.name
        );
        assert_eq!(st.time_base, r.time_base(0), "{}: oracle vtime base", f.name);
        assert_eq!(
            st.duration,
            r.stream_field(0, "duration_ts").unwrap().parse::<i64>().unwrap(),
            "{}: oracle duration",
            f.name
        );
        assert_eq!(
            ctx.format_name,
            r.format_field("format_name").unwrap(),
            "{}: oracle format",
            f.name
        );
        assert_eq!(
            ctx.format_long_name,
            r.format_field("format_long_name").unwrap(),
            "{}: oracle long format",
            f.name
        );

        if let Some(a) = &f.audio {
            let ast = &ctx.streams[1];
            assert_eq!(ast.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: atype", f.name);
            assert_eq!(ast.codecpar.codec_id, a.codec_id, "{}: acodec", f.name);
            assert_eq!(ast.codecpar.ch_layout.nb_channels, a.channels, "{}: achannels", f.name);
            assert_eq!(ast.codecpar.sample_rate, a.sample_rate, "{}: arate", f.name);
            assert_eq!(ast.codecpar.codec_tag, 0, "{}: atag", f.name);
            assert_eq!(ast.start_time, 0, "{}: astart", f.name);
            assert_eq!(
                ast.time_base,
                AVRational::new(1, a.sample_rate),
                "{}: atime base",
                f.name
            );
            assert_eq!(
                ast.codecpar.sample_rate,
                r.stream_field(1, "sample_rate").unwrap().parse::<i32>().unwrap(),
                "{}: oracle arate",
                f.name
            );
            assert_eq!(
                ast.codecpar.ch_layout.nb_channels,
                r.stream_field(1, "channels").unwrap().parse::<i32>().unwrap(),
                "{}: oracle achannels",
                f.name
            );
            assert_eq!(ast.time_base, r.time_base(1), "{}: oracle atime base", f.name);
        } else {
            assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        }

        // Expected palette for the first video packet (zeros without one).
        let mut expected_pal = vec![0u8; 256 * 4];
        if f.palette {
            const PAL_OFF: usize = 24;
            expected_pal.clear();
            for i in 0..256 {
                let r = u32::from(data[PAL_OFF + i * 3]);
                let g = u32::from(data[PAL_OFF + i * 3 + 1]);
                let b = u32::from(data[PAL_OFF + i * 3 + 2]);
                let c = (0xFFu32 << 24) | (r << 18) | (g << 10) | (b << 2);
                expected_pal.extend_from_slice(&c.to_ne_bytes());
            }
        }

        let (pkts, end) = read_all(&mut demux, &mut ctx, &mut io);
        assert_eq!(pkts.len(), r.packets.len(), "{}: packet count", f.name);
        let mut first_video = true;
        for (idx, (p, rp)) in pkts.iter().zip(r.packets.iter()).enumerate() {
            check_common(f.name, idx, p, rp, &ctx, false);
            if p.stream_index == 0 {
                // The demuxer owns the KEY flag of the first video packet.
                assert_eq!(
                    p.flags & pkt_flag::KEY != 0,
                    rp.flags.contains('K'),
                    "{}: pkt {idx} key",
                    f.name
                );
            } else {
                // demux.c marks audio packets as key.
                assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} audio key", f.name);
            }
            let start = p.pos as usize;
            assert_eq!(
                p.data(),
                &data[start..start + p.size()],
                "{}: pkt {idx} payload",
                f.name
            );

            let has_pal = p.side_data.iter().any(|(t, d)| {
                *t == rustmpeg_formats_raw::gdv::AV_PKT_DATA_PALETTE
                    && d.len() == rustmpeg_formats_raw::gdv::AVPALETTE_SIZE
            });
            if p.stream_index == 0 && first_video {
                first_video = false;
                assert!(has_pal, "{}: pkt {idx} palette side data", f.name);
                assert!(
                    rp.side_data.iter().any(|s| s == "Palette"),
                    "{}: pkt {idx} oracle palette side data",
                    f.name
                );
                let (_, pal) = p
                    .side_data
                    .iter()
                    .find(|(t, _)| *t == rustmpeg_formats_raw::gdv::AV_PKT_DATA_PALETTE)
                    .unwrap();
                assert_eq!(*pal, expected_pal, "{}: pkt {idx} palette bytes", f.name);
            } else {
                assert!(!has_pal, "{}: pkt {idx} unexpected palette", f.name);
            }
        }
        assert_eq!(end, f.end, "{}: end error", f.name);
    }
}

#[test]
fn gdv_probe_heuristics() {
    assert_eq!(GdvDemuxer::new().probe(&0x2911_1994u32.to_le_bytes()), 100);
    assert_eq!(GdvDemuxer::new().probe(&0x2911_1995u32.to_le_bytes()), 0);
    assert_eq!(GdvDemuxer::new().probe(&[0x94, 0x19, 0x11]), 0);
    assert_eq!(GdvDemuxer::new().probe(&[]), 0);
}
