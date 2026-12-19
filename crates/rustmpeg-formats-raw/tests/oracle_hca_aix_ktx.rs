//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small formats ported from release/9.1 into `rustmpeg-formats-raw`:
//!
//! * `hca` - `libavformat/hca.c`    (CRI HCA demuxer)
//! * `aix` - `libavformat/aixdec.c` (CRI AIX demuxer)
//! * `ktx` - `libavformat/ktxdec.c` (KTX 1.0 ASTC demuxer) and
//!           `libavformat/ktxenc.c` (KTX 1.0 ASTC muxer)
//!
//! Fixtures and expectations live under `tests/<fmt>/`; the `*.ffprobe.txt`
//! files are real ffprobe 9.1 output captured at dev time by the
//! `gen_fixtures.py` in each directory. The KTX muxer references
//! (`<name>.out.ktx.hex`) are the system ffmpeg 9.1 muxer output for the
//! demux -> mux round trip, so the muxer must reproduce them byte for byte.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * pts/dts interpolation and the video packet duration are produced by
//!   `compute_pkt_fields()` in libavformat/demux.c. The tests assert the
//!   demuxers leave pts/dts = AV_NOPTS_VALUE, and compare duration only where
//!   the demuxer sets it (HCA 1024, AIX per-packet BE16).
//! * the `K` flag is added downstream for audio and by demux.c for video;
//!   only KTX sets AV_PKT_FLAG_KEY itself. The CORRUPT flag is compared bit
//!   for bit.
//! * ffprobe stops its packet loop silently on a demuxer error
//!   (`while (!av_read_frame(...))`), so error-only fixtures still pin the
//!   stream/format fields while the exact end error is asserted against the
//!   literal C return value.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_ADX, AV_CODEC_ID_ASTC, AV_CODEC_ID_HCA, AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::profiles::{
    AV_PROFILE_ASTC_HDR, AV_PROFILE_ASTC_LDR_SRGB, AV_PROFILE_ASTC_LINEAR_ANY,
};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{AixDemuxer, HcaDemuxer, KtxDemuxer, KtxMuxer, KtxOrientation};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational, pkt_flag,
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
}

impl RefPacket {
    fn corrupt(&self) -> bool {
        self.flags.contains('C')
    }
    fn key(&self) -> bool {
        self.flags.contains('K')
    }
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

    fn time_base(&self, idx: usize) -> AVRational {
        let tb = self.stream_field(idx, "time_base").unwrap();
        let (n, d) = tb.split_once('/').unwrap();
        AVRational::new(n.parse().unwrap(), d.parse().unwrap())
    }

    fn codec_tag(&self, idx: usize) -> u32 {
        u32::from_str_radix(
            self.stream_field(idx, "codec_tag")
                .unwrap()
                .trim_start_matches("0x"),
            16,
        )
        .unwrap()
    }

    fn has_streams(&self) -> bool {
        !self.streams.is_empty()
    }
}

/// Check the packet sequence a demuxer owns against the ffprobe reference.
///
/// * `duration_owned` - the demuxer sets AVPacket.duration.
/// * `key_owned` - the demuxer sets AV_PKT_FLAG_KEY (otherwise the local
///   packet must not have it; ffprobe's K may come from demux.c).
/// * `payload_offset` - header bytes between `pkt.pos` and the payload.
fn check_packets(
    name: &str,
    demux: &mut dyn InputFormat,
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    r: &Reference,
    end: i32,
    duration_owned: bool,
    key_owned: bool,
    data: &[u8],
    payload_offset: i64,
) {
    for (idx, rp) in r.packets.iter().enumerate() {
        let p = demux
            .read_packet(ctx, io)
            .unwrap_or_else(|e| panic!("{name}: packet {idx} error {e}"));
        assert_eq!(p.stream_index, rp.stream_index, "{name}: pkt {idx} stream");
        assert_eq!(p.size(), rp.size, "{name}: pkt {idx} size");
        match rp.pos {
            Some(pos) => {
                assert_eq!(p.pos, pos, "{name}: pkt {idx} pos");
                let start = (pos + payload_offset) as usize;
                assert_eq!(
                    p.data(),
                    &data[start..start + p.size()],
                    "{name}: pkt {idx} payload"
                );
            }
            None => {
                assert_eq!(p.pos, -1, "{name}: pkt {idx} pos N/A");
                assert_eq!(p.size(), 0, "{name}: pkt {idx} empty");
            }
        }
        assert_eq!(
            p.flags & pkt_flag::CORRUPT != 0,
            rp.corrupt(),
            "{name}: pkt {idx} corrupt (ffprobe {:?})",
            rp.flags
        );
        if key_owned {
            assert_eq!(p.is_key(), rp.key(), "{name}: pkt {idx} key");
        } else {
            assert_eq!(p.flags & pkt_flag::KEY, 0, "{name}: pkt {idx} key left to demux.c");
        }
        assert_eq!(p.pts, AV_NOPTS_VALUE, "{name}: pkt {idx} pts left to demux.c");
        assert_eq!(p.dts, AV_NOPTS_VALUE, "{name}: pkt {idx} dts left to demux.c");
        if duration_owned && rp.size > 0 {
            assert_eq!(
                p.duration,
                rp.duration.unwrap_or(0),
                "{name}: pkt {idx} demuxer-owned duration"
            );
        } else if !duration_owned {
            assert_eq!(p.duration, 0, "{name}: pkt {idx} duration left to demux.c");
        }
        if p.size() > 0 && p.stream_index >= 0 {
            assert_eq!(
                p.time_base,
                ctx.streams[p.stream_index as usize].time_base,
                "{name}: pkt {idx} time base"
            );
        }
    }
    let err = demux
        .read_packet(ctx, io)
        .err()
        .unwrap_or_else(|| panic!("{name}: expected end error {end}, got a packet"));
    assert_eq!(err, end, "{name}: end error");
}

// ---------------------------------------------------------------------------
// HCA
// ---------------------------------------------------------------------------

struct HcaFixture {
    name: &'static str,
    probe: i32,
    header_error: Option<i32>,
    channels: i32,
    sample_rate: i32,
    block_align: i32,
    duration: i64,
    end: i32,
    /// ffprobe printed stream fields (the HCA decoder rejects some layouts).
    oracle: bool,
}

const HCA_FIXTURES: &[HcaFixture] = &[
    HcaFixture { name: "hca_basic", probe: 33, header_error: None, channels: 1, sample_rate: 44100, block_align: 256, duration: 2048, end: AVERROR_EOF, oracle: true },
    HcaFixture { name: "hca_stereo", probe: 33, header_error: None, channels: 2, sample_rate: 44100, block_align: 256, duration: 2048, end: AVERROR_EOF, oracle: true },
    HcaFixture { name: "hca_comp", probe: 33, header_error: None, channels: 2, sample_rate: 44100, block_align: 256, duration: 2048, end: AVERROR_EOF, oracle: false },
    HcaFixture { name: "hca_dec", probe: 33, header_error: None, channels: 1, sample_rate: 48000, block_align: 64, duration: 3072, end: AVERROR_EOF, oracle: true },
    HcaFixture { name: "hca_rate24", probe: 33, header_error: None, channels: 1, sample_rate: 0x0012_3456, block_align: 8, duration: 1024, end: AVERROR_EOF, oracle: true },
    HcaFixture { name: "hca_ch0", probe: 33, header_error: None, channels: 0, sample_rate: 44100, block_align: 8, duration: 1024, end: AVERROR_EOF, oracle: false },
    HcaFixture { name: "hca_offset8", probe: 33, header_error: Some(AVERROR_INVALIDDATA), channels: 0, sample_rate: 0, block_align: 0, duration: 0, end: 0, oracle: false },
    HcaFixture { name: "hca_offset9", probe: 33, header_error: Some(AVERROR_INVALIDDATA), channels: 0, sample_rate: 0, block_align: 0, duration: 0, end: 0, oracle: false },
    HcaFixture { name: "hca_bad_fmt", probe: 0, header_error: Some(AVERROR_INVALIDDATA), channels: 0, sample_rate: 0, block_align: 0, duration: 0, end: 0, oracle: false },
    HcaFixture { name: "hca_bad_chunk", probe: 33, header_error: Some(AVERROR_INVALIDDATA), channels: 0, sample_rate: 0, block_align: 0, duration: 0, end: 0, oracle: false },
    HcaFixture { name: "hca_blocksize7", probe: 33, header_error: Some(AVERROR_INVALIDDATA), channels: 0, sample_rate: 0, block_align: 0, duration: 0, end: 0, oracle: false },
    HcaFixture { name: "hca_trunc", probe: 33, header_error: None, channels: 1, sample_rate: 44100, block_align: 256, duration: 2048, end: AVERROR_EOF, oracle: true },
    HcaFixture { name: "hca_no_payload", probe: 33, header_error: None, channels: 1, sample_rate: 44100, block_align: 256, duration: 2048, end: AVERROR_EOF, oracle: true },
    HcaFixture { name: "hca_probe_short", probe: 0, header_error: Some(AVERROR_INVALIDDATA), channels: 0, sample_rate: 0, block_align: 0, duration: 0, end: 0, oracle: false },
    HcaFixture { name: "hca_probe_bad_magic", probe: 0, header_error: Some(AVERROR_INVALIDDATA), channels: 0, sample_rate: 0, block_align: 0, duration: 0, end: 0, oracle: false },
    HcaFixture { name: "hca_probe_bad_fmt", probe: 0, header_error: Some(AVERROR_INVALIDDATA), channels: 0, sample_rate: 0, block_align: 0, duration: 0, end: 0, oracle: false },
    HcaFixture { name: "hca_offset_past_eof", probe: 33, header_error: Some(AVERROR_INVALIDDATA), channels: 0, sample_rate: 0, block_align: 0, duration: 0, end: 0, oracle: false },
    // 1024 * 0x400000 wraps to 0 in unsigned 32-bit arithmetic.
    HcaFixture { name: "hca_blockcount_wrap", probe: 33, header_error: None, channels: 1, sample_rate: 44100, block_align: 8, duration: 0, end: AVERROR_EOF, oracle: true },
];

fn be16(b: &[u8], off: usize) -> u32 {
    (u32::from(b[off]) << 8) | u32::from(b[off + 1])
}

#[test]
fn oracle_hca_demux() {
    for f in HCA_FIXTURES {
        let data = load_hex(&format!("tests/hca/{}.hca.hex", f.name));
        let r = parse_reference(&format!("tests/hca/{}.hca.ffprobe.txt", f.name));
        let mut demux = HcaDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert!(!r.has_streams(), "{}: ffprobe has streams despite error", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);
        assert_eq!(ctx.format_name, "hca", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "CRI HCA", "{}: long name", f.name);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_HCA, "{}: codec", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{}: channels", f.name);
        assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{}: rate", f.name);
        assert_eq!(st.codecpar.block_align, f.block_align, "{}: block align", f.name);
        assert_eq!(st.duration, f.duration, "{}: duration", f.name);
        assert_eq!(
            st.time_base,
            if f.sample_rate > 0 { AVRational::new(1, f.sample_rate) } else { AVRational::new(0, 1) },
            "{}: time base", f.name
        );

        // Extradata: "HCA\0", version, data offset, raw header tail, 10 key bytes.
        let data_offset = be16(&data, 6) as usize;
        assert_eq!(st.codecpar.extradata.len(), data_offset + 10, "{}: extradata size", f.name);
        assert_eq!(&st.codecpar.extradata[0..4], b"HCA\0", "{}: extradata tag", f.name);
        assert_eq!(&st.codecpar.extradata[4..6], &data[4..6], "{}: extradata version", f.name);
        assert_eq!(&st.codecpar.extradata[6..8], &data[6..8], "{}: extradata offset", f.name);
        assert_eq!(&st.codecpar.extradata[8..data_offset], &data[8..data_offset], "{}: extradata tail", f.name);
        assert_eq!(&st.codecpar.extradata[data_offset..], &[0u8; 10], "{}: extradata keys", f.name);

        if f.oracle {
            assert!(r.has_streams(), "{}: oracle stream expected", f.name);
            assert_eq!(
                i64::from(st.codecpar.ch_layout.nb_channels),
                r.stream_field(0, "channels").unwrap().parse::<i64>().unwrap(),
                "{}: oracle channels", f.name
            );
            assert_eq!(
                i64::from(st.codecpar.sample_rate),
                r.stream_field(0, "sample_rate").unwrap().parse::<i64>().unwrap(),
                "{}: oracle rate", f.name
            );
            assert_eq!(st.time_base, r.time_base(0), "{}: oracle time base", f.name);
            assert_eq!(st.codecpar.codec_tag, r.codec_tag(0), "{}: oracle codec tag", f.name);
            assert_eq!(
                st.duration,
                r.stream_field(0, "duration_ts").unwrap().parse::<i64>().unwrap(),
                "{}: oracle duration", f.name
            );
            assert_eq!(
                st.codecpar.extradata.len(),
                r.stream_field(0, "extradata_size").unwrap().parse::<usize>().unwrap(),
                "{}: oracle extradata size", f.name
            );
        }

        // HCA packets carry a demuxer-owned 1024 duration; the key flag is
        // left to demux.c, pos is the payload start (av_get_packet).
        if f.oracle {
            check_packets(f.name, &mut demux, &mut ctx, &mut io, &r, f.end, true, false, &data, 0);
        } else if f.header_error.is_none() {
            // ffprobe cannot decode this layout, but the demuxer still yields
            // block_count packets of block_align bytes before the end error.
            let expected_packets = (f.duration / 1024).max(0);
            for i in 0..expected_packets {
                let p = demux
                    .read_packet(&mut ctx, &mut io)
                    .unwrap_or_else(|e| panic!("{}: packet {i} error {e}", f.name));
                assert_eq!(p.stream_index, 0, "{}: pkt {i} stream", f.name);
                assert_eq!(p.size(), f.block_align as usize, "{}: pkt {i} size", f.name);
                assert_eq!(p.duration, 1024, "{}: pkt {i} duration", f.name);
                assert_eq!(p.pos, 0x40 + i * i64::from(f.block_align), "{}: pkt {i} pos", f.name);
                assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {i} pts", f.name);
            }
            assert_eq!(
                demux.read_packet(&mut ctx, &mut io).unwrap_err(),
                f.end,
                "{}: end error",
                f.name
            );
        }
    }
}

#[test]
fn hca_probe_heuristics() {
    let hdr = |magic: &[u8; 4], fmt: &[u8; 4]| {
        let mut b = magic.to_vec();
        b.extend_from_slice(&[0, 2, 0, 0]);
        b.extend_from_slice(fmt);
        b
    };
    assert_eq!(HcaDemuxer::new().probe(&hdr(b"HCA\0", b"fmt\0")), 33);
    // The 0x7f7f7f7f mask ignores the high bit of each magic byte.
    assert_eq!(HcaDemuxer::new().probe(&hdr(b"HCA\x80", b"fmt\x80")), 33);
    assert_eq!(HcaDemuxer::new().probe(&hdr(b"HCAX", b"fmt\0")), 0);
    assert_eq!(HcaDemuxer::new().probe(&hdr(b"HCA\0", b"fmX\0")), 0);
    assert_eq!(HcaDemuxer::new().probe(&hdr(b"HCA\0", b"fmt\0")), 33);
    assert_eq!(HcaDemuxer::new().probe(&[]), 0);
}

// ---------------------------------------------------------------------------
// AIX
// ---------------------------------------------------------------------------

struct AixFixture {
    name: &'static str,
    probe: i32,
    header_error: Option<i32>,
    /// Per-stream (sample_rate, channels); empty for header errors.
    streams: &'static [(i32, i32)],
    end: i32,
    /// ffprobe printed stream fields.
    oracle: bool,
}

const AIX_FIXTURES: &[AixFixture] = &[
    AixFixture { name: "aix_basic", probe: 100, header_error: None, streams: &[(44100, 2)], end: AVERROR_INVALIDDATA, oracle: true },
    AixFixture { name: "aix_2streams", probe: 100, header_error: None, streams: &[(44100, 2), (22050, 1)], end: AVERROR_INVALIDDATA, oracle: true },
    AixFixture { name: "aix_aixe", probe: 100, header_error: None, streams: &[(48000, 1), (32000, 2)], end: AVERROR_INVALIDDATA, oracle: true },
    AixFixture { name: "aix_seq_neg", probe: 100, header_error: None, streams: &[(44100, 2)], end: AVERROR_INVALIDDATA, oracle: true },
    AixFixture { name: "aix_bad_index", probe: 100, header_error: None, streams: &[(44100, 2)], end: AVERROR_INVALIDDATA, oracle: true },
    AixFixture { name: "aix_bad_count", probe: 100, header_error: None, streams: &[(44100, 2)], end: AVERROR_INVALIDDATA, oracle: true },
    AixFixture { name: "aix_bad_tag", probe: 100, header_error: None, streams: &[(44100, 2)], end: AVERROR_INVALIDDATA, oracle: true },
    AixFixture { name: "aix_size8", probe: 100, header_error: None, streams: &[(44100, 2)], end: AVERROR_INVALIDDATA, oracle: true },
    AixFixture { name: "aix_trunc_payload", probe: 100, header_error: None, streams: &[(44100, 2)], end: AVERROR_EOF, oracle: true },
    AixFixture { name: "aix_extradata_short", probe: 100, header_error: None, streams: &[(44100, 2)], end: AVERROR_INVALIDDATA, oracle: true },
    AixFixture { name: "aix_hdr_nseg0", probe: 100, header_error: Some(AVERROR_INVALIDDATA), streams: &[], end: 0, oracle: false },
    AixFixture { name: "aix_hdr_streamlist_ge", probe: 100, header_error: Some(AVERROR_INVALIDDATA), streams: &[], end: 0, oracle: false },
    AixFixture { name: "aix_hdr_nstreams0", probe: 100, header_error: Some(AVERROR_INVALIDDATA), streams: &[], end: 0, oracle: false },
    AixFixture { name: "aix_hdr_bad_aixp", probe: 100, header_error: Some(AVERROR_INVALIDDATA), streams: &[], end: 0, oracle: false },
    AixFixture { name: "aix_hdr_size8", probe: 100, header_error: Some(AVERROR_INVALIDDATA), streams: &[], end: 0, oracle: false },
    AixFixture { name: "aix_rate_neg", probe: 100, header_error: None, streams: &[(-2_147_483_648, 2)], end: AVERROR_INVALIDDATA, oracle: false },
    AixFixture { name: "aix_empty", probe: 0, header_error: Some(AVERROR_INVALIDDATA), streams: &[], end: 0, oracle: false },
    AixFixture { name: "aix_probe_short", probe: 0, header_error: Some(AVERROR_INVALIDDATA), streams: &[], end: 0, oracle: false },
    AixFixture { name: "aix_probe_bad_magic", probe: 0, header_error: Some(AVERROR_INVALIDDATA), streams: &[], end: 0, oracle: false },
    AixFixture { name: "aix_probe_bad_8", probe: 0, header_error: None, streams: &[(44100, 2)], end: AVERROR_INVALIDDATA, oracle: true },
    AixFixture { name: "aix_probe_bad_12", probe: 0, header_error: None, streams: &[(44100, 2)], end: AVERROR_INVALIDDATA, oracle: true },
];

#[test]
fn oracle_aix_demux() {
    for f in AIX_FIXTURES {
        let data = load_hex(&format!("tests/aix/{}.aix.hex", f.name));
        let r = parse_reference(&format!("tests/aix/{}.aix.ffprobe.txt", f.name));
        let mut demux = AixDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);
        assert_eq!(ctx.format_name, "aix", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "CRI AIX", "{}: long name", f.name);
        assert_eq!(ctx.streams.len(), f.streams.len(), "{}: stream count", f.name);
        for (i, st) in ctx.streams.iter().enumerate() {
            let (rate, ch) = f.streams[i];
            assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: st {i} type", f.name);
            assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ADPCM_ADX, "{}: st {i} codec", f.name);
            assert_eq!(st.codecpar.sample_rate, rate, "{}: st {i} rate", f.name);
            assert_eq!(st.codecpar.ch_layout.nb_channels, ch, "{}: st {i} channels", f.name);
            assert_eq!(
                st.time_base,
                if rate > 0 { AVRational::new(1, rate) } else { AVRational::new(0, 1) },
                "{}: st {i} time base", f.name
            );
        }
        if f.oracle {
            assert_eq!(r.streams.len(), f.streams.len(), "{}: oracle stream count", f.name);
            for (i, st) in ctx.streams.iter().enumerate() {
                assert_eq!(
                    i64::from(st.codecpar.sample_rate),
                    r.stream_field(i, "sample_rate").unwrap().parse::<i64>().unwrap(),
                    "{}: st {i} oracle rate", f.name
                );
                assert_eq!(
                    i64::from(st.codecpar.ch_layout.nb_channels),
                    r.stream_field(i, "channels").unwrap().parse::<i64>().unwrap(),
                    "{}: st {i} oracle channels", f.name
                );
                assert_eq!(st.time_base, r.time_base(i), "{}: st {i} oracle time base", f.name);
                assert_eq!(st.codecpar.codec_tag, r.codec_tag(i), "{}: st {i} oracle codec tag", f.name);
                match r.stream_field(i, "extradata_size") {
                    Some(v) => assert_eq!(
                        st.codecpar.extradata.len(),
                        v.parse::<usize>().unwrap(),
                        "{}: st {i} oracle extradata size",
                        f.name
                    ),
                    None => assert!(
                        st.codecpar.extradata.is_empty(),
                        "{}: st {i} extradata not in oracle",
                        f.name
                    ),
                }
            }
        }

        // AIX packets own their duration and pos (the chunk start); the
        // payload starts 16 bytes later. The empty negative-sequence packet
        // leaves every field at the AVPacket default. The decoder rejects the
        // negative sample rate, so that fixture is header-only.
        if f.oracle {
            check_packets(f.name, &mut demux, &mut ctx, &mut io, &r, f.end, true, false, &data, 16);
        }
    }
}

#[test]
fn aix_probe_heuristics() {
    let hdr = |magic: &[u8; 4], a: u32, b: u32| {
        let mut v = magic.to_vec();
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(&a.to_be_bytes());
        v.extend_from_slice(&b.to_be_bytes());
        v
    };
    assert_eq!(AixDemuxer::new().probe(&hdr(b"AIXF", 0x0100_0014, 0x800)), 100);
    assert_eq!(AixDemuxer::new().probe(&hdr(b"AIXF", 0x0100_0015, 0x800)), 0);
    assert_eq!(AixDemuxer::new().probe(&hdr(b"AIXF", 0x0100_0014, 0x801)), 0);
    assert_eq!(AixDemuxer::new().probe(&hdr(b"AIXG", 0x0100_0014, 0x800)), 0);
    assert_eq!(AixDemuxer::new().probe(&[]), 0);
}

// ---------------------------------------------------------------------------
// KTX
// ---------------------------------------------------------------------------

struct KtxFixture {
    name: &'static str,
    probe: i32,
    header_error: Option<i32>,
    width: i32,
    height: i32,
    profile: i32,
    format: i32,
    bx: u8,
    by: u8,
    /// End error; for a successful header the first read_packet owns it.
    end: i32,
    oracle: bool,
}

const KTX_FIXTURES: &[KtxFixture] = &[
    KtxFixture { name: "ktx_basic", probe: 99, header_error: None, width: 8, height: 8, profile: AV_PROFILE_ASTC_LDR_SRGB, format: 26, bx: 4, by: 4, end: AVERROR_EOF, oracle: true },
    KtxFixture { name: "ktx_linear", probe: 99, header_error: None, width: 16, height: 4, profile: AV_PROFILE_ASTC_LINEAR_ANY, format: 207, bx: 4, by: 4, end: AVERROR_EOF, oracle: true },
    KtxFixture { name: "ktx_flip", probe: 99, header_error: None, width: 8, height: 8, profile: AV_PROFILE_ASTC_LINEAR_ANY, format: 207, bx: 4, by: 4, end: AVERROR_EOF, oracle: true },
    KtxFixture { name: "ktx_srgb_flip", probe: 99, header_error: None, width: 8, height: 8, profile: AV_PROFILE_ASTC_LDR_SRGB, format: 26, bx: 4, by: 4, end: AVERROR_EOF, oracle: true },
    KtxFixture { name: "ktx_unknown_key", probe: 99, header_error: None, width: 8, height: 8, profile: AV_PROFILE_ASTC_LDR_SRGB, format: 26, bx: 4, by: 4, end: AVERROR_EOF, oracle: true },
    KtxFixture { name: "ktx_big_kv", probe: 99, header_error: None, width: 8, height: 8, profile: AV_PROFILE_ASTC_LDR_SRGB, format: 26, bx: 4, by: 4, end: AVERROR_EOF, oracle: true },
    KtxFixture { name: "ktx_no_kv", probe: 99, header_error: None, width: 8, height: 8, profile: AV_PROFILE_ASTC_LDR_SRGB, format: 26, bx: 4, by: 4, end: AVERROR_EOF, oracle: true },
    KtxFixture { name: "ktx_block_5x4", probe: 99, header_error: None, width: 10, height: 10, profile: AV_PROFILE_ASTC_LINEAR_ANY, format: 207, bx: 5, by: 4, end: AVERROR_EOF, oracle: true },
    KtxFixture { name: "ktx_block_6x5", probe: 99, header_error: None, width: 12, height: 10, profile: AV_PROFILE_ASTC_LINEAR_ANY, format: 207, bx: 6, by: 5, end: AVERROR_EOF, oracle: true },
    KtxFixture { name: "ktx_bad_magic", probe: 0, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_big_endian", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_gl_type", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_gl_type_size", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_gl_format", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_gl_base", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_w0", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_h0", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_depth", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_array", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_faces2", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_mips2", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_bad_gl_internal", probe: 0, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_image_size0", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_image_size_mismatch", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_trunc_image", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_no_image", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_kv_zero_entry", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_kv_entry_gt_left", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_kv_padded_gt_left", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_kv_leftover", probe: 99, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_short_header", probe: 0, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    KtxFixture { name: "ktx_probe_short", probe: 0, header_error: Some(AVERROR_INVALIDDATA), width: 0, height: 0, profile: 0, format: 0, bx: 0, by: 0, end: 0, oracle: false },
    // Header accepted, payload truncated: first packet read fails, and the
    // error is sticky.
    KtxFixture { name: "ktx_trunc_payload", probe: 99, header_error: None, width: 8, height: 8, profile: AV_PROFILE_ASTC_LDR_SRGB, format: 26, bx: 4, by: 4, end: AVERROR_INVALIDDATA, oracle: true },
];

/// The 16-byte `.astc`-style extradata the KTX demuxer synthesizes.
fn astc_extradata(bx: u8, by: u8, w: u32, h: u32) -> Vec<u8> {
    let mut e = vec![0u8; 16];
    e[0..4].copy_from_slice(&[0x13, 0xAB, 0xA1, 0x5C]);
    e[4] = bx;
    e[5] = by;
    e[6] = 1;
    e[7..10].copy_from_slice(&w.to_le_bytes()[..3]);
    e[10..13].copy_from_slice(&h.to_le_bytes()[..3]);
    e[13] = 1;
    e
}

#[test]
fn oracle_ktx_demux() {
    for f in KTX_FIXTURES {
        let data = load_hex(&format!("tests/ktx/{}.ktx.hex", f.name));
        let r = parse_reference(&format!("tests/ktx/{}.ktx.ffprobe.txt", f.name));
        let mut demux = KtxDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);
        assert_eq!(ctx.format_name, "ktx", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "KTX 1.0 (Khronos Texture) for ASTC", "{}: long name", f.name);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{}: type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ASTC, "{}: codec", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(st.codecpar.width, f.width, "{}: width", f.name);
        assert_eq!(st.codecpar.height, f.height, "{}: height", f.name);
        assert_eq!(st.codecpar.profile, f.profile, "{}: profile", f.name);
        assert_eq!(st.codecpar.format, f.format, "{}: pix fmt", f.name);
        assert_eq!(st.time_base, AVRational::new(1, 1), "{}: time base", f.name);
        assert_eq!(
            st.codecpar.extradata,
            astc_extradata(f.bx, f.by, f.width as u32, f.height as u32),
            "{}: extradata", f.name
        );
        if f.oracle {
            assert!(r.has_streams(), "{}: oracle stream expected", f.name);
            assert_eq!(
                i64::from(st.codecpar.width),
                r.stream_field(0, "width").unwrap().parse::<i64>().unwrap(),
                "{}: oracle width", f.name
            );
            assert_eq!(
                i64::from(st.codecpar.height),
                r.stream_field(0, "height").unwrap().parse::<i64>().unwrap(),
                "{}: oracle height", f.name
            );
            assert_eq!(st.time_base, r.time_base(0), "{}: oracle time base", f.name);
            assert_eq!(st.codecpar.codec_tag, r.codec_tag(0), "{}: oracle codec tag", f.name);
            assert_eq!(
                st.codecpar.extradata.len(),
                r.stream_field(0, "extradata_size").unwrap().parse::<usize>().unwrap(),
                "{}: oracle extradata size", f.name
            );
        }

        // KTX owns the KEY flag but not the duration (demux.c sets 1 for
        // video); pos is the payload start (av_get_packet).
        check_packets(f.name, &mut demux, &mut ctx, &mut io, &r, f.end, false, true, &data, 0);
    }
}

#[test]
fn ktx_orientation_parsing() {
    // The demuxer models upstream's display-matrix coded side data as a
    // plain field: S=l flips horizontally, T=u vertically.
    let cases = [
        ("ktx_basic", false, false),
        ("ktx_no_kv", false, false),
        ("ktx_flip", true, true),
        ("ktx_srgb_flip", true, false),
    ];
    for (name, hflip, vflip) in cases {
        let data = load_hex(&format!("tests/ktx/{name}.ktx.hex"));
        let mut demux = KtxDemuxer::new();
        let mut ctx = AVFormatContext::new(name);
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).expect("ktx header");
        assert_eq!(
            demux.orientation,
            KtxOrientation { hflip, vflip },
            "{name}: orientation"
        );
    }
}

#[test]
fn ktx_probe_heuristics() {
    let hdr = |gl_internal: u32| {
        let mut b = vec![0xAB];
        b.extend_from_slice(b"KTX 11");
        b.extend_from_slice(&[0xBB, 0x0D, 0x0A, 0x1A, 0x0A]);
        b.extend_from_slice(&[0u8; 16]);
        b.extend_from_slice(&gl_internal.to_le_bytes());
        b
    };
    assert_eq!(KtxDemuxer::new().probe(&hdr(0x93B0)), 99);
    assert_eq!(KtxDemuxer::new().probe(&hdr(0x93DD)), 99);
    assert_eq!(KtxDemuxer::new().probe(&hdr(0x93C0)), 0);
    assert_eq!(KtxDemuxer::new().probe(&hdr(0x1908)), 0);
    assert_eq!(KtxDemuxer::new().probe(&[]), 0);
    // 31 bytes is below the 32-byte minimum.
    assert_eq!(KtxDemuxer::new().probe(&hdr(0x93B0)[..31]), 0);
}

// ---------------------------------------------------------------------------
// KTX muxer: byte-identical against the system ffmpeg 9.1 output
// ---------------------------------------------------------------------------

const KTX_MUX_FIXTURES: &[(&str, &str)] = &[
    ("ktx_basic", "tests/ktx/ktx_basic.out.ktx.hex"),
    ("ktx_linear", "tests/ktx/ktx_linear.out.ktx.hex"),
    ("ktx_flip", "tests/ktx/ktx_flip.out.ktx.hex"),
    ("ktx_srgb_flip", "tests/ktx/ktx_srgb_flip.out.ktx.hex"),
    ("ktx_unknown_key", "tests/ktx/ktx_unknown_key.out.ktx.hex"),
    ("ktx_big_kv", "tests/ktx/ktx_big_kv.out.ktx.hex"),
    ("ktx_no_kv", "tests/ktx/ktx_no_kv.out.ktx.hex"),
    ("ktx_block_5x4", "tests/ktx/ktx_block_5x4.out.ktx.hex"),
    ("ktx_block_6x5", "tests/ktx/ktx_block_6x5.out.ktx.hex"),
];

#[test]
fn oracle_ktx_mux_byte_identical() {
    for (name, reference) in KTX_MUX_FIXTURES {
        let data = load_hex(&format!("tests/ktx/{name}.ktx.hex"));
        let expected = load_hex(reference);

        let mut demux = KtxDemuxer::new();
        let mut in_ctx = AVFormatContext::new(name);
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut in_ctx, &mut io).expect("ktx demux header");
        let pkt = demux.read_packet(&mut in_ctx, &mut io).expect("ktx demux packet");

        let mut mux = KtxMuxer::new();
        mux.orientation = demux.orientation;
        let mut out_ctx = AVFormatContext::new(name);
        out_ctx.streams = in_ctx.streams.clone();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut out_ctx, &mut out).expect("ktx mux header");
        mux.write_packet(&mut out_ctx, &mut out, &pkt).expect("ktx mux packet");
        mux.write_trailer(&mut out_ctx, &mut out).expect("ktx mux trailer");

        assert_eq!(
            out.into_bytes(),
            expected,
            "{name}: muxer output is not byte-identical to ffmpeg 9.1"
        );
    }
}

/// A minimal ASTC codecpar for muxer error tests.
fn astc_stream_ctx(ed: Vec<u8>, width: i32, height: i32, profile: i32) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("mux_err");
    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    st.codecpar.codec_id = AV_CODEC_ID_ASTC;
    st.codecpar.width = width;
    st.codecpar.height = height;
    st.codecpar.profile = profile;
    st.codecpar.extradata = ed;
    ctx
}

#[test]
fn ktx_mux_errors() {
    let extra = astc_extradata(4, 4, 8, 8);
    let write = |ctx: &mut AVFormatContext, mux: &mut KtxMuxer| {
        let mut out = MemoryIo::new_writable();
        mux.write_header(ctx, &mut out)
    };

    // Extradata shorter than the 16-byte ASTC header.
    let mut ctx = astc_stream_ctx(extra[..15].to_vec(), 8, 8, AV_PROFILE_ASTC_LDR_SRGB);
    assert_eq!(write(&mut ctx, &mut KtxMuxer::new()), Err(-22));

    // Invalid dimensions.
    let mut ctx = astc_stream_ctx(extra.clone(), 0, 8, AV_PROFILE_ASTC_LDR_SRGB);
    assert_eq!(write(&mut ctx, &mut KtxMuxer::new()), Err(-22));

    // Wrong extradata magic.
    let mut bad = extra.clone();
    bad[0] = 0;
    let mut ctx = astc_stream_ctx(bad, 8, 8, AV_PROFILE_ASTC_LDR_SRGB);
    assert_eq!(write(&mut ctx, &mut KtxMuxer::new()), Err(AVERROR_INVALIDDATA));

    // Extradata geometry disagrees with the stream.
    let mut ctx = astc_stream_ctx(extra.clone(), 16, 8, AV_PROFILE_ASTC_LDR_SRGB);
    assert_eq!(write(&mut ctx, &mut KtxMuxer::new()), Err(AVERROR_INVALIDDATA));

    // 3D blocks (block_z != 1) are rejected with EINVAL...
    let mut threed = extra.clone();
    threed[6] = 2;
    let mut ctx = astc_stream_ctx(threed, 8, 8, AV_PROFILE_ASTC_LDR_SRGB);
    assert_eq!(write(&mut ctx, &mut KtxMuxer::new()), Err(-22));

    // ...while an image depth (dim_z) other than 1 is invalid extradata.
    let mut deep = extra.clone();
    deep[13] = 2;
    let mut ctx = astc_stream_ctx(deep, 8, 8, AV_PROFILE_ASTC_LDR_SRGB);
    assert_eq!(write(&mut ctx, &mut KtxMuxer::new()), Err(AVERROR_INVALIDDATA));

    // HDR profiles are rejected.
    let mut ctx = astc_stream_ctx(extra.clone(), 8, 8, AV_PROFILE_ASTC_HDR);
    assert_eq!(write(&mut ctx, &mut KtxMuxer::new()), Err(-22));

    // Unsupported block size 7x7.
    let mut odd = extra.clone();
    odd[4] = 7;
    odd[5] = 7;
    let mut ctx = astc_stream_ctx(odd, 8, 8, AV_PROFILE_ASTC_LDR_SRGB);
    assert_eq!(write(&mut ctx, &mut KtxMuxer::new()), Err(-22));

    // Explicit srgb option contradicting the encoder profile.
    let mut ctx = astc_stream_ctx(extra.clone(), 8, 8, AV_PROFILE_ASTC_LDR_SRGB);
    assert_eq!(write(&mut ctx, &mut KtxMuxer::with_srgb(0)), Err(-22));
    let mut ctx = astc_stream_ctx(extra.clone(), 8, 8, AV_PROFILE_ASTC_LINEAR_ANY);
    assert_eq!(write(&mut ctx, &mut KtxMuxer::with_srgb(1)), Err(-22));

    // A second packet is rejected (single image per file).
    let mut ctx = astc_stream_ctx(extra, 8, 8, AV_PROFILE_ASTC_LDR_SRGB);
    let mut mux = KtxMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    let pkt = rustmpeg_util::AVPacket::new(&[1, 2, 3]);
    mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
    assert_eq!(mux.write_packet(&mut ctx, &mut out, &pkt), Err(-22));
}

