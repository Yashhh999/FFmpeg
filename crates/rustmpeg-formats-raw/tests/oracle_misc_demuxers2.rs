//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for the
//! second batch of small containers ported from release/9.1: VQF (TwinVQ),
//! WSD (DSD) and SMJPEG (Loki SDL MJPEG, demux + mux).
//!
//! Fixture bytes are embedded as hex under `tests/<fmt>/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -f <fmt> -show_format -show_streams -show_packets`). Packet
//! expectations are read back from those references field by field, and
//! format metadata is compared as a multiset of TAG entries.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * ffprobe packet `pts`/`dts`/`duration` are interpolated by
//!   `compute_pkt_fields()` unless the demuxer sets them. VQF sets
//!   `duration = 1`; SMJPEG sets `pts`; WSD sets neither. The tests assert
//!   the demuxer values and only compare against ffprobe where the demuxer
//!   owns the field.
//! * Stream `channel_layout` strings for VQF come from the decoder context
//!   copied back by `avformat_find_stream_info`, not from the demuxer (VQF
//!   only sets `nb_channels`); the tests compare the demuxer mask separately.
//! * `start_pts`/`duration_ts`/`nb_read_packets` are partly deduced by
//!   demux.c; only VQF `start_time = 0` and SMJPEG stream durations /
//!   nb_frames are demuxer-owned and compared.
//!
//! Provenance: SMJPEG fixtures marked `real_` are genuine FFmpeg 9.1 muxer
//! output and are also used for the byte-exact muxer replay; the rest are
//! crafted from the C header logic (VQF/WSD have no muxer).

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_IMA_SMJPEG, AV_CODEC_ID_DSD_MSBF, AV_CODEC_ID_MJPEG, AV_CODEC_ID_MP3,
    AV_CODEC_ID_NONE, AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_TWINVQ, AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{SmjpegDemuxer, SmjpegMuxer, VqfDemuxer, WsdDemuxer};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_rescale_q, pkt_flag,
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
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    stderr: String,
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
        Stderr,
    }
    let mut mode = Mode::None;
    let mut pkt = RefPacket::default();
    let mut stream: Vec<(String, String)> = Vec::new();
    let mut format: Vec<(String, String)> = Vec::new();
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
            "[FORMAT]" => {
                format.clear();
                mode = Mode::Format;
            }
            "[/FORMAT]" => {
                r.format = std::mem::take(&mut format);
                mode = Mode::None;
            }
            "[stderr]" => mode = Mode::Stderr,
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
                        Mode::Format => format.push((k.to_string(), v.to_string())),
                        _ => {}
                    }
                } else if mode == Mode::Stderr {
                    r.stderr.push_str(line);
                    r.stderr.push('\n');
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

    /// Format metadata as printed by ffprobe (`TAG:key=value`).
    fn tags(&self) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = self
            .format
            .iter()
            .filter_map(|(k, v)| k.strip_prefix("TAG:").map(|k| (k.to_string(), v.clone())))
            .collect();
        out.sort();
        out
    }
}

fn sorted_metadata(m: &[(String, String)]) -> Vec<(String, String)> {
    let mut v = m.to_vec();
    v.sort();
    v
}

fn codec_id_from_name(name: &str) -> i32 {
    match name {
        "twinvq" => AV_CODEC_ID_TWINVQ,
        "dsd_msbf" => AV_CODEC_ID_DSD_MSBF,
        "pcm_s16le" => AV_CODEC_ID_PCM_S16LE,
        "adpcm_ima_smjpeg" => AV_CODEC_ID_ADPCM_IMA_SMJPEG,
        "mjpeg" => AV_CODEC_ID_MJPEG,
        "unknown" => AV_CODEC_ID_NONE,
        other => panic!("unmapped codec name {other}"),
    }
}

fn codec_type_from_name(name: &str) -> i32 {
    match name {
        "audio" => AVMEDIA_TYPE_AUDIO,
        "video" => AVMEDIA_TYPE_VIDEO,
        other => panic!("unmapped codec type {other}"),
    }
}

/// Result of draining a demuxer: header context, demuxer packets, end error.
struct Demuxed {
    ctx: AVFormatContext,
    packets: Vec<AVPacket>,
    end: i32,
}

/// Run probe + read_header + read_packet loop. A zero-size packet is treated
/// as end of stream, exactly like `ff_read_packet` in demux.c.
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

/// Compare the demuxer packet fields that the format owns against ffprobe.
/// `pts_owned`/`duration_owned` select the fields the demuxer itself sets;
/// everything else must stay at the AVPacket defaults.
fn assert_packets(
    label: &str,
    packets: &[AVPacket],
    r: &Reference,
    time_base: AVRational,
    pts_owned: bool,
    duration_owned: bool,
) {
    assert_eq!(packets.len(), r.packets.len(), "{label}: packet count");
    for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
        assert_eq!(
            p.stream_index, rp.stream_index,
            "{label}: pkt {idx} stream index"
        );
        assert_eq!(p.size(), rp.size, "{label}: pkt {idx} size");
        match rp.pos {
            Some(pos) => assert_eq!(p.pos, pos, "{label}: pkt {idx} pos"),
            None => assert_eq!(p.pos, -1, "{label}: pkt {idx} pos (ffprobe N/A)"),
        }
        assert_eq!(
            p.flags & pkt_flag::CORRUPT != 0,
            rp.corrupt(),
            "{label}: pkt {idx} corrupt flag (ffprobe {:?})",
            rp.flags
        );
        if pts_owned {
            assert_eq!(Some(p.pts), rp.pts, "{label}: pkt {idx} pts");
        } else {
            assert_eq!(
                p.pts, AV_NOPTS_VALUE,
                "{label}: pkt {idx} pts left to demux.c"
            );
        }
        assert_eq!(
            p.dts, AV_NOPTS_VALUE,
            "{label}: pkt {idx} dts left to demux.c"
        );
        if duration_owned {
            assert_eq!(Some(p.duration), rp.duration, "{label}: pkt {idx} duration");
        } else {
            assert_eq!(p.duration, 0, "{label}: pkt {idx} duration left to demux.c");
        }
        assert_eq!(p.time_base, time_base, "{label}: pkt {idx} time base");
    }
}

// ---------------------------------------------------------------------------
// VQF
// ---------------------------------------------------------------------------

struct VqfFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
}

const VQF_FIXTURES: &[VqfFixture] = &[
    VqfFixture {
        name: "vqf_stereo_44k",
        input: "tests/vqf/vqf_stereo_44k.vqf.hex",
        reference: "tests/vqf/vqf_stereo_44k.vqf.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    VqfFixture {
        name: "vqf_comm_extra",
        input: "tests/vqf/vqf_comm_extra.vqf.hex",
        reference: "tests/vqf/vqf_comm_extra.vqf.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    VqfFixture {
        name: "vqf_mono_22k",
        input: "tests/vqf/vqf_mono_22k.vqf.hex",
        reference: "tests/vqf/vqf_mono_22k.vqf.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    VqfFixture {
        name: "vqf_mono_11k",
        input: "tests/vqf/vqf_mono_11k.vqf.hex",
        reference: "tests/vqf/vqf_mono_11k.vqf.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    VqfFixture {
        name: "vqf_rate16",
        input: "tests/vqf/vqf_rate16.vqf.hex",
        reference: "tests/vqf/vqf_rate16.vqf.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    VqfFixture {
        name: "vqf_rate8",
        input: "tests/vqf/vqf_rate8.vqf.hex",
        reference: "tests/vqf/vqf_rate8.vqf.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    VqfFixture {
        name: "vqf_rate32",
        input: "tests/vqf/vqf_rate32.vqf.hex",
        reference: "tests/vqf/vqf_rate32.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(-1),
    },
    VqfFixture {
        name: "vqf_metadata",
        input: "tests/vqf/vqf_metadata.vqf.hex",
        reference: "tests/vqf/vqf_metadata.vqf.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    VqfFixture {
        name: "vqf_reserved",
        input: "tests/vqf/vqf_reserved.vqf.hex",
        reference: "tests/vqf/vqf_reserved.vqf.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    VqfFixture {
        name: "vqf_meta_trunc",
        input: "tests/vqf/vqf_meta_trunc.vqf.hex",
        reference: "tests/vqf/vqf_meta_trunc.vqf.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    VqfFixture {
        name: "vqf_no_data",
        input: "tests/vqf/vqf_no_data.vqf.hex",
        reference: "tests/vqf/vqf_no_data.vqf.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    VqfFixture {
        name: "vqf_hdr_only",
        input: "tests/vqf/vqf_hdr_only.vqf.hex",
        reference: "tests/vqf/vqf_hdr_only.vqf.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    VqfFixture {
        name: "vqf_packet_short",
        input: "tests/vqf/vqf_packet_short.vqf.hex",
        reference: "tests/vqf/vqf_packet_short.vqf.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    VqfFixture {
        name: "vqf_one_packet",
        input: "tests/vqf/vqf_one_packet.vqf.hex",
        reference: "tests/vqf/vqf_one_packet.vqf.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    VqfFixture {
        name: "vqf_no_comm",
        input: "tests/vqf/vqf_no_comm.vqf.hex",
        reference: "tests/vqf/vqf_no_comm.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(-1),
    },
    VqfFixture {
        name: "vqf_comm_short",
        input: "tests/vqf/vqf_comm_short.vqf.hex",
        reference: "tests/vqf/vqf_comm_short.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    VqfFixture {
        name: "vqf_comm_trunc",
        input: "tests/vqf/vqf_comm_trunc.vqf.hex",
        reference: "tests/vqf/vqf_comm_trunc.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    VqfFixture {
        name: "vqf_channels0",
        input: "tests/vqf/vqf_channels0.vqf.hex",
        reference: "tests/vqf/vqf_channels0.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    VqfFixture {
        name: "vqf_channels3",
        input: "tests/vqf/vqf_channels3.vqf.hex",
        reference: "tests/vqf/vqf_channels3.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    VqfFixture {
        name: "vqf_rate_bad",
        input: "tests/vqf/vqf_rate_bad.vqf.hex",
        reference: "tests/vqf/vqf_rate_bad.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    VqfFixture {
        name: "vqf_rate47",
        input: "tests/vqf/vqf_rate47.vqf.hex",
        reference: "tests/vqf/vqf_rate47.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    VqfFixture {
        name: "vqf_bitrate_low",
        input: "tests/vqf/vqf_bitrate_low.vqf.hex",
        reference: "tests/vqf/vqf_bitrate_low.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    VqfFixture {
        name: "vqf_bitrate_high",
        input: "tests/vqf/vqf_bitrate_high.vqf.hex",
        reference: "tests/vqf/vqf_bitrate_high.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    VqfFixture {
        name: "vqf_mode_bad",
        input: "tests/vqf/vqf_mode_bad.vqf.hex",
        reference: "tests/vqf/vqf_mode_bad.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(-1),
    },
    VqfFixture {
        name: "vqf_neg_hsize",
        input: "tests/vqf/vqf_neg_hsize.vqf.hex",
        reference: "tests/vqf/vqf_neg_hsize.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    VqfFixture {
        name: "vqf_big_len",
        input: "tests/vqf/vqf_big_len.vqf.hex",
        reference: "tests/vqf/vqf_big_len.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(-1),
    },
    VqfFixture {
        name: "vqf_hsize_small",
        input: "tests/vqf/vqf_hsize_small.vqf.hex",
        reference: "tests/vqf/vqf_hsize_small.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(-1),
    },
    VqfFixture {
        name: "vqf_probe_0522",
        input: "tests/vqf/vqf_probe_0522.vqf.hex",
        reference: "tests/vqf/vqf_probe_0522.vqf.ffprobe.txt",
        probe: 100,
        header_error: Some(-1),
    },
    VqfFixture {
        name: "vqf_probe_big",
        input: "tests/vqf/vqf_probe_big.vqf.hex",
        reference: "tests/vqf/vqf_probe_big.vqf.ffprobe.txt",
        probe: 25,
        header_error: None,
    },
];

/// First COMM chunk payload (the demuxer copies the last one into extradata).
fn vqf_comm_payload(data: &[u8]) -> Option<Vec<u8>> {
    let mut off = 16usize;
    let mut last = None;
    while off + 8 <= data.len() {
        let tag = &data[off..off + 4];
        let len = u32::from_be_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]])
            as usize;
        if tag == b"DATA" {
            break;
        }
        if tag == b"COMM" && off + 8 + len <= data.len() {
            last = Some(data[off + 8..off + 8 + len.min(12)].to_vec());
        }
        off += 8 + len;
    }
    last
}

#[test]
fn oracle_vqf_demux() {
    for f in VQF_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = VqfDemuxer::new();
        let Some(d) = demux_all(f.name, &mut demux, &data, f.probe, f.header_error) else {
            continue;
        };

        assert_eq!(d.ctx.format_name, "vqf", "{}: format name", f.name);
        assert_eq!(
            d.ctx.format_long_name, "Nippon Telegraph and Telephone Corporation (NTT) TwinVQ",
            "{}: long name",
            f.name
        );
        let r = parse_reference(f.reference);
        let st = &d.ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_TWINVQ,
            "{}: codec id",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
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
        // vqf.c only sets nb_channels; the ffprobe layout name is set by the
        // TwinVQ decoder context later, so the demuxer mask stays 0.
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: layout mask", f.name);
        assert_eq!(
            st.time_base,
            {
                let tb = r.stream_field(0, "time_base").unwrap();
                let (n, d) = tb.split_once('/').unwrap();
                AVRational::new(n.parse().unwrap(), d.parse().unwrap())
            },
            "{}: time base",
            f.name
        );
        assert_eq!(
            st.codecpar.bit_rate,
            r.stream_field_i64(0, "bit_rate").unwrap(),
            "{}: bit rate",
            f.name
        );
        assert_eq!(st.start_time, 0, "{}: start time", f.name);
        assert_eq!(
            st.duration, AV_NOPTS_VALUE,
            "{}: stream duration untouched",
            f.name
        );

        let expected_extradata = vqf_comm_payload(&data).unwrap();
        assert_eq!(
            st.codecpar.extradata, expected_extradata,
            "{}: extradata",
            f.name
        );
        assert_eq!(
            st.codecpar.extradata.len(),
            r.stream_field_i64(0, "extradata_size").unwrap() as usize,
            "{}: extradata size",
            f.name
        );

        // Format metadata after vqf_metadata_conv (ffprobe TAG entries).
        if !r.format.is_empty() {
            assert_eq!(
                sorted_metadata(&demux.metadata),
                r.tags(),
                "{}: metadata",
                f.name
            );
        }

        let time_base = st.time_base;
        assert_packets(f.name, &d.packets, &r, time_base, false, true);

        // Every successful header ends on a short packet read.
        assert_eq!(d.end, AVERROR_INVALIDDATA, "{}: end", f.name);

        // Payload check independent of ffprobe: packets carry a 2-byte prefix
        // and the concatenation of the rest is a prefix of the DATA payload.
        let data_pos = demux.data_offset() as usize;
        let payload = &data[data_pos..];
        let mut got = Vec::new();
        for p in &d.packets {
            got.extend_from_slice(&p.data()[2..]);
        }
        assert_eq!(
            got.as_slice(),
            &payload[..got.len()],
            "{}: payload bytes",
            f.name
        );
    }
}

#[test]
fn vqf_probe_heuristics() {
    assert_eq!(VqfDemuxer::new().probe(b"TWIN97012000"), 100);
    assert_eq!(VqfDemuxer::new().probe(b"TWIN00052200"), 100);
    assert_eq!(VqfDemuxer::new().probe(b"TWIN12345678"), 50);
    // AV_RL32(buf+12) > 1<<27
    let mut big = b"TWIN12345678".to_vec();
    big.extend_from_slice(&0x0800_0001u32.to_le_bytes());
    assert_eq!(VqfDemuxer::new().probe(&big), 25);
    assert_eq!(VqfDemuxer::new().probe(b"TWIX97012000"), 0);
    // Zero-padded probe buffer.
    assert_eq!(VqfDemuxer::new().probe(b"TWIN"), 50);
    assert_eq!(VqfDemuxer::new().probe(b""), 0);
}

#[test]
fn vqf_seek_sets_bit_state() {
    let data = load_hex("tests/vqf/vqf_stereo_44k.vqf.hex");
    let mut demux = VqfDemuxer::new();
    let mut ctx = AVFormatContext::new("seek.vqf");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(demux.data_offset(), 40);

    // ts = 0: pos = 0 -> seek to ((0-7) >> 3) + data_offset = data_offset - 1,
    // remaining_bits = -7 - ((0-7) & 7) = -8.
    demux.read_seek(&mut ctx, &mut io, 0, false).unwrap();
    assert_eq!(io.avio_tell(), 39);
    let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
    // size = (3715 - (-8) + 7) >> 3 = 466, + 2 prefix bytes.
    assert_eq!(p0.size(), 468);
    assert_eq!(p0.data()[0], 16); // 8 - (-8)
    assert_eq!(p0.data()[1], 0); // initial last_frame_bits
    let last0 = data[504]; // data_offset - 1 + 465

    // ts = 1: 80000*512 / (11025*3715) = 1.00005 rounds UP to 2 frame ticks.
    demux.read_seek(&mut ctx, &mut io, 1, false).unwrap();
    assert_eq!(io.avio_tell(), 967); // ((2*3715 - 7) >> 3) + 40
    let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p1.size(), 469); // (3715 + 14 + 7) >> 3 = 467, + 2
    assert_eq!(p1.data()[0], 22); // 8 - (-14)
    assert_eq!(p1.data()[1], last0);
}

// ---------------------------------------------------------------------------
// WSD
// ---------------------------------------------------------------------------

struct WsdFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    /// Demuxer channel mask (av_channel_layout_from_mask result).
    mask: u64,
}

const WSD_FIXTURES: &[WsdFixture] = &[
    WsdFixture {
        name: "wsd_v10_stereo",
        input: "tests/wsd/wsd_v10_stereo.wsd.hex",
        reference: "tests/wsd/wsd_v10_stereo.wsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        mask: 0,
    },
    WsdFixture {
        name: "wsd_v10_partial",
        input: "tests/wsd/wsd_v10_partial.wsd.hex",
        reference: "tests/wsd/wsd_v10_partial.wsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        mask: 0,
    },
    WsdFixture {
        name: "wsd_v10_empty",
        input: "tests/wsd/wsd_v10_empty.wsd.hex",
        reference: "tests/wsd/wsd_v10_empty.wsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        mask: 0,
    },
    WsdFixture {
        name: "wsd_v10_mask51",
        input: "tests/wsd/wsd_v10_mask51.wsd.hex",
        reference: "tests/wsd/wsd_v10_mask51.wsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        mask: 0x13f,
    },
    WsdFixture {
        name: "wsd_v10_mask_reserved",
        input: "tests/wsd/wsd_v10_mask_reserved.wsd.hex",
        reference: "tests/wsd/wsd_v10_mask_reserved.wsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        mask: 0,
    },
    WsdFixture {
        name: "wsd_v10_assign0",
        input: "tests/wsd/wsd_v10_assign0.wsd.hex",
        reference: "tests/wsd/wsd_v10_assign0.wsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        mask: 0,
    },
    WsdFixture {
        name: "wsd_v10_assign_odd",
        input: "tests/wsd/wsd_v10_assign_odd.wsd.hex",
        reference: "tests/wsd/wsd_v10_assign_odd.wsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        mask: 0,
    },
    WsdFixture {
        name: "wsd_old_v09",
        input: "tests/wsd/wsd_old_v09.wsd.hex",
        reference: "tests/wsd/wsd_old_v09.wsd.ffprobe.txt",
        probe: 0,
        header_error: None,
        mask: 0,
    },
    WsdFixture {
        name: "wsd_metadata",
        input: "tests/wsd/wsd_metadata.wsd.hex",
        reference: "tests/wsd/wsd_metadata.wsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        mask: 0,
    },
    WsdFixture {
        name: "wsd_text_past_eof",
        input: "tests/wsd/wsd_text_past_eof.wsd.hex",
        reference: "tests/wsd/wsd_text_past_eof.wsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        mask: 0,
    },
    WsdFixture {
        name: "wsd_data_past_eof",
        input: "tests/wsd/wsd_data_past_eof.wsd.hex",
        reference: "tests/wsd/wsd_data_past_eof.wsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        mask: 0,
    },
    WsdFixture {
        name: "wsd_ch0",
        input: "tests/wsd/wsd_ch0.wsd.hex",
        reference: "tests/wsd/wsd_ch0.wsd.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        mask: 0,
    },
    WsdFixture {
        name: "wsd_ch15",
        input: "tests/wsd/wsd_ch15.wsd.hex",
        reference: "tests/wsd/wsd_ch15.wsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        mask: 0,
    },
    WsdFixture {
        name: "wsd_rate0",
        input: "tests/wsd/wsd_rate0.wsd.hex",
        reference: "tests/wsd/wsd_rate0.wsd.ffprobe.txt",
        probe: 0,
        header_error: None,
        mask: 0,
    },
    WsdFixture {
        name: "wsd_emphasis",
        input: "tests/wsd/wsd_emphasis.wsd.hex",
        reference: "tests/wsd/wsd_emphasis.wsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        mask: 0,
    },
    WsdFixture {
        name: "wsd_huge_offset",
        input: "tests/wsd/wsd_huge_offset.wsd.hex",
        reference: "tests/wsd/wsd_huge_offset.wsd.ffprobe.txt",
        probe: 100,
        header_error: Some(i32::MIN),
        mask: 0,
    },
    WsdFixture {
        name: "wsd_short",
        input: "tests/wsd/wsd_short.wsd.hex",
        reference: "tests/wsd/wsd_short.wsd.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        mask: 0,
    },
    WsdFixture {
        name: "wsd_probe_rate0",
        input: "tests/wsd/wsd_probe_rate0.wsd.hex",
        reference: "tests/wsd/wsd_probe_rate0.wsd.ffprobe.txt",
        probe: 0,
        header_error: None,
        mask: 0,
    },
    WsdFixture {
        name: "wsd_probe_ch0",
        input: "tests/wsd/wsd_probe_ch0.wsd.hex",
        reference: "tests/wsd/wsd_probe_ch0.wsd.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        mask: 0,
    },
    WsdFixture {
        name: "wsd_probe_off",
        input: "tests/wsd/wsd_probe_off.wsd.hex",
        reference: "tests/wsd/wsd_probe_off.wsd.ffprobe.txt",
        probe: 0,
        header_error: None,
        mask: 0,
    },
];

#[test]
fn oracle_wsd_demux() {
    for f in WSD_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = WsdDemuxer::new();
        let Some(d) = demux_all(f.name, &mut demux, &data, f.probe, f.header_error) else {
            continue;
        };

        assert_eq!(d.ctx.format_name, "wsd", "{}: format name", f.name);
        assert_eq!(
            d.ctx.format_long_name, "Wideband Single-bit Data (WSD)",
            "{}: long name",
            f.name
        );
        let r = parse_reference(f.reference);
        let st = &d.ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_DSD_MSBF,
            "{}: codec id",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(
            st.codecpar.sample_rate,
            r.stream_field_i64(0, "sample_rate").map_or_else(
                || {
                    // The DSD decoder rejects sample rate 0, so ffprobe has no
                    // stream section; the demuxer value is asserted directly.
                    assert_eq!(st.codecpar.sample_rate, 0, "{}: sample rate", f.name);
                    0
                },
                |v| v as i32
            ),
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.nb_channels,
            r.stream_field_i64(0, "channels").map_or_else(
                || {
                    assert_eq!(st.codecpar.ch_layout.nb_channels, 2, "{}: channels", f.name);
                    2
                },
                |v| v as i32
            ),
            "{}: channels",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.mask, f.mask,
            "{}: layout mask",
            f.name
        );
        assert_eq!(
            st.codecpar.bit_rate,
            r.stream_field_i64(0, "bit_rate").unwrap_or_else(|| {
                assert_eq!(st.codecpar.bit_rate, 0, "{}: bit rate", f.name);
                0
            }),
            "{}: bit rate",
            f.name
        );
        // The demuxer never calls avpriv_set_pts_info; this is the
        // avformat_new_stream default for inputs.
        assert_eq!(
            st.time_base,
            AVRational::new(1, 90000),
            "{}: time base",
            f.name
        );
        assert_eq!(
            st.start_time, AV_NOPTS_VALUE,
            "{}: start time untouched",
            f.name
        );

        if !r.format.is_empty() {
            assert_eq!(
                sorted_metadata(&demux.metadata),
                r.tags(),
                "{}: metadata",
                f.name
            );
        }

        if r.streams.is_empty() {
            // The DSD decoder rejected the stream (sample rate 0), so ffprobe
            // stopped before reading packets; the demuxer itself reads the raw
            // payload as partial packets and ends at EOF.
            assert_eq!(d.end, AVERROR_EOF, "{}: end", f.name);
            continue;
        }

        let time_base = st.time_base;
        assert_packets(f.name, &d.packets, &r, time_base, false, false);
        assert_eq!(d.end, AVERROR_EOF, "{}: end", f.name);
    }
}

#[test]
fn wsd_probe_heuristics() {
    let hdr = |rate: u32, channels: u8, text: u32, data: u32| {
        let mut b = b"1bit".to_vec();
        b.extend_from_slice(&[0; 4]);
        b.push(0x10); // version
        b.extend_from_slice(&[0; 11]);
        b.extend_from_slice(&text.to_be_bytes());
        b.extend_from_slice(&data.to_be_bytes());
        b.extend_from_slice(&[0; 4]);
        b.extend_from_slice(&0x0102_0304u32.to_be_bytes()); // timecode
        b.extend_from_slice(&rate.to_be_bytes());
        b.extend_from_slice(&[0; 4]);
        b.push(channels);
        b.extend_from_slice(&[0; 3]);
        b.extend_from_slice(&1u32.to_be_bytes());
        b.extend_from_slice(&[0; 16]);
        b.extend_from_slice(&0u32.to_be_bytes());
        assert_eq!(b.len(), 72);
        b
    };
    assert_eq!(WsdDemuxer::new().probe(&hdr(2822400, 2, 0x80, 0x800)), 100);
    // sample rate 0
    assert_eq!(WsdDemuxer::new().probe(&hdr(0, 2, 0x80, 0x800)), 0);
    // channels 0
    assert_eq!(WsdDemuxer::new().probe(&hdr(2822400, 0, 0x80, 0x800)), 0);
    // text/data offsets below 0x80 (the p->buf[0] >= 0x10 test is always true
    // for "1bit")
    assert_eq!(WsdDemuxer::new().probe(&hdr(2822400, 2, 0x20, 0x800)), 0);
    assert_eq!(WsdDemuxer::new().probe(&hdr(2822400, 2, 0x80, 0x40)), 0);
    // shorter than 45 bytes
    assert_eq!(WsdDemuxer::new().probe(b"1bit"), 0);
    assert_eq!(WsdDemuxer::new().probe(b"2bit"), 0);
}

// ---------------------------------------------------------------------------
// SMJPEG
// ---------------------------------------------------------------------------

struct SmjpegFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
}

const SMJPEG_FIXTURES: &[SmjpegFixture] = &[
    SmjpegFixture {
        name: "real_audio",
        input: "tests/smjpeg/real_audio.mjpg.hex",
        reference: "tests/smjpeg/real_audio.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "real_video",
        input: "tests/smjpeg/real_video.mjpg.hex",
        reference: "tests/smjpeg/real_video.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "real_av",
        input: "tests/smjpeg/real_av.mjpg.hex",
        reference: "tests/smjpeg/real_av.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_txt_meta",
        input: "tests/smjpeg/smjpeg_txt_meta.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_txt_meta.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_txt_512",
        input: "tests/smjpeg/smjpeg_txt_512.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_txt_512.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_txt_nul",
        input: "tests/smjpeg/smjpeg_txt_nul.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_txt_nul.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_txt_len0",
        input: "tests/smjpeg/smjpeg_txt_len0.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_txt_len0.mjpg.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    SmjpegFixture {
        name: "smjpeg_txt_len513",
        input: "tests/smjpeg/smjpeg_txt_len513.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_txt_len513.mjpg.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    SmjpegFixture {
        name: "smjpeg_txt_trunc",
        input: "tests/smjpeg/smjpeg_txt_trunc.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_txt_trunc.mjpg.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    SmjpegFixture {
        name: "smjpeg_snd_hdr",
        input: "tests/smjpeg/smjpeg_snd_hdr.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_snd_hdr.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_snd_apcm",
        input: "tests/smjpeg/smjpeg_snd_apcm.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_snd_apcm.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_snd_unknown_tag",
        input: "tests/smjpeg/smjpeg_snd_unknown_tag.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_snd_unknown_tag.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_vid_hdr",
        input: "tests/smjpeg/smjpeg_vid_hdr.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_vid_hdr.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_hend_only",
        input: "tests/smjpeg/smjpeg_hend_only.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_hend_only.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_no_hend",
        input: "tests/smjpeg/smjpeg_no_hend.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_no_hend.mjpg.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_EOF),
    },
    SmjpegFixture {
        name: "smjpeg_snd_dup",
        input: "tests/smjpeg/smjpeg_snd_dup.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_snd_dup.mjpg.ffprobe.txt",
        probe: 100,
        header_error: Some(rustmpeg_util::AVERROR_PATCHWELCOME),
    },
    SmjpegFixture {
        name: "smjpeg_vid_dup",
        input: "tests/smjpeg/smjpeg_vid_dup.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_vid_dup.mjpg.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    SmjpegFixture {
        name: "smjpeg_snd_short_hdr",
        input: "tests/smjpeg/smjpeg_snd_short_hdr.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_snd_short_hdr.mjpg.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    SmjpegFixture {
        name: "smjpeg_vid_short_hdr",
        input: "tests/smjpeg/smjpeg_vid_short_hdr.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_vid_short_hdr.mjpg.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    SmjpegFixture {
        name: "smjpeg_unknown_header",
        input: "tests/smjpeg/smjpeg_unknown_header.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_unknown_header.mjpg.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    SmjpegFixture {
        name: "smjpeg_unknown_chunk",
        input: "tests/smjpeg/smjpeg_unknown_chunk.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_unknown_chunk.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_snd_no_stream",
        input: "tests/smjpeg/smjpeg_snd_no_stream.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_snd_no_stream.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_vid_no_stream",
        input: "tests/smjpeg/smjpeg_vid_no_stream.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_vid_no_stream.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_done_first",
        input: "tests/smjpeg/smjpeg_done_first.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_done_first.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_pkt_size0",
        input: "tests/smjpeg/smjpeg_pkt_size0.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_pkt_size0.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_pkt_huge",
        input: "tests/smjpeg/smjpeg_pkt_huge.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_pkt_huge.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_pkt_short",
        input: "tests/smjpeg/smjpeg_pkt_short.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_pkt_short.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_pkt_eof",
        input: "tests/smjpeg/smjpeg_pkt_eof.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_pkt_eof.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    SmjpegFixture {
        name: "smjpeg_pkt_vid",
        input: "tests/smjpeg/smjpeg_pkt_vid.mjpg.hex",
        reference: "tests/smjpeg/smjpeg_pkt_vid.mjpg.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
];

#[test]
fn oracle_smjpeg_demux() {
    for f in SMJPEG_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = SmjpegDemuxer::new();
        let Some(d) = demux_all(f.name, &mut demux, &data, f.probe, f.header_error) else {
            continue;
        };

        assert_eq!(d.ctx.format_name, "smjpeg", "{}: format name", f.name);
        assert_eq!(
            d.ctx.format_long_name, "Loki SDL MJPEG",
            "{}: long name",
            f.name
        );
        let r = parse_reference(f.reference);
        assert_eq!(
            d.ctx.streams.len(),
            r.streams.len(),
            "{}: stream count",
            f.name
        );
        for (idx, st) in d.ctx.streams.iter().enumerate() {
            assert_eq!(
                st.codecpar.codec_type,
                codec_type_from_name(r.stream_field(idx, "codec_type").unwrap()),
                "{}: stream {idx} codec type",
                f.name
            );
            assert_eq!(
                st.codecpar.codec_id,
                codec_id_from_name(r.stream_field(idx, "codec_name").unwrap()),
                "{}: stream {idx} codec id",
                f.name
            );
            let tag = r
                .stream_field(idx, "codec_tag")
                .map(|v| u32::from_str_radix(&v[2..], 16).unwrap());
            assert_eq!(
                st.codecpar.codec_tag,
                tag.unwrap_or(0),
                "{}: stream {idx} codec tag",
                f.name
            );
            assert_eq!(
                st.time_base,
                AVRational::new(1, 1000),
                "{}: stream {idx} time base",
                f.name
            );
            assert_eq!(
                st.duration,
                r.stream_field_i64(idx, "duration_ts")
                    .unwrap_or(AV_NOPTS_VALUE),
                "{}: stream {idx} duration",
                f.name
            );
            assert_eq!(
                st.nb_frames,
                r.stream_field_i64(idx, "nb_frames").unwrap_or(0),
                "{}: stream {idx} nb_frames",
                f.name
            );
            match st.codecpar.codec_type {
                AVMEDIA_TYPE_AUDIO => {
                    assert_eq!(
                        st.codecpar.sample_rate,
                        r.stream_field_i64(idx, "sample_rate").unwrap_or(0) as i32,
                        "{}: stream {idx} sample rate",
                        f.name
                    );
                    assert_eq!(
                        st.codecpar.ch_layout.nb_channels,
                        r.stream_field_i64(idx, "channels").unwrap_or(0) as i32,
                        "{}: stream {idx} channels",
                        f.name
                    );
                    assert_eq!(
                        st.codecpar.ch_layout.mask, 0,
                        "{}: stream {idx} mask",
                        f.name
                    );
                }
                AVMEDIA_TYPE_VIDEO => {
                    assert_eq!(
                        st.codecpar.width,
                        r.stream_field_i64(idx, "width").unwrap() as i32,
                        "{}: stream {idx} width",
                        f.name
                    );
                    assert_eq!(
                        st.codecpar.height,
                        r.stream_field_i64(idx, "height").unwrap() as i32,
                        "{}: stream {idx} height",
                        f.name
                    );
                }
                _ => {}
            }
        }
        if !r.format.is_empty() {
            assert_eq!(
                sorted_metadata(&demux.metadata),
                r.tags(),
                "{}: metadata",
                f.name
            );
        }

        let time_base = AVRational::new(1, 1000);
        assert_packets(f.name, &d.packets, &r, time_base, true, false);
        let expected_end = match f.name {
            "smjpeg_unknown_chunk" | "smjpeg_snd_no_stream" | "smjpeg_vid_no_stream" => {
                AVERROR_INVALIDDATA
            }
            "smjpeg_pkt_huge" => -22,
            _ => AVERROR_EOF,
        };
        assert_eq!(d.end, expected_end, "{}: end", f.name);
    }
}

#[test]
fn smjpeg_probe_heuristics() {
    assert_eq!(SmjpegDemuxer::new().probe(b"\x00\x0aSMJPEG"), 100);
    assert_eq!(SmjpegDemuxer::new().probe(b"\x00\x0aSMJPEGrest"), 100);
    assert_eq!(SmjpegDemuxer::new().probe(b"\x00\x0aSMJPEx"), 0);
    assert_eq!(SmjpegDemuxer::new().probe(b"\x00"), 0);
    assert_eq!(SmjpegDemuxer::new().probe(b""), 0);
}

#[test]
fn smjpeg_codec_tag_tables() {
    use rustmpeg_formats_raw::smjpeg::{
        SMJPEG_AUDIO_TAGS, SMJPEG_VIDEO_TAGS, codec_get_id, codec_get_tag,
    };
    assert_eq!(
        codec_get_id(&SMJPEG_VIDEO_TAGS, u32::from_le_bytes(*b"JFIF")),
        AV_CODEC_ID_MJPEG
    );
    // case-insensitive fallback
    assert_eq!(
        codec_get_id(&SMJPEG_VIDEO_TAGS, u32::from_le_bytes(*b"jfif")),
        AV_CODEC_ID_MJPEG
    );
    assert_eq!(
        codec_get_id(&SMJPEG_AUDIO_TAGS, u32::from_le_bytes(*b"APCM")),
        AV_CODEC_ID_ADPCM_IMA_SMJPEG
    );
    assert_eq!(
        codec_get_id(&SMJPEG_AUDIO_TAGS, u32::from_le_bytes(*b"NONE")),
        AV_CODEC_ID_PCM_S16LE
    );
    assert_eq!(
        codec_get_id(&SMJPEG_AUDIO_TAGS, u32::from_le_bytes(*b"XXXX")),
        AV_CODEC_ID_NONE
    );
    assert_eq!(
        codec_get_tag(&SMJPEG_VIDEO_TAGS, AV_CODEC_ID_MJPEG),
        u32::from_le_bytes(*b"JFIF")
    );
    assert_eq!(
        codec_get_tag(&SMJPEG_AUDIO_TAGS, AV_CODEC_ID_PCM_S16LE),
        u32::from_le_bytes(*b"NONE")
    );
    assert_eq!(codec_get_tag(&SMJPEG_AUDIO_TAGS, AV_CODEC_ID_MP3), 0);
}

// ---------------------------------------------------------------------------
// SMJPEG muxer: replay the real FFmpeg 9.1 muxer inputs, require byte equality
// ---------------------------------------------------------------------------

/// Packet duration the ffmpeg CLI fed to the muxer, in the 1/1000 stream time
/// base: audio = samples rescaled, video = one frame at the fixture fps.
fn replay_duration(
    st: &rustmpeg_format_core::context::AVStream,
    pkt: &AVPacket,
    next_pts: Option<i64>,
) -> i64 {
    match st.codecpar.codec_type {
        AVMEDIA_TYPE_AUDIO => {
            let block_align = 2 * st.codecpar.ch_layout.nb_channels.max(1);
            let samples = pkt.size() as i64 / i64::from(block_align);
            av_rescale_q(
                samples,
                AVRational::new(1, st.codecpar.sample_rate.max(1)),
                AVRational::new(1, 1000),
            )
        }
        AVMEDIA_TYPE_VIDEO => match next_pts {
            Some(next) => next - pkt.pts,
            None => 200, // 5 fps fixtures
        },
        _ => 0,
    }
}

fn assert_bytes_eq(label: &str, got: &[u8], want: &[u8]) {
    if got == want {
        return;
    }
    let n = got.len().min(want.len());
    let i = (0..n).find(|&i| got[i] != want[i]).unwrap_or(n);
    let lo = i.saturating_sub(8);
    panic!(
        "{label}: first difference at {i} (len {} vs {}):\n got {:02x?}\nwant {:02x?}",
        got.len(),
        want.len(),
        &got[lo..(i + 8).min(got.len())],
        &want[lo..(i + 8).min(want.len())]
    );
}

#[test]
fn smjpeg_muxer_replays_ffmpeg_byte_exact() {
    for case in ["real_audio", "real_video", "real_av"] {
        let input = format!("tests/smjpeg/{case}.mjpg.hex");
        let data = load_hex(&input);
        let mut demux = SmjpegDemuxer::new();
        let d = demux_all(case, &mut demux, &data, 100, None).unwrap();

        let mut out = MemoryIo::new_writable();
        let mut mctx = AVFormatContext::new(case);
        for st in &d.ctx.streams {
            let nst = mctx.new_stream();
            nst.codecpar = st.codecpar.clone();
        }
        let mut mux = SmjpegMuxer::with_metadata(
            demux
                .metadata
                .iter()
                .map(|(k, v)| {
                    // The demuxer flattens each _TXT chunk into
                    // comment="key = value"; the muxer takes the dictionary
                    // entries, so split them back.
                    if k == "comment" {
                        v.split_once(" = ").map_or_else(
                            || (k.clone(), v.clone()),
                            |(a, b)| (a.to_string(), b.to_string()),
                        )
                    } else {
                        (k.clone(), v.clone())
                    }
                })
                .collect(),
        );
        mux.write_header(&mut mctx, &mut out).unwrap();

        for (i, p) in d.packets.iter().enumerate() {
            let mut pkt = p.clone();
            let next_pts = d.packets.get(i + 1).map(|n| n.pts);
            pkt.duration =
                replay_duration(&mctx.streams[pkt.stream_index as usize], &pkt, next_pts);
            mux.write_packet(&mut mctx, &mut out, &pkt).unwrap();
        }
        mux.write_trailer_seekable(&mut out).unwrap();
        assert_bytes_eq(case, &out.into_bytes(), &data);
    }
}

#[test]
fn smjpeg_muxer_metadata_and_errors() {
    // creation_time standardization (ff_standardize_creation_time).
    let mut mux = SmjpegMuxer::with_metadata(vec![(
        "creation_time".to_string(),
        "2026-01-02T03:04:05Z".to_string(),
    )]);
    let mut ctx = AVFormatContext::new("meta.smjpeg");
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    let bytes = io.into_bytes();
    let expected = b"_TXT\x00\x00\x00\x2bcreation_time = 2026-01-02T03:04:05.000000ZHEND";
    assert_eq!(&bytes[16..], expected, "creation_time TXT chunk");

    // unsupported audio codec -> EINVAL
    let mut mux = SmjpegMuxer::new();
    let mut ctx = AVFormatContext::new("bad.smjpeg");
    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_MP3;
    let mut io = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);

    // unsupported video codec -> EINVAL
    let mut ctx = AVFormatContext::new("bad.smjpeg");
    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    st.codecpar.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;
    let mut io = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);

    // packet for a missing stream -> INVALIDDATA (upstream dereferences)
    let mut ctx = AVFormatContext::new("bad.smjpeg");
    let mut io = MemoryIo::new_writable();
    let mut mux = SmjpegMuxer::new();
    let pkt = AVPacket::new(&[1, 2, 3]);
    assert_eq!(
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap_err(),
        AVERROR_INVALIDDATA
    );

    // subtitle stream: skipped in the header, packets silently dropped
    let mut ctx = AVFormatContext::new("sub.smjpeg");
    let st = ctx.new_stream();
    st.codecpar.codec_type = rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_SUBTITLE;
    let mut io = MemoryIo::new_writable();
    let mut mux = SmjpegMuxer::new();
    mux.write_header(&mut ctx, &mut io).unwrap();
    let pkt = AVPacket::new(&[1, 2, 3]);
    mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
    mux.write_trailer(&mut ctx, &mut io).unwrap();
    assert_eq!(io.into_bytes(), b"\x00\x0aSMJPEG\0\0\0\0\0\0\0\0HENDDONE");
}
