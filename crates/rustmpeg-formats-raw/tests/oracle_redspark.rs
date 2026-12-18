//! Differential oracle test against FFmpeg 9.1 for the RedSpark demuxer
//! (`libavformat/redspark.c`).
//!
//! Fixture bytes are embedded as hex under `tests/redspark/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -show_format -show_streams -show_packets`, forced with
//! `-f redspark` when the probe score is 0).
//!
//! What the demuxer owns vs. what demux.c adds:
//! * redspark.c sets `pkt->duration = 14` but no pts/dts. ffprobe's pts/dts
//!   come from `compute_pkt_fields()`, so the demuxer-side expectation is
//!   AV_NOPTS_VALUE and only size/pos/duration are compared.
//! * The `K` flag is added downstream for audio packets; not compared.
//! * ffprobe silently stops on any `av_read_frame` error, so the exact end
//!   error code (EOF vs INVALIDDATA, a real redspark.c distinction) is only
//!   asserted here, not visible in the reference.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ADPCM_THP, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::RedSparkDemuxer;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

#[derive(Debug, Default, Clone)]
struct RefPacket {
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
    stream: Vec<(String, String)>,
    format: Vec<(String, String)>,
    rc: i32,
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
    let mut stream = Vec::new();
    let mut format = Vec::new();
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
                r.stream = std::mem::take(&mut stream);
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
            _ if line.starts_with("[rc=") => {
                r.rc = line[4..line.len() - 1].parse().unwrap();
            }
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" if v != "N/A" => pkt.pos = v.parse().ok(),
                            "flags" => pkt.flags = v.to_string(),
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => format.push((k.to_string(), v.to_string())),
                        Mode::None => {}
                    }
                }
            }
        }
    }
    r
}

fn ref_get<'a>(pairs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    pairs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    sample_rate: i32,
    channels: i32,
    coef_seed: u8,
    /// Stream duration (`count * 14`).
    duration: i64,
    /// Payload bytes after the 4096-byte header.
    payload_len: usize,
    payload_seed: u8,
    /// Packets the demuxer returns before the final error.
    packets: usize,
    /// Error returned once the packets are exhausted.
    end_error: i32,
    /// The decrypted header is unreliable (input shorter than 4096 bytes).
    skip_extradata: bool,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "redspark_mono",
        input: "tests/redspark/redspark_mono.rsd.hex",
        reference: "tests/redspark/redspark_mono.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        coef_seed: 0x40,
        duration: 56,
        payload_len: 32,
        payload_seed: 0x11,
        packets: 4,
        end_error: AVERROR_EOF,
        skip_extradata: false,
    },
    Fixture {
        name: "redspark_stereo_loop",
        input: "tests/redspark/redspark_stereo_loop.rsd.hex",
        reference: "tests/redspark/redspark_stereo_loop.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        sample_rate: 44100,
        channels: 2,
        coef_seed: 0x40,
        duration: 42,
        payload_len: 48,
        payload_seed: 0x11,
        packets: 3,
        end_error: AVERROR_EOF,
        skip_extradata: false,
    },
    Fixture {
        name: "redspark_zero_count",
        input: "tests/redspark/redspark_zero_count.rsd.hex",
        reference: "tests/redspark/redspark_zero_count.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        coef_seed: 0x40,
        duration: 0,
        payload_len: 16,
        payload_seed: 0x11,
        packets: 0,
        end_error: AVERROR_EOF,
        skip_extradata: false,
    },
    Fixture {
        name: "redspark_short_payload",
        input: "tests/redspark/redspark_short_payload.rsd.hex",
        reference: "tests/redspark/redspark_short_payload.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        coef_seed: 0x40,
        duration: 28,
        payload_len: 8,
        payload_seed: 0x11,
        packets: 1,
        end_error: AVERROR_INVALIDDATA,
        skip_extradata: false,
    },
    Fixture {
        name: "redspark_extra_payload",
        input: "tests/redspark/redspark_extra_payload.rsd.hex",
        reference: "tests/redspark/redspark_extra_payload.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        coef_seed: 0x40,
        duration: 14,
        payload_len: 16,
        payload_seed: 0x11,
        packets: 1,
        end_error: AVERROR_EOF,
        skip_extradata: false,
    },
    Fixture {
        name: "redspark_hdr_only",
        input: "tests/redspark/redspark_hdr_only.rsd.hex",
        reference: "tests/redspark/redspark_hdr_only.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        coef_seed: 0x40,
        duration: 56,
        payload_len: 0,
        payload_seed: 0x11,
        packets: 0,
        end_error: AVERROR_INVALIDDATA,
        skip_extradata: false,
    },
    Fixture {
        name: "redspark_partial_pkt",
        input: "tests/redspark/redspark_partial_pkt.rsd.hex",
        reference: "tests/redspark/redspark_partial_pkt.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        sample_rate: 22050,
        channels: 2,
        coef_seed: 0x40,
        duration: 28,
        payload_len: 20,
        payload_seed: 0x11,
        packets: 1,
        end_error: AVERROR_INVALIDDATA,
        skip_extradata: false,
    },
    Fixture {
        name: "redspark_rate0",
        input: "tests/redspark/redspark_rate0.rsd.hex",
        reference: "tests/redspark/redspark_rate0.rsd.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        coef_seed: 0x40,
        duration: 0,
        payload_len: 0,
        payload_seed: 0,
        packets: 0,
        end_error: 0,
        skip_extradata: true,
    },
    Fixture {
        name: "redspark_rate_over",
        input: "tests/redspark/redspark_rate_over.rsd.hex",
        reference: "tests/redspark/redspark_rate_over.rsd.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        coef_seed: 0x40,
        duration: 0,
        payload_len: 0,
        payload_seed: 0,
        packets: 0,
        end_error: 0,
        skip_extradata: true,
    },
    Fixture {
        name: "redspark_ch0",
        input: "tests/redspark/redspark_ch0.rsd.hex",
        reference: "tests/redspark/redspark_ch0.rsd.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        coef_seed: 0x40,
        duration: 0,
        payload_len: 0,
        payload_seed: 0,
        packets: 0,
        end_error: 0,
        skip_extradata: true,
    },
    Fixture {
        name: "redspark_coef_over",
        input: "tests/redspark/redspark_coef_over.rsd.hex",
        reference: "tests/redspark/redspark_coef_over.rsd.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        coef_seed: 0x40,
        duration: 0,
        payload_len: 0,
        payload_seed: 0,
        packets: 0,
        end_error: 0,
        skip_extradata: true,
    },
    Fixture {
        // 100-byte file: fields up to 0x4f are present, the coefficient table
        // is decrypted from C's zero-filled EOF reads.
        name: "redspark_truncated",
        input: "tests/redspark/redspark_truncated.rsd.hex",
        reference: "tests/redspark/redspark_truncated.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        coef_seed: 0x40,
        duration: 56,
        payload_len: 0,
        payload_seed: 0,
        packets: 0,
        // The header read hit EOF, so avio_feof() is true on the first packet.
        end_error: AVERROR_EOF,
        skip_extradata: true,
    },
    Fixture {
        // Valid header, broken probe magic: only detected with -f redspark.
        name: "redspark_probe_bad",
        input: "tests/redspark/redspark_probe_bad.rsd.hex",
        reference: "tests/redspark/redspark_probe_bad.rsd.ffprobe.txt",
        probe: 0,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        coef_seed: 0x40,
        duration: 56,
        payload_len: 32,
        payload_seed: 0x11,
        packets: 4,
        end_error: AVERROR_EOF,
        skip_extradata: false,
    },
];

fn payload_byte(seed: u8, i: usize) -> u8 {
    seed.wrapping_add((3 * i) as u8)
}

#[test]
fn oracle_redspark_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let mut demux = RedSparkDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Ok(()) => assert_eq!(
                f.header_error, None,
                "{}: unexpected header success",
                f.name
            ),
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                continue;
            }
        }

        assert_eq!(ctx.format_name, "redspark", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "RedSpark", "{}: long name", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_ADPCM_THP,
            "{}: codec id",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(
            st.codecpar.sample_rate, f.sample_rate,
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.nb_channels, f.channels,
            "{}: channels",
            f.name
        );
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: channel mask", f.name);
        assert_eq!(
            st.time_base,
            AVRational::new(1, f.sample_rate),
            "{}: time base",
            f.name
        );
        assert_eq!(st.duration, f.duration, "{}: stream duration", f.name);
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time", f.name);
        assert_eq!(
            st.codecpar.extradata.len(),
            32 * f.channels as usize,
            "{}: extradata size",
            f.name
        );
        if !f.skip_extradata {
            let mut expected = Vec::new();
            for ch in 0..f.channels {
                for j in 0..32 {
                    expected.push(f.coef_seed.wrapping_add(ch as u8).wrapping_add(j as u8));
                }
            }
            assert_eq!(st.codecpar.extradata, expected, "{}: extradata", f.name);
        }

        let r = parse_reference(f.reference);
        assert_eq!(
            ref_get(&r.format, "format_name"),
            Some("redspark"),
            "{}: ffprobe format",
            f.name
        );
        assert_eq!(
            ref_get(&r.format, "format_long_name"),
            Some("RedSpark"),
            "{}: ffprobe long format",
            f.name
        );
        assert_eq!(
            ref_get(&r.format, "probe_score"),
            Some(f.probe.to_string().as_str()),
            "{}: ffprobe probe score",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "codec_name"),
            Some("adpcm_thp"),
            "{}: ffprobe codec",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "sample_rate"),
            Some(f.sample_rate.to_string().as_str()),
            "{}: ffprobe rate",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "channels"),
            Some(f.channels.to_string().as_str()),
            "{}: ffprobe channels",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "channel_layout"),
            Some("unknown"),
            "{}: ffprobe layout",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "time_base"),
            Some(format!("1/{}", f.sample_rate).as_str()),
            "{}: ffprobe tb",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "duration_ts"),
            Some(f.duration.to_string().as_str()),
            "{}: ffprobe duration_ts",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "nb_read_packets"),
            Some(
                if f.packets == 0 {
                    "N/A".to_string()
                } else {
                    f.packets.to_string()
                }
                .as_str()
            ),
            "{}: ffprobe packet count",
            f.name
        );

        let payload = &data[4096.min(data.len())..];
        assert_eq!(payload.len(), f.payload_len, "{}: payload length", f.name);
        let time_base = st.time_base;
        let pkt_size = 8 * f.channels as usize;
        let mut idx = 0usize;
        while idx < f.packets {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(p.stream_index, 0, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.time_base, time_base, "{}: pkt {idx} time base", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.duration, 14, "{}: pkt {idx} duration", f.name);
            assert_eq!(p.size(), pkt_size, "{}: pkt {idx} size", f.name);
            assert_eq!(
                p.pos,
                4096 + (idx * pkt_size) as i64,
                "{}: pkt {idx} pos",
                f.name
            );
            let expected: Vec<u8> = (0..pkt_size)
                .map(|i| payload_byte(f.payload_seed, idx * pkt_size + i))
                .collect();
            assert_eq!(p.data(), &expected[..], "{}: pkt {idx} payload", f.name);
            assert_eq!(
                payload.len() >= (idx + 1) * pkt_size,
                true,
                "{}: pkt {idx} within payload",
                f.name
            );
            let rp = &r.packets[idx];
            assert_eq!(rp.size, pkt_size, "{}: ref pkt {idx} size", f.name);
            assert_eq!(rp.pos, Some(p.pos), "{}: ref pkt {idx} pos", f.name);
            assert!(!rp.corrupt(), "{}: ref pkt {idx} corrupt", f.name);
            idx += 1;
        }
        assert_eq!(
            r.packets.len(),
            f.packets,
            "{}: reference packet count",
            f.name
        );
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            f.end_error,
            "{}: end error",
            f.name
        );
    }
}

#[test]
fn redspark_probe_heuristics() {
    // Any first word decrypts to "RedS"; the second word decides the magic.
    let good = load_hex("tests/redspark/redspark_mono.rsd.hex");
    assert_eq!(RedSparkDemuxer::new().probe(&good), 100);

    let bad = load_hex("tests/redspark/redspark_probe_bad.rsd.hex");
    assert_eq!(RedSparkDemuxer::new().probe(&bad), 0);

    assert_eq!(RedSparkDemuxer::new().probe(&[]), 0);
    // The encryption is the identity transform for a plaintext "RedSpark".
    assert_eq!(RedSparkDemuxer::new().probe(b"RedSpark"), 100);
    assert_eq!(RedSparkDemuxer::new().probe(b"RedS"), 0);
}
