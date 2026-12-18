//! Differential oracle test against FFmpeg 9.1 for the GameCube RSD demuxer
//! (`libavformat/rsd.c`).
//!
//! Fixture bytes are embedded as hex under `tests/rsd/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -show_format -show_streams -show_packets`).
//!
//! Demuxer-owned vs. downstream:
//! * rsd.c sets the stream time base and sometimes the stream duration, but
//!   no packet timestamps. pts/dts are `compute_pkt_fields()` deductions; only
//!   size/pos/duration/CORRUPT are compared for packets.
//! * The `K` flag is added downstream; not compared.
//! * `rsd_xma2` is accepted by the demuxer but ffprobe cannot open the XMA2
//!   decoder (zeroed extradata has no channel layout) and prints no stream
//!   section at all; its demuxer fields are still asserted here.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_IMA_RAD, AV_CODEC_ID_ADPCM_IMA_WAV, AV_CODEC_ID_ADPCM_PSX,
    AV_CODEC_ID_ADPCM_THP, AV_CODEC_ID_ADPCM_THP_LE, AV_CODEC_ID_PCM_S16BE, AV_CODEC_ID_PCM_S16LE,
    AV_CODEC_ID_XMA2, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::RsdDemuxer;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVRational,
};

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
    duration: Option<i64>,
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
                            "duration" => pkt.duration = parse_num(v),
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

/// `ff_codec_get_id` expectation from the fixture tag.
const fn tag(text: &[u8; 4]) -> u32 {
    (text[0] as u32) | ((text[1] as u32) << 8) | ((text[2] as u32) << 16) | ((text[3] as u32) << 24)
}

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    codec_id: i32,
    codec_name: &'static str,
    codec_tag: u32,
    channels: i32,
    sample_rate: i32,
    block_align: i32,
    bits_per_coded_sample: i32,
    /// Expected extradata (empty = none).
    extradata: &'static str,
    /// `None` = AV_NOPTS_VALUE.
    duration: Option<i64>,
    data_start: usize,
}

const NONE: &str = "";
const THP_LE_EXTRA: &str = "thp_le";
const THP_EXTRA: &str = "thp";
const XMA2_EXTRA: &str = "xma2";

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "rsd_psx_v2",
        input: "tests/rsd/rsd_psx_v2.rsd.hex",
        reference: "tests/rsd/rsd_psx_v2.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_PSX,
        codec_name: "adpcm_psx",
        codec_tag: tag(b"VAG "),
        channels: 2,
        sample_rate: 22050,
        block_align: 32,
        bits_per_coded_sample: 0,
        extradata: NONE,
        duration: Some(224),
        data_start: 0x800,
    },
    Fixture {
        name: "rsd_psx_lower",
        input: "tests/rsd/rsd_psx_lower.rsd.hex",
        reference: "tests/rsd/rsd_psx_lower.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_PSX,
        codec_name: "adpcm_psx",
        codec_tag: tag(b"vag "),
        channels: 1,
        sample_rate: 22050,
        block_align: 16,
        bits_per_coded_sample: 0,
        extradata: NONE,
        duration: Some(112),
        data_start: 0x800,
    },
    Fixture {
        name: "rsd_ima_rad",
        input: "tests/rsd/rsd_ima_rad.rsd.hex",
        reference: "tests/rsd/rsd_ima_rad.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_IMA_RAD,
        codec_name: "adpcm_ima_rad",
        codec_tag: tag(b"RADP"),
        channels: 1,
        sample_rate: 22050,
        block_align: 20,
        bits_per_coded_sample: 0,
        extradata: NONE,
        duration: Some(512),
        data_start: 0x800,
    },
    Fixture {
        name: "rsd_ima_wav_v2",
        input: "tests/rsd/rsd_ima_wav_v2.rsd.hex",
        reference: "tests/rsd/rsd_ima_wav_v2.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_IMA_WAV,
        codec_name: "adpcm_ima_wav",
        codec_tag: tag(b"XADP"),
        channels: 2,
        sample_rate: 32000,
        block_align: 72,
        bits_per_coded_sample: 4,
        extradata: NONE,
        duration: Some(520),
        data_start: 0x600,
    },
    Fixture {
        // Version 3: the data offset word at 24 is not read.
        name: "rsd_ima_wav_v3",
        input: "tests/rsd/rsd_ima_wav_v3.rsd.hex",
        reference: "tests/rsd/rsd_ima_wav_v3.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_IMA_WAV,
        codec_name: "adpcm_ima_wav",
        codec_tag: tag(b"XADP"),
        channels: 2,
        sample_rate: 32000,
        block_align: 72,
        bits_per_coded_sample: 4,
        extradata: NONE,
        duration: Some(130),
        data_start: 0x800,
    },
    Fixture {
        name: "rsd_thp",
        input: "tests/rsd/rsd_thp.rsd.hex",
        reference: "tests/rsd/rsd_thp.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_THP,
        codec_name: "adpcm_thp",
        codec_tag: tag(b"WADP"),
        channels: 2,
        sample_rate: 48000,
        block_align: 16,
        bits_per_coded_sample: 0,
        extradata: THP_EXTRA,
        duration: Some(224),
        data_start: 0x800,
    },
    Fixture {
        name: "rsd_thp_mono",
        input: "tests/rsd/rsd_thp_mono.rsd.hex",
        reference: "tests/rsd/rsd_thp_mono.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_THP,
        codec_name: "adpcm_thp",
        codec_tag: tag(b"WADP"),
        channels: 1,
        sample_rate: 22050,
        block_align: 8,
        bits_per_coded_sample: 0,
        extradata: THP_EXTRA,
        duration: Some(168),
        data_start: 0x800,
    },
    Fixture {
        name: "rsd_thp_le",
        input: "tests/rsd/rsd_thp_le.rsd.hex",
        reference: "tests/rsd/rsd_thp_le.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_THP_LE,
        codec_name: "adpcm_thp_le",
        codec_tag: tag(b"GADP"),
        channels: 1,
        sample_rate: 44100,
        block_align: 0,
        bits_per_coded_sample: 0,
        extradata: THP_LE_EXTRA,
        duration: Some(448),
        data_start: 0x500,
    },
    Fixture {
        name: "rsd_pcm_v3",
        input: "tests/rsd/rsd_pcm_v3.rsd.hex",
        reference: "tests/rsd/rsd_pcm_v3.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16LE,
        codec_name: "pcm_s16le",
        codec_tag: tag(b"PCM "),
        channels: 1,
        sample_rate: 44100,
        block_align: 0,
        bits_per_coded_sample: 0,
        extradata: NONE,
        duration: Some(100),
        data_start: 0x400,
    },
    Fixture {
        // Version 4: the data offset word is ignored, payload at 0x800.
        name: "rsd_pcm_v4",
        input: "tests/rsd/rsd_pcm_v4.rsd.hex",
        reference: "tests/rsd/rsd_pcm_v4.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16LE,
        codec_name: "pcm_s16le",
        codec_tag: tag(b"PCM "),
        channels: 1,
        sample_rate: 44100,
        block_align: 0,
        bits_per_coded_sample: 0,
        extradata: NONE,
        duration: Some(200),
        data_start: 0x800,
    },
    Fixture {
        name: "rsd_pcm_be",
        input: "tests/rsd/rsd_pcm_be.rsd.hex",
        reference: "tests/rsd/rsd_pcm_be.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_name: "pcm_s16be",
        codec_tag: tag(b"PCMB"),
        channels: 2,
        sample_rate: 8000,
        block_align: 0,
        bits_per_coded_sample: 0,
        extradata: NONE,
        duration: Some(100),
        data_start: 0x800,
    },
    Fixture {
        name: "rsd_xma2",
        input: "tests/rsd/rsd_xma2.rsd.hex",
        reference: "tests/rsd/rsd_xma2.rsd.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_XMA2,
        codec_name: "xma2",
        codec_tag: tag(b"XMA "),
        channels: 1,
        sample_rate: 44100,
        block_align: 2048,
        bits_per_coded_sample: 0,
        extradata: XMA2_EXTRA,
        duration: Some(12345),
        data_start: 0x824,
    },
    Fixture {
        name: "rsd_bad_tag",
        input: "tests/rsd/rsd_bad_tag.rsd.hex",
        reference: "tests/rsd/rsd_bad_tag.rsd.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_name: "",
        codec_tag: 0,
        channels: 0,
        sample_rate: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
        extradata: NONE,
        duration: None,
        data_start: 0,
    },
    Fixture {
        name: "rsd_ogg",
        input: "tests/rsd/rsd_ogg.rsd.hex",
        reference: "tests/rsd/rsd_ogg.rsd.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_PATCHWELCOME),
        codec_id: 0,
        codec_name: "",
        codec_tag: 0,
        channels: 0,
        sample_rate: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
        extradata: NONE,
        duration: None,
        data_start: 0,
    },
    Fixture {
        name: "rsd_ch0",
        input: "tests/rsd/rsd_ch0.rsd.hex",
        reference: "tests/rsd/rsd_ch0.rsd.ffprobe.txt",
        probe: 12,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_name: "",
        codec_tag: 0,
        channels: 0,
        sample_rate: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
        extradata: NONE,
        duration: None,
        data_start: 0,
    },
    Fixture {
        name: "rsd_rate0",
        input: "tests/rsd/rsd_rate0.rsd.hex",
        reference: "tests/rsd/rsd_rate0.rsd.ffprobe.txt",
        probe: 12,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_name: "",
        codec_tag: 0,
        channels: 0,
        sample_rate: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
        extradata: NONE,
        duration: None,
        data_start: 0,
    },
    Fixture {
        name: "rsd_start_neg",
        input: "tests/rsd/rsd_start_neg.rsd.hex",
        reference: "tests/rsd/rsd_start_neg.rsd.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_name: "",
        codec_tag: 0,
        channels: 0,
        sample_rate: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
        extradata: NONE,
        duration: None,
        data_start: 0,
    },
    Fixture {
        name: "rsd_thp_trunc",
        input: "tests/rsd/rsd_thp_trunc.rsd.hex",
        reference: "tests/rsd/rsd_thp_trunc.rsd.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_name: "",
        codec_tag: 0,
        channels: 0,
        sample_rate: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
        extradata: NONE,
        duration: None,
        data_start: 0,
    },
];

/// Packet read path selected by rsd_read_packet.
#[derive(PartialEq)]
enum Path {
    Block,
    Generic,
    ThpInterleave,
}

fn path_for(codec_id: i32, codec_tag: u32, channels: i32) -> Path {
    if matches!(
        codec_id,
        AV_CODEC_ID_ADPCM_IMA_RAD
            | AV_CODEC_ID_ADPCM_PSX
            | AV_CODEC_ID_ADPCM_IMA_WAV
            | AV_CODEC_ID_XMA2
    ) {
        Path::Block
    } else if codec_tag == tag(b"WADP") && channels > 1 {
        Path::ThpInterleave
    } else {
        Path::Generic
    }
}

/// ADPCM-THP packet interleave from rsd_read_packet.
fn thp_interleave(src: &[u8], channels: usize) -> Vec<u8> {
    let mut out = vec![0u8; 8 * channels];
    let mut k = 0;
    for i in 0..4 {
        for ch in 0..channels {
            out[ch * 8 + i * 2] = src[k];
            out[ch * 8 + i * 2 + 1] = src[k + 1];
            k += 2;
        }
    }
    out
}

#[test]
fn oracle_rsd_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let mut demux = RsdDemuxer::new();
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

        assert_eq!(ctx.format_name, "rsd", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "GameCube RSD",
            "{}: long name",
            f.name
        );
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(st.codecpar.codec_id, f.codec_id, "{}: codec id", f.name);
        assert_eq!(st.codecpar.codec_tag, f.codec_tag, "{}: codec tag", f.name);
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
            st.codecpar.block_align, f.block_align,
            "{}: block align",
            f.name
        );
        assert_eq!(
            st.codecpar.bits_per_coded_sample, f.bits_per_coded_sample,
            "{}: bits per coded sample",
            f.name
        );
        assert_eq!(
            st.time_base,
            AVRational::new(1, f.sample_rate),
            "{}: time base",
            f.name
        );
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time", f.name);
        assert_eq!(
            st.duration,
            f.duration.unwrap_or(AV_NOPTS_VALUE),
            "{}: duration",
            f.name
        );
        match f.extradata {
            NONE => assert!(st.codecpar.extradata.is_empty(), "{}: extradata", f.name),
            THP_LE_EXTRA => {
                let expected: Vec<u8> = (0..32).map(|j| 0x60 + j as u8).collect();
                assert_eq!(st.codecpar.extradata, expected, "{}: extradata", f.name);
            }
            THP_EXTRA => {
                let mut expected = Vec::new();
                for ch in 0..f.channels {
                    for j in 0..32 {
                        expected.push(0x80u8.wrapping_add(ch as u8).wrapping_add(j as u8));
                    }
                }
                assert_eq!(st.codecpar.extradata, expected, "{}: extradata", f.name);
            }
            XMA2_EXTRA => assert_eq!(
                st.codecpar.extradata,
                vec![0u8; 34],
                "{}: extradata",
                f.name
            ),
            _ => panic!("{}: unknown extradata kind", f.name),
        }
        assert_eq!(
            io.avio_tell(),
            f.data_start as i64,
            "{}: data start",
            f.name
        );

        let r = parse_reference(f.reference);
        if !r.format.is_empty() {
            assert_eq!(
                ref_get(&r.format, "format_name"),
                Some("rsd"),
                "{}: ffprobe format",
                f.name
            );
            assert_eq!(
                ref_get(&r.format, "format_long_name"),
                Some("GameCube RSD"),
                "{}: ffprobe long format",
                f.name
            );
            assert_eq!(
                ref_get(&r.format, "probe_score"),
                Some(f.probe.to_string().as_str()),
                "{}: ffprobe probe score",
                f.name
            );
        }
        let ref_streams = !r.stream.is_empty();
        if ref_streams {
            assert_eq!(
                ref_get(&r.stream, "codec_name"),
                Some(f.codec_name),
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
                ref_get(&r.stream, "codec_tag"),
                Some(format!("0x{:04x}", f.codec_tag).as_str()),
                "{}: ffprobe tag",
                f.name
            );
            assert_eq!(
                ref_get(&r.stream, "duration_ts"),
                Some(
                    f.duration
                        .map_or("N/A".to_string(), |d| d.to_string())
                        .as_str()
                ),
                "{}: ffprobe duration_ts",
                f.name
            );
            if !st.codecpar.extradata.is_empty() {
                assert_eq!(
                    ref_get(&r.stream, "extradata_size"),
                    Some(st.codecpar.extradata.len().to_string().as_str()),
                    "{}: ffprobe extradata_size",
                    f.name
                );
            }
        }

        // Expected packet sequence, modeled on rsd_read_packet.
        let path = path_for(f.codec_id, f.codec_tag, f.channels);
        let mut expected: Vec<(Vec<u8>, bool)> = Vec::new();
        match path {
            Path::Block | Path::Generic => {
                let step = if path == Path::Block {
                    f.block_align as usize
                } else {
                    1024
                };
                let mut start = f.data_start;
                while start < data.len() {
                    let n = (data.len() - start).min(step);
                    // av_get_packet flags a short read as corrupt.
                    expected.push((data[start..start + n].to_vec(), n < step));
                    start += n;
                }
            }
            Path::ThpInterleave => {
                let step = f.block_align as usize;
                let rem = data.len() - f.data_start;
                let full = rem / step;
                for k in 0..full {
                    let src = &data[f.data_start + k * step..][..step];
                    expected.push((thp_interleave(src, f.channels as usize), false));
                }
                // The final call reads past EOF: real bytes then zeros.
                let mut src = vec![0u8; step];
                let tail = rem % step;
                src[..tail].copy_from_slice(&data[f.data_start + full * step..]);
                expected.push((thp_interleave(&src, f.channels as usize), false));
            }
        }

        let time_base = st.time_base;
        let mut pos = f.data_start as i64;
        for (idx, (exp, exp_corrupt)) in expected.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(p.stream_index, 0, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.time_base, time_base, "{}: pkt {idx} time base", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.size(), exp.len(), "{}: pkt {idx} size", f.name);
            assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(p.data(), &exp[..], "{}: pkt {idx} payload", f.name);
            assert_eq!(
                p.flags & rustmpeg_util::pkt_flag::CORRUPT != 0,
                *exp_corrupt,
                "{}: pkt {idx} corrupt",
                f.name
            );
            if f.codec_id == AV_CODEC_ID_XMA2 && !exp.is_empty() {
                assert_eq!(
                    p.duration,
                    i64::from(exp[0] >> 2) * 512,
                    "{}: pkt {idx} duration",
                    f.name
                );
            } else {
                assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            }
            if ref_streams {
                if let Some(rp) = r.packets.get(idx) {
                    assert_eq!(rp.size, exp.len(), "{}: ref pkt {idx} size", f.name);
                    assert_eq!(rp.pos, Some(pos), "{}: ref pkt {idx} pos", f.name);
                    assert_eq!(
                        rp.corrupt(),
                        *exp_corrupt,
                        "{}: ref pkt {idx} corrupt",
                        f.name
                    );
                    if f.codec_id == AV_CODEC_ID_XMA2 && !exp.is_empty() {
                        assert_eq!(
                            rp.duration,
                            Some(i64::from(exp[0] >> 2) * 512),
                            "{}: ref pkt {idx} duration",
                            f.name
                        );
                    }
                }
            }
            pos += exp.len() as i64;
        }
        if ref_streams {
            assert_eq!(
                expected.len(),
                r.packets.len(),
                "{}: reference packet count",
                f.name
            );
        }
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF,
            "{}: end error",
            f.name
        );
    }
}

#[test]
fn rsd_probe_heuristics() {
    let max = load_hex("tests/rsd/rsd_probe_max.rsd.hex");
    assert_eq!(RsdDemuxer::new().probe(&max), 100);
    // Version digit outside '2'..='6': rejected outright.
    assert_eq!(
        RsdDemuxer::new().probe(&load_hex("tests/rsd/rsd_probe_v1.rsd.hex")),
        0
    );
    assert_eq!(
        RsdDemuxer::new().probe(&load_hex("tests/rsd/rsd_probe_v7.rsd.hex")),
        0
    );
    // Zero/oversized channels or sample rate: MAX / 8.
    for name in [
        "rsd_probe_ch0",
        "rsd_probe_ch257",
        "rsd_probe_rate0",
        "rsd_probe_rate_over",
    ] {
        assert_eq!(
            RsdDemuxer::new().probe(&load_hex(&format!("tests/rsd/{name}.rsd.hex"))),
            12,
            "{name}: probe"
        );
    }
    assert_eq!(RsdDemuxer::new().probe(b"RSD2"), 12);
    assert_eq!(RsdDemuxer::new().probe(b"RSD"), 0);
    assert_eq!(RsdDemuxer::new().probe(&[]), 0);
}
