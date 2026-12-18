//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small formats ported from release/9.1: ALP (LEGO Racers ALP, demux + mux),
//! SDNS (Xbox SDNS) and PMP (Playstation Portable PMP).
//!
//! Fixture bytes are embedded as hex under `tests/<fmt>/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -hide_banner -show_format -show_streams -show_packets`, forced
//! with `-f <fmt>` only where the probe score would make ffprobe pick
//! something else). Every fixture is demuxed by the Rust port and compared
//! field by field against that oracle reference: stream fields, packet list
//! and payload md5.
//!
//! What the demuxer owns vs. what demux.c/find_stream_info adds:
//! * ffprobe packet `pts`/`dts`/`duration` are interpolated by
//!   `compute_pkt_fields()` for ALP/PMP/SDNS; none of these demuxers set pts
//!   or dts, and only ALP sets `duration` (size * 2 / channels, compared
//!   here). Everything else stays at the AVPacket defaults.
//! * `AV_PKT_FLAG_KEY` is added by demux.c for intra-only codecs
//!   (`ff_is_intra_only`), never by these demuxers; only the CORRUPT flag is
//!   compared.
//! * SDNS leaves `codecpar.format` untouched, yet ffprobe prints
//!   `sample_fmt=fltp`: the XMA decoder probed by find_stream_info fills it.
//!   The test asserts the demuxer field is still 0.
//! * SDNS/PMP stream `duration_ts` for audio streams is estimated by
//!   find_stream_info; only PMP's video duration is set by the demuxer
//!   (`index_cnt`) and compared.
//! * PMP with an invalid (zero-denominator) time base: `avpriv_set_pts_info`
//!   rejects it and leaves 0/1, while find_stream_info later guesses 1/90000
//!   for the MPEG-4 video stream (marked `tb_invalid` in the fixture).
//! * `bits_per_sample` is `av_get_bits_per_sample(codec_id)`; the subset
//!   reachable here is compared through `expected_bits_per_sample`.
//!
//! ALP has a system muxer and encoder, so the ALP test also re-muxes the
//! demuxed packets and requires the output to be byte-identical to the
//! reference produced by ffmpeg 9.1 (`-c copy -f alp`, captured as
//! `*.remux.*.hex`; for every fixture the system remux also equals the input
//! file, checked by the generator).

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AAC, AV_CODEC_ID_ADPCM_IMA_ALP, AV_CODEC_ID_H264, AV_CODEC_ID_MP3,
    AV_CODEC_ID_MPEG4, AV_CODEC_ID_NONE, AV_CODEC_ID_XMA1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{AlpDemuxer, AlpMuxer, AlpType, PmpDemuxer, SdnsDemuxer};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AV_SAMPLE_FMT_S16, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
    AVPacket, AVRational, hashes::AvMd5,
};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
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
    #[allow(dead_code)]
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
            "[/FORMAT]" => mode = Mode::None,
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
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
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

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn time_base(&self, idx: usize) -> Option<AVRational> {
        let tb = self.stream_field(idx, "time_base")?;
        let (n, d) = tb.split_once('/')?;
        Some(AVRational::new(n.parse().unwrap(), d.parse().unwrap()))
    }
}

fn codec_id_from_name(name: &str) -> i32 {
    match name {
        "adpcm_ima_alp" => AV_CODEC_ID_ADPCM_IMA_ALP,
        "xma1" => AV_CODEC_ID_XMA1,
        "mpeg4" => AV_CODEC_ID_MPEG4,
        "h264" => AV_CODEC_ID_H264,
        "mp3" => AV_CODEC_ID_MP3,
        "aac" => AV_CODEC_ID_AAC,
        "unknown" => AV_CODEC_ID_NONE,
        other => panic!("unmapped codec name {other}"),
    }
}

/// `av_get_bits_per_sample()` for the codecs these demuxers create.
fn expected_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_ADPCM_IMA_ALP => 4,
        _ => 0,
    }
}

/// ffprobe channel_layout name -> native mask (only the layouts these
//  fixtures produce; the SDNS table is the libavutil standard table).
fn layout_mask_from_name(name: &str) -> u64 {
    match name {
        "mono" => 0x4,
        "stereo" => 0x3,
        "5.0" => 0x37,
        "5.1" => 0x3F,
        "7.1" => 0x63F,
        "5.1.6" => 0x2FE0F,
        "9.1.6" => 0x30_0002_D6FF,
        other => panic!("unmapped channel layout {other}"),
    }
}

// ---------------------------------------------------------------------------
// Demux harness
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// ALP
// ---------------------------------------------------------------------------

struct AlpFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    /// Byte-identical system-muxer reference (`ffmpeg -c copy -f alp`).
    remux: Option<&'static str>,
    probe: i32,
    header_error: Option<i32>,
    /// Error of the first read_packet after the last returned packet.
    end: i32,
    /// md5 of the concatenated packet payloads; None when the header fails.
    raw_md5: Option<&'static str>,
}

const ALP_FIXTURES: &[AlpFixture] = &[
    AlpFixture {
        name: "alp_tun_crafted",
        input: "tests/alp/alp_tun_crafted.alp.hex",
        reference: "tests/alp/alp_tun_crafted.alp.ffprobe.txt",
        remux: Some("tests/alp/alp_tun_crafted.remux.alp.hex"),
        probe: 99,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("7112ee1997de90de5ab2efdf2821bbc2"),
    },
    AlpFixture {
        name: "alp_pcm_crafted",
        input: "tests/alp/alp_pcm_crafted.pcm.hex",
        reference: "tests/alp/alp_pcm_crafted.pcm.ffprobe.txt",
        remux: Some("tests/alp/alp_pcm_crafted.remux.pcm.hex"),
        probe: 99,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("6cb76cfed59fb1475e120ce88e95805f"),
    },
    AlpFixture {
        name: "alp_tun_real",
        input: "tests/alp/alp_tun_real.alp.hex",
        reference: "tests/alp/alp_tun_real.alp.ffprobe.txt",
        remux: Some("tests/alp/alp_tun_real.remux.alp.hex"),
        probe: 99,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("82c0dae247ab7f7d62517aad5d8a0c6b"),
    },
    AlpFixture {
        name: "alp_pcm_stereo_real",
        input: "tests/alp/alp_pcm_stereo_real.pcm.hex",
        reference: "tests/alp/alp_pcm_stereo_real.pcm.ffprobe.txt",
        remux: Some("tests/alp/alp_pcm_stereo_real.remux.pcm.hex"),
        probe: 99,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("2f447eda21472b280a78e332384a94b1"),
    },
    AlpFixture {
        name: "alp_hdr_only",
        input: "tests/alp/alp_hdr_only.alp.hex",
        reference: "tests/alp/alp_hdr_only.alp.ffprobe.txt",
        remux: Some("tests/alp/alp_hdr_only.remux.alp.hex"),
        probe: 99,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: None,
    },
    AlpFixture {
        name: "alp_rate_over",
        input: "tests/alp/alp_rate_over.alp.hex",
        reference: "tests/alp/alp_rate_over.alp.ffprobe.txt",
        remux: None,
        probe: 99,
        header_error: Some(AVERROR_PATCHWELCOME),
        end: 0,
        raw_md5: None,
    },
    AlpFixture {
        name: "alp_ch0",
        input: "tests/alp/alp_ch0.alp.hex",
        reference: "tests/alp/alp_ch0.alp.ffprobe.txt",
        remux: None,
        probe: 99,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
    },
    AlpFixture {
        name: "alp_ch3",
        input: "tests/alp/alp_ch3.alp.hex",
        reference: "tests/alp/alp_ch3.alp.ffprobe.txt",
        remux: None,
        probe: 99,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
    },
    AlpFixture {
        name: "alp_bad_magic",
        input: "tests/alp/alp_bad_magic.alp.hex",
        reference: "tests/alp/alp_bad_magic.alp.ffprobe.txt",
        remux: None,
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
    },
    AlpFixture {
        name: "alp_bad_hsize",
        input: "tests/alp/alp_bad_hsize.alp.hex",
        reference: "tests/alp/alp_bad_hsize.alp.ffprobe.txt",
        remux: None,
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
    },
    AlpFixture {
        name: "alp_bad_adpcm",
        input: "tests/alp/alp_bad_adpcm.alp.hex",
        reference: "tests/alp/alp_bad_adpcm.alp.ffprobe.txt",
        remux: None,
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
    },
    AlpFixture {
        name: "alp_short",
        input: "tests/alp/alp_short.alp.hex",
        reference: "tests/alp/alp_short.alp.ffprobe.txt",
        remux: None,
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
    },
    AlpFixture {
        // Probe sees the zero padding as the ADPCM NUL terminator (99), the
        // header read needs six real bytes (INVALIDDATA).
        name: "alp_adpcm5",
        input: "tests/alp/alp_adpcm5.alp.hex",
        reference: "tests/alp/alp_adpcm5.alp.ffprobe.txt",
        remux: None,
        probe: 99,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
    },
];

#[test]
fn oracle_alp_demux_and_mux() {
    for f in ALP_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = AlpDemuxer::new();
        let Some(d) = demux_all(f.name, &mut demux, &data, f.probe, f.header_error) else {
            assert_ne!(r.rc, 0, "{}: ffprobe should fail too", f.name);
            continue;
        };

        assert_eq!(d.ctx.format_name, "alp", "{}: format name", f.name);
        assert_eq!(
            d.ctx.format_long_name, "LEGO Racers ALP",
            "{}: long name",
            f.name
        );
        assert_eq!(r.format_field("format_name"), Some("alp"));
        assert_eq!(r.format_field("format_long_name"), Some("LEGO Racers ALP"));
        // The demuxer never sets container-level timing/bitrate; ffprobe's
        // format duration/bitrate are deduced from the stream by demux.c.
        assert_eq!(d.ctx.start_time, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.duration, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.bit_rate, 0);
        assert_eq!(d.ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &d.ctx.streams[0];

        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(r.stream_field(0, "codec_type"), Some("audio"));
        assert_eq!(
            st.codecpar.codec_id,
            codec_id_from_name(r.stream_field(0, "codec_name").unwrap()),
            "{}: codec id",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0);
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
        assert_eq!(
            st.codecpar.ch_layout.mask,
            layout_mask_from_name(r.stream_field(0, "channel_layout").unwrap()),
            "{}: channel layout mask",
            f.name
        );
        assert_eq!(
            st.codecpar.format, AV_SAMPLE_FMT_S16,
            "{}: sample fmt",
            f.name
        );
        assert_eq!(st.codecpar.bits_per_coded_sample, 4);
        assert_eq!(st.codecpar.block_align, 1);
        assert_eq!(
            st.codecpar.bit_rate,
            r.stream_field_i64(0, "bit_rate").unwrap_or(0),
            "{}: bit rate",
            f.name
        );
        assert_eq!(
            st.time_base,
            r.time_base(0).unwrap(),
            "{}: time base",
            f.name
        );
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time", f.name);
        // The demuxer does not set the stream duration; ffprobe's value is
        // find_stream_info's packet-based estimate.
        assert_eq!(
            st.duration, AV_NOPTS_VALUE,
            "{}: duration untouched",
            f.name
        );
        if let Some(bits) = r.stream_field_i64(0, "bits_per_sample") {
            assert_eq!(
                i64::from(expected_bits_per_sample(st.codecpar.codec_id)),
                bits,
                "{}: bits per sample",
                f.name
            );
        }
        assert!(
            r.stream_field(0, "extradata_size").is_none() && st.codecpar.extradata.is_empty(),
            "{}: no extradata",
            f.name
        );

        // Packets: size/pos/stream_index/duration/corrupt are demuxer-owned.
        assert_eq!(d.packets.len(), r.packets.len(), "{}: packet count", f.name);
        let mut payload = Vec::new();
        let mut duration_sum = 0i64;
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            match rp.pos {
                Some(pos) => assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name),
                None => assert_eq!(p.pos, -1, "{}: pkt {idx} pos (ffprobe N/A)", f.name),
            }
            assert_eq!(
                Some(p.duration),
                rp.duration,
                "{}: pkt {idx} duration",
                f.name
            );
            duration_sum += p.duration;
            assert_eq!(
                p.flags & rustmpeg_util::pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt (ffprobe {})",
                f.name,
                rp.flags
            );
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(
                p.time_base,
                AVRational::new(0, 1),
                "{}: pkt {idx} tb",
                f.name
            );
            payload.extend_from_slice(p.data());
        }
        match r.stream_field_i64(0, "duration_ts") {
            Some(est) => assert_eq!(
                est, duration_sum,
                "{}: ffprobe duration estimate = sum of packet durations",
                f.name
            ),
            None => assert!(d.packets.is_empty()),
        }
        let want_md5 = f
            .raw_md5
            .map(str::to_string)
            .unwrap_or_else(|| md5_hex(b""));
        assert_eq!(md5_hex(&payload), want_md5, "{}: payload md5", f.name);
        assert_eq!(d.end, f.end, "{}: end of stream", f.name);

        // Byte-identical mux replay: header + demuxed packets must reproduce
        // the system ffmpeg muxer output exactly.
        if let Some(remux_path) = f.remux {
            let expected = load_hex(remux_path);
            let header_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
            let url = if header_size == 12 {
                "fixture.pcm"
            } else {
                "fixture.alp"
            };
            let mut mux_ctx = AVFormatContext::new(url);
            mux_ctx.streams.push(st.clone());
            let mut mux = AlpMuxer::new();
            let mut out = MemoryIo::new_writable();
            mux.write_header(&mut mux_ctx, &mut out)
                .unwrap_or_else(|e| panic!("{}: mux header {e}", f.name));
            for (i, p) in d.packets.iter().enumerate() {
                mux.write_packet(&mut mux_ctx, &mut out, p)
                    .unwrap_or_else(|e| panic!("{}: mux pkt {i} {e}", f.name));
            }
            mux.write_trailer(&mut mux_ctx, &mut out).unwrap();
            assert_eq!(
                out.into_bytes(),
                expected,
                "{}: byte-identical mux output",
                f.name
            );
        }
    }
}

#[test]
fn alp_mux_parameters() {
    fn ctx(channels: i32, rate: i32, url: &str) -> AVFormatContext {
        let mut ctx = AVFormatContext::new(url);
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_ALP;
        st.codecpar.sample_rate = rate;
        st.codecpar.ch_layout.nb_channels = channels;
        ctx
    }

    // More than two channels: EINVAL, nothing written (init runs first).
    let mut io = MemoryIo::new_writable();
    let mut m = AlpMuxer::new();
    assert_eq!(
        m.write_header(&mut ctx(3, 22050, "x.alp"), &mut io),
        Err(-22)
    );
    assert!(io.as_bytes().is_empty());

    // Sample rate above 44100: EINVAL.
    let mut io = MemoryIo::new_writable();
    let mut m = AlpMuxer::new();
    assert_eq!(
        m.write_header(&mut ctx(1, 48001, "x.alp"), &mut io),
        Err(-22)
    );
    assert!(io.as_bytes().is_empty());

    // TUN requires 22050 Hz.
    let mut io = MemoryIo::new_writable();
    let mut m = AlpMuxer::with_type(AlpType::Tun);
    assert_eq!(
        m.write_header(&mut ctx(1, 32000, "x.alp"), &mut io),
        Err(-22)
    );
    assert!(io.as_bytes().is_empty());

    // auto resolves from the URL extension, case-insensitively.
    let mut io = MemoryIo::new_writable();
    let mut m = AlpMuxer::new();
    m.write_header(&mut ctx(2, 44100, "x.PCM"), &mut io)
        .unwrap();
    assert_eq!(m.kind(), AlpType::Pcm);
    assert_eq!(
        io.as_bytes(),
        &[
            b'A', b'L', b'P', b' ', 12, 0, 0, 0, b'A', b'D', b'P', b'C', b'M', 0, 0, 2, 0x44, 0xac,
            0, 0
        ]
    );

    let mut io = MemoryIo::new_writable();
    let mut m = AlpMuxer::new();
    m.write_header(&mut ctx(1, 22050, "x.tun"), &mut io)
        .unwrap();
    assert_eq!(m.kind(), AlpType::Tun);
    assert_eq!(io.as_bytes().len(), 16);

    // Explicit PCM type on a 22050 Hz stream writes the 12-byte header with
    // the explicit rate.
    let mut io = MemoryIo::new_writable();
    let mut m = AlpMuxer::with_type(AlpType::Pcm);
    m.write_header(&mut ctx(1, 22050, "x.tun"), &mut io)
        .unwrap();
    assert_eq!(
        io.as_bytes(),
        &[
            b'A', b'L', b'P', b' ', 12, 0, 0, 0, b'A', b'D', b'P', b'C', b'M', 0, 0, 1, 0x22, 0x56,
            0, 0
        ]
    );
}

/// `alp_seek`: timestamp 0 rewinds to the payload start, anything else is
/// EINVAL.
#[test]
fn alp_read_seek() {
    let data = load_hex("tests/alp/alp_tun_real.alp.hex");
    let mut demux = AlpDemuxer::new();
    let mut ctx = AVFormatContext::new("seek.alp");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let first = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(first.pos, 16);
    // At EOF now, but seeking back resets the position.
    assert_eq!(demux.read_seek(&mut ctx, &mut io, 0, false), Ok(()));
    let again = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(again.data(), first.data());
    assert_eq!(demux.read_seek(&mut ctx, &mut io, 1, false), Err(-22));
}

// ---------------------------------------------------------------------------
// SDNS
// ---------------------------------------------------------------------------

struct SdnsFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    end: i32,
    raw_md5: Option<&'static str>,
}

const SDNS_FIXTURES: &[SdnsFixture] = &[
    SdnsFixture {
        name: "sdns_stereo_48k",
        input: "tests/sdns/sdns_stereo_48k.sdns.hex",
        reference: "tests/sdns/sdns_stereo_48k.sdns.ffprobe.txt",
        probe: 33,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("aff72898f6ff3de223f434590f1c5aea"),
    },
    SdnsFixture {
        name: "sdns_mono_22050",
        input: "tests/sdns/sdns_mono_22050.sdns.hex",
        reference: "tests/sdns/sdns_mono_22050.sdns.ffprobe.txt",
        probe: 33,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("50054a8143fb7a1acda94acc39711ba8"),
    },
    SdnsFixture {
        name: "sdns_5ch",
        input: "tests/sdns/sdns_5ch.sdns.hex",
        reference: "tests/sdns/sdns_5ch.sdns.ffprobe.txt",
        probe: 33,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("a270625b5585c8a23efd8f9b366a3aa3"),
    },
    SdnsFixture {
        name: "sdns_6ch",
        input: "tests/sdns/sdns_6ch.sdns.hex",
        reference: "tests/sdns/sdns_6ch.sdns.ffprobe.txt",
        probe: 33,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("916f0fc073aaa463482983a2e457413d"),
    },
    SdnsFixture {
        name: "sdns_8ch",
        input: "tests/sdns/sdns_8ch.sdns.hex",
        reference: "tests/sdns/sdns_8ch.sdns.ffprobe.txt",
        probe: 33,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("a270625b5585c8a23efd8f9b366a3aa3"),
    },
    SdnsFixture {
        name: "sdns_12ch",
        input: "tests/sdns/sdns_12ch.sdns.hex",
        reference: "tests/sdns/sdns_12ch.sdns.ffprobe.txt",
        probe: 33,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("a270625b5585c8a23efd8f9b366a3aa3"),
    },
    SdnsFixture {
        name: "sdns_16ch",
        input: "tests/sdns/sdns_16ch.sdns.hex",
        reference: "tests/sdns/sdns_16ch.sdns.ffprobe.txt",
        probe: 33,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("a270625b5585c8a23efd8f9b366a3aa3"),
    },
    SdnsFixture {
        // Probe rejects the magic, read_header never checks it.
        name: "sdns_bad_magic",
        input: "tests/sdns/sdns_bad_magic.sdns.hex",
        reference: "tests/sdns/sdns_bad_magic.sdns.ffprobe.txt",
        probe: 0,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("a270625b5585c8a23efd8f9b366a3aa3"),
    },
    SdnsFixture {
        name: "sdns_rate0",
        input: "tests/sdns/sdns_rate0.sdns.hex",
        reference: "tests/sdns/sdns_rate0.sdns.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
    },
    SdnsFixture {
        // Probe reads the rate as unsigned (passes), the demuxer casts it to
        // int and rejects the negative sample rate.
        name: "sdns_highrate",
        input: "tests/sdns/sdns_highrate.sdns.hex",
        reference: "tests/sdns/sdns_highrate.sdns.ffprobe.txt",
        probe: 33,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
    },
    SdnsFixture {
        name: "sdns_ch0",
        input: "tests/sdns/sdns_ch0.sdns.hex",
        reference: "tests/sdns/sdns_ch0.sdns.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
    },
    SdnsFixture {
        name: "sdns_ch129",
        input: "tests/sdns/sdns_ch129.sdns.hex",
        reference: "tests/sdns/sdns_ch129.sdns.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
    },
    SdnsFixture {
        name: "sdns_hdr_only",
        input: "tests/sdns/sdns_hdr_only.sdns.hex",
        reference: "tests/sdns/sdns_hdr_only.sdns.ffprobe.txt",
        probe: 33,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: None,
    },
    SdnsFixture {
        name: "sdns_short",
        input: "tests/sdns/sdns_short.sdns.hex",
        reference: "tests/sdns/sdns_short.sdns.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
    },
];

/// Independent restatement of the XMA1 extradata the C demuxer builds:
/// channel-pair count at [4], `min(2, remaining)` channels per pair at
/// [8 + 20*i + 17], everything else zero.
fn expected_sdns_extradata(channels: i32) -> Vec<u8> {
    let mut e = vec![0u8; 8 + 20 * ((channels + 1) / 2) as usize];
    e[4] = ((channels + 1) / 2) as u8;
    for i in 0..i32::from(e[4]) {
        e[8 + 20 * i as usize + 17] = 2.min(channels - i * 2) as u8;
    }
    e
}

#[test]
fn oracle_sdns_demux() {
    for f in SDNS_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = SdnsDemuxer::new();
        let Some(d) = demux_all(f.name, &mut demux, &data, f.probe, f.header_error) else {
            assert_ne!(r.rc, 0, "{}: ffprobe should fail too", f.name);
            continue;
        };

        assert_eq!(d.ctx.format_name, "sdns");
        assert_eq!(d.ctx.format_long_name, "Xbox SDNS");
        assert_eq!(r.format_field("format_name"), Some("sdns"));
        assert_eq!(d.ctx.start_time, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.duration, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.bit_rate, 0);
        assert_eq!(d.ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &d.ctx.streams[0];

        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(r.stream_field(0, "codec_type"), Some("audio"));
        assert_eq!(
            st.codecpar.codec_id,
            codec_id_from_name(r.stream_field(0, "codec_name").unwrap()),
            "{}: codec id",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0);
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
        assert_eq!(
            st.codecpar.ch_layout.mask,
            layout_mask_from_name(r.stream_field(0, "channel_layout").unwrap()),
            "{}: channel layout mask",
            f.name
        );
        assert_eq!(st.codecpar.block_align, 2048);
        // The demuxer never touches codecpar.format; ffprobe's fltp comes
        // from the XMA decoder probed by find_stream_info.
        assert_eq!(st.codecpar.format, 0, "{}: sample fmt untouched", f.name);
        assert_eq!(
            st.time_base,
            r.time_base(0).unwrap(),
            "{}: time base",
            f.name
        );
        assert_eq!(st.start_time, AV_NOPTS_VALUE);
        assert_eq!(st.duration, AV_NOPTS_VALUE);
        if let Some(bits) = r.stream_field_i64(0, "bits_per_sample") {
            assert_eq!(
                i64::from(expected_bits_per_sample(st.codecpar.codec_id)),
                bits,
                "{}: bits per sample",
                f.name
            );
        }
        let want_extradata = expected_sdns_extradata(st.codecpar.ch_layout.nb_channels);
        assert_eq!(
            st.codecpar.extradata.len() as i64,
            r.stream_field_i64(0, "extradata_size").unwrap(),
            "{}: extradata size",
            f.name
        );
        assert_eq!(
            st.codecpar.extradata, want_extradata,
            "{}: extradata",
            f.name
        );

        assert_eq!(d.packets.len(), r.packets.len(), "{}: packet count", f.name);
        let mut payload = Vec::new();
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            match rp.pos {
                Some(pos) => assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name),
                None => assert_eq!(p.pos, -1, "{}: pkt {idx} pos (ffprobe N/A)", f.name),
            }
            assert_eq!(
                p.flags & rustmpeg_util::pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt (ffprobe {})",
                f.name,
                rp.flags
            );
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            payload.extend_from_slice(p.data());
        }
        let want_md5 = f
            .raw_md5
            .map(str::to_string)
            .unwrap_or_else(|| md5_hex(b""));
        assert_eq!(md5_hex(&payload), want_md5, "{}: payload md5", f.name);
        assert_eq!(d.end, f.end, "{}: end of stream", f.name);
    }
}

// ---------------------------------------------------------------------------
// PMP
// ---------------------------------------------------------------------------

struct PmpFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    end: i32,
    /// The demuxer rejects an invalid time base (0/1 stays), ffprobe later
    /// guesses one in find_stream_info.
    tb_invalid: bool,
}

const PMP_FIXTURES: &[PmpFixture] = &[
    PmpFixture {
        name: "pmp_mpeg4_mp3",
        input: "tests/pmp/pmp_mpeg4_mp3.pmp.hex",
        reference: "tests/pmp/pmp_mpeg4_mp3.pmp.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        tb_invalid: false,
    },
    PmpFixture {
        name: "pmp_3streams",
        input: "tests/pmp/pmp_3streams.pmp.hex",
        reference: "tests/pmp/pmp_3streams.pmp.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        tb_invalid: false,
    },
    PmpFixture {
        name: "pmp_unsupported_codecs",
        input: "tests/pmp/pmp_unsupported_codecs.pmp.hex",
        reference: "tests/pmp/pmp_unsupported_codecs.pmp.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        tb_invalid: false,
    },
    PmpFixture {
        name: "pmp_zero_timebase",
        input: "tests/pmp/pmp_zero_timebase.pmp.hex",
        reference: "tests/pmp/pmp_zero_timebase.pmp.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        tb_invalid: true,
    },
    PmpFixture {
        name: "pmp_no_audio",
        input: "tests/pmp/pmp_no_audio.pmp.hex",
        reference: "tests/pmp/pmp_no_audio.pmp.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        tb_invalid: false,
    },
    PmpFixture {
        name: "pmp_bad_magic",
        input: "tests/pmp/pmp_bad_magic.pmp.hex",
        reference: "tests/pmp/pmp_bad_magic.pmp.ffprobe.txt",
        probe: 0,
        header_error: None,
        end: AVERROR_EOF,
        tb_invalid: false,
    },
    PmpFixture {
        name: "pmp_version2",
        input: "tests/pmp/pmp_version2.pmp.hex",
        reference: "tests/pmp/pmp_version2.pmp.ffprobe.txt",
        probe: 0,
        header_error: None,
        end: AVERROR_EOF,
        tb_invalid: false,
    },
    PmpFixture {
        name: "pmp_trunc_payload",
        input: "tests/pmp/pmp_trunc_payload.pmp.hex",
        reference: "tests/pmp/pmp_trunc_payload.pmp.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        tb_invalid: false,
    },
    PmpFixture {
        name: "pmp_trailing_zero",
        input: "tests/pmp/pmp_trailing_zero.pmp.hex",
        reference: "tests/pmp/pmp_trailing_zero.pmp.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        tb_invalid: false,
    },
    PmpFixture {
        name: "pmp_packet_too_small",
        input: "tests/pmp/pmp_packet_too_small.pmp.hex",
        reference: "tests/pmp/pmp_packet_too_small.pmp.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        tb_invalid: false,
    },
    PmpFixture {
        name: "pmp_first_beyond",
        input: "tests/pmp/pmp_first_beyond.pmp.hex",
        reference: "tests/pmp/pmp_first_beyond.pmp.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        tb_invalid: false,
    },
    PmpFixture {
        name: "pmp_index_eof",
        input: "tests/pmp/pmp_index_eof.pmp.hex",
        reference: "tests/pmp/pmp_index_eof.pmp.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        tb_invalid: false,
    },
];

#[test]
fn oracle_pmp_demux() {
    for f in PMP_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = PmpDemuxer::new();
        let Some(d) = demux_all(f.name, &mut demux, &data, f.probe, f.header_error) else {
            assert_ne!(r.rc, 0, "{}: ffprobe should fail too", f.name);
            continue;
        };

        assert_eq!(d.ctx.format_name, "pmp");
        assert_eq!(d.ctx.format_long_name, "Playstation Portable PMP");
        assert_eq!(r.format_field("format_name"), Some("pmp"));
        assert_eq!(d.ctx.start_time, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.duration, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.bit_rate, 0);
        assert_eq!(r.streams.len(), d.ctx.streams.len(), "{}: streams", f.name);

        for (i, st) in d.ctx.streams.iter().enumerate() {
            let want_type = match r.stream_field(i, "codec_type") {
                Some("video") => AVMEDIA_TYPE_VIDEO,
                Some("audio") => AVMEDIA_TYPE_AUDIO,
                other => panic!("{}: stream {i} type {other:?}", f.name),
            };
            assert_eq!(st.codecpar.codec_type, want_type, "{}: st {i} type", f.name);
            assert_eq!(
                st.codecpar.codec_id,
                codec_id_from_name(r.stream_field(i, "codec_name").unwrap()),
                "{}: st {i} codec",
                f.name
            );
            assert_eq!(st.codecpar.codec_tag, 0);
            assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: st {i} start", f.name);
            if let Some(tb) = r.time_base(i) {
                if f.tb_invalid && i == 0 {
                    assert_eq!(st.time_base, AVRational::new(0, 1), "{}: st {i} tb", f.name);
                } else {
                    assert_eq!(st.time_base, tb, "{}: st {i} time base", f.name);
                }
            }
            if want_type == AVMEDIA_TYPE_VIDEO {
                if let Some(w) = r.stream_field_i64(i, "width") {
                    assert_eq!(i64::from(st.codecpar.width), w, "{}: st {i} width", f.name);
                }
                if let Some(h) = r.stream_field_i64(i, "height") {
                    assert_eq!(
                        i64::from(st.codecpar.height),
                        h,
                        "{}: st {i} height",
                        f.name
                    );
                }
                if let Some(nf) = r.stream_field_i64(i, "nb_frames") {
                    assert_eq!(st.nb_frames, nf, "{}: st {i} nb frames", f.name);
                }
                // pmp_header sets the video duration to index_cnt.
                assert_eq!(
                    st.duration,
                    r.stream_field_i64(i, "duration_ts").unwrap(),
                    "{}: st {i} duration",
                    f.name
                );
            } else {
                assert_eq!(
                    st.codecpar.sample_rate,
                    r.stream_field_i64(i, "sample_rate").unwrap() as i32,
                    "{}: st {i} sample rate",
                    f.name
                );
                assert_eq!(
                    st.codecpar.ch_layout.nb_channels,
                    r.stream_field_i64(i, "channels").unwrap() as i32,
                    "{}: st {i} channels",
                    f.name
                );
                // The demuxer leaves audio duration alone; ffprobe's value is
                // estimated by find_stream_info.
                assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: st {i} duration", f.name);
            }
        }

        assert_eq!(d.packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            match rp.pos {
                Some(pos) => assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name),
                None => assert_eq!(p.pos, -1, "{}: pkt {idx} pos (ffprobe N/A)", f.name),
            }
            assert_eq!(
                p.flags & rustmpeg_util::pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt (ffprobe {})",
                f.name,
                rp.flags
            );
            // pts/dts/duration are interpolated by compute_pkt_fields().
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            // pos + size pin the payload bytes exactly.
            assert_eq!(&data[p.pos as usize..p.pos as usize + p.size()], p.data());
        }

        // Index bookkeeping (not exposed by ffprobe, checked against the
        // header layout): first packet pos is the end of the index table.
        let index = demux.index();
        let index_cnt = r.stream_field_i64(0, "duration_ts").unwrap() as usize;
        assert_eq!(index.len(), index_cnt, "{}: index entries", f.name);
        if let Some(first) = index.first() {
            assert_eq!(
                first.pos,
                56 + 4 * index_cnt as i64,
                "{}: first pos",
                f.name
            );
            assert_eq!(first.timestamp, 0);
            assert_eq!(first.flags & 1, 1, "{}: first keyframe", f.name);
        }
        for (i, e) in index.iter().enumerate() {
            assert_eq!(e.timestamp, i as i64, "{}: index ts {i}", f.name);
            if i > 0 {
                let prev = index[i - 1];
                assert_eq!(
                    e.pos,
                    prev.pos + i64::from(prev.size),
                    "{}: index pos {i}",
                    f.name
                );
            }
        }

        assert_eq!(d.end, f.end, "{}: end of stream", f.name);
    }
}

/// Read-header-only checks for paths ffprobe cannot reach: H.264/AAC codec
/// mapping (the H.264 parser needs a real elementary stream) and the 128
/// channel UNSPEC layout fallback (the XMA decoder refuses >16 channels).
#[test]
fn pmp_codec_mapping_and_sdns_layout_fallback() {
    // PMP header with H.264 video + AAC audio.
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"pmpm");
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&1u32.to_le_bytes()); // H.264
    hdr.extend_from_slice(&0u32.to_le_bytes()); // index count
    hdr.extend_from_slice(&320u32.to_le_bytes());
    hdr.extend_from_slice(&240u32.to_le_bytes());
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&25u32.to_le_bytes());
    hdr.extend_from_slice(&1u32.to_le_bytes()); // AAC
    hdr.extend_from_slice(&1u16.to_le_bytes()); // 2 streams
    hdr.extend_from_slice(&[0u8; 10]);
    hdr.extend_from_slice(&48000u32.to_le_bytes());
    hdr.extend_from_slice(&1u32.to_le_bytes()); // 2 channels
    let mut demux = PmpDemuxer::new();
    let mut ctx = AVFormatContext::new("mapping");
    let mut io = MemoryIo::from_slice(&hdr);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_H264);
    assert_eq!(ctx.streams[1].codecpar.codec_id, AV_CODEC_ID_AAC);
    assert_eq!(ctx.streams[1].codecpar.sample_rate, 48000);
    assert_eq!(ctx.streams[1].codecpar.ch_layout.nb_channels, 2);
    assert_eq!(ctx.streams[1].time_base, AVRational::new(1, 48000));
    // pmp_seek() resets the stream cursor and falls back to the default seek.
    assert_eq!(demux.read_seek(&mut ctx, &mut io, 0, false), Err(-1));

    // SDNS 128 channels: beyond the standard layout table -> UNSPEC mask 0.
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"SDNS");
    hdr.extend_from_slice(&0u32.to_le_bytes());
    hdr.extend_from_slice(&48000u32.to_be_bytes());
    hdr.extend_from_slice(&128u32.to_be_bytes());
    let mut demux = SdnsDemuxer::new();
    let mut ctx = AVFormatContext::new("sdns128");
    let mut io = MemoryIo::from_slice(&hdr);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].codecpar.ch_layout.nb_channels, 128);
    assert_eq!(ctx.streams[0].codecpar.ch_layout.mask, 0);
    assert_eq!(ctx.streams[0].codecpar.extradata.len(), 8 + 20 * 64);
}
