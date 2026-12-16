//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for the
//! Sierra SOL and raw GSM demuxers.
//!
//! Fixture bytes are embedded as hex under `tests/sol` / `tests/gsm`; the
//! matching `*.ffprobe.txt` files are the ffprobe 9.1 output captured at dev
//! time (`ffprobe -show_format -show_streams -show_packets`). Packet
//! expectations are read back from those embedded ffprobe files, field by
//! field:
//!
//! * SOL: `sol_read_header`/`sol_read_packet` own the stream codec/tag/
//!   layout/rate/time_base and the packet size/pos. ffprobe additionally
//!   shows interpolated packet pts/dts/duration and a KEY flag; those are
//!   produced by `compute_pkt_fields()` in libavformat/demux.c from the PCM
//!   frame duration, not by sol.c, so only size/pos are compared and the
//!   test additionally asserts the demuxer leaves pts/dts/duration/flags at
//!   their packet defaults (AV_NOPTS_VALUE / 0 / 0).
//! * GSM: `gsm_read_packet` owns size (33), pts (pos / 33), duration (1) and
//!   pos; those are compared. dts = pts and the KEY flag are again added by
//!   demux.c (`ff_is_intra_only`), so dts is asserted to stay NOPTS.
//!
//! GSM fixtures are raw 33-byte GSM 06.10 frames produced by `libgsm`
//! (`ffmpeg -i tone.wav -c:a libgsm -f data out.gsm`): the `gsm` muxer only
//! accepts the plain `gsm` codec and `libgsm_ms` emits WAV49 packing (65-byte
//! pairs of 32+33 bytes), which is not what this demuxer reads. The
//! `gsm_ms_wav49` fixture keeps that trap visible. SOL has no encoder, so
//! the files were crafted from the header layout in sol.c.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_GSM, AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_PCM_U8, AV_CODEC_ID_SOL_DPCM,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::{GsmDemuxer, SolDemuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational};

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

/// One `[PACKET]` block of ffprobe output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ProbePacket {
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    pos: i64,
}

/// Parse the `[PACKET]` blocks (key=value lines) out of ffprobe output.
fn parse_ffprobe_packets(path: &str) -> Vec<ProbePacket> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    let mut cur: Option<ProbePacket> = None;
    for line in text.lines() {
        match line.trim() {
            "[PACKET]" => {
                cur = Some(ProbePacket { pts: None, dts: None, duration: None, size: 0, pos: 0 });
            }
            "[/PACKET]" => out.push(cur.take().expect("packet block")),
            _ => {
                let Some(p) = cur.as_mut() else { continue };
                let Some((key, val)) = line.split_once('=') else { continue };
                let num = |v: &str| v.parse::<i64>().ok();
                match key {
                    "pts" => p.pts = num(val),
                    "dts" => p.dts = num(val),
                    "duration" => p.duration = num(val),
                    "size" => p.size = val.parse().expect("size"),
                    "pos" => p.pos = val.parse().expect("pos"),
                    _ => {}
                }
            }
        }
    }
    assert!(cur.is_none(), "{path}: unterminated packet block");
    out
}

// ---------------------------------------------------------------------------
// Sierra SOL
// ---------------------------------------------------------------------------

struct SolFixture {
    name: &'static str,
    /// md5 of the concatenated packet payloads
    /// (`ffmpeg -i f -map 0:a -c copy -f data -`); None when ffmpeg errors.
    raw_md5: Option<&'static str>,
    input: &'static str,
    reference: &'static str,
    /// `sol_probe` score.
    probe: i32,
    /// `sol_read_header` result when the format is forced (None = success).
    header_error: Option<i32>,
    codec_id: i32,
    codec_tag: u32,
    sample_rate: i32,
    channel_mask: u64,
    channels: i32,
    time_base: (i32, i32),
}

const SOL_FIXTURES: &[SolFixture] = &[
    SolFixture {
        // old magic: 13-byte header, mono even with the stereo bit set.
        name: "sol_u8_old",
        raw_md5: Some("33d9712cc5eb0bf18a41ed54a908e412"),
        input: "tests/sol/sol_u8_old.sol.hex",
        reference: "tests/sol/sol_u8_old.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_U8,
        codec_tag: 0,
        sample_rate: 8000,
        channel_mask: 0x4,
        channels: 1,
        time_base: (1, 8000),
    },
    SolFixture {
        name: "sol_u8_new",
        raw_md5: Some("f85d474760cb48f459327ba2209c185d"),
        input: "tests/sol/sol_u8_new.sol.hex",
        reference: "tests/sol/sol_u8_new.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_U8,
        codec_tag: 0,
        sample_rate: 11025,
        channel_mask: 0x4,
        channels: 1,
        time_base: (1, 11025),
    },
    SolFixture {
        name: "sol_s16le_stereo",
        raw_md5: Some("10046f077f2082ac19676b8079f1cb1a"),
        input: "tests/sol/sol_s16le_stereo.sol.hex",
        reference: "tests/sol/sol_s16le_stereo.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16LE,
        codec_tag: 0,
        sample_rate: 44100,
        channel_mask: 0x3,
        channels: 2,
        time_base: (1, 44100),
    },
    SolFixture {
        // old magic + DPCM + 16-bit + stereo bits: tag 1, forced mono.
        name: "sol_dpcm_old",
        raw_md5: Some("5b94d6121093bdefa55202f80d414519"),
        input: "tests/sol/sol_dpcm_old.sol.hex",
        reference: "tests/sol/sol_dpcm_old.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_SOL_DPCM,
        codec_tag: 1,
        sample_rate: 22050,
        channel_mask: 0x4,
        channels: 1,
        time_base: (1, 22050),
    },
    SolFixture {
        // 0x0C0D + DPCM, no 16-bit: SOL_DPCM_NEW8 -> tag 2.
        name: "sol_dpcm_new8",
        raw_md5: Some("5b94d6121093bdefa55202f80d414519"),
        input: "tests/sol/sol_dpcm_new8.sol.hex",
        reference: "tests/sol/sol_dpcm_new8.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_SOL_DPCM,
        codec_tag: 2,
        sample_rate: 11025,
        channel_mask: 0x4,
        channels: 1,
        time_base: (1, 11025),
    },
    SolFixture {
        // DPCM + 16-bit: SOL_DPCM_NEW16 -> tag 3.
        name: "sol_dpcm_new16",
        raw_md5: Some("5b94d6121093bdefa55202f80d414519"),
        input: "tests/sol/sol_dpcm_new16.sol.hex",
        reference: "tests/sol/sol_dpcm_new16.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_SOL_DPCM,
        codec_tag: 3,
        sample_rate: 16000,
        channel_mask: 0x4,
        channels: 1,
        time_base: (1, 16000),
    },
    SolFixture {
        // 0x0C8D + DPCM without 16-bit: SOL_DPCM_OLD -> tag 1.
        name: "sol_dpcm_c8d",
        raw_md5: Some("9f384b862741b049b2c0110ec1e9af45"),
        input: "tests/sol/sol_dpcm_c8d.sol.hex",
        reference: "tests/sol/sol_dpcm_c8d.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_SOL_DPCM,
        codec_tag: 1,
        sample_rate: 8000,
        channel_mask: 0x4,
        channels: 1,
        time_base: (1, 8000),
    },
    SolFixture {
        // stereo bit without 16-bit/DPCM: PCM U8 stereo.
        name: "sol_u8_stereo",
        raw_md5: Some("3ea74b65673e1390b90da3e462c02f9f"),
        input: "tests/sol/sol_u8_stereo.sol.hex",
        reference: "tests/sol/sol_u8_stereo.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_U8,
        codec_tag: 0,
        sample_rate: 48000,
        channel_mask: 0x3,
        channels: 2,
        time_base: (1, 48000),
    },
    SolFixture {
        // header only: first read_packet hits EOF.
        name: "sol_hdr_only",
        raw_md5: Some("d41d8cd98f00b204e9800998ecf8427e"),
        input: "tests/sol/sol_hdr_only.sol.hex",
        reference: "tests/sol/sol_hdr_only.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_U8,
        codec_tag: 0,
        sample_rate: 8000,
        channel_mask: 0x4,
        channels: 1,
        time_base: (1, 8000),
    },
    SolFixture {
        // payload exactly one MAX_SIZE packet: one packet, then EOF.
        name: "sol_exact_4096",
        raw_md5: Some("d105289f5617c241f52a191c6b2fc809"),
        input: "tests/sol/sol_exact_4096.sol.hex",
        reference: "tests/sol/sol_exact_4096.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_U8,
        codec_tag: 0,
        sample_rate: 8000,
        channel_mask: 0x4,
        channels: 1,
        time_base: (1, 8000),
    },
    SolFixture {
        // "SOX\0" tag: probe fails; without an explicit format ffprobe also
        // fails to identify the file. Forced open fails with -1 (EPERM).
        name: "sol_bad_tag",
        raw_md5: None,
        input: "tests/sol/sol_bad_tag.sol.hex",
        reference: "tests/sol/sol_bad_tag.ffprobe.txt",
        probe: 0,
        header_error: Some(-1),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channel_mask: 0,
        channels: 0,
        time_base: (0, 1),
    },
];

#[test]
fn oracle_sol_demux_fields_and_packets() {
    for f in SOL_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = SolDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Ok(()) => assert_eq!(f.header_error, None, "{}: unexpected header success", f.name),
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                continue;
            }
        }

        assert_eq!(ctx.format_name, "sol", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Sierra SOL", "{}: long name", f.name);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.codec_id, f.codec_id, "{}: codec id", f.name);
        assert_eq!(st.codecpar.codec_tag, f.codec_tag, "{}: codec tag", f.name);
        assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{}: sample rate", f.name);
        assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{}: channels", f.name);
        assert_eq!(st.codecpar.ch_layout.mask, f.channel_mask, "{}: channel mask", f.name);
        assert_eq!(
            st.time_base,
            AVRational::new(f.time_base.0, f.time_base.1),
            "{}: time base",
            f.name
        );
        let time_base = st.time_base;

        let expected = parse_ffprobe_packets(f.reference);
        let mut payload = Vec::new();
        for (idx, exp) in expected.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(p.stream_index, 0, "{}: packet {idx} stream", f.name);
            assert_eq!(p.size(), exp.size, "{}: packet {idx} size", f.name);
            assert_eq!(p.pos, exp.pos, "{}: packet {idx} pos", f.name);
            // sol_read_packet leaves these at the av_new_packet defaults;
            // ffprobe's pts/duration/flags come from demux.c interpolation.
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: packet {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: packet {idx} dts", f.name);
            assert_eq!(p.duration, 0, "{}: packet {idx} duration", f.name);
            assert_eq!(p.flags, 0, "{}: packet {idx} flags", f.name);
            assert_eq!(p.time_base, time_base, "{}: packet {idx} time base", f.name);
            payload.extend_from_slice(p.data());
        }
        if let Some(expected_md5) = f.raw_md5 {
            assert_eq!(md5_hex(&payload), expected_md5, "{}: payload md5", f.name);
        }
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF,
            "{}: end of stream",
            f.name
        );
    }
}

#[test]
fn sol_zero_rate_leaves_time_base_unset() {
    // ffprobe aborts opening this file ("Invalid sample rate: 0"), so this is
    // our own expectation: avpriv_set_pts_info() rejects 1/0 and the stream
    // keeps the default 0/1 time base.
    let data = load_hex("tests/sol/sol_rate0.sol.hex");
    let mut demux = SolDemuxer::new();
    let mut ctx = AVFormatContext::new("sol_rate0");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.sample_rate, 0);
    assert_eq!(st.time_base, AVRational::new(0, 1));
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_U8);
    assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
}

#[test]
fn sol_probe_matches_upstream_heuristics() {
    // The C probe reads up to buf[5]; AVProbeData padding is zero, so a
    // 5-byte "..SOL" buffer still probes as SOL.
    assert_eq!(SolDemuxer::new().probe(b"\x8d\x0bSOL"), 100);
    assert_eq!(SolDemuxer::new().probe(b"\x8d\x0bSOL\x00"), 100);
    assert_eq!(SolDemuxer::new().probe(b"\x8d\x0bSOL\x01"), 0);
    // Valid tag, unknown magic.
    assert_eq!(SolDemuxer::new().probe(b"\x00\x00SOL\x00"), 0);
    // All three accepted magics.
    for magic in [0x0B8Du16, 0x0C0D, 0x0C8D] {
        let mut buf = magic.to_le_bytes().to_vec();
        buf.extend_from_slice(b"SOL\x00");
        assert_eq!(SolDemuxer::new().probe(&buf), 100, "magic {magic:#06x}");
    }
    assert_eq!(SolDemuxer::new().probe(&[]), 0);
}

#[test]
fn sol_empty_input_header_fails() {
    // avio_rl16/avio_rl32 return 0 at EOF, so the tag check fails with -1.
    let mut demux = SolDemuxer::new();
    let mut ctx = AVFormatContext::new("empty");
    let mut io = MemoryIo::from_slice(&[]);
    assert_eq!(demux.read_header(&mut ctx, &mut io).unwrap_err(), -1);
    assert!(ctx.streams.is_empty());
}

// ---------------------------------------------------------------------------
// raw GSM
// ---------------------------------------------------------------------------

struct GsmFixture {
    name: &'static str,
    /// md5 of the concatenated packet payloads
    /// (`ffmpeg -i f -map 0:a -c copy -f data -`).
    raw_md5: Option<&'static str>,
    input: &'static str,
    reference: &'static str,
    /// `gsm_probe` score.
    probe: i32,
    /// Error from the read_packet call after the last ffprobe packet.
    end: i32,
}

const GSM_FIXTURES: &[GsmFixture] = &[
    GsmFixture {
        // 50 full frames: 50 >> 5 = 1 > 0 -> probe wins.
        name: "gsm_tone",
        raw_md5: Some("d95dc15be5d46d17156d6b3274cbf821"),
        input: "tests/gsm/gsm_tone.gsm.hex",
        reference: "tests/gsm/gsm_tone.ffprobe.txt",
        probe: 51,
        end: AVERROR_EOF,
    },
    GsmFixture {
        // 10 frames: 10 >> 5 = 0, probe stays 0 (ffmpeg still opens it via
        // the file extension / explicit format).
        name: "gsm_short",
        raw_md5: Some("e0fc4a4300571914bbbb8bb1bf0f0376"),
        input: "tests/gsm/gsm_short.gsm.hex",
        reference: "tests/gsm/gsm_short.ffprobe.txt",
        probe: 0,
        end: AVERROR_EOF,
    },
    GsmFixture {
        // 3 full frames + 10 trailing bytes: partial frame -> INVALIDDATA.
        name: "gsm_trunc",
        raw_md5: Some("7481e1a437cf116794fc5f1deaac0fe1"),
        input: "tests/gsm/gsm_trunc.gsm.hex",
        reference: "tests/gsm/gsm_trunc.ffprobe.txt",
        probe: 0,
        end: AVERROR_INVALIDDATA,
    },
    GsmFixture {
        // A single byte: no full frame, partial read -> INVALIDDATA.
        name: "gsm_one_byte",
        raw_md5: Some("d41d8cd98f00b204e9800998ecf8427e"),
        input: "tests/gsm/gsm_one_byte.gsm.hex",
        reference: "tests/gsm/gsm_one_byte.ffprobe.txt",
        probe: 0,
        end: AVERROR_INVALIDDATA,
    },
    GsmFixture {
        // libgsm_ms output is WAV49 packing (32/33-byte pairs): the probe
        // nibble check fails and 8 bytes are left over after 49 frames.
        name: "gsm_ms_wav49",
        raw_md5: Some("5beb1b93591492e1a50466e403a3929a"),
        input: "tests/gsm/gsm_ms_wav49.gsm.hex",
        reference: "tests/gsm/gsm_ms_wav49.ffprobe.txt",
        probe: 0,
        end: AVERROR_INVALIDDATA,
    },
];

#[test]
fn oracle_gsm_demux_fields_and_packets() {
    for f in GSM_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = GsmDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: header error {e}", f.name));

        assert_eq!(ctx.format_name, "gsm", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "raw GSM", "{}: long name", f.name);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_GSM, "{}: codec", f.name);
        assert_eq!(st.codecpar.sample_rate, 8000, "{}: sample rate", f.name);
        assert_eq!(st.codecpar.bit_rate, 13200, "{}: bit rate", f.name);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1, "{}: channels", f.name);
        assert_eq!(st.codecpar.ch_layout.mask, 0x4, "{}: channel mask", f.name);
        assert_eq!(st.time_base, AVRational::new(1, 50), "{}: time base", f.name);
        let time_base = st.time_base;

        let expected = parse_ffprobe_packets(f.reference);
        let mut payload = Vec::new();
        for (idx, exp) in expected.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(p.stream_index, 0, "{}: packet {idx} stream", f.name);
            assert_eq!(Some(p.pts), exp.pts, "{}: packet {idx} pts", f.name);
            assert_eq!(Some(p.duration), exp.duration, "{}: packet {idx} duration", f.name);
            assert_eq!(p.size(), exp.size, "{}: packet {idx} size", f.name);
            assert_eq!(p.pos, exp.pos, "{}: packet {idx} pos", f.name);
            // dts and the KEY flag are synthesised by demux.c, not gsmdec.c.
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: packet {idx} dts", f.name);
            assert_eq!(p.time_base, time_base, "{}: packet {idx} time base", f.name);
            payload.extend_from_slice(p.data());
        }
        if let Some(expected_md5) = f.raw_md5 {
            assert_eq!(md5_hex(&payload), expected_md5, "{}: payload md5", f.name);
        }
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            f.end,
            "{}: end of stream",
            f.name
        );
    }
}

#[test]
fn gsm_probe_heuristics() {
    let mut valid = vec![0u8; 33 * 64];
    for i in (0..valid.len()).step_by(33) {
        valid[i] = 0xd2;
    }
    assert_eq!(GsmDemuxer::new().probe(&valid[..33 * 50]), 51);
    // 32 valid frames: 32 >> 5 == 1, which must be strictly greater than
    // invalid (1) -> fails with one invalid block.
    let mut mixed = valid[..33 * 33].to_vec();
    mixed[33 * 32] = 0x00;
    assert_eq!(GsmDemuxer::new().probe(&mixed), 0);
    // Exactly one block is not enough (1 >> 5 == 0).
    assert_eq!(GsmDemuxer::new().probe(&valid[..33]), 0);
    // 64 valid frames: 2 > 0.
    assert_eq!(GsmDemuxer::new().probe(&valid[..33 * 64]), 51);
    assert_eq!(GsmDemuxer::new().probe(&[]), 0);
}

#[test]
fn gsm_sample_rate_option_does_not_change_time_base() {
    let data = load_hex("tests/gsm/gsm_short.gsm.hex");
    let mut demux = GsmDemuxer::with_sample_rate(16000);
    let mut ctx = AVFormatContext::new("gsm_short_16k");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.sample_rate, 16000);
    // 33 * 8 * 16000 / 160
    assert_eq!(st.codecpar.bit_rate, 26400);
    // avpriv_set_pts_info always uses GSM_SAMPLE_RATE = 8000.
    assert_eq!(st.time_base, AVRational::new(1, 50));
}

#[test]
fn gsm_sample_rate_option_range() {
    assert_eq!(GsmDemuxer::with_sample_rate(0).sample_rate, 1);
    assert_eq!(
        GsmDemuxer::with_sample_rate(i32::MAX).sample_rate,
        i32::MAX / 33
    );
}
