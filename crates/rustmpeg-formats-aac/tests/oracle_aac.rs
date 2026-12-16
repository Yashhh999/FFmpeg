//! Differential oracle tests against `FFmpeg` 9.1 (Gyan full build) for the
//! AAC ADTS demuxer/muxer.
//!
//! Fixture expected values are verbatim ffprobe output, so long literals keep
//! their plain decimal form.
#![allow(clippy::unreadable_literal)]
//!
//! Fixture bytes are embedded as hex under `tests/fixtures` and were produced
//! at dev time with:
//!
//! ```text
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.5" \
//!        -c:a aac -b:a 64k -f adts mono44.aac
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=0.5" -ac 2 \
//!        -c:a aac -b:a 96k -f adts stereo48.aac
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.5" \
//!        -c:a aac -b:a 24k -f adts mono8k.aac
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=16000:duration=0.5" \
//!        -c:a aac -b:a 32k -f adts mono16k.aac
//! ```
//!
//! `crc_mono44.aac` is hand-crafted from `mono44.aac`: every frame gets
//! `protection_absent = 0`, a zero 16-bit CRC right after the 7-byte header
//! and `aac_frame_length += 2` (the native encoder always writes
//! `protection_absent = 1`, so the 9-byte-header path needs crafted bytes;
//! the decoder ignores the CRC value, it only shifts the payload).
//!
//! `id3_start.aac` = empty ID3v2 tag + `mono44.aac`; `id3_mid.aac` = tag
//! spliced between frame 3 and 4 of `mono44.aac`.
//!
//! The `.ref.aac.hex` files are `ffmpeg -i <in> -c copy -fflags +bitexact -f adts`
//! output: for every ADTS input the muxer runs without extradata and passes
//! packets through, so the remux is byte-identical except that ID3 tags are
//! dropped. Expected stream/packet values below are ffprobe 9.1 output
//! (`-show_streams -show_format -show_packets`).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_aac::{ADTS_TIME_BASE, AV_PKT_DATA_NEW_EXTRADATA, AacDemuxer, AdtsMuxer};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AV_SAMPLE_FMT_FLTP, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational,
    pkt_flag,
};

/// (size, pts, duration, pos) - dts == pts for every ADTS packet.
type Pkt = (usize, i64, i64, i64);

struct Fixture {
    name: &'static str,
    hex: &'static str,
    ref_hex: &'static str,
    /// AudioSpecificConfig (from the AAC track in an MP4 remux of the same
    /// stream; `ffprobe -show_streams -show_data`).
    asc: &'static [u8],
    sample_rate: i32,
    channels: i32,
    layout_mask: u64,
    /// `st->codecpar->bit_rate` (AAC parser running average).
    bit_rate: i64,
    /// `st->duration` (estimate_timings_from_bit_rate).
    duration_ts: i64,
    /// `AVFormatContext.duration` in microseconds.
    duration_us: i64,
    /// `AVFormatContext.bit_rate`.
    format_bit_rate: i64,
    /// Packet `pos` equals the absolute file offset.
    pos_is_file_offset: bool,
    /// `adtsenc` regenerates the encoder's headers byte-identically, so the
    /// payload -> ADTS mux path can be checked against the same oracle bytes.
    header_roundtrip: bool,
    packets: &'static [Pkt],
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "mono44.aac",
        hex: "tests/fixtures/mono44.aac.hex",
        ref_hex: "tests/fixtures/mono44.ref.aac.hex",
        asc: &[0x12, 0x08],
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0x4,
        bit_rate: 62580,
        duration_ts: 15074448,
        duration_us: 534100,
        format_bit_rate: 62580,
        pos_is_file_offset: true,
        header_roundtrip: true,
        packets: &[
            (203, 0, 655360, 0),
            (91, 655360, 655360, 203),
            (139, 1310720, 655360, 294),
            (96, 1966080, 655360, 433),
            (108, 2621440, 655360, 529),
            (126, 3276800, 655360, 637),
            (155, 3932160, 655360, 763),
            (178, 4587520, 655360, 918),
            (193, 5242880, 655360, 1096),
            (194, 5898240, 655360, 1289),
            (196, 6553600, 655360, 1483),
            (188, 7208960, 655360, 1679),
            (195, 7864320, 655360, 1867),
            (194, 8519680, 655360, 2062),
            (187, 9175040, 655360, 2256),
            (197, 9830400, 655360, 2443),
            (189, 10485760, 655360, 2640),
            (194, 11141120, 655360, 2829),
            (192, 11796480, 655360, 3023),
            (191, 12451840, 655360, 3215),
            (203, 13107200, 655360, 3406),
            (301, 13762560, 655360, 3609),
            (268, 14417920, 655360, 3910),
        ],
    },
    Fixture {
        name: "stereo48.aac",
        hex: "tests/fixtures/stereo48.aac.hex",
        ref_hex: "tests/fixtures/stereo48.ref.aac.hex",
        asc: &[0x11, 0x90],
        sample_rate: 48000,
        channels: 2,
        layout_mask: 0x3,
        bit_rate: 75850,
        duration_ts: 15053792,
        duration_us: 533368,
        format_bit_rate: 75850,
        pos_is_file_offset: true,
        header_roundtrip: true,
        packets: &[
            (150, 0, 602112, 0),
            (93, 602112, 602112, 150),
            (115, 1204224, 602112, 243),
            (96, 1806336, 602112, 358),
            (99, 2408448, 602112, 454),
            (101, 3010560, 602112, 553),
            (110, 3612672, 602112, 654),
            (116, 4214784, 602112, 764),
            (132, 4816896, 602112, 880),
            (160, 5419008, 602112, 1012),
            (162, 6021120, 602112, 1172),
            (183, 6623232, 602112, 1334),
            (233, 7225344, 602112, 1517),
            (247, 7827456, 602112, 1750),
            (259, 8429568, 602112, 1997),
            (259, 9031680, 602112, 2256),
            (261, 9633792, 602112, 2515),
            (260, 10235904, 602112, 2776),
            (261, 10838016, 602112, 3036),
            (261, 11440128, 602112, 3297),
            (262, 12042240, 602112, 3558),
            (258, 12644352, 602112, 3820),
            (265, 13246464, 602112, 4078),
            (384, 13848576, 602112, 4343),
            (330, 14450688, 602112, 4727),
        ],
    },
    Fixture {
        name: "mono8k.aac",
        hex: "tests/fixtures/mono8k.aac.hex",
        ref_hex: "tests/fixtures/mono8k.ref.aac.hex",
        asc: &[0x15, 0x88],
        sample_rate: 8000,
        channels: 1,
        layout_mask: 0x4,
        bit_rate: 15587,
        duration_ts: 18063939,
        duration_us: 640021,
        // Overall bit rate truncates: 1247*8*1e6/640021 = 15586.9...
        format_bit_rate: 15586,
        pos_is_file_offset: true,
        header_roundtrip: true,
        packets: &[
            (351, 0, 3612672, 0),
            (94, 3612672, 3612672, 351),
            (186, 7225344, 3612672, 445),
            (196, 10838016, 3612672, 631),
            (420, 14450688, 3612672, 827),
        ],
    },
    Fixture {
        name: "mono16k.aac",
        hex: "tests/fixtures/mono16k.aac.hex",
        ref_hex: "tests/fixtures/mono16k.ref.aac.hex",
        asc: &[0x14, 0x08],
        sample_rate: 16000,
        channels: 1,
        layout_mask: 0x4,
        bit_rate: 22416,
        duration_ts: 16257507,
        duration_us: 576017,
        format_bit_rate: 22416,
        pos_is_file_offset: true,
        header_roundtrip: true,
        packets: &[
            (252, 0, 1806336, 0),
            (57, 1806336, 1806336, 252),
            (150, 3612672, 1806336, 309),
            (125, 5419008, 1806336, 459),
            (127, 7225344, 1806336, 584),
            (145, 9031680, 1806336, 711),
            (155, 10838016, 1806336, 856),
            (245, 12644352, 1806336, 1011),
            (358, 14450688, 1806336, 1256),
        ],
    },
    Fixture {
        // protection_absent == 0: 9-byte headers (7 + CRC), frame_length
        // includes the CRC; packets carry header+CRC+payload unchanged.
        name: "crc_mono44.aac",
        hex: "tests/fixtures/crc_mono44.aac.hex",
        ref_hex: "tests/fixtures/crc_mono44.ref.aac.hex",
        asc: &[0x12, 0x08],
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0x4,
        bit_rate: 63269,
        duration_ts: 15074450,
        duration_us: 534100,
        format_bit_rate: 63269,
        pos_is_file_offset: true,
        // adtsenc always writes protection_absent = 1 (7-byte header), so it
        // cannot regenerate a CRC stream.
        header_roundtrip: false,
        packets: &[
            (205, 0, 655360, 0),
            (93, 655360, 655360, 205),
            (141, 1310720, 655360, 298),
            (98, 1966080, 655360, 439),
            (110, 2621440, 655360, 537),
            (128, 3276800, 655360, 647),
            (157, 3932160, 655360, 775),
            (180, 4587520, 655360, 932),
            (195, 5242880, 655360, 1112),
            (196, 5898240, 655360, 1307),
            (198, 6553600, 655360, 1503),
            (190, 7208960, 655360, 1701),
            (197, 7864320, 655360, 1891),
            (196, 8519680, 655360, 2088),
            (189, 9175040, 655360, 2284),
            (199, 9830400, 655360, 2473),
            (191, 10485760, 655360, 2672),
            (196, 11141120, 655360, 2863),
            (194, 11796480, 655360, 3059),
            (193, 12451840, 655360, 3253),
            (205, 13107200, 655360, 3446),
            (303, 13762560, 655360, 3651),
            (270, 14417920, 655360, 3954),
        ],
    },
    Fixture {
        // Leading 10-byte ID3v2 tag: pos stays absolute and the bit-rate
        // duration estimate uses filesize - data_offset(10).
        name: "id3_start.aac",
        hex: "tests/fixtures/id3_start.aac.hex",
        ref_hex: "tests/fixtures/id3_start.ref.aac.hex",
        asc: &[0x12, 0x08],
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0x4,
        bit_rate: 62580,
        duration_ts: 15074448,
        duration_us: 534100,
        format_bit_rate: 62729,
        pos_is_file_offset: true,
        header_roundtrip: true,
        packets: &[
            (203, 0, 655360, 10),
            (91, 655360, 655360, 213),
            (139, 1310720, 655360, 304),
            (96, 1966080, 655360, 443),
            (108, 2621440, 655360, 539),
            (126, 3276800, 655360, 647),
            (155, 3932160, 655360, 773),
            (178, 4587520, 655360, 928),
            (193, 5242880, 655360, 1106),
            (194, 5898240, 655360, 1299),
            (196, 6553600, 655360, 1493),
            (188, 7208960, 655360, 1689),
            (195, 7864320, 655360, 1877),
            (194, 8519680, 655360, 2072),
            (187, 9175040, 655360, 2266),
            (197, 9830400, 655360, 2453),
            (189, 10485760, 655360, 2650),
            (194, 11141120, 655360, 2839),
            (192, 11796480, 655360, 3033),
            (191, 12451840, 655360, 3225),
            (203, 13107200, 655360, 3416),
            (301, 13762560, 655360, 3619),
            (268, 14417920, 655360, 3920),
        ],
    },
    Fixture {
        // ID3v2 tag between frame 3 and 4: the demuxer consumes it in
        // read_packet, so the parser never sees those bytes and packet pos
        // does NOT include the 10-byte tag (upstream frame_offset accounting).
        name: "id3_mid.aac",
        hex: "tests/fixtures/id3_mid.aac.hex",
        ref_hex: "tests/fixtures/id3_mid.ref.aac.hex",
        asc: &[0x12, 0x08],
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0x4,
        bit_rate: 62580,
        duration_ts: 15110529,
        duration_us: 535379,
        format_bit_rate: 62579,
        pos_is_file_offset: false,
        header_roundtrip: true,
        packets: &[
            (203, 0, 655360, 0),
            (91, 655360, 655360, 203),
            (139, 1310720, 655360, 294),
            (96, 1966080, 655360, 433),
            (108, 2621440, 655360, 529),
            (126, 3276800, 655360, 637),
            (155, 3932160, 655360, 763),
            (178, 4587520, 655360, 918),
            (193, 5242880, 655360, 1096),
            (194, 5898240, 655360, 1289),
            (196, 6553600, 655360, 1483),
            (188, 7208960, 655360, 1679),
            (195, 7864320, 655360, 1867),
            (194, 8519680, 655360, 2062),
            (187, 9175040, 655360, 2256),
            (197, 9830400, 655360, 2443),
            (189, 10485760, 655360, 2640),
            (194, 11141120, 655360, 2829),
            (192, 11796480, 655360, 3023),
            (191, 12451840, 655360, 3215),
            (203, 13107200, 655360, 3406),
            (301, 13762560, 655360, 3609),
            (268, 14417920, 655360, 3910),
        ],
    },
];

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

fn new_mux_ctx(f: &Fixture, extradata: &[u8]) -> AVFormatContext {
    let mut mctx = AVFormatContext::new("out.aac");
    let st = mctx.new_stream();
    st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
    st.codecpar.sample_rate = f.sample_rate;
    st.codecpar.ch_layout.nb_channels = f.channels;
    st.codecpar.extradata = extradata.to_vec();
    mctx
}

fn check(f: &Fixture) {
    let data = load_hex(f.hex);
    let mut d = AacDemuxer::new();
    assert_eq!(d.probe(&data), 51, "{} probe", f.name);

    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));

    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_AAC, "{} codec", f.name);
    assert_eq!(
        st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
        "{} type",
        f.name
    );
    assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{} rate", f.name);
    assert_eq!(
        st.codecpar.ch_layout.nb_channels, f.channels,
        "{} ch",
        f.name
    );
    assert_eq!(st.codecpar.ch_layout.mask, f.layout_mask, "{} mask", f.name);
    // aac_ac3_parser.c: avctx->profile = hdr.object_type - 1; LC == 1.
    assert_eq!(st.codecpar.profile, 1, "{} profile", f.name);
    assert_eq!(st.codecpar.format, AV_SAMPLE_FMT_FLTP, "{} fmt", f.name);
    assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{} br", f.name);
    assert_eq!(st.time_base, AVRational::new(1, 28224000), "{} tb", f.name);
    assert_eq!(st.start_time, AV_NOPTS_VALUE, "{} start", f.name);
    assert_eq!(st.duration, f.duration_ts, "{} duration", f.name);
    assert_eq!(ctx.duration, f.duration_us, "{} ctx duration", f.name);
    assert_eq!(ctx.bit_rate, f.format_bit_rate, "{} ctx br", f.name);
    assert_eq!(ctx.start_time, AV_NOPTS_VALUE, "{} ctx start", f.name);
    assert_eq!(ctx.format_name, "aac", "{} name", f.name);

    let mut packets: Vec<AVPacket> = Vec::new();
    for (i, &(size, pts, dur, pos)) in f.packets.iter().enumerate() {
        let p = d
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{} pkt {i}: {e}", f.name));
        assert_eq!(p.size(), size, "{} pkt {i} size", f.name);
        assert_eq!(p.pts, pts, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, pts, "{} pkt {i} dts", f.name);
        assert_eq!(p.duration, dur, "{} pkt {i} duration", f.name);
        assert_eq!(p.pos, pos, "{} pkt {i} pos", f.name);
        assert_eq!(p.flags, pkt_flag::KEY, "{} pkt {i} flags", f.name);
        assert_eq!(p.stream_index, 0, "{} pkt {i} stream", f.name);
        assert_eq!(p.time_base, ADTS_TIME_BASE, "{} pkt {i} tb", f.name);
        if f.pos_is_file_offset {
            assert_eq!(
                p.data(),
                &data[pos as usize..pos as usize + size],
                "{} pkt {i} data",
                f.name
            );
        }
        packets.push(p);
    }
    assert_eq!(
        d.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );

    let refdata = load_hex(f.ref_hex);

    // ADTS-wrapped packets, no extradata: upstream write_adts == 0, so the
    // muxer is a passthrough and the remux must be byte-identical.
    let mut out = MemoryIo::new_writable();
    let mut mux = AdtsMuxer::new();
    let mut mctx = new_mux_ctx(f, &[]);
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in &packets {
        mux.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), refdata, "{} remux", f.name);

    if f.header_roundtrip {
        // Raw AAC payloads + AudioSpecificConfig: adtsenc regenerates the
        // encoder's headers byte-identically.
        let mut out = MemoryIo::new_writable();
        let mut mux = AdtsMuxer::new();
        let mut mctx = new_mux_ctx(f, f.asc);
        mux.write_header(&mut mctx, &mut out).unwrap();
        for p in &packets {
            let payload = &p.data()[7..]; // strip the 7-byte ADTS header
            mux.write_packet(&mut mctx, &mut out, &AVPacket::new(payload))
                .unwrap();
        }
        mux.write_trailer(&mut mctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), refdata, "{} asc remux", f.name);
    }
}

#[test]
fn oracle_aac_mono44() {
    check(&FIXTURES[0]);
}

#[test]
fn oracle_aac_stereo48() {
    check(&FIXTURES[1]);
}

#[test]
fn oracle_aac_mono8k() {
    check(&FIXTURES[2]);
}

#[test]
fn oracle_aac_mono16k() {
    check(&FIXTURES[3]);
}

#[test]
fn oracle_aac_crc_header() {
    check(&FIXTURES[4]);
}

#[test]
fn oracle_aac_id3_start() {
    check(&FIXTURES[5]);
}

#[test]
fn oracle_aac_id3_mid() {
    check(&FIXTURES[6]);
}

/// Truncated mid-frame: the last partial frame is still delivered with the
/// timestamp/duration of its header (ffprobe on `head -c 4000 mono44.aac`).
#[test]
fn oracle_aac_truncated_mid_frame() {
    let f = &FIXTURES[0];
    let data = load_hex(f.hex);
    let cut = 4000;
    let mut d = AacDemuxer::new();
    let mut ctx = AVFormatContext::new("trunc.aac");
    let mut io = MemoryIo::from_slice(&data[..cut]);
    d.read_header(&mut ctx, &mut io).unwrap();
    let full = 22; // frames entirely below 4000 bytes (frame 22 starts at 3910)
    for (i, &(size, pts, dur, pos)) in f.packets[..full].iter().enumerate() {
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(
            (p.size(), p.pts, p.duration, p.pos),
            (size, pts, dur, pos),
            "pkt {i}"
        );
        assert_eq!(p.flags, pkt_flag::KEY);
    }
    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    let (_, pts, dur, pos) = f.packets[full];
    assert_eq!(p.size(), cut - pos as usize);
    assert_eq!(p.pts, pts);
    assert_eq!(p.duration, dur);
    assert_eq!(p.pos, pos);
    assert_eq!(p.flags, pkt_flag::KEY);
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

/// Leading junk: the resync in read_header positions the parser, so packet
/// pos is shifted by the junk length and timestamps are unchanged.
#[test]
fn oracle_aac_junk_prefix() {
    let f = &FIXTURES[0];
    let data = load_hex(f.hex);
    let junk = [0x4Au8, 0x55, 0x4E, 0x4B, 0x4A, 0x55, 0x4E, 0x4B];
    let mut buf = junk.to_vec();
    buf.extend_from_slice(&data);
    let mut d = AacDemuxer::new();
    let mut ctx = AVFormatContext::new("junk.aac");
    let mut io = MemoryIo::from_slice(&buf);
    d.read_header(&mut ctx, &mut io).unwrap();
    for (i, &(size, pts, dur, pos)) in f.packets.iter().enumerate() {
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.size(), size, "pkt {i}");
        assert_eq!(p.pts, pts, "pkt {i}");
        assert_eq!(p.duration, dur, "pkt {i}");
        assert_eq!(p.pos, pos + junk.len() as i64, "pkt {i}");
    }
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

/// A stream with a single frame: the packet is only emitted at parser flush,
/// so upstream reports no pts/duration (no earlier packet established
/// cur_dts or the frame duration). Matched here.
#[test]
fn oracle_aac_single_frame_has_no_timing() {
    let f = &FIXTURES[0];
    let data = load_hex(f.hex);
    let first = f.packets[0].0;
    let mut d = AacDemuxer::new();
    let mut ctx = AVFormatContext::new("one.aac");
    let mut io = MemoryIo::from_slice(&data[..first]);
    d.read_header(&mut ctx, &mut io).unwrap();
    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.size(), first);
    assert_eq!(p.pts, AV_NOPTS_VALUE);
    assert_eq!(p.dts, AV_NOPTS_VALUE);
    assert_eq!(p.duration, 0);
    assert_eq!(p.pos, 0);
    assert_eq!(p.flags, pkt_flag::KEY);
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

/// Trailing 7-byte fragment: the parser needs 8 bytes of state to recognize a
/// frame, so it never reaches the output queue (ffprobe: 1 packet only).
#[test]
fn oracle_aac_trailing_seven_bytes_dropped() {
    let f = &FIXTURES[0];
    let data = load_hex(f.hex);
    let two = f.packets[0].0 + f.packets[1].0;
    let mut d = AacDemuxer::new();
    let mut ctx = AVFormatContext::new("t.aac");
    let mut io = MemoryIo::from_slice(&data[..two + 7]);
    d.read_header(&mut ctx, &mut io).unwrap();
    for &(size, pts, dur, pos) in &f.packets[..2] {
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.size(), size);
        assert_eq!(p.pts, pts);
        assert_eq!(p.duration, dur);
        assert_eq!(p.pos, pos);
    }
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

/// Corrupt / random / truncated input must never panic: every read either
/// yields a packet or one of the documented error codes.
#[test]
fn corrupt_never_panics() {
    for f in FIXTURES {
        let data = load_hex(f.hex);
        for cut in (0..=data.len()).step_by(37) {
            let mut d = AacDemuxer::new();
            let mut ctx = AVFormatContext::new("x.aac");
            let mut io = MemoryIo::from_slice(&data[..cut]);
            let _ = d.read_header(&mut ctx, &mut io);
            let mut guard = 0;
            while guard < data.len() + 8 {
                match d.read_packet(&mut ctx, &mut io) {
                    Ok(_) => {}
                    Err(e) => {
                        assert!(
                            e == AVERROR_EOF || e == AVERROR_INVALIDDATA || e < 0,
                            "unexpected error {e}"
                        );
                        break;
                    }
                }
                guard += 1;
            }
        }
        // Deterministic byte corruption (LCG).
        let mut seed = 0x1234_5678u32;
        for _ in 0..40 {
            let mut corrupt = data.clone();
            for _ in 0..8 {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let idx = (seed as usize) % corrupt.len();
                corrupt[idx] ^= (seed >> 16) as u8;
            }
            let mut d = AacDemuxer::new();
            let mut ctx = AVFormatContext::new("y.aac");
            let mut io = MemoryIo::from_slice(&corrupt);
            let _ = d.read_header(&mut ctx, &mut io);
            let mut guard = 0;
            while guard < corrupt.len() + 8 {
                if d.read_packet(&mut ctx, &mut io).is_err() {
                    break;
                }
                guard += 1;
            }
        }
        // Muxer with garbage extradata must error, not panic.
        for len in 0..=8 {
            let mut mux = AdtsMuxer::new();
            let mut out = MemoryIo::new_writable();
            let mut mctx = new_mux_ctx(f, &data[..len.min(data.len())]);
            if mux.write_header(&mut mctx, &mut out).is_ok() {
                let _ = mux.write_packet(&mut mctx, &mut out, &AVPacket::new(&data[..7]));
            }
        }
    }
}

/// `AV_PKT_DATA_NEW_EXTRADATA` side data on the first packet sets up the
/// header mid-stream (adtsenc.c adts_write_packet).
#[test]
fn mux_new_extradata_side_data() {
    let f = &FIXTURES[0];
    let data = load_hex(f.hex);
    let frame = &data[..f.packets[0].0];
    let mut mux = AdtsMuxer::new();
    let mut out = MemoryIo::new_writable();
    let mut mctx = new_mux_ctx(f, &[]);
    mux.write_header(&mut mctx, &mut out).unwrap();
    let mut pkt = AVPacket::new(&frame[7..]);
    pkt.side_data
        .push((AV_PKT_DATA_NEW_EXTRADATA, f.asc.to_vec()));
    mux.write_packet(&mut mctx, &mut out, &pkt).unwrap();
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), frame);
    assert_eq!(mctx.streams[0].codecpar.extradata, f.asc);
}

/// `-write_mpeg2 1`: only the ID bit of every header changes (verified with
/// `ffmpeg -i mono44.m4a -c copy -write_mpeg2 1 -f adts`).
#[test]
fn mux_write_mpeg2() {
    let f = &FIXTURES[0];
    let data = load_hex(f.hex);
    let mut expected = load_hex(f.ref_hex);
    for &(_, _, _, pos) in f.packets {
        expected[pos as usize + 1] = 0xF9;
    }
    let mut frames: Vec<AVPacket> = Vec::new();
    for &(size, _, _, pos) in f.packets {
        frames.push(AVPacket::new(&data[pos as usize + 7..pos as usize + size]));
    }
    let mut mux = AdtsMuxer::new();
    mux.set_write_mpeg2(true);
    let mut out = MemoryIo::new_writable();
    let mut mctx = new_mux_ctx(f, f.asc);
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in &frames {
        mux.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), expected);
}
