//! Oracle tests for `pcm_rechunk`, `mpeg4_unpack_bframes`, `filter_units`,
//! `eia608_to_smpte436m` and `smpte436m_to_eia608` in `rustmpeg-bsf`.
//!
//! Fixtures under `tests/fixtures/<case>/` were produced at development time
//! with the system FFmpeg 9.1 and are fully embedded here: the tests never
//! invoke ffmpeg/ffprobe.
//!
//! Fixture layout (same convention as `oracle_bsf3.rs`):
//! * `in.meta`  – first line: `codec_id=.. codec_type=.. time_base=num/den
//!   extradata=<hex>` plus optional `sample_rate=.. channels=..
//!   channel_mask=..`; then one `pkt size=.. pts=.. dts=.. duration=..
//!   flags=.. [side=type:hex]` line per input packet.
//! * `in.hex`   – concatenated input packet payloads.
//! * `out.meta` – optional first line `extradata=<hex>` (`par_out.extradata`
//!   after `init`); then one `pkt ...` line per expected output packet.
//! * `out.hex`  – concatenated expected output packet payloads.
//!
//! Packet metadata comes from the `showinfo` BSF placed after the tested
//! filter (`pts`/`dts`/`duration`/`size` are the values it logs, i.e. the
//! packet exactly as the filter produced it, before any muxer timestamp
//! fix-up); flags come from the `framecrc` muxer (`F=0x..` only when the
//! flags differ from `AV_PKT_FLAG_KEY`); payloads are the bytes written by a
//! raw muxer. `pos` is not compared: no FFmpeg CLI muxer exposes the packet
//! position, so it is not oracle-observable (the filters copy it unchanged
//! where the C code uses `av_packet_copy_props`/zero-copy paths).
//!
//! Fixture matrix:
//! * `pcm_rechunk_1024`         – s16le mono 44100, 4096-sample input packets,
//!   `n=1024` (pad): split, exact fill and padded tail.
//! * `pcm_rechunk_1024_nopad`   – same input, `pad=0`: short tail.
//! * `pcm_rechunk_5000`         – same input, `n=5000`: accumulates across
//!   input packets.
//! * `pcm_rechunk_4096`         - same input, `n=4096`: exact-size packets.
//! * `pcm_rechunk_fr30_stereo`  – s16le stereo 48000, `frame_rate=30`.
//! * `pcm_rechunk_fr2997_44100` – s16le mono 44100, `frame_rate=30000/1001`
//!   (non-integral samples per frame: `get_next_nb_samples` alternates).
//! * `pcm_rechunk_700in`        – NUT input with 700-sample packets
//!   (`n=1024`): input packets smaller than the output chunk.
//! * `mpeg4_unpack_packed`      – AVI with DivX-packed B-frames (2 VOPs per
//!   chunk), plus a DivX user-data string ending in `p`.
//! * `filter_units_annexb_remove_sei` – h264 Annex B, `remove_types=6`.
//! * `filter_units_annexb_pass_sps_pps` – h264 Annex B, `pass_types=7|8`
//!   (most packets produce no output).
//! * `filter_units_annexb_remove_range` – h264 Annex B, `remove_types=6-8`
//!   (the C list parser keeps the range end for the next iteration).
//! * `filter_units_annexb_passthrough` – no options: extradata preserved.
//! * `filter_units_annexb_discard_bidir` – `discard=bidir`: whole pictures
//!   are dropped (the C re-serialisation happens to be byte-identical).
//! * `filter_units_annexb_discard_keep_nonvcl` – `discard=bidir` with
//!   `discard_flags=keep_non_vcl` on a stream with an AUD in every packet.
//! * `filter_units_mp4_remove_sei` – h264 in MP4 (`avcC` extradata), length
//!   prefixed packets, `remove_types=6`; also checks the rewritten
//!   Annex B extradata.
//! * `eia608_to_smpte436m_basic`  – EIA-608 triples (RCWT input), default
//!   options.
//! * `eia608_to_smpte436m_opts`   – `line_number=11`, `wrapping_type=2`,
//!   `sample_coding=5`, `initial_cdp_sequence_cntr=0x1234`,
//!   `cdp_frame_rate=25/1`.
//! * `eia608_to_smpte436m_trunc`  – one 100-triple packet, truncated to the
//!   ANC payload capacity (80 triples). Note the C writes `cc_count` into a
//!   5-bit field, so the decoder side can only recover 16 of them.
//! * `smpte436m_to_eia608_basic`  – the SMPTE 436M frames produced from the
//!   `eia608_to_smpte436m_basic` input; expected triples from the chained
//!   FFmpeg run (the second filter sees exactly those bytes).
//! * `smpte436m_to_eia608_skip`   – a frame whose first ANC packet is not
//!   CTA-708 (skipped) followed by a valid one; expected output follows the
//!   C logic for the byte-identical valid entry.
//!
//! Documented limits:
//! * `pos` is never compared (no FFmpeg CLI muxer exposes the packet
//!   position); input `pos` is not stored either.
//! * `filter_units` supports H.264 only (C drives every CBS codec). When
//!   `discard != AVDISCARD_NONE` and units survive, C re-serialises the
//!   decomposed units while the port keeps the raw unit data; the fixtures
//!   above happen to be byte-identical, but that is not guaranteed for
//!   arbitrary streams.
//! * `pcm_rechunk` must be called with the same packet until it returns
//!   `Ok(None)` (C receive loop) and `drain()` models the EOF flush; only
//!   `pcm_s16le` is exercised.
// * The SMPTE 436M filters cannot be fed through any FFmpeg CLI container
//!   (`smpte436m_to_eia608` input is the first filter's output in the chained
//!   oracle run); the RCWT muxer only stores triples with `cc_valid` or
//!   type 3, which all fixture triples satisfy.
//! * Uncovered h264 corner cases: the `0x000001E0` trailing-zero hack and
//!   `avcC` streams whose `nal_length_size` is not 4.

use rustmpeg_bsf::{
    Eia608ToSmpte436mBsf, FilterUnitsBsf, Mpeg4UnpackBFramesBsf, PcmRechunkBsf,
    Smpte436mToEia608Bsf,
};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{AVPacket, AVRational, error::AV_NOPTS_VALUE};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

fn read(name: &str, file: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}/{name}/{file}"))
        .unwrap_or_else(|e| panic!("missing fixture {name}/{file}: {e}"))
}

fn read_str(name: &str, file: &str) -> String {
    String::from_utf8(read(name, file)).expect("utf8 fixture")
}

fn read_hex(name: &str, file: &str) -> Vec<u8> {
    let text: String = read_str(name, file)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    hex_to_bytes(&text)
}

fn hex_to_bytes(text: &str) -> Vec<u8> {
    assert!(text.len() % 2 == 0, "odd hex length");
    (0..text.len() / 2)
        .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
struct PktMeta {
    size: usize,
    pts: i64,
    dts: i64,
    duration: i64,
    flags: i32,
    side: Vec<(i32, Vec<u8>)>,
}

fn parse_pkt_line(line: &str) -> PktMeta {
    let mut m = PktMeta {
        size: 0,
        pts: AV_NOPTS_VALUE,
        dts: AV_NOPTS_VALUE,
        duration: 0,
        flags: 0,
        side: Vec::new(),
    };
    for tok in line.trim().strip_prefix("pkt ").unwrap_or(line).split(' ') {
        if tok.is_empty() {
            continue;
        }
        let (k, v) = tok.split_once('=').expect("key=value");
        match k {
            "size" => m.size = v.parse().unwrap(),
            "pts" => m.pts = v.parse().unwrap(),
            "dts" => m.dts = v.parse().unwrap(),
            "duration" => m.duration = v.parse().unwrap(),
            "flags" => m.flags = v.parse().unwrap(),
            "side" => {
                let (t, hex) = v.split_once(':').expect("side=type:hex");
                m.side.push((t.parse().unwrap(), hex_to_bytes(hex)));
            }
            other => panic!("unknown meta key {other}"),
        }
    }
    m
}

struct Fixture {
    codec_id: i32,
    codec_type: i32,
    time_base: AVRational,
    extradata: Vec<u8>,
    sample_rate: i32,
    channels: i32,
    channel_mask: u64,
    in_meta: Vec<PktMeta>,
    in_data: Vec<u8>,
    out_extradata: Option<Vec<u8>>,
    out_meta: Vec<PktMeta>,
    out_data: Vec<u8>,
}

fn load(name: &str) -> Fixture {
    let in_meta_text = read_str(name, "in.meta");
    let mut lines = in_meta_text.lines();
    let head = lines.next().unwrap();
    let mut f = Fixture {
        codec_id: 0,
        codec_type: 0,
        time_base: AVRational::new(0, 1),
        extradata: Vec::new(),
        sample_rate: 0,
        channels: 0,
        channel_mask: 0,
        in_meta: lines
            .filter(|l| !l.trim().is_empty())
            .map(parse_pkt_line)
            .collect(),
        in_data: read_hex(name, "in.hex"),
        out_extradata: None,
        out_meta: Vec::new(),
        out_data: read_hex(name, "out.hex"),
    };
    for tok in head.split(' ') {
        let (k, v) = tok.split_once('=').unwrap();
        match k {
            "codec_id" => f.codec_id = v.parse().unwrap(),
            "codec_type" => f.codec_type = v.parse().unwrap(),
            "time_base" => {
                let (n, d) = v.split_once('/').unwrap();
                f.time_base = AVRational::new(n.parse().unwrap(), d.parse().unwrap());
            }
            "extradata" => f.extradata = hex_to_bytes(v),
            "sample_rate" => f.sample_rate = v.parse().unwrap(),
            "channels" => f.channels = v.parse().unwrap(),
            "channel_mask" => f.channel_mask = v.parse().unwrap(),
            other => panic!("unknown header key {other}"),
        }
    }
    for line in read_str(name, "out.meta").lines() {
        if line.trim().is_empty() {
            continue;
        }
        if let Some(hex) = line.trim().strip_prefix("extradata=") {
            f.out_extradata = Some(hex_to_bytes(hex));
        } else {
            f.out_meta.push(parse_pkt_line(line));
        }
    }
    f
}

fn codec_par(f: &Fixture) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(f.codec_type, f.codec_id);
    par.extradata = f.extradata.clone();
    par.sample_rate = f.sample_rate;
    par.ch_layout = ChannelLayout {
        mask: f.channel_mask,
        nb_channels: f.channels,
    };
    par
}

/// Rebuilds the input packets from `in.meta` + `in.hex`.
fn in_packets(f: &Fixture) -> Vec<AVPacket> {
    let mut out = Vec::new();
    let mut off = 0;
    for m in &f.in_meta {
        let mut p = AVPacket::new(&f.in_data[off..off + m.size]);
        off += m.size;
        p.pts = m.pts;
        p.dts = m.dts;
        p.duration = m.duration;
        p.flags = m.flags;
        p.time_base = f.time_base;
        p.side_data = m.side.clone();
        out.push(p);
    }
    assert_eq!(off, f.in_data.len(), "in.hex fully consumed");
    out
}

/// Byte-exact comparison of payloads, sizes, timing, flags and side data.
fn assert_output(f: &Fixture, out: &[AVPacket]) {
    assert_eq!(out.len(), f.out_meta.len(), "packet count");
    let mut off = 0;
    for (i, (pkt, m)) in out.iter().zip(f.out_meta.iter()).enumerate() {
        let expected = &f.out_data[off..off + m.size];
        off += m.size;
        assert_eq!(pkt.data(), expected, "packet {i} payload");
        assert_eq!(pkt.size(), m.size, "packet {i} size");
        assert_eq!(pkt.pts, m.pts, "packet {i} pts");
        assert_eq!(pkt.dts, m.dts, "packet {i} dts");
        assert_eq!(pkt.duration, m.duration, "packet {i} duration");
        assert_eq!(pkt.flags, m.flags, "packet {i} flags");
        assert_eq!(pkt.side_data, m.side, "packet {i} side data");
        assert_eq!(pkt.time_base, f.time_base, "packet {i} time base");
    }
    assert_eq!(off, f.out_data.len(), "expected data fully consumed");
}

// ------------------------------------------------------------- pcm_rechunk

fn pcm_case(name: &str, mut bsf: PcmRechunkBsf) {
    let f = load(name);
    bsf.init(&codec_par(&f)).expect("init");
    assert_eq!(bsf.time_base_out(), f.time_base, "{name} time_base_out");
    let mut out = Vec::new();
    for pkt in in_packets(&f) {
        // One input packet can yield several output packets; the port
        // returns Ok(None) (C EAGAIN) at the end of each burst.
        loop {
            match bsf.filter(&pkt) {
                Ok(Some(o)) => out.push(o),
                Ok(None) => break,
                Err(e) => panic!("{name}: filter error {e}"),
            }
        }
    }
    while let Some(o) = bsf.drain().expect("drain") {
        out.push(o);
    }
    assert!(bsf.drain().expect("drained").is_none());
    assert_output(&f, &out);
}

#[test]
fn pcm_rechunk_oracle() {
    pcm_case(
        "pcm_rechunk_1024",
        PcmRechunkBsf::new().nb_out_samples(1024),
    );
    pcm_case(
        "pcm_rechunk_1024_nopad",
        PcmRechunkBsf::new().nb_out_samples(1024).pad(false),
    );
    pcm_case("pcm_rechunk_5000", PcmRechunkBsf::new().nb_out_samples(5000));
    pcm_case("pcm_rechunk_4096", PcmRechunkBsf::new().nb_out_samples(4096));
    pcm_case(
        "pcm_rechunk_fr30_stereo",
        PcmRechunkBsf::new().frame_rate(AVRational::new(30, 1)),
    );
    // 44100/29.97 is not integral: get_next_nb_samples alternates 1471/1472.
    pcm_case(
        "pcm_rechunk_fr2997_44100",
        PcmRechunkBsf::new().frame_rate(AVRational::new(30000, 1001)),
    );
    pcm_case("pcm_rechunk_700in", PcmRechunkBsf::new().nb_out_samples(1024));
    // non-zero silence byte (mu-law 0xff) for the padded tail
    pcm_case("pcm_rechunk_mulaw", PcmRechunkBsf::new().nb_out_samples(1024));
}

#[test]
fn pcm_rechunk_init_errors() {
    let f = load("pcm_rechunk_1024");
    let mut par = codec_par(&f);
    par.ch_layout.nb_channels = 0;
    assert_eq!(PcmRechunkBsf::new().init(&par).unwrap_err(), -22);
    let mut par = codec_par(&f);
    par.sample_rate = 0;
    assert_eq!(PcmRechunkBsf::new().init(&par).unwrap_err(), -22);
    // unsupported codec
    let mut par = codec_par(&f);
    par.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;
    assert_eq!(PcmRechunkBsf::new().init(&par).unwrap_err(), -22);
    // nb_out_samples <= 0
    let mut par = codec_par(&f);
    par.ch_layout.nb_channels = 1;
    assert_eq!(
        PcmRechunkBsf::new().nb_out_samples(0).init(&par).unwrap_err(),
        -22
    );
    // min_samples is an int64 in C: 44100 * 100000 samples/frame overflows
    // INT_MAX / sample_size - 1 and must be rejected (not truncated to i32).
    // ffmpeg -bsf:a pcm_rechunk=frame_rate=1/100000 fails with EINVAL too.
    assert_eq!(
        PcmRechunkBsf::new()
            .frame_rate(AVRational::new(1, 100000))
            .init(&par)
            .unwrap_err(),
        -22
    );
}

// --------------------------------------------------- mpeg4_unpack_bframes

#[test]
fn mpeg4_unpack_bframes_oracle() {
    let f = load("mpeg4_unpack_packed");
    let mut bsf = Mpeg4UnpackBFramesBsf::new();
    bsf.init(&codec_par(&f)).expect("init");
    assert_eq!(bsf.extradata_out(), f.extradata.as_slice());
    let mut out = Vec::new();
    for pkt in in_packets(&f) {
        let o = bsf
            .filter(&pkt)
            .expect("filter")
            .expect("mpeg4_unpack_bframes is 1:1");
        out.push(o);
    }
    assert_output(&f, &out);
}

#[test]
fn mpeg4_unpack_bframes_init_strips_packed_marker_from_extradata() {
    // DivX user data with a trailing 'p' (packed marker) inside extradata:
    // init zeroes the 'p' (C: ctx->par_out->extradata[pos_p_ext] = '\0').
    let mut par = AVCodecParameters::new(0, rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4);
    par.extradata = b"\x00\x00\x01\xb2DivX999b120p\x00\x00\x00\x01\xb6\x10".to_vec();
    let mut bsf = Mpeg4UnpackBFramesBsf::new();
    bsf.init(&par).expect("init");
    let mut expected = par.extradata.clone();
    let p = expected.iter().position(|&b| b == b'p').unwrap();
    expected[p] = 0;
    assert_eq!(bsf.extradata_out(), expected.as_slice());

    // wrong codec is rejected
    let par = AVCodecParameters::new(0, rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264);
    assert_eq!(Mpeg4UnpackBFramesBsf::new().init(&par).unwrap_err(), -22);
}

#[test]
fn mpeg4_unpack_bframes_flush_discards_stored_vop() {
    let par = AVCodecParameters::new(0, rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4);
    let mut bsf = Mpeg4UnpackBFramesBsf::new();
    bsf.init(&par).unwrap();
    // two VOPs in one packet: only the first is output, the second is stored
    let mut packed = vec![0u8; 8];
    packed.extend_from_slice(&[0, 0, 1, 0xB6, 0x10]);
    packed.extend_from_slice(&[0, 0, 1, 0xB6, 0x20]);
    let out = bsf.filter(&AVPacket::new(&packed)).unwrap().unwrap();
    assert_eq!(out.data(), &packed[..13]);

    // without flush the stored VOP would replace the next single-VOP packet
    let mut bsf2 = Mpeg4UnpackBFramesBsf::new();
    bsf2.init(&par).unwrap();
    bsf2.filter(&AVPacket::new(&packed)).unwrap();
    let single = [0u8, 0, 1, 0xB6, 0x30, 1, 2, 3];
    let out = bsf2.filter(&AVPacket::new(&single)).unwrap().unwrap();
    assert_eq!(out.data(), &packed[13..]);

    // flush drops it: the packet is passed through unchanged
    bsf.flush();
    let out = bsf.filter(&AVPacket::new(&single)).unwrap().unwrap();
    assert_eq!(out.data(), &single);
}

// ------------------------------------------------------------ filter_units

fn filter_units_case(name: &str, mut bsf: FilterUnitsBsf) {
    let f = load(name);
    bsf.init(&codec_par(&f)).expect("init");
    let expected_extra = f.out_extradata.as_deref().unwrap_or(&[]);
    assert_eq!(bsf.extradata_out(), expected_extra, "{name} extradata_out");
    let mut out = Vec::new();
    for pkt in in_packets(&f) {
        match bsf.filter(&pkt) {
            Ok(Some(o)) => out.push(o),
            // AVERROR(EAGAIN): the packet was filtered away entirely.
            Ok(None) => {}
            Err(e) => panic!("{name}: filter error {e}"),
        }
    }
    assert_output(&f, &out);
}

#[test]
fn filter_units_oracle() {
    filter_units_case(
        "filter_units_annexb_remove_sei",
        FilterUnitsBsf::new().remove_types("6"),
    );
    filter_units_case(
        "filter_units_annexb_pass_sps_pps",
        FilterUnitsBsf::new().pass_types("7|8"),
    );
    filter_units_case(
        "filter_units_annexb_remove_range",
        FilterUnitsBsf::new().remove_types("6-8"),
    );
    filter_units_case("filter_units_annexb_passthrough", FilterUnitsBsf::new());
    // discard: whole pictures are dropped; the surviving units re-serialise
    // byte-identically in C for this stream (verified by the oracle sizes).
    filter_units_case(
        "filter_units_annexb_discard_bidir",
        FilterUnitsBsf::new().discard(rustmpeg_bsf::filter_units::avdiscard::BIDIR),
    );
    // keep_non_vcl: only the discarded VCL units are removed, so every packet
    // survives (the input has an AUD in each access unit).
    filter_units_case(
        "filter_units_annexb_discard_keep_nonvcl",
        FilterUnitsBsf::new()
            .discard(rustmpeg_bsf::filter_units::avdiscard::BIDIR)
            .discard_flags(rustmpeg_bsf::filter_units::discard_flag::KEEP_NON_VCL),
    );
    filter_units_case(
        "filter_units_mp4_remove_sei",
        FilterUnitsBsf::new().remove_types("6"),
    );
}

#[test]
fn filter_units_option_errors() {
    let f = load("filter_units_annexb_remove_sei");
    let par = codec_par(&f);
    // exactly one of pass_types/remove_types
    let mut bsf = FilterUnitsBsf::new().pass_types("6").remove_types("6");
    assert_eq!(bsf.init(&par).unwrap_err(), -22);
    // invalid type list
    let mut bsf = FilterUnitsBsf::new().remove_types("x");
    assert_eq!(bsf.init(&par).unwrap_err(), -22);
    // unsupported codec
    let mut par2 = par.clone();
    par2.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG2VIDEO;
    let mut bsf = FilterUnitsBsf::new().remove_types("6");
    assert_eq!(bsf.init(&par2).unwrap_err(), -22);
}

// ------------------------------------------------ eia608 / SMPTE 436M

fn eia608_case(name: &str, mut bsf: Eia608ToSmpte436mBsf) {
    let f = load(name);
    bsf.init(&codec_par(&f)).expect("init");
    assert_eq!(
        bsf.output_codec_id(),
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_SMPTE_436M_ANC
    );
    assert_eq!(
        bsf.output_codec_type(),
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_DATA
    );
    let mut out = Vec::new();
    for pkt in in_packets(&f) {
        out.push(
            bsf.filter(&pkt)
                .expect("filter")
                .expect("eia608_to_smpte436m is 1:1"),
        );
    }
    assert_output(&f, &out);
}

fn smpte436m_case(name: &str) {
    let f = load(name);
    let mut bsf = Smpte436mToEia608Bsf::new();
    bsf.init(&codec_par(&f)).expect("init");
    assert_eq!(
        bsf.output_codec_id(),
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_EIA_608
    );
    assert_eq!(
        bsf.output_codec_type(),
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_SUBTITLE
    );
    let mut out = Vec::new();
    for pkt in in_packets(&f) {
        match bsf.filter(&pkt) {
            Ok(Some(o)) => out.push(o),
            // AVERROR(EAGAIN): the frame carried no CTA-708 ANC packet.
            Ok(None) => {}
            Err(e) => panic!("{name}: filter error {e}"),
        }
    }
    assert_output(&f, &out);
}

#[test]
fn eia608_to_smpte436m_oracle() {
    eia608_case("eia608_to_smpte436m_basic", Eia608ToSmpte436mBsf::new());
    eia608_case(
        "eia608_to_smpte436m_opts",
        Eia608ToSmpte436mBsf::new()
            .line_number(11)
            .wrapping_type(2)
            .sample_coding(5)
            .initial_cdp_sequence_cntr(0x1234)
            .cdp_frame_rate(AVRational::new(25, 1)),
    );
    eia608_case("eia608_to_smpte436m_trunc", Eia608ToSmpte436mBsf::new());
}

#[test]
fn smpte436m_to_eia608_oracle() {
    // The second filter sees exactly the first filter's output bytes, so the
    // expected triples come from the chained FFmpeg run.
    smpte436m_case("smpte436m_to_eia608_basic");
    // Frame with a non-708 ANC packet first (skipped) followed by a valid one;
    // the expected packet is the C logic's result for the identical entry.
    smpte436m_case("smpte436m_to_eia608_skip");
}

#[test]
fn eia608_smpte436m_roundtrip() {
    // smpte436m_to_eia608(eia608_to_smpte436m(x)) restores every triple with
    // the reserved bits of the first byte filled with ones (C writes
    // `in->data[start] | 0xF8` and the extractor copies the bytes verbatim).
    let f = load("eia608_to_smpte436m_basic");
    let mut enc = Eia608ToSmpte436mBsf::new();
    enc.init(&codec_par(&f)).unwrap();
    let mut dec_par = codec_par(&f);
    dec_par.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_SMPTE_436M_ANC;
    dec_par.codec_type = rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_DATA;
    let mut dec = Smpte436mToEia608Bsf::new();
    dec.init(&dec_par).unwrap();
    let mut round = Vec::new();
    for pkt in in_packets(&f) {
        let mid = enc.filter(&pkt).unwrap().unwrap();
        let back = dec.filter(&mid).unwrap().unwrap();
        round.extend_from_slice(back.data());
    }
    let mut expected = Vec::new();
    for chunk in f.in_data.chunks(3) {
        expected.push(chunk[0] | 0xF8);
        expected.extend_from_slice(&chunk[1..]);
    }
    assert_eq!(round, expected);
}

#[test]
fn eia608_smpte436m_init_errors() {
    use rustmpeg_util::error::AVERROR_INVALIDDATA;
    let f = load("eia608_to_smpte436m_basic");
    let par = codec_par(&f);
    // unsupported cdp_frame_rate (ffmpeg: "cdp_frame_rate not supported: 1/1")
    assert_eq!(
        Eia608ToSmpte436mBsf::new()
            .cdp_frame_rate(AVRational::new(1, 1))
            .init(&par)
            .unwrap_err(),
        -22
    );
    // 1-bit sample coding is not allowed for ANC packets
    // (av_smpte_291m_anc_8bit_get_sample_count -> AVERROR_INVALIDDATA)
    assert_eq!(
        Eia608ToSmpte436mBsf::new()
            .sample_coding(1)
            .init(&par)
            .unwrap_err(),
        AVERROR_INVALIDDATA
    );
    // wrong codec (av_bsf_init checks codec_ids)
    let mut par2 = par.clone();
    par2.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;
    assert_eq!(Eia608ToSmpte436mBsf::new().init(&par2).unwrap_err(), -22);
    // smpte436m_to_eia608 only accepts SMPTE 436M ANC input
    let mut bsf = Smpte436mToEia608Bsf::new();
    assert_eq!(bsf.init(&par).unwrap_err(), -22);
}
