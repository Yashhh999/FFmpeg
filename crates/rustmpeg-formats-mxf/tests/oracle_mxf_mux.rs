//! Oracle tests for the MXF muxer against FFmpeg 9.1 (system ffmpeg on PATH
//! at fixture-generation time).
//!
//! Fixture matrix (all inputs produced by FFmpeg 9.1; references are
//! `ffmpeg -i <input> -c copy -fflags +bitexact [-options] -f <muxer>`):
//!
//! | fixture                  | generation                                              | covers |
//! |--------------------------|---------------------------------------------------------|--------|
//! | `v.mxf`                  | `testsrc2=64x48@25`, 0.2 s, mpeg2video                  | OP1a video, MPEG-2 descriptor |
//! | `av.mxf`                 | `testsrc2` + `sine`, mpeg2video + pcm_s16le             | OP1a A/V interleaving, AES3 descriptor |
//! | `dv.mxf`                 | `testsrc2=720x576@25`, dvvideo                           | DV essence, interlaced descriptor |
//! | `opatom.mxf` / `a.mxf`   | `sine`, pcm_s16le, `-f mxf_opatom`                       | OPAtom, clip wrap, BER9 length |
//! | `j2k.mxf`                | FATE `mxf/j2k.mxf`                                       | JPEG 2000 sub descriptor |
//! | `long.mxf`               | like `v.mxf`, 12 s (300 edit units)                      | body partitions, multi-segment index |
//! | `ffv1.mxf`               | `testsrc2`, ffv1                                        | FFV1 range-coded version parse |
//! | `prores.mxf`             | `testsrc2`, prores_ks                                   | ProRes codec UL selection |
//!
//! Notes on non-determinism: `-fflags +bitexact` zeroes the UMID/instance
//! number and the Lavf version strings in every reference, and the CLI drops
//! `creation_time`/`company_name`/`product_name`/`product_version` when
//! copying global metadata, so the references are fully deterministic
//! (verified by remuxing twice). Without `+bitexact` the package UMID and
//! the header timestamp vary per run.
//!
//! Harness fixups: avformat_find_stream_info (parsers) fills fields the
//! demuxer leaves unset; the test supplies exactly those (`avg_frame_rate`,
//! `sample_aspect_ratio`, `chroma_location`, `block_align`, pixel format and
//! ProRes profile), like the ASF oracle test does. The `pcm_rechunk` /
//! `eia608` / `h264_mp4toannexb` bitstream filters are not part of the muxer
//! API, so callers hand over already-filtered packets; the MXF demuxer's
//! edit-unit PCM packets need no rechunking.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_MP3, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_PCM_S16LE, AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::color;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat, flags};
use rustmpeg_formats_mxf::MxfDemuxer;
use rustmpeg_formats_mxf::mxfenc::{MxfMuxer, MxfVariant};
use rustmpeg_util::opt::{AVDictionary, av_dict_set};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, av_md5_digest};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

macro_rules! fixture_bytes {
    ($($name:ident => $file:literal),* $(,)?) => {
        $(const $name: &[u8] = include_bytes!(concat!("mux/", $file));)*
    };
}

fixture_bytes! {
    V => "v.mxf",
    REF_V => "ref_v.mxf",
    AV => "av.mxf",
    REF_AV => "ref_av.mxf",
    DV => "dv.mxf",
    REF_DV => "ref_dv.mxf",
    OPATOM => "opatom.mxf",
    REF_OPATOM => "ref_opatom.mxf",
    A => "a.mxf",
    REF_A => "ref_a.mxf",
    J2K => "j2k.mxf",
    REF_J2K => "ref_j2k.mxf",
    LONG => "long.mxf",
    REF_LONG => "ref_long.mxf",
    FFV1 => "ffv1.mxf",
    REF_FFV1 => "ref_ffv1.mxf",
    PRORES => "prores.mxf",
    REF_PRORES => "ref_prores.mxf",
    REF_V_COMMENTS => "ref_v_comments.mxf",
    REF_V_SIGNAL => "ref_v_signal.mxf",
    REF_V_REEL => "ref_v_reel.mxf",
    REF_V_TC => "ref_v_tc.mxf",
    REF_OPATOM_EDIT24 => "ref_opatom_edit24.mxf",
    DNXHD1 => "dnxhd1.mxf",
    REF_DNXHD1 => "ref_dnxhd1.mxf",
    AV24 => "av24.mxf",
    REF_AV24 => "ref_av24.mxf",
}

/// One oracle case: input, reference remux and muxer configuration.
struct Case {
    name: &'static str,
    input: &'static [u8],
    reference: &'static [u8],
    opatom: bool,
    /// Extra metadata set on the muxer after the CLI's global-metadata copy
    /// (which drops creation_time/company_name/product_name/product_version).
    extra_metadata: &'static [(&'static str, &'static str)],
    /// `signal_standard` muxer option (-1 = default).
    signal_standard: i32,
    /// `mxf_audio_edit_rate` muxer option.
    audio_edit_rate: AVRational,
    /// find_stream_info fixups: pixel format / profile / chroma location.
    format: Option<i32>,
    profile: Option<i32>,
    chroma_location: Option<i32>,
    color_space: Option<i32>,
}

const fn case(name: &'static str, input: &'static [u8], reference: &'static [u8]) -> Case {
    Case {
        name,
        input,
        reference,
        opatom: false,
        extra_metadata: &[],
        signal_standard: -1,
        audio_edit_rate: AVRational { num: 25, den: 1 },
        format: None,
        profile: None,
        chroma_location: None,
        color_space: None,
    }
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            chroma_location: Some(color::CHROMA_LOC_LEFT),
            ..case("v", V, REF_V)
        },
        Case {
            chroma_location: Some(color::CHROMA_LOC_LEFT),
            ..case("av", AV, REF_AV)
        },
        Case {
            chroma_location: Some(color::CHROMA_LOC_TOPLEFT),
            ..case("dv", DV, REF_DV)
        },
        Case {
            opatom: true,
            ..case("opatom", OPATOM, REF_OPATOM)
        },
        Case {
            opatom: true,
            ..case("a", A, REF_A)
        },
        Case {
            ..case("j2k", J2K, REF_J2K)
        },
        Case {
            chroma_location: Some(color::CHROMA_LOC_LEFT),
            ..case("long", LONG, REF_LONG)
        },
        Case {
            ..case("ffv1", FFV1, REF_FFV1)
        },
        Case {
            format: Some(rustmpeg_util::AV_PIX_FMT_YUV422P10LE),
            profile: Some(3), // HQ
            ..case("prores", PRORES, REF_PRORES)
        },
        Case {
            extra_metadata: &[("comment_test", "hello")],
            chroma_location: Some(color::CHROMA_LOC_LEFT),
            ..case("v_comments", V, REF_V_COMMENTS)
        },
        Case {
            signal_standard: 1, // bt601
            chroma_location: Some(color::CHROMA_LOC_LEFT),
            ..case("v_signal", V, REF_V_SIGNAL)
        },
        Case {
            extra_metadata: &[
                ("material_package_name", "MAT"),
                ("file_package_name", "FILE"),
                ("reel_name", "REEL"),
            ],
            chroma_location: Some(color::CHROMA_LOC_LEFT),
            ..case("v_reel", V, REF_V_REEL)
        },
        Case {
            extra_metadata: &[("timecode", "01:00:00:00")],
            chroma_location: Some(color::CHROMA_LOC_LEFT),
            ..case("v_tc", V, REF_V_TC)
        },
        Case {
            format: Some(rustmpeg_util::AV_PIX_FMT_YUV422P),
            color_space: Some(color::SPC_BT709),
            ..case("dnxhd1", DNXHD1, REF_DNXHD1)
        },
        Case {
            chroma_location: Some(color::CHROMA_LOC_LEFT),
            ..case("av24", AV24, REF_AV24)
        },
        Case {
            extra_metadata: &[("timecode", "01:00:00:00")],
            chroma_location: Some(color::CHROMA_LOC_LEFT),
            ..case("v_tc", V, REF_V_TC)
        },
        Case {
            format: Some(rustmpeg_util::AV_PIX_FMT_YUV422P),
            color_space: Some(color::SPC_BT709),
            ..case("dnxhd1", DNXHD1, REF_DNXHD1)
        },
        Case {
            chroma_location: Some(color::CHROMA_LOC_LEFT),
            ..case("av24", AV24, REF_AV24)
        },
    ]
}

/// `mxf_audio_edit_rate` (OPAtom option): the edit rate feeds the timecode
/// track's EditRate local tag. Upstream additionally runs the `pcm_rechunk`
/// bitstream filter, which pads the last edit unit (5 x 2000 samples at
/// 24 fps vs. our unchanged 5 x 1920); that bsf is not part of this port, so
/// the output is not byte-identical to the reference and the essence length
/// difference is asserted explicitly.
#[test]
fn audio_edit_rate_option() {
    let edit24 = Case {
        opatom: true,
        audio_edit_rate: AVRational { num: 24, den: 1 },
        ..case("opatom_edit24", OPATOM, REF_OPATOM_EDIT24)
    };
    let got = remux(&edit24);
    // The timecode track's EditRate is 24/1 (local tag 0x4B01, size 8).
    let needle = [
        0x4b, 0x01, 0x00, 0x08, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x01,
    ];
    assert!(
        got.windows(needle.len()).any(|w| w == needle),
        "24/1 edit rate missing"
    );
    let default = remux(&Case {
        opatom: true,
        ..case("opatom_default", OPATOM, REF_OPATOM)
    });
    assert_ne!(got, default);

    let (_ctx, _d, ref_pkts) = demux_all(edit24.reference);
    let ref_samples: usize = ref_pkts.iter().map(|p| p.size()).sum::<usize>() / 2;
    assert_eq!(ref_samples, 10_000, "pcm_rechunk pads the reference");
    let (_ctx, _d, got_pkts) = demux_all(&got);
    let got_samples: usize = got_pkts.iter().map(|p| p.size()).sum::<usize>() / 2;
    assert_eq!(got_samples, 9_600);
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

fn demux_header(data: &[u8]) -> (AVFormatContext, MxfDemuxer, MemoryIo) {
    let mut d = MxfDemuxer::new();
    let mut ctx = AVFormatContext::new("in.mxf");
    let mut io = MemoryIo::from_slice(data);
    d.read_header(&mut ctx, &mut io).expect("read_header");
    (ctx, d, io)
}

fn demux_all(data: &[u8]) -> (AVFormatContext, MxfDemuxer, Vec<AVPacket>) {
    let (mut ctx, mut d, mut io) = demux_header(data);
    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "unexpected demux error");
                break;
            }
        }
    }
    (ctx, d, pkts)
}

/// The CLI's metadata copy plus the documented find_stream_info fixups.
fn prepare(case: &Case, ctx: &mut AVFormatContext, d: &MxfDemuxer) -> Option<AVDictionary> {
    for st in &mut ctx.streams {
        match st.codecpar.codec_type {
            AVMEDIA_TYPE_VIDEO => {
                st.avg_frame_rate = AVRational::new(25, 1);
                st.r_frame_rate = AVRational::new(25, 1);
                st.codecpar.sample_aspect_ratio = AVRational::new(1, 1);
                if let Some(fmt) = case.format {
                    st.codecpar.format = fmt;
                }
                if let Some(profile) = case.profile {
                    st.codecpar.profile = profile;
                }
                if let Some(loc) = case.chroma_location {
                    st.codecpar.chroma_location = loc;
                }
                if let Some(cs) = case.color_space {
                    st.codecpar.color_space = cs;
                }
            }
            AVMEDIA_TYPE_AUDIO => {
                if st.codecpar.block_align == 0 {
                    let bits = if st.codecpar.codec_id
                        == rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_S24LE
                    {
                        24
                    } else {
                        16
                    };
                    st.codecpar.block_align = st.codecpar.ch_layout.nb_channels * bits / 8;
                }
            }
            _ => {}
        }
    }
    let mut meta: Option<AVDictionary> = None;
    for (k, v) in &d.metadata {
        av_dict_set(&mut meta, Some(k), Some(v), 0);
    }
    // fftools/ffmpeg_mux_init.c drops these when copying global metadata.
    for key in [
        "creation_time",
        "company_name",
        "product_name",
        "product_version",
    ] {
        av_dict_set(&mut meta, Some(key), None, 0);
    }
    for (k, v) in case.extra_metadata {
        av_dict_set(&mut meta, Some(k), Some(v), 0);
    }
    meta
}

/// Demux → mux (with the CLI's metadata handling) → trailer → patch.
fn remux(case: &Case) -> Vec<u8> {
    let (mut ctx, d, pkts) = demux_all(case.input);
    let metadata = prepare(case, &mut ctx, &d);
    let mut mux = if case.opatom {
        MxfMuxer::new_opatom()
    } else {
        MxfMuxer::new()
    };
    mux.metadata = metadata;
    mux.options.signal_standard = case.signal_standard;
    mux.options.mxf_audio_edit_rate = case.audio_edit_rate;
    ctx.flags |= flags::BITEXACT;

    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).expect("write_header");
    for p in &pkts {
        mux.write_packet(&mut ctx, &mut out, p)
            .expect("write_packet");
    }
    mux.write_trailer(&mut ctx, &mut out)
        .expect("write_trailer");
    let mut bytes = out.into_bytes();
    mux.patch_header(&mut ctx, &mut bytes)
        .expect("patch_header");
    bytes
}

fn diff_report(name: &str, got: &[u8], want: &[u8]) -> String {
    let first = got
        .iter()
        .zip(want)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| got.len().min(want.len()));
    format!(
        "{name}: got {} bytes, want {} bytes, first diff at {first:#x}: got {:02x?} want {:02x?}",
        got.len(),
        want.len(),
        &got[first..(first + 16).min(got.len())],
        &want[first..(first + 16).min(want.len())]
    )
}

// ---------------------------------------------------------------------------
// Byte-identical remux
// ---------------------------------------------------------------------------

#[test]
fn remux_byte_identical() {
    let mut failures = Vec::new();
    for case in &cases() {
        let got = remux(case);
        if got != case.reference {
            failures.push(diff_report(case.name, &got, case.reference));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ---------------------------------------------------------------------------
// Header fields (demuxed back from the muxed output)
// ---------------------------------------------------------------------------

#[test]
fn header_fields() {
    for case in &cases() {
        let got = remux(case);
        let (_ctx, d, _pkts) = demux_all(&got);
        let get = |key: &str| {
            d.metadata
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
                .unwrap_or("")
        };
        let want_op = if case.opatom {
            "060e2b34.04010102.0d010201.10030000"
        } else {
            "060e2b34.04010101.0d010201.01010900"
        };
        assert_eq!(
            get("operational_pattern_ul"),
            want_op,
            "{} OP UL",
            case.name
        );
        assert_eq!(
            get("product_name"),
            if case.opatom {
                "OPAtom Muxer"
            } else {
                "OP1a Muxer"
            },
            "{} product",
            case.name
        );
        assert_eq!(
            get("application_platform"),
            "Lavf",
            "{} platform",
            case.name
        );
        assert_eq!(get("product_version"), "0.0.0", "{} version", case.name);
        assert_eq!(
            get("timecode"),
            if case.name == "v_tc" {
                "01:00:00:00"
            } else {
                "00:00:00:00"
            },
            "{} timecode",
            case.name
        );
    }
}

#[test]
fn package_names_from_metadata() {
    let case = cases().into_iter().find(|c| c.name == "v_reel").unwrap();
    let got = remux(&case);
    let (ctx, d, _) = demux_all(&got);
    assert_eq!(
        d.metadata
            .iter()
            .find(|(k, _)| k == "material_package_name")
            .map(|(_, v)| v.as_str()),
        Some("MAT")
    );
    assert_eq!(
        ctx.streams[0]
            .metadata
            .iter()
            .find(|(k, _)| k == "file_package_name")
            .map(|(_, v)| v.as_str()),
        Some("FILE")
    );
    assert_eq!(
        ctx.streams[0]
            .metadata
            .iter()
            .find(|(k, _)| k == "reel_name")
            .map(|(_, v)| v.as_str()),
        Some("REEL")
    );
}

// ---------------------------------------------------------------------------
// Packets: essence is preserved end to end
// ---------------------------------------------------------------------------

fn per_stream_md5(pkts: &[AVPacket], nb_streams: usize) -> Vec<Vec<[u8; 16]>> {
    let mut out = vec![Vec::new(); nb_streams];
    for p in pkts {
        out[p.stream_index as usize].push(av_md5_digest(p.data()));
    }
    for v in &mut out {
        v.sort_unstable();
    }
    out
}

#[test]
fn packets_roundtrip() {
    for case in &cases() {
        let (in_ctx, _, in_pkts) = demux_all(case.input);
        let got = remux(case);
        let (out_ctx, _, out_pkts) = demux_all(&got);

        assert_eq!(
            in_ctx.streams.len(),
            out_ctx.streams.len(),
            "{} streams",
            case.name
        );
        for (a, b) in in_ctx.streams.iter().zip(&out_ctx.streams) {
            assert_eq!(
                a.codecpar.codec_id, b.codecpar.codec_id,
                "{} codec",
                case.name
            );
            assert_eq!(
                a.codecpar.codec_type, b.codecpar.codec_type,
                "{} type",
                case.name
            );
        }
        let want = per_stream_md5(&in_pkts, in_ctx.streams.len());
        let have = per_stream_md5(&out_pkts, out_ctx.streams.len());
        assert_eq!(want, have, "{} packet payloads", case.name);
    }
}

// ---------------------------------------------------------------------------
// Trailer: footer partition + random index pack
// ---------------------------------------------------------------------------

fn read_be32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_be64(b: &[u8], off: usize) -> u64 {
    let mut v = 0u64;
    for i in 0..8 {
        v = (v << 8) | u64::from(b[off + i]);
    }
    v
}

#[test]
fn trailer_random_index_pack() {
    use rustmpeg_formats_mxf::mxf::FF_MXF_RANDOM_INDEX_PACK_KEY;
    use rustmpeg_formats_mxf::mxfenc::{
        BODY_PARTITION_KEY, FOOTER_PARTITION_KEY, HEADER_CLOSED_PARTITION_KEY,
    };

    for case in &cases() {
        let got = remux(case);
        let rip_len = read_be32(&got, got.len() - 4) as usize;
        let rip = got.len() - rip_len;
        assert_eq!(
            &got[rip..rip + 16],
            &FF_MXF_RANDOM_INDEX_PACK_KEY,
            "{} RIP key",
            case.name
        );
        let mut pos = rip + 16;
        // BER length: short form below 128, long form 0x83 + 3 bytes.
        let ber = got[pos];
        let length = if ber < 0x80 {
            pos += 1;
            ber as usize
        } else {
            assert_eq!(ber, 0x83, "{} RIP ber", case.name);
            let v = (usize::from(got[pos + 1]) << 16)
                | (usize::from(got[pos + 2]) << 8)
                | usize::from(got[pos + 3]);
            pos += 4;
            v
        };
        // The declared KLV length includes the trailing 4-byte RIP length field.
        assert_eq!(pos - rip + length, rip_len, "{} RIP size", case.name);

        let mut entries: Vec<(u32, u64)> = Vec::new();
        while pos < rip + rip_len - 4 {
            entries.push((read_be32(&got, pos), read_be64(&got, pos + 4)));
            pos += 12;
        }
        assert_eq!(pos, rip + rip_len - 4, "{} RIP length", case.name);
        assert!(entries.len() >= 2, "{} RIP entries", case.name);

        // Header partition offset is written as 0.
        assert_eq!(entries[0].1, 0, "{} header offset", case.name);
        assert!(entries[0].0 <= 1, "{} header sid", case.name);

        // Footer entry.
        let (sid, footer_off) = *entries.last().unwrap();
        assert_eq!(sid, 0, "{} footer sid", case.name);
        assert_eq!(
            &got[footer_off as usize..footer_off as usize + 16],
            &FOOTER_PARTITION_KEY,
            "{} footer partition",
            case.name
        );

        // Body partitions.
        for &(sid, off) in &entries[1..entries.len() - 1] {
            assert_eq!(sid, 1, "{} body sid", case.name);
            assert_eq!(
                &got[off as usize..off as usize + 16],
                &BODY_PARTITION_KEY,
                "{} body partition at {off:#x}",
                case.name
            );
        }
        assert_eq!(
            &got[0..16],
            &HEADER_CLOSED_PARTITION_KEY,
            "{} header",
            case.name
        );
    }
}

// ---------------------------------------------------------------------------
// Error paths / option validation
// ---------------------------------------------------------------------------

fn ctx_with_streams(streams: &[(i32, i32)]) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("out.mxf");
    for &(codec_type, codec_id) in streams {
        let st = ctx.new_stream();
        st.codecpar.codec_type = codec_type;
        st.codecpar.codec_id = codec_id;
        if codec_type == AVMEDIA_TYPE_VIDEO {
            st.codecpar.width = 64;
            st.codecpar.height = 48;
            st.codecpar.format = 0;
            st.avg_frame_rate = AVRational::new(25, 1);
            st.codecpar.sample_aspect_ratio = AVRational::new(1, 1);
        } else if codec_type == AVMEDIA_TYPE_AUDIO {
            st.codecpar.sample_rate = 48000;
            st.codecpar.ch_layout.nb_channels = 1;
            st.time_base = AVRational::new(1, 48000);
        }
    }
    ctx
}

#[test]
fn audio_only_op1a_rejected() {
    let mut ctx = ctx_with_streams(&[(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE)]);
    let mut mux = MxfMuxer::new();
    let mut out = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut out), Err(-1));
}

#[test]
fn opatom_single_stream_only() {
    let mut ctx = ctx_with_streams(&[
        (AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO),
        (AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE),
    ]);
    let mut mux = MxfMuxer::new_opatom();
    let mut out = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut out), Err(-1));
}

#[test]
fn video_must_be_first() {
    let mut ctx = ctx_with_streams(&[
        (AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE),
        (AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO),
    ]);
    let mut mux = MxfMuxer::new();
    let mut out = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut out), Err(-1));
}

#[test]
fn unsupported_codec_rejected() {
    let mut ctx = ctx_with_streams(&[(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MP3)]);
    let mut mux = MxfMuxer::new();
    let mut out = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut out), Err(-1));
}

#[test]
fn non_48khz_audio_rejected() {
    let mut ctx = ctx_with_streams(&[
        (AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO),
        (AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE),
    ]);
    ctx.streams[1].codecpar.sample_rate = 44100;
    let mut mux = MxfMuxer::new();
    let mut out = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut out), Err(-1));
}

#[test]
fn opatom_requires_mono_pcm() {
    let mut ctx = ctx_with_streams(&[(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE)]);
    ctx.streams[0].codecpar.ch_layout.nb_channels = 2;
    let mut mux = MxfMuxer::new_opatom();
    let mut out = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut out), Err(-22));
}

#[test]
fn trailer_without_packets_fails() {
    let mut ctx = ctx_with_streams(&[(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO)]);
    let mut mux = MxfMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    assert_eq!(
        mux.write_trailer(&mut ctx, &mut out),
        Err(rustmpeg_util::error::AVERROR_UNKNOWN)
    );
}

#[test]
fn patch_out_of_bounds_fails() {
    let mut ctx = ctx_with_streams(&[(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO)]);
    let mut mux = MxfMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    mux.patches.push(rustmpeg_formats_mxf::mxfenc::MxfPatch {
        offset: 8,
        data: vec![0; 8],
    });
    let mut buf = [0u8; 4];
    assert_eq!(mux.patch_header(&mut ctx, &mut buf), Err(-22));
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#[test]
fn klv_lengths_and_fill() {
    use rustmpeg_formats_mxf::mxfenc::{KAG_SIZE, MxfMuxer, klv_fill_size};
    assert_eq!(KAG_SIZE, 512);
    assert_eq!(MxfMuxer::klv_ber_length(0), 1);
    assert_eq!(MxfMuxer::klv_ber_length(127), 1);
    assert_eq!(MxfMuxer::klv_ber_length(128), 2);
    assert_eq!(MxfMuxer::klv_ber_length(255), 2);
    assert_eq!(MxfMuxer::klv_ber_length(256), 3);
    assert_eq!(MxfMuxer::klv_ber_length(0xFFFF), 3);
    assert_eq!(MxfMuxer::klv_ber_length(0x10000), 4);
    assert_eq!(MxfMuxer::klv_ber_length(1 << 24), 5);

    // klv_fill_size pads to the next KAG, with a minimum fill item of 20.
    assert_eq!(klv_fill_size(0), 0);
    assert_eq!(klv_fill_size(1), 511);
    assert_eq!(klv_fill_size(492), 20);
    assert_eq!(klv_fill_size(493), 531); // 19 < 20 -> +512
    assert_eq!(klv_fill_size(512), 0);
    assert_eq!(klv_fill_size(513), 511);
    assert_eq!(klv_fill_size(1024), 0);
}

#[test]
fn utf16_length_matches_put_str16() {
    use rustmpeg_formats_mxf::mxfenc::mxf_utf16len;
    assert_eq!(mxf_utf16len(""), 1);
    assert_eq!(mxf_utf16len("abc"), 4);
    // Non-BMP characters take two UTF-16 units.
    assert_eq!(mxf_utf16len("\u{1F600}"), 3);
}

#[test]
fn variant_names() {
    assert_eq!(MxfMuxer::new().name(), "mxf");
    assert_eq!(MxfMuxer::new_opatom().name(), "mxf_opatom");
    assert_eq!(MxfMuxer::new_d10().name(), "mxf_d10");
    assert_eq!(MxfMuxer::new().variant, MxfVariant::Mxf);
    assert_eq!(MxfMuxer::new_opatom().variant, MxfVariant::OpAtom);
    assert_eq!(MxfMuxer::new_d10().variant, MxfVariant::D10);
}
