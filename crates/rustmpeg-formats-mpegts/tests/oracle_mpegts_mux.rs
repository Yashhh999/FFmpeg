//! Byte-identical differential tests for the MPEG-TS muxer against the
//! FFmpeg 9.1 oracle.
//!
//! Fixtures in `tests/mux/` are transport streams produced by the system
//! FFmpeg 9.1 (`ffmpeg -version` -> gyan.dev 9.1-full_build). Every fixture was
//! generated with `-muxdelay 0 -muxpreload 0` (except the `copyts` one), so
//! the C muxer performed no timestamp shift: the timestamps in the file are
//! exactly the ones the C muxer received (after the CLI's
//! av_packet_rescale_ts to 1/90000). `tests/mux/generate.ps1` regenerates the
//! whole set.
//!
//! Each `.order` file is the oracle's packet sequence
//! (`ffprobe -show_entries packet=stream_index,pts,dts,size,flags`). The test
//! demuxes the fixture with the in-crate MPEG-TS demuxer, checks every packet
//! against the manifest, feeds them to our muxer in the interleaved order the
//! ffmpeg CLI used (av_interleaved_write_frame sorts by DTS, ties by lower
//! stream index) and requires the output to be byte-identical to the fixture.
//! This covers PAT/PMT/SDT/NIT, PES headers with PTS/DTS, PCR insertion and
//! scheduling, adaptation-field stuffing, continuity counters and null-packet
//! insertion (CBR).
//!
//! Byte-identical cases (full files): mpeg2_mp2, mpeg2_only, mp2_only,
//! h264_aac, h264_ac3, aac_only, ac3_only, eac3_only, hevc_only, mp2_lang,
//! cbr, pcr_period, options, system_b, dedicated PCR pid, tables_version,
//! omit_rai, pat_pmt_at_frames, pes_payload_size, copyts, periods, m2ts.
//! Section-level (PAT/PMT/SDT/NIT) equality additionally covers the NIT flag
//! and the codec descriptor matrix (see `sections_match_for_codec_matrix`).
//!
//! Documented limits (not asserted):
//! - The TS demuxer does not map stream type 0x82 to DTS (it demuxes as codec
//!   NONE); `dts_pmt_matches_oracle` restores the codec to test the PMT.
//! - The TS demuxer does not reconstruct OpusHead / channel layout;
//!   `opus_pmt_channel_mapping_matches_oracle` supplies the encoder values.
//! - `mpeg4_only.ts` and `avs2_only.ts` are used for PMT checks only: the
//!   demuxer's packet flags (MPEG-4 key flag) resp. packetisation (AVS2)
//!   differ from the oracle, so a full remux is not byte-identical for
//!   demuxer reasons, not muxer reasons.
//! - H.264/HEVC/VVC extradata reconstructed by a demuxer is not always the
//!   encoder's extradata; the AUD/extradata insertion depends on it. The
//!   h264 fixtures round-trip byte-identically.
//! - Subtitle (DVB subtitling/teletext/ARIB) descriptors and the M2TS
//!   program info are covered by unit tests in `src/mux.rs` since the oracle
//!   cannot produce those streams here.

use std::path::{Path, PathBuf};

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_mpegts::{MpegTsDemuxer, MpegTsMuxer};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, pkt_flag};

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/mux")
}

fn fixture(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

/// Demux a fixture completely.
fn demux_all(data: &[u8]) -> (AVFormatContext, Vec<AVPacket>) {
    let mut demux = MpegTsDemuxer::new();
    let mut ctx = AVFormatContext::new("fixture.ts");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    let mut pkts = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "expected clean EOF");
                break;
            }
        }
    }
    (ctx, pkts)
}

/// Mux the demuxed packets with our muxer. Video streams get the encoder's
/// `avg_frame_rate` (25/1 for the testsrc2 fixtures) because the demuxer does
/// not carry it and the default PCR period depends on it.
fn mux_packets(
    dctx: &AVFormatContext,
    pkts: &[AVPacket],
    configure: &dyn Fn(&mut MpegTsMuxer),
) -> Vec<u8> {
    let mut octx = AVFormatContext::new("out.ts");
    for st in &dctx.streams {
        let ost = octx.new_stream();
        ost.id = st.id;
        ost.codecpar = st.codecpar.clone();
        ost.metadata = st.metadata.clone();
        ost.disposition = st.disposition;
        if ost.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
            ost.avg_frame_rate = AVRational::new(25, 1);
        }
        ost.time_base = AVRational::new(1, 90000);
    }
    let mut mux = MpegTsMuxer::new();
    // The fixtures were muxed with -muxdelay 0.
    mux.set_max_delay(0);
    configure(&mut mux);
    let mut io = MemoryIo::new_writable();
    OutputFormat::write_header(&mut mux, &mut octx, &mut io).expect("write_header");
    for p in pkts {
        OutputFormat::write_packet(&mut mux, &mut octx, &mut io, p).expect("write_packet");
    }
    OutputFormat::write_trailer(&mut mux, &mut octx, &mut io).expect("write_trailer");
    io.into_bytes()
}

fn pid_of(pkt: &[u8]) -> u16 {
    ((u16::from(pkt[1]) & 0x1f) << 8) | u16::from(pkt[2])
}

/// Human-readable first-difference report at TS-packet granularity.
fn diff_report(ours: &[u8], reference: &[u8], packet_size: usize) -> String {
    let n = ours.len().min(reference.len());
    let first = (0..n).find(|&i| ours[i] != reference[i]);
    match first {
        None if ours.len() == reference.len() => "identical".to_string(),
        None => format!(
            "prefix identical, length differs: ours {} reference {}",
            ours.len(),
            reference.len()
        ),
        Some(off) => {
            let pkt = off / packet_size;
            let start = pkt * packet_size;
            let end = (start + packet_size).min(n);
            let pid_off = if packet_size == 188 { 0 } else { 4 };
            let pid = if end - start > pid_off + 2 {
                pid_of(&reference[start + pid_off..end])
            } else {
                0xffff
            };
            format!(
                "first difference at byte {off} (TS packet {pkt}, offset {}, pid 0x{pid:x}):\n  ours:      {}\n  reference: {}",
                off % packet_size,
                ours[start..end]
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<Vec<_>>()
                    .join(" "),
                reference[start..end]
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            )
        }
    }
}

fn parse_ts(s: &str) -> i64 {
    if s == "N/A" || s.is_empty() {
        AV_NOPTS_VALUE
    } else {
        s.parse().unwrap()
    }
}

/// The packet order recorded by the oracle (`ffprobe -show_entries
/// packet=stream_index,pts,dts,size,flags -of csv=p=0`), one line per packet:
/// `stream,pts,dts,size,flags`. `.order` files are generated by generate.ps1.
fn oracle_order(name: &str) -> Vec<(i32, i64, i64, usize, bool)> {
    let path = fixture_dir().join(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read order {}: {e}", path.display()));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.trim().split(',').collect();
            assert!(f.len() >= 4, "bad order line: {l}");
            (
                f[0].parse().unwrap(),
                parse_ts(f[1]),
                parse_ts(f[2]),
                f[3].parse().unwrap(),
                f.get(4).is_some_and(|s| s.starts_with('K')),
            )
        })
        .collect()
}

/// Feed the demuxed packets in the oracle's order. The per-stream packet
/// sequences must match the manifest exactly (the muxer only sees the
/// packets and the order, the interleaving is the CLI's job).
fn ordered_packets(
    dctx: &AVFormatContext,
    pkts: &[AVPacket],
    order: &[(i32, i64, i64, usize, bool)],
) -> Vec<AVPacket> {
    let mut queues: Vec<std::collections::VecDeque<AVPacket>> = (0..dctx.streams.len())
        .map(|_| std::collections::VecDeque::new())
        .collect();
    for p in pkts {
        queues[p.stream_index as usize].push_back(p.clone());
    }
    let mut out = Vec::with_capacity(order.len());
    for (i, (stream, pts, dts, size, key)) in order.iter().enumerate() {
        let q = queues
            .get_mut(*stream as usize)
            .unwrap_or_else(|| panic!("order entry {i}: bad stream {stream}"));
        let p = q.pop_front().unwrap_or_else(|| {
            panic!("order entry {i}: no demuxed packet left for stream {stream}")
        });
        assert_eq!(
            (p.pts, p.dts, p.size(), p.flags & pkt_flag::KEY != 0),
            (*pts, *dts, *size, *key),
            "order entry {i}: demuxed packet differs from oracle manifest"
        );
        out.push(p);
    }
    for (si, q) in queues.iter().enumerate() {
        assert!(q.is_empty(), "stream {si}: demuxed packets not in manifest");
    }
    out
}

/// Assert our mux of the demuxed fixture is byte-identical to the fixture.
fn assert_byte_identical(name: &str, configure: impl Fn(&mut MpegTsMuxer)) {
    assert_byte_identical_impl(name, None, configure);
}

/// Like [`assert_byte_identical`], optionally dropping a trailing pseudo
/// stream the oracle demuxer exposes but that is not an elementary stream
/// (the NIT PID 0x10).
fn assert_byte_identical_impl(
    name: &str,
    drop_pid: Option<i32>,
    configure: impl Fn(&mut MpegTsMuxer),
) {
    let reference = fixture(name);
    let (mut dctx, mut pkts) = demux_all(&reference);
    assert!(!pkts.is_empty(), "{name}: no packets demuxed");
    if let Some(pid) = drop_pid {
        if let Some(idx) = dctx.streams.iter().position(|s| s.id == pid) {
            assert_eq!(
                idx,
                dctx.streams.len() - 1,
                "only trailing streams can be dropped"
            );
            dctx.streams.remove(idx);
            pkts.retain(|p| p.stream_index != idx as i32);
        }
    }
    let order = oracle_order(&format!(
        "{}.order",
        Path::new(name).file_stem().unwrap().to_str().unwrap()
    ));
    let mut pkts = ordered_packets(&dctx, &pkts, &order);
    // The ffmpeg CLI interleaves packets by DTS (av_interleaved_write_frame)
    // before calling the muxer; interleave_compare_dts() breaks ties by the
    // lower stream index first.
    pkts.sort_by_key(|p| (p.dts, p.stream_index));
    let ours = mux_packets(&dctx, &pkts, &configure);
    let psize = if name.ends_with(".m2ts") { 192 } else { 188 };
    assert_eq!(
        ours.len(),
        reference.len(),
        "{name}: length differs\n{}",
        diff_report(&ours, &reference, psize)
    );
    if ours != reference {
        let n = ours.len().min(reference.len());
        let first = (0..n).find(|&i| ours[i] != reference[i]).unwrap_or(0);
        panic!(
            "{name}: not byte-identical at byte {first} ({} differing bytes)\n{}",
            (0..n).filter(|&i| ours[i] != reference[i]).count(),
            diff_report(&ours, &reference, psize)
        );
    }
}

// ---------------------------------------------------------------------------
// Full byte-identical remux tests
// ---------------------------------------------------------------------------

#[test]
fn mux_roundtrip_mpeg2_mp2() {
    assert_byte_identical("mpeg2_mp2.ts", |_| {});
}

#[test]
fn mux_roundtrip_mpeg2_only() {
    assert_byte_identical("mpeg2_only.ts", |_| {});
}

#[test]
fn mux_roundtrip_mp2_only() {
    assert_byte_identical("mp2_only.ts", |_| {});
}

#[test]
fn mux_roundtrip_h264_aac() {
    assert_byte_identical("h264_aac.ts", |_| {});
}

#[test]
fn mux_roundtrip_h264_ac3() {
    assert_byte_identical("h264_ac3.ts", |_| {});
}

#[test]
fn mux_roundtrip_cbr() {
    assert_byte_identical("mpeg2_mp2_cbr.ts", |m| m.set_mux_rate(1_000_000));
}

#[test]
fn mux_roundtrip_pcr_period() {
    assert_byte_identical("mpeg2_mp2_pcr40.ts", |m| m.set_pcr_period_ms(40));
}

#[test]
fn mux_roundtrip_options() {
    assert_byte_identical("mpeg2_mp2_opts.ts", |m| {
        m.set_transport_stream_id(2);
        m.set_original_network_id(0x1234);
        m.set_service_id(5);
        m.set_service_type(0x11);
        m.set_pmt_start_pid(0x1200);
        m.set_start_pid(0x200);
    });
}

#[test]
fn mux_roundtrip_system_b() {
    assert_byte_identical("ac3_systemb.ts", |m| {
        m.set_flags(rustmpeg_formats_mpegts::mux::flags::SYSTEM_B)
    });
}

#[test]
fn mux_roundtrip_dedicated_pcr_pid() {
    assert_byte_identical("mpeg2_mp2_pcrpid.ts", |m| m.set_pcr_pid(0x1e0));
}

#[test]
fn mux_roundtrip_multi_stream_cbr() {
    // Three streams: the CBR `next_pcr` loop iterates over all streams.
    assert_byte_identical("multi3.ts", |_| {});
}

#[test]
fn mux_roundtrip_cbr_dedicated_pcr_pid() {
    assert_byte_identical("mpeg2_mp2_cbr_pcrpid.ts", |m| {
        m.set_mux_rate(1_000_000);
        m.set_pcr_pid(0x1e0);
    });
}

#[test]
fn mux_roundtrip_nit() {
    // The NIT PID (0x10) is exposed as a pseudo stream by the demuxer but is
    // not an elementary stream; drop it (it carries no AVPackets).
    assert_byte_identical_impl("mpeg2_mp2_nit.ts", Some(0x10), |m| {
        m.set_flags(rustmpeg_formats_mpegts::mux::flags::NIT);
    });
}

#[test]
fn mux_roundtrip_initial_discontinuity() {
    assert_byte_identical("mpeg2_mp2_discont.ts", |m| {
        m.set_flags(rustmpeg_formats_mpegts::mux::flags::DISCONT);
    });
}

#[test]
fn mux_roundtrip_tables_version() {
    assert_byte_identical("mpeg2_mp2_tables.ts", |m| m.set_tables_version(3));
}

#[test]
fn mux_roundtrip_omit_rai() {
    assert_byte_identical("mpeg2_mp2_norai.ts", |m| {
        m.set_flags(rustmpeg_formats_mpegts::mux::flags::OMIT_RAI);
    });
}

#[test]
fn mux_roundtrip_pat_pmt_at_frames() {
    assert_byte_identical("mpeg2_mp2_atframes.ts", |m| {
        m.set_flags(rustmpeg_formats_mpegts::mux::flags::PAT_PMT_AT_FRAMES);
    });
}

#[test]
fn mux_roundtrip_pes_payload_size() {
    assert_byte_identical("mpeg2_mp2_pessize.ts", |m| m.set_pes_payload_size(1000));
}

#[test]
fn mux_roundtrip_copyts() {
    // Default muxdelay 0.7 s, but copyts keeps the input timestamps.
    assert_byte_identical("mpeg2_mp2_copyts.ts", |m| {
        m.set_max_delay(700_000);
        m.set_copyts(true);
    });
}

#[test]
fn mux_roundtrip_periods() {
    assert_byte_identical("mpeg2_mp2_periods.ts", |m| {
        m.set_pat_period_us(50_000);
        m.set_sdt_period_us(100_000);
    });
}

#[test]
fn mux_roundtrip_m2ts() {
    assert_byte_identical("mpeg2_ac3_m2ts.m2ts", |m| m.set_m2ts_mode(true));
}

#[test]
fn mux_roundtrip_aac_only() {
    assert_byte_identical("aac_only.ts", |_| {});
}

#[test]
fn mux_roundtrip_ac3_only() {
    assert_byte_identical("ac3_only.ts", |_| {});
}

#[test]
fn mux_roundtrip_eac3_only() {
    assert_byte_identical("eac3_only.ts", |_| {});
}

#[test]
fn mux_roundtrip_hevc_only() {
    assert_byte_identical("hevc_only.ts", |_| {});
}

#[test]
fn mux_roundtrip_mp2_lang() {
    assert_byte_identical("mp2_lang.ts", |_| {});
}

// ---------------------------------------------------------------------------
// Section-level (PAT/PMT/SDT) comparisons
// ---------------------------------------------------------------------------

/// Reassemble the first complete PSI section with the given `table_id`.
fn first_section(data: &[u8], table_id: u8) -> Option<Vec<u8>> {
    let mut pending: Option<(u16, Vec<u8>, usize)> = None; // pid, bytes, needed
    let mut off = 0usize;
    while off + 188 <= data.len() {
        let pkt = &data[off..off + 188];
        off += 188;
        if pkt[0] != 0x47 {
            continue;
        }
        let pid = pid_of(pkt);
        let pusi = pkt[1] & 0x40 != 0;
        let afc = (pkt[3] >> 4) & 3;
        let mut p = 4usize;
        if afc & 2 != 0 {
            p += 1 + usize::from(pkt[4]);
        }
        if afc & 1 == 0 || p >= 188 {
            continue;
        }
        let mut payload = &pkt[p..];
        if pusi {
            let pointer = usize::from(payload[0]);
            payload = &payload[1 + pointer..];
            if payload.len() < 3 || payload[0] != table_id {
                pending = None;
                continue;
            }
            let sec_len = ((usize::from(payload[1]) & 0x0f) << 8) | usize::from(payload[2]);
            let needed = 3 + sec_len;
            let mut sec = payload[..needed.min(payload.len())].to_vec();
            if sec.len() >= needed {
                return Some(sec[..needed].to_vec());
            }
            pending = Some((pid, sec.split_off(0), needed));
        } else if let Some((ppid, sec, needed)) = pending.as_mut() {
            if *ppid == pid {
                let take = (*needed - sec.len()).min(payload.len());
                sec.extend_from_slice(&payload[..take]);
                if sec.len() >= *needed {
                    return Some(std::mem::take(sec));
                }
            }
        }
    }
    None
}

/// Compare the first PAT/PMT/SDT sections of the fixture against ours.
fn assert_sections_match(name: &str, configure: impl Fn(&mut MpegTsMuxer)) {
    assert_sections_match_filtered(
        name,
        None,
        &[(0x00, "PAT"), (0x02, "PMT"), (0x42, "SDT")],
        configure,
    );
}

/// Like [`assert_sections_match`], optionally dropping a trailing pseudo
/// stream (a PID the oracle demuxer exposes that is not an elementary stream)
/// and selecting the compared table ids.
fn assert_sections_match_filtered(
    name: &str,
    drop_pid: Option<i32>,
    tids: &[(u8, &str)],
    configure: impl Fn(&mut MpegTsMuxer),
) {
    let reference = fixture(name);
    let (mut dctx, mut pkts) = demux_all(&reference);
    if let Some(pid) = drop_pid {
        if let Some(idx) = dctx.streams.iter().position(|s| s.id == pid) {
            assert_eq!(
                idx,
                dctx.streams.len() - 1,
                "only trailing streams can be dropped"
            );
            dctx.streams.remove(idx);
            pkts.retain(|p| p.stream_index != idx as i32);
        }
    }
    let ours = mux_packets(&dctx, &pkts, &configure);
    for (tid, label) in tids {
        let a = first_section(&ours, *tid);
        let b = first_section(&reference, *tid);
        assert!(a.is_some(), "{name}: no {label} in our output");
        assert_eq!(
            a.as_deref().map(hex),
            b.as_deref().map(hex),
            "{name}: {label} section differs"
        );
    }
}

fn hex(d: &[u8]) -> String {
    d.iter()
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn sections_match_for_codec_matrix() {
    // Each fixture exercises a different PMT stream_type / descriptor set.
    let cases: &[(&str, fn(&mut MpegTsMuxer))] = &[
        ("mpeg2_mp2.ts", |_| {}),
        ("mp2_only.ts", |_| {}),
        ("aac_only.ts", |_| {}),
        ("ac3_only.ts", |_| {}),
        ("eac3_only.ts", |_| {}),
        ("avs2_only.ts", |_| {}),
        ("hevc_only.ts", |_| {}),
        ("mpeg4_only.ts", |_| {}),
        ("mp2_lang.ts", |_| {}),
        ("ac3_systemb.ts", |m| {
            m.set_flags(rustmpeg_formats_mpegts::mux::flags::SYSTEM_B);
        }),
        ("mpeg2_mp2_opts.ts", |m| {
            m.set_transport_stream_id(2);
            m.set_original_network_id(0x1234);
            m.set_service_id(5);
            m.set_service_type(0x11);
            m.set_pmt_start_pid(0x1200);
            m.set_start_pid(0x200);
        }),
    ];
    for (name, configure) in cases {
        assert_sections_match(name, configure);
    }
}

/// DTS PMT: our TS demuxer does not map stream type 0x82 to DTS yet (it
/// demuxes it as codec NONE), so restore the codec the C muxer saw and
/// compare the PMT.
#[test]
fn dts_pmt_matches_oracle() {
    let reference = fixture("dts_only.ts");
    let (mut dctx, pkts) = demux_all(&reference);
    for st in &mut dctx.streams {
        if st.id == 0x100 {
            st.codecpar.codec_id = AV_CODEC_ID_DTS;
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        }
    }
    let ours = mux_packets(&dctx, &pkts, &|_: &mut MpegTsMuxer| {});
    assert_eq!(
        first_section(&ours, 0x02).as_deref().map(hex),
        first_section(&reference, 0x02).as_deref().map(hex),
        "DTS PMT differs"
    );
}

/// Opus PMT: the TS demuxer does not reconstruct `OpusHead` or the channel
/// layout, so feed the encoder's values (mono, mapping family 0) explicitly.
/// The descriptor byte and PMT must then match the oracle exactly.
#[test]
fn opus_pmt_channel_mapping_matches_oracle() {
    use rustmpeg_codec_core::codec_par::ChannelLayout;

    let reference = fixture("opus_only.ts");
    let (mut dctx, pkts) = demux_all(&reference);
    for st in &mut dctx.streams {
        if st.codecpar.codec_id == AV_CODEC_ID_OPUS {
            st.codecpar.ch_layout = ChannelLayout::from_mask(0x4); // mono
            let mut head = b"OpusHead".to_vec();
            // version 1, 1 channel, pre-skip, 48 kHz, gain 0, family 0
            head.extend_from_slice(&[1, 1, 0x01, 0x38, 0x80, 0xbb, 0, 0, 0, 0, 0]);
            assert_eq!(head.len(), 19);
            assert_eq!(head[18], 0);
            st.codecpar.extradata = head;
        }
    }
    let ours = mux_packets(&dctx, &pkts, &|_: &mut MpegTsMuxer| {});
    assert_eq!(
        first_section(&ours, 0x02).as_deref().map(hex),
        first_section(&reference, 0x02).as_deref().map(hex),
        "Opus PMT differs"
    );
}
