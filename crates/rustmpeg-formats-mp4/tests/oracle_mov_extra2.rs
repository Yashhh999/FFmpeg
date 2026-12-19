//! Oracle tests for the `isom_tags.c` and `movenchint.c` ports
//! (FFmpeg release/9.1) against the system FFmpeg 9.1.
//!
//! * `tests/isom_tags/*` are real media files written by the system `ffmpeg`
//!   (gyan.dev 9.1 build); each `<fixture>.expected` holds the `ffprobe`
//!   codec name plus the `stsd` sample-entry fourcc read from the file.
//! * `tests/movenchint/hinted.mp4` was produced by the system `ffmpeg` with
//!   `-movflags +rtphint` from a 1 s AAC stream. The test parses its media and
//!   hint tracks, rebuilds the RTP packets described by every hint sample and
//!   requires `write_hint_packets()` to reproduce each hint sample
//!   byte-identically.

use std::collections::HashMap;
use std::path::PathBuf;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::aviobuf::AVIOContext;
use rustmpeg_formats_mp4::isom::{ff_codec_get_id, mktag};
use rustmpeg_formats_mp4::isom_tags::{avformat_get_mov_audio_tags, avformat_get_mov_video_tags};
use rustmpeg_formats_mp4::movenchint::{
    HintTrack, RTP_MAX_PACKET_SIZE, RtpChainCtx, ff_mov_add_hinted_packet, ff_mov_init_hinting,
    match_segments, sample_queue_push, write_hint_packets,
};
use rustmpeg_util::AV_NOPTS_VALUE;
use rustmpeg_util::frame::{AVPacket, pkt_flag};

// ---------------------------------------------------------------------------
// fixture access
// ---------------------------------------------------------------------------

fn fixture(module: &str, name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(module)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
}

fn expected(module: &str, name: &str) -> HashMap<String, String> {
    let text = String::from_utf8(fixture(module, name)).expect("utf8 expectation");
    text.lines()
        .filter(|l| !l.is_empty())
        .map(|l| {
            let (k, v) = l.split_once('=').expect("key=value");
            (k.to_string(), v.to_string())
        })
        .collect()
}

fn expect<'a>(map: &'a HashMap<String, String>, key: &str) -> &'a str {
    map.get(key)
        .unwrap_or_else(|| panic!("expectation misses {key}"))
}

// ---------------------------------------------------------------------------
// ISO-BMFF box parsing
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Boxy {
    typ: [u8; 4],
    payload: usize,
    end: usize,
}

fn boxes(data: &[u8], start: usize, end: usize) -> Vec<Boxy> {
    let mut out = Vec::new();
    let mut p = start;
    while p + 8 <= end {
        let sz = be32(data, p) as usize;
        let typ: [u8; 4] = data[p + 4..p + 8].try_into().unwrap();
        let (size, hdr) = match sz {
            0 => (end - p, 8),
            1 => (
                u64::from_be_bytes(data[p + 8..p + 16].try_into().unwrap()) as usize,
                16,
            ),
            _ => (sz, 8),
        };
        assert!(size >= hdr && p + size <= end, "bad box size");
        out.push(Boxy {
            typ,
            payload: p + hdr,
            end: p + size,
        });
        p += size;
    }
    out
}

fn find_box(data: &[u8], root: Boxy, path: &[&[u8; 4]]) -> Option<Boxy> {
    let mut cur = root;
    for name in path {
        cur = boxes(data, cur.payload, cur.end)
            .into_iter()
            .find(|b| &&b.typ == name)?;
    }
    Some(cur)
}

fn root(data: &[u8]) -> Boxy {
    Boxy {
        typ: *b"    ",
        payload: 0,
        end: data.len(),
    }
}

fn be16(d: &[u8], p: usize) -> u16 {
    u16::from_be_bytes(d[p..p + 2].try_into().unwrap())
}

fn be32(d: &[u8], p: usize) -> u32 {
    u32::from_be_bytes(d[p..p + 4].try_into().unwrap())
}

fn be64(d: &[u8], p: usize) -> u64 {
    u64::from_be_bytes(d[p..p + 8].try_into().unwrap())
}

// ---------------------------------------------------------------------------
// isom_tags.c
// ---------------------------------------------------------------------------

fn codec_id_from_ffprobe(name: &str) -> i32 {
    match name {
        "aac" => AV_CODEC_ID_AAC,
        "alac" => AV_CODEC_ID_ALAC,
        "flac" => AV_CODEC_ID_FLAC,
        "h264" => AV_CODEC_ID_H264,
        "hevc" => AV_CODEC_ID_HEVC,
        "mjpeg" => AV_CODEC_ID_MJPEG,
        "mpeg4" => AV_CODEC_ID_MPEG4,
        "opus" => AV_CODEC_ID_OPUS,
        "pcm_s16le" => AV_CODEC_ID_PCM_S16LE,
        "pcm_s24be" => AV_CODEC_ID_PCM_S24BE,
        "png" => AV_CODEC_ID_PNG,
        "prores" => AV_CODEC_ID_PRORES,
        other => panic!("unmapped ffprobe codec name {other}"),
    }
}

/// The fourcc of the first sample entry of the first `stsd` box.
fn first_stsd_tag(data: &[u8]) -> [u8; 4] {
    let stsd = find_box(
        data,
        root(data),
        &[b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd"],
    )
    .expect("stsd");
    assert_eq!(be32(data, stsd.payload), 0, "stsd version/flags");
    assert_eq!(be32(data, stsd.payload + 4), 1, "stsd entry count");
    data[stsd.payload + 12..stsd.payload + 16]
        .try_into()
        .unwrap()
}

#[test]
fn isom_tags_real_file_lookup() {
    for file in [
        "aac.m4a",
        "alac.m4a",
        "flac.mp4",
        "h264.mp4",
        "hevc.mp4",
        "mjpeg.mov",
        "mpeg4.mp4",
        "opus.mp4",
        "pcm_s16le.mov",
        "pcm_s24be.mov",
        "png.mov",
        "prores.mov",
    ] {
        let data = fixture("isom_tags", file);
        let exp = expected("isom_tags", &format!("{file}.expected"));
        let tag = first_stsd_tag(&data);
        let tag_val = mktag(tag[0], tag[1], tag[2], tag[3]);
        assert_eq!(
            std::str::from_utf8(&tag).unwrap().trim_end(),
            expect(&exp, "tag").trim_end(),
            "{file}: stsd fourcc"
        );

        let want = codec_id_from_ffprobe(expect(&exp, "codec_name"));
        let table = match expect(&exp, "stream") {
            "audio" => avformat_get_mov_audio_tags(),
            "video" => avformat_get_mov_video_tags(),
            other => panic!("{file}: bad stream type {other}"),
        };
        assert_eq!(
            ff_codec_get_id(table, tag_val),
            want,
            "{file}: tag {} -> codec id",
            String::from_utf8_lossy(&tag)
        );
    }
}

// ---------------------------------------------------------------------------
// movenchint.c
// ---------------------------------------------------------------------------

struct Mp4Track {
    handler: [u8; 4],
    samples: Vec<Vec<u8>>,
}

fn mp4_tracks(data: &[u8]) -> Vec<Mp4Track> {
    let moov = find_box(data, root(data), &[b"moov"]).expect("moov");
    let mut out = Vec::new();
    for trak in boxes(data, moov.payload, moov.end)
        .into_iter()
        .filter(|b| &b.typ == b"trak")
    {
        let hdlr = find_box(data, trak, &[b"mdia", b"hdlr"]).expect("hdlr");
        let handler: [u8; 4] = data[hdlr.payload + 8..hdlr.payload + 12]
            .try_into()
            .unwrap();
        let stbl = find_box(data, trak, &[b"mdia", b"minf", b"stbl"]).expect("stbl");

        let stsz = find_box(data, stbl, &[b"stsz"]).expect("stsz");
        let sample_size = be32(data, stsz.payload + 4);
        let count = be32(data, stsz.payload + 8) as usize;
        let sizes: Vec<usize> = if sample_size == 0 {
            (0..count)
                .map(|i| be32(data, stsz.payload + 12 + 4 * i) as usize)
                .collect()
        } else {
            vec![sample_size as usize; count]
        };

        let chunks: Vec<u64> = if let Some(stco) = find_box(data, stbl, &[b"stco"]) {
            let n = be32(data, stco.payload + 4) as usize;
            (0..n)
                .map(|i| be32(data, stco.payload + 8 + 4 * i) as u64)
                .collect()
        } else {
            let co64 = find_box(data, stbl, &[b"co64"]).expect("stco/co64");
            let n = be32(data, co64.payload + 4) as usize;
            (0..n)
                .map(|i| be64(data, co64.payload + 8 + 8 * i))
                .collect()
        };

        let stsc = find_box(data, stbl, &[b"stsc"]).expect("stsc");
        let n = be32(data, stsc.payload + 4) as usize;
        let runs: Vec<(u32, u32)> = (0..n)
            .map(|i| {
                let p = stsc.payload + 8 + 12 * i;
                (be32(data, p), be32(data, p + 4))
            })
            .collect();

        let mut samples = Vec::with_capacity(count);
        let mut si = 0usize;
        for (ci, &chunk_off) in chunks.iter().enumerate() {
            let mut per_chunk = 1u32;
            for &(first, per) in &runs {
                if first as usize - 1 <= ci {
                    per_chunk = per;
                }
            }
            let mut off = chunk_off as usize;
            for _ in 0..per_chunk {
                if si >= sizes.len() {
                    break;
                }
                samples.push(data[off..off + sizes[si]].to_vec());
                off += sizes[si];
                si += 1;
            }
        }
        assert_eq!(samples.len(), count, "sample table completeness");
        out.push(Mp4Track { handler, samples });
    }
    out
}

enum HintEntry {
    Immediate(Vec<u8>),
    Sample { sample: u32, offset: u32, len: u16 },
}

struct HintPacket {
    rtp2: [u8; 2],
    seq: u16,
    entries: Vec<HintEntry>,
}

fn parse_hint_sample(h: &[u8]) -> Vec<HintPacket> {
    let count = be16(h, 0);
    assert_eq!(be16(h, 2), 0, "reserved");
    let mut p = 4usize;
    let mut out = Vec::new();
    for _ in 0..count {
        p += 4; // relative_time
        let rtp2 = [h[p], h[p + 1]];
        p += 2;
        let seq = be16(h, p);
        p += 2;
        let flags = be16(h, p);
        p += 2;
        let entries = be16(h, p);
        p += 2;
        if flags & 4 != 0 {
            // extra_information_length + rtpo TLV box
            assert_eq!(be32(h, p), 16);
            p += 4;
            assert_eq!(be32(h, p), 12);
            p += 4;
            assert_eq!(&h[p..p + 4], b"rtpo");
            p += 8;
        }
        let mut es = Vec::new();
        for _ in 0..entries {
            let kind = h[p];
            p += 1;
            match kind {
                1 => {
                    let len = h[p] as usize;
                    p += 1;
                    es.push(HintEntry::Immediate(h[p..p + len].to_vec()));
                    p += 14;
                }
                2 => {
                    p += 1; // track reference
                    let len = be16(h, p);
                    p += 2;
                    let sample = be32(h, p);
                    p += 4;
                    let offset = be32(h, p);
                    p += 4;
                    assert_eq!(be16(h, p), 1, "bytes per block");
                    assert_eq!(be16(h, p + 2), 1, "samples per block");
                    p += 4;
                    es.push(HintEntry::Sample {
                        sample,
                        offset,
                        len,
                    });
                }
                other => panic!("bad hint entry {other}"),
            }
        }
        out.push(HintPacket {
            rtp2,
            seq,
            entries: es,
        });
    }
    assert_eq!(p, h.len(), "hint sample consumed");
    out
}

fn payload(pkt: &HintPacket, media: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for e in &pkt.entries {
        match e {
            HintEntry::Immediate(d) => out.extend_from_slice(d),
            HintEntry::Sample {
                sample,
                offset,
                len,
            } => {
                let s = &media[*sample as usize - 1];
                out.extend_from_slice(&s[*offset as usize..*offset as usize + *len as usize]);
            }
        }
    }
    out
}

#[test]
fn movenchint_reproduces_ffmpeg_hint_samples() {
    let data = fixture("movenchint", "hinted.mp4");
    let tracks = mp4_tracks(&data);
    assert_eq!(tracks.len(), 2, "media + hint track");
    assert_eq!(&tracks[0].handler, b"soun");
    assert_eq!(&tracks[1].handler, b"hint");
    let media = &tracks[0].samples;
    let hints = &tracks[1].samples;

    let mut trk = HintTrack::default();
    let mut pushed = 0usize;
    for (k, hint) in hints.iter().enumerate() {
        let packets = parse_hint_sample(hint);

        // The muxer pushes one media sample per input packet; sample numbers
        // stored in the hint are 1-based. Push up to the last referenced one.
        let max_ref = packets
            .iter()
            .flat_map(|p| p.entries.iter())
            .filter_map(|e| match e {
                HintEntry::Sample { sample, .. } => Some(*sample),
                _ => None,
            })
            .max()
            .unwrap_or(pushed as u32);
        while pushed < max_ref as usize {
            sample_queue_push(&mut trk.sample_queue, &media[pushed], pushed as i32 + 1);
            pushed += 1;
        }

        // Rebuild the RTP packets described by this hint sample: header
        // fields from the hint itself, a strictly increasing timestamp and
        // the payload resolved from the constructors.
        let mut rtp_stream = Vec::new();
        let mut ts = 0u32;
        for p in &packets {
            let mut rtp = Vec::new();
            rtp.extend_from_slice(&p.rtp2);
            rtp.extend_from_slice(&p.seq.to_be_bytes());
            ts = ts.wrapping_add(1024);
            rtp.extend_from_slice(&ts.to_be_bytes());
            rtp.extend_from_slice(&[0u8; 4]); // SSRC
            rtp.extend_from_slice(&payload(p, media));
            rtp_stream.extend_from_slice(&(rtp.len() as u32).to_be_bytes());
            rtp_stream.extend_from_slice(&rtp);
        }

        let mut pb = AVIOContext::ffio_init_write_context(vec![0; 4096], 4096);
        let mut dts = AV_NOPTS_VALUE;
        let count = write_hint_packets(&mut pb, &rtp_stream, &mut trk, &mut dts);
        assert_eq!(count, packets.len() as i32, "hint sample {k}: packet count");
        assert_eq!(
            &pb.buffer[..pb.buf_ptr],
            hint.as_slice(),
            "hint sample {k}: byte-identical RTPsample"
        );
    }
}

#[test]
fn movenchint_write_hint_packets_rtcp_and_tsdiff() {
    let mut trk = HintTrack::default();
    let mut pb = AVIOContext::ffio_init_write_context(vec![0; 1024], 1024);
    let mut dts = AV_NOPTS_VALUE;

    // One RTCP packet (payload type 200) followed by one RTP packet.
    let rtcp = [0x80u8, 200, 0, 6, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0];
    let rtp = [
        0x80u8, 96, 0, 7, 0, 0, 0x01, 0xF4, 0, 0, 0, 1, 0xAA, 0xBB, 0xCC, 0xDD,
    ];
    let mut data = Vec::new();
    data.extend_from_slice(&(rtcp.len() as u32).to_be_bytes());
    data.extend_from_slice(&rtcp);
    data.extend_from_slice(&(rtp.len() as u32).to_be_bytes());
    data.extend_from_slice(&rtp);

    assert_eq!(write_hint_packets(&mut pb, &data, &mut trk, &mut dts), 1);
    assert_eq!(trk.max_packet_size, 16);
    assert_eq!(trk.prev_rtp_ts, 500);
    assert_eq!(dts, 0);
    let mut want = vec![0, 1, 0, 0, 0, 0, 0, 0, 0x80, 96, 0, 7, 0, 0, 0, 1];
    want.extend_from_slice(&[1, 4, 0xAA, 0xBB, 0xCC, 0xDD]);
    want.extend_from_slice(&[0; 10]);
    assert_eq!(&pb.buffer[..pb.buf_ptr], want.as_slice());

    // A lower timestamp produces the rtpo extra-information TLV.
    let mut pb = AVIOContext::ffio_init_write_context(vec![0; 1024], 1024);
    let mut dts = AV_NOPTS_VALUE;
    let rtp = [
        0x80u8, 96, 0, 8, 0, 0, 0x01, 0x90, 0, 0, 0, 1, 0x11, 0x22, 0x33, 0x44,
    ];
    let mut data = Vec::new();
    data.extend_from_slice(&(rtp.len() as u32).to_be_bytes());
    data.extend_from_slice(&rtp);
    assert_eq!(write_hint_packets(&mut pb, &data, &mut trk, &mut dts), 1);
    let mut want = vec![0, 1, 0, 0, 0, 0, 0, 0, 0x80, 96, 0, 8, 0, 4, 0, 1];
    want.extend_from_slice(&16u32.to_be_bytes());
    want.extend_from_slice(&12u32.to_be_bytes());
    want.extend_from_slice(b"rtpo");
    want.extend_from_slice(&(-100i32).to_be_bytes());
    want.extend_from_slice(&[1, 4, 0x11, 0x22, 0x33, 0x44]);
    want.extend_from_slice(&[0; 10]);
    assert_eq!(&pb.buffer[..pb.buf_ptr], want.as_slice());

    // A higher timestamp unwraps and clears the extra flag.
    let mut pb = AVIOContext::ffio_init_write_context(vec![0; 1024], 1024);
    let mut dts = AV_NOPTS_VALUE;
    let rtp = [
        0x80u8, 96, 0, 9, 0, 0, 0x03, 0x84, 0, 0, 0, 1, 0x55, 0x66, 0x77, 0x88,
    ];
    let mut data = Vec::new();
    data.extend_from_slice(&(rtp.len() as u32).to_be_bytes());
    data.extend_from_slice(&rtp);
    assert_eq!(write_hint_packets(&mut pb, &data, &mut trk, &mut dts), 1);
    assert_eq!(trk.prev_rtp_ts, 900);
    assert_eq!(trk.cur_rtp_ts_unwrapped, 400);
    assert_eq!(dts, 400);
}

#[test]
fn movenchint_match_segments() {
    let haystack = b"0123456789abcdefghijklmnop";
    let needle = b"XXXXabcdefghijklmnopYYYY";
    let (mut h, mut n, mut l) = (0, 0, 0);
    assert_eq!(
        match_segments(haystack, needle, 4, &mut h, &mut n, &mut l),
        0
    );
    assert_eq!((h, n, l), (10, 4, 16));

    // A match of at most 14 bytes (after backwards expansion) is rejected.
    let haystack = b"0123456789abc";
    let needle = b"abcdefghijklm";
    let (mut h, mut n, mut l) = (0, 0, 0);
    assert_eq!(
        match_segments(haystack, needle, 0, &mut h, &mut n, &mut l),
        -1
    );
}

#[test]
fn movenchint_init_hinting() {
    let mut track = HintTrack::default();
    let mut src = HintTrack::default();
    let ret = ff_mov_init_hinting(&mut track, &mut src, 1, 0, &mut |src_index, max| {
        assert_eq!(src_index, 0);
        assert_eq!(max, RTP_MAX_PACKET_SIZE);
        Ok(90000)
    });
    assert_eq!(ret, 0);
    assert_eq!(track.tag, mktag(b'r', b't', b'p', b' '));
    assert_eq!(track.timescale, 90000);
    assert_eq!(track.src_track, vec![0]);
    assert_eq!(track.par.codec_tag, track.tag);
    assert_eq!(src.hint_track, 1);

    // Failure path: parameters freed, default timescale kept.
    let mut track = HintTrack::default();
    let mut src = HintTrack::default();
    let ret = ff_mov_init_hinting(&mut track, &mut src, 2, 1, &mut |_, _| Err(-5));
    assert_eq!(ret, -5);
    assert_eq!(track.timescale, 90000);
    assert_eq!(track.par.codec_tag, 0);
    assert_eq!(src.hint_track, -1);
}

#[test]
fn movenchint_add_hinted_packet() {
    let mut trk = HintTrack::default();
    let mut rtp = RtpChainCtx {
        pb: Some(rustmpeg_format_core::aviobuf::avio_open_dyn_buf()),
    };
    let mut hint_pkt = AVPacket::default();
    let media = b"a media packet payload longer than fourteen bytes";
    let mut pkt = AVPacket::new(media);
    pkt.flags = pkt_flag::KEY;

    let mut written: Vec<AVPacket> = Vec::new();
    let ret = ff_mov_add_hinted_packet(
        &mut trk,
        Some(&mut rtp),
        &pkt,
        3,
        1,
        None,
        &mut hint_pkt,
        &mut |pb, pkt| {
            // Stand-in for the RTP muxer: length-prefixed RTP packet.
            let mut rtp_packet = vec![0x80, 0x61, 0x00, 0x2a, 0x00, 0x00, 0x00, 0x01, 0, 0, 0, 0];
            rtp_packet.extend_from_slice(pkt.data());
            pb.avio_write(&(rtp_packet.len() as u32).to_be_bytes());
            pb.avio_write(&rtp_packet);
            0
        },
        &mut |hint| {
            written.push(hint.clone());
            0
        },
    );
    assert_eq!(ret, 0);
    assert!(rtp.pb.is_some(), "new packet buffer opened");
    assert_eq!(hint_pkt.stream_index, 3);
    assert_eq!(hint_pkt.flags & pkt_flag::KEY, pkt_flag::KEY);
    assert_eq!(hint_pkt.pts, hint_pkt.dts);
    assert_ne!(hint_pkt.dts, AV_NOPTS_VALUE);
    assert_eq!(
        written.len(),
        1,
        "hint packet handed to ff_mov_write_packet"
    );
    let payload = written[0].data();
    assert_eq!(be16(payload, 0), 1, "one RTP packet");
    assert_eq!(&payload[8..10], &[0x80, 0x61], "RTP header prefix copied");
    assert_eq!(be16(payload, 10), 0x002a, "sequence seed copied");

    // No RTP context.
    let mut hint_pkt = AVPacket::default();
    let ret = ff_mov_add_hinted_packet(
        &mut trk,
        None,
        &pkt,
        3,
        2,
        None,
        &mut hint_pkt,
        &mut |_, _| 0,
        &mut |_| 0,
    );
    assert_eq!(ret, -2, "AVERROR(ENOENT)");
}
