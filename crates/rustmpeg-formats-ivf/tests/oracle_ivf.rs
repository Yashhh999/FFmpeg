//! Oracle differential for IVF against FFmpeg 9.1 (Gyan full build).
//!
//! Fixtures were generated at dev time with:
//!
//! ```text
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25 -t 0.2 -c:v libvpx      -f ivf vp8.ivf
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25 -t 0.2 -c:v libvpx-vp9  -f ivf vp9.ivf
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25 -t 0.2 -c:v libaom-av1  -f ivf av1.ivf
//! ffmpeg -i <in>.ivf -c copy -fflags +bitexact -f ivf <in>.ref.ivf
//! ```
//!
//! `ffprobe -show_streams -show_format -show_packets -show_data` 9.1 reports
//! (per fixture, all three identical except sizes/pos):
//! - format: ivf "On2 IVF", probe_score=98, duration=0.200000
//! - stream 0: video, codec vp8/vp9/av1, tag VP80/VP90/AV01, 64x48,
//!   time_base 1/25, r_frame_rate 25/1, avg_frame_rate 0/0, start_pts 0,
//!   duration_ts 5, nb_frames 5
//! - packets: pts=dts=0..4, duration=1, flags K__ then ___; sizes/pos below.
//!
//! `r_frame_rate`, `start_pts` and the format duration come from
//! `avformat_find_stream_info`/`estimate_timings`, not from `ivfdec.c`, so
//! this port leaves them unset (asserted below as the C demuxer defaults).
//!
//! Everything here runs standalone: the fixtures are embedded as hex and
//! no ffmpeg/ffprobe is invoked.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_ivf::{IvfDemuxer, IvfMuxer};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, pkt_flag};

struct Fixture {
    name: &'static str,
    hex: &'static str,
    ref_hex: &'static str,
    codec_id: i32,
    codec_tag: u32,
    /// ffprobe packet sizes.
    sizes: &'static [usize],
    /// ffprobe packet `pos`.
    pos: &'static [i64],
    /// ffprobe packet `flags` K bit.
    keys: &'static [bool],
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "vp8.ivf",
        hex: "tests/fixtures/vp8.ivf.hex",
        ref_hex: "tests/fixtures/vp8.ref.ivf.hex",
        codec_id: AV_CODEC_ID_VP8,
        codec_tag: u32::from_le_bytes(*b"VP80"),
        sizes: &[1626, 18, 18, 48, 18],
        pos: &[32, 1670, 1700, 1730, 1790],
        keys: &[true, false, false, false, false],
    },
    Fixture {
        name: "vp9.ivf",
        hex: "tests/fixtures/vp9.ivf.hex",
        ref_hex: "tests/fixtures/vp9.ref.ivf.hex",
        codec_id: AV_CODEC_ID_VP9,
        codec_tag: u32::from_le_bytes(*b"VP90"),
        sizes: &[1150, 15, 15, 45, 15],
        pos: &[32, 1194, 1221, 1248, 1305],
        keys: &[true, false, false, false, false],
    },
    Fixture {
        name: "av1.ivf",
        hex: "tests/fixtures/av1.ivf.hex",
        ref_hex: "tests/fixtures/av1.ref.ivf.hex",
        codec_id: AV_CODEC_ID_AV1,
        codec_tag: u32::from_le_bytes(*b"AV01"),
        sizes: &[422, 103, 5, 23, 23],
        pos: &[32, 466, 581, 598, 633],
        keys: &[true, false, false, false, false],
    },
];

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

fn diff_report(name: &str, ours: &[u8], oracle: &[u8]) -> String {
    let at = ours
        .iter()
        .zip(oracle)
        .position(|(a, b)| a != b)
        .unwrap_or(ours.len().min(oracle.len()));
    format!(
        "{name} mux mismatch: len {} vs {}, first diff at {}: ours {:02x?} oracle {:02x?}",
        ours.len(),
        oracle.len(),
        at,
        &ours[at.saturating_sub(8)..(at + 8).min(ours.len())],
        &oracle[at.saturating_sub(8)..(at + 8).min(oracle.len())]
    )
}

/// Drain a demuxer, returning its packets; panics if it never terminates.
fn drain(
    demux: &mut dyn InputFormat,
    ctx: &mut AVFormatContext,
    io: &mut MemoryIo,
) -> Vec<AVPacket> {
    let cap = io.avio_size().max(0) as usize / 12 + 16;
    let mut out = Vec::new();
    loop {
        match demux.read_packet(ctx, io) {
            Ok(p) => {
                out.push(p);
                assert!(
                    out.len() <= cap,
                    "demuxer produced more packets than possible"
                );
            }
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "unexpected demux error");
                break;
            }
        }
    }
    out
}

fn check(f: &Fixture) {
    let data = load_hex(f.hex);
    let ref_data = load_hex(f.ref_hex);

    // probe
    let mut d = IvfDemuxer::new();
    assert_eq!(d.probe(&data), 98, "{} probe score", f.name);

    // read_header
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));
    assert_eq!(ctx.streams.len(), 1, "{} nb_streams", f.name);
    let st = &ctx.streams[0];
    assert_eq!(
        st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
        "{} type",
        f.name
    );
    assert_eq!(st.codecpar.codec_id, f.codec_id, "{} codec", f.name);
    assert_eq!(st.codecpar.codec_tag, f.codec_tag, "{} tag", f.name);
    assert_eq!(
        (st.codecpar.width, st.codecpar.height),
        (64, 48),
        "{} size",
        f.name
    );
    assert_eq!(st.time_base, AVRational::new(1, 25), "{} time_base", f.name);
    assert_eq!(st.nb_frames, 5, "{} nb_frames", f.name);
    assert_eq!(st.duration, 5, "{} duration_ts", f.name);
    // Not set by ivfdec.c: filled by avformat_find_stream_info upstream.
    assert_eq!(st.start_time, AV_NOPTS_VALUE, "{} start_time", f.name);
    assert_eq!(
        st.r_frame_rate,
        AVRational::new(0, 1),
        "{} r_frame_rate",
        f.name
    );
    assert_eq!(
        st.avg_frame_rate,
        AVRational::new(0, 1),
        "{} avg_frame_rate",
        f.name
    );
    assert_eq!(ctx.duration, AV_NOPTS_VALUE, "{} format duration", f.name);
    assert_eq!(ctx.format_name, "ivf", "{} format_name", f.name);
    assert_eq!(ctx.format_long_name, "On2 IVF", "{} long_name", f.name);

    // packets
    let packets = drain(&mut d, &mut ctx, &mut io);
    assert_eq!(packets.len(), f.sizes.len(), "{} packet count", f.name);
    for (i, p) in packets.iter().enumerate() {
        assert_eq!(p.size(), f.sizes[i], "{} pkt {i} size", f.name);
        assert_eq!(p.pts, i as i64, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, i as i64, "{} pkt {i} dts", f.name);
        assert_eq!(p.duration, 1, "{} pkt {i} duration", f.name);
        assert_eq!(p.pos, f.pos[i], "{} pkt {i} pos", f.name);
        assert_eq!(p.stream_index, 0, "{} pkt {i} stream", f.name);
        assert_eq!(
            p.flags & pkt_flag::KEY != 0,
            f.keys[i],
            "{} pkt {i} key",
            f.name
        );
        assert_eq!(p.flags & pkt_flag::CORRUPT, 0, "{} pkt {i} corrupt", f.name);
    }
    // EOF is sticky.
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);

    // remux: byte-identical to the oracle reference (patched frame count).
    let tb = ctx.streams[0].time_base;
    let mut mctx = AVFormatContext::new("out.ivf");
    {
        let st = mctx.new_stream();
        st.codecpar.codec_id = f.codec_id;
        st.codecpar.width = 64;
        st.codecpar.height = 48;
        st.time_base = tb;
    }
    let mut mux = IvfMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in &packets {
        mux.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    let mut bytes = out.into_bytes();
    // Before the patch the placeholder is 0xFFFFFFFF (as in ivfenc.c).
    assert_eq!(
        u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
        u32::MAX
    );
    mux.patch_frame_count(&mut bytes);
    assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 5);
    assert_eq!(mux.frame_cnt, 5);
    assert_eq!(
        bytes,
        ref_data,
        "{}",
        diff_report(f.name, &bytes, &ref_data)
    );

    // The reference itself must still demux identically.
    let mut d2 = IvfDemuxer::new();
    let mut ctx2 = AVFormatContext::new("ref.ivf");
    let mut io2 = MemoryIo::from_slice(&ref_data);
    d2.read_header(&mut ctx2, &mut io2).unwrap();
    let repackets = drain(&mut d2, &mut ctx2, &mut io2);
    assert_eq!(
        repackets.len(),
        packets.len(),
        "{} ref packet count",
        f.name
    );
    for (a, b) in packets.iter().zip(&repackets) {
        assert_eq!(a.data(), b.data(), "{} ref payload", f.name);
        assert_eq!(a.pts, b.pts, "{} ref pts", f.name);
    }
}

#[test]
fn oracle_vp8() {
    check(&FIXTURES[0]);
}

#[test]
fn oracle_vp9() {
    check(&FIXTURES[1]);
}

#[test]
fn oracle_av1() {
    check(&FIXTURES[2]);
}

/// Deterministic LCG for corrupt-input sweeps.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
}

/// Feed arbitrary bytes through the demuxer; must terminate without panics.
fn exercise(data: &[u8]) {
    let mut d = IvfDemuxer::new();
    let mut ctx = AVFormatContext::new("fuzz.ivf");
    let mut io = MemoryIo::from_slice(data);
    if d.read_header(&mut ctx, &mut io).is_err() {
        return;
    }
    let cap = data.len() / 12 + 16;
    for _ in 0..cap {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(_) => {}
            Err(_) => return,
        }
    }
    panic!("corrupt input did not terminate");
}

#[test]
fn corrupt_never_panics() {
    // Probe over every prefix length of a real fixture and arbitrary junk.
    let data = load_hex(FIXTURES[0].hex);
    for n in 0..=data.len().min(64) {
        let _ = IvfDemuxer::probe_bytes(&data[..n]);
    }
    let mut lcg = Lcg(0x5EED_1234);
    for _ in 0..256 {
        let n = (lcg.next() % 128) as usize;
        let junk: Vec<u8> = (0..n).map(|_| lcg.next() as u8).collect();
        let _ = IvfDemuxer::probe_bytes(&junk);
        exercise(&junk);
    }

    // Truncations of every fixture at many lengths.
    for f in FIXTURES {
        let data = load_hex(f.hex);
        let mut cuts: Vec<usize> = (0..=32.min(data.len())).collect();
        cuts.extend((33..data.len()).step_by(97));
        cuts.push(data.len().saturating_sub(1));
        for cut in cuts {
            exercise(&data[..cut]);
        }
        // Single-byte mutations / overwrites with 0x00 and 0xFF.
        for i in (0..data.len()).step_by(53) {
            for v in [0x00u8, 0xFF] {
                let mut m = data.clone();
                m[i] = v;
                exercise(&m);
            }
        }
        // Header field corruption: zero the rate, huge frame sizes.
        let mut m = data.clone();
        m[16..24].fill(0); // time_base den/num = 0
        exercise(&m);
        let mut m = data.clone();
        if m.len() >= 36 {
            m[32..36].copy_from_slice(&u32::MAX.to_le_bytes()); // negative size
        }
        exercise(&m);
        let mut m = data.clone();
        if m.len() >= 36 {
            m[32..36].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes()); // huge size
        }
        exercise(&m);
    }

    // Crafted frame headers: zero-size frame, truncated header, NOPTS pts.
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"DKIF");
    hdr.extend_from_slice(&0u16.to_le_bytes());
    hdr.extend_from_slice(&32u16.to_le_bytes());
    hdr.extend_from_slice(b"VP80");
    hdr.extend_from_slice(&64u16.to_le_bytes());
    hdr.extend_from_slice(&48u16.to_le_bytes());
    hdr.extend_from_slice(&25u32.to_le_bytes());
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&0u32.to_le_bytes());
    for tail in [
        vec![0u8; 12],                                                          // zero size
        vec![4, 0, 0, 0, 0, 0],                                                 // truncated header
        vec![0xFF; 16],                                                         // negative size
        [8u32.to_le_bytes().as_slice(), &[0x10, 1, 2, 3, 4, 5, 6, 7]].concat(), // short payload
        [
            4u32.to_le_bytes().as_slice(),
            &(1u64 << 63).to_le_bytes(),
            &[0x10, 2, 0, 0],
        ]
        .concat(), // NOPTS pts + VP8 key
    ] {
        let mut m = hdr.clone();
        m.extend_from_slice(&tail);
        exercise(&m);
    }
}
