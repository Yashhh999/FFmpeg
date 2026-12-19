//! Oracle tests for the MPEG-PS muxer (port of `libavformat/mpegenc.c`).
//!
//! The reference fixtures under `tests/fixtures/` were produced with the
//! system ffmpeg 9.1 from `oracle_mpeg2_mp2.mpg`:
//!
//! ```text
//! ffmpeg -copyts -avoid_negative_ts disabled -i oracle_mpeg2_mp2.mpg -c copy \
//!        -muxrate 1000000 -preload 0 -max_delay 0 -f {mpeg,vob,svcd,dvd} \
//!        oracle_mux_{mpeg1.mpg,vob.vob,svcd.mpg,dvd.vob}
//! ```
//!
//! Each reference is a fixed point of demux -> mux with the same options
//! (re-muxing it reproduces it byte for byte), so the test demuxes the
//! embedded reference with `MpegPsDemuxer`, feeds the packets to
//! `MpegPsMuxer` in interleaved (DTS-sorted) order, and requires
//! byte-identical output.
//!
//! The oracle demuxer exposes `AV_PKT_DATA_CPB_PROPERTIES` (max bitrate 0,
//! buffer size 81920, from the MPEG-2 sequence header's VBV size) on the video
//! stream; this core's `AVCodecParameters` has no coded side data, so the
//! value is handed to the muxer through `set_cpb_properties` exactly as
//! upstream's `mpeg_mux_init` would read it.

use std::path::Path;

use rustmpeg_format_core::avio::{AvioWrite, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_mpegps::{CpbProperties, MpegPsDemuxer, MpegPsMuxKind, MpegPsMuxer};
use rustmpeg_util::{AVERROR_EOF, AVPacket};

fn fixture(name: &str) -> Vec<u8> {
    let p = Path::new("tests/fixtures").join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

/// Demux a whole fixture, returning the context and every packet.
fn demux_all(data: &[u8]) -> (AVFormatContext, Vec<AVPacket>) {
    let mut demux = MpegPsDemuxer::new();
    let mut ctx = AVFormatContext::new("test.mpg");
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

/// Mux packets into a byte buffer.
fn mux_packets(
    ctx: &AVFormatContext,
    pkts: &[AVPacket],
    configure: impl Fn(&mut MpegPsMuxer),
) -> Vec<u8> {
    let mut mux = MpegPsMuxer::new();
    configure(&mut mux);
    let mut octx = AVFormatContext::new("out.mpg");
    octx.streams = ctx.streams.clone();
    let mut io = MemoryIo::new_writable();
    OutputFormat::write_header(&mut mux, &mut octx, &mut io).expect("write_header");
    for p in pkts {
        OutputFormat::write_packet(&mut mux, &mut octx, &mut io, p).expect("write_packet");
    }
    OutputFormat::write_trailer(&mut mux, &mut octx, &mut io).expect("write_trailer");
    let _ = io.avio_flush();
    io.into_bytes()
}

/// Mirror ffmpeg CLI stream selection without `-copy_unknown`: drop
/// streams whose media type the output muxer cannot accept (data/unknown
/// streams) and renumber the packet stream indices.
fn drop_unknown_streams(ctx: &mut AVFormatContext, pkts: &mut Vec<AVPacket>) {
    use rustmpeg_format_core::format::media_type as mt;
    let keep: Vec<usize> = (0..ctx.streams.len())
        .filter(|&i| {
            let t = ctx.streams[i].codecpar.codec_type;
            t == mt::VIDEO || t == mt::AUDIO || t == mt::SUBTITLE
        })
        .collect();
    if keep.len() == ctx.streams.len() {
        return;
    }
    let mut remap = vec![usize::MAX; ctx.streams.len()];
    for (new, &old) in keep.iter().enumerate() {
        remap[old] = new;
    }
    ctx.streams = keep.iter().map(|&i| ctx.streams[i].clone()).collect();
    pkts.retain(|p| remap[p.stream_index as usize] != usize::MAX);
    for p in pkts.iter_mut() {
        p.stream_index = remap[p.stream_index as usize] as i32;
    }
}

fn diff_report(ours: &[u8], reference: &[u8], pack_size: usize) -> String {
    let n = ours.len().min(reference.len());
    let first = (0..n).find(|&i| ours[i] != reference[i]);
    let mut s = format!(
        "ours {} bytes, reference {} bytes, first diff {:?}\n",
        ours.len(),
        reference.len(),
        first
    );
    if let Some(first) = first {
        let pack = first / pack_size;
        let lo = pack * pack_size;
        let hi = (lo + pack_size).min(n);
        s.push_str(&format!(
            "pack {pack}: ours     {}\n",
            hex(&ours[lo..hi.min(ours.len())])
        ));
        s.push_str(&format!(
            "pack {pack}: reference {}\n",
            hex(&reference[lo..hi])
        ));
    }
    s
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// The oracle's stream/codec configuration for the embedded reference:
/// CPB properties of the video stream (see module docs).
fn configure_common(m: &mut MpegPsMuxer) {
    m.set_mux_rate(1_000_000);
    m.set_preload(0);
    m.set_max_delay(0);
    m.set_avoid_negative_ts(false);
    m.set_cpb_properties(
        0,
        Some(CpbProperties {
            max_bitrate: 0,
            buffer_size: 81920,
        }),
    );
}

fn assert_byte_identical(name: &str, kind: MpegPsMuxKind, configure: impl Fn(&mut MpegPsMuxer)) {
    let reference = fixture(name);
    let (mut ctx, mut pkts) = demux_all(&reference);
    assert!(!pkts.is_empty(), "{name}: no packets demuxed");

    // ffmpeg CLI drops streams the muxer cannot handle unless
    // `-copy_unknown` is given; the DVD reference exposes a NAV data
    // stream (PRIVATE_STREAM_2 / AV_CODEC_ID_DVD_NAV) that
    // mpegenc rejects with EINVAL, so the CLI never passes it on.
    drop_unknown_streams(&mut ctx, &mut pkts);

    // The ffmpeg CLI interleaves packets by DTS before calling the muxer;
    // interleave_compare_dts() breaks ties by the lower stream index first.
    pkts.sort_by_key(|p| (p.dts, p.stream_index));

    let ours = mux_packets(&ctx, &pkts, |m| {
        *m = MpegPsMuxer::with_kind(kind);
        configure_common(m);
        configure(m);
    });

    let pack_size = 2048;
    assert_eq!(
        ours.len(),
        reference.len(),
        "{name}: length differs\n{}",
        diff_report(&ours, &reference, pack_size)
    );
    if ours != reference {
        let n = ours.len().min(reference.len());
        let first = (0..n).find(|&i| ours[i] != reference[i]).unwrap_or(0);
        panic!(
            "{name}: not byte-identical at byte {first} ({} differing bytes)\n{}",
            (0..n).filter(|&i| ours[i] != reference[i]).count(),
            diff_report(&ours, &reference, pack_size)
        );
    }
}

#[test]
fn mux_remux_mpeg1_system() {
    assert_byte_identical("oracle_mux_mpeg1.mpg", MpegPsMuxKind::Mpeg1System, |_| {});
}

#[test]
fn mux_remux_vob() {
    assert_byte_identical("oracle_mux_vob.vob", MpegPsMuxKind::Vob, |_| {});
}

#[test]
fn mux_remux_svcd() {
    assert_byte_identical("oracle_mux_svcd.mpg", MpegPsMuxKind::Svcd, |_| {});
}

#[test]
fn mux_remux_vob_ac3() {
    // AC-3 goes through the PRIVATE_STREAM_1 path (nb_frames + trailer size).
    assert_byte_identical("oracle_mux_ac3_vob.vob", MpegPsMuxKind::Vob, |_| {});
}

#[test]
fn mux_remux_dvd() {
    assert_byte_identical("oracle_mux_dvd.vob", MpegPsMuxKind::Dvd, |_| {});
}

/// Our muxed output demuxes back to the same packet list as the reference.
#[test]
fn muxed_output_demuxes_like_reference() {
    let reference = fixture("oracle_mux_vob.vob");
    let (ctx, mut pkts) = demux_all(&reference);
    pkts.sort_by_key(|p| (p.dts, p.stream_index));
    let ours = mux_packets(&ctx, &pkts, |m| {
        *m = MpegPsMuxer::new_vob();
        configure_common(m);
    });

    let (rctx, rpkts) = demux_all(&reference);
    let (octx, opkts) = demux_all(&ours);
    assert_eq!(octx.streams.len(), rctx.streams.len());
    for (a, b) in octx.streams.iter().zip(rctx.streams.iter()) {
        assert_eq!(a.codecpar.codec_id, b.codecpar.codec_id);
        assert_eq!(a.codecpar.codec_type, b.codecpar.codec_type);
        assert_eq!(a.id, b.id);
    }
    assert_eq!(opkts.len(), rpkts.len(), "packet count");
    for (i, (a, b)) in opkts.iter().zip(rpkts.iter()).enumerate() {
        assert_eq!(a.stream_index, b.stream_index, "pkt {i} stream");
        assert_eq!(a.pts, b.pts, "pkt {i} pts");
        assert_eq!(a.dts, b.dts, "pkt {i} dts");
        assert_eq!(a.data(), b.data(), "pkt {i} payload");
    }
}
