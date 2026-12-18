//! Oracle differential tests for the wave-83 image batch:
//! YLC, RASC and SGA decoders plus the PNG parser.
//!
//! Samples come from the FATE suite (`fate-suite.ffmpeg.org`) and
//! `samples.ffmpeg.org`; reference outputs were produced with system FFmpeg
//! 9.1 (`-cpuflags 0`) by decoding each sample to its native pixel format and
//! writing rawvideo / framemd5:
//! * `tests/ylc/pkt_*.ylc` + `frames.md5` + `frame_*.yuyv422.raw`
//! * `tests/rasc/pkt_*.rasc` + `frame_*.bgr0.raw` (plus
//!   `keep_cursor_skip_frame_*.bgr0.raw` from `-skip_cursor 1`)
//! * `tests/sga/gameover_*` (raw frames), `tests/sga/switcht_*` (packets + MD5)
//! * `tests/png_parser/feed_4x_concat.png` + `.packets` + `frames.rgba.raw`
//!
//! Every codec additionally gets never-panic tests on truncated packets and
//! on random junk.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::hashes::av_md5_digest;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, AVPacket};

fn read_fixture(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

fn md5_hex(data: &[u8]) -> String {
    av_md5_digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Packed rows of plane 0 (`width * bpp` per row) as the rawvideo muxer
/// writes them, optionally followed by the 1024-byte pal8 palette.
fn rawvideo_bytes(f: &AVFrame, bpp: usize, palette: bool) -> Vec<u8> {
    let w = f.width.max(0) as usize;
    let h = f.height.max(0) as usize;
    let ls = f.linesize[0].max(0) as usize;
    let p = f.plane(0);
    let mut out = Vec::with_capacity(w * bpp * h + if palette { 1024 } else { 0 });
    for y in 0..h {
        let start = y * ls;
        let end = start + w * bpp;
        let row = p
            .get(start..end)
            .unwrap_or_else(|| panic!("plane too small for row {y}: len {} need {end}", p.len()));
        out.extend_from_slice(row);
    }
    if palette {
        let pal = f.plane(1);
        out.extend_from_slice(&pal[..1024]);
    }
    out
}

fn open_par<D: Decoder>(dec: &mut D, id: i32, w: i32, h: i32) {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, id);
    par.width = w;
    par.height = h;
    dec.open(&par).unwrap();
}

fn decode_packets<D: Decoder>(
    dec: &mut D,
    id: i32,
    w: i32,
    h: i32,
    pkts: &[Vec<u8>],
) -> Vec<AVFrame> {
    open_par(dec, id, w, h);
    let mut frames = Vec::new();
    for p in pkts {
        dec.send_packet(Some(&AVPacket::new(p))).unwrap();
        frames.push(dec.receive_frame().unwrap());
    }
    frames
}

fn check_md5(what: &str, got: &[u8], want_hex: &str) {
    let got = md5_hex(got);
    assert_eq!(got, want_hex, "{what}: md5 mismatch");
}

fn first_diff(what: &str, got: &[u8], want: &[u8]) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what}: size got={} want={}",
        got.len(),
        want.len()
    );
    if got != want {
        let fd = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
        panic!(
            "{what}: first mismatch at {fd}: got {:02x?} want {:02x?}",
            &got[fd.saturating_sub(4)..(fd + 8).min(got.len())],
            &want[fd.saturating_sub(4)..(fd + 8).min(want.len())]
        );
    }
}

// ---------------------------------------------------------------------- ylc

fn ylc_packets() -> Vec<Vec<u8>> {
    (0..100)
        .map(|i| read_fixture("ylc", &format!("pkt_{i:03}.ylc")))
        .collect()
}

#[test]
fn ylc_decoder_pixel_exact() {
    let want_md5: Vec<String> = String::from_utf8(read_fixture("ylc", "frames.md5"))
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    let pkts = ylc_packets();
    assert_eq!(pkts.len(), want_md5.len());
    let frames = decode_packets(
        &mut rustmpeg_codecs_image::YlcDecoder::new(),
        AV_CODEC_ID_YLC,
        320,
        240,
        &pkts,
    );
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(f.format, AV_PIX_FMT_YUYV422, "frame {i}: pix fmt");
        assert_eq!((f.width, f.height), (320, 240), "frame {i}: dims");
        check_md5(
            &format!("ylc frame {i}"),
            &rawvideo_bytes(f, 2, false),
            &want_md5[i],
        );
    }
    // Full raw reference for the first two frames (byte-exact).
    for i in 0..2 {
        let raw = read_fixture("ylc", &format!("frame_{i:03}.yuyv422.raw"));
        first_diff(
            &format!("ylc frame {i}"),
            &rawvideo_bytes(&frames[i], 2, false),
            &raw,
        );
    }
}

#[test]
fn ylc_decoder_truncated_never_panics() {
    let pkts = ylc_packets();
    for data in [&pkts[0], &pkts[3]] {
        for cut in [
            0usize,
            1,
            4,
            15,
            16,
            17,
            64,
            200,
            600,
            data.len() / 2,
            data.len() - 1,
        ] {
            let cut = cut.min(data.len());
            let mut dec = rustmpeg_codecs_image::YlcDecoder::new();
            open_par(&mut dec, AV_CODEC_ID_YLC, 320, 240);
            let _ = dec.send_packet(Some(&AVPacket::new(&data[..cut])));
            let _ = dec.receive_frame();
        }
    }
    for junk in [
        vec![0u8; 64],
        vec![0xFFu8; 300],
        b"YLC0\x00\x00\x00\x00\x10\x00\x00\x00\x20\x00\x00\x00junk".to_vec(),
    ] {
        let mut dec = rustmpeg_codecs_image::YlcDecoder::new();
        open_par(&mut dec, AV_CODEC_ID_YLC, 32, 32);
        let _ = dec.send_packet(Some(&AVPacket::new(&junk)));
        let _ = dec.receive_frame();
    }
}

// --------------------------------------------------------------------- rasc

/// `AV_PIX_FMT_BGR0` (no named constant in `rustmpeg_util::pixfmt`).
const AV_PIX_FMT_BGR0: i32 = 121;

/// Feed packets through one stateful decoder. `expect[i]` says whether the
/// oracle ffmpeg accepts packet `i` and emits a frame (true) or rejects it
/// (false); accepted frames are compared pixel-exactly, in order, against
/// `ref_base_frame_<n>.bgr0.raw`.
fn check_rasc(base: &str, skip_cursor: bool, ref_base: &str, expect: &[bool]) {
    let mut dec = rustmpeg_codecs_image::RascDecoder::new();
    dec.set_skip_cursor(skip_cursor);
    open_par(&mut dec, AV_CODEC_ID_RASC, 64, 64);
    let mut fi = 0;
    for (i, &ok) in expect.iter().enumerate() {
        let pkt = read_fixture("rasc", &format!("{base}_pkt_{i}.rasc"));
        let r = dec.send_packet(Some(&AVPacket::new(&pkt)));
        if ok {
            r.unwrap_or_else(|e| panic!("{base} pkt {i}: send failed {e}"));
            let f = dec.receive_frame().expect("frame");
            assert_eq!(f.format, AV_PIX_FMT_BGR0, "{base} frame {fi}: pix fmt");
            assert_eq!((f.width, f.height), (64, 64), "{base} frame {fi}: dims");
            let want = read_fixture("rasc", &format!("{ref_base}_frame_{fi}.bgr0.raw"));
            first_diff(
                &format!("rasc {base} frame {fi}"),
                &rawvideo_bytes(&f, 4, false),
                &want,
            );
            fi += 1;
        } else {
            // The oracle rejects this packet (invalid zlib adler32); the port
            // mirrors that and must not emit a frame either.
            assert!(r.is_err(), "{base} pkt {i}: expected an error");
            assert!(
                dec.receive_frame().is_err(),
                "{base} pkt {i}: unexpected frame"
            );
        }
    }
}

#[test]
fn rasc_decoder_pixel_exact() {
    check_rasc("short_dlta", false, "short_dlta", &[true, true]);
    check_rasc("short_mous", false, "short_mous", &[true, true]);

    // keep-cursor: the middle packet has a corrupted zlib adler32 trailer
    // which both zlib and this port reject. After that failure the C decoder
    // reallocated `cursor` (av_fast_malloc frees the old block) and reads
    // uninitialized memory for the last frame, so only the first frame is
    // deterministic with the cursor enabled.
    let mut dec = rustmpeg_codecs_image::RascDecoder::new();
    open_par(&mut dec, AV_CODEC_ID_RASC, 64, 64);
    let pkt0 = read_fixture("rasc", "keep_cursor_pkt_0.rasc");
    dec.send_packet(Some(&AVPacket::new(&pkt0))).unwrap();
    let f0 = dec.receive_frame().unwrap();
    let want0 = read_fixture("rasc", "keep_cursor_frame_0.bgr0.raw");
    first_diff(
        "rasc keep_cursor frame 0",
        &rawvideo_bytes(&f0, 4, false),
        &want0,
    );

    // With the cursor disabled the reference planes are fully deterministic:
    // packet 0 -> frame 0, packet 1 rejected, packet 2 -> frame 1.
    check_rasc(
        "keep_cursor",
        true,
        "keep_cursor_skip",
        &[true, false, true],
    );
}

#[test]
fn rasc_decoder_truncated_never_panics() {
    for base in ["keep_cursor", "short_dlta", "short_mous"] {
        for i in 0..2 {
            let data = read_fixture("rasc", &format!("{base}_pkt_{i}.rasc"));
            for cut in [0usize, 1, 4, 8, 16, 64, 200, data.len() / 2, data.len() - 1] {
                let cut = cut.min(data.len());
                let mut dec = rustmpeg_codecs_image::RascDecoder::new();
                open_par(&mut dec, AV_CODEC_ID_RASC, 64, 64);
                let _ = dec.send_packet(Some(&AVPacket::new(&data[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    for junk in [
        vec![0u8; 64],
        vec![0xFFu8; 512],
        b"KBNDDLTA\xa0\x00\x00\x00".to_vec(),
    ] {
        let mut dec = rustmpeg_codecs_image::RascDecoder::new();
        open_par(&mut dec, AV_CODEC_ID_RASC, 16, 16);
        let _ = dec.send_packet(Some(&AVPacket::new(&junk)));
        let _ = dec.receive_frame();
    }
}

// ---------------------------------------------------------------------- sga

#[test]
fn sga_decoder_pixel_exact() {
    let mut dec = rustmpeg_codecs_image::SgaDecoder::new();
    open_par(&mut dec, AV_CODEC_ID_SGA_VIDEO, 0, 0);
    for i in 0..44 {
        let pkt = read_fixture("sga", &format!("gameover_pkt_{i:03}.sga"));
        dec.send_packet(Some(&AVPacket::new(&pkt)))
            .unwrap_or_else(|e| panic!("gameover pkt {i}: send failed {e}"));
        let f = dec.receive_frame().expect("frame");
        assert_eq!(f.format, AV_PIX_FMT_PAL8, "frame {i}: pix fmt");
        assert_eq!((f.width, f.height), (208, 128), "frame {i}: dims");
        let want = read_fixture("sga", &format!("gameover_frame_{i:03}.pal8.raw"));
        first_diff(
            &format!("sga gameover frame {i}"),
            &rawvideo_bytes(&f, 1, true),
            &want,
        );
    }

    // switcht covers the other palette/LZSS flavours (types 0xCD and 0xC9,
    // PALDATA_FOLLOWS_TILEDATA, 208x144); every frame is checked by MD5.
    let want_md5: Vec<String> = String::from_utf8(read_fixture("sga", "switcht_frames.md5"))
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    let mut dec = rustmpeg_codecs_image::SgaDecoder::new();
    open_par(&mut dec, AV_CODEC_ID_SGA_VIDEO, 0, 0);
    for (i, want) in want_md5.iter().enumerate() {
        let pkt = read_fixture("sga", &format!("switcht_pkt_{i:03}.sga"));
        dec.send_packet(Some(&AVPacket::new(&pkt)))
            .unwrap_or_else(|e| panic!("switcht pkt {i}: send failed {e}"));
        let f = dec.receive_frame().expect("frame");
        assert_eq!(f.format, AV_PIX_FMT_PAL8, "switcht frame {i}: pix fmt");
        assert_eq!((f.width, f.height), (208, 144), "switcht frame {i}: dims");
        check_md5(
            &format!("sga switcht frame {i}"),
            &rawvideo_bytes(&f, 1, true),
            want,
        );
    }
}

#[test]
fn sga_decoder_truncated_never_panics() {
    for i in [0usize, 3, 10, 30] {
        let data = read_fixture("sga", &format!("gameover_pkt_{i:03}.sga"));
        for cut in [
            0usize,
            1,
            8,
            14,
            15,
            32,
            64,
            200,
            data.len() / 2,
            data.len() - 1,
        ] {
            let cut = cut.min(data.len());
            let mut dec = rustmpeg_codecs_image::SgaDecoder::new();
            open_par(&mut dec, AV_CODEC_ID_SGA_VIDEO, 0, 0);
            let _ = dec.send_packet(Some(&AVPacket::new(&data[..cut])));
            let _ = dec.receive_frame();
        }
    }
    for junk in [vec![0u8; 64], vec![0xFFu8; 512], vec![0xE7u8; 400]] {
        let mut dec = rustmpeg_codecs_image::SgaDecoder::new();
        open_par(&mut dec, AV_CODEC_ID_SGA_VIDEO, 0, 0);
        let _ = dec.send_packet(Some(&AVPacket::new(&junk)));
        let _ = dec.receive_frame();
    }
}

// ---------------------------------------------------------------- png parser

/// Drive the parser like libavformat's `parse_packet()`: feed `chunk`-sized
/// slices, retry when a call consumes nothing, flush with an empty buffer.
fn run_parser(
    parser: &mut dyn rustmpeg_codec_core::traits::Parser,
    data: &[u8],
    chunk: usize,
) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let step = if chunk == 0 { data.len().max(1) } else { chunk };
    while pos < data.len() {
        let n = step.min(data.len() - pos);
        let slice = &data[pos..pos + n];
        let mut retries = 0;
        loop {
            let (consumed, pkt) = parser.parse(slice).expect("parser must not return Err");
            if let Some(pkt) = pkt {
                out.push(pkt.data().to_vec());
            }
            if consumed > 0 {
                assert!(
                    consumed <= slice.len(),
                    "consumed {consumed} > {}",
                    slice.len()
                );
                pos += consumed;
                break;
            }
            retries += 1;
            assert!(retries < 8, "parser keeps consuming nothing");
        }
    }
    loop {
        let (consumed, pkt) = parser.parse(&[]).expect("parser must not return Err");
        let got_pkt = pkt.is_some();
        if let Some(pkt) = pkt {
            out.push(pkt.data().to_vec());
        }
        if consumed == 0 && !got_pkt {
            break;
        }
    }
    out
}

fn png_parser_expected() -> Vec<usize> {
    String::from_utf8(read_fixture("png_parser", "feed_4x_concat.packets"))
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse().unwrap())
        .collect()
}

#[test]
fn png_parser_packet_sizes() {
    let data = read_fixture("png_parser", "feed_4x_concat.png");
    let want = png_parser_expected();
    assert_eq!(want.iter().sum::<usize>(), data.len());
    for &chunk in &[0usize, 1, 2, 3, 7, 64, 100, 512, 4096] {
        let mut p = rustmpeg_codecs_image::PngParser::new();
        let got = run_parser(&mut p, &data, chunk);
        let sizes: Vec<usize> = got.iter().map(Vec::len).collect();
        assert_eq!(sizes, want, "chunk={chunk}");
        let mut off = 0usize;
        for (i, pkt) in got.iter().enumerate() {
            assert_eq!(pkt, &data[off..off + want[i]], "chunk={chunk} packet {i}");
            off += want[i];
        }
        assert_eq!(off, data.len());
    }
}

#[test]
fn png_parser_packets_decode_rgba() {
    let data = read_fixture("png_parser", "feed_4x_concat.png");
    let raw = read_fixture("png_parser", "frames.rgba.raw");
    let fs = 20 * 20 * 4;
    let mut p = rustmpeg_codecs_image::PngParser::new();
    let pkts = run_parser(&mut p, &data, 512);
    assert_eq!(pkts.len(), 4);
    for (i, pkt) in pkts.iter().enumerate() {
        let mut dec = rustmpeg_codecs_image::PngDecoder::new();
        open_par(&mut dec, AV_CODEC_ID_PNG, 0, 0);
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_RGBA, "packet {i}: pix fmt");
        first_diff(
            &format!("png parser packet {i}"),
            &rawvideo_bytes(&f, 4, false),
            &raw[i * fs..(i + 1) * fs],
        );
    }
}

#[test]
fn png_parser_never_panics() {
    let data = read_fixture("png_parser", "feed_4x_concat.png");
    for cut in [
        0usize,
        1,
        7,
        8,
        9,
        20,
        100,
        1142,
        1143,
        2000,
        data.len() - 1,
    ] {
        let cut = cut.min(data.len());
        let mut p = rustmpeg_codecs_image::PngParser::new();
        let _ = p.parse(&data[..cut]);
        let _ = p.parse(&[]);
    }
    for junk in [
        vec![0u8; 64],
        vec![0xFFu8; 512],
        b"\x89PNG\r\n\x1a\n\xff\xff\xff\xffIEND".to_vec(),
    ] {
        let mut p = rustmpeg_codecs_image::PngParser::new();
        let _ = p.parse(&junk);
        let _ = p.parse(&junk);
        let _ = p.parse(&[]);
    }
}
