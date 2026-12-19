//! Oracle batch 13: self-contained `libavcodec` video modules.
//!
//! Two oracle sources, both from FFmpeg release/9.1:
//!
//! - `apv`: real APV access units encoded with `liboapv` through system
//!   ffmpeg 9.1 and reference frames decoded by ffmpeg 9.1 with
//!   `-cpuflags 0`; `packets.bin` is `u32 count`, `count` x `u32 size`, then
//!   the payload blob; `frames.md5` is one MD5 per decoded frame of the
//!   packed visible planes.
//! - `dynamic_hdr_vivid`, `h261_common`, `mpeg12framerate`, `startcode`:
//!   the unmodified upstream C file was compiled locally with gcc and fed
//!   the same inputs as the port; the fixtures hold its complete output
//!   state. These are internal helpers with no ffmpeg-binary surface, so the
//!   compiled upstream implementation is the oracle (the repo convention for
//!   internal functions).
//!
//! The tests never invoke C or ffmpeg.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codecs_video::dynamic_hdr_vivid::{
    dump_dynamic_hdr_vivid, ff_parse_itu_t_t35_to_dynamic_hdr_vivid, AVDynamicHDRVivid,
};
use rustmpeg_codecs_video::h261_common::ff_h261_loop_filter;
use rustmpeg_codecs_video::mpeg12framerate::ff_mpeg12_find_best_frame_rate;
use rustmpeg_codecs_video::startcode::ff_startcode_find_candidate_c;
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF};

fn asset(dir: &str, name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn rd_u32(b: &[u8], o: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
    *o += 4;
    v
}

fn rd_i32(b: &[u8], o: &mut usize) -> i32 {
    rd_u32(b, o) as i32
}

// ------------------------------------------------------- dynamic_hdr_vivid

#[test]
fn dynamic_hdr_vivid_matches_upstream_c() {
    let inp = asset("dynamic_hdr_vivid", "viv_in.bin");
    let outp = asset("dynamic_hdr_vivid", "viv_out.bin");

    let mut oi = 0usize;
    let mut oo = 0usize;
    let n_in = rd_u32(&inp, &mut oi) as usize;
    let n_out = rd_u32(&outp, &mut oo) as usize;
    assert_eq!(n_in, n_out);

    for case in 0..n_in {
        let len = rd_u32(&inp, &mut oi) as usize;
        let data = &inp[oi..oi + len];
        oi += len;

        let mut s = AVDynamicHDRVivid::default();
        let ret = ff_parse_itu_t_t35_to_dynamic_hdr_vivid(&mut s, data, len as i32);
        let mut got = Vec::new();
        dump_dynamic_hdr_vivid(&s, ret, &mut got);

        for (k, g) in got.iter().enumerate() {
            let want = rd_i32(&outp, &mut oo);
            assert_eq!(*g, want, "case {case} field {k}");
        }
    }
    assert_eq!(oi, inp.len());
    assert_eq!(oo, outp.len());
}

#[test]
fn dynamic_hdr_vivid_truncated_never_panics() {
    let inp = asset("dynamic_hdr_vivid", "viv_in.bin");
    let mut oi = 0usize;
    let n_in = rd_u32(&inp, &mut oi) as usize;
    for _ in 0..n_in {
        let len = rd_u32(&inp, &mut oi) as usize;
        let data = &inp[oi..oi + len];
        oi += len;
        for cut in 0..=data.len().min(64) {
            let mut s = AVDynamicHDRVivid::default();
            let _ = ff_parse_itu_t_t35_to_dynamic_hdr_vivid(&mut s, &data[..cut], cut as i32);
        }
        // A size larger than the slice must clamp, not panic.
        let mut s = AVDynamicHDRVivid::default();
        let _ = ff_parse_itu_t_t35_to_dynamic_hdr_vivid(&mut s, data, len as i32 + 100);
    }
}

// ---------------------------------------------------- mpeg12framerate

#[test]
fn mpeg12_framerate_matches_upstream_c() {
    let fx = asset("mpeg12framerate", "mfr.bin");
    let mut o = 0usize;
    let n = rd_u32(&fx, &mut o) as usize;
    for case in 0..n {
        let num = rd_i32(&fx, &mut o);
        let den = rd_i32(&fx, &mut o);
        let nonstandard = rd_i32(&fx, &mut o) != 0;
        let q = AVRational::new(num, den);
        for mpeg2 in [false, true] {
            let want_code = rd_i32(&fx, &mut o);
            let want_n = rd_i32(&fx, &mut o);
            let want_d = rd_i32(&fx, &mut o);
            let mut code = -1;
            let mut en = -1;
            let mut ed = -1;
            if mpeg2 {
                ff_mpeg12_find_best_frame_rate(q, &mut code, Some(&mut en), Some(&mut ed), nonstandard);
            } else {
                ff_mpeg12_find_best_frame_rate(q, &mut code, None, None, nonstandard);
            }
            assert_eq!(
                (code, en, ed),
                (want_code, want_n, want_d),
                "case {case} q={num}/{den} nonstandard={nonstandard} mpeg2={mpeg2}"
            );
        }
    }
    assert_eq!(o, fx.len());
}

// ------------------------------------------------------- h261_common

#[test]
fn h261_loop_filter_matches_upstream_c() {
    let inp = asset("h261_common", "h261_in.bin");
    let outp = asset("h261_common", "h261_out.bin");
    let mut oi = 0usize;
    let mut oo = 0usize;
    let n_in = rd_u32(&inp, &mut oi) as usize;
    let n_out = rd_u32(&outp, &mut oo) as usize;
    assert_eq!(n_in, n_out);
    for case in 0..n_in {
        let mut take_case = |b: &[u8], o: &mut usize| {
            let linesize = rd_i32(b, o) as usize;
            let uvlinesize = rd_i32(b, o) as usize;
            let mtype = rd_i32(b, o);
            let luma_len = linesize * 24;
            let chroma_len = uvlinesize * 12;
            let luma = b[*o..*o + luma_len].to_vec();
            *o += luma_len;
            let cb = b[*o..*o + chroma_len].to_vec();
            *o += chroma_len;
            let cr = b[*o..*o + chroma_len].to_vec();
            *o += chroma_len;
            (linesize, uvlinesize, mtype, luma, cb, cr)
        };
        let (linesize, uvlinesize, mtype, mut luma, mut cb, mut cr) = take_case(&inp, &mut oi);
        let (want_ls, want_uv, want_mt, want_luma, want_cb, want_cr) = take_case(&outp, &mut oo);
        assert_eq!((linesize, uvlinesize, mtype), (want_ls, want_uv, want_mt), "case {case}");
        // The C harness mirrors mpegvideo's picture layout: the luma block
        // starts two lines into the plane (`dest[0]`); chroma at the start.
        let y_off = 2 * linesize;
        ff_h261_loop_filter(
            &mut luma[y_off..],
            &mut cb,
            &mut cr,
            linesize,
            uvlinesize,
            mtype,
        );
        assert_eq!(luma, want_luma, "case {case} luma");
        assert_eq!(cb, want_cb, "case {case} cb");
        assert_eq!(cr, want_cr, "case {case} cr");
    }
    assert_eq!(oi, inp.len());
    assert_eq!(oo, outp.len());
}

#[test]
fn h261_loop_filter_short_planes_never_panic() {
    for len in 0..40 {
        let mut y = vec![0x55u8; len];
        let mut cb = vec![0xAAu8; len / 2];
        let mut cr = vec![0x11u8; len / 3];
        ff_h261_loop_filter(&mut y, &mut cb, &mut cr, 8, 8, 0xFFFF);
    }
}

// ---------------------------------------------------------- startcode

#[test]
fn startcode_find_candidate_matches_upstream_c() {
    let fx = asset("startcode", "sc.bin");
    let mut o = 0usize;
    let n = rd_u32(&fx, &mut o) as usize;
    for case in 0..n {
        let len = rd_u32(&fx, &mut o) as usize;
        let data = &fx[o..o + len];
        o += len;
        let want = rd_i32(&fx, &mut o);
        assert_eq!(ff_startcode_find_candidate_c(data), want, "case {case} len {len}");
    }
    assert_eq!(o, fx.len());
}

// ------------------------------------------------------------------ apv

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_APV;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::apv::ApvDecoder;

fn md5_hex(data: &[u8]) -> String {
    rustmpeg_util::hashes::AvMd5::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// `u32 count`, `count` x `u32 size`, payload blob.
fn split_packets(blob: &[u8]) -> Vec<Vec<u8>> {
    assert!(blob.len() >= 4);
    let count = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    let mut sizes = Vec::with_capacity(count);
    for i in 0..count {
        let o = 4 + 4 * i;
        sizes.push(u32::from_le_bytes(blob[o..o + 4].try_into().unwrap()) as usize);
    }
    let mut off = 4 + 4 * count;
    let mut out = Vec::new();
    for sz in sizes {
        out.push(blob[off..off + sz].to_vec());
        off += sz;
    }
    assert_eq!(off, blob.len());
    out
}

fn apv_meta(tag: &str) -> (usize, usize, String) {
    let txt = String::from_utf8(asset("apv", &format!("{tag}_meta.txt"))).unwrap();
    let (mut w, mut h, mut pix) = (0, 0, String::new());
    for line in txt.lines() {
        if let Some(v) = line.strip_prefix("w ") { w = v.trim().parse().unwrap(); }
        if let Some(v) = line.strip_prefix("h ") { h = v.trim().parse().unwrap(); }
        if let Some(v) = line.strip_prefix("pix ") { pix = v.trim().to_string(); }
    }
    (w, h, pix)
}

/// Packs the visible part of every plane, matching the oracle rawvideo output.
fn pack_frame(f: &AVFrame, planes: &[(usize, usize, usize)]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(p, w, h) in planes {
        let ls = f.linesize[p] as usize;
        let plane = f.plane(p);
        for y in 0..h {
            let row = y * ls;
            out.extend_from_slice(&plane[row..row + w]);
        }
    }
    out
}

fn apv_planes(pix: &str, w: usize, h: usize) -> Vec<(usize, usize, usize)> {
    match pix {
        "yuv422p10le" => vec![(0, w * 2, h), (1, w, h), (2, w, h)],
        "yuv444p10le" => vec![(0, w * 2, h), (1, w * 2, h), (2, w * 2, h)],
        "yuva444p10le" => vec![(0, w * 2, h), (1, w * 2, h), (2, w * 2, h), (3, w * 2, h)],
        other => panic!("unhandled pix fmt {other}"),
    }
}

fn apv_case(tag: &str) {
    let (w, h, pix) = apv_meta(tag);
    let packets = split_packets(&asset("apv", &format!("{tag}_packets.bin")));
    let expected: Vec<String> = String::from_utf8(asset("apv", &format!("{tag}_frames.md5")))
        .unwrap()
        .split_whitespace()
        .map(str::to_owned)
        .collect();

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_APV);
    par.width = w as i32;
    par.height = h as i32;
    let mut dec = ApvDecoder::new();
    dec.open(&par).unwrap();

    let planes = apv_planes(&pix, w, h);
    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            frames.push(pack_frame(&f, &planes));
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);

    assert_eq!(frames.len(), expected.len(), "{tag}: frame count");
    for (i, (frame, want)) in frames.iter().zip(&expected).enumerate() {
        assert_eq!(&md5_hex(frame), want, "{tag}: frame {i} md5");
    }
}

#[test]
fn apv_422_frames_exact() {
    apv_case("apv422");
}

#[test]
fn apv_444_frames_exact() {
    apv_case("apv444");
}

#[test]
fn apv_truncated_never_panics() {
    let packets = split_packets(&asset("apv", "apv422_packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_APV);
    par.width = 64;
    par.height = 48;
    let mut dec = ApvDecoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [0usize, 1, 3, 4, 5, 8, 9, 16, 40, 100, pkt.len() / 2, pkt.len() - 1] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

#[test]
fn apv_garbage_never_panics() {
    let mut state: u32 = 0x0A9B_5EED;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_APV);
    par.width = 64;
    par.height = 48;
    let mut dec = ApvDecoder::new();
    dec.open(&par).unwrap();
    for round in 0..300 {
        let len = (next() % 400) as usize;
        let mut pkt = Vec::with_capacity(len + 4);
        if round % 2 == 0 {
            pkt.extend_from_slice(b"aPv1");
        }
        for _ in 0..len {
            pkt.push((next() >> 24) as u8);
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = dec.receive_frame();
    }
}

#[test]
fn apv_4444_frames_exact() {
    apv_case("apv4444");
}
