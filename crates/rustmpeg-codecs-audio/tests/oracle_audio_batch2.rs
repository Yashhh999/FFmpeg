//! Oracle tests for the batch-2 audio decoders (OSQ, RealAudio Lossless,
//! Micronas SC-4), compared sample-exactly against the system FFmpeg 9.1.
//!
//! Fixture provenance: packets and extradata were demuxed from the upstream
//! FATE samples (`lossless-audio/luckynight-partial.osq` and
//! `lossless-audio/luckynight-partial.rmvb`) and from the samples archive
//! (`A-codecs/Micronas SC4/MI-SC4_example.wav`; the FATE suite carries no
//! SC-4 sample) with `ffprobe -show_packets -show_data`. References were
//! produced with `ffmpeg -cpuflags 0` (scalar C paths, matching these scalar
//! ports). Every fixture is embedded, so the tests need no ffmpeg at run time.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MISC4, AV_CODEC_ID_OSQ, AV_CODEC_ID_RALF};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::misc4::Misc4Decoder;
use rustmpeg_codecs_audio::osq::OsqDecoder;
use rustmpeg_codecs_audio::ralf::RalfDecoder;
use rustmpeg_util::{AVPacket, AVERROR_EOF, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P};

/// Split the length-prefixed packet fixture (`u32le len` + payload).
fn packets(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + 4 <= data.len() {
        let len =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        out.push(&data[pos..pos + len]);
        pos += len;
    }
    out
}

fn i16s(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn assert_exact(got: &[i16], want: &[i16], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: sample count");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        let lo = i.saturating_sub(6);
        let hi = (i + 7).min(got.len());
        panic!(
            "{label}: first diff at sample {i}: got {:?} want {:?}",
            &got[lo..hi],
            &want[lo..hi]
        );
    }
}

/// Interleave the planar s16p output of one frame.
fn interleave(frame: &rustmpeg_util::AVFrame) -> Vec<i16> {
    assert_eq!(frame.format, AV_SAMPLE_FMT_S16P);
    let channels = frame.ch_layout.nb_channels as usize;
    let planes: Vec<Vec<i16>> = (0..channels).map(|c| i16s(frame.plane(c))).collect();
    let mut out = Vec::with_capacity(frame.nb_samples as usize * channels);
    for i in 0..frame.nb_samples as usize {
        for plane in &planes {
            out.push(plane[i]);
        }
    }
    out
}

/// OSQ: the FATE sample `lossless-audio/luckynight-partial.osq`, decoded to
/// s16le by ffmpeg 9.1. 1026 packets of 1024 bytes (the last shorter).
#[test]
fn osq_oracle_sample_exact() {
    let extradata = include_bytes!("osq/extradata.bin");
    let pkts = packets(include_bytes!("osq/pkts.bin"));
    let want = i16s(include_bytes!("osq/ref.s16"));

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_OSQ);
    par.extradata = extradata.to_vec();
    let mut d = OsqDecoder::new();
    d.open(&par).unwrap();

    let mut got = Vec::new();
    for p in &pkts {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
    }
    let _ = d.send_packet(None);
    while let Ok(f) = d.receive_frame() {
        assert!(f.nb_samples > 0 && f.nb_samples <= 256);
        got.extend(interleave(&f));
    }

    assert_exact(&got, &want, "osq");
}

/// Truncated / corrupted OSQ packets and garbage extradata must never panic.
#[test]
fn osq_malformed_never_panics() {
    let extradata = include_bytes!("osq/extradata.bin");
    let pkts = packets(include_bytes!("osq/pkts.bin"));

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_OSQ);
    par.extradata = extradata.to_vec();
    let mut d = OsqDecoder::new();
    d.open(&par).unwrap();
    for p in &pkts[..40] {
        for cut in 0..=p.len() {
            let _ = d.send_packet(Some(&AVPacket::new(&p[..cut])));
            while d.receive_frame().is_ok() {}
        }
        for i in (0..p.len()).step_by(37) {
            let mut q = p.to_vec();
            q[i] ^= 0xA5;
            let _ = d.send_packet(Some(&AVPacket::new(&q)));
            while d.receive_frame().is_ok() {}
        }
    }
    let _ = d.send_packet(None);
    while d.receive_frame().is_ok() {}

    // Every length of junk extradata.
    for len in 0..64usize {
        let mut ex: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(53)).collect();
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_OSQ);
        if len >= 1 {
            ex[0] = 1;
        }
        par.extradata = ex;
        let mut d = OsqDecoder::new();
        let _ = d.open(&par);
    }
}

/// RealAudio Lossless: the FATE sample `lossless-audio/luckynight-partial.rmvb`,
/// decoded to s16le by ffmpeg 9.1. 190 packets; 8192-byte packets are stored
/// and completed by the next packet (the C `has_pkt` scheme).
#[test]
fn ralf_oracle_sample_exact() {
    let extradata = include_bytes!("ralf/extradata.bin");
    let pkts = packets(include_bytes!("ralf/pkts.bin"));
    let want = i16s(include_bytes!("ralf/ref.s16"));

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_RALF);
    par.extradata = extradata.to_vec();
    let mut d = RalfDecoder::new();
    d.open(&par).unwrap();

    let mut got = Vec::new();
    for p in &pkts {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
    }
    let _ = d.send_packet(None);
    while let Ok(f) = d.receive_frame() {
        assert!(f.nb_samples > 0 && f.nb_samples as usize <= 44100);
        got.extend(interleave(&f));
    }

    assert_exact(&got, &want, "ralf");
}

/// Truncated / corrupted RALF packets must never panic.
#[test]
fn ralf_malformed_never_panics() {
    let extradata = include_bytes!("ralf/extradata.bin");
    let pkts = packets(include_bytes!("ralf/pkts.bin"));

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_RALF);
    par.extradata = extradata.to_vec();
    let mut d = RalfDecoder::new();
    d.open(&par).unwrap();
    for p in &pkts[..25] {
        for cut in [0usize, 1, 2, 3, 4, 5, 17, 100, p.len() / 2, p.len().saturating_sub(1)] {
            let cut = cut.min(p.len());
            let _ = d.send_packet(Some(&AVPacket::new(&p[..cut])));
            while d.receive_frame().is_ok() {}
        }
        if p.len() == 8192 {
            // A lone 8192-byte packet is buffered (has_pkt) - complete it with
            // a corrupted follow-up, then with garbage.
            d.send_packet(Some(&AVPacket::new(p))).unwrap();
            let mut q = p.to_vec();
            q[3] ^= 0xFF;
            let _ = d.send_packet(Some(&AVPacket::new(&q)));
            while d.receive_frame().is_ok() {}
        }
        for i in (0..p.len()).step_by(211) {
            let mut q = p.to_vec();
            q[i] ^= 0x5A;
            let _ = d.send_packet(Some(&AVPacket::new(&q)));
            while d.receive_frame().is_ok() {}
        }
    }
    let _ = d.send_packet(None);
    while d.receive_frame().is_ok() {}
}

/// Micronas SC-4: the samples-archive file `A-codecs/Micronas SC4/
/// MI-SC4_example.wav` (8 kHz mono), decoded to s16le by ffmpeg 9.1. The
/// decoder consumes a variable number of frames per packet; packets the
/// decoder rejects are dropped exactly like the ffmpeg CLI does.
#[test]
fn misc4_oracle_sample_exact() {
    let extradata = include_bytes!("misc4/extradata.bin");
    let pkts = packets(include_bytes!("misc4/pkts.bin"));
    let want = i16s(include_bytes!("misc4/ref.s16"));

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_MISC4);
    par.extradata = extradata.to_vec();
    par.sample_rate = 8000;
    par.ch_layout.nb_channels = 1;
    let mut d = Misc4Decoder::new();
    d.open(&par).unwrap();

    for p in &pkts {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
    }
    let _ = d.send_packet(None);

    let mut frames: Vec<Vec<i16>> = Vec::new();
    loop {
        match d.receive_frame() {
            Ok(f) => {
                assert_eq!(f.format, AV_SAMPLE_FMT_S16);
                assert_eq!(f.nb_samples, 58);
                frames.push(i16s(f.plane(0)));
            }
            Err(e) if e == AVERROR_EOF => break,
            // One packet of the sample is rejected by the C decoder too.
            Err(_) => continue,
        }
    }

    // The final packet is truncated (5 bytes left): the C decoder emits a
    // full 58-sample frame whose tail is uninitialized (recycled buffer
    // memory), so only the written prefix is oracle-comparable.
    let written_last = d.last_frame_written();
    let last_len = frames.last().map_or(0, Vec::len);
    let mut pos = 0;
    for (idx, f) in frames.iter().enumerate() {
        let last = idx + 1 == frames.len();
        let n = if last { written_last } else { f.len() };
        assert_eq!(&f[..n], &want[pos..pos + n], "misc4 frame {idx}");
        pos += n;
    }
    assert_eq!(
        pos + (last_len - written_last),
        want.len(),
        "misc4: sample count"
    );
}

/// Truncated / corrupted Micronas SC-4 packets must never panic.
#[test]
fn misc4_malformed_never_panics() {
    let pkts = packets(include_bytes!("misc4/pkts.bin"));
    for channels in [1i32, 2] {
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_MISC4);
        par.sample_rate = 8000;
        par.ch_layout.nb_channels = channels;
        let mut d = Misc4Decoder::new();
        d.open(&par).unwrap();
        for p in &pkts {
            for cut in [0usize, 1, 2, 3, 4, 5, 6, 28, 29, 30, 34, 35, p.len() / 2] {
                let cut = cut.min(p.len());
                let _ = d.send_packet(Some(&AVPacket::new(&p[..cut])));
                while d.receive_frame().is_ok() {}
            }
            for i in (0..p.len()).step_by(97) {
                let mut q = p.to_vec();
                q[i] ^= 0x3C;
                let _ = d.send_packet(Some(&AVPacket::new(&q)));
                while d.receive_frame().is_ok() {}
            }
        }
        let _ = d.send_packet(None);
        while d.receive_frame().is_ok() {}
    }
}
