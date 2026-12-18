//! Oracle tests for the batch-3 audio decoders (Amazing Studio PAF audio,
//! Delphine CIN audio, Sierra VMD audio), compared sample-exactly against
//! the system FFmpeg 9.1.
//!
//! Fixture provenance: audio packets were demuxed from the upstream FATE
//! samples (`paf/hod1-partial.paf`, `delphine-cin/LOGO-partial.CIN`,
//! `vmd/12.vmd`) with `ffprobe -show_packets -show_data` and stored as a
//! length-prefixed stream (`u32le len` + payload). References are the raw
//! decoder output (`ffmpeg -vn -c:a pcm_s16le -f s16le` / `pcm_u8 -f u8`),
//! i.e. the scalar C paths this port matches. Every fixture is embedded, so
//! the tests need no ffmpeg at run time.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_DSICINAUDIO, AV_CODEC_ID_PAF_AUDIO, AV_CODEC_ID_VMDAUDIO,
};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::dsicinaudio::DsicinAudioDecoder;
use rustmpeg_codecs_audio::pafaudio::PafAudioDecoder;
use rustmpeg_codecs_audio::vmdaudio::VmdAudioDecoder;
use rustmpeg_util::{AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_U8, AVPacket};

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

/// Pull all queued frames, concatenating their (interleaved) plane 0.
fn drain(d: &mut impl Decoder) -> Vec<u8> {
    let mut out = Vec::new();
    while let Ok(f) = d.receive_frame() {
        out.extend_from_slice(f.plane(0));
    }
    out
}

fn assert_bytes(got: &[u8], want: &[u8], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: byte count");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        let lo = i.saturating_sub(8);
        let hi = (i + 9).min(got.len());
        panic!(
            "{label}: first diff at byte {i}: got {:?} want {:?}",
            &got[lo..hi],
            &want[lo..hi]
        );
    }
}

fn paf_params() -> AVCodecParameters {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_PAF_AUDIO);
    par.ch_layout = ChannelLayout::from_mask(0x3); // stereo
    par.sample_rate = 22050;
    par
}

fn dsicin_params() -> AVCodecParameters {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DSICINAUDIO);
    par.ch_layout = ChannelLayout::from_mask(0x4); // mono
    par.sample_rate = 22050;
    par.bits_per_coded_sample = 8;
    par
}

fn vmd_params() -> AVCodecParameters {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_VMDAUDIO);
    par.ch_layout = ChannelLayout::from_mask(0x4); // mono
    par.sample_rate = 22050;
    par.block_align = 2205;
    par.bits_per_coded_sample = 8;
    par
}

/// PAF: every 131072-byte packet holds 26 codebook frames of 2205 stereo
/// samples; the trailing bytes of a packet are ignored (as upstream does).
#[test]
fn paf_audio_oracle_sample_exact() {
    let pkts = packets(include_bytes!("pafaudio/pkts.bin"));
    let want = include_bytes!("pafaudio/ref.s16");

    let mut d = PafAudioDecoder::new();
    d.open(&paf_params()).unwrap();

    let mut off = 0;
    for (i, p) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let piece = drain(&mut d);
        assert!(
            off + piece.len() <= want.len(),
            "paf_audio: overrun at packet {i}"
        );
        assert_bytes(
            &piece,
            &want[off..off + piece.len()],
            &format!("paf_audio packet {i}"),
        );
        off += piece.len();
    }
    let _ = d.send_packet(None);
    let tail = drain(&mut d);
    assert_bytes(&tail, &want[off..], "paf_audio flush");
    off += tail.len();
    assert_eq!(off, want.len(), "paf_audio: total bytes");
}

/// Delphine CIN audio: the first packet seeds the delta with one raw sample,
/// every following byte is a table delta (mono s16).
#[test]
fn dsicin_audio_oracle_sample_exact() {
    let pkts = packets(include_bytes!("dsicinaudio/pkts.bin"));
    let want = include_bytes!("dsicinaudio/ref.s16");

    let mut d = DsicinAudioDecoder::new();
    d.open(&dsicin_params()).unwrap();

    let mut off = 0;
    for (i, p) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let piece = drain(&mut d);
        assert!(
            off + piece.len() <= want.len(),
            "dsicin_audio: overrun at packet {i}"
        );
        assert_bytes(
            &piece,
            &want[off..off + piece.len()],
            &format!("dsicin_audio packet {i}"),
        );
        off += piece.len();
    }
    let _ = d.send_packet(None);
    let tail = drain(&mut d);
    assert_bytes(&tail, &want[off..], "dsicin_audio flush");
    off += tail.len();
    assert_eq!(off, want.len(), "dsicin_audio: total bytes");
}

/// Sierra VMD audio: the FATE sample is the 8-bit path (`block_align` 2205,
/// mono); silence chunks expand to 0x80-filled blocks and the initial block
/// carries a popcounted silence mask.
#[test]
fn vmd_audio_oracle_sample_exact() {
    let pkts = packets(include_bytes!("vmdaudio/pkts.bin"));
    let want = include_bytes!("vmdaudio/ref.u8");

    let mut d = VmdAudioDecoder::new();
    d.open(&vmd_params()).unwrap();

    let mut off = 0;
    for (i, p) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let piece = drain(&mut d);
        assert!(
            off + piece.len() <= want.len(),
            "vmd_audio: overrun at packet {i}"
        );
        assert_bytes(
            &piece,
            &want[off..off + piece.len()],
            &format!("vmd_audio packet {i}"),
        );
        off += piece.len();
    }
    let _ = d.send_packet(None);
    let tail = drain(&mut d);
    assert_bytes(&tail, &want[off..], "vmd_audio flush");
    off += tail.len();
    assert_eq!(off, want.len(), "vmd_audio: total bytes");
}

/// Sierra VMD audio, 16-bit DPCM path: `Lighthouse/128.vmd` from the samples
/// archive (mono, `block_align` 2204, `bits_per_coded_sample` 16).
#[test]
fn vmd_audio_16bit_oracle_sample_exact() {
    let pkts = packets(include_bytes!("vmdaudio/pkts16.bin"));
    let want = include_bytes!("vmdaudio/ref16.s16");

    let mut par = vmd_params();
    par.block_align = 2204;
    par.bits_per_coded_sample = 16;
    let mut d = VmdAudioDecoder::new();
    d.open(&par).unwrap();

    let mut off = 0;
    for (i, p) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let piece = drain(&mut d);
        assert!(
            off + piece.len() <= want.len(),
            "vmd_audio_16: overrun at packet {i}"
        );
        assert_bytes(
            &piece,
            &want[off..off + piece.len()],
            &format!("vmd_audio_16 packet {i}"),
        );
        off += piece.len();
    }
    let _ = d.send_packet(None);
    let tail = drain(&mut d);
    assert_bytes(&tail, &want[off..], "vmd_audio_16 flush");
    off += tail.len();
    assert_eq!(off, want.len(), "vmd_audio_16: total bytes");
}

/// Hand-computed KAT for the 16-bit DPCM path (stereo, `block_align` 8):
/// two raw little-endian seeds then table deltas, alternating channels.
#[test]
fn vmd_audio_s16_dpcm_kat() {
    let mut par = vmd_params();
    par.ch_layout = ChannelLayout::from_mask(0x3); // stereo
    par.block_align = 8;
    par.bits_per_coded_sample = 16;
    let mut d = VmdAudioDecoder::new();
    d.open(&par).unwrap();

    let mut pkt = vec![0u8; 16];
    pkt[6] = 1; // BLOCK_TYPE_AUDIO
    pkt.extend_from_slice(&[0x00, 0x01, 0x00, 0xFF]); // seeds: 256, -256
    pkt.extend_from_slice(&[0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08]);
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.format, AV_SAMPLE_FMT_S16);
    assert_eq!(f.nb_samples, 4);
    let got: Vec<i16> = f
        .plane(0)
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    // 256, -256, +8, +16, +32, +48, +64, +80; the payload's final two bytes
    // (0x07, 0x08) are an incomplete chunk and are dropped, as upstream.
    assert_eq!(got, [256, -256, 264, -240, 296, -192, 360, -112]);
}

/// Feed a packet in every truncation / bit-flip variant that matters and make
/// sure nothing panics; decoded frames are simply drained.
fn hammer(d: &mut impl Decoder, pkt: &[u8], stride: usize) {
    let cuts = (0..=pkt.len()).step_by(stride).chain([
        0,
        1,
        2,
        15,
        16,
        17,
        18,
        19,
        20,
        pkt.len().min(21),
        pkt.len(),
    ]);
    for cut in cuts {
        let cut = cut.min(pkt.len());
        let _ = d.send_packet(Some(&AVPacket::new(&pkt[..cut])));
        while d.receive_frame().is_ok() {}
    }
    for i in (0..pkt.len()).step_by(stride.max(1)) {
        let mut q = pkt.to_vec();
        q[i] ^= 0xA5;
        let _ = d.send_packet(Some(&AVPacket::new(&q)));
        while d.receive_frame().is_ok() {}
    }
}

#[test]
fn batch3_malformed_never_panics() {
    // PAF audio: truncate around frame boundaries (4922 bytes).
    let paf = packets(include_bytes!("pafaudio/pkts.bin"));
    let mut d = PafAudioDecoder::new();
    d.open(&paf_params()).unwrap();
    hammer(&mut d, paf[0], 4919);
    for len in [0usize, 1, 2, 4921, 4922, 4923, 9843, 9844, 9845] {
        let _ = d.send_packet(Some(&AVPacket::new(&vec![0x5A; len])));
        while d.receive_frame().is_ok() {}
    }

    // Delphine CIN audio: the first packet toggles the raw-seed state, so
    // hammer both a fresh decoder and one that already saw a packet.
    let cin = packets(include_bytes!("dsicinaudio/pkts.bin"));
    let mut d = DsicinAudioDecoder::new();
    d.open(&dsicin_params()).unwrap();
    hammer(&mut d, cin[1], 97);
    hammer(&mut d, cin[0], 4001);
    let mut d = DsicinAudioDecoder::new();
    d.open(&dsicin_params()).unwrap();
    hammer(&mut d, cin[0], 4001);
    for len in 0..40usize {
        let _ = d.send_packet(Some(&AVPacket::new(&vec![0x33; len])));
        while d.receive_frame().is_ok() {}
    }

    // VMD audio: all four block types, chunk-size boundaries (2205 + 16).
    let vmd = packets(include_bytes!("vmdaudio/pkts.bin"));
    let mut d = VmdAudioDecoder::new();
    d.open(&vmd_params()).unwrap();
    for p in vmd.iter().take(3) {
        hammer(&mut d, p, 617);
    }
    for bt in 0u8..=4 {
        for len in [16usize, 17, 19, 20, 21, 2221, 2222, 4442] {
            let mut p = vec![0u8; len];
            if len > 6 {
                p[6] = bt;
            }
            let _ = d.send_packet(Some(&AVPacket::new(&p)));
            while d.receive_frame().is_ok() {}
        }
    }
    // Invalid block type must be rejected, not panic.
    let mut bad = vec![0u8; 16];
    bad[6] = 0;
    assert!(d.send_packet(Some(&AVPacket::new(&bad))).is_err());

    // VMD audio, 16-bit DPCM path.
    let vmd16 = packets(include_bytes!("vmdaudio/pkts16.bin"));
    let mut par = vmd_params();
    par.block_align = 2204;
    par.bits_per_coded_sample = 16;
    let mut d = VmdAudioDecoder::new();
    d.open(&par).unwrap();
    for p in vmd16.iter().take(3) {
        hammer(&mut d, p, 503);
    }

    // Invalid block align values are rejected at open().
    for align in [0, -1, i32::MAX] {
        let mut par = vmd_params();
        par.block_align = align;
        let mut d = VmdAudioDecoder::new();
        assert!(
            d.open(&par).is_err(),
            "block_align {align} must be rejected"
        );
    }
    // block_align must be a multiple of the channel count.
    let mut par = vmd_params();
    par.ch_layout = ChannelLayout::from_mask(0x3); // stereo
    par.block_align = 3;
    let mut d = VmdAudioDecoder::new();
    assert!(
        d.open(&par).is_err(),
        "odd block_align must be rejected for stereo"
    );
}

/// Sanity-check frame metadata: formats, channel counts, and that the plane
/// length agrees with `nb_samples`.
#[test]
fn batch3_frame_metadata() {
    let mut d = PafAudioDecoder::new();
    d.open(&paf_params()).unwrap();
    d.send_packet(Some(&AVPacket::new(
        &packets(include_bytes!("pafaudio/pkts.bin"))[0],
    )))
    .unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.format, AV_SAMPLE_FMT_S16);
    assert_eq!(f.ch_layout.nb_channels, 2);
    assert_eq!(f.nb_samples, 2205 * 26);
    assert_eq!(f.plane(0).len(), f.nb_samples as usize * 2 * 2);

    let mut d = DsicinAudioDecoder::new();
    d.open(&dsicin_params()).unwrap();
    d.send_packet(Some(&AVPacket::new(
        &packets(include_bytes!("dsicinaudio/pkts.bin"))[0],
    )))
    .unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.format, AV_SAMPLE_FMT_S16);
    assert_eq!(f.ch_layout.nb_channels, 1);
    assert_eq!(f.nb_samples, 88225 - 1);
    assert_eq!(f.plane(0).len(), f.nb_samples as usize * 2);

    let mut d = VmdAudioDecoder::new();
    d.open(&vmd_params()).unwrap();
    d.send_packet(Some(&AVPacket::new(
        &packets(include_bytes!("vmdaudio/pkts.bin"))[1],
    )))
    .unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.format, AV_SAMPLE_FMT_U8);
    assert_eq!(f.ch_layout.nb_channels, 1);
    assert_eq!(f.nb_samples, 2205);
    assert_eq!(f.plane(0).len(), f.nb_samples as usize);
}
