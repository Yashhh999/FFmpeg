//! Oracle differential for the DSD encoder: encode the embedded raw DSD
//! fixture with our encoder and compare byte-for-byte with the payloads
//! produced by system ffmpeg 9.1 `-c:a dsd_msbf` (generated offline; this
//! test needs no ffmpeg).
//!
//! The fixture is 2048 pseudo-random DSD bytes (1024 samples/ch, stereo).
//! ffmpeg was run as
//! `ffmpeg -request_sample_fmt dsd -i dsd.wsd -map 0:a -c:a dsd_msbf -f data out.bin`
//! (a WSD container carrying the same bytes); its framemd5 output shows the
//! two 1024-byte packets hash to C24DA678BAA0FA286F82DFDA26C36A06 and
//! D9C99449794D06A3E654A2A03D3A577B, i.e. exactly the input bytes - the
//! upstream encoder is a passthrough copy.
//!
//! `dsd_lsbf` has no encoder in FFmpeg 9.1 (only the decoder exists), so its
//! byte order conversion is verified by round-tripping through our decoder
//! instead.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder, Encoder};
use rustmpeg_codecs_audio::dsd::{DsdDecoder, DsdEncoder};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket};

fn params(codec_id: i32, channels: i32) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(1, codec_id);
    par.format = rustmpeg_util::AV_SAMPLE_FMT_DSD;
    par.sample_rate = 2822400;
    par.ch_layout = ChannelLayout { mask: 0x3, nb_channels: channels };
    par
}

fn frame(data: &[u8], n: usize, channels: i32) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = rustmpeg_util::AV_SAMPLE_FMT_DSD;
    f.nb_samples = n as i32;
    f.channels = channels;
    f.sample_rate = 2822400;
    f.buf[0] = Some(AVBuffer::from_bytes(data));
    f.linesize[0] = data.len() as i32;
    f
}

/// Feed `input` in `chunk` samples-per-channel pieces, concatenate packets.
fn encode_all(enc: &mut DsdEncoder, input: &[u8], channels: usize, chunk: usize) -> Vec<u8> {
    let total = input.len() / channels;
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < total {
        let n = (total - pos).min(chunk);
        let piece = &input[pos * channels..(pos + n) * channels];
        enc.send_frame(Some(&frame(piece, n, channels as i32))).unwrap();
        out.extend_from_slice(enc.receive_packet().unwrap().data());
        pos += n;
    }
    out
}

#[test]
fn dsd_msbf_byte_exact() {
    let input = include_bytes!("dsdenc_msbf_st_1024.in");
    let reference = include_bytes!("dsdenc_msbf_st_1024.ref");
    let mut enc = DsdEncoder::new(AV_CODEC_ID_DSD_MSBF);
    enc.open(&params(AV_CODEC_ID_DSD_MSBF, 2)).unwrap();
    assert_eq!(enc.block_align(), 2);
    assert_eq!(enc.bit_rate(), 8 * 2 * 2822400);
    let got = encode_all(&mut enc, input, 2, 512);
    assert_eq!(got, reference, "dsd_msbf encoder output differs from ffmpeg");
    assert_eq!(got, input, "upstream dsd_msbf encoder is a passthrough");
}

/// Every codec id must round-trip through the matching decoder.
#[test]
fn dsd_encode_decode_roundtrip() {
    let input = include_bytes!("dsdenc_msbf_st_1024.in");
    for codec_id in [
        AV_CODEC_ID_DSD_MSBF,
        AV_CODEC_ID_DSD_LSBF,
        AV_CODEC_ID_DSD_MSBF_PLANAR,
        AV_CODEC_ID_DSD_LSBF_PLANAR,
    ] {
        let mut enc = DsdEncoder::new(codec_id);
        enc.open(&params(codec_id, 2)).unwrap();
        let encoded = encode_all(&mut enc, input, 2, 400); // odd chunk size
        assert_eq!(encoded.len(), input.len());

        let mut dec = DsdDecoder::new();
        dec.open(&params(codec_id, 2)).unwrap();
        let mut decoded = Vec::new();
        for pkt in encoded.chunks(800) {
            dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
            let f = dec.receive_frame().unwrap();
            decoded.extend_from_slice(f.plane(0));
        }
        assert_eq!(decoded, input, "codec {codec_id} roundtrip");
    }
}

#[test]
fn dsd_lsbf_is_bit_reversed() {
    let input = include_bytes!("dsdenc_msbf_st_1024.in");
    let mut enc = DsdEncoder::new(AV_CODEC_ID_DSD_LSBF);
    enc.open(&params(AV_CODEC_ID_DSD_LSBF, 2)).unwrap();
    let got = encode_all(&mut enc, input, 2, 1024);
    for (a, b) in got.iter().zip(input.iter()) {
        assert_eq!(*a, b.reverse_bits());
    }
}

#[test]
fn dsd_encoder_rejects_bad_params() {
    let mut enc = DsdEncoder::new(AV_CODEC_ID_DSD_MSBF);
    let mut par = params(AV_CODEC_ID_DSD_MSBF, 0);
    assert!(enc.open(&par).is_err());
    par = params(AV_CODEC_ID_DSD_MSBF, 2);
    par.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
    assert!(enc.open(&par).is_err());
}
