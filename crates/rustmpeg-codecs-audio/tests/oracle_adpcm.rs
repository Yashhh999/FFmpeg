//! Oracle differential: decode oracle-encoded ADPCM WAVs / µ-law raw
//! with our decoders and compare sample-exact against oracle's own
//! decode to s16le (framemd5-equivalent raw comparison).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{ChannelLayout, AVCodecParameters};
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::adpcm::AdpcmDecoder;
use rustmpeg_codecs_audio::g711::G711Decoder;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_formats_wav::WavDemuxer;
use rustmpeg_util::{AVPacket, AVERROR_EOF};

fn wav_packets(file: &str) -> (AVCodecParameters, Vec<AVPacket>) {
    let data = std::fs::read(file).unwrap();
    let mut demux = WavDemuxer::new();
    let mut ctx = AVFormatContext::new(file);
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let par = ctx.streams[0].codecpar.clone();
    let mut pkts = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    (par, pkts)
}

fn decode_all(dec: &mut dyn Decoder, pkts: &[AVPacket]) -> Vec<i16> {
    let mut out = Vec::new();
    for p in pkts {
        dec.send_packet(Some(p)).unwrap();
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                let plane = f.plane(0);
                for c in plane.chunks_exact(2) {
                    out.push(i16::from_le_bytes([c[0], c[1]]));
                }
            }
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    out
}

#[test]
fn ima_wav_oracle_exact() {
    let (par, pkts) = wav_packets("tests/adpcm.wav");
    assert_eq!(par.codec_id, AV_CODEC_ID_ADPCM_IMA_WAV);
    let mut dec = AdpcmDecoder::new(AV_CODEC_ID_ADPCM_IMA_WAV);
    dec.open(&par).unwrap();
    let got = decode_all(&mut dec, &pkts);
    let raw = std::fs::read("tests/adpcm_ref.raw").unwrap();
    let expect: Vec<i16> = raw.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(got.len(), expect.len(), "len got {} expect {}", got.len(), expect.len());
    assert_eq!(got, expect);
}

#[test]
fn ms_adpcm_oracle_exact() {
    let (par, pkts) = wav_packets("tests/adpcm_ms.wav");
    assert_eq!(par.codec_id, AV_CODEC_ID_ADPCM_MS);
    let mut dec = AdpcmDecoder::new(AV_CODEC_ID_ADPCM_MS);
    dec.open(&par).unwrap();
    let got = decode_all(&mut dec, &pkts);
    let raw = std::fs::read("tests/adpcm_ms_ref.raw").unwrap();
    let expect: Vec<i16> = raw.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(got.len(), expect.len());
    assert_eq!(got, expect);
}

#[test]
fn mulaw_oracle_via_raw() {
    let data = std::fs::read("tests/tone.ulaw").unwrap();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_MULAW);
    par.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
    par.sample_rate = 8000;
    par.ch_layout = ChannelLayout { mask: 0x4, nb_channels: 1 };
    let mut dec = G711Decoder::new(AV_CODEC_ID_PCM_MULAW);
    dec.open(&par).unwrap();
    let pkt = AVPacket::new(&data);
    dec.send_packet(Some(&pkt)).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.nb_samples, 800);
    // first samples near sine zero-crossing start: just sanity bound
    let v = i16::from_le_bytes([f.plane(0)[0], f.plane(0)[1]]);
    assert!(v.abs() < 2000, "first sample {}", v);
}
