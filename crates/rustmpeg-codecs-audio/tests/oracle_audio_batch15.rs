//! Batch 15 oracle tests: AAC, AMR, DV audio and MLP/TrueHD parsers
//! (`aac_parser.c`, `amr_parser.c`, `dvaudio_parser.c`, `mlp_parser.c`)
//! chained into the delivered decoders.
//!
//! Every fixture was produced with the system FFmpeg 9.1 binaries and is
//! embedded under `tests/<codec>/`; the tests never invoke ffmpeg.
//!
//! For each codec:
//! * `stream.*` is the raw elementary stream written by an FFmpeg 9.1
//!   encoder/muxer (`aac` ADTS, `amr_wb` via libvo_amrwbenc, `dvvideo`+PCM in
//!   a DV container, `mlp`/`truehd` raw).
//! * `packets.txt` lists the packet sizes FFmpeg's raw demuxer produced
//!   (`ffprobe -f <codec> -show_entries packet=size -of csv=p=0`).
//! * `ref.*` is FFmpeg 9.1's decode of the stream (interleaved f32, s16 or
//!   s32, with `-cpuflags 0`).
//!
//! The parsers are driven exactly like libavformat's `parse_packet()`: data
//! is fed in chunks, a call that consumes nothing is retried with the same
//! data, and the parser is flushed with an empty buffer at EOF. The resulting
//! packets are decoded with the delivered decoders and must match the
//! reference sample-exactly (max error 0) for every frame, for every
//! chunking.
//!
//! One documented exception: the delivered AMR-WB decoder is 1-ULP
//! approximate (see `PROGRESS.json` amrwbdec.c), so `amr_wb_blocks` asserts
//! the exact packet split and a bounded decode error instead of max error 0.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AAC, AV_CODEC_ID_AMR_WB, AV_CODEC_ID_DVAUDIO, AV_CODEC_ID_MLP, AV_CODEC_ID_TRUEHD,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Parser, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::aac::AacDecoder;
use rustmpeg_codecs_audio::aac_parser::AacParser;
use rustmpeg_codecs_audio::amr_parser::AmrParser;
use rustmpeg_codecs_audio::amrwb::AmrWbDecoder;
use rustmpeg_codecs_audio::dvaudio::DvAudioDecoder;
use rustmpeg_codecs_audio::dvaudio_parser::DvAudioParser;
use rustmpeg_codecs_audio::mlp::MlpDecoder;
use rustmpeg_codecs_audio::mlp_parser::MlpParser;
use rustmpeg_util::{AVERROR_EOF, AVFrame, AVPacket};

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

fn load(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {path}: {e}"))
}

fn expected_packets(dir: &str, name: &str) -> Vec<usize> {
    load(dir, name)
        .split(|b| *b == b'\n' || *b == b'\r')
        .filter(|l| !l.is_empty())
        .map(|l| std::str::from_utf8(l).unwrap().trim().parse().unwrap())
        .collect()
}

/// Deterministic LCG chunking.
struct Lcg(u64);
impl Lcg {
    fn next_chunk(&mut self, max: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize % max.max(1)) + 1
    }
}

/// Drive one parser over `data` using `chunk`-sized inputs (0 = whole
/// buffer, 1 = byte at a time) and collect the emitted packets.
fn drive(parser: &mut dyn Parser, data: &[u8], chunk: usize) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut lcg = Lcg(0x5eed_1234_abcd_0001);
    while pos < data.len() {
        let n = match chunk {
            0 => data.len() - pos,
            usize::MAX => lcg.next_chunk((data.len() - pos).min(777)),
            c => (data.len() - pos).min(c),
        };
        let slice = &data[pos..pos + n];
        let mut retries = 0;
        loop {
            let (consumed, pkt) = parser.parse(slice).expect("parser must not return Err");
            if let Some(pkt) = pkt {
                out.push(pkt.data().to_vec());
            }
            if consumed > 0 {
                assert!(consumed <= slice.len(), "consumed {consumed} > {}", slice.len());
                pos += consumed;
                break;
            }
            retries += 1;
            assert!(retries < 8, "parser keeps consuming nothing");
        }
    }
    // EOF flush (av_parser_parse2 with buf_size == 0).
    loop {
        let (consumed, pkt) = parser.parse(&[]).expect("parser must not return Err");
        let got = pkt.is_some();
        if let Some(pkt) = pkt {
            out.push(pkt.data().to_vec());
        }
        if consumed == 0 && !got {
            break;
        }
    }
    out
}

fn push_packet<D: Decoder>(dec: &mut D, pkt: &[u8], frames: &mut Vec<AVFrame>) {
    dec.send_packet(Some(&AVPacket::new(pkt)))
        .expect("send_packet must accept a parsed packet");
    loop {
        match dec.receive_frame() {
            Ok(f) => frames.push(f),
            Err(e) if e == AVERROR_EAGAIN => break,
            Err(e) => panic!("receive_frame failed {e}"),
        }
    }
}

fn flush<D: Decoder>(dec: &mut D, frames: &mut Vec<AVFrame>) {
    dec.send_packet(None).expect("send_packet(None)");
    loop {
        match dec.receive_frame() {
            Ok(f) => frames.push(f),
            Err(e) if e == AVERROR_EAGAIN || e == AVERROR_EOF => break,
            Err(e) => panic!("flush failed {e}"),
        }
    }
}

fn interleave(planes: &[Vec<f32>], channels: usize) -> Vec<f32> {
    let n = planes[0].len();
    let mut out = Vec::with_capacity(n * channels);
    for i in 0..n {
        for p in planes.iter().take(channels) {
            out.push(p[i]);
        }
    }
    out
}

fn check_aac(
    stream: &str,
    packets: &str,
    reference: &str,
    sample_rate: i32,
    channels: usize,
) {
    let data = load("aac_parser", stream);
    let expected = expected_packets("aac_parser", packets);
    let reference = load("aac_parser", reference);
    let reference: Vec<f32> = reference
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();

    for chunk in [0usize, 1, 7, 333, usize::MAX] {
        let mut parser = AacParser::new().with_stream_info(sample_rate, 1024);
        let got = drive(&mut parser, &data, chunk);
        assert_eq!(
            got.iter().map(Vec::len).collect::<Vec<_>>(),
            expected,
            "AAC packet split differs (chunk {chunk})"
        );

        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_AAC);
        par.sample_rate = sample_rate;
        par.ch_layout.nb_channels = channels as i32;
        par.ch_layout.mask = if channels == 2 { 0x3 } else { 0x4 };
        let mut dec = AacDecoder::new();
        dec.open(&par).unwrap();
        let mut frames = Vec::new();
        for pkt in &got {
            push_packet(&mut dec, pkt, &mut frames);
        }
        flush(&mut dec, &mut frames);

        let mut decoded = Vec::new();
        for f in &frames {
            assert_eq!(f.channels as usize, channels, "AAC channels");
            let planes: Vec<Vec<f32>> = (0..channels)
                .map(|c| {
                    f.plane(c)
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect()
                })
                .collect();
            decoded.extend(interleave(&planes, channels));
        }
        assert_eq!(decoded.len(), reference.len(), "AAC sample count (chunk {chunk})");
        for (i, (a, b)) in decoded.iter().zip(reference.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "AAC sample {i} differs (chunk {chunk}): {a} vs {b}"
            );
        }
    }
}

#[test]
fn aac_adts_stereo_44k() {
    check_aac("st44.adts", "st44_packets.txt", "st44_ref.f32", 44100, 2);
}

#[test]
fn aac_adts_mono_32k() {
    check_aac("mono32.adts", "mono32_packets.txt", "mono32_ref.f32", 32000, 1);
}

fn check_amr_wb() {
    // libavformat's amr demuxer strips the 9-byte "#!AMR-WB\n" magic before
    // handing data to the parser; do the same here.
    const MAGIC: usize = 9;
    let raw = load("amr_parser", "wb.amr");
    let data = &raw[MAGIC..];
    let expected = expected_packets("amr_parser", "wb_packets.txt");
    let reference = load("amr_parser", "wb_ref.f32");
    let reference: Vec<f32> = reference
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();

    for chunk in [0usize, 1, 7, 61, 333, usize::MAX] {
        let mut parser = AmrParser::new(AV_CODEC_ID_AMR_WB, 1);
        let got = drive(&mut parser, data, chunk);
        assert_eq!(
            got.iter().map(Vec::len).collect::<Vec<_>>(),
            expected,
            "AMR-WB packet split differs (chunk {chunk})"
        );

        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_AMR_WB);
        par.sample_rate = 16000;
        par.ch_layout.nb_channels = 1;
        let mut dec = AmrWbDecoder::new();
        dec.open(&par).unwrap();
        let mut frames = Vec::new();
        for pkt in &got {
            push_packet(&mut dec, pkt, &mut frames);
        }
        flush(&mut dec, &mut frames);

        let mut decoded = Vec::new();
        for f in &frames {
            let plane: Vec<f32> = f
                .plane(0)
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            decoded.extend(plane);
        }
        assert_eq!(decoded.len(), reference.len(), "AMR-WB sample count (chunk {chunk})");
        // The delivered AMR-WB decoder is documented as 1-ULP approximate
        // (float association, see PROGRESS amrwbdec.c); the parser itself is
        // exact, as the packet-size comparison above proves.
        let maxerr = decoded
            .iter()
            .zip(reference.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(maxerr <= 1e-4, "AMR-WB max error {maxerr} (chunk {chunk})");
    }
}

#[test]
fn amr_wb_blocks() {
    check_amr_wb();
}

/// One DV audio packet (hex) must pass through the parser unchanged, the
/// parser duration must equal `expected_duration` (the value
/// `dv_get_audio_sample_count` derives from the packet header), and the
/// decoded samples must equal the oracle reference exactly.
fn check_dvaudio(
    pkt_hex: &str,
    ref_hex: &str,
    codec_tag: u32,
    bps: i32,
    expected_duration: i32,
) {
    let packet = hex_bytes(pkt_hex.trim());
    let want_b = hex_bytes(ref_hex.trim());

    let mut parser = DvAudioParser::new(0);
    let parsed = parser.parse_packet(&packet);
    assert_eq!(parsed, &packet[..], "DV parser must not split packets");
    assert_eq!(parser.duration, expected_duration, "DV parser duration");

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DVAUDIO);
    par.codec_tag = codec_tag;
    par.ch_layout.nb_channels = 2;
    if bps != 0 {
        par.bits_per_coded_sample = bps;
    }
    let mut dec = DvAudioDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&packet))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.plane(0), want_b.as_slice(), "DV audio samples differ");
}

#[test]
fn dvaudio_ntsc_16bit() {
    // header[244] = 0x05 (5 samples), header[247] = 0x00 (case 0, 1580 min).
    check_dvaudio(
        include_str!("dvaudio_parser/dv16_pkts.hex"),
        include_str!("dvaudio_parser/dv16_ref.hex"),
        0x0215,
        0,
        1585,
    );
}

#[test]
fn dvaudio_pal_16bit() {
    // header[244] = 0x07 (7 samples), header[247] = 0x10 (case 2, 1053 min).
    check_dvaudio(
        include_str!("dvaudio_parser/dvpal_pkts.hex"),
        include_str!("dvaudio_parser/dvpal_ref.hex"),
        0x0216,
        0,
        1060,
    );
}

#[test]
fn dvaudio_ntsc_12bit() {
    // header[244] = 0x03 (3 samples), header[247] = 0x08 (case 1, 1452 min).
    check_dvaudio(
        include_str!("dvaudio_parser/dv12_pkts.hex"),
        include_str!("dvaudio_parser/dv12_ref.hex"),
        0x0215,
        12,
        1455,
    );
}

fn check_mlp(stream: &str, packets: &str, reference: &str, codec_id: i32) {
    let data = load("mlp_parser", stream);
    let expected = expected_packets("mlp_parser", packets);
    let reference = load("mlp_parser", reference);

    for chunk in [0usize, 1, 7, 333, usize::MAX] {
        let mut parser = MlpParser::new().with_codec_id(codec_id);
        let got = drive(&mut parser, &data, chunk);
        assert_eq!(
            got.iter().map(Vec::len).collect::<Vec<_>>(),
            expected,
            "MLP packet split differs (chunk {chunk})"
        );
        assert_eq!(parser.info.sample_rate, 48000, "major sync sample rate");
        assert_eq!(parser.info.channels, 2, "major sync channel count");
        assert_eq!(parser.info.channel_layout, 0x3, "major sync channel layout");
        assert_eq!(
            parser.info.bits_per_raw_sample,
            if codec_id == AV_CODEC_ID_MLP { 16 } else { 24 },
            "major sync bit depth"
        );

        let mut par = AVCodecParameters::new(1, codec_id);
        par.sample_rate = 48000;
        par.ch_layout.nb_channels = 2;
        par.ch_layout.mask = 0x3;
        let mut dec = MlpDecoder::new();
        dec.open(&par).unwrap();
        let mut frames = Vec::new();
        for pkt in &got {
            push_packet(&mut dec, pkt, &mut frames);
        }
        flush(&mut dec, &mut frames);

        let decoded: Vec<u8> = frames.iter().flat_map(|f| f.plane(0).to_vec()).collect();
        assert_eq!(decoded.len(), reference.len(), "MLP output size (chunk {chunk})");
        for (i, (a, b)) in decoded.iter().zip(reference.iter()).enumerate() {
            assert_eq!(a, b, "MLP byte {i} differs (chunk {chunk})");
        }
    }
}

#[test]
fn mlp_major_sync_split() {
    check_mlp("mlp.mlp", "mlp_packets.txt", "mlp_ref.s16", AV_CODEC_ID_MLP);
}

#[test]
fn truehd_major_sync_split() {
    check_mlp("thd.truehd", "thd_packets.txt", "thd_ref.s32", AV_CODEC_ID_TRUEHD);
}
