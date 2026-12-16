//! Oracle differential for the ADPCM encoders: encode the embedded PCM
//! fixtures with our encoder and compare byte-for-byte with packets produced
//! by system ffmpeg 9.1 (generated offline; this test needs no ffmpeg).
//!
//! Fixtures were produced with `-block_size 32` (IMA WAV/MS/Yamaha) and the
//! default 34-byte-per-channel block for IMA QT, from a 440 Hz sine (mono) /
//! 440+660 Hz dual sine (stereo) at 8 kHz.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder, Encoder};
use rustmpeg_codecs_audio::adpcm::{AdpcmDecoder, AdpcmEncoder};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P};

fn hex(s: &str) -> Vec<u8> {
    let s: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    s.chunks_exact(2)
        .map(|c| {
            let d = |b: u8| (b as char).to_digit(16).unwrap() as u8;
            (d(c[0]) << 4) | d(c[1])
        })
        .collect()
}

fn s16(s: &str) -> Vec<i16> {
    hex(s).chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect()
}

/// Build an S16P frame (one plane per channel) from interleaved samples.
fn frame_s16p(samples: &[i16], channels: usize) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_S16P;
    f.nb_samples = (samples.len() / channels) as i32;
    f.channels = channels as i32;
    f.sample_rate = 8000;
    for ch in 0..channels {
        let plane: Vec<u8> = samples
            .iter()
            .skip(ch)
            .step_by(channels)
            .flat_map(|s| s.to_le_bytes())
            .collect();
        f.linesize[ch] = plane.len() as i32;
        f.buf[ch] = Some(AVBuffer::from_bytes(&plane));
    }
    f
}

/// Build an interleaved S16 frame.
fn frame_s16(samples: &[i16], channels: usize) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_S16;
    f.nb_samples = (samples.len() / channels) as i32;
    f.channels = channels as i32;
    f.sample_rate = 8000;
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    f.linesize[0] = bytes.len() as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(&bytes));
    f
}

fn params(codec: i32, channels: usize, block_align: i32) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, codec);
    par.format = AV_SAMPLE_FMT_S16;
    par.sample_rate = 8000;
    par.block_align = block_align;
    par.ch_layout = ChannelLayout { mask: if channels == 1 { 0x4 } else { 0x3 }, nb_channels: channels as i32 };
    par
}

fn encode(enc: &mut AdpcmEncoder, frame: &AVFrame) -> Vec<u8> {
    enc.send_frame(Some(frame)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    pkt.data().to_vec()
}

fn decode(dec: &mut AdpcmDecoder, par: &AVCodecParameters, data: &[u8]) -> Vec<i16> {
    dec.open(par).unwrap();
    dec.send_packet(Some(&AVPacket::new(data))).unwrap();
    let f = dec.receive_frame().unwrap();
    let plane = f.plane(0);
    plane.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect()
}

fn max_err(a: &[i16], b: &[i16]) -> i32 {
    a.iter().zip(b).map(|(x, y)| (*x as i32 - *y as i32).abs()).max().unwrap_or(0)
}

/// Encoder output must equal ffmpeg's packet bytes.
fn check_enc(
    codec: i32,
    block: i32,
    pcm_hex: &str,
    expect_hex: &str,
    channels: usize,
    planar: bool,
) -> (Vec<i16>, Vec<u8>) {
    let pcm = s16(pcm_hex);
    let frame = if planar { frame_s16p(&pcm, channels) } else { frame_s16(&pcm, channels) };
    let par = params(codec, channels, block);
    let mut enc = AdpcmEncoder::new(codec);
    enc.set_block_size(block);
    enc.open(&par).unwrap();
    let got = encode(&mut enc, &frame);
    let expect = hex(expect_hex);
    assert_eq!(
        got, expect,
        "encoder output mismatch for codec {codec}:\n got {got:02x?}\n exp {expect:02x?}"
    );
    (pcm, got)
}

#[test]
fn ima_wav_mono_byte_exact() {
    let (pcm, enc) = check_enc(
        AV_CODEC_ID_ADPCM_IMA_WAV,
        32,
        "00006b05320ac50db60fcd0f050e940ae40581000ffb33f67ff264f021f0bff10cf5a6f9fffe760466093b0d7e0fed0f7a0e500bd006820106fc03f70ff3a4f009f051f157f4bdf8fefd7d039208a40c370ffd0fe00e000cb507810201fddcf7adf3f3f001f0f3f0acf3dbf700fd8002b407",
        "00000000777777a7acab0a3145332290bcbeba893045331391dbbcac8a204424",
        1,
        true,
    );
    // sanity roundtrip through our decoder
    let par = params(AV_CODEC_ID_ADPCM_IMA_WAV, 1, 32);
    let dec = decode(&mut AdpcmDecoder::new(AV_CODEC_ID_ADPCM_IMA_WAV), &par, &enc);
    assert_eq!(dec.len(), pcm.len());
    assert!(max_err(&dec, &pcm) < 4096, "maxerr {}", max_err(&dec, &pcm));
}

#[test]
fn ima_wav_stereo_byte_exact() {
    let (pcm, enc) = check_enc(
        AV_CODEC_ID_ADPCM_IMA_WAV,
        32,
        "00000000020daf0c7a1809160d219919b8256f16ed25600da621ce00651905f4230e63ea35016ee622f431e977e8f2f194df64fe86da430be7d92c15c9dd8519b7e52a17c0f0b80e97fd6902b70a77f592164aebc31f8ee6322581e83b26a1f0bf22cbfc",
        "0000000000000000777777277777b7ffdfaa0921af53239244331390dbbb1a53",
        2,
        true,
    );
    let par = params(AV_CODEC_ID_ADPCM_IMA_WAV, 2, 32);
    let dec = decode(&mut AdpcmDecoder::new(AV_CODEC_ID_ADPCM_IMA_WAV), &par, &enc);
    assert_eq!(dec.len(), pcm.len() / 2);
}

#[test]
fn ima_qt_mono_byte_exact() {
    let (pcm, enc) = check_enc(
        AV_CODEC_ID_ADPCM_IMA_QT,
        1024,
        "00006b05320ac50db60fcd0f050e940ae40581000ffb33f67ff264f021f0bff10cf5a6f9fffe760466093b0d7e0fed0f7a0e500bd006820106fc03f70ff3a4f009f051f157f4bdf8fefd7d039208a40c370ffd0fe00e000cb507810201fddcf7adf3f3f001f0f3f0acf3dbf700fd8002b407ff0bdf0efd0f370fa40c93087d03",
        "000070777777cabaaa1053342302c9ebab9b0853343311b9cdcbaa0842443211a8cc",
        1,
        true,
    );
    let par = params(AV_CODEC_ID_ADPCM_IMA_QT, 1, 34);
    let dec = decode(&mut AdpcmDecoder::new(AV_CODEC_ID_ADPCM_IMA_QT), &par, &enc);
    assert_eq!(dec.len(), pcm.len());
    assert!(max_err(&dec, &pcm) < 4096, "maxerr {}", max_err(&dec, &pcm));
}

#[test]
fn ima_qt_stereo_byte_exact() {
    let (pcm, enc) = check_enc(
        AV_CODEC_ID_ADPCM_IMA_QT,
        1024,
        "00000000020daf0c7a1809160d219919b8256f16ed25600da621ce00651905f4230e63ea35016ee622f431e977e8f2f194df64fe86da430be7d92c15c9dd8519b7e52a17c0f0b80e97fd6902b70a77f592164aebc31f8ee6322581e83b26a1f0bf22cbfc271bcc095a103a149d03581973f6cd176aea0210efe0010420dbf3f6add946ecc2dcc8e602e4eae791ee60ef30fb34fb60084b0893143413581e11198524591862263b11b4239605ce1c79f8801257ed02061be7cef86be774ec2fee6ae2a2f9dfdbc1069ad91a12dfdbb1186ae2cc1874ec6212cef82407020606fa80127aeece1c88e7b42304e7622611ed852417f8581e31059314ee1060083818",
        "000070777777f2ad9a1042343301b9ddab9b0853343302a9bebc9b1952532302a8cc0000707777fbff3a3522b9bdab314522b8cc9b203513b0bd9c205313a0cc9b284422",
        2,
        true,
    );
    let par = params(AV_CODEC_ID_ADPCM_IMA_QT, 2, 68);
    let dec = decode(&mut AdpcmDecoder::new(AV_CODEC_ID_ADPCM_IMA_QT), &par, &enc);
    assert_eq!(dec.len(), pcm.len() / 2);
}

#[test]
fn ms_mono_byte_exact() {
    let (pcm, enc) = check_enc(
        AV_CODEC_ID_ADPCM_MS,
        32,
        "00006b05320ac50db60fcd0f050e940ae40581000ffb33f67ff264f021f0bff10cf5a6f9fffe760466093b0d7e0fed0f7a0e500bd006820106fc03f70ff3a4f009f051f157f4bdf8fefd7d039208a40c370ffd0fe00e000cb507810201fddcf7adf3f3f001f0f3f0",
        "0010006b0500007777ffdcddde0236343220fdbcddde0136343221fdbdbeeef1",
        1,
        false,
    );
    let par = params(AV_CODEC_ID_ADPCM_MS, 1, 32);
    let dec = decode(&mut AdpcmDecoder::new(AV_CODEC_ID_ADPCM_MS), &par, &enc);
    assert_eq!(dec.len(), pcm.len());
    assert!(max_err(&dec, &pcm) < 2048, "maxerr {}", max_err(&dec, &pcm));
}

#[test]
fn ms_stereo_byte_exact() {
    let (pcm, enc) = check_enc(
        AV_CODEC_ID_ADPCM_MS,
        32,
        "00000000020daf0c7a1809160d219919b8256f16ed25600da621ce00651905f4230e63ea35016ee622f431e977e8f2f194df64fe86da430be7d92c15c9dd8519b7e52a17c0f0b80e97fd6902b70a77f5",
        "000010001000020daf0c000000007777777c58eacfcfd0d2d4f2f3214f4d4c3c",
        2,
        false,
    );
    let par = params(AV_CODEC_ID_ADPCM_MS, 2, 32);
    let dec = decode(&mut AdpcmDecoder::new(AV_CODEC_ID_ADPCM_MS), &par, &enc);
    assert_eq!(dec.len(), pcm.len() / 2);
}

#[test]
fn yamaha_mono_byte_exact() {
    let (_pcm, _enc) = check_enc(
        AV_CODEC_ID_ADPCM_YAMAHA,
        32,
        "00006b05320ac50db60fcd0f050e940ae40581000ffb33f67ff264f021f0bff10cf5a6f9fffe760466093b0d7e0fed0f7a0e500bd006820106fc03f70ff3a4f009f051f157f4bdf8fefd7d039208a40c370ffd0fe00e000cb507810201fddcf7adf3f3f001f0f3f0acf3dbf700fd8002b407ff0bdf0efd0f370fa40c93087d03",
        "707784a8cabb9a1863432202b9bdad9a0042342401b8ccbcaa1852433312a9cd",
        1,
        false,
    );
}

#[test]
fn yamaha_stereo_byte_exact() {
    let (_pcm, _enc) = check_enc(
        AV_CODEC_ID_ADPCM_YAMAHA,
        32,
        "00000000020daf0c7a1809160d219919b8256f16ed25600da621ce00651905f4230e63ea35016ee622f431e977e8f2f194df64fe86da430be7d92c15c9dd8519b7e52a17c0f0b80e97fd6902b70a77f592164aebc31f8ee6322581e83b26a1f0bf22cbfc271bcc095a103a149d03581973f6cd176aea0210efe0010420dbf3f6",
        "007777777794b9c9aa8c0a2b5a39280183a5d4b3a3920120593b3d1c8baceaa9",
        2,
        false,
    );
}

#[test]
fn unsupported_codec_rejected() {
    let mut enc = AdpcmEncoder::new(AV_CODEC_ID_ADPCM_G722);
    let par = params(AV_CODEC_ID_ADPCM_G722, 1, 0);
    enc.open(&par).unwrap();
    let frame = frame_s16(&[0i16; 64], 1);
    assert!(enc.send_frame(Some(&frame)).is_err());
}

#[test]
fn multi_frame_state_continuity() {
    // Two consecutive identical 57-sample IMA WAV frames: the second packet
    // must equal ffmpeg's second packet (state carries over, no per-frame
    // reset). First packet is the same as the single-frame fixture.
    let pcm = s16("00006b05320ac50db60fcd0f050e940ae40581000ffb33f67ff264f021f0bff10cf5a6f9fffe760466093b0d7e0fed0f7a0e500bd006820106fc03f70ff3a4f009f051f157f4bdf8fefd7d039208a40c370ffd0fe00e000cb507810201fddcf7adf3f3f001f0f3f0acf3dbf700fd8002b407");
    let par = params(AV_CODEC_ID_ADPCM_IMA_WAV, 1, 32);
    let mut enc = AdpcmEncoder::new(AV_CODEC_ID_ADPCM_IMA_WAV);
    enc.set_block_size(32);
    enc.open(&par).unwrap();
    let p1 = encode(&mut enc, &frame_s16p(&pcm, 1));
    let p2 = encode(&mut enc, &frame_s16p(&pcm, 1));
    // ffmpeg packets for the same two frames (raw WAV data chunk)
    assert_eq!(p1, hex("00000000777777a7acab0a3145332290bcbeba893045331391dbbcac8a204424"));
    assert_eq!(p2, hex("00003800332298ccbcab0a3136341290dabcbb993136342280dbdbba89204443"));
}






// ---------------------------------------------------------------------------
// Extra non-trellis encoders (packet bytes hashed with SHA-256 because these
// codecs have no simple container to dump raw packets from). Oracles from
// system ffmpeg 9.1 `-f framehash -hash sha256`; the hash covers exactly the
// packet bytes, so a match is byte-exactness.
// ---------------------------------------------------------------------------

/// First 64 samples of the mono fixture.
const PCM64: &str = "00006b05320ac50db60fcd0f050e940ae40581000ffb33f67ff264f021f0bff10cf5a6f9fffe760466093b0d7e0fed0f7a0e500bd006820106fc03f70ff3a4f009f051f157f4bdf8fefd7d039208a40c370ffd0fe00e000cb507810201fddcf7adf3f3f001f0f3f0acf3dbf700fd8002b407ff0bdf0efd0f370fa40c93087d03";
/// First 32 samples of the mono fixture.
const PCM32: &str = "00006b05320ac50db60fcd0f050e940ae40581000ffb33f67ff264f021f0bff10cf5a6f9fffe760466093b0d7e0fed0f7a0e500bd006820106fc03f70ff3a4f0";
/// First 32 samples of a 22050 Hz mono fixture (AMV encoder rate).
const PCM32_22K: &str = "0000ff01f803e005b0076209ee0a4e0c7c0d750e330fb40ff60ff80fba0f3c0f820e8d0d610c040b7a09ca07fc0515041e021e001dfe25fc3bfa69f8b5f627f5";
/// First 32 stereo frames of the stereo fixture.
const PCM_ST32: &str = "00000000020daf0c7a1809160d219919b8256f16ed25600da621ce00651905f4230e63ea35016ee622f431e977e8f2f194df64fe86da430be7d92c15c9dd8519b7e52a17c0f0b80e97fd6902b70a77f592164aebc31f8ee6322581e83b26a1f0bf22cbfc271bcc095a103a149d03581973f6cd176aea0210efe0010420dbf3f6";

fn sha256_hex(data: &[u8]) -> String {
    rustmpeg_util::av_sha256_digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

fn check_hash(
    codec: i32,
    block: i32,
    pcm_hex: &str,
    channels: usize,
    planar: bool,
    expect_hash: &str,
    expect_size: usize,
) {
    let pcm = s16(pcm_hex);
    let frame = if planar { frame_s16p(&pcm, channels) } else { frame_s16(&pcm, channels) };
    let par = params(codec, channels, 0);
    let mut enc = AdpcmEncoder::new(codec);
    enc.set_block_size(block);
    enc.open(&par).unwrap();
    let got = encode(&mut enc, &frame);
    assert_eq!(got.len(), expect_size, "packet size for codec {codec}: {got:02x?}");
    assert_eq!(sha256_hex(&got), expect_hash, "packet hash for codec {codec}: {got:02x?}");
}

#[test]
fn ima_ssi_hash_exact() {
    check_hash(AV_CODEC_ID_ADPCM_IMA_SSI, 32, PCM64, 1, false,
        "5a71fe1e1e7677c36b787a4244bff778e7367627cddaee443eb75e0c93b2d848", 32);
}

#[test]
fn ima_alp_hash_exact() {
    check_hash(AV_CODEC_ID_ADPCM_IMA_ALP, 32, PCM64, 1, false,
        "2335cd918b5fdaf84f8c484365c04df3ea0779a0c5841e0c282d18ba8a9856cf", 32);
}

#[test]
fn ima_apm_hash_exact() {
    check_hash(AV_CODEC_ID_ADPCM_IMA_APM, 32, PCM64, 1, false,
        "5a71fe1e1e7677c36b787a4244bff778e7367627cddaee443eb75e0c93b2d848", 32);
}

#[test]
fn ima_ws_mono_hash_exact() {
    check_hash(AV_CODEC_ID_ADPCM_IMA_WS, 32, PCM64, 1, false,
        "67898c94f5e79e7d6cd05297415084ecbe9f5b8a186666fc7efbe631f627663f", 32);
}

#[test]
fn ima_ws_stereo_hash_exact() {
    check_hash(AV_CODEC_ID_ADPCM_IMA_WS, 32, PCM_ST32, 2, false,
        "5480ad74857d799c52ee346f68504c97d19d30e9dabf6a04cd3c7b569c61603c", 32);
}

#[test]
fn ima_amv_hash_exact() {
    // ffmpeg's first packet for this frame (the CLI repeats packets for AMV;
    // the payload of packet 0 is the encoder output for the first 32 samples).
    check_hash(AV_CODEC_ID_ADPCM_IMA_AMV, 32, PCM32_22K, 1, false,
        "e5f171885fbaee694efb290bfab22d938a204e4fff8385f9efab6892d9e4472e", 24);
}

#[test]
fn argo_hash_exact() {
    check_hash(AV_CODEC_ID_ADPCM_ARGO, 1024, PCM32, 1, true,
        "ad760c61bb0deaa1dbf2ef97e5f0658d8231720f58a99ba941e23fbbbe001e54", 17);
}
