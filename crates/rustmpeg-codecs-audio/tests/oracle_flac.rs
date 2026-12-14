use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_audio::flac::FlacDecoder;
use rustmpeg_util::*;
#[test]
fn decode_oracle_flac_exact() {
    let data = std::fs::read("tests/t_oracle.flac").unwrap();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_FLAC);
    par.sample_rate = 22050;
    par.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout { mask: 0x4, nb_channels: 1 };
    let mut dec = FlacDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&data))).unwrap();
    let refr = std::fs::read("tests/t_ref.s16").unwrap();
    // file contains multiple FLAC frames (blocksize 1024); drain all queued frames
    let mut got: Vec<u8> = Vec::new();
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                assert_eq!(f.sample_rate, 22050);
                got.extend_from_slice(f.plane(0));
            }
            Err(e) if e == rustmpeg_codec_core::traits::AVERROR_EAGAIN => break,
            Err(e) => panic!("decode err {}", e),
        }
    }
    assert_eq!(got.len(), refr.len(), "len got {} ref {}", got.len(), refr.len());
    assert_eq!(got, &refr[..]);
}
