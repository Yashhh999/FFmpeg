use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::mjpeg::MjpegDecoder;
use rustmpeg_util::*;
#[test]
fn decode_oracle_jpeg_close() {
    let data = std::fs::read("tests/t_oracle.jpg").unwrap();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MJPEG);
    par.width = 32; par.height = 24;
    let mut dec = MjpegDecoder::new();
    dec.open(&par).unwrap();
    let pkt = AVPacket::new(&data);
    dec.send_packet(Some(&pkt)).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!((f.width, f.height), (32, 24));
    let refr = std::fs::read("tests/t_ref.yuv").unwrap();
    // compare Y plane
    let y = f.plane(0);
    let mut maxdiff = 0i32;
    let mut ndiff = 0usize;
    for i in 0..(32*24) {
        let d = (y[i] as i32 - refr[i] as i32).abs();
        if d > maxdiff { maxdiff = d; }
        if d > 2 { ndiff += 1; }
    }
    assert!(maxdiff <= 6, "maxdiff {} ndiff {}", maxdiff, ndiff);
}
