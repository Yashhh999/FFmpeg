//! Oracle differential: demux oracle-generated av.mkv (rawvideo yuv420p + pcm_s16le).
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_formats_matroska::MatroskaDemuxer;
use rustmpeg_util::AVERROR_EOF;

#[test]
fn demux_oracle_av_mkv() {
    let data = std::fs::read("tests/av_oracle.mkv").expect("fixture");
    assert!(MatroskaDemuxer::probe_bytes(&data) >= 50);
    let mut demux = MatroskaDemuxer::new();
    let mut ctx = AVFormatContext::new("av_oracle.mkv");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams.len(), 2, "streams: {:?}", ctx.streams.iter().map(|s| s.codecpar.codec_id).collect::<Vec<_>>());
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_RAWVIDEO);
    assert_eq!((ctx.streams[0].codecpar.width, ctx.streams[0].codecpar.height), (64, 48));
    assert_eq!(ctx.streams[1].codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
    let mut nv = 0;
    let mut na = 0;
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                if p.stream_index == 0 { nv += 1; assert_eq!(p.data().len(), 64*48*3/2); }
                if p.stream_index == 1 { na += 1; }
            }
            Err(e) => { assert_eq!(e, AVERROR_EOF); break; }
        }
    }
    assert_eq!(nv, 5, "video packets (0.5s @10fps)");
    assert!(na >= 1, "audio packets {}", na);
}
