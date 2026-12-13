//! Differential check: demux a WAV produced by the oracle ffmpeg 9.1
//! (Gyan full build) and compare stream parameters + first packet
//! duration against ffprobe's reported values (22050 Hz stereo s16,
//! 0.25 s => 5512 samples (0.25*22050=5512.5 -> 5512 frames worth)).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_formats_wav::WavDemuxer;
use rustmpeg_util::AVERROR_EOF;

#[test]
fn demux_oracle_stereo_wav() {
    let data = std::fs::read("tests/stereo_oracle.wav").expect("fixture");
    assert_eq!(WavDemuxer::probe_bytes(&data), 99);
    let mut demux = WavDemuxer::new();
    let mut ctx = AVFormatContext::new("stereo_oracle.wav");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let par = &ctx.streams[0].codecpar;
    assert_eq!(par.codec_id, AV_CODEC_ID_PCM_S16LE, "codec");
    assert_eq!(par.sample_rate, 22050, "rate");
    assert_eq!(par.ch_layout.nb_channels, 2, "channels");
    assert_eq!(par.block_align, 4, "block align stereo s16");
    let mut total_samples: i64 = 0;
    let mut npackets = 0;
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(pkt) => {
                total_samples += pkt.duration;
                npackets += 1;
                assert_eq!(pkt.stream_index, 0);
            }
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert!(npackets >= 1);
    // 0.25s @22050 = 5512.5 -> encoder wrote 5512 or 5513 samples
    assert!(
        (5511..=5514).contains(&total_samples),
        "total samples {}",
        total_samples
    );
}
