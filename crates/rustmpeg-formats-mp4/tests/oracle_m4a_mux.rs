//! Oracle check: mux AAC packets (from oracle tone.m4a demux) with our
//! MP4 muxer, then verify oracle ffprobe reads it (via our demuxer roundtrip here;
//! oracle binary check done manually in wave-9 verification).
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_formats_mp4::{finish_buffer, MovDemuxer, MovMuxer};
use rustmpeg_util::{AVPacket, AVERROR_EOF};

#[test]
fn mp4_mux_roundtrip_aac() {
    let data = std::fs::read("tests/tone_oracle.m4a").unwrap();
    let mut demux = MovDemuxer::new();
    let mut ctx = AVFormatContext::new("in.m4a");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut pkts = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => { assert_eq!(e, AVERROR_EOF); break; }
        }
    }
    assert!(!pkts.is_empty());
    let mut mux = MovMuxer::new();
    let mut out_ctx = AVFormatContext::new("out.m4a");
    {
        let st = out_ctx.new_stream();
        st.codecpar = ctx.streams[0].codecpar.clone();
        st.time_base = ctx.streams[0].time_base;
    }
    out_ctx.duration = ctx.duration;
    let mut oio = MemoryIo::new_writable();
    mux.write_header(&mut out_ctx, &mut oio).unwrap();
    for p in &pkts {
        mux.write_packet(&mut out_ctx, &mut oio, p).unwrap();
    }
    mux.write_trailer(&mut out_ctx, &mut oio).unwrap();
    let mut bytes = oio.into_bytes();
    finish_buffer(&mut bytes, &out_ctx, &mux);
    // demux back
    let mut demux2 = MovDemuxer::new();
    let mut ctx2 = AVFormatContext::new("out.m4a");
    let mut rio = MemoryIo::from_slice(&bytes);
    demux2.read_header(&mut ctx2, &mut rio).unwrap();
    assert_eq!(ctx2.streams[0].codecpar.codec_id, AV_CODEC_ID_AAC);
    let mut n = 0;
    let mut sizes_ok = true;
    loop {
        match demux2.read_packet(&mut ctx2, &mut rio) {
            Ok(p) => {
                if p.data() != pkts[n].data() { sizes_ok = false; }
                n += 1;
            }
            Err(e) => { assert_eq!(e, AVERROR_EOF); break; }
        }
    }
    assert_eq!(n, pkts.len());
    assert!(sizes_ok, "packet payloads differ");
    let _ = AVPacket::new(&[]);
}
