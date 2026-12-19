//! Cryo Interactive HNM4 demuxer - port of `libavformat/hnm.c`
//! (`ff_hnm_demuxer`, FFmpeg release/9.1).
//!
//! HNM v4/v4A interleaves video chunks inside "superchunks":
//!
//! ```text
//! [0..8)    "HNM4" + 4 bytes
//! [8..10)   width  (LE16)
//! [10..12)  height (LE16)
//! [12..16)  filesize (LE32, informational)
//! [16..20)  frame count (LE32)
//! [20..64)  reserved
//! [64..)    superchunks: u24 size + pad byte, then chunks of
//!           u24 size + pad byte + u16 id + 2 pad bytes + payload
//! ```
//!
//! Chunk ids PL (19536), IZ (23113) and IU (21833) are returned as packets
//! (the 8-byte chunk header included, because the demuxer seeks back before
//! `av_get_packet`); SD (17491) and unknown ids are skipped. IZ/IU advance the
//! frame counter. There is no HNM muxer in FFmpeg 9.1, so fixtures are crafted
//! from the header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HNM4_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AV_NOPTS_VALUE, av_reduce, AVRational};

use crate::avio_ext::{avio_rl16, avio_rl24, avio_rl32, avio_skip, EofTracked};

const HNM4_TAG: u32 = u32::from_le_bytes(*b"HNM4");
const HNM4_FRAME_FPS: i32 = 24;

const HNM4_CHUNK_ID_PL: u16 = 19_536;
const HNM4_CHUNK_ID_IZ: u16 = 23_113;
const HNM4_CHUNK_ID_IU: u16 = 21_833;
const HNM4_CHUNK_ID_SD: u16 = 17_491;

/// `hnm_probe`: only the HNM4 magic is checked (v4/v4A).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 4 {
        return 0;
    }
    if u32::from_le_bytes([data[0], data[1], data[2], data[3]]) == HNM4_TAG {
        return 100; // AVPROBE_SCORE_MAX
    }
    0
}

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// HNM4 demuxer (`ff_hnm_demuxer`).
#[derive(Debug, Default)]
pub struct HnmDemuxer {
    frames: u32,
    currentframe: u32,
    superchunk_remaining: u32,
    /// C `AVIOContext.eof_reached` (sticky until a successful seek).
    eof: bool,
}

impl HnmDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for HnmDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "hnm"
    }

    fn long_name(&self) -> &'static str {
        "Cryo HNM v4"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 8);
        let width = avio_rl16(io);
        let height = avio_rl16(io);
        let _filesize = avio_rl32(io);
        self.frames = avio_rl32(io);
        avio_skip(io, 44);

        if !(256..=640).contains(&width) || !(150..=480).contains(&height) {
            return Err(AVERROR_INVALIDDATA);
        }

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_HNM4_VIDEO;
        st.codecpar.codec_tag = 0;
        st.codecpar.width = width as i32;
        st.codecpar.height = height as i32;
        st.codecpar.extradata.push(if width == 640 { 0x4a } else { 0x40 });
        st.start_time = 0;
        st.time_base = set_pts_info(1, HNM4_FRAME_FPS);

        ctx.format_name = "hnm".to_string();
        ctx.format_long_name = "Cryo HNM v4".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let _ = ctx;

        if self.currentframe == self.frames || self.eof {
            return Err(AVERROR_EOF);
        }
        let mut pb = EofTracked::new(io, &mut self.eof);

        if self.superchunk_remaining == 0 {
            let superchunk_size = avio_rl24(&mut pb);
            if superchunk_size < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            avio_skip(&mut pb, 1);
            self.superchunk_remaining = superchunk_size - 4;
        }

        let chunk_size = avio_rl24(&mut pb);
        avio_skip(&mut pb, 1);
        let chunk_id = avio_rl16(&mut pb) as u16;
        avio_skip(&mut pb, 2);

        if chunk_size > self.superchunk_remaining || chunk_size < 8 {
            // C wraps u32 here; the resulting seek lands past EOF and the
            // following reads fail exactly like upstream.
            avio_skip(
                &mut pb,
                i64::from(self.superchunk_remaining.wrapping_sub(8)),
            );
            self.superchunk_remaining = 0;
        }

        match chunk_id {
            HNM4_CHUNK_ID_PL | HNM4_CHUNK_ID_IZ | HNM4_CHUNK_ID_IU => {
                let _ = pb.avio_seek(-8, 1);
                match crate::pcm::av_get_packet(&mut pb, chunk_size as i32) {
                    Ok(pkt) => {
                        self.superchunk_remaining = self.superchunk_remaining.wrapping_sub(chunk_size);
                        if chunk_id == HNM4_CHUNK_ID_IZ || chunk_id == HNM4_CHUNK_ID_IU {
                            self.currentframe += 1;
                        }
                        return Ok(pkt);
                    }
                    Err(e) => return Err(e),
                }
            }
            HNM4_CHUNK_ID_SD => {
                avio_skip(&mut pb, i64::from(chunk_size.wrapping_sub(8)));
                self.superchunk_remaining = self.superchunk_remaining.wrapping_sub(chunk_size);
            }
            _ => {
                avio_skip(&mut pb, i64::from(chunk_size.wrapping_sub(8)));
                self.superchunk_remaining = self.superchunk_remaining.wrapping_sub(chunk_size);
            }
        }

        // A non-packet chunk returns the (empty) packet with the accumulated
        // return value, exactly like C's `return ret`. demux.c hands the
        // demuxer an unreferenced packet (pts/dts NOPTS, pos -1).
        let mut pkt = AVPacket::default();
        pkt.pts = AV_NOPTS_VALUE;
        pkt.dts = AV_NOPTS_VALUE;
        pkt.pos = -1;
        Ok(pkt)
    }
}
