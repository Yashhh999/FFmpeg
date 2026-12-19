//! MODS demuxer - port of `libavformat/mods.c` (`ff_mods_demuxer`,
//! FFmpeg release/9.1).
//!
//! MobiClip MODS video container. Layout (little-endian):
//!
//! ```text
//! [0..8)   "MODSN3\n\0"                    (probed)
//! [8..12)  frame count (nb_frames = duration)
//! [12..16) width
//! [16..20) height
//! [20..24) frame rate numerator (time base = 0x1000000 / fps)
//! [24..40) 16 unknown bytes
//! [40..44) index position
//! [44..48) keyframe count
//! [..pos)  packets: u32 LE (size << 14 | bits), then `size` payload bytes
//! [pos..)  keyframe index: (timestamp u32 LE, packet position u32 LE) pairs
//! ```
//!
//! No muxer exists upstream, so fixtures are crafted from the C header logic
//! and checked against ffprobe 9.1. The demuxer keeps its own `cur_dts` (the
//! local `AVStream` has no such field); in C `demux.c` shares that field, so
//! the oracle test feeds the core-updated value back between packets.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MOBICLIP, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, pkt_flag};

use crate::avio_ext::{EofTracked, avio_rl32, avio_skip};
use crate::idx::{AVINDEX_KEYFRAME, StreamIndex};
use crate::pcm::av_get_packet;

/// `MODSN3\x0a\x00` magic checked by `mods_probe`.
const MODS_MAGIC: [u8; 8] = *b"MODSN3\x0a\x00";

/// `avpriv_set_pts_info(st, 64, num, den)`: the reduced rational replaces the
/// stream's time base only when it is valid (otherwise the 1/90000 default
/// installed by `avformat_new_stream` for inputs stays).
fn set_pts_info(st: &mut AVStream, num: i64, den: i64) {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// `mods_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb32 = |off: usize| u32::from_be_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)]);
    for (i, &m) in MODS_MAGIC.iter().enumerate() {
        if b(i) != m {
            return 0;
        }
    }
    if rb32(8) == 0 || rb32(12) == 0 || rb32(16) == 0 {
        return 0;
    }
    100 // AVPROBE_SCORE_MAX
}

/// MODS demuxer (`ff_mods_demuxer`).
#[derive(Debug, Default)]
pub struct ModsDemuxer {
    /// `MODSDemuxContext.index_pos`.
    index_pos: i64,
    /// `FFStream.cur_dts` (in C shared with `demux.c`'s `compute_pkt_fields`;
    /// the local harness has no such field on `AVStream`, so the oracle test
    /// feeds the updated value back after each packet).
    pub cur_dts: i64,
    /// `AVStream.index_entries` (single video stream).
    index: StreamIndex,
    /// Sticky `AVIOContext.eof_reached`.
    eof: bool,
}

impl ModsDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for ModsDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mods"
    }

    fn long_name(&self) -> &'static str {
        "MobiClip MODS"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.index_pos = 0;
        self.cur_dts = 0;
        self.eof = false;
        self.index = StreamIndex::default();
        let mut tr = EofTracked::new(io, &mut self.eof);

        let st = ctx.new_stream();
        // avformat_new_stream() for inputs: MPEG-like default.
        st.time_base = AVRational::new(1, 90000);

        avio_skip(&mut tr, 8);

        st.nb_frames = i64::from(avio_rl32(&mut tr));
        st.duration = st.nb_frames;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_MOBICLIP;
        st.codecpar.width = avio_rl32(&mut tr) as i32;
        st.codecpar.height = avio_rl32(&mut tr) as i32;

        let fps_num = avio_rl32(&mut tr);
        let fps_den = 0x100_0000u32;
        set_pts_info(st, i64::from(fps_den), i64::from(fps_num));

        avio_skip(&mut tr, 16);

        let pos = i64::from(avio_rl32(&mut tr));
        let num_keyframes = avio_rl32(&mut tr) as i32;
        let _ = tr.avio_seek(pos, 0);
        self.index_pos = pos;

        for _ in 0..num_keyframes {
            let timestamp = i64::from(avio_rl32(&mut tr));
            let pos = i64::from(avio_rl32(&mut tr));
            if tr.avio_eof() {
                return Err(AVERROR_INVALIDDATA);
            }
            self.index.add(pos, timestamp, 0, 0, AVINDEX_KEYFRAME);
        }

        let Some(e) = self.index.get(0).copied() else {
            return Err(AVERROR_INVALIDDATA);
        };

        // avpriv_update_cur_dts(s, st, e->timestamp): one stream, same time
        // base -> the timestamp itself.
        self.cur_dts = e.timestamp;
        let _ = tr.avio_seek(e.pos, 0);

        ctx.format_name = "mods".to_string();
        ctx.format_long_name = "MobiClip MODS".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut tr = EofTracked::new(io, &mut self.eof);

        if tr.avio_eof() {
            return Err(AVERROR_EOF);
        }

        // This assumes the keyframe index directly follows the last packet.
        let pos = tr.avio_tell();
        if pos == self.index_pos {
            return Err(AVERROR_EOF);
        }

        let size = (avio_rl32(&mut tr) >> 14) as i32;
        let mut pkt = av_get_packet(&mut tr, size)?;
        pkt.pos = pos;
        pkt.stream_index = 0;

        let idx = self.index.search(self.cur_dts, 0);
        if idx >= 0 {
            let e = *self.index.get(idx).unwrap();
            if e.pos == pos {
                pkt.flags |= pkt_flag::KEY;
                pkt.pts = e.timestamp;
                pkt.dts = e.timestamp;
            }
        }

        // demux.c: `if (pkt->dts > sti->cur_dts) sti->cur_dts = pkt->dts;` runs
        // in compute_pkt_fields; cur_dts is fed back by the caller instead.

        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
