//! Matroska muxer — port of `matroskaenc.c` core layout:
//! EBML header (DocType matroska v4 / read v2), Segment (unknown size),
//! SeekHead placeholder Void, Info (TimestampScale=1000000, MuxingApp),
//! Tracks, one Cluster per `cluster_size`-ish grouping (we emit one
//! cluster per write_header..trailer session with SimpleBlocks, then
//! patch SeekHead/Cues minimally: Cues written at trailer like upstream
//! default (no live cues), SeekHead entries for Info/Tracks/Cues).
//!
//! Byte layout matches upstream *structure*; exact byte identity with
//! oracle muxer is not claimed (UIDs/timestamps/element sizing differ),
//! but demux-by-oracle compatibility is verified in tests.

use crate::codec_tags::mkv_string_for_codec;
use crate::demux::{MatroskaDemuxer, ID_CUES, ID_DURATION, ID_CLUSTER, ID_EBML_HEADER, ID_INFO, ID_SEGMENT, ID_SEEKHEAD, ID_TRACKS};
use rustmpeg_format_core::context::InputFormat as MkvInputFormat;
use crate::ebml::{write_id, write_size_min, write_uint};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioWrite, MemoryIo};
use rustmpeg_format_core::context::{OutputFormat, AVFormatContext};
use rustmpeg_util::{AVRational, AVPacket};

struct ElemWriter {
    buf: Vec<u8>,
}

impl ElemWriter {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }
    fn id(&mut self, id: u32) {
        write_id(&mut self.buf, id);
    }
    fn size(&mut self, sz: u64) {
        write_size_min(&mut self.buf, sz);
    }
    fn uint_elem(&mut self, id: u32, v: u64) {
        // minimal width (upstream ebml_put_uint with width from value)
        let w = uint_width(v);
        self.id(id);
        self.size(w as u64);
        write_uint(&mut self.buf, v, w);
    }
    fn str_elem(&mut self, id: u32, s: &str) {
        self.id(id);
        self.size(s.len() as u64);
        self.buf.extend_from_slice(s.as_bytes());
    }
    fn bytes_elem(&mut self, id: u32, data: &[u8]) {
        self.id(id);
        self.size(data.len() as u64);
        self.buf.extend_from_slice(data);
    }
    fn float64_elem(&mut self, id: u32, v: f64) {
        self.id(id);
        self.size(8);
        self.buf.extend_from_slice(&v.to_bits().to_be_bytes());
    }
    /// master with known-size placeholder patched after content written:
    /// caller writes content into a sub-writer then wraps.
    fn master(&mut self, id: u32, content: &[u8]) {
        self.id(id);
        self.size(content.len() as u64);
        self.buf.extend_from_slice(content);
    }
}

fn uint_width(mut v: u64) -> usize {
    let mut w = 1;
    while v > 0 {
        w += 1;
        v >>= 8;
    }
    if v == 0 && w > 1 {
        w - 1
    } else {
        (w - 1).max(1)
    }
}

/// Matroska muxer state.
#[derive(Debug, Default)]
pub struct MatroskaMuxer {
    segment_pos: usize,
    info_pos: usize,
    tracks_pos: usize,
    seekhead_pos: usize,
    cluster_pos: usize,
    cues: Vec<(i64, i64, i64)>, // (timecode, track, cluster_pos)
    started: bool,
    cluster_timecode_ms: i64,
    /// WebM mode: DocType "webm" (matroskaenc `IS_WEBM`) instead of
    /// "matroska", DocTypeVersion 2 like upstream's WebM default.
    webm: bool,
    /// DASH mode (matroskaenc `is_dash`): clusters are buffered and
    /// written with a known size on flush, audio packets are cached one
    /// packet deep and audio clusters split at `cluster_time_limit`.
    dash: bool,
    /// Live mode (matroskaenc `is_live`): no SeekHead/Duration in the
    /// header and no Cues bookkeeping.
    live: bool,
    /// `cluster_time_limit` in milliseconds (matroskaenc converts it to
    /// the file clock; the default clock is 1 ms so the value is reused).
    cluster_time_limit_ms: i64,
    /// A Cluster is open (matroskaenc `cluster_pos != -1`).
    cluster_open: bool,
    /// Cluster timestamp (matroskaenc `cluster_pts`, clamped to >= 0).
    cluster_pts_ms: i64,
    /// Buffered Cluster payload (Block elements) for DASH mode - the
    /// `cluster_bc` dynamic buffer of matroskaenc.
    cluster_buf: Vec<u8>,
    /// One-packet audio cache (matroskaenc `cur_audio_pkt`).
    cur_audio_pkt: Option<AVPacket>,
}

impl MatroskaMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// WebM output (DocType "webm") - matroskaenc `IS_WEBM`.
    pub fn set_webm(&mut self, webm: bool) {
        self.webm = webm;
    }

    /// DASH output mode - matroskaenc `is_dash`.
    pub fn set_dash(&mut self, dash: bool) {
        self.dash = dash;
    }

    /// Live output mode - matroskaenc `is_live`.
    pub fn set_live(&mut self, live: bool) {
        self.live = live;
    }

    /// `cluster_time_limit` in milliseconds (matroskaenc option, capped
    /// to INT16_MAX ms by the 16-bit block timestamp offset upstream).
    pub fn set_cluster_time_limit(&mut self, ms: i64) {
        self.cluster_time_limit_ms = ms.min(i64::from(i16::MAX));
    }

    /// `mkv_end_cluster()`: close the current Cluster. In DASH mode the
    /// buffered Cluster is written to `io` with its final size.
    pub fn flush_cluster(&mut self, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if !self.cluster_open {
            return Ok(());
        }
        self.cluster_open = false;
        if self.dash {
            let mut out = Vec::new();
            write_id(&mut out, ID_CLUSTER);
            write_size_min(&mut out, self.cluster_buf.len() as u64);
            out.extend_from_slice(&self.cluster_buf);
            self.cluster_buf.clear();
            io.avio_write(&out)?;
        }
        Ok(())
    }

    fn start_cluster(&mut self, io: &mut dyn AvioWrite, ts_ms: i64) -> Result<(), i32> {
        self.cluster_open = true;
        self.cluster_timecode_ms = ts_ms.max(0);
        self.cluster_pts_ms = ts_ms.max(0);
        if self.dash {
            self.cluster_buf.clear();
            let mut cl = ElemWriter::new();
            cl.uint_elem(0xE7, self.cluster_timecode_ms as u64);
            self.cluster_buf.extend_from_slice(&cl.buf);
            Ok(())
        } else {
            self.cluster_pos = io.avio_tell() as usize;
            let mut cl = ElemWriter::new();
            cl.id(ID_CLUSTER);
            // unknown size cluster (upstream writes size placeholder patched at trailer for seekable; use unknown 0xFF)
            cl.buf.push(0xFF);
            cl.uint_elem(0xE7, self.cluster_timecode_ms as u64);
            io.avio_write(&cl.buf).map(|_| ())
        }
    }

    fn write_block(&mut self, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        let ts_ms = pkt_pts_ms(pkt);
        // SimpleBlock
        let rel_ts = ts_ms - self.cluster_pts_ms;
        let mut block = Vec::new();
        // track number vint (1 byte for <127)
        let tn = (pkt.stream_index + 1) as u64;
        if tn < 127 {
            block.push(0x80 | tn as u8);
        } else {
            // 2-byte vint: marker 0x40
            block.push(0x40 | ((tn >> 8) as u8 & 0x3F));
            block.push(tn as u8);
        }
        block.extend_from_slice(&(rel_ts as i16).to_be_bytes());
        let keyflag: u8 = if pkt.flags & rustmpeg_util::pkt_flag::KEY != 0 { 0x80 } else { 0 };
        block.push(keyflag);
        block.extend_from_slice(pkt.data());
        let mut el = ElemWriter::new();
        el.bytes_elem(0xA3, &block);
        if self.dash {
            self.cluster_buf.extend_from_slice(&el.buf);
            Ok(())
        } else {
            io.avio_write(&el.buf).map(|_| ())
        }
    }

    /// `mkv_write_packet_internal()`: start the Cluster if needed, split on
    /// a 16-bit block timestamp overflow, then write the block.
    fn write_one(
        &mut self,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let ts_ms = pkt_pts_ms(pkt);
        if !self.cluster_open {
            if !self.live {
                let pos = if self.dash { 0 } else { io.avio_tell() };
                self.cues.push((ts_ms, (pkt.stream_index + 1) as i64, pos));
            }
            self.start_cluster(io, ts_ms)?;
        }
        let rel = ts_ms - self.cluster_pts_ms;
        if (rel as i16) as i64 != rel {
            self.flush_cluster(io)?;
            self.start_cluster(io, ts_ms)?;
        }
        self.write_block(io, pkt)
    }

    fn build_header(&mut self, ctx: &AVFormatContext, out: &mut Vec<u8>) {
        // EBML header
        let mut h = ElemWriter::new();
        h.uint_elem(0x4286, 1); // EBMLVersion
        h.uint_elem(0x42F7, 1); // EBMLReadVersion
        h.uint_elem(0x42F2, 4); // EBMLMaxIDLength
        h.uint_elem(0x42F3, 8); // EBMLMaxSizeLength
        h.str_elem(0x4282, if self.webm { "webm" } else { "matroska" }); // DocType
        h.uint_elem(0x4287, if self.webm { 2 } else { 4 }); // DocTypeVersion
        h.uint_elem(0x4285, 2); // DocTypeReadVersion
        let mut w = ElemWriter::new();
        w.master(ID_EBML_HEADER, &h.buf);
        out.extend_from_slice(&w.buf);

        // Segment (unknown size: 0xFF... 8-byte unknown like upstream? upstream writes unknown size with 8 bytes 0xFF? matroskaenc uses put_ebml_unknown_size... we use 1-byte unknown 0xFF for simplicity compat - oracle demuxer accepts.
        // To match oracle ffprobe parsing either is fine.
        self.segment_pos = out.len();
        write_id(out, ID_SEGMENT);
        out.push(0xFF); // unknown size (1 byte)

        // SeekHead placeholder (Void-filled later by size; wave-5 writes real SeekHead after tracks known positions via two-pass in memory buffer at trailer patch time in bytes buffer)
        // Write SeekHead with 3 entries sized to fit: SeekID(4B id + size + 4B) + SeekPosition(varint)
        // Upstream reserves space; we write placeholder Void of 64 bytes then overwrite at trailer in seekable buffer.
        // Live output (webm_chunk) writes no SeekHead at all (matroskaenc `is_live`).
        if !self.live {
            self.seekhead_pos = out.len();
            write_id(out, ID_SEEKHEAD);
            write_size_min(out, 58);
            let void_start = out.len();
            out.extend_from_slice(&vec![0xECu8; 1]); // Void marker inside (content overwritten at trailer)
            out.resize(void_start + 58, 0);
        }

        // Info
        self.info_pos = out.len();
        let mut info = ElemWriter::new();
        info.uint_elem(0x2AD7B1, 1_000_000); // TimestampScale
        info.str_elem(0x4D80, "rustmpeg"); // MuxingApp
        info.str_elem(0x5741, "rustmpeg"); // WritingApp
        if !self.live {
            // Duration patched at trailer (placeholder float64)
            info.float64_elem(0x4489, 0.0);
        }
        let mut iw = ElemWriter::new();
        iw.master(ID_INFO, &info.buf);
        out.extend_from_slice(&iw.buf);

        // Tracks
        self.tracks_pos = out.len();
        let mut tracks = ElemWriter::new();
        for (i, st) in ctx.streams.iter().enumerate() {
            let mut te = ElemWriter::new();
            te.uint_elem(0xD7, (i + 1) as u64); // TrackNumber
            te.uint_elem(0x73C5, (i + 1) as u64); // TrackUID
            let ttype: u64 = match st.codecpar.codec_type {
                AVMEDIA_TYPE_VIDEO => 1,
                AVMEDIA_TYPE_AUDIO => 2,
                AVMEDIA_TYPE_SUBTITLE => 0x11,
                _ => 0x21,
            };
            te.uint_elem(0x83, ttype);
            te.uint_elem(0xB9, 1); // FlagEnabled
            te.uint_elem(0x88, 1); // FlagDefault
            let codec_str = mkv_string_for_codec(st.codecpar.codec_id)
                .unwrap_or("V_UNCOMPRESSED");
            // rawvideo in matroska needs V_UNCOMPRESSED + pixel format via codec private? Upstream stores V_FOURCC/<fourcc>. For yuv420p oracle uses "V_MPEG4/ISO/AVC"... rawvideo testsrc oracle file used codec V_UNCOMPRESSED? ffprobe said rawvideo (I420 / 0x30323449) -> V_FOURCC with tag 'I420'. Emulate:
            let codec_str_owned: String = if st.codecpar.codec_id == AV_CODEC_ID_RAWVIDEO {
                "V_UNCOMPRESSED".to_string()
            } else {
                codec_str.to_string()
            };
            te.str_elem(0x86, &codec_str_owned);
            let raw_fourcc: Option<[u8; 4]> = if st.codecpar.codec_id == AV_CODEC_ID_RAWVIDEO {
                Some(pix_fmt_fourcc(st.codecpar.format))
            } else {
                None
            };
            if st.codec_type_is_video() {
                let mut vid = ElemWriter::new();
                let disp_w = st.codecpar.width;
                let disp_h = st.codecpar.height;
                vid.uint_elem(0xB0, disp_w as u64);
                vid.uint_elem(0xBA, disp_h as u64);
                vid.uint_elem(0x54B0, disp_w as u64);
                vid.uint_elem(0x54BA, disp_h as u64);
                if let Some(fcc) = raw_fourcc {
                    vid.bytes_elem(0x2EB524, &fcc);
                }
                te.master(0xE0, &vid.buf);
            } else if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
                let mut aud = ElemWriter::new();
                aud.float64_elem(0xB5, st.codecpar.sample_rate as f64);
                aud.uint_elem(0x9F, st.codecpar.ch_layout.nb_channels.max(1) as u64);
                if st.codecpar.format >= 0 {
                    let bits = rustmpeg_util::av_get_bytes_per_sample(st.codecpar.format) * 8;
                    if bits > 0 {
                        aud.uint_elem(0x6264, bits as u64);
                    }
                }
                te.master(0xE1, &aud.buf);
            }
            tracks.master(0xAE, &te.buf);
        }
        let mut tw = ElemWriter::new();
        tw.master(ID_TRACKS, &tracks.buf);
        out.extend_from_slice(&tw.buf);
        let _ = &mut iw;
    }
}

trait StreamTypeExt {
    fn codec_type_is_video(&self) -> bool;
}
impl StreamTypeExt for rustmpeg_format_core::context::AVStream {
    fn codec_type_is_video(&self) -> bool {
        self.codecpar.codec_type == AVMEDIA_TYPE_VIDEO
    }
}

fn pix_fmt_fourcc(fmt: i32) -> [u8; 4] {
    match fmt {
        rustmpeg_util::AV_PIX_FMT_YUV420P => *b"I420",
        rustmpeg_util::AV_PIX_FMT_RGB24 => *b"RGB\0",
        rustmpeg_util::AV_PIX_FMT_BGR24 => *b"BGR\0",
        rustmpeg_util::AV_PIX_FMT_GRAY8 => *b"Y800",
        _ => *b"I420",
    }
}

impl OutputFormat for MatroskaMuxer {
    fn name(&self) -> &'static str {
        "matroska"
    }

    fn long_name(&self) -> &'static str {
        "Matroska"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        // Build into memory then write (io may be MemoryIo in tests/CLI)
        let mut buf = Vec::new();
        self.build_header(ctx, &mut buf);
        io.avio_write(&buf)?;
        self.started = true;
        ctx.format_name = "matroska".to_string();
        Ok(())
    }

    fn write_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        let codec_type = ctx
            .streams
            .get(pkt.stream_index.max(0) as usize)
            .map_or(0, |s| s.codecpar.codec_type);
        if self.dash && self.cluster_open {
            // mkv_write_packet(): cluster split rules.
            let cluster_time = pkt_pts_ms(pkt) - self.cluster_pts_ms;
            let keyframe = pkt.flags & rustmpeg_util::pkt_flag::KEY != 0;
            let start_new_cluster = if codec_type == AVMEDIA_TYPE_VIDEO {
                // WebM DASH: first block of every Cluster is a key frame.
                keyframe
            } else if codec_type == AVMEDIA_TYPE_AUDIO {
                // For DASH audio, create a Cluster per cluster_time_limit.
                cluster_time > self.cluster_time_limit_ms
            } else {
                false
            };
            if start_new_cluster {
                self.flush_cluster(io)?;
            }
        }
        // matroskaenc buffers one audio packet so the packet containing a
        // video keyframe timecode lands in the same cluster; the cached
        // packet is written when the next one arrives (and by the trailer).
        if self.dash && codec_type == AVMEDIA_TYPE_AUDIO {
            if let Some(cached) = self.cur_audio_pkt.take() {
                self.write_one(io, &cached)?;
            }
            if pkt.size() > 0 {
                self.cur_audio_pkt = Some(pkt.clone());
            }
            Ok(())
        } else {
            self.write_one(io, pkt)
        }
    }

    fn write_trailer(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if let Some(cached) = self.cur_audio_pkt.take() {
            self.write_one(io, &cached)?;
        }
        self.flush_cluster(io)?;
        io.avio_flush()
    }
}

fn pkt_pts_ms(pkt: &AVPacket) -> i64 {
    if pkt.pts == rustmpeg_util::AV_NOPTS_VALUE {
        return 0;
    }
    if pkt.time_base.den == 0 || pkt.time_base.num == 0 {
        return pkt.pts;
    }
    rustmpeg_util::av_rescale_q(pkt.pts, pkt.time_base, AVRational::new(1, 1000))
}

/// In-memory finish helper: patches SeekHead positions + Duration into a
/// completed mux buffer (used by CLI/tests with MemoryIo).
pub fn patch_seekhead(buf: &mut [u8], info_pos: usize, tracks_pos: usize, cues_pos: usize, duration_ms: f64) {
    // Find SeekHead element: rebuild its content in place if fits reserved 58 bytes.
    // SeekHead entries: SeekID (bytes of target ID) + SeekPosition (segment-relative).
    // Segment data starts after Segment header (unknown size 1 byte at segment_pos+4).
    // Our header layout: EBML hdr (variable) then Segment id(4)+0xFF. Segment-relative pos = abs_pos - (segment_pos+5).
    let seg_data_start = find_segment_data_start(buf).unwrap_or(0);
    let mut entries = ElemWriter::new();
    let mut seek = ElemWriter::new();
    let mut entry = |seek: &mut ElemWriter, id_bytes: &[u8], abs_pos: usize| {
        let rel = (abs_pos - seg_data_start) as u64;
        let mut e = ElemWriter::new();
        e.bytes_elem(0x53AB, id_bytes);
        e.uint_elem(0x53AC, rel);
        seek.master(0x4DBB, &e.buf);
    };
    entry(&mut seek, &ID_INFO.to_be_bytes(), info_pos);
    entry(&mut seek, &ID_TRACKS.to_be_bytes(), tracks_pos);
    if cues_pos > 0 {
        entry(&mut seek, &ID_CUES.to_be_bytes(), cues_pos);
    }
    let _ = &mut entries;
    // locate SeekHead id in buf
    if let Some(sp) = find_id(buf, ID_SEEKHEAD) {
        // overwrite content after header (id + size vint) with seek.buf padded by Void (0xEC + size...)
        let (sz, szn) = match crate::ebml::read_size(buf, sp + 4) {
            Ok(v) => v,
            Err(_) => return,
        };
        let content_start = sp + 4 + szn;
        let cap = if sz < 0 { seek.buf.len() } else { sz as usize };
        let n = seek.buf.len().min(cap);
        buf[content_start..content_start + n].copy_from_slice(&seek.buf[..n]);
        // fill remainder with Void elements (0xEC + size-1 zeros... simplest zeros are invalid EBML; write single Void covering rest if fits)
        if cap > n + 2 {
            buf[content_start + n] = 0xEC;
            // size of void payload = cap-n-2 encoded minimal
            let mut tmp = Vec::new();
            write_size_min(&mut tmp, (cap - n - 2) as u64);
            // ensure total fits
            if tmp.len() + 1 <= cap - n {
                buf[content_start + n + 1..content_start + n + 1 + tmp.len()].copy_from_slice(&tmp);
                for b in &mut buf[content_start + n + 1 + tmp.len()..content_start + cap] {
                    *b = 0;
                }
            }
        }
    }
    // Duration patch: find ID_DURATION 0x4489 float64 and rewrite
    if let Some(dp) = find_id(buf, ID_DURATION) {
        if let Ok((sz, szn)) = crate::ebml::read_size(buf, dp + 2) {
            if sz == 8 {
                let ds = dp + 2 + szn;
                if ds + 8 <= buf.len() {
                    buf[ds..ds + 8].copy_from_slice(&duration_ms.to_bits().to_be_bytes());
                }
            }
        }
    }
}

fn find_segment_data_start(buf: &[u8]) -> Option<usize> {
    let p = find_id(buf, ID_SEGMENT)?;
    let (_sz, szn) = crate::ebml::read_size(buf, p + 4).ok()?;
    Some(p + 4 + szn)
}

fn find_id(buf: &[u8], id: u32) -> Option<usize> {
    let bytes = id.to_be_bytes();
    // strip leading zero bytes for short ids
    let mut start = 0;
    while start < bytes.len() - 1 && bytes[start] == 0 {
        start += 1;
    }
    let pat = &bytes[start..];
    buf.windows(pat.len()).position(|w| w == pat)
}

/// Finish muxing into a byte buffer with Cues appended + SeekHead/Duration patching.
/// `mux` must have written header+packets via MemoryIo.
pub fn finish_buffer(buf: &mut Vec<u8>, mux: &MatroskaMuxer, duration_ms: f64) {
    // append Cues if any
    let cues_pos = if mux.cues.is_empty() {
        0
    } else {
        let pos = buf.len();
        let mut cues = ElemWriter::new();
        for (tc, track, cluster_pos) in &mux.cues {
            let mut pos_el = ElemWriter::new();
            pos_el.uint_elem(0xF7, *track as u64);
            pos_el.uint_elem(0xF1, *cluster_pos as u64);
            let mut point = ElemWriter::new();
            point.uint_elem(0xB3, *tc as u64);
            point.master(0xB7, &pos_el.buf);
            cues.master(0xBB, &point.buf);
        }
        let mut w = ElemWriter::new();
        w.master(ID_CUES, &cues.buf);
        buf.extend_from_slice(&w.buf);
        pos
    };
    patch_seekhead(buf, mux.info_pos, mux.tracks_pos, cues_pos, duration_ms);
    let _ = MemoryIo::new_writable();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::MatroskaDemuxer;
    use rustmpeg_codec_core::codec_par::ChannelLayout;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::{AVBuffer, AVFrame};

    #[test]
    fn mux_demux_roundtrip_av() {
        let mut io = MemoryIo::new_writable();
        let mut mux = MatroskaMuxer::new();
        let mut ctx = AVFormatContext::new("out.mkv");
        {
            let st = ctx.new_stream();
            st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.format = rustmpeg_util::AV_PIX_FMT_YUV420P;
            st.codecpar.width = 4;
            st.codecpar.height = 4;
            st.time_base = AVRational::new(1, 10);
        }
        {
            let st = ctx.new_stream();
            st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout = ChannelLayout { mask: 0x4, nb_channels: 1 };
            st.time_base = AVRational::new(1, 8000);
        }
        mux.write_header(&mut ctx, &mut io).unwrap();
        // video packet pts 0 (tb 1/10 -> 0ms), audio pts 400 (50ms@8000? 400/8000=50ms)
        let mut vp = AVPacket::new(&vec![16u8; 24]);
        vp.stream_index = 0;
        vp.pts = 0;
        vp.time_base = AVRational::new(1, 10);
        vp.flags = rustmpeg_util::pkt_flag::KEY;
        mux.write_packet(&mut ctx, &mut io, &vp).unwrap();
        let mut ap = AVPacket::new(&vec![0u8; 800]);
        ap.stream_index = 1;
        ap.pts = 400;
        ap.time_base = AVRational::new(1, 8000);
        ap.flags = rustmpeg_util::pkt_flag::KEY;
        mux.write_packet(&mut ctx, &mut io, &ap).unwrap();
        let mut vp2 = AVPacket::new(&vec![200u8; 24]);
        vp2.stream_index = 0;
        vp2.pts = 1;
        vp2.time_base = AVRational::new(1, 10);
        vp2.flags = rustmpeg_util::pkt_flag::KEY;
        mux.write_packet(&mut ctx, &mut io, &vp2).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        finish_buffer(&mut bytes, &mux, 100.0);
        // demux back
        let mut demux = MatroskaDemuxer::new();
        let mut dctx = AVFormatContext::new("out.mkv");
        let mut rio = MemoryIo::from_slice(&bytes);
        demux.read_header(&mut dctx, &mut rio).unwrap();
        assert_eq!(dctx.streams.len(), 2);
        assert_eq!(dctx.streams[0].codecpar.codec_id, AV_CODEC_ID_RAWVIDEO);
        assert_eq!(dctx.streams[1].codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(dctx.streams[1].codecpar.sample_rate, 8000);
        let mut n = 0;
        loop {
            match demux.read_packet(&mut dctx, &mut rio) {
                Ok(p) => {
                    n += 1;
                    let _ = p;
                }
                Err(e) => {
                    assert_eq!(e, rustmpeg_util::AVERROR_EOF);
                    break;
                }
            }
        }
        assert_eq!(n, 3);
        let _ = AVFrame::new();
        let _ = AVBuffer::new(0);
    }
}
