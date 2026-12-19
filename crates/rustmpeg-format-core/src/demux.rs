//! `libavformat/demux.c` -- packet/timestamp core (FFmpeg release/9.1).
//!
//! Ported literally (with the C state split into Rust structs):
//! - `wrap_timestamp` / [`ff_wrap_timestamp`]
//! - `compute_frame_duration`
//! - `select_from_pts_buffer`, `update_dts_from_pts`
//! - `update_initial_timestamps`, `update_initial_durations`
//! - [`compute_pkt_fields`]
//! - `get_std_framerate`, `tb_unreliable`, [`ff_rfps_add_frame`],
//!   [`ff_rfps_calculate`]
//!
//! [`DemuxStream`] carries the subset of `AVStream` + `FFStream` read by
//! these functions; [`DemuxContext`] carries the `AVFormatContext` flags and
//! the packet buffer / parse queue. C pointers into the packet list are
//! modelled by a monotonically increasing sequence number per queued packet.
//!
//! # Documented skips
//!
//! * `avformat_open_input` / `avformat_close_input` / `init_input`
//!   (protocol opening, demuxer probing, AVIO ownership) and the whole
//!   `avformat_find_stream_info` decode loop live in the same file but
//!   depend on codecs, parsers and IO; they are not reproduced here.
//! * `parse_packet`, `read_frame_internal`, `av_read_frame`,
//!   `estimate_timings*`, `try_decode_frame`, `extract_extradata*`,
//!   `compute_chapters_end` need codec/parser/AVIO state outside this
//!   module.
//! * `has_decode_delay_been_guessed` is ported for its pure branch; the
//!   H.264 decoder query `avpriv_h264_has_num_reorder_frames()` is skipped
//!   (no decoder in format-core), the `nb_decoded_frames` thresholds are
//!   kept.
//! * `compute_frame_duration`'s audio path uses the local
//!   [`av_get_audio_frame_duration2`], a port of the common branches of
//!   `get_audio_frame_duration()` (libavcodec/utils.c); the long
//!   codec-specific ADPCM table is partially covered (see its doc).
//! * The C parser context is modelled by [`ParserContext`] (the three
//!   fields these functions read) and the codec context by
//!   [`DemuxCodecContext`].

use std::collections::VecDeque;

use crate::format::media_type;
use rustmpeg_codec_core::avcodec::av_get_exact_bits_per_sample;
use rustmpeg_codec_core::codec_desc::{
    AV_CODEC_PROP_FIELDS, AVCodecDescriptor, avcodec_descriptor_get,
};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_util::frame::pkt_flag;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVRational, AvRounding, av_add_stable, av_mul_q, av_reduce, av_rescale,
    av_rescale_q, av_rescale_rnd, av_sat_add64,
};

/// `RELATIVE_TS_BASE` (libavformat/avformat_internal.h).
pub const RELATIVE_TS_BASE: i64 = i64::MAX - (1 << 48);

/// `is_relative()`.
#[must_use]
pub const fn is_relative(ts: i64) -> bool {
    ts > RELATIVE_TS_BASE - (1 << 48)
}

/// `MAX_REORDER_DELAY`.
pub const MAX_REORDER_DELAY: usize = 16;

/// `MAX_STD_TIMEBASES` = 30*12+30+3+6.
pub const MAX_STD_TIMEBASES: usize = 30 * 12 + 30 + 3 + 6;

/// `AVFMTCTX_*` (avformat.h).
pub mod ctx_flags {
    pub const NOHEADER: i32 = 0x0001;
    pub const UNSEEKABLE: i32 = 0x0002;
}

/// `AV_PTS_WRAP_*`.
pub mod pts_wrap_behavior {
    pub const IGNORE: i32 = 0;
    pub const ADD_OFFSET: i32 = 1;
    pub const SUB_OFFSET: i32 = -1;
}

/// `AVSTREAM_PARSE_*`.
pub mod need_parsing {
    pub const NONE: i32 = 0;
    pub const FULL: i32 = 1;
    pub const HEADERS: i32 = 2;
    pub const TIMESTAMPS: i32 = 3;
    pub const FULL_ONCE: i32 = 4;
    pub const FULL_RAW: i32 = 5;
}

/// `AV_FDEBUG_TS`.
pub const AV_FDEBUG_TS: i32 = 0x0001;

/// The `AVCodecParserContext` fields read by this module.
#[derive(Debug, Clone, Copy, Default)]
pub struct ParserContext {
    pub pict_type: i32,
    pub repeat_pict: i32,
    pub offset: i64,
}

/// The `AVCodecContext` fields read by this module.
#[derive(Debug, Clone)]
pub struct DemuxCodecContext {
    pub has_b_frames: i32,
    pub framerate: AVRational,
    /// The codec parameters of the opened context.
    pub par: AVCodecParameters,
}

impl Default for DemuxCodecContext {
    fn default() -> Self {
        Self {
            has_b_frames: 0,
            framerate: AVRational::new(0, 1),
            par: AVCodecParameters::default(),
        }
    }
}

/// One queued packet (`PacketListEntry`).
#[derive(Debug, Clone)]
pub struct DemuxPacketEntry {
    /// Stable identity replacing the C pointer.
    pub seq: u64,
    pub pkt: rustmpeg_util::AVPacket,
}

/// `AVStream` + `FFStream` fields used by the ported demux functions.
#[allow(non_snake_case)]
#[derive(Debug, Clone)]
pub struct DemuxStream {
    // AVStream (public)
    pub index: i32,
    pub id: i32,
    pub codecpar: AVCodecParameters,
    pub time_base: AVRational,
    pub start_time: i64,
    pub r_frame_rate: AVRational,
    pub avg_frame_rate: AVRational,

    // FFStream (internal)
    pub pts_wrap_bits: i32,
    pub pts_wrap_behavior: i32,
    pub pts_wrap_reference: i64,
    pub cur_dts: i64,
    pub first_dts: i64,
    pub last_IP_pts: i64,
    pub last_IP_duration: i32,
    pub last_dts_for_order_check: i64,
    pub dts_ordered: i32,
    pub dts_misordered: i32,
    pub pts_buffer: [i64; MAX_REORDER_DELAY + 1],
    pub pts_reorder_error: [i64; MAX_REORDER_DELAY + 1],
    pub pts_reorder_error_count: [u8; MAX_REORDER_DELAY + 1],
    pub update_initial_durations_done: bool,
    pub need_parsing: i32,
    pub skip_samples: i64,
    pub avctx_inited: bool,
    pub avctx: DemuxCodecContext,
    /// `sti->info != NULL` (find_stream_info has allocated it).
    pub info_present: bool,
    pub nb_decoded_frames: i32,
}

impl DemuxStream {
    #[must_use]
    pub fn new(index: i32) -> Self {
        Self {
            index,
            id: index,
            codecpar: AVCodecParameters::default(),
            time_base: AVRational::new(0, 1),
            start_time: AV_NOPTS_VALUE,
            r_frame_rate: AVRational::new(0, 0),
            avg_frame_rate: AVRational::new(0, 0),
            pts_wrap_bits: 33,
            pts_wrap_behavior: pts_wrap_behavior::IGNORE,
            pts_wrap_reference: AV_NOPTS_VALUE,
            // avformat_new_stream: demuxing streams start at RELATIVE_TS_BASE.
            cur_dts: RELATIVE_TS_BASE,
            first_dts: AV_NOPTS_VALUE,
            last_IP_pts: AV_NOPTS_VALUE,
            last_IP_duration: 0,
            last_dts_for_order_check: AV_NOPTS_VALUE,
            dts_ordered: 0,
            dts_misordered: 0,
            pts_buffer: [AV_NOPTS_VALUE; MAX_REORDER_DELAY + 1],
            pts_reorder_error: [0; MAX_REORDER_DELAY + 1],
            pts_reorder_error_count: [0; MAX_REORDER_DELAY + 1],
            update_initial_durations_done: false,
            need_parsing: need_parsing::NONE,
            skip_samples: 0,
            avctx_inited: false,
            avctx: DemuxCodecContext::default(),
            info_present: false,
            nb_decoded_frames: 0,
        }
    }

    fn codec_desc(&self) -> Option<&'static AVCodecDescriptor> {
        avcodec_descriptor_get(self.codecpar.codec_id)
    }

    fn codec_desc_props(&self) -> i32 {
        self.codec_desc().map_or(0, |d| d.props)
    }
}

/// `AVFormatContext` state used by the ported demux functions.
#[derive(Debug, Default)]
pub struct DemuxContext {
    /// `AVFMT_FLAG_*`.
    pub flags: i32,
    /// `AVFormatContext.debug`.
    pub debug: i32,
    /// `AVFormatContext.ctx_flags`.
    pub ctx_flags: i32,
    /// `s->iformat->name` (for the mov/flv timestamp exception).
    pub iformat_name: String,
    /// `s->iformat->flags`.
    pub iformat_flags: i32,
    pub streams: Vec<DemuxStream>,
    pub packet_buffer: VecDeque<DemuxPacketEntry>,
    pub parse_queue: VecDeque<DemuxPacketEntry>,
    next_seq: u64,
}

impl DemuxContext {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_stream(&mut self) -> &mut DemuxStream {
        let idx = self.streams.len() as i32;
        self.streams.push(DemuxStream::new(idx));
        self.streams.last_mut().unwrap()
    }

    /// Queue a packet at the tail of `packet_buffer` (the C list append).
    pub fn queue_packet(&mut self, pkt: rustmpeg_util::AVPacket) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.packet_buffer.push_back(DemuxPacketEntry { seq, pkt });
    }

    /// Queue a packet at the tail of `parse_queue`.
    pub fn queue_parsed_packet(&mut self, pkt: rustmpeg_util::AVPacket) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.parse_queue.push_back(DemuxPacketEntry { seq, pkt });
    }
}

impl Default for DemuxStream {
    fn default() -> Self {
        Self::new(0)
    }
}

// ---------------------------------------------------------------------------
// Timestamp wrap
// ---------------------------------------------------------------------------

/// `wrap_timestamp()` / [`ff_wrap_timestamp`].
#[must_use]
pub fn ff_wrap_timestamp(st: &DemuxStream, timestamp: i64) -> i64 {
    if st.pts_wrap_behavior != pts_wrap_behavior::IGNORE
        && st.pts_wrap_bits < 64
        && st.pts_wrap_reference != AV_NOPTS_VALUE
        && timestamp != AV_NOPTS_VALUE
    {
        if st.pts_wrap_behavior == pts_wrap_behavior::ADD_OFFSET
            && timestamp < st.pts_wrap_reference
        {
            // C: timestamp + (1ULL << pts_wrap_bits) (converted back to i64)
            return timestamp.wrapping_add((1u64 << st.pts_wrap_bits) as i64);
        } else if st.pts_wrap_behavior == pts_wrap_behavior::SUB_OFFSET
            && timestamp >= st.pts_wrap_reference
        {
            return timestamp.wrapping_sub((1u64 << st.pts_wrap_bits) as i64);
        }
    }
    timestamp
}

// ---------------------------------------------------------------------------
// Frame duration
// ---------------------------------------------------------------------------

/// `av_get_audio_frame_duration2()` (libavcodec/utils.c), common branches.
///
/// Ported: exact bits-per-sample, the fixed packet-duration table, the
/// sample-rate / block-align special cases, frame-bytes-only cases,
/// G.726, a few channel-based ADPCM cases, the `frame_size` fallback and
/// the WMA CBR estimate. The remaining long ADPCM `frame_bytes`/`ch`/`ba`
/// table entries of the C function are not reproduced.
#[must_use]
pub fn av_get_audio_frame_duration2(par: &AVCodecParameters, frame_bytes: i32) -> i32 {
    let id = par.codec_id;
    let sr = par.sample_rate;
    let ch = par.ch_layout.nb_channels;
    let ba = par.block_align;
    let tag = par.codec_tag;
    let frame_size = par.frame_size;
    let bitrate = par.bit_rate;

    let mut bps = av_get_exact_bits_per_sample(id);
    let framecount = if ba > 0 && frame_bytes / ba > 0 {
        frame_bytes / ba
    } else {
        1
    };

    if bps > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps < 32768 {
        return ((i64::from(frame_bytes) * 8) / (i64::from(bps) * i64::from(ch))) as i32;
    }
    bps = par.bits_per_coded_sample;

    match id {
        AV_CODEC_ID_ADPCM_ADX => return 32,
        AV_CODEC_ID_ADPCM_IMA_QT => return 64,
        AV_CODEC_ID_ADPCM_EA_XAS => return 128,
        AV_CODEC_ID_AMR_NB | AV_CODEC_ID_EVRC | AV_CODEC_ID_GSM | AV_CODEC_ID_QCELP
        | AV_CODEC_ID_RA_288 => return 160,
        AV_CODEC_ID_AMR_WB | AV_CODEC_ID_GSM_MS => return 320,
        AV_CODEC_ID_MP1 => return 384,
        AV_CODEC_ID_ATRAC1 => return 512,
        AV_CODEC_ID_ATRAC9 | AV_CODEC_ID_ATRAC3 => {
            if framecount > i32::MAX / 1024 {
                return 0;
            }
            return 1024 * framecount;
        }
        AV_CODEC_ID_ATRAC3P => return 2048,
        AV_CODEC_ID_MP2 | AV_CODEC_ID_MUSEPACK7 => return 1152,
        AV_CODEC_ID_AC3 => return 1536,
        AV_CODEC_ID_FTR => return 1024,
        _ => {}
    }

    if sr > 0 {
        if id == AV_CODEC_ID_TTA {
            return (256i64 * i64::from(sr) / 245) as i32;
        } else if id == AV_CODEC_ID_DST {
            return (588i64 * i64::from(sr) / 44100) as i32;
        } else if id == AV_CODEC_ID_BINKAUDIO_DCT {
            if sr / 22050 > 22 {
                return 0;
            }
            return 480 << (sr / 22050);
        }
        if id == AV_CODEC_ID_MP3 {
            return if sr <= 24000 { 576 } else { 1152 };
        }
    }

    if ba > 0 {
        if id == AV_CODEC_ID_SIPR {
            match ba {
                20 => return 160,
                19 => return 144,
                29 => return 288,
                37 => return 480,
                _ => {}
            }
        } else if id == AV_CODEC_ID_ILBC {
            match ba {
                38 => return 160,
                50 => return 240,
                _ => {}
            }
        }
    }

    if frame_bytes > 0 {
        let d: i64 = match id {
            AV_CODEC_ID_TRUESPEECH => 240 * i64::from(frame_bytes / 32),
            AV_CODEC_ID_NELLYMOSER => 256 * i64::from(frame_bytes / 64),
            AV_CODEC_ID_RA_144 => 160 * i64::from(frame_bytes / 20),
            AV_CODEC_ID_APTX => 4 * i64::from(frame_bytes / 4),
            AV_CODEC_ID_APTX_HD => 4 * i64::from(frame_bytes / 6),
            _ => i64::MIN,
        };
        if d > i64::MIN {
            return if d > 0 && d <= i64::from(i32::MAX) {
                d as i32
            } else {
                0
            };
        }
        if bps > 0 && (id == AV_CODEC_ID_ADPCM_G726 || id == AV_CODEC_ID_ADPCM_G726LE) {
            return frame_bytes * 8 / bps;
        }
        if ch > 0 && ch < i32::MAX / 16 {
            match id {
                AV_CODEC_ID_MACE3 => return 3 * frame_bytes / ch,
                AV_CODEC_ID_MACE6 => return 6 * frame_bytes / ch,
                AV_CODEC_ID_IAC | AV_CODEC_ID_IMC => return 4 * frame_bytes / ch,
                AV_CODEC_ID_INTERPLAY_DPCM => return (frame_bytes - 6 - ch) / ch,
                AV_CODEC_ID_ROQ_DPCM => return (frame_bytes - 8) / ch,
                AV_CODEC_ID_XAN_DPCM => return (frame_bytes - 2 * ch) / ch,
                _ => {}
            }
            if tag != 0 && id == AV_CODEC_ID_SOL_DPCM {
                return if tag == 3 {
                    frame_bytes / ch
                } else {
                    frame_bytes * 2 / ch
                };
            }
            if ba > 0 {
                let blocks = frame_bytes / ba;
                let mut tmp: i64 = 0;
                match id {
                    AV_CODEC_ID_ADPCM_IMA_WAV => {
                        if bps < 2 || bps > 5 {
                            return 0;
                        }
                        tmp = i64::from(blocks)
                            * (1 + i64::from(ba - 4 * ch) / (i64::from(bps) * i64::from(ch)) * 8);
                    }
                    AV_CODEC_ID_ADPCM_IMA_DK4 => {
                        tmp = i64::from(blocks) * (1 + i64::from(ba - 4 * ch) * 2 / i64::from(ch));
                    }
                    AV_CODEC_ID_ADPCM_MS => {
                        tmp = i64::from(blocks) * (2 + i64::from(ba - 7 * ch) * 2 / i64::from(ch));
                    }
                    _ => {}
                }
                if tmp != 0 {
                    if tmp != i64::from(tmp as i32) {
                        return 0;
                    }
                    return tmp as i32;
                }
            }
        }
    }

    // Fall back on using frame_size
    if frame_size > 1 && frame_bytes != 0 {
        return frame_size;
    }

    // For WMA we currently have no other means to calculate duration thus we
    // do it here by assuming CBR, which is true for all known cases.
    if bitrate > 0 && frame_bytes > 0 && sr > 0 && ba > 1 {
        if id == AV_CODEC_ID_WMAV1 || id == AV_CODEC_ID_WMAV2 {
            return ((i64::from(frame_bytes) * 8 * i64::from(sr)) / bitrate) as i32;
        }
    }

    0
}

/// `compute_frame_duration()`: derive the frame duration as `num/den`
/// (0/0 when unknown). `iformat_notimestamps` is
/// `s->iformat->flags & AVFMT_NOTIMESTAMPS`.
#[must_use]
pub fn compute_frame_duration(
    st: &DemuxStream,
    pc: Option<&ParserContext>,
    pkt: &rustmpeg_util::AVPacket,
    iformat_notimestamps: bool,
) -> (i32, i32) {
    let codec_framerate = st.avctx.framerate;
    let mut pnum = 0i32;
    let mut pden = 0i32;

    match st.codecpar.codec_type {
        media_type::VIDEO => {
            if st.r_frame_rate.num != 0 && (pc.is_none() || codec_framerate.num == 0) {
                pnum = st.r_frame_rate.den;
                pden = st.r_frame_rate.num;
            } else if iformat_notimestamps
                && codec_framerate.num == 0
                && st.avg_frame_rate.num != 0
                && st.avg_frame_rate.den != 0
            {
                pnum = st.avg_frame_rate.den;
                pden = st.avg_frame_rate.num;
            } else if i64::from(st.time_base.num) * 1000 > i64::from(st.time_base.den) {
                pnum = st.time_base.num;
                pden = st.time_base.den;
            } else if i64::from(codec_framerate.den) * 1000 > i64::from(codec_framerate.num) {
                let ticks_per_frame = if st.codec_desc_props() & AV_CODEC_PROP_FIELDS != 0 {
                    2
                } else {
                    1
                };
                let (n, d, _) = av_reduce(
                    i64::from(codec_framerate.den),
                    i64::from(codec_framerate.num) * i64::from(ticks_per_frame),
                    i64::from(i32::MAX),
                );
                pnum = n;
                pden = d;

                if let Some(pc) = pc {
                    if pc.repeat_pict != 0 {
                        let (n, d, _) = av_reduce(
                            i64::from(pnum) * (1 + i64::from(pc.repeat_pict)),
                            i64::from(pden),
                            i64::from(i32::MAX),
                        );
                        pnum = n;
                        pden = d;
                    }
                }
                if st.codec_desc_props() & AV_CODEC_PROP_FIELDS != 0 && pc.is_none() {
                    pnum = 0;
                    pden = 0;
                }
            }
        }
        media_type::AUDIO => {
            let (frame_size, sample_rate) = if st.avctx_inited {
                (
                    av_get_audio_frame_duration2(&st.avctx.par, pkt.size() as i32),
                    st.avctx.par.sample_rate,
                )
            } else {
                (
                    av_get_audio_frame_duration2(&st.codecpar, pkt.size() as i32),
                    st.codecpar.sample_rate,
                )
            };
            if frame_size > 0 && sample_rate > 0 {
                pnum = frame_size;
                pden = sample_rate;
            }
        }
        _ => {}
    }
    (pnum, pden)
}

// ---------------------------------------------------------------------------
// PTS reordering
// ---------------------------------------------------------------------------

fn absdiff(a: i64, b: i64) -> u64 {
    if a < b {
        (b as u64).wrapping_sub(a as u64)
    } else {
        (a as u64).wrapping_sub(b as u64)
    }
}

/// `select_from_pts_buffer()`.
pub fn select_from_pts_buffer(
    st: &mut DemuxStream,
    pts_buffer: &mut [i64; MAX_REORDER_DELAY + 1],
    mut dts: i64,
) -> i64 {
    let onein_oneout = st.codecpar.codec_id != AV_CODEC_ID_H264
        && st.codecpar.codec_id != AV_CODEC_ID_HEVC
        && st.codecpar.codec_id != AV_CODEC_ID_VVC;

    if !onein_oneout {
        let delay = st.avctx.has_b_frames;
        // C indexes pts_buffer[0..delay); guard against a bogus delay.
        let delay = (delay.max(0) as usize).min(MAX_REORDER_DELAY + 1);

        if dts == AV_NOPTS_VALUE {
            let mut best_score = i64::MAX;
            for i in 0..delay {
                if st.pts_reorder_error_count[i] != 0 {
                    let score = st.pts_reorder_error[i] / i64::from(st.pts_reorder_error_count[i]);
                    if score < best_score {
                        best_score = score;
                        dts = pts_buffer[i];
                    }
                }
            }
        } else {
            for i in 0..delay {
                if pts_buffer[i] != AV_NOPTS_VALUE {
                    let mut diff = absdiff(pts_buffer[i], dts);
                    if diff > (i64::MAX - st.pts_reorder_error[i]) as u64 {
                        diff = i64::MAX as u64;
                    } else {
                        diff += st.pts_reorder_error[i] as u64;
                    }
                    st.pts_reorder_error[i] = diff as i64;
                    st.pts_reorder_error_count[i] = st.pts_reorder_error_count[i].wrapping_add(1);
                    if st.pts_reorder_error_count[i] > 250 {
                        st.pts_reorder_error[i] >>= 1;
                        st.pts_reorder_error_count[i] >>= 1;
                    }
                }
            }
        }
    }

    if dts == AV_NOPTS_VALUE {
        dts = pts_buffer[0];
    }
    dts
}

/// Walk the packet list in C order (`packet_buffer` then `parse_queue`).
/// `f` returns false to stop. Returns `(in_parse_queue, index)` of the last
/// visited entry, or None when the list was exhausted.
fn walk_packets<F>(
    packet_buffer: &mut VecDeque<DemuxPacketEntry>,
    parse_queue: &mut VecDeque<DemuxPacketEntry>,
    mut f: F,
) -> Option<(bool, usize)>
where
    F: FnMut(&mut DemuxPacketEntry) -> bool,
{
    for i in 0..packet_buffer.len() {
        if !f(&mut packet_buffer[i]) {
            return Some((false, i));
        }
    }
    for i in 0..parse_queue.len() {
        if !f(&mut parse_queue[i]) {
            return Some((true, i));
        }
    }
    None
}

fn entry_at<'a>(
    packet_buffer: &'a VecDeque<DemuxPacketEntry>,
    parse_queue: &'a VecDeque<DemuxPacketEntry>,
    pos: (bool, usize),
) -> &'a DemuxPacketEntry {
    if pos.0 {
        &parse_queue[pos.1]
    } else {
        &packet_buffer[pos.1]
    }
}

fn has_decode_delay_been_guessed(st: &DemuxStream) -> bool {
    if st.codecpar.codec_id != AV_CODEC_ID_H264 {
        return true;
    }
    if !st.info_present {
        // if we have left find_stream_info then nb_decoded_frames won't
        // increase anymore for stream copy
        return true;
    }
    if st.avctx.has_b_frames < 3 {
        st.nb_decoded_frames >= 7
    } else if st.avctx.has_b_frames < 4 {
        st.nb_decoded_frames >= 18
    } else {
        st.nb_decoded_frames >= 20
    }
}

/// `update_dts_from_pts()`: re-order the PTS window and update packet DTS
/// in place.
fn update_dts_from_pts(
    st: &mut DemuxStream,
    packet_buffer: &mut VecDeque<DemuxPacketEntry>,
    parse_queue: &mut VecDeque<DemuxPacketEntry>,
    stream_index: i32,
) {
    let delay = st.avctx.has_b_frames;
    let mut pts_buffer = [AV_NOPTS_VALUE; MAX_REORDER_DELAY + 1];

    walk_packets(packet_buffer, parse_queue, |e| {
        if e.pkt.stream_index != stream_index {
            return true;
        }
        if e.pkt.pts != AV_NOPTS_VALUE && delay <= MAX_REORDER_DELAY as i32 {
            pts_buffer[0] = e.pkt.pts;
            let mut i = 0usize;
            while i < delay.max(0) as usize
                && i < MAX_REORDER_DELAY
                && pts_buffer[i] > pts_buffer[i + 1]
            {
                pts_buffer.swap(i, i + 1);
                i += 1;
            }
            e.pkt.dts = select_from_pts_buffer(st, &mut pts_buffer, e.pkt.dts);
        }
        true
    });
}

/// `update_initial_timestamps()`: shift the relative timestamps of queued
/// packets once the first real DTS is known.
fn update_initial_timestamps(
    st: &mut DemuxStream,
    packet_buffer: &mut VecDeque<DemuxPacketEntry>,
    parse_queue: &mut VecDeque<DemuxPacketEntry>,
    stream_index: i32,
    dts: i64,
    pts_in: i64,
    pkt_flags: i32,
) {
    if st.first_dts != AV_NOPTS_VALUE
        || dts == AV_NOPTS_VALUE
        || st.cur_dts == AV_NOPTS_VALUE
        || st.cur_dts < i64::from(i32::MIN) + RELATIVE_TS_BASE
        || dts < i64::from(i32::MIN) + st.cur_dts.wrapping_sub(RELATIVE_TS_BASE)
        || is_relative(dts)
    {
        return;
    }

    st.first_dts = dts.wrapping_sub(st.cur_dts.wrapping_sub(RELATIVE_TS_BASE));
    st.cur_dts = dts;
    let shift = (st.first_dts as u64).wrapping_sub(RELATIVE_TS_BASE as u64);

    let mut pts = pts_in;
    if is_relative(pts) {
        pts = pts.wrapping_add(shift as i64);
    }

    let time_base = st.time_base;
    let sample_rate = st.codecpar.sample_rate;
    let codec_type = st.codecpar.codec_type;
    let skip_samples = st.skip_samples;

    walk_packets(packet_buffer, parse_queue, |e| {
        if e.pkt.stream_index != stream_index {
            return true;
        }
        if is_relative(e.pkt.pts) {
            e.pkt.pts = e.pkt.pts.wrapping_add(shift as i64);
        }
        if is_relative(e.pkt.dts) {
            e.pkt.dts = e.pkt.dts.wrapping_add(shift as i64);
        }
        if st.start_time == AV_NOPTS_VALUE && e.pkt.pts != AV_NOPTS_VALUE {
            st.start_time = e.pkt.pts;
            if codec_type == media_type::AUDIO && sample_rate != 0 {
                st.start_time = av_sat_add64(
                    st.start_time,
                    av_rescale_q(skip_samples, AVRational::new(1, sample_rate), time_base),
                );
            }
        }
        true
    });

    if has_decode_delay_been_guessed(st) {
        update_dts_from_pts(st, packet_buffer, parse_queue, stream_index);
    }

    if st.start_time == AV_NOPTS_VALUE {
        if st.codecpar.codec_type == media_type::AUDIO || pkt_flags & pkt_flag::DISCARD == 0 {
            st.start_time = pts;
        }
        if st.codecpar.codec_type == media_type::AUDIO && st.codecpar.sample_rate != 0 {
            st.start_time = av_sat_add64(
                st.start_time,
                av_rescale_q(
                    st.skip_samples,
                    AVRational::new(1, st.codecpar.sample_rate),
                    st.time_base,
                ),
            );
        }
    }
}

/// `update_initial_durations()`: propagate the first known duration to
/// queued packets that have no timestamps yet.
fn update_initial_durations(
    st: &mut DemuxStream,
    packet_buffer: &mut VecDeque<DemuxPacketEntry>,
    parse_queue: &mut VecDeque<DemuxPacketEntry>,
    stream_index: i32,
    duration: i64,
) {
    let mut cur_dts = RELATIVE_TS_BASE;

    if st.first_dts != AV_NOPTS_VALUE {
        if st.update_initial_durations_done {
            return;
        }
        st.update_initial_durations_done = true;
        cur_dts = st.first_dts;
        let stopped = walk_packets(packet_buffer, parse_queue, |e| {
            if e.pkt.stream_index == stream_index {
                if e.pkt.pts != e.pkt.dts || e.pkt.dts != AV_NOPTS_VALUE || e.pkt.duration != 0 {
                    return false;
                }
                cur_dts = cur_dts.wrapping_sub(duration);
            }
            true
        });
        if let Some(pos) = stopped {
            if entry_at(packet_buffer, parse_queue, pos).pkt.dts != st.first_dts {
                return;
            }
        } else {
            return;
        }
        st.first_dts = cur_dts;
    } else if st.cur_dts != RELATIVE_TS_BASE {
        return;
    }

    let has_b_frames = st.avctx.has_b_frames;
    let first_dts = st.first_dts;
    let stopped = walk_packets(packet_buffer, parse_queue, |e| {
        if e.pkt.stream_index != stream_index {
            return true;
        }
        let sat = av_sat_add64(cur_dts, duration);
        let wrap = cur_dts.wrapping_add(duration);
        if (e.pkt.pts == e.pkt.dts || e.pkt.pts == AV_NOPTS_VALUE)
            && (e.pkt.dts == AV_NOPTS_VALUE
                || e.pkt.dts == first_dts
                || e.pkt.dts == RELATIVE_TS_BASE)
            && e.pkt.duration == 0
            && sat == wrap
        {
            e.pkt.dts = cur_dts;
            if has_b_frames == 0 {
                e.pkt.pts = cur_dts;
            }
            e.pkt.duration = duration;
        } else {
            return false;
        }
        cur_dts = e.pkt.dts.wrapping_add(e.pkt.duration);
        true
    });
    if stopped.is_none() {
        st.cur_dts = cur_dts;
    }
}

// ---------------------------------------------------------------------------
// compute_pkt_fields
// ---------------------------------------------------------------------------

/// `compute_pkt_fields()`: fill in missing PTS/DTS/duration of a demuxed
/// packet before it is returned. Returns nothing (C `void`).
pub fn compute_pkt_fields(
    ctx: &mut DemuxContext,
    stream_index: usize,
    pc: Option<&ParserContext>,
    pkt: &mut rustmpeg_util::AVPacket,
    next_dts: i64,
    next_pts: i64,
) {
    let DemuxContext {
        flags,
        iformat_name,
        iformat_flags,
        streams,
        packet_buffer,
        parse_queue,
        ..
    } = ctx;
    let st = &mut streams[stream_index];

    let onein_oneout = st.codecpar.codec_id != AV_CODEC_ID_H264
        && st.codecpar.codec_id != AV_CODEC_ID_HEVC
        && st.codecpar.codec_id != AV_CODEC_ID_VVC
        && st.codecpar.codec_id != AV_CODEC_ID_IMM6;

    if *flags & crate::context::flags::NOFILLIN != 0 {
        return;
    }

    if st.codecpar.codec_type == media_type::VIDEO && pkt.dts != AV_NOPTS_VALUE {
        if pkt.dts == pkt.pts && st.last_dts_for_order_check != AV_NOPTS_VALUE {
            if st.last_dts_for_order_check <= pkt.dts {
                st.dts_ordered += 1;
            } else {
                st.dts_misordered += 1;
            }
            if st.dts_ordered + st.dts_misordered > 250 {
                st.dts_ordered >>= 1;
                st.dts_misordered >>= 1;
            }
        }

        st.last_dts_for_order_check = pkt.dts;
        if st.dts_ordered < 8 * st.dts_misordered && pkt.dts == pkt.pts {
            pkt.dts = AV_NOPTS_VALUE;
        }
    }

    if *flags & crate::context::flags::IGNDTS != 0 && pkt.pts != AV_NOPTS_VALUE {
        pkt.dts = AV_NOPTS_VALUE;
    }

    if let Some(pc) = pc {
        if pc.pict_type == rustmpeg_util::frame::picture_type::B && st.avctx.has_b_frames == 0 {
            st.avctx.has_b_frames = 1;
        }
    }

    // do we have a video B-frame ?
    let delay = st.avctx.has_b_frames;
    let mut presentation_delayed = false;

    if delay != 0 && pc.is_some_and(|p| p.pict_type != rustmpeg_util::frame::picture_type::B) {
        presentation_delayed = true;
    }

    if pkt.pts != AV_NOPTS_VALUE
        && pkt.dts != AV_NOPTS_VALUE
        && st.pts_wrap_bits < 63
        && pkt.dts > i64::MIN + (1i64 << st.pts_wrap_bits)
        && pkt.dts.wrapping_sub(1i64 << (st.pts_wrap_bits - 1)) > pkt.pts
    {
        if is_relative(st.cur_dts)
            || pkt.dts.wrapping_sub(1i64 << (st.pts_wrap_bits - 1)) > st.cur_dts
        {
            pkt.dts = pkt.dts.wrapping_sub(1i64 << st.pts_wrap_bits);
        } else {
            pkt.pts = pkt.pts.wrapping_add(1i64 << st.pts_wrap_bits);
        }
    }

    // Some MPEG-2 in MPEG-PS lack dts (issue #171 / input_file.mpg).
    if delay == 1 && pkt.dts == pkt.pts && pkt.dts != AV_NOPTS_VALUE && presentation_delayed {
        if iformat_name.as_str() != "mov,mp4,m4a,3gp,3g2,mj2" && iformat_name.as_str() != "flv" {
            pkt.dts = AV_NOPTS_VALUE;
        }
    }

    // (AVRational) { pkt->duration, 1 }: num is int, so the i64 duration is
    // truncated exactly like the C compound literal.
    let mut duration = av_mul_q(AVRational::new(pkt.duration as i32, 1), st.time_base);
    if pkt.duration <= 0 {
        let (num, den) = compute_frame_duration(
            st,
            pc,
            pkt,
            *iformat_flags & crate::format::AVFMT_NOTIMESTAMPS != 0,
        );
        if den != 0 && num != 0 {
            duration = AVRational::new(num, den);
            pkt.duration = av_rescale_rnd(
                1,
                i64::from(num) * i64::from(st.time_base.den),
                i64::from(den) * i64::from(st.time_base.num),
                AvRounding::Down,
            );
        }
    }

    if pkt.duration > 0 && (!packet_buffer.is_empty() || !parse_queue.is_empty()) {
        update_initial_durations(
            st,
            packet_buffer,
            parse_queue,
            pkt.stream_index,
            pkt.duration,
        );
    }

    // Correct timestamps with byte offset if demuxers only have timestamps
    // on packet boundaries.
    if let Some(pc) = pc {
        if st.need_parsing == need_parsing::TIMESTAMPS && pkt.size() != 0 {
            let offset = av_rescale(pc.offset, pkt.duration, pkt.size() as i64);
            if pkt.pts != AV_NOPTS_VALUE {
                pkt.pts = pkt.pts.wrapping_add(offset);
            }
            if pkt.dts != AV_NOPTS_VALUE {
                pkt.dts = pkt.dts.wrapping_add(offset);
            }
        }
    }

    // This may be redundant, but it should not hurt.
    if pkt.dts != AV_NOPTS_VALUE && pkt.pts != AV_NOPTS_VALUE && pkt.pts > pkt.dts {
        presentation_delayed = true;
    }

    // Interpolate PTS and DTS if they are not present. We skip H264
    // currently because delay and has_b_frames are not reliably set.
    if (delay == 0 || (delay == 1 && pc.is_some())) && onein_oneout {
        if presentation_delayed {
            if pkt.dts == AV_NOPTS_VALUE {
                pkt.dts = st.last_IP_pts;
            }
            update_initial_timestamps(
                st,
                packet_buffer,
                parse_queue,
                pkt.stream_index,
                pkt.dts,
                pkt.pts,
                pkt.flags,
            );
            if pkt.dts == AV_NOPTS_VALUE {
                pkt.dts = st.cur_dts;
            }

            // This is tricky: the dts must be incremented by the duration
            // of the frame we are displaying, i.e. the last I- or P-frame.
            if st.last_IP_duration == 0 && (pkt.duration as u64) <= i32::MAX as u64 {
                st.last_IP_duration = pkt.duration as i32;
            }
            if pkt.dts != AV_NOPTS_VALUE {
                st.cur_dts = av_sat_add64(pkt.dts, i64::from(st.last_IP_duration));
            }
            if pkt.dts != AV_NOPTS_VALUE
                && pkt.pts == AV_NOPTS_VALUE
                && st.last_IP_duration > 0
                && (st.cur_dts as u64)
                    .wrapping_sub(next_dts as u64)
                    .wrapping_add(1)
                    <= 2
                && next_dts != next_pts
                && next_pts != AV_NOPTS_VALUE
            {
                pkt.pts = next_dts;
            }

            if (pkt.duration as u64) <= i32::MAX as u64 {
                st.last_IP_duration = pkt.duration as i32;
            }
            st.last_IP_pts = pkt.pts;
            // Cannot compute PTS if not present (we can compute it only
            // by knowing the future).
        } else if pkt.pts != AV_NOPTS_VALUE || pkt.dts != AV_NOPTS_VALUE || pkt.duration > 0 {
            // presentation is not delayed : PTS and DTS are the same
            if pkt.pts == AV_NOPTS_VALUE {
                pkt.pts = pkt.dts;
            }
            update_initial_timestamps(
                st,
                packet_buffer,
                parse_queue,
                pkt.stream_index,
                pkt.pts,
                pkt.pts,
                pkt.flags,
            );
            if pkt.pts == AV_NOPTS_VALUE {
                pkt.pts = st.cur_dts;
            }
            pkt.dts = pkt.pts;
            if pkt.pts != AV_NOPTS_VALUE && duration.num >= 0 {
                st.cur_dts = av_add_stable(st.time_base, pkt.pts, duration, 1);
            }
        }
    }

    if pkt.pts != AV_NOPTS_VALUE && delay <= MAX_REORDER_DELAY as i32 {
        st.pts_buffer[0] = pkt.pts;
        let mut i = 0usize;
        while i < delay.max(0) as usize
            && i < MAX_REORDER_DELAY
            && st.pts_buffer[i] > st.pts_buffer[i + 1]
        {
            st.pts_buffer.swap(i, i + 1);
            i += 1;
        }

        if has_decode_delay_been_guessed(st) {
            let mut pts_buffer = st.pts_buffer;
            pkt.dts = select_from_pts_buffer(st, &mut pts_buffer, pkt.dts);
            st.pts_buffer = pts_buffer;
        }
    }
    // We skipped it above so we try here.
    if !onein_oneout {
        // This should happen on the first packet
        update_initial_timestamps(
            st,
            packet_buffer,
            parse_queue,
            pkt.stream_index,
            pkt.dts,
            pkt.pts,
            pkt.flags,
        );
    }
    if pkt.dts > st.cur_dts {
        st.cur_dts = pkt.dts;
    }

    // update flags
    if st.codecpar.codec_type == media_type::DATA
        || avcodec_descriptor_get(st.codecpar.codec_id).is_some_and(|d| {
            d.props & rustmpeg_codec_core::codec_desc::AV_CODEC_PROP_INTRA_ONLY != 0
        })
    {
        pkt.flags |= pkt_flag::KEY;
    }
}

// ---------------------------------------------------------------------------
// Standard frame rates
// ---------------------------------------------------------------------------

/// `get_std_framerate()`: the `MAX_STD_TIMEBASES` standard frame rates in
/// units of 1/12/1001 (approximately).
#[must_use]
pub fn get_std_framerate(i: i32) -> i32 {
    let mut i = i;
    if i < 30 * 12 {
        return (i + 1) * 1001;
    }
    i -= 30 * 12;

    if i < 30 {
        return (i + 31) * 1001 * 12;
    }
    i -= 30;

    if i < 3 {
        return [80, 120, 240][i as usize] * 1001 * 12;
    }
    i -= 3;

    [24, 30, 60, 12, 15, 48][i as usize] * 1000 * 12
}

/// `tb_unreliable()`: heuristic deciding whether `st->time_base` (or the
/// codec framerate) is too coarse to trust.
#[must_use]
pub fn tb_unreliable(ctx_flags: i32, st: &DemuxStream) -> i32 {
    let desc_props = st.codec_desc_props();
    let mul = AVRational::new(
        if desc_props & AV_CODEC_PROP_FIELDS != 0 {
            2
        } else {
            1
        },
        1,
    );
    let time_base = if st.avctx.framerate.num != 0 {
        av_mul_q(st.avctx.framerate, mul).inv_q()
    } else if ctx_flags & ctx_flags::NOHEADER != 0 || st.codecpar.codec_type == media_type::AUDIO {
        AVRational::new(0, 1)
    } else {
        st.time_base
    };

    if i64::from(time_base.den) >= 101 * i64::from(time_base.num)
        || i64::from(time_base.den) < 5 * i64::from(time_base.num)
        // The C code reads c->codec_tag/codec_id from the opened codec
        // context, which avcodec_parameters_to_context() fills from
        // codecpar; use codecpar directly.
        || st.codecpar.codec_tag == u32::from_le_bytes(*b"mp4v")
        || st.codecpar.codec_id == AV_CODEC_ID_MPEG2VIDEO
        || st.codecpar.codec_id == AV_CODEC_ID_GIF
        || st.codecpar.codec_id == AV_CODEC_ID_HEVC
        || st.codecpar.codec_id == AV_CODEC_ID_H264
    {
        1
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// r_frame_rate estimation
// ---------------------------------------------------------------------------

/// `FFStreamInfo` fields used by the r_frame_rate estimator.
#[derive(Debug, Clone)]
pub struct RfpsInfo {
    pub last_dts: i64,
    pub duration_gcd: i64,
    pub duration_count: i32,
    pub rfps_duration_sum: i64,
    /// `double (*duration_error)[2][MAX_STD_TIMEBASES]`.
    pub duration_error: Option<Box<[[[f64; MAX_STD_TIMEBASES]; 2]; 2]>>,
    pub codec_info_duration: i64,
}

impl Default for RfpsInfo {
    fn default() -> Self {
        Self {
            last_dts: AV_NOPTS_VALUE,
            duration_gcd: 0,
            duration_count: 0,
            rfps_duration_sum: 0,
            duration_error: None,
            codec_info_duration: 0,
        }
    }
}

/// `llrint()` with the default round-to-nearest-even mode.
fn llrint(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// `ff_rfps_add_frame()`: feed one packet timestamp into the standard
/// frame-rate error accumulators.
pub fn ff_rfps_add_frame(st: &mut DemuxStream, info: &mut RfpsInfo, ts: i64) -> i32 {
    let last = info.last_dts;

    if ts != AV_NOPTS_VALUE
        && last != AV_NOPTS_VALUE
        && ts > last
        && (ts as u64).wrapping_sub(last as u64) < i64::MAX as u64
    {
        let dts = (if is_relative(ts) {
            ts.wrapping_sub(RELATIVE_TS_BASE)
        } else {
            ts
        }) as f64
            * st.time_base.q2d();
        let duration = ts.wrapping_sub(last);

        let errors = info
            .duration_error
            .get_or_insert_with(|| Box::new([[[0.0; MAX_STD_TIMEBASES]; 2]; 2]));

        for i in 0..MAX_STD_TIMEBASES {
            if errors[0][1][i] < 1e10 {
                let framerate = get_std_framerate(i as i32);
                let sdts = dts * f64::from(framerate) / f64::from(1001 * 12);
                for j in 0..2 {
                    let ticks = llrint(sdts + j as f64 * 0.5);
                    let error = sdts - ticks as f64 + j as f64 * 0.5;
                    errors[j][0][i] += error;
                    errors[j][1][i] += error * error;
                }
            }
        }
        if info.rfps_duration_sum <= i64::MAX.wrapping_sub(duration) {
            info.duration_count += 1;
            info.rfps_duration_sum = info.rfps_duration_sum.wrapping_add(duration);
        }

        if info.duration_count % 10 == 0 {
            let n = f64::from(info.duration_count);
            for i in 0..MAX_STD_TIMEBASES {
                if errors[0][1][i] < 1e10 {
                    let a0 = errors[0][0][i] / n;
                    let error0 = errors[0][1][i] / n - a0 * a0;
                    let a1 = errors[1][0][i] / n;
                    let error1 = errors[1][1][i] / n - a1 * a1;
                    if error0 > 0.04 && error1 > 0.04 {
                        errors[0][1][i] = 2e10;
                        errors[1][1][i] = 2e10;
                    }
                }
            }
        }

        // ignore the first 4 values, they might have some random jitter
        if info.duration_count > 3 && is_relative(ts) == is_relative(last) {
            info.duration_gcd = rustmpeg_util::av_gcd(info.duration_gcd, duration);
        }
    }
    if ts != AV_NOPTS_VALUE {
        info.last_dts = ts;
    }
    0
}

/// `ff_rfps_calculate()`: derive `r_frame_rate`/`avg_frame_rate` for every
/// video stream from the accumulated errors, then reset the accumulators.
pub fn ff_rfps_calculate(ctx: &mut DemuxContext, infos: &mut [RfpsInfo]) {
    for i in 0..ctx.streams.len() {
        let st = &mut ctx.streams[i];
        if st.codecpar.codec_type != media_type::VIDEO {
            continue;
        }
        let info = &mut infos[i];
        let unreliable = tb_unreliable(ctx.ctx_flags, st) != 0;

        // C divides by 500 * time_base.num here; guard the num == 0 case
        // (undefined behavior in C) with i64::MAX.
        let gcd_threshold = if st.time_base.num != 0 {
            1.max(i64::from(st.time_base.den) / (500 * i64::from(st.time_base.num)))
        } else {
            i64::MAX
        };

        if unreliable
            && info.duration_count > 15
            && info.duration_gcd > gcd_threshold
            && st.r_frame_rate.num == 0
            && (st.time_base.num == 0 || info.duration_gcd < i64::MAX / i64::from(st.time_base.num))
        {
            let (n, d, _) = av_reduce(
                i64::from(st.time_base.den),
                i64::from(st.time_base.num) * info.duration_gcd,
                i64::from(i32::MAX),
            );
            st.r_frame_rate = AVRational::new(n, d);
        }
        if info.duration_count > 1 && st.r_frame_rate.num == 0 && unreliable {
            let mut num = 0;
            let mut best_error = 0.01;
            let ref_rate = if st.r_frame_rate.num != 0 {
                st.r_frame_rate
            } else {
                st.time_base.inv_q()
            };

            for j in 0..MAX_STD_TIMEBASES {
                if info.codec_info_duration != 0
                    && (info.codec_info_duration as f64) * st.time_base.q2d()
                        < (1001.0 * 11.5) / f64::from(get_std_framerate(j as i32))
                {
                    continue;
                }
                if info.codec_info_duration == 0 && get_std_framerate(j as i32) < 1001 * 12 {
                    continue;
                }
                if st.time_base.q2d() * (info.rfps_duration_sum as f64)
                    / f64::from(info.duration_count)
                    < (1001.0 * 12.0 * 0.8) / f64::from(get_std_framerate(j as i32))
                {
                    continue;
                }

                for k in 0..2 {
                    let n = f64::from(info.duration_count);
                    let Some(errors) = info.duration_error.as_ref() else {
                        continue;
                    };
                    let a = errors[k][0][j] / n;
                    let error = errors[k][1][j] / n - a * a;

                    if error < best_error && best_error > 0.000_000_001 {
                        best_error = error;
                        num = get_std_framerate(j as i32);
                    }
                }
            }
            // do not increase frame rate by more than 1 % in order to match a
            // standard rate.
            if num != 0
                && (ref_rate.num == 0
                    || f64::from(num) / f64::from(12 * 1001) < 1.01 * ref_rate.q2d())
            {
                let (n, d, _) =
                    av_reduce(i64::from(num), i64::from(12 * 1001), i64::from(i32::MAX));
                st.r_frame_rate = AVRational::new(n, d);
            }
        }
        if st.avg_frame_rate.num == 0
            && st.r_frame_rate.num != 0
            && info.rfps_duration_sum != 0
            && info.codec_info_duration <= 0
            && info.duration_count > 2
            && (1.0 / (st.r_frame_rate.q2d() * st.time_base.q2d())
                - info.rfps_duration_sum as f64 / f64::from(info.duration_count))
            .abs()
                <= 1.0
        {
            st.avg_frame_rate = st.r_frame_rate;
        }

        info.duration_error = None;
        info.last_dts = AV_NOPTS_VALUE;
        info.duration_count = 0;
        info.rfps_duration_sum = 0;
    }
}
