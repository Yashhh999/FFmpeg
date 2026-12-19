//! `libavformat/movenchint.c` (`FFmpeg` release/9.1) literal port: RTP hint
//! sample generation for the MOV/MP4 muxer (hint sample queue, media segment
//! matching, constructor writing and the `RTPsample` payload).
//!
//! Workspace mappings (the C types do not exist verbatim here):
//! * `AVIOContext` -> `rustmpeg_format_core::aviobuf::AVIOContext`; the
//!   dynamic-buffer helpers are `avio_open_dyn_buf()`, `avio_close_dyn_buf()`,
//!   `ffio_open_dyn_packet_buf()` and `ffio_free_dyn_buf()`.
//! * `MOVTrack` hint fields (`movenc.h`) -> [`HintTrack`]; `MOVTrack.sample_queue`
//!   -> [`HintSampleQueue`]. `MOVMuxContext.pkt` is the caller's
//!   `hint_pkt: &mut AVPacket`.
//! * `AVPacket` -> `rustmpeg_util::frame::AVPacket`.
//! * `trk->rtp_ctx` -> [`RtpChainCtx`]; the RTP muxer itself
//!   (`ff_rtp_chain_mux_open()`, `ff_write_chained()`, `av_write_trailer()`)
//!   lives in `libavformat/rtpenc*.c`, a separate PENDING entry, and is
//!   injected as a closure / left to the caller.
//! * `ff_mov_write_packet()` (movenc.c) is injected as the
//!   `write_hint_packet` closure; `av_packet_unref()` is modeled by resetting
//!   the packet fields (there is no `av_packet_unref` in this workspace).
//! * `HintSample.data` is owned (`Vec<u8>`) from the moment it is queued:
//!   the C code keeps a borrowed pointer until `sample_queue_retain()`, but
//!   the bytes are identical, so the observable hint output is identical.
//!
//! Documented limits: `av_log` diagnostics and `av_malloc` failure are not
//! modeled (Rust allocation aborts); the RTP muxer integration is a boundary
//! owned by the caller.

#![allow(non_upper_case_globals)]
// The port keeps the C `int`/`uint32_t` arithmetic of the upstream file, so
// the corresponding casts are intentional (overflow behavior is matched with
// `wrapping_*` where C wraps).
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names
)]

use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_DATA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::aviobuf::{
    AVIOContext, DynBuffer, SEEK_SET, avio_close_dyn_buf, avio_open_dyn_buf, ffio_free_dyn_buf,
    ffio_open_dyn_packet_buf,
};
use rustmpeg_util::AV_NOPTS_VALUE;
use rustmpeg_util::frame::AVPacket;
use rustmpeg_util::intreadwrite::{av_rb16, av_rb32};

use crate::isom::mktag;

/// `RTP_MAX_PACKET_SIZE` (`movenc.h`).
pub const RTP_MAX_PACKET_SIZE: i32 = 1450;

// `AVERROR(EINVAL)` / `AVERROR(ENOMEM)` / `AVERROR(ENOENT)` (error.h style).
const ENOENT: i32 = -2;
const ENOMEM: i32 = -12;

/// `RTP_PT_IS_RTCP(x)` (`rtp.h`).
#[inline]
#[must_use]
pub const fn rtp_pt_is_rtcp(x: u8) -> bool {
    (x >= 192 && x <= 195) || (x >= 200 && x <= 210)
}

/// `HintSample` (`movenc.h`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HintSample {
    pub data: Vec<u8>,
    pub size: i32,
    pub sample_number: i32,
    pub offset: i32,
}

/// `HintSampleQueue` (`movenc.h`): `samples` is the C `samples` array and
/// `samples.len()` is `len` (`size` is the Vec capacity).
#[derive(Debug, Clone, Default)]
pub struct HintSampleQueue {
    pub samples: Vec<HintSample>,
}

/// The hint-related `MOVTrack` fields used by `movenchint.c`.
#[derive(Debug, Clone)]
pub struct HintTrack {
    pub tag: u32,
    pub timescale: u32,
    pub par: AVCodecParameters,
    /// The track that hints this track, -1 if none.
    pub hint_track: i32,
    pub nb_src_track: i32,
    /// Tracks that this hint track describes.
    pub src_track: Vec<i32>,
    pub prev_rtp_ts: u32,
    pub cur_rtp_ts_unwrapped: i64,
    pub max_packet_size: u32,
    pub sample_queue: HintSampleQueue,
}

impl Default for HintTrack {
    fn default() -> Self {
        Self {
            tag: 0,
            timescale: 0,
            par: AVCodecParameters::default(),
            hint_track: -1,
            nb_src_track: 0,
            src_track: Vec::new(),
            prev_rtp_ts: 0,
            cur_rtp_ts_unwrapped: 0,
            max_packet_size: 0,
            sample_queue: HintSampleQueue::default(),
        }
    }
}

/// `trk->rtp_ctx` (only its `pb` is used by this file; the RTP muxer state
/// stays with the caller).
#[derive(Default)]
pub struct RtpChainCtx {
    pub pb: Option<AVIOContext<DynBuffer>>,
}

// ---------------------------------------------------------------------------
// Sample queue
// ---------------------------------------------------------------------------

/// Remove the first sample from the sample queue.
pub fn sample_queue_pop(queue: &mut HintSampleQueue) {
    if queue.samples.is_empty() {
        return;
    }
    queue.samples.remove(0);
}

/// Empty the sample queue, releasing all memory.
pub fn sample_queue_free(queue: &mut HintSampleQueue) {
    queue.samples.clear();
}

/// Add a sample to the queue.
///
/// C stores a reference to `data` here and copies it later in
/// `sample_queue_retain()`; this port copies eagerly (identical bytes).
pub fn sample_queue_push(queue: &mut HintSampleQueue, data: &[u8], sample: i32) {
    // No need to keep track of smaller samples, since describing them
    // with immediates is more efficient.
    if data.len() <= 14 {
        return;
    }
    queue.samples.push(HintSample {
        data: data.to_vec(),
        size: data.len() as i32,
        sample_number: sample,
        offset: 0,
    });
}

/// `sample_queue_retain()`: make local copies of all referenced sample data.
///
/// [`sample_queue_push`] already owns its data in this port, so there is
/// nothing left to copy.
pub fn sample_queue_retain(_queue: &mut HintSampleQueue) {}

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

/// Find matches of `needle[n_pos..]` within `haystack`. If a sufficiently
/// large match is found, matching bytes before `n_pos` are included in the
/// match, too (within the limits of the arrays).
///
/// Returns 0 if a match was found, -1 if not.
pub fn match_segments(
    haystack: &[u8],
    needle: &[u8],
    n_pos: i32,
    match_h_offset_ptr: &mut i32,
    match_n_offset_ptr: &mut i32,
    match_len_ptr: &mut i32,
) -> i32 {
    let h_len = haystack.len() as i32;
    let n_len = needle.len() as i32;

    let mut h_pos = 0i32;
    while h_pos < h_len {
        let mut match_len = 0i32;

        // Check how many bytes match at needle[n_pos] and haystack[h_pos].
        while h_pos + match_len < h_len
            && n_pos + match_len < n_len
            && needle[(n_pos + match_len) as usize] == haystack[(h_pos + match_len) as usize]
        {
            match_len += 1;
        }
        if match_len > 8 {
            // If a sufficiently large match was found, try to expand
            // the matched segment backwards.
            let mut match_h_pos = h_pos;
            let mut match_n_pos = n_pos;
            while match_n_pos > 0
                && match_h_pos > 0
                && needle[(match_n_pos - 1) as usize] == haystack[(match_h_pos - 1) as usize]
            {
                match_n_pos -= 1;
                match_h_pos -= 1;
                match_len += 1;
            }
            if match_len > 14 {
                *match_h_offset_ptr = match_h_pos;
                *match_n_offset_ptr = match_n_pos;
                *match_len_ptr = match_len;
                return 0;
            }
        }

        h_pos += 1;
    }
    -1
}

/// Look for segments in samples in the sample queue matching the data in
/// `data`. Samples not matching are removed from the queue. If a match is
/// found, the next time it will look for matches starting from the end of
/// the previous matched segment.
///
/// Returns 0 if a match was found, -1 if not.
pub fn find_sample_match(
    data: &[u8],
    queue: &mut HintSampleQueue,
    pos: &mut i32,
    match_sample: &mut i32,
    match_offset: &mut i32,
    match_len: &mut i32,
) -> i32 {
    while !queue.samples.is_empty() {
        let size = queue.samples[0].size;

        // If looking for matches in a new sample, skip the first 5 bytes,
        // since they often may be modified/removed in the output packet.
        if queue.samples[0].offset == 0 && queue.samples[0].size > 5 {
            queue.samples[0].offset = 5;
        }

        let mut h_offset = 0;
        let mut n_offset = 0;
        let mut len = 0;
        let matched = {
            let sample = &queue.samples[0];
            match_segments(
                data,
                &sample.data,
                sample.offset,
                &mut h_offset,
                &mut n_offset,
                &mut len,
            ) == 0
        };

        if matched {
            *match_sample = queue.samples[0].sample_number;
            *pos = h_offset;
            *match_offset = n_offset;
            *match_len = len;
            // Next time, look for matches at this offset, with a little
            // margin to this match.
            queue.samples[0].offset = n_offset + len + 5;
            if queue.samples[0].offset + 10 >= queue.samples[0].size {
                sample_queue_pop(queue); // Not enough useful data left
            }
            return 0;
        }

        if queue.samples[0].offset < 10 && size > 20 {
            // No match found from the start of the sample,
            // try from the middle of the sample instead.
            queue.samples[0].offset = size / 2;
        } else {
            // No match for this sample, remove it.
            sample_queue_pop(queue);
        }
    }
    -1
}

// ---------------------------------------------------------------------------
// Hint payload writing
// ---------------------------------------------------------------------------

/// Write an immediate constructor (inline data).
pub fn output_immediate<O>(data: &[u8], out: &mut AVIOContext<O>, entries: &mut i32) {
    let mut data = data;
    while !data.is_empty() {
        let mut len = data.len();
        if len > 14 {
            len = 14;
        }
        out.avio_w8(1); // immediate constructor
        out.avio_w8(len as i32); // amount of valid data
        out.avio_write(&data[..len]);
        data = &data[len..];

        out.ffio_fill(0, (14 - len) as i64);

        *entries += 1;
    }
}

/// Write a sample constructor (reference into a media sample).
pub fn output_match<O>(
    out: &mut AVIOContext<O>,
    match_sample: i32,
    match_offset: i32,
    match_len: i32,
    entries: &mut i32,
) {
    out.avio_w8(2); // sample constructor
    out.avio_w8(0); // track reference
    out.avio_wb16(match_len as u32);
    out.avio_wb32(match_sample as u32);
    out.avio_wb32(match_offset as u32);
    out.avio_wb16(1); // bytes per block
    out.avio_wb16(1); // samples per block
    *entries += 1;
}

/// Describe the payload using the different constructors.
pub fn describe_payload<O>(
    data: &[u8],
    out: &mut AVIOContext<O>,
    entries: &mut i32,
    queue: &mut HintSampleQueue,
) {
    let mut data = data;
    while !data.is_empty() {
        let mut match_sample = 0;
        let mut match_offset = 0;
        let mut match_len = 0;
        let mut pos = 0;
        if find_sample_match(
            data,
            queue,
            &mut pos,
            &mut match_sample,
            &mut match_offset,
            &mut match_len,
        ) < 0
        {
            break;
        }
        output_immediate(&data[..pos as usize], out, entries);
        data = &data[pos as usize..];
        output_match(out, match_sample, match_offset, match_len, entries);
        data = &data[match_len as usize..];
    }
    output_immediate(data, out, entries);
}

/// Write an RTP hint (that may contain one or more RTP packets) for the
/// packets in `data`. `data` contains one or more packets with a BE32 size
/// header.
///
/// Returns the number of RTP packets in the written hint.
pub fn write_hint_packets<O>(
    out: &mut AVIOContext<O>,
    data: &[u8],
    trk: &mut HintTrack,
    dts: &mut i64,
) -> i32 {
    let mut data = data;
    let mut size = data.len() as i32;
    let mut count = 0i32;

    let count_pos = out.avio_tell();
    // RTPsample header
    out.avio_wb16(0); // packet count
    out.avio_wb16(0); // reserved

    while size > 4 {
        let mut packet_len = av_rb32(data) as i32;

        data = &data[4..];
        size -= 4;
        if packet_len > size || packet_len <= 12 {
            break;
        }
        if rtp_pt_is_rtcp(data[1]) {
            // RTCP packet, just skip
            data = &data[packet_len as usize..];
            size -= packet_len;
            continue;
        }

        if packet_len as u32 > trk.max_packet_size {
            trk.max_packet_size = packet_len as u32;
        }

        let seq = av_rb16(&data[2..]);
        let ts = av_rb32(&data[4..]);

        if trk.prev_rtp_ts == 0 {
            trk.prev_rtp_ts = ts;
        }
        // Unwrap the 32-bit RTP timestamp that wraps around often
        // into a not (as often) wrapping 64-bit timestamp.
        let mut ts_diff = ts.wrapping_sub(trk.prev_rtp_ts) as i32;
        if ts_diff > 0 {
            trk.cur_rtp_ts_unwrapped += i64::from(ts_diff);
            trk.prev_rtp_ts = ts;
            ts_diff = 0;
        }
        if *dts == AV_NOPTS_VALUE {
            *dts = trk.cur_rtp_ts_unwrapped;
        }

        count += 1;
        // RTPpacket header
        out.avio_wb32(0); // relative_time
        out.avio_write(&data[..2]); // RTP header
        out.avio_wb16(seq as u32); // RTPsequenceseed
        out.avio_wb16(if ts_diff != 0 { 4 } else { 0 }); // reserved + flags (extra_flag)
        let entries_pos = out.avio_tell();
        out.avio_wb16(0); // entry count
        if ts_diff != 0 {
            // if extra_flag is set
            out.avio_wb32(16); // extra_information_length
            out.avio_wb32(12); // rtpoffsetTLV box
            out.avio_write(b"rtpo");
            out.avio_wb32(ts_diff as u32);
        }

        data = &data[12..];
        size -= 12;
        packet_len -= 12;

        let mut entries = 0;
        // Write one or more constructors describing the payload data.
        describe_payload(
            &data[..packet_len as usize],
            out,
            &mut entries,
            &mut trk.sample_queue,
        );
        data = &data[packet_len as usize..];
        size -= packet_len;

        let curpos = out.avio_tell();
        out.avio_seek(entries_pos, SEEK_SET);
        out.avio_wb16(entries as u32);
        out.avio_seek(curpos, SEEK_SET);
    }

    let curpos = out.avio_tell();
    out.avio_seek(count_pos, SEEK_SET);
    out.avio_wb16(count as u32);
    out.avio_seek(curpos, SEEK_SET);
    count
}

// ---------------------------------------------------------------------------
// MOV muxer integration
// ---------------------------------------------------------------------------

/// `ff_mov_init_hinting()`.
///
/// `rtp_chain_mux_open` stands for `ff_rtp_chain_mux_open()` (in
/// `rtpenc_chain.c`) and returns the RTP stream time base denominator.
pub fn ff_mov_init_hinting(
    track: &mut HintTrack,
    src_track: &mut HintTrack,
    index: i32,
    src_index: i32,
    rtp_chain_mux_open: &mut dyn FnMut(i32, i32) -> Result<u32, i32>,
) -> i32 {
    track.tag = mktag(b'r', b't', b'p', b' ');
    track.src_track = vec![src_index];
    track.nb_src_track = 1;

    track.par = AVCodecParameters {
        codec_type: AVMEDIA_TYPE_DATA,
        codec_tag: track.tag,
        ..Default::default()
    };

    match rtp_chain_mux_open(src_index, RTP_MAX_PACKET_SIZE) {
        Ok(timescale) => {
            // Copy the RTP AVStream timebase back to the hint AVStream.
            track.timescale = timescale;
            // Mark the hinted track that packets written to it should be
            // sent to this track for hinting.
            src_track.hint_track = index;
            0
        }
        Err(ret) => {
            // av_log(s, AV_LOG_WARNING, "Unable to initialize hinting ...")
            track.par = AVCodecParameters::default();
            // Set a default timescale, to avoid crashes in av_dump_format.
            track.timescale = 90000;
            ret
        }
    }
}

/// `ff_mov_add_hinted_packet()`.
///
/// `write_chained` stands for `ff_write_chained(rtp_ctx, 0, pkt, s, 0)`: it
/// receives the RTP muxer's dynamic buffer and the packet to mux into it.
/// `write_hint_packet` stands for `ff_mov_write_packet(s, hint_pkt)`.
#[allow(clippy::too_many_arguments)]
pub fn ff_mov_add_hinted_packet<W, H>(
    trk: &mut HintTrack,
    rtp_ctx: Option<&mut RtpChainCtx>,
    pkt: &AVPacket,
    track_index: i32,
    sample: i32,
    sample_data: Option<&[u8]>,
    hint_pkt: &mut AVPacket,
    write_chained: &mut W,
    write_hint_packet: &mut H,
) -> i32
where
    W: FnMut(&mut AVIOContext<DynBuffer>, &AVPacket) -> i32,
    H: FnMut(&AVPacket) -> i32,
{
    let Some(rtp_ctx) = rtp_ctx else {
        return ENOENT;
    };
    if rtp_ctx.pb.is_none() {
        return ENOMEM;
    }

    if let Some(sample_data) = sample_data {
        sample_queue_push(&mut trk.sample_queue, sample_data, sample);
    } else {
        sample_queue_push(&mut trk.sample_queue, pkt.data(), sample);
    }

    // Feed the packet to the RTP muxer.
    let Some(pb) = rtp_ctx.pb.as_mut() else {
        return ENOMEM;
    };
    write_chained(pb, pkt);

    // Fetch the output from the RTP muxer, open a new output buffer
    // for next time.
    let Some(pb) = rtp_ctx.pb.take() else {
        return ENOMEM;
    };
    let (size, buf) = avio_close_dyn_buf(pb);
    match ffio_open_dyn_packet_buf(RTP_MAX_PACKET_SIZE) {
        Ok(pb) => rtp_ctx.pb = Some(pb),
        Err(ret) => return ret,
    }

    if size <= 0 {
        sample_queue_retain(&mut trk.sample_queue);
        return 0;
    }

    // Open a buffer for writing the hint.
    let mut hintbuf = avio_open_dyn_buf();

    // av_packet_unref(): reset to the packet defaults.
    hint_pkt.buf = None;
    hint_pkt.offset = 0;
    hint_pkt.pts = AV_NOPTS_VALUE;
    hint_pkt.dts = AV_NOPTS_VALUE;
    hint_pkt.duration = 0;
    hint_pkt.stream_index = 0;
    hint_pkt.flags = 0;
    hint_pkt.pos = -1;
    hint_pkt.side_data.clear();

    let count = write_hint_packets(&mut hintbuf, &buf, trk, &mut hint_pkt.dts);

    // Write the hint data into the hint track.
    let (_hint_size, hint_buf) = avio_close_dyn_buf(hintbuf);
    hint_pkt.buf = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&hint_buf));
    hint_pkt.pts = hint_pkt.dts;
    hint_pkt.stream_index = track_index;
    if pkt.flags & rustmpeg_util::frame::pkt_flag::KEY != 0 {
        hint_pkt.flags |= rustmpeg_util::frame::pkt_flag::KEY;
    }
    if count > 0 {
        write_hint_packet(hint_pkt);
    }

    sample_queue_retain(&mut trk.sample_queue);
    0
}

/// `ff_mov_close_hinting()`.
///
/// The RTP muxer's `av_write_trailer()` is part of the injected RTP context
/// and stays with the caller; the dynamic buffer is freed here.
pub fn ff_mov_close_hinting(track: &mut HintTrack, rtp_ctx: Option<&mut RtpChainCtx>) {
    track.par = AVCodecParameters::default();
    sample_queue_free(&mut track.sample_queue);
    let Some(rtp_ctx) = rtp_ctx else {
        return;
    };
    if rtp_ctx.pb.is_some() {
        ffio_free_dyn_buf(&mut rtp_ctx.pb);
    }
}
