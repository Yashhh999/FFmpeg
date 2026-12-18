//! Pro Pinball Series Soundbank demuxer - port of `libavformat/pp_bnk.c`
//! (`ff_pp_bnk_demuxer`, FFmpeg release/9.1).
//!
//! File layout (all little-endian u32):
//!
//! ```text
//! [0..20)   bank_id, sample_rate, always1 (=1), track_count, flags
//! repeat track_count times:
//!   [0..20) id, data_size, sample_rate, always1_1 (=1), always1_2 (=1)
//!   [20..)  data_size bytes of ADPCM IMA Cunning
//! ```
//!
//! `flags` bit 0 = "persist", bit 1 = "music". A music bank with exactly two
//! equally sized tracks is exposed as one stereo stream; every other bank
//! creates one stream per track and `read_packet` serves them round-robin.
//!
//! Traps documented from the C source:
//! * `avio_skip()` over track data is a plain seek for seekable inputs, so a
//!   truncated track is only detected when the *next* track header read hits
//!   EOF (the comment in the C file says exactly this);
//! * `st->duration = data_size * 2` is unsigned 32-bit arithmetic;
//! * music packets are allocated for both halves before the second track is
//!   read, and a partial read on either half discards the whole packet.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational};

use crate::pcm::av_get_packet;
use crate::xmd::channel_layout_default;

/// `PP_BNK_MAX_READ_SIZE`.
pub const PP_BNK_MAX_READ_SIZE: u32 = 4096;
/// `PP_BNK_FILE_HEADER_SIZE`.
pub const PP_BNK_FILE_HEADER_SIZE: usize = 20;
/// `PP_BNK_TRACK_SIZE`.
pub const PP_BNK_TRACK_SIZE: usize = 20;

/// `PP_BNK_FLAG_*`.
pub mod flags {
    pub const PERSIST: u32 = 1 << 0;
    pub const MUSIC: u32 = 1 << 1;
    pub const MASK: u32 = PERSIST | MUSIC;
}

/// `AV_SAMPLE_FMT_S16P` (libavutil/samplefmt.h).
const AV_SAMPLE_FMT_S16P: i32 = 6;

/// `avio_skip` returning C's error value: a successful seek, or
/// `AVERROR_EOF` when a non-seekable input runs out while discarding.
fn avio_skip_result(io: &mut dyn AvioRead, offset: i64) -> Result<i64, i32> {
    if let Ok(pos) = io.avio_seek(offset, 1) {
        return Ok(pos);
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(-5) => return Err(AVERROR_EOF),
            Ok(read) => left -= read as i64,
            Err(e) => return Err(e),
        }
    }
    Ok(offset)
}

/// `pp_bnk_parse_header`.
fn parse_header(buf: &[u8; PP_BNK_FILE_HEADER_SIZE]) -> (u32, u32, u32, u32, u32) {
    let rl32 = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
    (rl32(0), rl32(4), rl32(8), rl32(12), rl32(16))
}

/// `pp_bnk_parse_track`.
fn parse_track(buf: &[u8]) -> (u32, u32, u32, u32, u32) {
    let rl32 = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
    (rl32(0), rl32(4), rl32(8), rl32(12), rl32(16))
}

/// `pp_bnk_probe`. The probe buffer is zero-padded upstream, so short inputs
/// read zeros past the end.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |o: usize| {
        u32::from(b(o))
            | (u32::from(b(o + 1)) << 8)
            | (u32::from(b(o + 2)) << 16)
            | (u32::from(b(o + 3)) << 24)
    };
    let sample_rate = rl32(4);
    let track_count = rl32(12);
    let flags = rl32(16);

    if track_count == 0 || track_count > i32::MAX as u32 {
        return 0;
    }
    if sample_rate != 5512 && sample_rate != 11025 && sample_rate != 22050 && sample_rate != 44100 {
        return 0;
    }
    // Check the first track header.
    if rl32(28) != sample_rate {
        return 0;
    }
    if flags & !flags::MASK != 0 {
        return 0;
    }
    // AVPROBE_SCORE_MAX / 4 + 1
    100 / 4 + 1
}

/// Per-track demux state (`PPBnkCtxTrack`).
#[derive(Debug, Default, Clone, Copy)]
pub struct PpBnkTrackState {
    pub data_offset: i64,
    pub data_size: u32,
    pub bytes_read: u32,
}

/// Pro Pinball Series Soundbank demuxer (`ff_pp_bnk_demuxer`).
#[derive(Debug, Default)]
pub struct PpBnkDemuxer {
    tracks: Vec<PpBnkTrackState>,
    current_track: u32,
    is_music: bool,
}

impl PpBnkDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The parsed track table after `read_header` (upstream `PPBnkCtx`).
    #[must_use]
    pub fn tracks(&self) -> &[PpBnkTrackState] {
        &self.tracks
    }

    /// `is_music` decided in `pp_bnk_read_header`.
    #[must_use]
    pub fn is_music(&self) -> bool {
        self.is_music
    }
}

impl InputFormat for PpBnkDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "pp_bnk"
    }

    fn long_name(&self) -> &'static str {
        "Pro Pinball Series Soundbank"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // ffio_read_size(pb, buf, 20): a short read is INVALIDDATA.
        let mut buf = [0u8; PP_BNK_FILE_HEADER_SIZE];
        match io.avio_read(&mut buf) {
            Ok(n) if n == PP_BNK_FILE_HEADER_SIZE => {}
            Ok(_) => return Err(AVERROR_INVALIDDATA),
            // ffio_read_size maps a bare EOF to INVALIDDATA.
            Err(e) if e == AVERROR_EOF => return Err(AVERROR_INVALIDDATA),
            Err(e) => return Err(e),
        }
        let (bank_id, sample_rate, always1, track_count, flags) = parse_header(&buf);
        let _ = bank_id;

        if track_count == 0 || track_count > i32::MAX as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if sample_rate == 0 || sample_rate > i32::MAX as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if always1 != 1 {
            // avpriv_request_sample(s, "Non-one header value");
            return Err(AVERROR_PATCHWELCOME);
        }

        let mut track_count = track_count as usize;
        let mut tracks: Vec<PpBnkTrackState> = Vec::with_capacity(track_count);

        // Parse and validate each track.
        for i in 0..track_count {
            let mut tbuf = [0u8; PP_BNK_TRACK_SIZE];
            let ret = io.avio_read(&mut tbuf);
            match ret {
                Ok(n) if n == PP_BNK_TRACK_SIZE => {}
                Ok(_) => {
                    // Short byte-count or EOF: truncated file.
                    track_count = i;
                    break;
                }
                Err(e) if e == AVERROR_EOF => {
                    track_count = i;
                    break;
                }
                Err(e) => return Err(e),
            }

            let (_id, size, rate, always1_1, always1_2) = parse_track(&tbuf);
            // The individual sample rates must match the file header.
            if rate != sample_rate {
                return Err(AVERROR_INVALIDDATA);
            }
            if always1_1 != 1 || always1_2 != 1 {
                // avpriv_request_sample(s, "Non-one track header values");
                return Err(AVERROR_PATCHWELCOME);
            }

            tracks.push(PpBnkTrackState {
                data_offset: io.avio_tell(),
                data_size: size,
                bytes_read: 0,
            });

            // Skip over the data to the next stream header.
            match avio_skip_result(io, i64::from(size)) {
                Err(e) if e == AVERROR_EOF => {
                    track_count = i + 1;
                    break;
                }
                Err(e) => return Err(e),
                Ok(_) => {}
            }
        }
        // Tracks that were fully parsed before a truncated one.
        tracks.truncate(track_count);

        // File is only a header.
        if track_count == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.is_music = flags & flags::MUSIC != 0
            && track_count == 2
            && tracks[0].data_size == tracks[1].data_size;

        // Build the streams.
        let n_streams = if self.is_music { 1 } else { track_count };
        for i in 0..n_streams {
            let st = ctx.new_stream();
            let par = &mut st.codecpar;
            par.codec_type = AVMEDIA_TYPE_AUDIO;
            par.codec_id = AV_CODEC_ID_ADPCM_IMA_CUNNING;
            par.format = AV_SAMPLE_FMT_S16P;
            par.ch_layout = channel_layout_default(self.is_music as i32 + 1);
            par.sample_rate = sample_rate as i32;
            par.bits_per_coded_sample = 4;
            par.block_align = 1;
            par.bit_rate = i64::from(par.sample_rate)
                * i64::from(par.bits_per_coded_sample)
                * i64::from(par.ch_layout.nb_channels);

            // avpriv_set_pts_info(st, 64, 1, sample_rate)
            if par.sample_rate > 0 {
                st.time_base = AVRational::new(1, par.sample_rate);
            }
            st.start_time = 0;
            // unsigned 32-bit multiply, widened to int64_t.
            st.duration = i64::from(tracks[i].data_size.wrapping_mul(2));
        }

        self.tracks = tracks;
        self.current_track = 0;

        ctx.format_name = "pp_bnk".to_string();
        ctx.format_long_name = "Pro Pinball Series Soundbank".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let n = self.tracks.len();
        if n == 0 {
            return Err(AVERROR_EOF);
        }
        // Music packets are assembled from both tracks inside one call.
        let mut music_buf: Option<Vec<u8>> = None;
        let mut i = 0usize;
        while i < n {
            self.current_track %= n as u32;
            let ti = self.current_track as usize;
            let trk = self.tracks[ti];

            if trk.bytes_read == trk.data_size {
                i += 1;
                self.current_track = self.current_track.wrapping_add(1);
                continue;
            }

            let target = trk.data_offset + i64::from(trk.bytes_read);
            let ret = io.avio_seek(target, 0)?;
            if ret != target {
                return Err(AVERROR_INVALIDDATA);
            }

            let size = (trk.data_size - trk.bytes_read).min(PP_BNK_MAX_READ_SIZE) as i32;

            let (pkt, ret): (AVPacket, i32) = if !self.is_music {
                match av_get_packet(io, size) {
                    Ok(p) => {
                        let len = p.size() as i32;
                        (p, len)
                    }
                    Err(e) if e == AVERROR_EOF => {
                        // If we've hit EOF, don't attempt this track again.
                        self.tracks[ti].data_size = trk.bytes_read;
                        i += 1;
                        self.current_track = self.current_track.wrapping_add(1);
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            } else {
                let buf = music_buf.get_or_insert_with(|| vec![0u8; size as usize * 2]);
                let off = size as usize * ti;
                // Upstream sizes the buffer from the first track's remaining
                // bytes; after a failed second-half read the tracks can be out
                // of step and the C write would run past the allocation. Grow
                // instead of panicking (the C layout is reproduced whenever
                // the tracks are in step).
                if buf.len() < off + size as usize {
                    buf.resize(off + size as usize, 0);
                }
                let nread = io.avio_read(&mut buf[off..off + size as usize])?;
                let mut ret = nread as i32;
                if ret != size {
                    // Only return stereo packets if both tracks could be read.
                    ret = AVERROR_EOF;
                }
                if ret < 0 {
                    return Err(ret);
                }
                (AVPacket::new(&[]), ret)
            };

            let trk = &mut self.tracks[ti];
            trk.bytes_read = trk.bytes_read.wrapping_add(ret as u32);
            let mut pkt = pkt;
            pkt.flags &= !rustmpeg_util::pkt_flag::CORRUPT;
            pkt.stream_index = self.current_track as i32;
            pkt.duration = i64::from(ret) * 2;

            if self.is_music {
                if pkt.stream_index == 0 {
                    i += 1;
                    self.current_track = self.current_track.wrapping_add(1);
                    continue;
                }
                pkt.stream_index = 0;
                let buf = music_buf.take().unwrap();
                pkt = AVPacket::new(&buf);
                pkt.duration = i64::from(ret) * 2;
            }

            self.current_track = self.current_track.wrapping_add(1);
            return Ok(pkt);
        }
        Err(AVERROR_EOF)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // pp_bnk_seek: only seeking to the start is supported. Upstream
        // rewinds just the requested stream (or both tracks for a music
        // bank); the local trait carries no stream index, so every track is
        // rewound.
        if ts != 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        for trk in &mut self.tracks {
            trk.bytes_read = 0;
        }
        Ok(())
    }
}
