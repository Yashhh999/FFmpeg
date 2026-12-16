//! Ogg container muxer (`libavformat/oggenc.c`).
//!
//! Faithful port of the page-oriented writer:
//! - per-stream [`OggStreamContext`]: serial number, page counter, the three
//!   codec header packets and the page currently being assembled;
//! - `ogg_buffer_data`: packet -> page segmentation with 255-byte lacing
//!   values, continued-packet pages, the granule stamped on the page that
//!   completes a packet, page flushing on `page_duration` and on Theora
//!   keyframes/VFR packets;
//! - `ogg_buffer_page`/`ogg_write_pages`: granule-ordered page queue that
//!   interleaves streams, keeps one page buffered per stream and emits the
//!   EOS flag on each stream's last page;
//! - `ogg_write_page`: `OggS` capture pattern, version 0, header flags,
//!   granule LE64, serial, page sequence, CRC-32 (poly `0x04C11DB7`) over the
//!   header with a zeroed CRC field plus the payload;
//! - codec header builders for Vorbis (identification/comment/setup), Opus
//!   (`OpusHead`/`OpusTags`), FLAC (`\177FLAC` mapping + VorbisComment),
//!   Theora (three headers, granule shift/keyframe granule logic), VP8
//!   (`OggVP8` identification/comment headers, granule packing) and Speex
//!   (identification header with `extra_headers` zeroed + VorbisComment).
//!
//! Not ported (documented scope): chapters in Vorbis comments (the core
//! context has no `AVChapter`), and seeking (Ogg output is sequential).
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_FLAC, AV_CODEC_ID_OPUS, AV_CODEC_ID_SPEEX, AV_CODEC_ID_THEORA, AV_CODEC_ID_VORBIS,
    AV_CODEC_ID_VP8, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{flags, OutputFormat, AVFormatContext};
use rustmpeg_util::crc::{av_crc_with, AvCrcId};
use rustmpeg_util::{
    av_rescale_q, pkt_flag, AVPacket, AVRational, AVERROR_INVALIDDATA, AV_NOPTS_VALUE,
};

use crate::demux::AV_PKT_DATA_STRINGS_METADATA;
use crate::vorbis::split_xiph_headers;
use crate::vorbiscomment;

/// `MAX_PAGE_SIZE` in `oggenc.c`: maximum page payload (`255 * 255`).
pub const MAX_PAGE_DATA_SIZE: usize = 65025;

/// `LIBAVFORMAT_IDENT`: the vendor string of non-bitexact Vorbis comments
/// (`"Lavf" LIBAVFORMAT_VERSION`), matching the reference FFmpeg 9.1 build.
pub const LIBAVFORMAT_IDENT: &str = "Lavf63.16.100";
// `OGG_FLAG_*` as stored in the page header byte (the demuxer keeps the
// same flags as `i32`).
const FLAG_CONTINUED: u8 = 1;
const FLAG_BOS: u8 = 2;
const FLAG_EOS: u8 = 4;

/// `struct OGGPage`.
#[derive(Debug, Clone)]
pub struct OggPage {
    pub start_granule: i64,
    pub granule: i64,
    pub stream_index: i32,
    pub flags: u8,
    pub segments_count: u8,
    pub segments: [u8; 255],
    pub data: Vec<u8>,
    pub size: u16,
}

impl OggPage {
    fn new(stream_index: i32) -> Self {
        Self {
            start_granule: 0,
            granule: 0,
            stream_index,
            flags: 0,
            segments_count: 0,
            segments: [0; 255],
            data: Vec::new(),
            size: 0,
        }
    }

    /// `ogg_reset_cur_page`.
    fn reset(&mut self) {
        self.granule = -1;
        self.flags = 0;
        self.segments_count = 0;
        self.size = 0;
    }
}

/// `struct OGGStreamContext` (`AVStream.priv_data` in C).
#[derive(Debug, Clone)]
pub struct OggStreamContext {
    pub page_counter: u32,
    /// The three header packets (identification/comment/setup or the
    /// codec-specific pair).
    pub header: [Option<Vec<u8>>; 3],
    pub header_len: [usize; 3],
    /// Theora granule shift.
    pub kfgshift: i32,
    /// Theora granule: PTS of the last keyframe.
    pub last_kf_pts: i64,
    /// Theora version revision (granule PTS rounding rule).
    pub vrev: i32,
    /// VP8 granule flag (upstream field; VP8 is not registered here).
    pub isvp8: bool,
    /// Number of pages buffered for this stream.
    pub page_count: u32,
    /// Current page being assembled.
    pub page: OggPage,
    pub serial_num: u32,
    /// Last packet granule (Theora VFR detection).
    pub last_granule: i64,
    /// True when packets have been submitted (metadata restart guard).
    pub packet_seen: bool,
    /// Stream time base, mirrored from `AVStream.time_base`.
    pub time_base: AVRational,
    /// `AVStream.codecpar.codec_id`, mirrored for the buffer path.
    pub codec_id: i32,
}

impl OggStreamContext {
    pub(crate) fn new(stream_index: i32) -> Self {
        Self {
            page_counter: 0,
            header: [None, None, None],
            header_len: [0; 3],
            kfgshift: 0,
            last_kf_pts: 0,
            vrev: 0,
            isvp8: false,
            page_count: 0,
            page: OggPage::new(stream_index),
            serial_num: 0,
            last_granule: 0,
            packet_seen: false,
            time_base: AVRational::new(0, 1),
            codec_id: 0,
        }
    }
}

/// `ogg_granule_to_timestamp`: Theora packs a keyframe index and a frame
/// count in one granule, VP8 packs several fields.
fn granule_to_timestamp(oggstream: &OggStreamContext, granule: i64) -> i64 {
    if oggstream.kfgshift > 0 && oggstream.kfgshift < 64 {
        let shift = oggstream.kfgshift as u32;
        (granule >> shift) + (granule & ((1i64 << shift) - 1))
    } else if oggstream.isvp8 {
        granule >> 32
    } else {
        granule
    }
}

/// `ogg_key_granule`.
fn key_granule(oggstream: &OggStreamContext, granule: i64) -> bool {
    (oggstream.kfgshift > 0
        && oggstream.kfgshift < 64
        && (granule & ((1i64 << oggstream.kfgshift) - 1)) == 0)
        || (oggstream.isvp8 && ((granule >> 3) & 0x07ff_ffff) == 0)
}

/// `av_get_random_seed` analogue (std only): a counter mixed with an
/// xorshift. Only used when not writing bitexact output and no serial
/// offset is set, so tests never depend on it.
fn random_seed() -> u32 {
    use std::sync::atomic::{AtomicU32, Ordering};
    static COUNTER: AtomicU32 = AtomicU32::new(0x2545_f491);
    let mut x = COUNTER.fetch_add(0x9e37_79b9, Ordering::Relaxed);
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    x
}

/// `ogg_bitexact_serial`: derive a serial from the CRC of the header
/// packets so links muxed apart are unlikely to collide.
fn bitexact_serial(oggstream: &OggStreamContext, seed: u32) -> u32 {
    let mut crc = seed;
    for i in 0..3 {
        if oggstream.header_len[i] != 0 {
            if let Some(h) = &oggstream.header[i] {
                crc = av_crc_with(AvCrcId::Crc32Ieee, crc, h);
            }
        }
    }
    crc
}

/// `ogg_write_vorbiscomment`: `offset` reserved bytes (for the codec magic),
/// the comment body, then an optional framing bit.
pub(crate) fn write_vorbiscomment(
    offset: usize,
    bitexact: bool,
    meta: &[(String, String)],
    framing_bit: bool,
) -> Vec<u8> {
    let vendor = if bitexact { "ffmpeg" } else { LIBAVFORMAT_IDENT };
    let size = offset + vorbiscomment::comment_length(meta, vendor) + usize::from(framing_bit);
    let mut out = vec![0u8; offset];
    out.reserve(size - offset);
    vorbiscomment::write_comment(&mut out, meta, vendor);
    if framing_bit {
        out.push(1);
    }
    out
}

fn put_be16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn put_be24(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&[(v >> 16) as u8, (v >> 8) as u8, v as u8]);
}

fn read_be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// `FLAC_STREAMINFO_SIZE`.
const FLAC_STREAMINFO_SIZE: usize = 34;
/// `OPUS_HEADER_SIZE`.
const OPUS_HEADER_SIZE: usize = 19;

/// `ogg_build_flac_headers`.
fn build_flac_headers(
    par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
    oggstream: &mut OggStreamContext,
    bitexact: bool,
    meta: &[(String, String)],
) -> Result<(), i32> {
    if par.extradata.len() < FLAC_STREAMINFO_SIZE {
        return Err(-22); // AVERROR(EINVAL)
    }

    // first packet: STREAMINFO
    let mut h = Vec::with_capacity(51);
    h.push(0x7F);
    h.extend_from_slice(b"FLAC");
    h.push(1); // major version
    h.push(0); // minor version
    put_be16(&mut h, 1); // headers packets without this one
    h.extend_from_slice(b"fLaC");
    h.push(0x00); // streaminfo
    put_be24(&mut h, FLAC_STREAMINFO_SIZE as u32);
    h.extend_from_slice(&par.extradata[..FLAC_STREAMINFO_SIZE]);
    debug_assert_eq!(h.len(), 51);
    oggstream.header_len[0] = h.len();
    oggstream.header[0] = Some(h);

    // second packet: VorbisComment
    let mut p = write_vorbiscomment(4, bitexact, meta, false);
    oggstream.header_len[1] = p.len();
    p[0] = 0x84; // last metadata block and vorbis comment
    let len = (oggstream.header_len[1] - 4) as u32;
    p[1..4].copy_from_slice(&[(len >> 16) as u8, (len >> 8) as u8, len as u8]);
    oggstream.header[1] = Some(p);

    Ok(())
}

/// `ogg_build_opus_headers`.
fn build_opus_headers(
    par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
    oggstream: &mut OggStreamContext,
    bitexact: bool,
    meta: &[(String, String)],
) -> Result<(), i32> {
    if par.extradata.len() < OPUS_HEADER_SIZE {
        return Err(AVERROR_INVALIDDATA);
    }

    // first packet: Opus header
    oggstream.header_len[0] = par.extradata.len();
    oggstream.header[0] = Some(par.extradata.clone());

    // second packet: VorbisComment
    let mut p = write_vorbiscomment(8, bitexact, meta, false);
    oggstream.header_len[1] = p.len();
    p[..8].copy_from_slice(b"OpusTags");
    oggstream.header[1] = Some(p);

    Ok(())
}

/// `ogg_init`'s Vorbis/Theora branch: split Xiph extradata and rebuild the
/// comment header.
fn build_xiph_headers(
    st: &mut rustmpeg_format_core::context::AVStream,
    oggstream: &mut OggStreamContext,
    bitexact: bool,
) -> Result<(), i32> {
    let vorbis = st.codecpar.codec_id == AV_CODEC_ID_VORBIS;
    let first_header_size = if vorbis { 30 } else { 42 };
    let Some((headers, lens)) = split_xiph_headers(&st.codecpar.extradata, first_header_size)
    else {
        return Err(AVERROR_INVALIDDATA);
    };

    let cstr: &[u8] = if vorbis { b"vorbis" } else { b"theora" };
    let header_type: u8 = if vorbis { 3 } else { 0x81 };
    let framing_bit = vorbis;

    oggstream.header[0] = Some(headers[0][..lens[0]].to_vec());
    oggstream.header_len[0] = lens[0];
    oggstream.header[2] = Some(headers[2][..lens[2]].to_vec());
    oggstream.header_len[2] = lens[2];

    let mut p = write_vorbiscomment(7, bitexact, &st.metadata, framing_bit);
    oggstream.header_len[1] = p.len();
    p[0] = header_type;
    p[1..7].copy_from_slice(cstr);
    oggstream.header[1] = Some(p);

    if !vorbis {
        let h = oggstream.header[0].as_ref().unwrap();
        if h.len() < 42 {
            return Err(AVERROR_INVALIDDATA);
        }
        let den = read_be32(&h[22..]) as i32;
        let num = read_be32(&h[26..]) as i32;
        if st.time_base.num != num || st.time_base.den != den {
            st.time_base = AVRational::new(num, den);
        }
        // KFGSHIFT is the width of the least significant section of the
        // granule position: frames since the last keyframe.
        oggstream.kfgshift = i32::from(((h[40] & 3) << 3) | (h[41] >> 5));
        oggstream.vrev = i32::from(h[9]);
    }

    Ok(())
}

/// Ogg muxer (`ff_ogg_muxer` / `ff_oga_muxer` / `ff_ogv_muxer`).
pub struct OggMuxer {
    /// `serial_offset` option (default -1: derive).
    serial_offset: i32,
    /// `page_duration` option in microseconds (default 1s, 0 disables).
    pref_duration: i64,
    /// Set when a restarted stream failed; every later packet is rejected.
    failed: bool,
    streams: Vec<OggStreamContext>,
    /// Pages waiting to be written, ordered by granule timestamp.
    page_list: Vec<OggPage>,
}

impl Default for OggMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl OggMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            serial_offset: -1,
            pref_duration: 1_000_000,
            failed: false,
            streams: Vec::new(),
            page_list: Vec::new(),
        }
    }

    /// `serial_offset`: -1 derives serial numbers, otherwise
    /// `stream_index + serial_offset` is used for bitexact output.
    pub fn set_serial_offset(&mut self, serial_offset: i32) {
        self.serial_offset = serial_offset;
    }

    /// `page_duration`: preferred page duration in microseconds
    /// (0 = fill all segments).
    pub fn set_page_duration(&mut self, page_duration: i64) {
        self.pref_duration = page_duration;
    }

    /// `ogg_init`: validate streams, build header packets and serials.
    fn init(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        let bitexact = ctx.flags & flags::BITEXACT != 0;
        self.streams.clear();
        self.page_list.clear();
        self.failed = false;

        for i in 0..ctx.streams.len() {
            let st = &mut ctx.streams[i];
            if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
                if st.codecpar.codec_id == AV_CODEC_ID_OPUS {
                    // Opus requires a fixed 48kHz clock.
                    st.time_base = AVRational::new(1, 48000);
                } else if st.codecpar.sample_rate > 0 {
                    // avpriv_set_pts_info(st, 64, 1, sample_rate); an
                    // invalid rate is rejected there and leaves the time
                    // base untouched.
                    st.time_base = AVRational::new(1, st.codecpar.sample_rate);
                }
            }

            if !matches!(
                st.codecpar.codec_id,
                AV_CODEC_ID_VORBIS
                    | AV_CODEC_ID_THEORA
                    | AV_CODEC_ID_FLAC
                    | AV_CODEC_ID_SPEEX
                    | AV_CODEC_ID_OPUS
                    | AV_CODEC_ID_VP8
            ) {
                // EINVAL, like upstream for unsupported codecs.
                return Err(-22);
            }
            // VP8 is the only mapping that does not need extradata: its
            // headers are built from the codec parameters.
            if st.codecpar.extradata.is_empty() && st.codecpar.codec_id != AV_CODEC_ID_VP8 {
                return Err(AVERROR_INVALIDDATA);
            }

            let mut oggstream = OggStreamContext::new(i as i32);

            match st.codecpar.codec_id {
                AV_CODEC_ID_FLAC => {
                    build_flac_headers(&st.codecpar, &mut oggstream, bitexact, &st.metadata)?;
                }
                AV_CODEC_ID_SPEEX => {
                    crate::speex::build_speex_headers(
                        &st.codecpar,
                        &mut oggstream,
                        bitexact,
                        &st.metadata,
                    )?;
                }
                AV_CODEC_ID_OPUS => {
                    build_opus_headers(&st.codecpar, &mut oggstream, bitexact, &st.metadata)?;
                }
                AV_CODEC_ID_VP8 => {
                    crate::vp8::build_vp8_headers(st, &mut oggstream, bitexact)?;
                }
                _ => build_xiph_headers(st, &mut oggstream, bitexact)?,
            }
            oggstream.time_base = st.time_base;
            oggstream.codec_id = st.codecpar.codec_id;

            let mut serial_num = if bitexact && self.serial_offset >= 0 {
                i as u32 + self.serial_offset as u32
            } else if bitexact {
                bitexact_serial(&oggstream, i as u32)
            } else {
                random_seed()
            };
            while self.streams.iter().any(|os| os.serial_num == serial_num) {
                serial_num = if bitexact {
                    serial_num.wrapping_add(1)
                } else {
                    random_seed()
                };
            }
            oggstream.serial_num = serial_num;

            self.streams.push(oggstream);
        }
        Ok(())
    }

    /// `ogg_write_page`.
    fn write_page(
        &mut self,
        io: &mut dyn AvioWrite,
        page: &OggPage,
        extra_flags: u8,
    ) -> Result<(), i32> {
        let si = page.stream_index as usize;
        let serial = self.streams[si].serial_num;
        let page_counter = self.streams[si].page_counter;
        self.streams[si].page_counter = page_counter.wrapping_add(1);

        let mut header = Vec::with_capacity(27 + page.segments_count as usize);
        header.extend_from_slice(b"OggS");
        header.push(0); // version
        header.push(page.flags | extra_flags);
        header.extend_from_slice(&(page.granule as u64).to_le_bytes());
        header.extend_from_slice(&serial.to_le_bytes());
        header.extend_from_slice(&page_counter.to_le_bytes());
        header.extend_from_slice(&[0; 4]); // CRC placeholder
        header.push(page.segments_count);
        header.extend_from_slice(&page.segments[..page.segments_count as usize]);

        let mut crc = av_crc_with(AvCrcId::Crc32Ieee, 0, &header);
        crc = av_crc_with(AvCrcId::Crc32Ieee, crc, &page.data[..page.size as usize]);
        header[22..26].copy_from_slice(&crc.to_be_bytes());

        io.avio_write(&header).map(|_| ())?;
        io.avio_write(&page.data[..page.size as usize]).map(|_| ())?;
        self.streams[si].page_count = self.streams[si].page_count.wrapping_sub(1);
        Ok(())
    }

    /// `ogg_buffer_page`: move the current page into the granule-ordered
    /// queue and reset it.
    // The C signature returns `int` for allocation failure; Rust page
    // storage is infallible, so the result is always `Ok(())` and callers
    // keep the upstream `?` shape.
    #[allow(clippy::unnecessary_wraps)]
    fn buffer_page(&mut self, si: usize) -> Result<(), i32> {
        let os = &mut self.streams[si];
        let page = std::mem::replace(&mut os.page, OggPage::new(si as i32));
        let start = granule_to_timestamp(os, page.granule);
        os.page.start_granule = start;
        os.page.reset();
        os.page_count += 1;

        let pos = self
            .page_list
            .iter()
            .position(|existing| self.compare_granule(existing, &page))
            .unwrap_or(self.page_list.len());
        self.page_list.insert(pos, page);
        Ok(())
    }

    /// `ogg_compare_granule`: is `next` later than `page`?
    fn compare_granule(&self, next: &OggPage, page: &OggPage) -> bool {
        if next.granule == -1 || page.granule == -1 {
            return false;
        }
        let st2 = &self.streams[next.stream_index as usize];
        let st = &self.streams[page.stream_index as usize];
        let next_granule = av_rescale_q(
            granule_to_timestamp(st2, next.granule),
            st2.time_base,
            rustmpeg_format_core::context::AV_TIME_BASE_Q,
        );
        let cur_granule = av_rescale_q(
            granule_to_timestamp(st, page.granule),
            st.time_base,
            rustmpeg_format_core::context::AV_TIME_BASE_Q,
        );
        next_granule > cur_granule
    }

    /// `ogg_buffer_data`: segment one packet into pages.
    fn buffer_data(
        &mut self,
        si: usize,
        data: &[u8],
        granule: i64,
        header: bool,
    ) -> Result<(), i32> {
        let codec_id = self.codec_id_of(si);
        let mut size = data.len();
        let total_segments = size / 255 + 1;
        let mut p = 0usize;
        let mut flush = false;

        // Handles VFR by flushing the page because this frame needs a
        // timestamp; Theora keyframes also get a timestamp so seeking marks
        // them correctly. Header packets are never flushed this way.
        if (codec_id == AV_CODEC_ID_THEORA || codec_id == AV_CODEC_ID_VP8) && !header {
            let os = &self.streams[si];
            if granule_to_timestamp(os, granule)
                > granule_to_timestamp(os, os.last_granule).wrapping_add(1)
                || key_granule(os, granule)
            {
                if os.page.granule != -1 {
                    self.buffer_page(si)?;
                }
                flush = true;
            }
        }

        // Avoid a continued page.
        if !header
            && self.streams[si].page.size > 0
            && MAX_PAGE_DATA_SIZE - (self.streams[si].page.size as usize) < size
        {
            self.buffer_page(si)?;
        }

        let mut i = 0usize;
        while i < total_segments {
            let mut need_buffer = false;
            {
                let os = &mut self.streams[si];
                {
                    let page = &mut os.page;

                    let segments = (total_segments - i).min(255 - page.segments_count as usize);
                    if i != 0 && page.segments_count == 0 {
                        page.flags |= FLAG_CONTINUED;
                    }
                    for k in 0..segments - 1 {
                        page.segments[page.segments_count as usize + k] = 255;
                    }
                    page.segments_count += (segments - 1) as u8;

                    let len = size.min(segments * 255);
                    page.segments[page.segments_count as usize] = (len - (segments - 1) * 255) as u8;
                    page.segments_count += 1;
                    if len != 0 {
                        let start = page.size as usize;
                        if page.data.len() < start + len {
                            page.data.resize(start + len, 0);
                        }
                        page.data[start..start + len].copy_from_slice(&data[p..p + len]);
                    }
                    p += len;
                    size -= len;
                    i += segments;
                    page.size += len as u16;
                    if i == total_segments {
                        page.granule = granule;
                    }
                }

                let time_base = os.time_base;
                let start = av_rescale_q(
                    os.page.start_granule,
                    time_base,
                    rustmpeg_format_core::context::AV_TIME_BASE_Q,
                );
                let next = av_rescale_q(
                    granule_to_timestamp(os, os.page.granule),
                    time_base,
                    rustmpeg_format_core::context::AV_TIME_BASE_Q,
                );

                if os.page.segments_count == 255
                    || (!header
                        && self.pref_duration > 0
                        && next - start >= self.pref_duration)
                {
                    need_buffer = true;
                }
            }
            if need_buffer {
                self.buffer_page(si)?;
            }
        }

        if flush && self.streams[si].page.granule != -1 {
            self.buffer_page(si)?;
        }
        Ok(())
    }

    fn codec_id_of(&self, si: usize) -> i32 {
        self.streams[si].codec_id
    }

    /// `ogg_write_pages`.
    fn write_pages(&mut self, io: &mut dyn AvioWrite, flush: i32) -> Result<(), i32> {
        while !self.page_list.is_empty() {
            let si = self.page_list[0].stream_index as usize;
            if self.streams[si].page_count < 2 && flush == 0 {
                break;
            }
            let page = self.page_list.remove(0);
            // eos on the last page of the stream when flushing the trailer
            let extra = if flush == 1 && self.streams[si].page_count == 1 {
                FLAG_EOS
            } else {
                0
            };
            self.write_page(io, &page, extra)?;
        }
        Ok(())
    }

    /// `ogg_write_header`.
    fn write_header_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.init(ctx)?;

        for j in 0..self.streams.len() {
            let data = self.streams[j].header[0].take();
            if let Some(d) = data {
                self.buffer_data(j, &d, 0, true)?;
            }
            self.streams[j].page.flags |= FLAG_BOS;
            self.buffer_page(j)?;
        }

        for j in 0..self.streams.len() {
            for i in 1..3 {
                let data = self.streams[j].header[i].take();
                if let Some(d) = data {
                    self.buffer_data(j, &d, 0, true)?;
                }
            }
            self.buffer_page(j)?;
        }

        // Upstream only assigns this on the last stream's page (the loop
        // variable outlives the loop); kept for byte-identical output.
        if let Some(last) = self.streams.last_mut() {
            last.page.start_granule = AV_NOPTS_VALUE;
        }

        self.write_pages(io, 2)
    }

    /// `ogg_check_new_metadata`: on a metadata side-data update, finish the
    /// current link and start a new one with the new tags.
    fn check_new_metadata(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let si = pkt.stream_index as usize;
        let Some((_, side)) = pkt
            .side_data
            .iter()
            .find(|(t, _)| *t == AV_PKT_DATA_STRINGS_METADATA)
        else {
            return Ok(());
        };

        // Don't restart on the first packet.
        if !self.streams[si].packet_seen {
            return Ok(());
        }
        if self.streams.len() > 1 {
            return Ok(()); // cannot insert new metadata with multiple streams
        }
        let codec_id = ctx.streams[si].codecpar.codec_id;
        if !matches!(
            codec_id,
            AV_CODEC_ID_VORBIS | AV_CODEC_ID_FLAC | AV_CODEC_ID_OPUS
        ) {
            return Ok(());
        }

        let ret = (|| -> Result<(), i32> {
            self.write_trailer_impl(ctx, io)?;
            ctx.streams[si].metadata = unpack_dictionary(side);
            self.init(ctx)?;
            self.write_header_impl(ctx, io)?;
            Ok(())
        })();
        if ret.is_err() {
            self.failed = true;
        }
        ret
    }

    /// `ogg_write_packet_internal`.
    fn write_packet_internal(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if self.failed {
            return Err(AVERROR_INVALIDDATA);
        }
        self.check_new_metadata(ctx, io, pkt)?;

        let si = pkt.stream_index as usize;
        if si >= self.streams.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let codec_id = ctx.streams[si].codecpar.codec_id;

        let granule = if codec_id == AV_CODEC_ID_THEORA {
            let (kfgshift, vrev, mut last_kf_pts) = {
                let os = &self.streams[si];
                (os.kfgshift, os.vrev, os.last_kf_pts)
            };
            let pts = if vrev < 1 {
                pkt.pts
            } else {
                pkt.pts.wrapping_add(pkt.duration)
            };
            if pkt.flags & pkt_flag::KEY != 0 {
                last_kf_pts = pts;
            }
            let mut pframe_count = pts.wrapping_sub(last_kf_pts);
            // prevent frame count from overflow if the key frame flag is
            // not set
            if kfgshift < 64 && pframe_count >= (1i64 << kfgshift) {
                last_kf_pts = last_kf_pts.wrapping_add(pframe_count);
                pframe_count = 0;
            }
            self.streams[si].last_kf_pts = last_kf_pts;
            last_kf_pts
                .wrapping_shl(kfgshift as u32)
                .wrapping_add(pframe_count)
        } else if codec_id == AV_CODEC_ID_OPUS {
            let st = &ctx.streams[si];
            let pad = av_rescale_q(
                i64::from(st.codecpar.initial_padding),
                AVRational::new(1, st.codecpar.sample_rate),
                st.time_base,
            );
            pkt.pts.wrapping_add(pkt.duration).wrapping_add(pad)
        } else if codec_id == AV_CODEC_ID_VP8 {
            crate::vp8::vp8_granule(&self.streams[si], pkt)
        } else {
            pkt.pts.wrapping_add(pkt.duration)
        };

        if self.streams[si].page.start_granule == AV_NOPTS_VALUE {
            self.streams[si].page.start_granule = pkt.pts;
        }

        self.buffer_data(si, pkt.data(), granule, false)?;
        self.write_pages(io, 0)?;

        self.streams[si].last_granule = granule;
        self.streams[si].packet_seen = true;
        Ok(())
    }

    /// `ogg_write_trailer`.
    fn write_trailer_impl(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // flush current page if needed
        for i in 0..self.streams.len() {
            if self.streams[i].page.segments_count != 0 {
                self.buffer_page(i)?;
            }
        }
        self.write_pages(io, 1)
    }
}

/// `av_packet_unpack_dictionary`: `key\0value\0` pairs.
fn unpack_dictionary(buf: &[u8]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut parts = buf.split(|&b| b == 0);
    while let Some(key) = parts.next() {
        if key.is_empty() {
            break;
        }
        let value = parts.next().unwrap_or(&[]);
        out.push((
            String::from_utf8_lossy(key).into_owned(),
            String::from_utf8_lossy(value).into_owned(),
        ));
    }
    out
}

impl OutputFormat for OggMuxer {
    fn name(&self) -> &'static str {
        "ogg"
    }

    fn long_name(&self) -> &'static str {
        "Ogg"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.write_header_impl(ctx, io)
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if pkt.size() != 0 || pkt.side_data.is_empty() {
            self.write_packet_internal(ctx, io, pkt)
        } else {
            Ok(())
        }
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.write_trailer_impl(ctx, io)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO;
    use rustmpeg_codec_core::codec_par::ChannelLayout;

    /// A valid 19-byte `OpusHead`.
    const OPUS_HEAD: &[u8] = b"OpusHead\x01\x01\x38\x01\x80\xbb\x00\x00\x00\x00\x00";

    fn opus_ctx() -> AVFormatContext {
        let mut ctx = AVFormatContext::new("t.ogg");
        ctx.flags = flags::BITEXACT;
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_OPUS;
        st.codecpar.sample_rate = 48000;
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
        st.codecpar.extradata = OPUS_HEAD.to_vec();
        st.codecpar.initial_padding = 312;
        st.time_base = AVRational::new(1, 48000);
        ctx
    }

    #[derive(Debug)]
    struct ParsedPage {
        flags: u8,
        granule: i64,
        segments: Vec<u8>,
        payload: Vec<u8>,
    }

    fn parse_pages(data: &[u8]) -> Vec<ParsedPage> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < data.len() {
            assert_eq!(&data[pos..pos + 4], b"OggS");
            assert_eq!(data[pos + 4], 0, "version");
            let flags = data[pos + 5];
            let granule = i64::from_le_bytes(data[pos + 6..pos + 14].try_into().unwrap());
            let nsegs = data[pos + 26] as usize;
            let segments = data[pos + 27..pos + 27 + nsegs].to_vec();
            let size: usize = segments.iter().map(|&s| s as usize).sum();
            let payload = data[pos + 27 + nsegs..pos + 27 + nsegs + size].to_vec();
            // CRC-32/0x04C11DB7 over header (CRC field zeroed) + payload.
            let stored = u32::from_be_bytes(data[pos + 22..pos + 26].try_into().unwrap());
            let mut crc = av_crc_with(AvCrcId::Crc32Ieee, 0, &data[pos..pos + 22]);
            crc = av_crc_with(AvCrcId::Crc32Ieee, crc, &[0, 0, 0, 0]);
            crc = av_crc_with(AvCrcId::Crc32Ieee, crc, &data[pos + 26..pos + 27 + nsegs]);
            crc = av_crc_with(AvCrcId::Crc32Ieee, crc, &payload);
            assert_eq!(stored, crc, "page crc at {pos}");
            out.push(ParsedPage {
                flags,
                granule,
                segments,
                payload,
            });
            pos += 27 + nsegs + size;
        }
        out
    }

    fn mux_packet(size: usize) -> Vec<u8> {
        let mut ctx = opus_ctx();
        let mut muxer = OggMuxer::new();
        muxer.set_serial_offset(0);
        let mut out = rustmpeg_format_core::avio::MemoryIo::new_writable();
        muxer.write_header(&mut ctx, &mut out).unwrap();
        let mut pkt = AVPacket::new(&vec![0u8; size]);
        pkt.pts = 0;
        pkt.duration = 960;
        pkt.stream_index = 0;
        muxer.write_packet(&mut ctx, &mut out, &pkt).unwrap();
        muxer.write_trailer(&mut ctx, &mut out).unwrap();
        out.into_bytes()
    }

    #[test]
    fn opus_header_pages_and_exact_multiple_of_255_lacing() {
        let pages = parse_pages(&mux_packet(255));
        // OpusHead BOS page, OpusTags page, data page.
        assert_eq!(pages.len(), 3);
        assert_eq!(pages[0].flags & FLAG_BOS, FLAG_BOS);
        assert_eq!(pages[0].payload, OPUS_HEAD);
        assert_eq!(pages[1].flags, 0);
        assert!(pages[1].payload.starts_with(b"OpusTags"));
        // A 255-byte packet is laced as 255, 0 (an explicit terminator).
        assert_eq!(pages[2].segments, vec![255, 0]);
        assert_eq!(pages[2].payload.len(), 255);
        // granule = pts + duration + pre_skip rescaled to the stream tb.
        assert_eq!(pages[2].granule, 960 + 312);
        assert_eq!(pages[2].flags & FLAG_EOS, FLAG_EOS);
    }

    #[test]
    fn oversized_packet_continues_on_next_page() {
        let pages = parse_pages(&mux_packet(65026));
        let data_pages: Vec<&ParsedPage> = pages.iter().skip(2).collect();
        assert_eq!(data_pages.len(), 2);
        // First page: 255 lacing values of 255, no terminator.
        assert_eq!(data_pages[0].segments, vec![255; 255]);
        assert_eq!(data_pages[0].payload.len(), 255 * 255);
        assert_eq!(data_pages[0].granule, -1);
        assert_eq!(data_pages[0].flags & FLAG_CONTINUED, 0);
        // Second page: continuation of the packet, 1 remaining byte.
        assert_eq!(data_pages[1].segments, vec![1]);
        assert_eq!(data_pages[1].payload.len(), 1);
        assert_eq!(data_pages[1].flags & FLAG_CONTINUED, FLAG_CONTINUED);
        assert_eq!(data_pages[1].granule, 960 + 312);
        assert_eq!(data_pages[1].flags & FLAG_EOS, FLAG_EOS);
    }

    #[test]
    fn granule_ordered_page_queue_interleaves_streams() {
        // Two streams with different time bases: the page queue must be
        // ordered by granule in AV_TIME_BASE units, not by arrival.
        let mut ctx = AVFormatContext::new("t.ogg");
        ctx.flags = flags::BITEXACT;
        for codec in [AV_CODEC_ID_OPUS, AV_CODEC_ID_OPUS] {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = codec;
            st.codecpar.sample_rate = 48000;
            st.codecpar.extradata = OPUS_HEAD.to_vec();
            st.codecpar.initial_padding = 312;
        }
        let mut muxer = OggMuxer::new();
        muxer.set_serial_offset(0);
        let mut out = rustmpeg_format_core::avio::MemoryIo::new_writable();
        muxer.write_header(&mut ctx, &mut out).unwrap();
        // Stream 0 packet at t=1s, stream 1 packet at t=0s (arrives later).
        let mut p0 = AVPacket::new(&[0u8; 16]);
        p0.pts = 48000;
        p0.duration = 960;
        p0.stream_index = 0;
        muxer.write_packet(&mut ctx, &mut out, &p0).unwrap();
        let mut p1 = AVPacket::new(&[1u8; 16]);
        p1.pts = 0;
        p1.duration = 960;
        p1.stream_index = 1;
        muxer.write_packet(&mut ctx, &mut out, &p1).unwrap();
        muxer.write_trailer(&mut ctx, &mut out).unwrap();
        let bytes = out.into_bytes();
        let pages = parse_pages(&bytes);
        // Header pages: stream 0 BOS, stream 1 BOS, then tags pages.
        let data_pages: Vec<&ParsedPage> = pages.iter().filter(|p| p.granule > 1000).collect();
        assert_eq!(data_pages.len(), 2);
        // The t=0 page of stream 1 is written before the t=1s page of
        // stream 0 even though it was submitted later.
        assert_eq!(data_pages[0].granule, 960 + 312);
        assert_eq!(data_pages[1].granule, 48000 + 960 + 312);
    }
}
