//! ASF muxer - literal port of `libavformat/asfenc.c` (FFmpeg release/9.1).
//!
//! Both upstream muxers are provided through [`AsfMuxer`]: the default
//! seekable `asf` variant and, with [`AsfMuxer::set_streamed`], the
//! `asf_stream` variant (start/end chunks, no index, no header rewrite).
//!
//! The C muxer writes through an `AVIOContext` and patches the header by
//! seeking back to offset 0 in `asf_write_trailer`. The workspace
//! `AvioWrite` is write-only, so the seek-back rewrite is exposed as
//! [`AsfMuxer::patch_header`] on the finished buffer (same convention as the
//! W64/raw muxers). The streaming variant patches its chunk lengths inside
//! the in-memory header buffer and needs no trailer patch.
//!
//! `av_interleaved_write_frame` behavior that is observable in the output is
//! folded into [`AsfMuxer::write_packet`]: `guess_pkt_duration` from
//! `libavformat/mux.c` fills zero packet durations from `avg_frame_rate`
//! (video) or the codec frame size (audio), exactly as the CLI path does
//! before calling the ASF muxer. The ASF muxer sets `max_interleave_delta =
//! 0`, so packets are written in input order with no reordering.
//!
//! Documented limits:
//! - `avoid_negative_ts` handling lives in the mux core, not in `asfenc.c`;
//!   the caller is expected to hand over non-negative timestamps.
//! - Index entries in the gaps between keyframes are zero-filled instead of
//!   the uninitialized memory upstream leaves there.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_G726, AV_CODEC_ID_WMAV2, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::opt::{AVDictionary, av_dict_count, av_dict_get, av_dict_set};
use rustmpeg_util::{AVRational, av_rescale_q};

use crate::asf::{
    AsfIndex, IoWriter, MemWriter, avtime_to_filetime, metadata_conv, put_str16le, put_str16le_dyn,
};
use crate::guid::{self, AsfGuid};
use crate::lang::{codespace, convert_lang_to};
use crate::riff::{
    FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX, av_get_audio_frame_duration2, put_bmp_header,
    put_wav_header,
};

/// `ASF_INDEXED_INTERVAL`.
pub const ASF_INDEXED_INTERVAL: i32 = 10_000_000;
/// `ASF_INDEX_BLOCK`.
pub const ASF_INDEX_BLOCK: u32 = 1 << 9;
/// `ASF_PAYLOADS_PER_PACKET`.
pub const ASF_PAYLOADS_PER_PACKET: u32 = 63;
/// `ASF_PACKET_ERROR_CORRECTION_DATA_SIZE`.
pub const ASF_PACKET_ERROR_CORRECTION_DATA_SIZE: i32 = 0x2;
/// `ASF_PACKET_ERROR_CORRECTION_FLAGS`.
pub const ASF_PACKET_ERROR_CORRECTION_FLAGS: u8 = 0x82;
/// `ASF_PPI_PROPERTY_FLAGS`.
pub const ASF_PPI_PROPERTY_FLAGS: u8 = 0x5d;
/// `ASF_PAYLOAD_FLAGS`.
pub const ASF_PAYLOAD_FLAGS: u8 = 0x80;
/// `ASF_PAYLOAD_REPLICATED_DATA_LENGTH`.
pub const ASF_PAYLOAD_REPLICATED_DATA_LENGTH: i32 = 0x08;
/// `PACKET_HEADER_MIN_SIZE`.
pub const PACKET_HEADER_MIN_SIZE: i32 = 11;
/// `PAYLOAD_HEADER_SIZE_SINGLE_PAYLOAD`.
pub const PAYLOAD_HEADER_SIZE_SINGLE_PAYLOAD: i32 = 15;
/// `PAYLOAD_HEADER_SIZE_MULTIPLE_PAYLOADS`.
pub const PAYLOAD_HEADER_SIZE_MULTIPLE_PAYLOADS: i32 = 17;
/// `SINGLE_PAYLOAD_HEADERS`.
pub const SINGLE_PAYLOAD_HEADERS: i32 = PACKET_HEADER_MIN_SIZE + PAYLOAD_HEADER_SIZE_SINGLE_PAYLOAD;
/// `MULTI_PAYLOAD_HEADERS`.
pub const MULTI_PAYLOAD_HEADERS: i32 =
    PACKET_HEADER_MIN_SIZE + 1 + 2 * PAYLOAD_HEADER_SIZE_MULTIPLE_PAYLOADS;
/// `DATA_HEADER_SIZE`.
pub const DATA_HEADER_SIZE: i32 = 50;
/// `PACKET_SIZE_MAX`.
pub const PACKET_SIZE_MAX: usize = 65536;
/// `PACKET_SIZE_MIN`.
pub const PACKET_SIZE_MIN: i32 = 100;
/// `PREROLL_TIME` (ms).
pub const PREROLL_TIME: i32 = 3100;

/// Muxer options (`asf_options`: `packet_size`).
#[derive(Debug, Clone)]
pub struct AsfMuxerOptions {
    /// `packet_size` (default 3200, range 100..=65536).
    pub packet_size: i32,
}

impl Default for AsfMuxerOptions {
    fn default() -> Self {
        Self { packet_size: 3200 }
    }
}

/// `ASFStream` (asfenc.c).
#[derive(Debug, Clone, Default)]
pub struct AsfMuxStream {
    pub num: i32,
    pub seq: u8,
    pub stream_language_index: u16,
}

/// A chapter written through the ASF Marker object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsfMuxChapter {
    pub start: i64,
    pub time_base: AVRational,
    pub title: Option<String>,
}

/// ASF muxer (`ff_asf_muxer` / `ff_asf_stream_muxer`).
#[derive(Debug)]
pub struct AsfMuxer {
    pub seqno: u32,
    pub is_streamed: bool,
    /// Per AVStream index state (`ASFStream streams[128]`).
    pub streams: Vec<AsfMuxStream>,
    /// Language codes gathered from stream metadata (`languages[128]`).
    pub languages: Vec<&'static str>,
    pub nb_languages: i32,
    pub creation_time: i64,
    /// How many packets are in the file (invalid if broadcasting).
    pub nb_packets: u64,
    /// In 100ns units.
    pub duration: i64,
    pub multi_payloads_present: bool,
    pub packet_size_left: i32,
    pub packet_timestamp_start: i64,
    pub packet_timestamp_end: i64,
    pub packet_nb_payloads: u32,
    /// The in-packet buffer (`asf->pb` over `packet_buf`).
    pub packet_buf: MemWriter,
    /// Beginning of the first data packet.
    pub data_offset: u64,
    pub index_ptr: Vec<AsfIndex>,
    pub maximum_packet: u16,
    pub next_packet_number: u32,
    pub next_packet_count: u16,
    pub next_packet_offset: u64,
    pub next_start_sec: i32,
    pub end_sec: i32,
    pub packet_size: i32,
    /// `AVFormatContext.metadata` analogue.
    pub metadata: Option<AVDictionary>,
    /// `AVFormatContext.chapters` analogue.
    pub chapters: Vec<AsfMuxChapter>,
    /// `AVFormatContext.strict_std_compliance`.
    pub strict_std_compliance: i32,
    /// Muxer options.
    pub options: AsfMuxerOptions,
    /// Data size captured before the index was written (for the patch).
    data_size_at_trailer: i64,
    /// Length of the header + data header written by `write_header`.
    header_len: usize,
    started: bool,
}

impl Default for AsfMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl AsfMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            seqno: 0,
            is_streamed: false,
            streams: (0..128).map(|_| AsfMuxStream::default()).collect(),
            languages: Vec::new(),
            nb_languages: 0,
            creation_time: 0,
            nb_packets: 0,
            duration: 0,
            multi_payloads_present: false,
            packet_size_left: 0,
            packet_timestamp_start: -1,
            packet_timestamp_end: -1,
            packet_nb_payloads: 0,
            packet_buf: MemWriter::default(),
            data_offset: 0,
            index_ptr: Vec::new(),
            maximum_packet: 0,
            next_packet_number: 0,
            next_packet_count: 0,
            next_packet_offset: 0,
            next_start_sec: 0,
            end_sec: 0,
            packet_size: 3200,
            metadata: None,
            chapters: Vec::new(),
            strict_std_compliance: 0,
            options: AsfMuxerOptions::default(),
            data_size_at_trailer: 0,
            header_len: 0,
            started: false,
        }
    }

    /// Set the global metadata dictionary (`AVFormatContext.metadata`).
    pub fn set_metadata(&mut self, metadata: Vec<(String, String)>) {
        let mut d: Option<AVDictionary> = None;
        for (k, v) in metadata {
            let _ = av_dict_set(&mut d, Some(&k), Some(&v), 0);
        }
        self.metadata = d;
    }

    /// Muxer `packet_size` option.
    pub fn set_packet_size(&mut self, packet_size: i32) {
        self.options.packet_size = packet_size;
    }

    /// Use the streaming (`asf_stream`) variant: no seekable header rewrite,
    /// no index, streamed chunks instead.
    pub fn set_streamed(&mut self, streamed: bool) {
        self.is_streamed = streamed;
    }

    /// `put_str16`: length-prefixed UTF-16LE string through a scratch buffer.
    fn put_str16(w: &mut MemWriter, dyn_buf: &mut Vec<u8>, tag: &str) {
        put_str16le_dyn(dyn_buf, tag);
        let len = dyn_buf.len() as u16;
        w.wl16(len);
        w.write(dyn_buf);
        dyn_buf.clear();
    }

    /// `put_header`: write a GUID object header with a placeholder size.
    fn put_header(w: &mut MemWriter, g: &AsfGuid) -> i64 {
        let pos = w.tell();
        w.guid(g);
        w.wl64(24);
        pos
    }

    /// `end_header`: patch the object size field.
    fn end_header(w: &mut MemWriter, pos: i64) {
        let pos1 = w.tell();
        w.seek(pos + 16, 0);
        w.wl64((pos1 - pos) as u64);
        w.seek(pos1, 0);
    }

    /// `put_chunk` (streaming mode only).
    fn put_chunk(
        &mut self,
        io: &mut IoWriter,
        type_: u16,
        payload_length: i32,
        flags: u16,
    ) -> Result<(), i32> {
        let length = payload_length + 8;
        io.wl16(type_)?;
        io.wl16(length as u16)?; // size
        io.wl32(self.seqno)?; // sequence number
        io.wl16(flags)?; // unknown bytes
        io.wl16(length as u16)?; // size_confirm
        self.seqno += 1;
        Ok(())
    }

    /// `get_send_time`.
    fn get_send_time(&self, pres_time: i64) -> (i32, u64) {
        let mut send_time: i32 = 0;
        let mut offset = self.data_offset + DATA_HEADER_SIZE as u64;
        for i in 0..self.next_start_sec.max(0) as usize {
            let Some(e) = self.index_ptr.get(i) else {
                break;
            };
            if pres_time <= e.send_time as i64 {
                break;
            }
            send_time = e.send_time as i32;
            offset = e.offset;
        }
        (send_time / 10000, offset)
    }

    /// `asf_write_header1`: write the header objects and the data header.
    #[allow(clippy::too_many_lines)]
    fn write_header_1(
        &mut self,
        ctx: &mut AVFormatContext,
        w: &mut MemWriter,
        file_size: i64,
        data_chunk_size: i64,
    ) -> Result<(), i32> {
        metadata_conv(
            &mut self.metadata,
            Some(crate::asf::ASF_METADATA_CONV),
            None,
        );

        let get_tag = |d: &Option<AVDictionary>, k: &str| {
            av_dict_get(d.as_ref(), k, None, 0).and_then(|e| e.value.clone())
        };
        let tags: [Option<String>; 5] = [
            get_tag(&self.metadata, "title"),
            get_tag(&self.metadata, "author"),
            get_tag(&self.metadata, "copyright"),
            get_tag(&self.metadata, "comment"),
            get_tag(&self.metadata, "rating"),
        ];
        let has_title = tags.iter().any(Option::is_some);
        let mut has_aspect_ratio = 0;
        let mut audio_language_counts = [0i32; 128];

        let duration = self.duration + i64::from(PREROLL_TIME) * 10000;

        if file_size == 0 {
            // ff_parse_creation_time_metadata: parse and (on success or
            // error) drop the tag so it is not written again.
            let ret = match av_dict_get(self.metadata.as_ref(), "creation_time", None, 0) {
                Some(e) => {
                    let v = e.value.clone().unwrap_or_default();
                    match crate::asfdec::parse_time(&v) {
                        Ok(ts) => {
                            self.creation_time = ts;
                            1
                        }
                        Err(_) => -22,
                    }
                }
                None => 0,
            };
            if ret != 0 {
                let _ = av_dict_set(&mut self.metadata, Some("creation_time"), None, 0);
            }
        }

        let metadata_count = av_dict_count(self.metadata.as_ref());

        let mut bit_rate: i32 = 0;
        for n in 0..ctx.streams.len() {
            let st = &mut ctx.streams[n];
            st.time_base = AVRational::new(1, 1000); // 32 bit pts in ms
            bit_rate = bit_rate.wrapping_add(st.codecpar.bit_rate as i32);
            if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO
                && st.codecpar.sample_aspect_ratio.num > 0
                && st.codecpar.sample_aspect_ratio.den > 0
            {
                has_aspect_ratio += 1;
            }

            let entry = st
                .metadata
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("language"))
                .map(|(_, v)| v.clone());
            if let Some(lang) = entry {
                if let Some(iso6391lang) = convert_lang_to(&lang, codespace::ISO639_1) {
                    let mut i: i32 = 0;
                    while i < self.nb_languages {
                        if self.languages[i as usize] == iso6391lang {
                            self.streams[n].stream_language_index = i as u16;
                            break;
                        }
                        i += 1;
                    }
                    if i >= self.nb_languages {
                        if (self.nb_languages as usize) < 128 {
                            if self.languages.len() <= self.nb_languages as usize {
                                self.languages.push(iso6391lang);
                            } else {
                                self.languages[self.nb_languages as usize] = iso6391lang;
                            }
                        }
                        self.streams[n].stream_language_index = self.nb_languages as u16;
                        self.nb_languages += 1;
                    }
                    if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
                        let idx = self.streams[n].stream_language_index as usize;
                        if idx < 128 {
                            audio_language_counts[idx] += 1;
                        }
                    }
                }
            } else {
                self.streams[n].stream_language_index = 128;
            }
        }

        if self.is_streamed {
            // put_chunk into the header buffer (streaming start-of-stream).
            let length = 8i32;
            w.wl16(0x4824);
            w.wl16(length as u16);
            w.wl32(self.seqno);
            w.wl16(0xc00);
            w.wl16(length as u16);
            self.seqno += 1;
        }

        w.guid(&guid::HEADER);
        w.wl64(u64::MAX); // header length, patched after
        w.wl32(
            (3 + i32::from(has_title) + i32::from(metadata_count != 0) + ctx.streams.len() as i32)
                as u32,
        ); // number of chunks in header
        w.w8(1);
        w.w8(2);

        /* file header */
        let header_offset = w.tell();
        let hpos = Self::put_header(w, &guid::FILE_HEADER);
        w.guid(&guid::MY_GUID);
        w.wl64(file_size as u64);
        w.wl64(avtime_to_filetime(self.creation_time) as u64);
        w.wl64(self.nb_packets); // number of packets
        w.wl64(duration as u64); // end time stamp (in 100ns units)
        w.wl64(self.duration as u64); // duration (in 100ns units)
        w.wl64(PREROLL_TIME as u64); // start time stamp
        w.wl32(if self.is_streamed { 3 } else { 2 }); // ???
        w.wl32(self.packet_size as u32); // packet size
        w.wl32(self.packet_size as u32); // packet size
        w.wl32(if bit_rate != 0 {
            bit_rate as u32
        } else {
            u32::MAX
        }); // Maximum data rate in bps
        Self::end_header(w, hpos);

        /* header_extension */
        let hpos = Self::put_header(w, &guid::HEAD1_GUID);
        w.guid(&guid::HEAD2_GUID);
        w.wl16(6);
        w.wl32(0); // length, to be filled later
        if self.nb_languages != 0 {
            let mut nb_audio_languages = 0;
            let hpos2 = Self::put_header(w, &guid::LANGUAGE_GUID);
            w.wl16(self.nb_languages as u16);
            for i in 0..self.nb_languages as usize {
                w.w8(6);
                let s = self.languages[i];
                let mut tmp = MemWriter::new();
                put_str16le(&mut tmp, s);
                w.write(&tmp.buf);
            }
            Self::end_header(w, hpos2);

            for i in 0..self.nb_languages as usize {
                if audio_language_counts[i] != 0 {
                    nb_audio_languages += 1;
                }
            }
            if nb_audio_languages > 1 {
                let hpos2 = Self::put_header(w, &guid::GROUP_MUTUAL_EXCLUSION_OBJECT);
                w.guid(&guid::MUTEX_LANGUAGE);
                w.wl16(nb_audio_languages as u16);
                for i in 0..self.nb_languages as usize {
                    if audio_language_counts[i] != 0 {
                        w.wl16(audio_language_counts[i] as u16);
                        for n in 0..ctx.streams.len() {
                            if self.streams[n].stream_language_index == i as u16
                                && ctx.streams[n].codecpar.codec_type == AVMEDIA_TYPE_AUDIO
                            {
                                w.wl16((n + 1) as u16);
                            }
                        }
                    }
                }
                Self::end_header(w, hpos2);
            }

            for n in 0..ctx.streams.len() {
                if self.streams[n].stream_language_index > 127 {
                    continue;
                }
                let es_pos = Self::put_header(w, &guid::EXT_STREAM_HEADER);
                w.wl64(0); // start time
                w.wl64(0); // end time
                w.wl32(ctx.streams[n].codecpar.bit_rate as u32); // data bitrate bps
                w.wl32(5000); // buffer size ms
                w.wl32(0); // initial buffer fullness
                w.wl32(ctx.streams[n].codecpar.bit_rate as u32); // peak data bitrate
                w.wl32(5000); // maximum buffer size ms
                w.wl32(0); // max initial buffer fullness
                w.wl32(0); // max object size
                w.wl32(u32::from(!self.is_streamed) << 1); // flags - seekable
                w.wl16((n + 1) as u16); // stream number
                w.wl16(self.streams[n].stream_language_index); // language id index
                w.wl64(0); // avg time per frame
                w.wl16(0); // stream name count
                w.wl16(0); // payload extension system count
                Self::end_header(w, es_pos);
            }
        }
        if has_aspect_ratio > 0 {
            let hpos2 = Self::put_header(w, &guid::METADATA_HEADER);
            w.wl16((2 * has_aspect_ratio) as u16);
            for n in 0..ctx.streams.len() {
                let par = &ctx.streams[n].codecpar;
                if par.codec_type == AVMEDIA_TYPE_VIDEO
                    && par.sample_aspect_ratio.num > 0
                    && par.sample_aspect_ratio.den > 0
                {
                    let sar = par.sample_aspect_ratio;
                    w.wl16(0);
                    // the stream number is set like this below
                    w.wl16((n + 1) as u16);
                    w.wl16(26); // name_len
                    w.wl16(3); // value_type
                    w.wl32(4); // value_len
                    let mut tmp = MemWriter::new();
                    put_str16le(&mut tmp, "AspectRatioX");
                    w.write(&tmp.buf);
                    w.wl32(sar.num as u32);
                    w.wl16(0);
                    // the stream number is set like this below
                    w.wl16((n + 1) as u16);
                    w.wl16(26); // name_len
                    w.wl16(3); // value_type
                    w.wl32(4); // value_len
                    let mut tmp = MemWriter::new();
                    put_str16le(&mut tmp, "AspectRatioY");
                    w.write(&tmp.buf);
                    w.wl32(sar.den as u32);
                }
            }
            Self::end_header(w, hpos2);
        }
        {
            let pos1 = w.tell();
            w.seek(hpos + 42, 0);
            w.wl32((pos1 - hpos - 46) as u32);
            w.seek(pos1, 0);
        }
        Self::end_header(w, hpos);

        let mut dyn_buf: Vec<u8> = Vec::new();

        /* title and other info */
        if has_title {
            let hpos = Self::put_header(w, &guid::COMMENT_HEADER);
            for tag in &tags {
                let len = match tag {
                    Some(s) => put_str16le_dyn(&mut dyn_buf, s),
                    None => 0,
                };
                w.wl16(len as u16);
            }
            w.write(&dyn_buf);
            dyn_buf.clear();
            Self::end_header(w, hpos);
        }
        if metadata_count != 0 {
            let hpos = Self::put_header(w, &guid::EXTENDED_CONTENT_HEADER);
            w.wl16(metadata_count as u16);
            let entries: Vec<(String, Option<String>)> = self
                .metadata
                .as_ref()
                .map(|d| {
                    d.entries()
                        .iter()
                        .map(|e| (e.key.clone(), e.value.clone()))
                        .collect()
                })
                .unwrap_or_default();
            for (key, value) in entries {
                Self::put_str16(w, &mut dyn_buf, &key);
                w.wl16(0);
                let v = value.unwrap_or_default();
                Self::put_str16(w, &mut dyn_buf, &v);
            }
            Self::end_header(w, hpos);
        }
        /* chapters using ASF markers */
        if !self.is_streamed && !self.chapters.is_empty() {
            // `write_markers` writes to the real AVIO; here everything goes to
            // the in-memory header buffer.
            self.write_markers_into(w, &mut dyn_buf)?;
        }

        /* stream headers */
        for n in 0..ctx.streams.len() {
            let par = ctx.streams[n].codecpar.clone();
            self.streams[n].num = (n + 1) as i32;
            self.streams[n].seq = 1;

            let (wav_extra_size, extra_size, extra_size2) = if par.codec_type == AVMEDIA_TYPE_AUDIO
            {
                (0, 18, 8)
            } else {
                (
                    par.extradata.len() as i32,
                    0x33 + par.extradata.len() as i32,
                    0,
                )
            };

            let hpos = Self::put_header(w, &guid::STREAM_HEADER);
            if par.codec_type == AVMEDIA_TYPE_AUDIO {
                w.guid(&guid::AUDIO_STREAM);
                w.guid(&guid::AUDIO_CONCEAL_SPREAD);
            } else {
                w.guid(&guid::VIDEO_STREAM);
                w.guid(&guid::VIDEO_CONCEAL_NONE);
            }
            w.wl64(0); // ???
            let es_pos = w.tell();
            w.wl32(extra_size as u32); // wav header len
            w.wl32(extra_size2 as u32); // additional data len
            w.wl16((n + 1) as u16); // stream number
            w.wl32(0); // ???

            if par.codec_type == AVMEDIA_TYPE_AUDIO {
                /* WAVEFORMATEX header */
                let wavsize = put_wav_header(
                    w,
                    &par,
                    FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX,
                    self.strict_std_compliance,
                );
                if wavsize < 0 {
                    return Err(wavsize);
                }
                if wavsize != extra_size {
                    let cur_pos = w.tell();
                    w.seek(es_pos, 0);
                    w.wl32(wavsize as u32); // wav header len
                    w.seek(cur_pos, 0);
                }
                /* ERROR Correction */
                w.w8(0x01);
                if par.codec_id == AV_CODEC_ID_ADPCM_G726 || par.block_align == 0 {
                    w.wl16(0x0190);
                    w.wl16(0x0190);
                } else {
                    w.wl16(par.block_align as u16);
                    w.wl16(par.block_align as u16);
                }
                w.wl16(0x01);
                w.w8(0x00);
            } else {
                w.wl32(par.width as u32);
                w.wl32(par.height as u32);
                w.w8(2); // ???
                w.wl16((40 + par.extradata.len()) as u16); // size

                /* BITMAPINFOHEADER header */
                put_bmp_header(w, &par, true, false, false);
            }
            let _ = wav_extra_size;
            Self::end_header(w, hpos);
        }

        /* media comments */
        let hpos = Self::put_header(w, &guid::CODEC_COMMENT_HEADER);
        w.guid(&guid::CODEC_COMMENT1_HEADER);
        w.wl32(ctx.streams.len() as u32);
        for n in 0..ctx.streams.len() {
            let par = &ctx.streams[n].codecpar;
            let type_: i32 = if par.codec_type == AVMEDIA_TYPE_AUDIO {
                2
            } else if par.codec_type == AVMEDIA_TYPE_VIDEO {
                1
            } else {
                -1
            };
            w.wl16(type_ as u16);
            let desc: Option<&str> = if par.codec_id == AV_CODEC_ID_WMAV2 {
                Some("Windows Media Audio V8")
            } else {
                codec_descriptor_name(par.codec_id)
            };
            if let Some(d) = desc {
                put_str16le_dyn(&mut dyn_buf, d);
                let len = dyn_buf.len();
                w.wl16((len / 2) as u16); // "number of characters"
                w.write(&dyn_buf);
                dyn_buf.clear();
            } else {
                w.wl16(0);
            }
            w.wl16(0); // no parameters

            /* id */
            if par.codec_type == AVMEDIA_TYPE_AUDIO {
                w.wl16(2);
                w.wl16(par.codec_tag as u16);
            } else {
                w.wl16(4);
                w.wl32(par.codec_tag);
            }
            if par.codec_tag == 0 {
                return Err(rustmpeg_util::averror(22));
            }
        }
        Self::end_header(w, hpos);

        /* patch the header size fields */
        let cur_pos = w.tell();
        let mut header_size = cur_pos - header_offset;
        if self.is_streamed {
            header_size += 8 + 30 + i64::from(DATA_HEADER_SIZE);

            w.seek(header_offset - 10 - 30, 0);
            w.wl16(header_size as u16);
            w.seek(header_offset - 2 - 30, 0);
            w.wl16(header_size as u16);

            header_size -= 8 + 30 + i64::from(DATA_HEADER_SIZE);
        }
        header_size += 24 + 6;
        w.seek(header_offset - 14, 0);
        w.wl64(header_size as u64);
        w.seek(cur_pos, 0);

        /* movie chunk, followed by packets of packet_size */
        self.data_offset = cur_pos as u64;
        w.guid(&guid::DATA_HEADER);
        w.wl64(data_chunk_size as u64);
        w.guid(&guid::MY_GUID);
        w.wl64(self.nb_packets); // nb packets
        w.w8(1); // ???
        w.w8(1); // ???
        Ok(())
    }

    /// `asf_write_markers` into the header buffer.
    fn write_markers_into(&mut self, w: &mut MemWriter, dyn_buf: &mut Vec<u8>) -> Result<(), i32> {
        let scale = AVRational::new(1, 10_000_000);
        let hpos = Self::put_header(w, &guid::MARKER_HEADER);
        w.guid(&guid::RESERVED_4);
        w.wl32(self.chapters.len() as u32);
        w.wl16(0);
        w.wl16(0);
        for c in &self.chapters {
            let pres_time = av_rescale_q(c.start, c.time_base, scale);
            let (send_time, offset) = self.get_send_time(pres_time);
            let mut len = 0usize;
            if let Some(t) = &c.title {
                put_str16le_dyn(dyn_buf, t);
                len = dyn_buf.len();
            }
            w.wl64(offset);
            w.wl64((pres_time + i64::from(PREROLL_TIME) * 10000) as u64);
            w.wl16((12 + len) as u16);
            w.wl32(send_time as u32);
            w.wl32(0);
            w.wl32((len / 2) as u32);
            if c.title.is_some() {
                w.write(dyn_buf);
                dyn_buf.clear();
            }
        }
        Self::end_header(w, hpos);
        Ok(())
    }

    /// `asf_write_header` (seekable variant).
    pub fn write_header_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.packet_size = self.options.packet_size;
        self.nb_packets = 0;
        if ctx.streams.len() > 127 {
            return Err(rustmpeg_util::averror(22));
        }
        self.index_ptr.clear();
        self.maximum_packet = 0;

        let mut hw = MemWriter::new();
        self.write_header_1(ctx, &mut hw, 0, i64::from(DATA_HEADER_SIZE))?;
        self.header_len = hw.buf.len();
        io.avio_write(&hw.buf).map_err(|e| e)?;

        self.packet_nb_payloads = 0;
        self.packet_timestamp_start = -1;
        self.packet_timestamp_end = -1;
        self.packet_buf = MemWriter::over(vec![0u8; self.packet_size as usize]);

        self.started = true;
        Ok(())
    }

    /// `put_payload_parsing_info`: writes the packet header to the output.
    fn put_payload_parsing_info(
        &mut self,
        io: &mut IoWriter,
        sendtime: u32,
        duration: u16,
        nb_payloads: u32,
        mut padsize: i32,
    ) -> Result<i32, i32> {
        let start = io.tell();
        let mut length_type_flags: u8 = 0;

        padsize -= PACKET_HEADER_MIN_SIZE;
        if self.multi_payloads_present {
            padsize -= 1;
        }
        debug_assert!(padsize >= 0);

        io.w8(ASF_PACKET_ERROR_CORRECTION_FLAGS)?;
        io.write(&[0u8; ASF_PACKET_ERROR_CORRECTION_DATA_SIZE as usize])?;

        if self.multi_payloads_present {
            length_type_flags |= crate::asf::ASF_PPI_FLAG_MULTIPLE_PAYLOADS_PRESENT;
        }
        if padsize > 0 {
            if padsize < 256 {
                length_type_flags |= crate::asf::ASF_PPI_FLAG_PADDING_LENGTH_FIELD_IS_BYTE;
            } else {
                length_type_flags |= crate::asf::ASF_PPI_FLAG_PADDING_LENGTH_FIELD_IS_WORD;
            }
        }
        io.w8(length_type_flags)?;
        io.w8(ASF_PPI_PROPERTY_FLAGS)?;
        if length_type_flags & crate::asf::ASF_PPI_FLAG_PADDING_LENGTH_FIELD_IS_WORD != 0 {
            io.wl16((padsize - 2) as u16)?;
        }
        if length_type_flags & crate::asf::ASF_PPI_FLAG_PADDING_LENGTH_FIELD_IS_BYTE != 0 {
            io.w8((padsize - 1) as u8)?;
        }
        io.wl32(sendtime)?;
        io.wl16(duration)?;
        if self.multi_payloads_present {
            io.w8((nb_payloads | u32::from(ASF_PAYLOAD_FLAGS)) as u8)?;
        }
        Ok((io.tell() - start) as i32)
    }

    /// `flush_packet`.
    fn flush_packet(&mut self, io: &mut IoWriter) -> Result<(), i32> {
        debug_assert!(self.packet_timestamp_end >= self.packet_timestamp_start);
        if self.is_streamed {
            self.put_chunk(io, 0x4424, self.packet_size, 0)?;
        }
        let packet_hdr_size = self.put_payload_parsing_info(
            io,
            self.packet_timestamp_start as u32,
            (self.packet_timestamp_end - self.packet_timestamp_start) as u16,
            self.packet_nb_payloads,
            self.packet_size_left,
        )?;
        let packet_filled_size = (self.packet_size - self.packet_size_left) as usize;
        debug_assert!(packet_hdr_size <= self.packet_size_left);
        if packet_filled_size <= self.packet_buf.buf.len() {
            let end = (self.packet_size as usize).min(self.packet_buf.buf.len());
            self.packet_buf.buf[packet_filled_size..end].fill(0);
        }
        let n = (self.packet_size - packet_hdr_size).max(0) as usize;
        let n = n.min(self.packet_buf.buf.len());
        io.write(&self.packet_buf.buf[..n])?;

        self.nb_packets += 1;
        self.packet_nb_payloads = 0;
        self.packet_timestamp_start = -1;
        self.packet_timestamp_end = -1;
        self.packet_buf.pos = 0;
        Ok(())
    }

    /// `put_payload_header` (into the packet buffer).
    fn put_payload_header(
        &mut self,
        stream: &AsfMuxStream,
        presentation_time: i64,
        m_obj_size: i32,
        m_obj_offset: i32,
        payload_len: i32,
        flags: i32,
    ) {
        let mut val = stream.num as u8;
        if flags & rustmpeg_util::pkt_flag::KEY != 0 {
            val |= crate::asf::ASF_PL_FLAG_KEY_FRAME;
        }
        let w = &mut self.packet_buf;
        w.w8(val);
        w.w8(stream.seq); // Media object number
        w.wl32(m_obj_offset as u32); // Offset Into Media Object
        w.w8(ASF_PAYLOAD_REPLICATED_DATA_LENGTH as u8);
        w.wl32(m_obj_size as u32); // Replicated Data - Media Object Size
        w.wl32(presentation_time as u32); // Replicated Data - Presentation Time
        if self.multi_payloads_present {
            w.wl16(payload_len as u16); // payload length
        }
    }

    /// `put_frame`.
    fn put_frame(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut IoWriter,
        stream_index: usize,
        timestamp: i64,
        buf: &[u8],
        m_obj_size: i32,
        flags: i32,
    ) -> Result<(), i32> {
        let mut m_obj_offset = 0i32;
        while m_obj_offset < m_obj_size {
            let mut payload_len = m_obj_size - m_obj_offset;
            let frag_len1: i32;
            if self.packet_timestamp_start == -1 {
                let multi_payload_constant = self.packet_size - MULTI_PAYLOAD_HEADERS;
                self.multi_payloads_present = payload_len < multi_payload_constant;
                self.packet_size_left = self.packet_size;
                if self.multi_payloads_present {
                    frag_len1 = multi_payload_constant - 1;
                } else {
                    frag_len1 = self.packet_size - SINGLE_PAYLOAD_HEADERS;
                }
                self.packet_timestamp_start = timestamp;
            } else {
                // multi payloads
                frag_len1 = self.packet_size_left
                    - PAYLOAD_HEADER_SIZE_MULTIPLE_PAYLOADS
                    - PACKET_HEADER_MIN_SIZE
                    - 1;
                if frag_len1 < payload_len
                    && ctx.streams[stream_index].codecpar.codec_type == AVMEDIA_TYPE_AUDIO
                {
                    self.flush_packet(io)?;
                    continue;
                }
                if self.packet_timestamp_start > i64::MAX - i64::from(u16::MAX)
                    || timestamp > self.packet_timestamp_start + i64::from(u16::MAX)
                {
                    self.flush_packet(io)?;
                    continue;
                }
            }
            if frag_len1 > 0 {
                if payload_len > frag_len1 {
                    payload_len = frag_len1;
                } else if payload_len == frag_len1 - 1 {
                    // additional byte needed to put padding length
                    payload_len = frag_len1 - 2;
                }
                let stream = self.streams[stream_index].clone();
                self.put_payload_header(
                    &stream,
                    timestamp + i64::from(PREROLL_TIME),
                    m_obj_size,
                    m_obj_offset,
                    payload_len,
                    flags,
                );
                let start = m_obj_offset as usize;
                let end = (start + payload_len as usize).min(buf.len());
                self.packet_buf.write(&buf[start..end]);

                if self.multi_payloads_present {
                    self.packet_size_left -= payload_len + PAYLOAD_HEADER_SIZE_MULTIPLE_PAYLOADS;
                } else {
                    self.packet_size_left -= payload_len + PAYLOAD_HEADER_SIZE_SINGLE_PAYLOAD;
                }
                self.packet_timestamp_end = timestamp;
                self.packet_nb_payloads += 1;
            } else {
                payload_len = 0;
            }
            m_obj_offset += payload_len;

            if !self.multi_payloads_present {
                self.flush_packet(io)?;
            } else if self.packet_size_left
                <= PAYLOAD_HEADER_SIZE_MULTIPLE_PAYLOADS + PACKET_HEADER_MIN_SIZE + 1
            {
                self.flush_packet(io)?;
            } else if self.packet_nb_payloads == ASF_PAYLOADS_PER_PACKET {
                self.flush_packet(io)?;
            }
        }
        self.streams[stream_index].seq = self.streams[stream_index].seq.wrapping_add(1);
        Ok(())
    }

    /// `update_index`.
    fn update_index(
        &mut self,
        start_sec: i32,
        packet_number: u32,
        packet_count: u16,
        packet_offset: u64,
    ) {
        if start_sec > self.next_start_sec {
            if self.next_start_sec == 0 {
                self.next_packet_number = packet_number;
                self.next_packet_count = packet_count;
                self.next_packet_offset = packet_offset;
            }
            if start_sec > 0 {
                let want = start_sec as usize;
                if self.index_ptr.len() < want {
                    self.index_ptr.resize(want, AsfIndex::default());
                }
            }
            for i in self.next_start_sec.max(0) as usize..start_sec.max(0) as usize {
                if i < self.index_ptr.len() {
                    self.index_ptr[i].packet_number = self.next_packet_number;
                    self.index_ptr[i].packet_count = self.next_packet_count;
                    self.index_ptr[i].send_time = (self.next_start_sec as i64 * 10_000_000) as u64;
                    self.index_ptr[i].offset = self.next_packet_offset;
                }
            }
        }
        self.maximum_packet = self.maximum_packet.max(packet_count);
        self.next_packet_number = packet_number;
        self.next_packet_count = packet_count;
        self.next_packet_offset = packet_offset;
        self.next_start_sec = start_sec;
    }

    /// `asf_write_packet`.
    pub fn write_packet_impl(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut IoWriter,
        pkt: &rustmpeg_util::AVPacket,
    ) -> Result<(), i32> {
        let offset = io.tell();
        let par = &ctx.streams[pkt.stream_index as usize].codecpar;
        let mut flags = pkt.flags;
        if par.codec_type == AVMEDIA_TYPE_AUDIO {
            flags &= !rustmpeg_util::pkt_flag::KEY;
        }
        let mut pts = if pkt.pts != rustmpeg_util::AV_NOPTS_VALUE {
            pkt.pts
        } else {
            pkt.dts
        };
        if pts == rustmpeg_util::AV_NOPTS_VALUE {
            return Err(rustmpeg_util::averror(22));
        }
        if pts < -i64::from(PREROLL_TIME)
            || pts
                > i64::from((i32::MAX - 3) / 10000) * i64::from(ASF_INDEXED_INTERVAL)
                    - i64::from(PREROLL_TIME)
        {
            return Err(rustmpeg_util::averror(22));
        }
        pts *= 10000;
        self.duration = self.duration.max(pts + pkt.duration * 10000);
        let packet_number = self.nb_packets as u32;
        self.put_frame(
            ctx,
            io,
            pkt.stream_index as usize,
            pkt.dts,
            pkt.data(),
            pkt.size() as i32,
            flags,
        )?;
        let start_sec = ((i64::from(PREROLL_TIME) * 10000 + pts + i64::from(ASF_INDEXED_INTERVAL)
            - 1)
            / i64::from(ASF_INDEXED_INTERVAL)) as i32;
        /* check index */
        if !self.is_streamed && flags & rustmpeg_util::pkt_flag::KEY != 0 {
            let packet_count = (self.nb_packets as u32).wrapping_sub(packet_number) as u16;
            self.update_index(start_sec, packet_number, packet_count, offset as u64);
        }
        self.end_sec = start_sec;
        Ok(())
    }

    /// `asf_write_index`.
    fn write_index(&mut self, io: &mut IoWriter) -> Result<(), i32> {
        let count = self.next_start_sec;
        let max = self.maximum_packet;
        io.guid(&guid::SIMPLE_INDEX_HEADER)?;
        io.wl64((24 + 16 + 8 + 4 + 4 + (4 + 2) * count) as u64)?;
        io.guid(&guid::MY_GUID)?;
        io.wl64(ASF_INDEXED_INTERVAL as u64)?;
        io.wl32(u32::from(max))?;
        io.wl32(count as u32)?;
        for i in 0..count as usize {
            io.wl32(self.index_ptr[i].packet_number)?;
            io.wl16(self.index_ptr[i].packet_count)?;
        }
        Ok(())
    }

    /// `asf_write_trailer` (without the seek-back header rewrite, which is
    /// [`Self::patch_header`]).
    pub fn write_trailer_impl(&mut self, io: &mut IoWriter) -> Result<(), i32> {
        /* flush the current packet */
        if self.packet_buf.pos > 0 {
            self.flush_packet(io)?;
        }

        /* write index */
        let data_size = io.tell();
        self.data_size_at_trailer = data_size;
        if !self.is_streamed && self.next_start_sec != 0 {
            self.update_index(self.end_sec + 1, 0, 0, 0);
            self.write_index(io)?;
        }

        if self.is_streamed {
            self.put_chunk(io, 0x4524, 0, 0)?; /* end of stream */
        }
        Ok(())
    }

    /// The seekable `asf_write_trailer` rewrite: regenerate the header with
    /// the final file size and data size and copy it over the start of the
    /// finished buffer (upstream seeks back to 0 and calls
    /// `asf_write_header1` again).
    pub fn patch_header(&mut self, ctx: &mut AVFormatContext, buf: &mut [u8]) -> Result<(), i32> {
        if self.is_streamed {
            // asf_write_trailer never rewrites a streamed header.
            return Ok(());
        }
        let file_size = buf.len() as i64;
        let data_chunk_size = self.data_size_at_trailer - self.data_offset as i64;
        let mut hw = MemWriter::new();
        self.write_header_1(ctx, &mut hw, file_size, data_chunk_size)?;
        if hw.buf.len() != self.header_len {
            // Upstream overwrites in place; a different length would corrupt
            // the following data, so report it instead of shifting bytes.
            return Err(rustmpeg_util::averror(22));
        }
        let n = hw.buf.len().min(buf.len());
        buf[..n].copy_from_slice(&hw.buf[..n]);
        Ok(())
    }
}

/// `guess_pkt_duration` (libavformat/mux.c): fill a zero packet duration
/// from the stream's frame rate / codec frame size. This is what
/// `av_interleaved_write_frame` does before the ASF muxer sees the packet.
pub fn guess_pkt_duration(ctx: &AVFormatContext, pkt: &mut rustmpeg_util::AVPacket) {
    if pkt.duration < 0 && ctx.streams[pkt.stream_index as usize].codecpar.codec_type != 3 {
        pkt.duration = 0;
    }
    if pkt.duration != 0 {
        return;
    }
    let st = &ctx.streams[pkt.stream_index as usize];
    match st.codecpar.codec_type {
        AVMEDIA_TYPE_VIDEO => {
            if st.avg_frame_rate.num > 0 && st.avg_frame_rate.den > 0 {
                pkt.duration = av_rescale_q(
                    1,
                    AVRational::new(st.avg_frame_rate.den, st.avg_frame_rate.num),
                    st.time_base,
                );
            } else if i64::from(st.time_base.num) * 1000 > i64::from(st.time_base.den) {
                pkt.duration = 1;
            }
        }
        AVMEDIA_TYPE_AUDIO => {
            let frame_size = av_get_audio_frame_duration2(&st.codecpar, pkt.size() as i32);
            if frame_size != 0 && st.codecpar.sample_rate != 0 {
                pkt.duration = av_rescale_q(
                    i64::from(frame_size),
                    AVRational::new(1, st.codecpar.sample_rate),
                    st.time_base,
                );
            }
        }
        _ => {}
    }
}

/// `avcodec_descriptor_get(id)->name` subset (libavcodec/codec_desc.c).
#[must_use]
pub fn codec_descriptor_name(id: i32) -> Option<&'static str> {
    use rustmpeg_codec_core::codec_id::*;
    Some(match id {
        AV_CODEC_ID_MPEG4 => "mpeg4",
        AV_CODEC_ID_MSMPEG4V3 => "msmpeg4v3",
        AV_CODEC_ID_WMV1 => "wmv1",
        AV_CODEC_ID_WMV2 => "wmv2",
        AV_CODEC_ID_WMV3 => "wmv3",
        AV_CODEC_ID_MJPEG => "mjpeg",
        AV_CODEC_ID_MPEG1VIDEO => "mpeg1video",
        AV_CODEC_ID_MPEG2VIDEO => "mpeg2video",
        AV_CODEC_ID_H264 => "h264",
        AV_CODEC_ID_HEVC => "hevc",
        AV_CODEC_ID_MP2 => "mp2",
        AV_CODEC_ID_MP3 => "mp3",
        AV_CODEC_ID_AAC => "aac",
        AV_CODEC_ID_AC3 => "ac3",
        AV_CODEC_ID_EAC3 => "eac3",
        AV_CODEC_ID_DTS => "dts",
        AV_CODEC_ID_WMAV1 => "wmav1",
        AV_CODEC_ID_WMAV2 => "wmav2",
        AV_CODEC_ID_WMAPRO => "wmapro",
        AV_CODEC_ID_WMALOSSLESS => "wmalossless",
        AV_CODEC_ID_PCM_S16LE => "pcm_s16le",
        AV_CODEC_ID_PCM_U8 => "pcm_u8",
        AV_CODEC_ID_PCM_ALAW => "pcm_alaw",
        AV_CODEC_ID_PCM_MULAW => "pcm_mulaw",
        AV_CODEC_ID_FLAC => "flac",
        AV_CODEC_ID_VORBIS => "vorbis",
        AV_CODEC_ID_OPUS => "opus",
        AV_CODEC_ID_SPEEX => "speex",
        AV_CODEC_ID_ADPCM_MS => "adpcm_ms",
        AV_CODEC_ID_ADPCM_IMA_WAV => "adpcm_ima_wav",
        AV_CODEC_ID_GSM_MS => "gsm_ms",
        _ => return None,
    })
}

impl rustmpeg_format_core::context::OutputFormat for AsfMuxer {
    fn name(&self) -> &'static str {
        "asf"
    }

    fn long_name(&self) -> &'static str {
        "ASF (Advanced / Active Streaming Format)"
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
        pkt: &rustmpeg_util::AVPacket,
    ) -> Result<(), i32> {
        if !self.started {
            return Err(rustmpeg_util::averror(22));
        }
        // av_interleaved_write_frame: guess durations before the muxer.
        let mut pkt = pkt.clone();
        guess_pkt_duration(ctx, &mut pkt);
        let mut w = IoWriter::new(io);
        self.write_packet_impl(ctx, &mut w, &pkt)
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let mut w = IoWriter::new(io);
        self.write_trailer_impl(&mut w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MP3, AV_CODEC_ID_WMV2};
    use rustmpeg_codec_core::codec_par::AVCodecParameters;

    #[test]
    fn codec_names() {
        assert_eq!(codec_descriptor_name(AV_CODEC_ID_WMV2), Some("wmv2"));
        assert_eq!(codec_descriptor_name(AV_CODEC_ID_MP3), Some("mp3"));
        assert_eq!(codec_descriptor_name(123_456), None);
    }

    #[test]
    fn payload_constants_match_c_macros() {
        assert_eq!(PACKET_HEADER_MIN_SIZE, 11);
        assert_eq!(PAYLOAD_HEADER_SIZE_SINGLE_PAYLOAD, 15);
        assert_eq!(PAYLOAD_HEADER_SIZE_MULTIPLE_PAYLOADS, 17);
        assert_eq!(SINGLE_PAYLOAD_HEADERS, 26);
        assert_eq!(MULTI_PAYLOAD_HEADERS, 46);
        assert_eq!(ASF_PPI_PROPERTY_FLAGS, 0x5d);
    }

    #[test]
    fn duration_guess_video() {
        let mut ctx = AVFormatContext::new("t");
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.avg_frame_rate = AVRational::new(25, 1);
            st.time_base = AVRational::new(1, 1000);
        }
        let mut pkt = rustmpeg_util::AVPacket::new(&[0u8; 4]);
        pkt.stream_index = 0;
        pkt.duration = 0;
        guess_pkt_duration(&ctx, &mut pkt);
        assert_eq!(pkt.duration, 40);
    }

    #[test]
    fn duration_guess_audio_wma() {
        let mut ctx = AVFormatContext::new("t");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_WMAV2);
            st.codecpar.sample_rate = 44100;
            st.codecpar.block_align = 743;
            st.codecpar.bit_rate = 128000;
            st.codecpar.ch_layout.nb_channels = 1;
            st.time_base = AVRational::new(1, 1000);
        }
        let mut pkt = rustmpeg_util::AVPacket::new(&[0u8; 743]);
        pkt.stream_index = 0;
        guess_pkt_duration(&ctx, &mut pkt);
        assert_eq!(pkt.duration, 46);
    }
}
