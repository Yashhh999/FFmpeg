//! ASF demuxer - literal port of `libavformat/asfdec_f.c` (FFmpeg release/9.1).
//!
//! The C code drives an `AVIOContext`; here [`AsfReader`] reproduces AVIO's
//! read/EOF bookkeeping on top of the workspace `AvioRead` trait. Parser,
//! discard and index-entry plumbing that lives in `AVFormatContext` upstream
//! is folded into [`AsfDemuxer`] (see the field docs).
//!
//! Documented limits:
//! - `asfcrypt` (DRM payload decryption) is not implemented: DES/RC4 are not
//!   part of this crate. Encrypted payloads are returned unmodified (the C
//!   demuxer itself only decrypts when the caller supplied a 20-byte key; the
//!   DRM header objects are still parsed into metadata).
//! - `WM/Picture` and embedded ID3 byte arrays are not surfaced (the ID3v2
//!   subsystem is not part of this crate); `ff_asf_handle_byte_array`
//!   returns 1 as upstream does for unsupported names.
//! - `need_parsing` has no equivalent: packets are the raw ASF media objects,
//!   exactly what `asfdec_f.c` produces before the parser layer runs. Packet
//!   durations are therefore not invented here (the parser / muxer does it).
//! - `AVStream.discard` does not exist in the workspace context: the upstream
//!   default (`AVDISCARD_DEFAULT`) is used.
//! - `read_seek` takes no stream index or flags: stream 0 with
//!   `AVSEEK_FLAG_BACKWARD` (the CLI default) is assumed. The simple-index
//!   path is literal; the `ff_seek_frame_binary` fallback is a documented
//!   linear scan because `read_timestamp` is not part of the demuxer API.
//! - The plain ASF Index Object is not parsed (upstream `asfdec_f.c` only
//!   reads the Simple Index Object).
//! - Palette side data and `ds_span` descrambling are ported but have no
//!   oracle fixture in this crate.
//! - `ff_read_frame_flush` is approximated by resetting the ASF packet state
//!   (this crate has no parser queue to flush).

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_MJPEG, AV_CODEC_ID_MPEG2VIDEO,
    AV_CODEC_ID_MPEG4, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::opt::{AV_DICT_MULTIKEY, AVDictionary};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_dict_set,
    av_sat_sub64,
};

use crate::asf::{
    ASF_METADATA_CONV, AsfMainHeader, data_type, filetime_to_avtime, handle_byte_array,
    metadata_conv,
};
use crate::guid::{
    self, HEAD1_GUID, LANGUAGE_GUID, MARKER_HEADER, METADATA_HEADER, METADATA_LIBRARY_HEADER,
};
use crate::lang::{codespace, convert_lang_to};
use crate::reader::{AVERROR_EINVAL, AsfReader};
use crate::riff::{AV_INPUT_BUFFER_PADDING_SIZE, AVPALETTE_SIZE, bmp_codec_get_id};

/// `FRAME_HEADER_SIZE` (asfdec_f.c).
pub const FRAME_HEADER_SIZE: i32 = 6;

/// \LEN\ (asfdec_f.c): scratch bytes reserved by \get_tag\.
const LEN: usize = 22;

/// `AV_PKT_DATA_PALETTE` (libavcodec/packet.h) side-data type.
pub const AV_PKT_DATA_PALETTE: i32 = 0;

/// `AVDISCARD_DEFAULT` - the workspace `AVStream` has no discard field, so the
/// demuxer uses upstream's default value (same convention as nutdec).
const AVDISCARD_DEFAULT: i32 = 0;
/// `AVDISCARD_NONKEY`.
const AVDISCARD_NONKEY: i32 = 32;
/// `AVDISCARD_ALL`.
const AVDISCARD_ALL: i32 = 48;

/// `AVINDEX_KEYFRAME`.
pub const AVINDEX_KEYFRAME: i32 = 0x0001;
/// `AVINDEX_DISCARD_FRAME`.
pub const AVINDEX_DISCARD_FRAME: i32 = 0x0002;

/// `AVSEEK_FLAG_BACKWARD`.
pub const AVSEEK_FLAG_BACKWARD: i32 = 1;

/// `AVERROR(ENOSYS)` - `avio_seek_time` is unavailable on this IO.
pub const AVERROR_ENOSYS: i32 = rustmpeg_util::averror(38);

/// `ASFPayload` (asfdec_f.c).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AsfPayload {
    pub type_: u8,
    pub size: u16,
}

/// The per-stream `AVPacket` scratch buffer (`ASFStream.pkt`), rebuilt as a
/// plain `Vec<u8>` with the packet fields the C code touches.
#[derive(Debug, Clone)]
pub struct StreamPacket {
    pub data: Vec<u8>,
    /// `pkt.data != NULL` in C: an allocated packet, even when size is 0.
    pub allocated: bool,
    pub pts: i64,
    pub dts: i64,
    pub flags: i32,
    pub stream_index: i32,
    pub pos: i64,
    pub side_data: Vec<(i32, Vec<u8>)>,
}

impl Default for StreamPacket {
    fn default() -> Self {
        Self {
            data: Vec::new(),
            allocated: false,
            pts: AV_NOPTS_VALUE,
            dts: AV_NOPTS_VALUE,
            flags: 0,
            stream_index: 0,
            pos: -1,
            side_data: Vec::new(),
        }
    }
}

impl StreamPacket {
    /// `pkt.size`.
    #[must_use]
    pub fn size(&self) -> i32 {
        self.data.len() as i32
    }

    /// `av_packet_unref`.
    pub fn unref(&mut self) {
        *self = Self::default();
    }

    /// `av_shrink_packet`.
    pub fn shrink(&mut self, size: i32) {
        self.data.truncate(size.max(0) as usize);
    }
}

/// `ASFStream` (asfdec_f.c).
#[derive(Debug, Clone)]
pub struct AsfStream {
    pub num: i32,
    pub seq: u8,
    /// Use for reading.
    pub pkt: StreamPacket,
    pub frag_offset: i32,
    pub packet_obj_size: i32,
    pub timestamp: i32,
    pub duration: i64,
    pub skip_to_key: bool,
    pub pkt_clean: bool,
    pub ds_span: i32,
    pub ds_packet_size: i32,
    pub ds_chunk_size: i32,
    pub packet_pos: i64,
    pub stream_language_index: u16,
    pub palette_changed: bool,
    pub palette: [u32; 256],
    pub payload_ext_ct: i32,
    pub payload: [AsfPayload; 8],
    pub metadata: Option<AVDictionary>,
}

impl Default for AsfStream {
    fn default() -> Self {
        Self {
            num: 0,
            seq: 0,
            pkt: StreamPacket::default(),
            frag_offset: 0,
            packet_obj_size: 0,
            timestamp: 0,
            duration: 0,
            skip_to_key: false,
            pkt_clean: false,
            ds_span: 0,
            ds_packet_size: 0,
            ds_chunk_size: 0,
            packet_pos: 0,
            stream_language_index: 0,
            palette_changed: false,
            palette: [0u32; 256],
            payload_ext_ct: 0,
            payload: [AsfPayload::default(); 8],
            metadata: None,
        }
    }
}

/// One `AVIndexEntry` (`index_entries[i]`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexEntry {
    pub pos: i64,
    pub timestamp: i64,
    pub size: i32,
    pub min_distance: i32,
    pub flags: i32,
}

/// One chapter created by the Marker object (`avpriv_new_chapter`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsfChapter {
    pub id: i32,
    pub time_base: AVRational,
    pub start: i64,
    pub title: String,
}

/// Outcome of `asf_parse_packet`: `0` (packet), `1` (need an ASF packet).
#[derive(Debug)]
pub enum ParseOutcome {
    Packet(AVPacket),
    More,
}

/// ASF demuxer (`ff_asf_demuxer` + the `ASFContext` fields).
pub struct AsfDemuxer {
    /// Conversion table from ASF stream id to AVStream index (-1 = none).
    pub asfid2avid: [i32; 128],
    /// Per ASF stream id state.
    pub streams: Vec<AsfStream>,
    /// Bitrate per ASF stream id (extended stream properties).
    pub stream_bitrates: [u32; 128],
    /// Display aspect ratio per ASF stream id.
    pub dar: [AVRational; 128],
    /// RFC1766 language per stream (5 chars + NUL upstream).
    pub stream_languages: [[u8; 6]; 128],
    /// Packet filling / reading state.
    pub packet_size_left: i32,
    /// Beginning of the first data packet.
    pub data_offset: u64,
    /// Data object offset (excluding GUID and size).
    pub data_object_offset: u64,
    /// Size of the data object.
    pub data_object_size: u64,
    pub index_read: i32,
    pub hdr: AsfMainHeader,
    pub packet_flags: i32,
    pub packet_property: i32,
    pub packet_timestamp: i32,
    pub packet_segsizetype: i32,
    pub packet_segments: i32,
    pub packet_seq: i32,
    pub packet_replic_size: i32,
    pub packet_key_frame: i32,
    pub packet_padsize: i32,
    pub packet_frag_offset: u32,
    pub packet_frag_size: u32,
    pub packet_frag_timestamp: i64,
    pub ts_is_pts: i32,
    pub packet_multi_size: i32,
    pub packet_time_delta: i32,
    pub packet_time_start: i64,
    pub packet_pos: i64,
    /// AVStream index of the current payload (-1 = unknown).
    pub stream_index: i32,
    /// `asf->asf_st` as an index into [`Self::streams`] (-1 = NULL).
    pub asf_st: i32,
    pub no_resync_search: bool,
    pub export_xmp: bool,
    pub uses_std_ecc: i32,
    /// `AVFormatContext.packet_size` (data packet size).
    pub packet_size: i32,
    /// `AVFormatContext.metadata` analogue.
    pub metadata: Option<AVDictionary>,
    /// `AVStream.index_entries` (the workspace AVStream keeps it here).
    pub index_entries: Vec<Vec<IndexEntry>>,
    /// `AVFormatContext.chapters` created by Marker objects.
    pub chapters: Vec<AsfChapter>,
    started: bool,
}

impl Default for AsfDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl AsfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            asfid2avid: [-1; 128],
            streams: (0..128).map(|_| AsfStream::default()).collect(),
            stream_bitrates: [0; 128],
            dar: [AVRational::new(0, 1); 128],
            stream_languages: [[0; 6]; 128],
            packet_size_left: 0,
            data_offset: 0,
            data_object_offset: 0,
            data_object_size: 0,
            index_read: 0,
            hdr: AsfMainHeader::default(),
            packet_flags: 0,
            packet_property: 0,
            packet_timestamp: 0,
            packet_segsizetype: 0,
            packet_segments: 0,
            packet_seq: 0,
            packet_replic_size: 0,
            packet_key_frame: 0,
            packet_padsize: 0,
            packet_frag_offset: 0,
            packet_frag_size: 0,
            packet_frag_timestamp: 0,
            ts_is_pts: 0,
            packet_multi_size: 0,
            packet_time_delta: 0,
            packet_time_start: 0,
            packet_pos: 0,
            stream_index: -1,
            asf_st: -1,
            no_resync_search: false,
            export_xmp: false,
            uses_std_ecc: 0,
            packet_size: 0,
            metadata: None,
            index_entries: Vec::new(),
            chapters: Vec::new(),
            started: false,
        }
    }

    /// `asf_probe`: the ASF header GUID wins with the maximum score.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() >= 16 && data[..16] == guid::HEADER {
            100 // AVPROBE_SCORE_MAX
        } else {
            0
        }
    }

    /// Global metadata entries in dictionary order.
    #[must_use]
    pub fn metadata_pairs(&self) -> Vec<(String, String)> {
        self.metadata
            .as_ref()
            .map(|d| {
                d.entries()
                    .iter()
                    .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                    .collect()
            })
            .unwrap_or_default()
    }

    // ------------------------------------------------------------------
    // Header parsing
    // ------------------------------------------------------------------

    /// `get_value` (asfdec_f.c).
    fn get_value(r: &mut AsfReader, type_: i32) -> u64 {
        match type_ {
            data_type::BOOL => u64::from(r.rl16()),
            data_type::DWORD => u64::from(r.rl32()),
            data_type::QWORD => r.rl64(),
            data_type::WORD => u64::from(r.rl16()),
            _ => 0,
        }
    }

    /// `get_tag`: read one tag value and store it in `metadata`.
    fn get_tag(
        &self,
        r: &mut AsfReader,
        metadata: &mut Option<AVDictionary>,
        key: &str,
        type_: i32,
        len: i32,
    ) {
        let off = r.tell();

        if !self.export_xmp && key.starts_with("xmp") {
            r.seek(off + i64::from(len), 0).ok();
            return;
        }

        let value: String = match type_ {
            data_type::UNICODE => {
                let buflen = (2 * len + 1) as usize;
                r.get_str16le(len, buflen).0
            }
            -1 => {
                // ASCII
                let mut buf = vec![0u8; len.max(0) as usize];
                let ret = r.read(&mut buf);
                if ret < 0 {
                    r.seek(off + i64::from(len), 0).ok();
                    return;
                }
                let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                String::from_utf8_lossy(&buf[..n]).into_owned()
            }
            data_type::BYTE_ARRAY => {
                let _ = handle_byte_array(key);
                r.seek(off + i64::from(len), 0).ok();
                return;
            }
            data_type::BOOL | data_type::DWORD | data_type::QWORD | data_type::WORD => {
                Self::get_value(r, type_).to_string()
            }
            data_type::GUID | _ => {
                r.seek(off + i64::from(len), 0).ok();
                return;
            }
        };
        if !value.is_empty() {
            let _ = av_dict_set(metadata, Some(key), Some(&value), 0);
        }
        r.seek(off + i64::from(len), 0).ok();
    }

    /// `asf_read_file_properties`.
    fn read_file_properties(&mut self, r: &mut AsfReader) -> Result<(), i32> {
        self.hdr.guid = r.guid_or_zero();
        self.hdr.file_size = r.rl64();
        self.hdr.create_time = r.rl64();
        r.rl64(); // number of packets
        self.hdr.play_time = r.rl64();
        self.hdr.send_time = r.rl64();
        self.hdr.preroll = r.rl32();
        self.hdr.ignore = r.rl32();
        self.hdr.flags = r.rl32();
        self.hdr.min_pktsize = r.rl32();
        self.hdr.max_pktsize = r.rl32();
        if self.hdr.min_pktsize >= (1u32 << 29) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.hdr.max_bitrate = r.rl32();
        self.packet_size = self.hdr.max_pktsize as i32;

        // ff_dict_set_timestamp(&s->metadata, "creation_time", ...)
        let ts = filetime_to_avtime(self.hdr.create_time as i64);
        if let Some(s) = format_timestamp(ts) {
            let _ = av_dict_set(&mut self.metadata, Some("creation_time"), Some(&s), 0);
        }
        Ok(())
    }

    /// `asf_read_stream_properties`.
    fn read_stream_properties(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut AsfReader,
        size: i64,
    ) -> Result<(), i32> {
        let pos1 = r.tell();

        let st_index = {
            ctx.new_stream();
            ctx.streams.len() - 1
        };
        {
            let st = &mut ctx.streams[st_index];
            st.time_base = AVRational::new(1, 1000); // 32 bit pts in ms
            if self.hdr.flags & 0x01 == 0 {
                // if we aren't streaming...
                let fsize = r.size();
                if fsize <= 0
                    || self.hdr.file_size as i64 <= 0
                    || (fsize - self.hdr.file_size as i64).abs()
                        < fsize.min(self.hdr.file_size as i64) / 20
                {
                    st.duration = (self.hdr.play_time / (10_000_000 / 1000))
                        .wrapping_sub(self.hdr.preroll as u64)
                        as i64;
                }
            }
        }

        let g = r.guid_or_zero();
        let mut type_: i32;
        let mut test_for_ext_stream_audio = false;
        let mut is_dvr_ms_audio = false;
        if g == guid::AUDIO_STREAM {
            type_ = AVMEDIA_TYPE_AUDIO;
        } else if g == guid::VIDEO_STREAM {
            type_ = AVMEDIA_TYPE_VIDEO;
        } else if g == guid::JFIF_MEDIA {
            type_ = AVMEDIA_TYPE_VIDEO;
            ctx.streams[st_index].codecpar.codec_id = AV_CODEC_ID_MJPEG;
        } else if g == guid::COMMAND_STREAM {
            type_ = AVMEDIA_TYPE_DATA;
        } else if g == guid::EXT_STREAM_EMBED_STREAM_HEADER {
            test_for_ext_stream_audio = true;
            type_ = -1; // AVMEDIA_TYPE_UNKNOWN
        } else {
            return Err(-1);
        }
        let _ = r.guid_or_zero();
        r.skip(8); // total_size
        let type_specific_size = r.rl32() as i32;
        r.rl32();
        let id = r.rl16() & 0x7f; // stream id
        // mapping of asf ID to AV stream ID
        self.asfid2avid[id as usize] = st_index as i32;
        ctx.streams[st_index].id = i32::from(id);
        r.rl32();

        if test_for_ext_stream_audio {
            let g = r.guid_or_zero();
            if g == guid::EXT_STREAM_AUDIO_STREAM {
                type_ = AVMEDIA_TYPE_AUDIO;
                is_dvr_ms_audio = true;
                let _ = r.guid_or_zero();
                r.rl32();
                r.rl32();
                r.rl32();
                let _ = r.guid_or_zero();
                r.rl32();
            }
        }

        ctx.streams[st_index].codecpar.codec_type = type_;
        if type_ == AVMEDIA_TYPE_AUDIO {
            {
                let st = &mut ctx.streams[st_index];
                crate::riff::get_wav_header(r, &mut st.codecpar, type_specific_size, false)?;
            }
            if is_dvr_ms_audio {
                // codec_id and codec_tag are unreliable in dvr_ms files.
                ctx.streams[st_index].codecpar.codec_tag = 0;
            }
            let pos2 = r.tell();
            if size >= pos2 + 8 - pos1 + 24 {
                let span = r.r8();
                let psize = r.rl16();
                let chunk = r.rl16();
                r.rl16(); // ds_data_size
                r.r8(); // ds_silence_data
                let st = &mut self.streams[id as usize];
                st.ds_span = span;
                st.ds_packet_size = i32::from(psize);
                st.ds_chunk_size = i32::from(chunk);
            }
            {
                let st = &self.streams[id as usize];
                if st.ds_span > 1 {
                    if st.ds_chunk_size == 0
                        || (st.ds_packet_size / st.ds_chunk_size <= 1)
                        || st.ds_packet_size % st.ds_chunk_size != 0
                    {
                        self.streams[id as usize].ds_span = 0; // disable descrambling
                    }
                }
            }
        } else if type_ == AVMEDIA_TYPE_VIDEO && size - (r.tell() - pos1 + 24) >= 51 {
            r.rl32();
            r.rl32();
            r.r8();
            r.rl16(); // size
            let size_x = r.rl32(); // size
            ctx.streams[st_index].codecpar.width = r.rl32() as i32;
            ctx.streams[st_index].codecpar.height = r.rl32() as i32;
            // not available for asf
            r.rl16(); // panes
            ctx.streams[st_index].codecpar.bits_per_coded_sample = i32::from(r.rl16()); // depth
            let tag1 = r.rl32();
            r.skip(20);
            if size_x > 40 {
                if size < i64::from(size_x) - 40
                    || i64::from(size_x) - 40
                        > i64::from(i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE as i32)
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                // ffio_limit
                let mut extra_size = i64::from(size_x) - 40;
                if extra_size > 0 {
                    let remaining = r.size() - r.tell();
                    if remaining < extra_size {
                        extra_size = remaining;
                    }
                }
                if extra_size < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut extradata = vec![0u8; extra_size as usize];
                // Upstream ignores avio_read's return value here.
                let _ = r.read(&mut extradata);
                ctx.streams[st_index].codecpar.extradata = extradata;
            }

            // Extract palette from extradata if bpp <= 8
            {
                let par = &mut ctx.streams[st_index].codecpar;
                if !par.extradata.is_empty() && par.bits_per_coded_sample <= 8 {
                    let n = par.extradata.len().min(AVPALETTE_SIZE);
                    let palette = &mut self.streams[id as usize].palette;
                    let mut bytes = [0u8; AVPALETTE_SIZE];
                    bytes[..n].copy_from_slice(&par.extradata[..n]);
                    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
                        palette[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    }
                    self.streams[id as usize].palette_changed = true;
                }
            }

            {
                let par = &mut ctx.streams[st_index].codecpar;
                par.codec_tag = tag1;
                par.codec_id = bmp_codec_get_id(tag1);
            }
            if tag1 == crate::riff::mktag(b'D', b'V', b'R', b' ') {
                ctx.streams[st_index].codecpar.width = 0;
                ctx.streams[st_index].codecpar.height = 0;
                ctx.streams[st_index].codecpar.extradata.clear();
            }
            // H264 / MPEG4 / HEVC need_parsing: no parser layer here.
            let _ = (AV_CODEC_ID_H264, AV_CODEC_ID_MPEG4, AV_CODEC_ID_HEVC);
        }
        let pos2 = r.tell();
        r.skip(size - (pos2 - pos1 + 24));
        Ok(())
    }

    /// `asf_read_ext_stream_properties`.
    fn read_ext_stream_properties(&mut self, r: &mut AsfReader) -> Result<(), i32> {
        r.rl64(); // starttime
        r.rl64(); // endtime
        let leak_rate = r.rl32(); // leak-datarate
        r.rl32(); // bucket-datasize
        r.rl32(); // init-bucket-fullness
        r.rl32(); // alt-leak-datarate
        r.rl32(); // alt-bucket-datasize
        r.rl32(); // alt-init-bucket-fullness
        r.rl32(); // max-object-size
        r.rl32(); // flags
        let stream_num = r.rl16(); // stream-num
        let stream_languageid_index = r.rl16(); // stream-language-id-index
        if stream_num < 128 {
            self.streams[stream_num as usize].stream_language_index = stream_languageid_index;
        }
        r.rl64(); // avg frametime in 100ns units
        let stream_ct = r.rl16(); // stream-name-count
        let payload_ext_ct = r.rl16(); // payload-extension-system-count
        if stream_num < 128 {
            self.stream_bitrates[stream_num as usize] = leak_rate;
            self.streams[stream_num as usize].payload_ext_ct = 0;
        }
        for _ in 0..stream_ct {
            r.rl16();
            let ext_len = r.rl16();
            r.skip(i64::from(ext_len));
        }
        for i in 0..payload_ext_ct {
            let g = r.guid_or_zero();
            let size = r.rl16();
            let ext_len = r.rl32() as i32;
            if ext_len < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            r.skip(i64::from(ext_len));
            if stream_num < 128 && i < 8 {
                let p = &mut self.streams[stream_num as usize].payload[i as usize];
                p.type_ = g[0];
                p.size = size;
                self.streams[stream_num as usize].payload_ext_ct += 1;
            }
        }
        Ok(())
    }

    /// `asf_read_content_desc`.
    fn read_content_desc(&mut self, r: &mut AsfReader) {
        let len1 = r.rl16();
        let len2 = r.rl16();
        let len3 = r.rl16();
        let len4 = r.rl16();
        let len5 = r.rl16();
        let mut md = self.metadata.take();
        self.get_tag(r, &mut md, "title", 0, i32::from(len1));
        self.get_tag(r, &mut md, "author", 0, i32::from(len2));
        self.get_tag(r, &mut md, "copyright", 0, i32::from(len3));
        self.get_tag(r, &mut md, "comment", 0, i32::from(len4));
        self.metadata = md;
        r.skip(i64::from(len5));
    }

    /// `asf_read_ext_content_desc`.
    fn read_ext_content_desc(&mut self, r: &mut AsfReader) {
        let desc_count = r.rl16();
        for _ in 0..desc_count {
            let mut name_len = r.rl16();
            if name_len % 2 != 0 {
                // must be even, broken lavf versions wrote len-1
                name_len += 1;
            }
            let (name, ret) = r.get_str16le(i32::from(name_len), 1024);
            if ret < i32::from(name_len) {
                r.skip(i64::from(name_len) - i64::from(ret));
            }
            let mut value_type = r.rl16() as i32;
            let mut value_len = r.rl16() as i32;
            if value_type == 0 && value_len % 2 != 0 {
                value_len += 1;
            }
            // BOOL is 32 bit in the Extended Content Description object.
            if value_type == data_type::BOOL {
                value_type = data_type::DWORD;
            }
            if name == "AspectRatioX" {
                self.dar[0].num = Self::get_value(r, value_type) as i32;
            } else if name == "AspectRatioY" {
                self.dar[0].den = Self::get_value(r, value_type) as i32;
            } else {
                let mut md = self.metadata.take();
                self.get_tag(r, &mut md, &name, value_type, value_len);
                self.metadata = md;
            }
        }
    }

    /// `asf_read_language_list`.
    fn read_language_list(&mut self, r: &mut AsfReader) {
        let stream_count = r.rl16();
        for j in 0..stream_count {
            let lang_len = r.r8();
            let (lang, ret) = r.get_str16le(lang_len, 6);
            if ret < lang_len {
                r.skip(i64::from(lang_len - ret));
            }
            if j < 128 {
                let mut dst = [0u8; 6];
                strlcpy(&mut dst, lang.as_bytes());
                self.stream_languages[j as usize] = dst;
            }
        }
    }

    /// `asf_read_metadata` (shared by the Metadata and Metadata Library
    /// objects).
    fn read_metadata(&mut self, r: &mut AsfReader) -> Result<(), i32> {
        let n = r.rl16();
        for _ in 0..n {
            r.rl16(); // lang_list_index
            let stream_num = r.rl16();
            let name_len_utf16 = r.rl16();
            let value_type = r.rl16() as i32;
            let value_len = r.rl32();
            if value_len >= (i32::MAX as u32 - LEN as u32) / 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            let name_len_utf8 = (2 * name_len_utf16 + 1) as usize;
            let (name, ret) = r.get_str16le(i32::from(name_len_utf16), name_len_utf8);
            if ret < i32::from(name_len_utf16) {
                r.skip(i64::from(name_len_utf16) - i64::from(ret));
            }
            if name == "AspectRatioX" {
                let aspect_x = Self::get_value(r, value_type) as i32;
                if stream_num < 128 {
                    self.dar[stream_num as usize].num = aspect_x;
                }
            } else if name == "AspectRatioY" {
                let aspect_y = Self::get_value(r, value_type) as i32;
                if stream_num < 128 {
                    self.dar[stream_num as usize].den = aspect_y;
                }
            } else if stream_num > 0 && stream_num < 128 {
                let mut md = self.streams[stream_num as usize].metadata.take();
                self.get_tag(r, &mut md, &name, value_type, value_len as i32);
                self.streams[stream_num as usize].metadata = md;
            } else {
                let mut md = self.metadata.take();
                self.get_tag(r, &mut md, &name, value_type, value_len as i32);
                self.metadata = md;
            }
        }
        Ok(())
    }

    /// `asf_read_marker`.
    fn read_marker(&mut self, r: &mut AsfReader) -> Result<(), i32> {
        r.rl64(); // reserved 16 bytes
        r.rl64(); // ...
        let count = r.rl32();
        r.rl16(); // reserved 2 bytes
        let name_len = r.rl16(); // name length
        r.skip(i64::from(name_len));

        for i in 0..count {
            if r.feof() {
                return Err(AVERROR_INVALIDDATA);
            }
            r.rl64(); // offset, 8 bytes
            let mut pres_time = r.rl64() as i64; // presentation time
            pres_time = av_sat_sub64(pres_time, i64::from(self.hdr.preroll) * 10000);
            r.rl16(); // entry length
            r.rl32(); // send time
            r.rl32(); // flags
            let name_len = r.rl32() as i32; // name length
            if name_len < 0 || (name_len as u32) > i32::MAX as u32 / 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            let (name, ret) = r.get_str16le(name_len * 2, 1024);
            if ret < name_len {
                r.skip(i64::from(name_len - ret));
            }
            self.chapters.push(AsfChapter {
                id: i as i32,
                time_base: AVRational::new(1, 10_000_000),
                start: pres_time,
                title: name,
            });
        }
        Ok(())
    }

    /// `asf_read_header`.
    fn read_header_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut AsfReader,
    ) -> Result<(), i32> {
        let g = r.guid_or_zero();
        if g != guid::HEADER {
            return Err(AVERROR_INVALIDDATA);
        }
        r.rl64();
        r.rl32();
        r.r8();
        r.r8();
        self.asfid2avid = [-1; 128];
        for s in &mut self.streams {
            s.stream_language_index = 128; // invalid stream index means no language info
        }

        loop {
            let gpos = r.tell();
            let g = r.guid_or_zero();
            let gsize = r.rl64();
            if g == guid::DATA_HEADER {
                self.data_object_offset = r.tell() as u64;
                /* If not streaming, gsize is not unlimited (how?),
                 * and there is enough space in the file.. */
                if self.hdr.flags & 0x01 == 0 && gsize >= 100 {
                    self.data_object_size = gsize - 24;
                } else {
                    self.data_object_size = u64::MAX;
                }
                break;
            }
            if gsize < 24 {
                return Err(AVERROR_INVALIDDATA);
            }
            let ret: i32 = 0;
            if g == guid::FILE_HEADER {
                self.read_file_properties(r)?;
            } else if g == guid::STREAM_HEADER {
                self.read_stream_properties(ctx, r, gsize as i64)?;
            } else if g == guid::COMMENT_HEADER {
                self.read_content_desc(r);
            } else if g == LANGUAGE_GUID {
                self.read_language_list(r);
            } else if g == guid::EXTENDED_CONTENT_HEADER {
                self.read_ext_content_desc(r);
            } else if g == METADATA_HEADER || g == METADATA_LIBRARY_HEADER {
                // Upstream ignores the return value here.
                let _ = self.read_metadata(r);
            } else if g == guid::EXT_STREAM_HEADER {
                self.read_ext_stream_properties(r)?;
                // there could be an optional stream properties object to follow
                // if so the next iteration will pick it up
                continue;
            } else if g == HEAD1_GUID {
                r.guid_or_zero();
                r.skip(6);
                continue;
            } else if g == MARKER_HEADER {
                self.read_marker(r)?;
            } else if r.feof() {
                return Err(AVERROR_EOF);
            } else {
                // DRM / signature objects
                if g == guid::CONTENT_ENCRYPTION {
                    let len = r.rl32();
                    // Failsafe (not in C): never allocate more than the
                    // remaining input for the discarded secret data.
                    let remaining = (r.size() - r.tell()).max(0) as u32;
                    let to_read = len.min(remaining);
                    let mut secret = vec![0u8; to_read as usize];
                    if r.read(&mut secret) < 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if len > to_read {
                        r.skip(i64::from(len - to_read));
                    }
                    let mut len = r.rl32();
                    if len > u32::from(u16::MAX) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut md = self.metadata.take();
                    self.get_tag(r, &mut md, "ASF_Protection_Type", -1, len as i32);
                    len = r.rl32();
                    if len > u32::from(u16::MAX) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.get_tag(r, &mut md, "ASF_Key_ID", -1, len as i32);
                    len = r.rl32();
                    if len > u32::from(u16::MAX) {
                        self.metadata = md;
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.get_tag(r, &mut md, "ASF_License_URL", -1, len as i32);
                    self.metadata = md;
                } else if g == guid::EXT_CONTENT_ENCRYPTION {
                    let _ = av_dict_set(
                        &mut self.metadata,
                        Some("encryption"),
                        Some("ASF Extended Content Encryption"),
                        0,
                    );
                } else if g == guid::DIGITAL_SIGNATURE {
                    // "Digital signature detected!"
                }
            }
            if ret < 0 {
                return Err(ret);
            }
            let next = (gpos as u64).wrapping_add(gsize) as i64;
            r.seek(next, 0).ok();
        }
        r.guid_or_zero();
        r.rl64();
        r.r8();
        r.r8();
        if r.feof() {
            return Err(AVERROR_EOF);
        }
        self.data_offset = r.tell() as u64;
        self.packet_size_left = 0;

        for i in 0..128 {
            let stream_num = self.asfid2avid[i];
            if stream_num >= 0 {
                let st = &mut ctx.streams[stream_num as usize];
                // av_dict_copy(&st->metadata, asf->streams[i].metadata, 0)
                if let Some(src) = &self.streams[i].metadata {
                    let mut st_md: Option<AVDictionary> = dict_from_pairs(&st.metadata);
                    for e in src.entries() {
                        let _ = av_dict_set(&mut st_md, Some(&e.key), e.value.as_deref(), 0);
                    }
                    metadata_conv(&mut st_md, None, Some(ASF_METADATA_CONV));
                    st.metadata = pairs_from_dict(&st_md);
                } else {
                    let mut st_md: Option<AVDictionary> = dict_from_pairs(&st.metadata);
                    metadata_conv(&mut st_md, None, Some(ASF_METADATA_CONV));
                    st.metadata = pairs_from_dict(&st_md);
                }
                if st.codecpar.bit_rate == 0 {
                    st.codecpar.bit_rate = i64::from(self.stream_bitrates[i]);
                }
                if self.dar[i].num > 0 && self.dar[i].den > 0 {
                    let (ratio, _) = AVRational::reduce(
                        i64::from(self.dar[i].num),
                        i64::from(self.dar[i].den),
                        i64::from(i32::MAX),
                    );
                    st.sample_aspect_ratio = ratio;
                } else if self.dar[0].num > 0
                    && self.dar[0].den > 0
                    && st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO
                {
                    // Use ASF container value if the stream doesn't set AR.
                    let (ratio, _) = AVRational::reduce(
                        i64::from(self.dar[0].num),
                        i64::from(self.dar[0].den),
                        i64::from(i32::MAX),
                    );
                    st.sample_aspect_ratio = ratio;
                }

                // copy and convert language codes to the frontend
                if self.streams[i].stream_language_index < 128 {
                    let rfc1766_idx = self.streams[i].stream_language_index as usize;
                    let rfc1766 = c_str(&self.stream_languages[rfc1766_idx]);
                    if rfc1766.len() > 1 {
                        // ignore country code if any
                        let primary_tag = &rfc1766[..2];
                        if let Some(iso6392) =
                            convert_lang_to(primary_tag, codespace::ISO639_2_BIBL)
                        {
                            let mut st_md: Option<AVDictionary> = dict_from_pairs(&st.metadata);
                            let _ = av_dict_set(&mut st_md, Some("language"), Some(iso6392), 0);
                            st.metadata = pairs_from_dict(&st_md);
                        }
                    }
                }
            }
        }

        metadata_conv(&mut self.metadata, None, Some(ASF_METADATA_CONV));

        ctx.format_name = "asf".to_string();
        ctx.format_long_name = "ASF (Advanced / Active Streaming Format)".to_string();
        self.index_entries = vec![Vec::new(); ctx.streams.len()];
        Ok(())
    }

    // ------------------------------------------------------------------
    // Packet parsing
    // ------------------------------------------------------------------

    /// `asf_get_packet`.
    fn get_packet(&mut self, r: &mut AsfReader) -> Result<(), i32> {
        let mut rsize: i32 = 8;
        let mut padsize: u32 = 0;

        if self.uses_std_ecc > 0 {
            // if we do not know packet size, allow skipping up to 32 kB
            let mut off: i32 = if self.no_resync_search { 3 } else { 32768 };
            let mut c: i32 = -1;
            let mut d: i32 = -1;
            let mut e: i32 = -1;
            while off > 0 {
                off -= 1;
                c = d;
                d = e;
                e = r.r8();
                if c == 0x82 && d == 0 && e == 0 {
                    break;
                }
            }
            let _ = e;
            if c != 0x82 {
                if r.error() == rustmpeg_util::averror(11) {
                    return Err(rustmpeg_util::averror(11));
                }
            }
            if (c & 0x8f) == 0x82 {
                if d != 0 || e != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                c = r.r8();
                d = r.r8();
                rsize += 3;
            } else if !r.feof() {
                r.seek(-1, 1).ok(); // FIXME
            }
            self.packet_flags = c;
            self.packet_property = d;
        } else {
            let mut c = r.r8();
            let mut d: i32 = 0;
            let mut e: i32 = 0;
            if c & 0x80 != 0 {
                rsize += 1;
                if c & 0x60 == 0 {
                    d = r.r8();
                    e = r.r8();
                    r.seek(i64::from((c & 0xF) - 2), 1).ok();
                    rsize += c & 0xF;
                }
                // c != 0x82: "Invalid ECC byte" (avpriv_request_sample).
                if self.uses_std_ecc == 0 {
                    self.uses_std_ecc = if c == 0x82 && d == 0 && e == 0 { 1 } else { -1 };
                }
                c = r.r8();
            } else {
                self.uses_std_ecc = -1;
            }
            d = r.r8();
            self.packet_flags = c;
            self.packet_property = d;
        }

        // DO_2BITS(packet_flags >> 5, packet_length, s->packet_size)
        let packet_length: u32 = match (self.packet_flags as u32 >> 5) & 3 {
            3 => {
                let v = r.rl32();
                rsize += 4;
                v
            }
            2 => {
                let v = u32::from(r.rl16());
                rsize += 2;
                v
            }
            1 => {
                let v = u32::from(r.r8() as u8);
                rsize += 1;
                v
            }
            _ => self.packet_size as u32,
        };
        // DO_2BITS(packet_flags >> 1, padsize, 0); sequence ignored
        match (self.packet_flags as u32 >> 1) & 3 {
            3 => {
                r.rl32();
                rsize += 4;
            }
            2 => {
                r.rl16();
                rsize += 2;
            }
            1 => {
                r.r8();
                rsize += 1;
            }
            _ => {}
        }
        // DO_2BITS(packet_flags >> 3, padsize, 0); padding length
        match (self.packet_flags as u32 >> 3) & 3 {
            3 => {
                padsize = r.rl32();
                rsize += 4;
            }
            2 => {
                padsize = u32::from(r.rl16());
                rsize += 2;
            }
            1 => {
                padsize = u32::from(r.r8() as u8);
                rsize += 1;
            }
            _ => {}
        }

        // the following checks prevent overflows and infinite loops
        if packet_length == 0 || packet_length >= (1u32 << 29) {
            return Err(AVERROR_INVALIDDATA);
        }
        if padsize >= packet_length {
            return Err(AVERROR_INVALIDDATA);
        }

        self.packet_timestamp = r.rl32() as i32;
        r.rl16(); // duration
        // rsize has at least 11 bytes which have to be present

        if self.packet_flags & 0x01 != 0 {
            self.packet_segsizetype = r.r8();
            rsize += 1;
            self.packet_segments = self.packet_segsizetype & 0x3f;
        } else {
            self.packet_segments = 1;
            self.packet_segsizetype = 0x80;
        }
        if rsize > packet_length as i32 - padsize as i32 {
            self.packet_size_left = 0;
            return Err(AVERROR_INVALIDDATA);
        }
        self.packet_size_left = packet_length as i32 - padsize as i32 - rsize;
        if packet_length < self.hdr.min_pktsize {
            padsize += self.hdr.min_pktsize - packet_length;
        }
        self.packet_padsize = padsize as i32;
        Ok(())
    }

    /// `asf_read_frame_header`.
    fn read_frame_header(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut AsfReader,
    ) -> Result<(), i32> {
        let mut rsize: i32 = 1;
        let num = r.r8();
        self.packet_segments -= 1;
        self.packet_key_frame = num >> 7;
        self.stream_index = self.asfid2avid[(num & 0x7f) as usize];
        let asfst_idx = (num & 0x7f) as usize;

        // sequence should be ignored!
        match (self.packet_property as u32 >> 4) & 3 {
            3 => {
                self.packet_seq = r.rl32() as i32;
                rsize += 4;
            }
            2 => {
                self.packet_seq = i32::from(r.rl16());
                rsize += 2;
            }
            1 => {
                self.packet_seq = r.r8();
                rsize += 1;
            }
            _ => self.packet_seq = 0,
        }
        match (self.packet_property as u32 >> 2) & 3 {
            3 => {
                self.packet_frag_offset = r.rl32();
                rsize += 4;
            }
            2 => {
                self.packet_frag_offset = u32::from(r.rl16());
                rsize += 2;
            }
            1 => {
                self.packet_frag_offset = r.r8() as u32;
                rsize += 1;
            }
            _ => self.packet_frag_offset = 0,
        }
        match self.packet_property as u32 & 3 {
            3 => {
                self.packet_replic_size = r.rl32() as i32;
                rsize += 4;
            }
            2 => {
                self.packet_replic_size = i32::from(r.rl16());
                rsize += 2;
            }
            1 => {
                self.packet_replic_size = r.r8();
                rsize += 1;
            }
            _ => self.packet_replic_size = 0,
        }

        if rsize as i64 + i64::from(self.packet_replic_size) > i64::from(self.packet_size_left) {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.packet_replic_size >= 8 {
            let end = r.tell() + i64::from(self.packet_replic_size);
            let obj_size = r.rl32() as i32;
            self.streams[asfst_idx].packet_obj_size = obj_size;
            if obj_size >= (1 << 24) || obj_size < 0 {
                self.streams[asfst_idx].packet_obj_size = 0;
                return Err(AVERROR_INVALIDDATA);
            }
            // Failsafe (not in C): a media object larger than the input
            // cannot be valid; refuse to allocate it for corrupt files.
            if r.size() > 0 && i64::from(obj_size) > r.size() {
                self.streams[asfst_idx].packet_obj_size = 0;
                return Err(AVERROR_INVALIDDATA);
            }
            self.packet_frag_timestamp = i64::from(r.rl32()); // timestamp

            let ext_ct = self.streams[asfst_idx].payload_ext_ct;
            for i in 0..ext_ct {
                let p = self.streams[asfst_idx].payload[i as usize];
                let mut size = i32::from(p.size);
                if size == 0xFFFF {
                    size = i32::from(r.rl16());
                }
                let payend = r.tell() + i64::from(size);
                if payend > end {
                    break;
                }
                match p.type_ {
                    0x50 => {
                        // duration = avio_rl16(pb);
                    }
                    0x54 => {
                        let aspect = AVRational::new(r.r8(), r.r8());
                        if aspect.num > 0 && aspect.den > 0 && self.stream_index >= 0 {
                            if let Some(st) = ctx.streams.get_mut(self.stream_index as usize) {
                                st.sample_aspect_ratio = aspect;
                            }
                        }
                    }
                    0x2A => {
                        r.skip(8);
                        let ts0 = r.rl64();
                        let _ts1 = r.rl64();
                        if ts0 != u64::MAX {
                            self.packet_frag_timestamp = (ts0 / 10000) as i64;
                        } else {
                            self.packet_frag_timestamp = AV_NOPTS_VALUE;
                        }
                        self.ts_is_pts = 1;
                    }
                    _ => {
                        // 0x5B / 0xB7 / 0xCC / 0xC0 / 0xA0: unknown
                    }
                }
                r.seek(payend, 0).ok();
            }

            r.seek(end, 0).ok();
            rsize += self.packet_replic_size; // FIXME - check validity
        } else if self.packet_replic_size == 1 {
            // multipacket - frag_offset is beginning timestamp
            self.packet_time_start = i64::from(self.packet_frag_offset);
            self.packet_frag_offset = 0;
            self.packet_frag_timestamp = i64::from(self.packet_timestamp);
            self.packet_time_delta = r.r8();
            rsize += 1;
        } else if self.packet_replic_size != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.packet_flags & 0x01 != 0 {
            match (self.packet_segsizetype as u32 >> 6) & 3 {
                3 => {
                    self.packet_frag_size = r.rl32();
                    rsize += 4;
                }
                2 => {
                    self.packet_frag_size = u32::from(r.rl16());
                    rsize += 2;
                }
                1 => {
                    self.packet_frag_size = u32::from(r.r8() as u8);
                    rsize += 1;
                }
                _ => self.packet_frag_size = 0, // 0 is illegal
            }
            if rsize > self.packet_size_left {
                return Err(AVERROR_INVALIDDATA);
            } else if self.packet_frag_size > (self.packet_size_left - rsize) as u32 {
                if self.packet_frag_size
                    > (self.packet_size_left - rsize + self.packet_padsize) as u32
                {
                    return Err(AVERROR_INVALIDDATA);
                } else {
                    let diff = self.packet_frag_size as i32 - (self.packet_size_left - rsize);
                    self.packet_size_left += diff;
                    self.packet_padsize -= diff;
                }
            }
        } else {
            self.packet_frag_size = (self.packet_size_left - rsize) as u32;
        }
        if self.packet_replic_size == 1 {
            self.packet_multi_size = self.packet_frag_size as i32;
            if self.packet_multi_size > self.packet_size_left {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        self.packet_size_left -= rsize;
        Ok(())
    }

    /// `asf_parse_packet`.
    fn parse_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut AsfReader,
    ) -> Result<ParseOutcome, i32> {
        loop {
            if r.feof() {
                return Err(AVERROR_EOF);
            }
            if self.packet_size_left < FRAME_HEADER_SIZE
                || (self.packet_segments < 1 && self.packet_time_start == 0)
            {
                let ret = self.packet_size_left + self.packet_padsize;
                if ret < 0 {
                    // C asserts ret >= 0 in debug builds; a corrupt packet
                    // must never panic or seek backwards.
                    return Err(AVERROR_INVALIDDATA);
                }
                r.skip(i64::from(ret));
                self.packet_pos = r.tell();
                if self.data_object_size != u64::MAX
                    && (self.packet_pos as u64).wrapping_sub(self.data_object_offset)
                        >= self.data_object_size
                {
                    return Err(AVERROR_EOF);
                }
                return Ok(ParseOutcome::More);
            }
            if self.packet_time_start == 0 {
                if self.read_frame_header(ctx, r).is_err() {
                    self.packet_time_start = 0;
                    self.packet_segments = 0;
                    continue;
                }
                let si = self.stream_index;
                let discard = AVDISCARD_DEFAULT;
                let skip_to_key = if si >= 0 {
                    let sid = ctx.streams[si as usize].id as usize;
                    sid < 128 && self.streams[sid].skip_to_key
                } else {
                    false
                };
                if si < 0
                    || discard >= AVDISCARD_ALL
                    || (self.packet_key_frame == 0 && (discard >= AVDISCARD_NONKEY || skip_to_key))
                {
                    self.packet_time_start = 0;
                    /* unhandled packet (should not happen) */
                    r.skip(i64::from(self.packet_frag_size));
                    self.packet_size_left =
                        (self.packet_size_left as u32).wrapping_sub(self.packet_frag_size) as i32;
                    continue;
                }
                let sid = ctx.streams[si as usize].id as usize;
                self.asf_st = sid as i32;
                if self.packet_frag_offset == 0 {
                    if sid < 128 {
                        self.streams[sid].skip_to_key = false;
                    }
                }
            }
            let asf_st_idx = self.asf_st;
            if asf_st_idx < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let asf_st_idx = asf_st_idx as usize;

            if self.streams[asf_st_idx].frag_offset == 0 && self.packet_frag_offset != 0 {
                r.skip(i64::from(self.packet_frag_size));
                self.packet_size_left =
                    (self.packet_size_left as u32).wrapping_sub(self.packet_frag_size) as i32;
                continue;
            }

            if self.packet_replic_size == 1 {
                // frag_offset is here used as the beginning timestamp
                self.packet_frag_timestamp = self.packet_time_start;
                self.packet_time_start += i64::from(self.packet_time_delta);
                let b = r.r8();
                self.streams[asf_st_idx].packet_obj_size = b;
                self.packet_frag_size = b as u32;
                self.packet_size_left -= 1;
                self.packet_multi_size -= 1;
                if self.packet_multi_size < self.streams[asf_st_idx].packet_obj_size {
                    self.packet_time_start = 0;
                    r.skip(i64::from(self.packet_multi_size));
                    self.packet_size_left =
                        self.packet_size_left.wrapping_sub(self.packet_multi_size);
                    continue;
                }
                self.packet_multi_size -= self.streams[asf_st_idx].packet_obj_size;
            }

            if self.streams[asf_st_idx].pkt.size() != self.streams[asf_st_idx].packet_obj_size
                || (self.streams[asf_st_idx].frag_offset as u32).wrapping_add(self.packet_frag_size)
                    > self.streams[asf_st_idx].pkt.size() as u32
            {
                if self.streams[asf_st_idx].pkt.allocated {
                    self.streams[asf_st_idx].frag_offset = 0;
                    self.streams[asf_st_idx].pkt.unref();
                }
                /* new packet */
                let obj_size = self.streams[asf_st_idx].packet_obj_size.max(0) as usize;
                self.streams[asf_st_idx].pkt = StreamPacket {
                    data: vec![0u8; obj_size],
                    allocated: true,
                    ..StreamPacket::default()
                };
                self.streams[asf_st_idx].seq = self.packet_seq as u8;
                if self.packet_frag_timestamp != AV_NOPTS_VALUE {
                    let ts = self
                        .packet_frag_timestamp
                        .wrapping_sub(i64::from(self.hdr.preroll));
                    if self.ts_is_pts != 0 {
                        self.streams[asf_st_idx].pkt.pts = ts;
                    } else {
                        self.streams[asf_st_idx].pkt.dts = ts;
                    }
                }
                self.streams[asf_st_idx].pkt.stream_index = self.stream_index;
                self.streams[asf_st_idx].packet_pos = self.packet_pos;
                self.streams[asf_st_idx].pkt.pos = self.packet_pos;
                self.streams[asf_st_idx].pkt_clean = false;

                if self.streams[asf_st_idx].pkt.allocated
                    && self.streams[asf_st_idx].palette_changed
                {
                    let mut pal = Vec::with_capacity(AVPALETTE_SIZE);
                    for p in &self.streams[asf_st_idx].palette {
                        pal.extend_from_slice(&p.to_le_bytes());
                    }
                    self.streams[asf_st_idx]
                        .pkt
                        .side_data
                        .push((AV_PKT_DATA_PALETTE, pal));
                    self.streams[asf_st_idx].palette_changed = false;
                }
                // audio stream: all packets are keyframes
                if self.stream_index >= 0
                    && ctx.streams[self.stream_index as usize].codecpar.codec_type
                        == AVMEDIA_TYPE_AUDIO
                {
                    self.packet_key_frame = 1;
                }
                if self.packet_key_frame != 0 {
                    self.streams[asf_st_idx].pkt.flags |= rustmpeg_util::pkt_flag::KEY;
                }
            }

            /* read data */
            self.packet_size_left =
                (self.packet_size_left as u32).wrapping_sub(self.packet_frag_size) as i32;
            if self.packet_size_left < 0 {
                continue;
            }

            let pkt_size = self.streams[asf_st_idx].pkt.size();
            let frag_off = self.packet_frag_offset;
            if frag_off >= pkt_size as u32 || self.packet_frag_size > pkt_size as u32 - frag_off {
                continue;
            }

            if frag_off != self.streams[asf_st_idx].frag_offset as u32
                && !self.streams[asf_st_idx].pkt_clean
            {
                let start = self.streams[asf_st_idx].frag_offset.max(0) as usize;
                if start <= self.streams[asf_st_idx].pkt.data.len() {
                    self.streams[asf_st_idx].pkt.data[start..].fill(0);
                }
                self.streams[asf_st_idx].pkt_clean = true;
            }

            let read = {
                let off = frag_off as usize;
                let len = self.packet_frag_size as usize;
                let end = off
                    .saturating_add(len)
                    .min(self.streams[asf_st_idx].pkt.data.len());
                r.read(&mut self.streams[asf_st_idx].pkt.data[off..end])
            };
            if read != self.packet_frag_size as i32 {
                if read < 0 || frag_off as i32 + read == 0 {
                    return Err(if read < 0 { read } else { AVERROR_EOF });
                }
                if self.streams[asf_st_idx].ds_span > 1 {
                    // scrambling: fill the remainder
                    let start = frag_off as usize + read as usize;
                    let end = frag_off as usize + self.packet_frag_size as usize;
                    if start < self.streams[asf_st_idx].pkt.data.len() {
                        let end = end.min(self.streams[asf_st_idx].pkt.data.len());
                        self.streams[asf_st_idx].pkt.data[start..end].fill(0);
                    }
                } else {
                    // no scrambling, so we can return partial packets
                    self.streams[asf_st_idx].pkt.shrink(frag_off as i32 + read);
                }
            }
            // asfcrypt (DRM) is unsupported (see module docs).
            self.streams[asf_st_idx].frag_offset += read;
            /* test if whole packet is read */
            if self.streams[asf_st_idx].frag_offset == self.streams[asf_st_idx].pkt.size() {
                // workaround for macroshit radio DVR-MS files
                if self.stream_index >= 0
                    && ctx.streams[self.stream_index as usize].codecpar.codec_id
                        == AV_CODEC_ID_MPEG2VIDEO
                    && self.streams[asf_st_idx].pkt.size() > 100
                {
                    let all_zero = self.streams[asf_st_idx].pkt.data.iter().all(|&b| b == 0);
                    if all_zero {
                        self.streams[asf_st_idx].frag_offset = 0;
                        self.streams[asf_st_idx].pkt.unref();
                        continue;
                    }
                }

                /* return packet */
                if self.streams[asf_st_idx].ds_span > 1 {
                    let span = self.streams[asf_st_idx].ds_span;
                    let psize = self.streams[asf_st_idx].ds_packet_size;
                    let chunk = self.streams[asf_st_idx].ds_chunk_size;
                    if self.streams[asf_st_idx].pkt.size() != psize * span {
                        // C only logs; keep the packet as-is.
                    } else if chunk > 0 {
                        let src = self.streams[asf_st_idx].pkt.data.clone();
                        let mut newdata = vec![0u8; src.len() + AV_INPUT_BUFFER_PADDING_SIZE];
                        let mut offset = 0usize;
                        while offset < src.len() {
                            let off = offset / chunk as usize;
                            let row = off / span as usize;
                            let col = off % span as usize;
                            let idx = row + col * psize as usize / chunk as usize;
                            let n = (chunk as usize).min(src.len() - offset);
                            let sidx = idx * chunk as usize;
                            if sidx + n <= src.len() {
                                newdata[offset..offset + n].copy_from_slice(&src[sidx..sidx + n]);
                            }
                            offset += chunk as usize;
                        }
                        self.streams[asf_st_idx].pkt.data = newdata;
                    }
                }
                self.streams[asf_st_idx].frag_offset = 0;
                let sp = std::mem::take(&mut self.streams[asf_st_idx].pkt);
                let mut out = AVPacket::new(&sp.data);
                out.pts = sp.pts;
                out.dts = sp.dts;
                out.flags = sp.flags;
                out.stream_index = sp.stream_index;
                out.pos = sp.pos;
                out.side_data = sp.side_data;
                if (out.stream_index as usize) < ctx.streams.len() {
                    out.time_base = ctx.streams[out.stream_index as usize].time_base;
                }
                return Ok(ParseOutcome::Packet(out));
            }
        }
    }

    /// `asf_read_packet`.
    fn read_packet_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut AsfReader,
    ) -> Result<AVPacket, i32> {
        loop {
            match self.parse_packet(ctx, r) {
                Ok(ParseOutcome::Packet(pkt)) => return Ok(pkt),
                Ok(ParseOutcome::More) => {}
                Err(e) => return Err(e),
            }
            let before = r.tell();
            if let Err(e) = self.get_packet(r) {
                // C asserts in debug builds and keeps looping, letting
                // asf_parse_packet resynchronize; a failed read that made no
                // progress would spin forever, so it is reported instead.
                if r.feof() {
                    return Err(AVERROR_EOF);
                }
                if r.tell() == before {
                    return Err(e);
                }
            }
            self.packet_time_start = 0;
        }
    }

    /// `asf_reset_header`.
    pub fn reset_header(&mut self) {
        self.packet_size_left = 0;
        self.packet_flags = 0;
        self.packet_property = 0;
        self.packet_timestamp = 0;
        self.packet_segsizetype = 0;
        self.packet_segments = 0;
        self.packet_seq = 0;
        self.packet_replic_size = 0;
        self.packet_key_frame = 0;
        self.packet_padsize = 0;
        self.packet_frag_offset = 0;
        self.packet_frag_size = 0;
        self.packet_frag_timestamp = 0;
        self.packet_multi_size = 0;
        self.packet_time_delta = 0;
        self.packet_time_start = 0;
        for s in &mut self.streams {
            s.pkt.unref();
            s.packet_obj_size = 0;
            s.frag_offset = 0;
            s.seq = 0;
        }
        self.asf_st = -1;
    }

    /// `skip_to_key`.
    fn skip_to_key(&mut self, ctx: &AVFormatContext) {
        for i in 0..128 {
            let j = self.asfid2avid[i];
            if j < 0 {
                continue;
            }
            let Some(st) = ctx.streams.get(j as usize) else {
                continue;
            };
            if st.codecpar.codec_type != AVMEDIA_TYPE_VIDEO {
                continue;
            }
            self.streams[i].skip_to_key = true;
        }
    }

    /// `asf_read_pts`: read packets from `pos` until a keyframe of
    /// `stream_index` is found, recording index entries; returns its dts.
    pub fn read_pts(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut AsfReader,
        stream_index: i32,
        ppos: &mut i64,
    ) -> i64 {
        let mut pos = *ppos;
        let mut start_pos = [pos; 128];
        if self.packet_size > 0 {
            pos = (pos + i64::from(self.packet_size) - 1 - self.data_offset as i64)
                / i64::from(self.packet_size)
                * i64::from(self.packet_size)
                + self.data_offset as i64;
        }
        *ppos = pos;
        if r.seek(pos, 0).is_err() {
            return AV_NOPTS_VALUE;
        }
        // ff_read_frame_flush + asf_reset_header
        self.reset_header();
        loop {
            let pkt = match self.read_packet_impl(ctx, r) {
                Ok(p) => p,
                Err(_) => return AV_NOPTS_VALUE,
            };
            let pts = pkt.dts;
            if pkt.flags & rustmpeg_util::pkt_flag::KEY != 0 {
                let st_id = ctx.streams[pkt.stream_index as usize].id;
                pos = pkt.pos;
                let distance = (pos - start_pos[st_id as usize] + 1) as i32;
                add_index_entry(
                    &mut self.index_entries[pkt.stream_index as usize],
                    pos,
                    pts,
                    pkt.size() as i32,
                    distance,
                    AVINDEX_KEYFRAME,
                );
                start_pos[st_id as usize] = pos + 1;
                if pkt.stream_index == stream_index {
                    *ppos = pos;
                    return pts;
                }
            }
        }
    }

    /// `asf_build_simple_index`.
    fn build_simple_index(&mut self, r: &mut AsfReader, stream_index: usize) -> Result<(), i32> {
        let current_pos = r.tell();
        let ret = r.seek(
            self.data_object_offset.wrapping_add(self.data_object_size) as i64,
            0,
        );
        if ret.is_err() {
            return ret.map(|_| ());
        }

        let mut g = r.guid_or_zero();
        if r.feof() {
            r.seek(current_pos, 0).ok();
            return Ok(());
        }

        /* the data object can be followed by other top-level objects,
         * skip them until the simple index object is reached */
        while g != guid::SIMPLE_INDEX_HEADER {
            let gsize = r.rl64();
            if gsize < 24 || r.feof() {
                r.seek(current_pos, 0).ok();
                return Ok(());
            }
            r.skip((gsize - 24) as i64);
            g = r.guid_or_zero();
            if r.feof() {
                r.seek(current_pos, 0).ok();
                return Ok(());
            }
        }

        {
            let mut last_pos: i64 = -1;
            r.rl64(); // gsize
            let _ = r.guid_or_zero();
            if r.feof() {
                r.seek(current_pos, 0).ok();
                return Ok(());
            }
            let itime = r.rl64();
            let pct = r.rl32() as i32;
            let ict = r.rl32() as i32;
            let _ = pct;

            for i in 0..ict {
                let pktnum = r.rl32();
                let pktct = r.rl16();
                let pos = (self.data_offset as i64)
                    .wrapping_add(i64::from(self.packet_size).wrapping_mul(i64::from(pktnum)));
                let index_pts = rustmpeg_util::av_rescale(itime as i64, i64::from(i), 10000)
                    .saturating_sub(i64::from(self.hdr.preroll))
                    .max(0);
                if r.feof() {
                    r.seek(current_pos, 0).ok();
                    return Err(AVERROR_INVALIDDATA);
                }
                if pos != last_pos {
                    let _ = pktct;
                    add_index_entry(
                        &mut self.index_entries[stream_index],
                        pos,
                        index_pts,
                        self.packet_size,
                        0,
                        AVINDEX_KEYFRAME,
                    );
                    last_pos = pos;
                }
            }
            self.index_read = i32::from(ict > 1);
        }
        r.seek(current_pos, 0).ok();
        Ok(())
    }

    /// `asf_read_seek`. `ts` is in stream 0's time base (1/1000 ms), the
    /// workspace convention for `InputFormat::read_seek`.
    fn read_seek_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut AsfReader,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        if by_bytes {
            // avformat's seek_frame_byte: clamp to [data_offset, size - 1]
            // and seek there (the demuxer is then reset like ff_read_frame_flush).
            let pos_max = r.size() - 1;
            let lo = self.data_offset as i64;
            let pos = ts.clamp(lo, pos_max.max(lo));
            r.seek(pos, 0)?;
            self.reset_header();
            return Ok(());
        }
        if self.packet_size <= 0 {
            return Err(-1);
        }
        if ctx.streams.is_empty() || self.index_entries.is_empty() {
            return Err(AVERROR_EINVAL);
        }
        // avio_seek_time (protocol read_seek) is not available: ENOSYS.
        let _ = AVERROR_ENOSYS;

        // explicitly handle the case of seeking to 0
        if ts == 0 {
            self.reset_header();
            r.seek(self.data_offset as i64, 0)?;
            return Ok(());
        }

        // The workspace convention for `InputFormat::read_seek` has no
        // stream index or flags: stream 0 and AVSEEK_FLAG_BACKWARD (what the
        // ffmpeg CLI uses) are assumed.
        let stream_index = 0usize;
        if self.index_read == 0 {
            if let Err(e) = self.build_simple_index(r, stream_index) {
                let _ = e;
                self.index_read = -1;
            }
        }

        if self.index_read > 0 && !self.index_entries[stream_index].is_empty() {
            let index =
                index_search_timestamp(&self.index_entries[stream_index], ts, AVSEEK_FLAG_BACKWARD);
            if index >= 0 {
                let pos = self.index_entries[stream_index][index as usize].pos;
                r.seek(pos, 0)?;
                self.reset_header();
                self.skip_to_key(ctx);
                return Ok(());
            }
        }

        // no index or seeking by index failed: scan for the keyframe.
        if self
            .seek_frame_scan(ctx, r, stream_index as i32, ts)
            .is_err()
        {
            return Err(-1);
        }
        self.reset_header();
        self.skip_to_key(ctx);
        Ok(())
    }

    /// Simplified `ff_seek_frame_binary` fallback: scan from the data offset
    /// until the target stream's keyframe timestamp passes `target_ts`, then
    /// seek back to the best keyframe. (The upstream binary search relies on
    /// `read_timestamp` callbacks that are not part of the workspace demuxer
    /// API.)
    fn seek_frame_scan(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut AsfReader,
        stream_index: i32,
        target_ts: i64,
    ) -> Result<(), i32> {
        if !self.index_entries[stream_index as usize].is_empty() {
            let index = index_search_timestamp(
                &self.index_entries[stream_index as usize],
                target_ts,
                AVSEEK_FLAG_BACKWARD,
            );
            let index = index.max(0);
            let e = self.index_entries[stream_index as usize][index as usize];
            r.seek(e.pos, 0)?;
            return Ok(());
        }
        // Linear scan.
        let mut pos = self.data_offset as i64;
        r.seek(pos, 0)?;
        self.reset_header();
        let mut best_pos: Option<i64> = None;
        loop {
            let pkt = match self.read_packet_impl(ctx, r) {
                Ok(p) => p,
                Err(_) => break,
            };
            if pkt.stream_index == stream_index && pkt.flags & rustmpeg_util::pkt_flag::KEY != 0 {
                if pkt.dts > target_ts && best_pos.is_some() {
                    break;
                }
                best_pos = Some(pkt.pos);
                if pkt.dts >= target_ts {
                    break;
                }
            }
            pos = pkt.pos;
            let _ = pos;
        }
        match best_pos {
            Some(p) => {
                r.seek(p, 0)?;
                Ok(())
            }
            None => Err(-1),
        }
    }
}

/// `av_strlcpy` (libavutil/avstring.h).
pub fn strlcpy(dst: &mut [u8], src: &[u8]) -> usize {
    let size = dst.len();
    let len = src.iter().position(|&b| b == 0).unwrap_or(src.len());
    if size == 0 {
        return len;
    }
    let n = len.min(size - 1);
    dst[..n].copy_from_slice(&src[..n]);
    dst[n] = 0;
    len
}

/// C string view of a NUL-terminated byte array.
#[must_use]
pub fn c_str(b: &[u8]) -> String {
    let end = b.iter().position(|&x| x == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

/// `AVDictionary` from an `AVStream.metadata` vector.
#[must_use]
pub fn dict_from_pairs(pairs: &[(String, String)]) -> Option<AVDictionary> {
    let mut d: Option<AVDictionary> = None;
    for (k, v) in pairs {
        let _ = av_dict_set(&mut d, Some(k), Some(v), AV_DICT_MULTIKEY);
    }
    d
}

/// `AVStream.metadata` vector from an `AVDictionary`.
#[must_use]
pub fn pairs_from_dict(d: &Option<AVDictionary>) -> Vec<(String, String)> {
    d.as_ref()
        .map(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default()
}

/// `AVSEEK_FLAG_ANY`.
pub const AVSEEK_FLAG_ANY: i32 = 4;

/// `ff_add_index_entry` (libavformat/seek.c) without the `ff_wrap_timestamp`
/// wrapper (ASF timestamps are not in the relative range).
pub fn add_index_entry(
    entries: &mut Vec<IndexEntry>,
    pos: i64,
    timestamp: i64,
    size: i32,
    distance: i32,
    flags: i32,
) -> i32 {
    if timestamp == AV_NOPTS_VALUE {
        return AVERROR_EINVAL;
    }
    if size < 0 || size > 0x3FFF_FFFF {
        return AVERROR_EINVAL;
    }
    let mut distance = distance;
    let mut index = index_search_timestamp(entries, timestamp, AVSEEK_FLAG_ANY);
    if index < 0 {
        index = entries.len() as i32;
        entries.push(IndexEntry::default());
    } else {
        let ie = entries[index as usize];
        if ie.timestamp != timestamp {
            if ie.timestamp <= timestamp {
                return -1;
            }
            entries.insert(index as usize, IndexEntry::default());
        } else if ie.pos == pos && distance < ie.min_distance {
            // do not reduce the distance
            distance = ie.min_distance;
        }
    }
    let ie = &mut entries[index as usize];
    ie.pos = pos;
    ie.timestamp = timestamp;
    ie.min_distance = distance;
    ie.size = size;
    ie.flags = flags;
    index
}

/// `ff_index_search_timestamp` (libavformat/seek.c).
#[must_use]
pub fn index_search_timestamp(entries: &[IndexEntry], wanted_timestamp: i64, flags: i32) -> i32 {
    let nb_entries = entries.len() as i32;
    let mut a: i32 = -1;
    let mut b: i32 = nb_entries;
    if b != 0 && entries[(b - 1) as usize].timestamp < wanted_timestamp {
        a = b - 1;
    }
    while b - a > 1 {
        let mut m = (a + b) >> 1;
        while m < nb_entries
            && m < b
            && m < nb_entries - 1
            && entries[m as usize].flags & AVINDEX_DISCARD_FRAME != 0
        {
            m += 1;
            if m == b && m < nb_entries && entries[m as usize].timestamp >= wanted_timestamp {
                m = b - 1;
                break;
            }
        }
        if m >= nb_entries {
            break;
        }
        let timestamp = entries[m as usize].timestamp;
        if timestamp >= wanted_timestamp {
            b = m;
        }
        if timestamp <= wanted_timestamp {
            a = m;
        }
    }
    let mut m = if flags & AVSEEK_FLAG_BACKWARD != 0 {
        a
    } else {
        b
    };
    if flags & 4 == 0 {
        // !(flags & AVSEEK_FLAG_ANY)
        while m >= 0 && m < nb_entries && entries[m as usize].flags & AVINDEX_KEYFRAME == 0 {
            m += if flags & AVSEEK_FLAG_BACKWARD != 0 {
                -1
            } else {
                1
            };
        }
    }
    if m == nb_entries { -1 } else { m }
}

/// `ff_dict_set_timestamp` (libavformat/utils.c) - `gmtime_r` +
/// `%Y-%m-%dT%H:%M:%S.%06dZ`.
#[must_use]
pub fn format_timestamp(timestamp: i64) -> Option<String> {
    let microsecs = timestamp % 1_000_000;
    let seconds = timestamp / 1_000_000 - i64::from(microsecs < 0);
    let (y, mo, d, h, mi, se) = gmtime(seconds)?;
    Some(format!(
        "{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{se:02}.{:06}Z",
        microsecs + i64::from(microsecs < 0) * 1_000_000
    ))
}

/// `gmtime_r` for UTC seconds (proleptic Gregorian calendar).
#[must_use]
pub fn gmtime(seconds: i64) -> Option<(i64, u32, u32, u32, u32, u32)> {
    let days = seconds.div_euclid(86400);
    let rem = seconds.rem_euclid(86400);
    let (y, m, d) = civil_from_days(days);
    Some((
        y,
        m,
        d,
        (rem / 3600) as u32,
        ((rem % 3600) / 60) as u32,
        (rem % 60) as u32,
    ))
}

/// Howard Hinnant's `civil_from_days` (days since 1970-01-01).
#[must_use]
pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

/// Inverse of [`civil_from_days`].
#[must_use]
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let mp = if m > 2 { m - 3 } else { m + 9 } as i64; // [0, 11]
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

/// `av_parse_time` (libavutil/parseutils.c), the ISO-8601 subset used by
/// `creation_time` metadata.
pub fn parse_time(timestr: &str) -> Result<i64, i32> {
    let s = timestr.trim();
    let bytes = s.as_bytes();
    let mut p = 0usize;
    let mut dt = (0i64, 0u32, 0u32, 0u32, 0u32, 0u32);
    let mut have_date = false;
    // %Y-%m-%d or %Y%m%d
    if let Some((y, m, d, n)) = parse_date(&bytes[p..]) {
        dt.0 = y;
        dt.1 = m;
        dt.2 = d;
        p += n;
        have_date = true;
    }
    if !have_date {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let (y, m, d) = civil_from_days(now.div_euclid(86400));
        dt.0 = y;
        dt.1 = m;
        dt.2 = d;
    }
    if p < bytes.len() && (bytes[p] == b'T' || bytes[p] == b't') {
        p += 1;
    } else {
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
    }
    // %H:%M:%S or %H%M%S
    if let Some((h, mi, se, n)) = parse_clock(&bytes[p..]) {
        dt.3 = h;
        dt.4 = mi;
        dt.5 = se;
        p += n;
    } else {
        return Err(rustmpeg_util::averror(22));
    }
    let mut micro = 0i64;
    if p < bytes.len() && bytes[p] == b'.' {
        p += 1;
        let mut n = 100_000i64;
        while n >= 1 && p < bytes.len() && bytes[p].is_ascii_digit() {
            micro += n * i64::from(bytes[p] - b'0');
            n /= 10;
            p += 1;
        }
        while p < bytes.len() && bytes[p].is_ascii_digit() {
            p += 1;
        }
    }
    // timezone: Z/z or ±HH[:MM]
    let mut tz_offset = 0i64;
    if p < bytes.len() && (bytes[p] == b'Z' || bytes[p] == b'z') {
        p += 1;
    } else if p < bytes.len() && (bytes[p] == b'+' || bytes[p] == b'-') {
        let sign = if bytes[p] == b'-' { -1 } else { 1 };
        p += 1;
        let (mut hh, mut mm) = (0i64, 0i64);
        let mut got = 0;
        while p < bytes.len() && bytes[p].is_ascii_digit() && got < 2 {
            hh = hh * 10 + i64::from(bytes[p] - b'0');
            p += 1;
            got += 1;
        }
        if p < bytes.len() && bytes[p] == b':' {
            p += 1;
        }
        got = 0;
        while p < bytes.len() && bytes[p].is_ascii_digit() && got < 2 {
            mm = mm * 10 + i64::from(bytes[p] - b'0');
            p += 1;
            got += 1;
        }
        tz_offset = sign * (hh * 3600 + mm * 60);
    }
    let _ = p; // consumed the timezone suffix
    let days = days_from_civil(dt.0, dt.1, dt.2);
    let secs =
        days * 86400 + i64::from(dt.3) * 3600 + i64::from(dt.4) * 60 + i64::from(dt.5) - tz_offset;
    Ok(secs * 1_000_000 + micro)
}

fn parse_date(b: &[u8]) -> Option<(i64, u32, u32, usize)> {
    // %Y-%m-%d
    let mut p = 0usize;
    let digits = |p: &mut usize, n: usize| -> Option<i64> {
        let mut v = 0i64;
        let mut c = 0;
        while c < n && *p < b.len() && b[*p].is_ascii_digit() {
            v = v * 10 + i64::from(b[*p] - b'0');
            *p += 1;
            c += 1;
        }
        if c == 0 { None } else { Some(v) }
    };
    let y = digits(&mut p, 4)?;
    let sep = p < b.len() && (b[p] == b'-' || b[p] == b'/');
    if sep {
        p += 1;
    }
    let m = digits(&mut p, 2)?;
    if sep {
        if p < b.len() && (b[p] == b'-' || b[p] == b'/') {
            p += 1;
        }
    }
    let d = digits(&mut p, 2)?;
    if m == 0 || m > 12 || d == 0 || d > 31 {
        return None;
    }
    Some((y, m as u32, d as u32, p))
}

fn parse_clock(b: &[u8]) -> Option<(u32, u32, u32, usize)> {
    let mut p = 0usize;
    let digits = |p: &mut usize, n: usize| -> Option<u32> {
        let mut v = 0u32;
        let mut c = 0;
        while c < n && *p < b.len() && b[*p].is_ascii_digit() {
            v = v * 10 + u32::from(b[*p] - b'0');
            *p += 1;
            c += 1;
        }
        if c == 0 { None } else { Some(v) }
    };
    let h = digits(&mut p, 2)?;
    if p < b.len() && b[p] == b':' {
        p += 1;
    }
    let mi = digits(&mut p, 2)?;
    if p < b.len() && b[p] == b':' {
        p += 1;
    }
    let se = digits(&mut p, 2)?;
    Some((h, mi, se, p))
}

impl rustmpeg_format_core::context::InputFormat for AsfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "asf"
    }

    fn long_name(&self) -> &'static str {
        "ASF (Advanced / Active Streaming Format)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut r = AsfReader::new(io);
        let ret = self.read_header_impl(ctx, &mut r);
        if ret.is_ok() {
            self.started = true;
        }
        ret
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if !self.started {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut r = AsfReader::new(io);
        self.read_packet_impl(ctx, &mut r)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        let mut r = AsfReader::new(io);
        self.read_seek_impl(ctx, &mut r, ts, by_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_matches_header_guid() {
        let mut data = [0u8; 32];
        data[..16].copy_from_slice(&guid::HEADER);
        assert_eq!(AsfDemuxer::probe_bytes(&data), 100);
        data[0] ^= 0xff;
        assert_eq!(AsfDemuxer::probe_bytes(&data), 0);
        assert_eq!(AsfDemuxer::probe_bytes(b"short"), 0);
    }

    #[test]
    fn strlcpy_truncates() {
        let mut dst = [0u8; 6];
        let n = strlcpy(&mut dst, b"en-US");
        assert_eq!(n, 5);
        assert_eq!(&dst, b"en-US\0");
    }

    #[test]
    fn timestamp_format() {
        assert_eq!(
            format_timestamp(0).as_deref(),
            Some("1970-01-01T00:00:00.000000Z")
        );
        assert_eq!(
            format_timestamp(1_234_567_890_123).as_deref(),
            Some("1970-01-15T06:56:07.890123Z")
        );
    }

    #[test]
    fn parse_time_iso() {
        assert_eq!(parse_time("1970-01-01T00:00:00.000000Z"), Ok(0));
        assert_eq!(
            parse_time("2009-02-13T23:31:30.123000Z"),
            Ok(1_234_567_890_123_000)
        );
        assert_eq!(
            parse_time("2009-02-13 23:31:30Z"),
            Ok(1_234_567_890_000_000)
        );
        assert!(parse_time("not a time").is_err());
    }

    #[test]
    fn index_search_roundtrip() {
        let mut entries = Vec::new();
        for i in 0..10i64 {
            add_index_entry(&mut entries, i * 100, i * 1000, 10, 0, AVINDEX_KEYFRAME);
        }
        assert_eq!(index_search_timestamp(&entries, 0, 0), 0);
        assert_eq!(index_search_timestamp(&entries, 5500, 0), 6);
        assert_eq!(
            index_search_timestamp(&entries, 5500, AVSEEK_FLAG_BACKWARD),
            5
        );
        assert_eq!(index_search_timestamp(&entries, 999_999, 0), -1);
    }
}
