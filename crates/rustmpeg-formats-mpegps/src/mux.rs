//! MPEG-PS muxer — port of `libavformat/mpegenc.c` (release/9.1).
//!
//! Literal port of the MPEG-1/2 program stream muxer shared by the
//! `mpeg` (MPEG-1 system), `vcd`, `vob`, `svcd` and `dvd` output formats.
//! All five configurations are modelled ([`MpegPsMuxKind`]).
//!
//! Ported:
//! - `put_pack_header` / `put_system_header` / `get_system_header_size`
//!   (`PutBitContext` writes modelled by [`BitWriter`], a bit-exact
//!   MSB-first writer with `flush_put_bits` zero padding)
//! - `mpeg_mux_init`: stream-id assignment (MPEG audio `0xc0+`, AC-3
//!   `0x80+`, DTS `0x88+`, LPCM `0xa0+`, video `0xe0+`, H.264 `0xe2+`,
//!   subtitles `0x20+`), LPCM/PCM-DVD headers, CPB buffer sizes, bitrate
//!   bounds, `mux_rate` derivation, VCD padding bitrate, pack/system header
//!   frequencies
//! - `put_timestamp`, `get_vcd_padding_size`, `put_padding_packet`,
//!   `get_nb_frames`
//! - `flush_packet`: pack/system header emission, DVD NAV (PCI/DSI) packs,
//!   PES header construction (MPEG-1 and MPEG-2), timestamp stuffing,
//!   padding packets, VCD audio trailer, LPCM/AC-3 private-stream headers,
//!   FIFO payload drain
//! - `put_vcd_padding_sector`, `remove_decoded_packets`, `output_packet`
//!   (stream selection by relative buffer space, buffer-underflow recovery,
//!   SCR bumping), `mpeg_mux_write_packet`, `mpeg_mux_end`
//!
//! # Documented limits (vs. the C muxer)
//!
//! * `AVCodecParameters` in `rustmpeg-codec-core` carries no
//!   `coded_side_data`, so `AV_PKT_DATA_CPB_PROPERTIES` cannot be attached to
//!   a stream the way upstream does. Callers provide the same values through
//!   [`MpegPsMuxer::set_cpb_properties`] (buffer size and max bitrate); when
//!   unset the muxer follows upstream's "no CPB side data" paths exactly
//!   (230 KiB default video buffer, bitrate from `codecpar.bit_rate`).
//! * `AVFormatContext.packet_size`, `.max_delay` and `.avoid_negative_ts`
//!   have no fields in this core's format context; they are muxer state with
//!   [`MpegPsMuxer::set_packet_size`], [`MpegPsMuxer::set_max_delay`] and
//!   [`MpegPsMuxer::set_avoid_negative_ts`].
//! * `av_fifo_*` is modelled by `VecDeque<u8>` (the FIFO's only observable
//!   behaviour is byte order and length) and the `PacketDesc` linked list by
//!   a `VecDeque` with an index for `premux_packet`.
//! * `av_assert0()` aborts in C. The corresponding Rust checks are
//!   `debug_assert!`s followed by defensive clamps, so malformed input can
//!   never panic in release builds; valid input is byte-identical.
//! * `avio_write_marker` (flush points) has no byte-level effect and is a
//!   no-op, like the rest of this workspace's AVIO ports.
//! * Logging (`av_log`) is not reproduced.
//!
//! The interleaving queue (`av_interleaved_write_frame`) lives outside the
//! muxer upstream as well: packets are written in the order they are given.

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_PATCHWELCOME, AVPacket, av_rescale};

use crate::demux::{
    AC3_ID, AUDIO_ID, DTS_ID, H264_ID, LPCM_ID, PACK_START_CODE, PADDING_STREAM, PRIVATE_STREAM_1,
    PRIVATE_STREAM_2, SUB_ID, SYSTEM_HEADER_START_CODE, VIDEO_ID,
};
use crate::elementary::LPCM_FREQ_TAB;

/// `MAX_PAYLOAD_SIZE` (defined but unused upstream as well).
pub const MAX_PAYLOAD_SIZE: i32 = 4096;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// One queued packet (`PacketDesc`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct PacketDesc {
    pts: i64,
    dts: i64,
    size: i32,
    unwritten_size: i32,
}

/// Per-stream muxer state (`StreamInfo`).
struct StreamInfo {
    /// `AVFifo *fifo` (byte FIFO).
    fifo: VecDeque<u8>,
    id: u8,
    /// In bytes.
    max_buffer_size: i32,
    buffer_index: i32,
    /// Packet queue from `predecode_packet` to `last_packet`.
    packets: VecDeque<PacketDesc>,
    /// Index of `premux_packet` inside [`Self::packets`].
    premux_index: usize,
    packet_number: i32,
    lpcm_header: [u8; 3],
    lpcm_align: i32,
    bytes_to_iframe: i32,
    align_iframe: i32,
    vobu_start_pts: i64,
}

impl StreamInfo {
    fn new() -> Self {
        Self {
            fifo: VecDeque::new(),
            id: 0,
            max_buffer_size: 0,
            buffer_index: 0,
            packets: VecDeque::new(),
            premux_index: 0,
            packet_number: 0,
            lpcm_header: [0; 3],
            lpcm_align: 0,
            bytes_to_iframe: 0,
            align_iframe: 0,
            vobu_start_pts: 0,
        }
    }

    /// `stream->premux_packet` (None when the pointer is NULL).
    fn premux_packet(&self) -> Option<&PacketDesc> {
        self.packets.get(self.premux_index)
    }
}

/// `AVCPBProperties` fields read by `mpegenc.c`
/// (`libavcodec/defs.h`, `AV_PKT_DATA_CPB_PROPERTIES`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CpbProperties {
    pub max_bitrate: i32,
    pub buffer_size: i32,
}

/// Which of the five upstream muxers this instance is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MpegPsMuxKind {
    /// `ff_mpeg1system_muxer` (`-f mpeg`), MPEG-1 systems.
    #[default]
    Mpeg1System,
    /// `ff_mpeg1vcd_muxer` (`-f vcd`).
    Vcd,
    /// `ff_mpeg2vob_muxer` (`-f vob`), MPEG-2 program stream.
    Vob,
    /// `ff_mpeg2svcd_muxer` (`-f svcd`).
    Svcd,
    /// `ff_mpeg2dvd_muxer` (`-f dvd`), DVD-Video with NAV packs.
    Dvd,
}

/// MPEG-PS muxer (`MpegMuxContext` + `StreamInfo`s).
pub struct MpegPsMuxer {
    kind: MpegPsMuxKind,

    // ---- options / AVFormatContext fields modelled here ----
    /// `AVFormatContext.packet_size` (0 = default 2048).
    packet_size_opt: i32,
    /// `AVFormatContext.max_delay` in AV_TIME_BASE units (-1 = unset).
    max_delay: i64,
    /// `AVFormatContext.avoid_negative_ts != 0`.
    avoid_negative_ts: bool,
    /// The `muxrate` AVOption (bits/s, 0 = derive from bitrates).
    user_mux_rate: i32,
    /// The `preload` AVOption (microseconds).
    preload: i32,

    // ---- runtime state (MpegMuxContext) ----
    /// Required packet size.
    packet_size: i32,
    packet_number: i32,
    /// Frequency (in packets^-1) at which pack headers are sent.
    pack_header_freq: i32,
    system_header_freq: i32,
    system_header_size: i32,
    /// Bitrate in units of 50 bytes/s.
    mux_rate: i32,
    audio_bound: i32,
    video_bound: i32,
    is_mpeg2: bool,
    is_vcd: bool,
    is_svcd: bool,
    is_dvd: bool,
    /// Current system clock.
    last_scr: i64,
    vcd_padding_bitrate_num: i64,
    vcd_padding_bytes_written: i64,

    streams: Vec<StreamInfo>,
    /// `AV_PKT_DATA_CPB_PROPERTIES` per stream index (see module docs).
    cpb_properties: Vec<Option<CpbProperties>>,
}

impl Default for MpegPsMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MpegPsMuxer {
    /// The MPEG-1 systems muxer (`-f mpeg`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_kind(MpegPsMuxKind::Mpeg1System)
    }

    /// `-f vcd`.
    #[must_use]
    pub fn new_vcd() -> Self {
        Self::with_kind(MpegPsMuxKind::Vcd)
    }

    /// `-f vob`.
    #[must_use]
    pub fn new_vob() -> Self {
        Self::with_kind(MpegPsMuxKind::Vob)
    }

    /// `-f svcd`.
    #[must_use]
    pub fn new_svcd() -> Self {
        Self::with_kind(MpegPsMuxKind::Svcd)
    }

    /// `-f dvd`.
    #[must_use]
    pub fn new_dvd() -> Self {
        Self::with_kind(MpegPsMuxKind::Dvd)
    }

    #[must_use]
    pub fn with_kind(kind: MpegPsMuxKind) -> Self {
        Self {
            kind,
            packet_size_opt: 0,
            max_delay: -1,
            avoid_negative_ts: true,
            user_mux_rate: 0,
            preload: 500_000,
            packet_size: 0,
            packet_number: 0,
            pack_header_freq: 0,
            system_header_freq: 0,
            system_header_size: 0,
            mux_rate: 0,
            audio_bound: 0,
            video_bound: 0,
            is_mpeg2: false,
            is_vcd: false,
            is_svcd: false,
            is_dvd: false,
            last_scr: AV_NOPTS_VALUE,
            vcd_padding_bitrate_num: 0,
            vcd_padding_bytes_written: 0,
            streams: Vec::new(),
            cpb_properties: Vec::new(),
        }
    }

    // ----- option setters mirroring the C options / format context -----

    /// `AVFormatContext.packet_size` (`-packetsize`).
    pub fn set_packet_size(&mut self, size: i32) {
        self.packet_size_opt = size;
    }

    /// `AVFormatContext.max_delay` in AV_TIME_BASE units.
    pub fn set_max_delay(&mut self, delay: i64) {
        self.max_delay = delay;
    }

    /// `AVFormatContext.avoid_negative_ts != 0`.
    pub fn set_avoid_negative_ts(&mut self, enabled: bool) {
        self.avoid_negative_ts = enabled;
    }

    /// `muxrate` AVOption: mux rate as bits/s (0 = derive).
    pub fn set_mux_rate(&mut self, bits_per_sec: i32) {
        self.user_mux_rate = bits_per_sec;
    }

    /// `preload` AVOption: initial demux-decode delay in microseconds.
    pub fn set_preload(&mut self, microseconds: i32) {
        self.preload = microseconds;
    }

    /// Attach `AV_PKT_DATA_CPB_PROPERTIES` to a stream (upstream reads it
    /// from `AVCodecParameters.coded_side_data`; this core has none).
    pub fn set_cpb_properties(&mut self, stream_index: usize, props: Option<CpbProperties>) {
        if self.cpb_properties.len() <= stream_index {
            self.cpb_properties.resize(stream_index + 1, None);
        }
        self.cpb_properties[stream_index] = props;
    }

    #[must_use]
    pub fn kind(&self) -> MpegPsMuxKind {
        self.kind
    }

    /// `s->mux_rate` after `mpeg_mux_init` (50-byte units per second).
    #[must_use]
    pub fn mux_rate(&self) -> i32 {
        self.mux_rate
    }

    /// `s->last_scr`.
    #[must_use]
    pub fn last_scr(&self) -> i64 {
        self.last_scr
    }

    fn cpb_props(&self, stream_index: usize) -> Option<CpbProperties> {
        self.cpb_properties.get(stream_index).copied().flatten()
    }

    // ----- bit-exact header writers -----

    /// `put_pack_header`: returns the number of bytes written.
    fn put_pack_header(&self, out: &mut Vec<u8>, timestamp: i64) -> i32 {
        let mut pb = BitWriter::new();

        pb.put_bits32(PACK_START_CODE as u32);
        if self.is_mpeg2 {
            pb.put_bits(2, 0x1);
        } else {
            pb.put_bits(4, 0x2);
        }
        pb.put_bits(3, ((timestamp >> 30) & 0x07) as u64);
        pb.put_bits(1, 1);
        pb.put_bits(15, ((timestamp >> 15) & 0x7fff) as u64);
        pb.put_bits(1, 1);
        pb.put_bits(15, (timestamp & 0x7fff) as u64);
        pb.put_bits(1, 1);
        if self.is_mpeg2 {
            // clock extension
            pb.put_bits(9, 0);
        }
        pb.put_bits(1, 1);
        pb.put_bits(22, self.mux_rate as u32 as u64);
        pb.put_bits(1, 1);
        if self.is_mpeg2 {
            pb.put_bits(1, 1);
            pb.put_bits(5, 0x1f); // reserved
            pb.put_bits(3, 0); // stuffing length
        }
        pb.flush_put_bits();
        out.extend_from_slice(pb.output());
        pb.bytes_output()
    }

    /// `put_system_header`: returns the number of bytes written.
    fn put_system_header(
        &self,
        _ctx: &AVFormatContext,
        out: &mut Vec<u8>,
        _buf_size: i32,
        only_for_stream_id: i32,
    ) -> i32 {
        let start = out.len();
        let mut pb = BitWriter::new();

        pb.put_bits32(SYSTEM_HEADER_START_CODE as u32);
        pb.put_bits(16, 0);
        pb.put_bits(1, 1);

        // maximum bit rate of the multiplexed stream
        pb.put_bits(22, self.mux_rate as u32 as u64);
        pb.put_bits(1, 1); // marker
        if self.is_vcd && only_for_stream_id == VIDEO_ID {
            // This header applies only to the video stream
            // (see VCD standard p. IV-7)
            pb.put_bits(6, 0);
        } else {
            pb.put_bits(6, self.audio_bound as u32 as u64);
        }

        if self.is_vcd {
            // see VCD standard, p. IV-7
            pb.put_bits(1, 0);
            pb.put_bits(1, 1);
        } else {
            pb.put_bits(1, 0); // variable bitrate
            pb.put_bits(1, 0); // nonconstrained bitstream
        }

        if self.is_vcd || self.is_dvd {
            // see VCD standard p IV-7
            pb.put_bits(1, 1); // audio locked
            pb.put_bits(1, 1); // video locked
        } else {
            pb.put_bits(1, 0); // audio locked
            pb.put_bits(1, 0); // video locked
        }

        pb.put_bits(1, 1); // marker

        if self.is_vcd && (only_for_stream_id & 0xe0) == AUDIO_ID {
            // This header applies only to the audio stream
            // (see VCD standard p. IV-7)
            pb.put_bits(5, 0);
        } else {
            pb.put_bits(5, self.video_bound as u32 as u64);
        }

        if self.is_dvd {
            pb.put_bits(1, 0); // packet_rate_restriction_flag
            pb.put_bits(7, 0x7f); // reserved byte
        } else {
            pb.put_bits(8, 0xff); // reserved byte
        }

        // DVD-Video Stream_bound entries
        // id (0xB9) video, maximum P-STD for stream 0xE0.
        // id (0xB8) audio, maximum P-STD for any MPEG audio stream.
        // id (0xBD) private stream 1.
        // id (0xBF) private stream 2, NAV packs.
        if self.is_dvd {
            let mut p_std_max_video = 0;
            let mut p_std_max_mpeg_audio = 0;
            let mut p_std_max_mpeg_ps1 = 0;

            for stream in &self.streams {
                let id = stream.id;
                if id == 0xbd && stream.max_buffer_size > p_std_max_mpeg_ps1 {
                    p_std_max_mpeg_ps1 = stream.max_buffer_size;
                } else if (0xc0..=0xc7).contains(&id)
                    && stream.max_buffer_size > p_std_max_mpeg_audio
                {
                    p_std_max_mpeg_audio = stream.max_buffer_size;
                } else if id == 0xe0 && stream.max_buffer_size > p_std_max_video {
                    p_std_max_video = stream.max_buffer_size;
                }
            }

            // video
            pb.put_bits(8, 0xb9); // stream ID
            pb.put_bits(2, 3);
            pb.put_bits(1, 1);
            pb.put_bits(13, (p_std_max_video / 1024) as u32 as u64);

            // audio
            if p_std_max_mpeg_audio == 0 {
                p_std_max_mpeg_audio = 4096;
            }
            pb.put_bits(8, 0xb8); // stream ID
            pb.put_bits(2, 3);
            pb.put_bits(1, 0);
            pb.put_bits(13, (p_std_max_mpeg_audio / 128) as u32 as u64);

            // private stream 1
            pb.put_bits(8, 0xbd); // stream ID
            pb.put_bits(2, 3);
            pb.put_bits(1, 0);
            pb.put_bits(13, (p_std_max_mpeg_ps1 / 128) as u32 as u64);

            // private stream 2
            pb.put_bits(8, 0xbf); // stream ID
            pb.put_bits(2, 3);
            pb.put_bits(1, 1);
            pb.put_bits(13, 2);
        } else {
            // audio stream info
            let mut private_stream_coded = false;
            for stream in &self.streams {
                // For VCDs, only include the stream info for the stream
                // that the pack which contains this system belongs to.
                // (see VCD standard p. IV-7)
                if !self.is_vcd
                    || i32::from(stream.id) == only_for_stream_id
                    || only_for_stream_id == 0
                {
                    let mut id = stream.id;
                    if id < 0xc0 {
                        // special case for private streams (AC-3 uses that)
                        if private_stream_coded {
                            continue;
                        }
                        private_stream_coded = true;
                        id = 0xbd;
                    }
                    pb.put_bits(8, id as u64); // stream ID
                    pb.put_bits(2, 3);
                    if id < 0xe0 {
                        // audio
                        pb.put_bits(1, 0);
                        pb.put_bits(13, (stream.max_buffer_size / 128) as u32 as u64);
                    } else {
                        // video
                        pb.put_bits(1, 1);
                        pb.put_bits(13, (stream.max_buffer_size / 1024) as u32 as u64);
                    }
                }
            }
        }

        pb.flush_put_bits();
        let size = pb.bytes_output();
        out.extend_from_slice(pb.output());
        // patch packet size
        let payload = (size - 6) as u16;
        out[start + 4] = (payload >> 8) as u8;
        out[start + 5] = payload as u8;

        size
    }

    /// `get_system_header_size`.
    fn get_system_header_size(&self) -> i32 {
        if self.is_dvd {
            return 18; // DVD-Video system headers are 18 bytes fixed length.
        }

        let mut buf_index = 12;
        let mut private_stream_coded = false;
        for stream in &self.streams {
            if stream.id < 0xc0 {
                if private_stream_coded {
                    continue;
                }
                private_stream_coded = true;
            }
            buf_index += 3;
        }
        buf_index
    }

    /// `mpeg_mux_init`.
    fn mpeg_mux_init(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        self.packet_number = 0;
        self.is_vcd = self.kind == MpegPsMuxKind::Vcd;
        self.is_svcd = self.kind == MpegPsMuxKind::Svcd;
        self.is_mpeg2 = matches!(
            self.kind,
            MpegPsMuxKind::Vob | MpegPsMuxKind::Svcd | MpegPsMuxKind::Dvd
        );
        self.is_dvd = self.kind == MpegPsMuxKind::Dvd;

        if self.packet_size_opt != 0 {
            if self.packet_size_opt < 20 || self.packet_size_opt > (1 << 23) + 10 {
                return Err(AVERROR_EINVAL);
            }
            self.packet_size = self.packet_size_opt;
        } else {
            self.packet_size = 2048;
        }
        if self.max_delay < 0 {
            // Not set by the caller
            self.max_delay = i64::from(rustmpeg_format_core::context::AV_TIME_BASE) * 7 / 10;
        }

        self.vcd_padding_bytes_written = 0;
        self.vcd_padding_bitrate_num = 0;

        self.audio_bound = 0;
        self.video_bound = 0;

        let mut mpa_id = AUDIO_ID;
        let mut ac3_id = AC3_ID;
        let mut dts_id = DTS_ID;
        let mut mpv_id = VIDEO_ID;
        let mut h264_id = H264_ID;
        let mut mps_id = SUB_ID;
        let mut lpcm_id = LPCM_ID;

        self.streams.clear();
        for i in 0..ctx.streams.len() {
            let mut stream = StreamInfo::new();
            ctx.streams[i].time_base = rustmpeg_util::AVRational::new(1, 90000);

            let codecpar = ctx.streams[i].codecpar.clone();
            match codecpar.codec_type {
                rustmpeg_format_core::format::media_type::AUDIO => {
                    // Upstream warns for AC-3/DTS/PCM in MPEG-1 system
                    // streams; logging is not reproduced.
                    if codecpar.codec_id == AV_CODEC_ID_AC3 {
                        stream.id = ac3_id as u8;
                        ac3_id += 1;
                    } else if codecpar.codec_id == AV_CODEC_ID_DTS {
                        stream.id = dts_id as u8;
                        dts_id += 1;
                    } else if codecpar.codec_id == AV_CODEC_ID_PCM_S16BE {
                        stream.id = lpcm_id as u8;
                        lpcm_id += 1;
                        let mut j = 0usize;
                        while j < 4 {
                            if LPCM_FREQ_TAB[j] == codecpar.sample_rate {
                                break;
                            }
                            j += 1;
                        }
                        if j == 4 {
                            return Err(AVERROR_EINVAL);
                        }
                        if codecpar.ch_layout.nb_channels > 8 {
                            return Err(AVERROR_EINVAL);
                        }
                        stream.lpcm_header[0] = 0x0c;
                        stream.lpcm_header[1] =
                            ((codecpar.ch_layout.nb_channels - 1) as u8) | ((j as u8) << 4);
                        stream.lpcm_header[2] = 0x80;
                        stream.lpcm_align = codecpar.ch_layout.nb_channels * 2;
                    } else if codecpar.codec_id == AV_CODEC_ID_PCM_DVD {
                        let freq = match codecpar.sample_rate {
                            48000 => 0,
                            96000 => 1,
                            44100 => 2,
                            32000 => 3,
                            _ => return Err(AVERROR_EINVAL),
                        };

                        stream.lpcm_header[0] = 0x0c;
                        stream.lpcm_header[1] = ((freq << 4)
                            | (((codecpar.bits_per_coded_sample - 16) / 4) << 6)
                            | (codecpar.ch_layout.nb_channels - 1))
                            as u8;
                        stream.lpcm_header[2] = 0x80;
                        stream.id = lpcm_id as u8;
                        lpcm_id += 1;
                        stream.lpcm_align =
                            codecpar.ch_layout.nb_channels * codecpar.bits_per_coded_sample / 8;
                    } else if codecpar.codec_id == AV_CODEC_ID_MLP
                        || codecpar.codec_id == AV_CODEC_ID_TRUEHD
                    {
                        return Err(AVERROR_PATCHWELCOME);
                    } else if codecpar.codec_id != AV_CODEC_ID_MP1
                        && codecpar.codec_id != AV_CODEC_ID_MP2
                        && codecpar.codec_id != AV_CODEC_ID_MP3
                    {
                        return Err(AVERROR_EINVAL);
                    } else {
                        stream.id = mpa_id as u8;
                        mpa_id += 1;
                    }

                    // This value HAS to be used for VCD (see VCD standard,
                    // p. IV-7). Right now it is also used for everything else.
                    stream.max_buffer_size = 4 * 1024;
                    self.audio_bound += 1;
                }
                rustmpeg_format_core::format::media_type::VIDEO => {
                    if codecpar.codec_id == AV_CODEC_ID_H264 {
                        stream.id = h264_id as u8;
                        h264_id += 1;
                    } else {
                        stream.id = mpv_id as u8;
                        mpv_id += 1;
                    }

                    let props = self.cpb_props(i);
                    if let Some(props) = props.filter(|p| p.buffer_size != 0) {
                        stream.max_buffer_size = 6 * 1024 + props.buffer_size / 8;
                    } else {
                        // "VBV buffer size not set, using default size of
                        // 230KB" warning upstream.
                        stream.max_buffer_size = 230 * 1024;
                    }
                    if stream.max_buffer_size > 1024 * 8191 {
                        stream.max_buffer_size = 1024 * 8191;
                    }
                    self.video_bound += 1;
                }
                rustmpeg_format_core::format::media_type::SUBTITLE => {
                    stream.id = mps_id as u8;
                    mps_id += 1;
                    stream.max_buffer_size = 16 * 1024;
                }
                _ => return Err(AVERROR_EINVAL),
            }
            // stream->fifo = av_fifo_alloc2(16, 1, 0): VecDeque grows on
            // demand, matching av_fifo_grow2() call sites.
            self.streams.push(stream);
        }

        // The system header is emitted right after the pack header (at most
        // 14 bytes) into the fixed 128-byte buffer used by flush_packet().
        if self.get_system_header_size() > 128 - 14 {
            return Err(AVERROR_EINVAL);
        }

        let mut bitrate: i32 = 0;
        let mut audio_bitrate: i32 = 0;
        let mut video_bitrate: i32 = 0;
        for i in 0..ctx.streams.len() {
            let codecpar = &ctx.streams[i].codecpar;
            let stream_id = self.streams[i].id;

            let codec_rate: i32 = match self.cpb_props(i) {
                Some(props) => props.max_bitrate,
                None => codecpar.bit_rate as i32,
            };
            let codec_rate = if codec_rate == 0 {
                (1 << 21) * 8 * 50 / ctx.streams.len() as i32
            } else {
                codec_rate
            };

            bitrate = bitrate.wrapping_add(codec_rate);

            if (stream_id & 0xe0) as i32 == AUDIO_ID {
                audio_bitrate = audio_bitrate.wrapping_add(codec_rate);
            } else if codecpar.codec_type == rustmpeg_format_core::format::media_type::VIDEO {
                video_bitrate = video_bitrate.wrapping_add(codec_rate);
            }
        }

        if self.user_mux_rate != 0 {
            self.mux_rate = (self.user_mux_rate + (8 * 50) - 1) / (8 * 50);
        } else {
            // we increase slightly the bitrate to take into account the
            // headers. XXX: compute it exactly
            bitrate = bitrate.wrapping_add(bitrate / 20);
            bitrate = bitrate.wrapping_add(10000);
            self.mux_rate = (bitrate + (8 * 50) - 1) / (8 * 50);
            if self.mux_rate >= (1 << 22) {
                self.mux_rate = (1 << 22) - 1;
            }
        }

        if self.is_vcd {
            // The VCD standard mandates 75 packs/second; padding packets
            // make up for the difference between the nominal and actual
            // bitrate (see VCD standard p. IV-6).
            // 2279 data bytes per audio pack, 2294 per video pack.
            let mut overhead_rate: i64 = i64::from(audio_bitrate) * 2294 * (2324 - 2279);
            overhead_rate += i64::from(video_bitrate) * 2279 * (2324 - 2294);

            // Add padding so that the full bitrate is 2324*75 bytes/sec.
            self.vcd_padding_bitrate_num =
                (2324i64 * 75 * 8 - i64::from(bitrate)) * 2279 * 2294 - overhead_rate;
            // VCD_PADDING_BITRATE_DEN = 2279 * 2294
        }

        if self.is_vcd || self.is_mpeg2 {
            // every packet
            self.pack_header_freq = 1;
        } else {
            // every 2 seconds
            self.pack_header_freq = 2 * bitrate / self.packet_size / 8;
        }

        // the above seems to make pack_header_freq zero sometimes
        if self.pack_header_freq == 0 {
            self.pack_header_freq = 1;
        }

        if self.is_mpeg2 {
            // every 200 packets. Need to look at the spec.
            self.system_header_freq = self.pack_header_freq * 40;
        } else if self.is_vcd {
            // the standard mandates that there are only two system headers
            // in the whole file: one in the first packet of each stream.
            self.system_header_freq = 0x7fff_ffff;
        } else {
            self.system_header_freq = self.pack_header_freq * 5;
        }

        for stream in &mut self.streams {
            stream.packet_number = 0;
        }
        self.system_header_size = self.get_system_header_size();
        self.last_scr = AV_NOPTS_VALUE;
        Ok(())
    }

    /// `put_timestamp` (PES PTS/DTS field).
    fn put_timestamp(io: &mut dyn AvioWrite, id: u8, timestamp: i64) -> Result<(), i32> {
        write_w8(
            io,
            (id << 4) | ((((timestamp >> 30) & 0x07) as u8) << 1) | 1,
        )?;
        write_wb16(io, ((((timestamp >> 15) & 0x7fff) as u16) << 1) | 1)?;
        write_wb16(io, (((timestamp & 0x7fff) as u16) << 1) | 1)?;
        Ok(())
    }

    /// `get_vcd_padding_size`: padding bytes to insert into the stream.
    fn get_vcd_padding_size(&self, pts: i64) -> i32 {
        let mut pad_bytes = 0i32;

        if self.vcd_padding_bitrate_num > 0 && pts != AV_NOPTS_VALUE {
            // FIXME: this is wrong (upstream)
            let full_pad_bytes =
                av_rescale(self.vcd_padding_bitrate_num, pts, 90000 * 8 * (2279 * 2294));
            pad_bytes = (full_pad_bytes - self.vcd_padding_bytes_written) as i32;

            if pad_bytes < 0 {
                // might happen if we have already padded to a later
                // timestamp.
                pad_bytes = 0;
            }
        }

        pad_bytes
    }

    /// `get_nb_frames`.
    fn get_nb_frames(&self, stream_index: usize, mut len: i32) -> i32 {
        let stream = &self.streams[stream_index];
        let mut nb_frames = 0i32;
        let mut idx = stream.premux_index;

        while len > 0 {
            let Some(pkt_desc) = stream.packets.get(idx) else {
                // C would dereference NULL; the invariant len <= queued
                // bytes makes this unreachable for valid input.
                break;
            };
            if pkt_desc.size == pkt_desc.unwritten_size {
                nb_frames += 1;
            }
            len -= pkt_desc.unwritten_size;
            idx += 1;
        }

        nb_frames
    }

    /// `flush_packet`: write one pack for `stream_index`; returns the
    /// payload bytes consumed.
    #[allow(clippy::too_many_lines)]
    fn flush_packet(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut dyn AvioWrite,
        stream_index: usize,
        mut pts: i64,
        mut dts: i64,
        scr: i64,
        trailer_size: i32,
    ) -> Result<i32, i32> {
        let mut scr = scr;
        let id = self.streams[stream_index].id;
        let mut buffer: Vec<u8> = Vec::with_capacity(128);

        let mut zero_trail_bytes = 0i32;
        let mut pad_packet_bytes = 0i32;
        // "general" pack without data specific to one stream?
        let mut general_pack = false;

        if self.packet_number % self.pack_header_freq == 0 || self.last_scr != scr {
            // output pack and systems header if needed
            let size = self.put_pack_header(&mut buffer, scr);
            self.last_scr = scr;

            if self.is_vcd {
                // there is exactly one system header for each stream in a
                // VCD MPEG: one in the very first video packet and one in
                // the very first audio packet.
                if self.streams[stream_index].packet_number == 0 {
                    let size = self.put_system_header(ctx, &mut buffer, 128 - size, i32::from(id));
                    let _ = size;
                }
            } else if self.is_dvd {
                if self.streams[stream_index].align_iframe != 0 || self.packet_number == 0 {
                    let mut pes_bytes_to_fill = self.packet_size - size - 10;

                    if pts != AV_NOPTS_VALUE {
                        if dts != pts {
                            pes_bytes_to_fill -= 5 + 5;
                        } else {
                            pes_bytes_to_fill -= 5;
                        }
                    }

                    if self.streams[stream_index].bytes_to_iframe == 0 || self.packet_number == 0 {
                        let size = self.put_system_header(ctx, &mut buffer, 128, 0);
                        let _ = size;
                        io.avio_write(&buffer)?;
                        buffer.clear();

                        write_wb32(io, PRIVATE_STREAM_2 as u32)?;
                        write_wb16(io, 0x03d4)?; // length
                        write_w8(io, 0x00)?; // substream ID, 00=PCI
                        fill(io, 0x00, 979)?;

                        write_wb32(io, PRIVATE_STREAM_2 as u32)?;
                        write_wb16(io, 0x03fa)?; // length
                        write_w8(io, 0x01)?; // substream ID, 01=DSI
                        fill(io, 0x00, 1017)?;

                        self.packet_number += 1;
                        self.streams[stream_index].align_iframe = 0;
                        // FIXME: rounding and first few bytes of each packet
                        scr +=
                            i64::from(self.packet_size) * 90000 / (i64::from(self.mux_rate) * 50);
                        let size = self.put_pack_header(&mut buffer, scr);
                        let _ = size;
                        self.last_scr = scr;
                        // GOP Start
                    } else if self.streams[stream_index].bytes_to_iframe < pes_bytes_to_fill {
                        pad_packet_bytes =
                            pes_bytes_to_fill - self.streams[stream_index].bytes_to_iframe;
                    }
                }
            } else if self.packet_number % self.system_header_freq == 0 {
                let size = self.put_system_header(ctx, &mut buffer, 128, 0);
                let _ = size;
            }
        }
        io.avio_write(&buffer)?;

        let mut packet_size = self.packet_size - buffer.len() as i32;

        if self.is_vcd && (i32::from(id) & 0xe0) == AUDIO_ID {
            // The VCD standard demands that 20 zero bytes follow each
            // audio pack (see standard p. IV-8).
            zero_trail_bytes += 20;
        }

        if (self.is_vcd && self.streams[stream_index].packet_number == 0)
            || (self.is_svcd && self.packet_number == 0)
        {
            // for VCD the first pack of each stream contains only the pack
            // header, the system header and lots of padding (see VCD
            // standard p. IV-6). In the case of an audio pack, 20 zero
            // bytes are also added at the end.
            // For SVCD we fill the very first pack to increase compatibility
            // with some DVD players. Not mandated by the standard.
            if self.is_svcd {
                // the system header refers to both streams and no stream data
                general_pack = true;
            }
            pad_packet_bytes = packet_size - zero_trail_bytes;
        }

        packet_size -= pad_packet_bytes + zero_trail_bytes;

        let mut payload_size: i32;
        let mut stuffing_size: i32;

        if packet_size > 0 {
            // packet header size
            packet_size -= 6;

            // packet header
            let mut header_len = if self.is_mpeg2 {
                3 + if self.streams[stream_index].packet_number == 0 {
                    3
                } else {
                    0
                } + 1 // obligatory stuffing byte
            } else {
                0
            };
            if pts != AV_NOPTS_VALUE {
                if dts != pts {
                    header_len += 5 + 5;
                } else {
                    header_len += 5;
                }
            } else if !self.is_mpeg2 {
                header_len += 1;
            }

            payload_size = packet_size - header_len;
            let startcode;
            if id < 0xc0 {
                startcode = PRIVATE_STREAM_1;
                payload_size -= 1;
                if id >= 0x40 {
                    payload_size -= 3;
                    if id >= 0xa0 {
                        payload_size -= 3;
                    }
                }
            } else {
                startcode = 0x100 + i32::from(id);
            }

            let can_read = self.streams[stream_index].fifo.len() as i32;
            stuffing_size = payload_size.wrapping_sub(can_read);

            // first byte does not fit -> reset pts/dts + stuffing
            if payload_size <= trailer_size && pts != AV_NOPTS_VALUE {
                let mut timestamp_len = 0;
                if dts != pts {
                    timestamp_len += 5;
                }
                if pts != AV_NOPTS_VALUE {
                    timestamp_len += if self.is_mpeg2 { 5 } else { 4 };
                }
                pts = AV_NOPTS_VALUE;
                dts = AV_NOPTS_VALUE;
                header_len -= timestamp_len;
                if self.is_dvd && self.streams[stream_index].align_iframe != 0 {
                    pad_packet_bytes += timestamp_len;
                    packet_size -= timestamp_len;
                } else {
                    payload_size += timestamp_len;
                }
                stuffing_size += timestamp_len;
                if payload_size > trailer_size {
                    stuffing_size += payload_size - trailer_size;
                }
            }

            // can't use padding, so use stuffing
            if pad_packet_bytes > 0 && pad_packet_bytes <= 7 {
                packet_size += pad_packet_bytes;
                payload_size += pad_packet_bytes; // undo the previous adjustment
                if stuffing_size < 0 {
                    stuffing_size = pad_packet_bytes;
                } else {
                    stuffing_size += pad_packet_bytes;
                }
                pad_packet_bytes = 0;
            }

            if stuffing_size < 0 {
                stuffing_size = 0;
            }

            if startcode == PRIVATE_STREAM_1 && id >= 0xa0 {
                // C compares int with size_t: a negative payload becomes
                // huge and the branch is not taken.
                if payload_size >= 0 && payload_size < can_read {
                    stuffing_size += payload_size % self.streams[stream_index].lpcm_align;
                }
            }

            if stuffing_size > 16 {
                // <=16 for MPEG-1, <=32 for MPEG-2
                pad_packet_bytes += stuffing_size;
                packet_size -= stuffing_size;
                payload_size -= stuffing_size;
                stuffing_size = 0;
            }

            let nb_frames = self.get_nb_frames(stream_index, payload_size - stuffing_size);

            write_wb32(io, startcode as u32)?;

            write_wb16(io, packet_size as u16)?;

            if !self.is_mpeg2 {
                fill(io, 0xff, stuffing_size)?;
            }

            if self.is_mpeg2 {
                write_w8(io, 0x80)?; // mpeg2 id

                let mut pes_flags = 0u8;

                if pts != AV_NOPTS_VALUE {
                    pes_flags |= 0x80;
                    if dts != pts {
                        pes_flags |= 0x40;
                    }
                }

                // Both the MPEG-2 and the SVCD standards demand that the
                // P-STD_buffer_size field be included in the first packet of
                // every stream (MPEG-2 standard 2.7.7).
                if self.streams[stream_index].packet_number == 0 {
                    pes_flags |= 0x01;
                }

                write_w8(io, pes_flags)?; // flags
                write_w8(io, (header_len - 3 + stuffing_size) as u8)?;

                if pes_flags & 0x80 != 0 {
                    // write pts
                    Self::put_timestamp(io, if pes_flags & 0x40 != 0 { 0x03 } else { 0x02 }, pts)?;
                }
                if pes_flags & 0x40 != 0 {
                    // write dts
                    Self::put_timestamp(io, 0x01, dts)?;
                }

                if pes_flags & 0x01 != 0 {
                    // write pes extension
                    write_w8(io, 0x10)?; // flags

                    // P-STD buffer info
                    if (i32::from(id) & 0xe0) == AUDIO_ID {
                        write_wb16(
                            io,
                            0x4000 | (self.streams[stream_index].max_buffer_size / 128) as u16,
                        )?;
                    } else {
                        write_wb16(
                            io,
                            0x6000 | (self.streams[stream_index].max_buffer_size / 1024) as u16,
                        )?;
                    }
                }
            } else if pts != AV_NOPTS_VALUE {
                if dts != pts {
                    Self::put_timestamp(io, 0x03, pts)?;
                    Self::put_timestamp(io, 0x01, dts)?;
                } else {
                    Self::put_timestamp(io, 0x02, pts)?;
                }
            } else {
                write_w8(io, 0x0f)?;
            }

            if self.is_mpeg2 {
                // special stuffing byte that is always written
                // to prevent accidental generation of start codes.
                write_w8(io, 0xff)?;

                fill(io, 0xff, stuffing_size)?;
            }

            if startcode == PRIVATE_STREAM_1 {
                write_w8(io, id)?;
                if id >= 0xa0 {
                    // LPCM (XXX: check nb_frames)
                    write_w8(io, 7)?;
                    write_wb16(io, 4)?; // skip 3 header bytes
                    let h = self.streams[stream_index].lpcm_header;
                    write_w8(io, h[0])?;
                    write_w8(io, h[1])?;
                    write_w8(io, h[2])?;
                } else if id >= 0x40 {
                    // AC-3
                    write_w8(io, nb_frames as u8)?;
                    write_wb16(io, (trailer_size + 1) as u16)?;
                }
            }

            // output data
            let mut fifo_data = payload_size - stuffing_size;
            // av_assert0(fifo_data <= av_fifo_can_read(stream->fifo))
            debug_assert!(fifo_data <= can_read);
            if fifo_data < 0 {
                fifo_data = 0;
            }
            if fifo_data > can_read {
                fifo_data = can_read;
            }
            let mut chunk = Vec::with_capacity(fifo_data as usize);
            for _ in 0..fifo_data {
                chunk.push(self.streams[stream_index].fifo.pop_front().unwrap());
            }
            io.avio_write(&chunk)?;
            // C: int -= size_t (wrapping conversion).
            self.streams[stream_index].bytes_to_iframe = self.streams[stream_index]
                .bytes_to_iframe
                .wrapping_sub(fifo_data);
        } else {
            payload_size = 0;
            stuffing_size = 0;
        }

        if pad_packet_bytes > 0 {
            self.put_padding_packet_impl(io, pad_packet_bytes)?;
        }

        fill(io, 0x00, zero_trail_bytes)?;

        // avio_write_marker(ctx->pb, AV_NOPTS_VALUE, FLUSH_POINT): no bytes.

        self.packet_number += 1;

        // only increase the stream packet number if this pack actually
        // contains something specific to this stream (a dedicated header or
        // some data).
        if !general_pack {
            self.streams[stream_index].packet_number += 1;
        }

        Ok(payload_size - stuffing_size)
    }

    /// Wrapper so `flush_packet` can call the padding writer while `self`
    /// is borrowed.
    fn put_padding_packet_impl(
        &self,
        io: &mut dyn AvioWrite,
        packet_bytes: i32,
    ) -> Result<(), i32> {
        write_wb32(io, PADDING_STREAM as u32)?;
        write_wb16(io, (packet_bytes - 6) as u16)?;
        let mut packet_bytes = packet_bytes;
        if !self.is_mpeg2 {
            write_w8(io, 0x0f)?;
            packet_bytes -= 7;
        } else {
            packet_bytes -= 6;
        }
        fill(io, 0xff, packet_bytes)
    }

    /// `put_vcd_padding_sector`.
    fn put_vcd_padding_sector(&mut self, io: &mut dyn AvioWrite) -> Result<(), i32> {
        // The VCD standard only allows a 0-sector (see standard p. IV-4).
        fill(io, 0, self.packet_size)?;

        self.vcd_padding_bytes_written += i64::from(self.packet_size);

        // avio_write_marker(...FLUSH_POINT): no bytes.

        // increasing the packet number is correct: the SCR of the following
        // packs is computed from it and has to include the padding sector.
        self.packet_number += 1;
        Ok(())
    }

    /// `remove_decoded_packets`: always returns 0 upstream.
    fn remove_decoded_packets(&mut self, scr: i64) -> i32 {
        for stream in &mut self.streams {
            while let Some(pkt_desc) = stream.packets.front() {
                if scr <= pkt_desc.dts {
                    // FIXME: > vs >=
                    break;
                }
                if stream.buffer_index < pkt_desc.size || stream.premux_index == 0 {
                    // "buffer underflow" logged upstream; break.
                    break;
                }
                let pkt_desc = stream.packets.pop_front().unwrap();
                stream.buffer_index -= pkt_desc.size;
                stream.premux_index -= 1;
                let _ = &stream.packets;
            }
        }

        0
    }

    /// `output_packet`: write one pack if possible. 1 = wrote, 0 = nothing
    /// to do (or blocked), -1 = upstream error path.
    #[allow(clippy::too_many_lines)]
    fn output_packet(&mut self, ctx: &AVFormatContext, io: &mut dyn AvioWrite, flush: bool) -> i32 {
        let max_delay = av_rescale(
            self.max_delay,
            90000,
            rustmpeg_format_core::context::AV_TIME_BASE,
        );
        let mut ignore_constraints = false;
        let mut ignore_delay = false;
        let mut scr = self.last_scr;

        'retry: loop {
            let mut best_i: i32 = -1;
            let mut best_score: i32 = i32::MIN;
            let mut avail_space = 0i32;

            for i in 0..self.streams.len() {
                let stream = &self.streams[i];
                let avail_data = stream.fifo.len();
                let space = stream.max_buffer_size - stream.buffer_index;
                let mut rel_space =
                    ((1024i64 * i64::from(space)) / i64::from(stream.max_buffer_size)) as i32;
                let next_pkt = stream.premux_packet();

                // for subtitle, a single PES packet must be generated, so we
                // flush after every single subtitle packet
                if (self.packet_size as u64) > avail_data as u64
                    && !flush
                    && ctx.streams[i].codecpar.codec_type
                        != rustmpeg_format_core::format::media_type::SUBTITLE
                {
                    return 0;
                }
                if avail_data == 0 {
                    continue;
                }

                if space < self.packet_size && !ignore_constraints {
                    continue;
                }

                if let Some(next_pkt) = next_pkt {
                    if next_pkt.dts.wrapping_sub(scr) > max_delay && !ignore_delay {
                        continue;
                    }
                }
                if stream
                    .packets
                    .front()
                    .is_some_and(|p| p.size > stream.buffer_index)
                {
                    rel_space = rel_space.wrapping_add(1 << 28);
                }
                if rel_space > best_score {
                    best_score = rel_space;
                    best_i = i as i32;
                    avail_space = space;
                }
            }

            if best_i < 0 {
                let mut best_dts = i64::MAX;
                let mut has_premux = false;

                for stream in &self.streams {
                    if let Some(pkt_desc) = stream.packets.front() {
                        if pkt_desc.dts < best_dts {
                            best_dts = pkt_desc.dts;
                        }
                    }
                    has_premux |= stream.premux_packet().is_some();
                }

                if best_dts < i64::MAX {
                    if scr >= best_dts.wrapping_add(1) && !ignore_constraints {
                        ignore_constraints = true;
                    }
                    scr = best_dts.wrapping_add(1).max(scr);
                    self.remove_decoded_packets(scr);
                } else if has_premux && flush {
                    ignore_delay = true;
                    ignore_constraints = true;
                } else {
                    return 0;
                }

                continue 'retry;
            }

            debug_assert!(best_i >= 0);
            let best_i = best_i as usize;

            debug_assert!(!self.streams[best_i].fifo.is_empty());
            debug_assert!(avail_space >= self.packet_size || ignore_constraints);

            // Pick the timestamp packet exactly like C:
            //   timestamp_packet = premux_packet;
            //   if (premux->unwritten_size == premux->size) trailer = 0;
            //   else { trailer = premux->unwritten_size; timestamp = premux->next; }
            let (ts_pts, ts_dts, trailer_size) = {
                let stream = &self.streams[best_i];
                let first = stream.packets.get(stream.premux_index).unwrap();
                if first.unwritten_size == first.size {
                    (first.pts, first.dts, 0)
                } else {
                    match stream.packets.get(stream.premux_index + 1) {
                        Some(next) => (next.pts, next.dts, first.unwritten_size),
                        None => {
                            debug_assert_eq!(stream.fifo.len() as i32, first.unwritten_size);
                            (AV_NOPTS_VALUE, AV_NOPTS_VALUE, first.unwritten_size)
                        }
                    }
                }
            };

            let es_size =
                match self.flush_packet(ctx, io, best_i, ts_pts, ts_dts, scr, trailer_size) {
                    Ok(v) => v,
                    Err(_) => return -1,
                };

            if self.is_vcd {
                // Write one or more padding sectors, if necessary, to reach
                // the constant overall bitrate.
                let premux_pts = self.streams[best_i]
                    .premux_packet()
                    .map_or(AV_NOPTS_VALUE, |p| p.pts);
                loop {
                    let vcd_pad_bytes = self.get_vcd_padding_size(premux_pts);
                    if vcd_pad_bytes < self.packet_size {
                        break;
                    }
                    if self.put_vcd_padding_sector(io).is_err() {
                        return -1;
                    }
                    // FIXME: rounding and first few bytes of each packet
                    self.last_scr +=
                        i64::from(self.packet_size) * 90000 / (i64::from(self.mux_rate) * 50);
                }
            }

            {
                let stream = &mut self.streams[best_i];
                stream.buffer_index += es_size;
            }
            // FIXME: rounding and first few bytes of each packet
            self.last_scr += i64::from(self.packet_size) * 90000 / (i64::from(self.mux_rate) * 50);

            {
                let stream = &mut self.streams[best_i];
                let mut es_size = es_size;
                while stream
                    .packets
                    .get(stream.premux_index)
                    .is_some_and(|p| p.unwritten_size <= es_size)
                {
                    es_size -= stream.packets[stream.premux_index].unwritten_size;
                    stream.premux_index += 1;
                }
                if es_size != 0 {
                    debug_assert!(stream.premux_index < stream.packets.len());
                    if let Some(p) = stream.packets.get_mut(stream.premux_index) {
                        p.unwritten_size -= es_size;
                    }
                }
            }

            self.remove_decoded_packets(self.last_scr);

            return 1;
        }
    }

    /// `mpeg_mux_write_packet`.
    fn mpeg_mux_write_packet(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let stream_index = pkt.stream_index;
        if stream_index < 0 || stream_index as usize >= ctx.streams.len() {
            return Err(AVERROR_EINVAL);
        }
        let stream_index = stream_index as usize;
        let mut size = pkt.size() as i32;
        let mut buf = pkt.data();
        let is_iframe = ctx.streams[stream_index].codecpar.codec_type
            == rustmpeg_format_core::format::media_type::VIDEO
            && (pkt.flags & rustmpeg_util::pkt_flag::KEY) != 0;

        let mut preload = av_rescale(
            i64::from(self.preload),
            90000,
            rustmpeg_format_core::context::AV_TIME_BASE,
        ) as i32;

        let mut pts = pkt.pts;
        let mut dts = pkt.dts;

        if self.last_scr == AV_NOPTS_VALUE {
            if dts == AV_NOPTS_VALUE
                || (dts < i64::from(preload) && self.avoid_negative_ts)
                || self.is_dvd
            {
                if dts != AV_NOPTS_VALUE {
                    self.preload = self.preload.wrapping_add(av_rescale(
                        -dts,
                        rustmpeg_format_core::context::AV_TIME_BASE,
                        90000,
                    ) as i32);
                }
                self.last_scr = 0;
            } else {
                self.last_scr = dts.wrapping_sub(i64::from(preload));
                self.preload = 0;
            }
            preload = av_rescale(
                i64::from(self.preload),
                90000,
                rustmpeg_format_core::context::AV_TIME_BASE,
            ) as i32;
        }

        if dts != AV_NOPTS_VALUE {
            dts = dts.wrapping_add(i64::from(preload));
        }
        if pts != AV_NOPTS_VALUE {
            pts = pts.wrapping_add(i64::from(preload));
        }

        if ctx.streams[stream_index].codecpar.codec_id == AV_CODEC_ID_PCM_DVD {
            if size < 3 {
                return Err(AVERROR_EINVAL);
            }

            // Skip first 3 bytes of packet data, which comprise PCM header
            // and will be written fresh by this muxer.
            buf = &buf[3..];
            size -= 3;
        }

        let desc = PacketDesc {
            pts,
            dts,
            size,
            unwritten_size: size,
        };

        {
            let stream = &mut self.streams[stream_index];
            if stream.premux_index >= stream.packets.len() {
                stream.premux_index = stream.packets.len();
            }
            stream.packets.push_back(desc);
            stream.fifo.extend(buf.iter().copied());

            if self.is_dvd {
                // min VOBU length 0.4 seconds (mpucoder)
                if is_iframe
                    && (self.packet_number == 0
                        || (pts != AV_NOPTS_VALUE
                            && pts.wrapping_sub(stream.vobu_start_pts) >= 36000))
                {
                    stream.bytes_to_iframe = stream.fifo.len() as i32;
                    stream.align_iframe = 1;
                    stream.vobu_start_pts = pts;
                }
            }
        }

        loop {
            let ret = self.output_packet(ctx, io, false);
            if ret <= 0 {
                return if ret < 0 { Err(-1) } else { Ok(()) };
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AVIO helpers (avio_w8 / avio_wb16 / avio_wb32 / ffio_fill)
// ---------------------------------------------------------------------------

fn write_w8(io: &mut dyn AvioWrite, v: u8) -> Result<(), i32> {
    io.avio_write(&[v]).map(|_| ())
}

fn write_wb16(io: &mut dyn AvioWrite, v: u16) -> Result<(), i32> {
    io.avio_write(&v.to_be_bytes()).map(|_| ())
}

fn write_wb32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    io.avio_write(&v.to_be_bytes()).map(|_| ())
}

/// `ffio_fill`: write `len` bytes of `value`.
fn fill(io: &mut dyn AvioWrite, value: u8, len: i32) -> Result<(), i32> {
    if len <= 0 {
        return Ok(());
    }
    let chunk = [value; 4096];
    let mut left = len as usize;
    while left > 0 {
        let n = left.min(chunk.len());
        io.avio_write(&chunk[..n])?;
        left -= n;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// PutBitContext (BE) bit-level model
// ---------------------------------------------------------------------------

/// MSB-first bit writer equivalent to `libavcodec/put_bits.h`'s BE
/// `PutBitContext` + `flush_put_bits` zero padding. Bits are accumulated one
/// at a time; headers are tiny so the simple model is exact and fast enough.
#[derive(Debug, Default)]
struct BitWriter {
    bits: Vec<u8>,
    /// Flushed bytes (the C `put_bytes_output` window).
    bytes: Vec<u8>,
}

impl BitWriter {
    fn new() -> Self {
        Self::default()
    }

    /// `put_bits(s, n, value)`: write the low `n` bits of `value`, MSB first.
    fn put_bits(&mut self, n: i32, value: u64) {
        debug_assert!((0..=32).contains(&n));
        for i in (0..n).rev() {
            self.bits.push(((value >> i) & 1) as u8);
        }
    }

    /// `put_bits32`.
    fn put_bits32(&mut self, value: u32) {
        self.put_bits(32, u64::from(value));
    }

    /// `flush_put_bits`: zero-pad the partial byte and move complete bytes
    /// into the output window.
    fn flush_put_bits(&mut self) {
        while self.bits.len() % 8 != 0 {
            self.bits.push(0);
        }
        for chunk in self.bits.chunks(8) {
            let mut b = 0u8;
            for &bit in chunk {
                b = (b << 1) | bit;
            }
            self.bytes.push(b);
        }
        self.bits.clear();
    }

    /// `put_bytes_output` (valid after flush).
    fn bytes_output(&self) -> i32 {
        debug_assert!(self.bits.is_empty());
        self.bytes.len() as i32
    }

    /// The flushed bytes.
    fn output(&self) -> &[u8] {
        &self.bytes
    }
}

// ---------------------------------------------------------------------------
// OutputFormat
// ---------------------------------------------------------------------------

impl OutputFormat for MpegPsMuxer {
    fn name(&self) -> &'static str {
        match self.kind {
            MpegPsMuxKind::Mpeg1System => "mpeg",
            MpegPsMuxKind::Vcd => "vcd",
            MpegPsMuxKind::Vob => "vob",
            MpegPsMuxKind::Svcd => "svcd",
            MpegPsMuxKind::Dvd => "dvd",
        }
    }

    fn long_name(&self) -> &'static str {
        match self.kind {
            MpegPsMuxKind::Mpeg1System => "MPEG-1 Systems / MPEG program stream",
            MpegPsMuxKind::Vcd => "MPEG-1 Systems / MPEG program stream (VCD)",
            MpegPsMuxKind::Vob => "MPEG-2 PS (VOB)",
            MpegPsMuxKind::Svcd => "MPEG-2 PS (SVCD)",
            MpegPsMuxKind::Dvd => "MPEG-2 PS (DVD VOB)",
        }
    }

    /// `mpeg_mux_init`.
    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.mpeg_mux_init(ctx)
    }

    /// `mpeg_mux_write_packet`.
    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        self.mpeg_mux_write_packet(ctx, io, pkt)
    }

    /// `mpeg_mux_end`.
    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        loop {
            let ret = self.output_packet(ctx, io, true);
            if ret < 0 {
                return Err(-1);
            } else if ret == 0 {
                break;
            }
        }

        // End header according to MPEG-1 systems standard: not written.
        for stream in &self.streams {
            debug_assert!(stream.fifo.is_empty());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    #[test]
    fn bit_writer_matches_put_bits() {
        let mut pb = BitWriter::new();
        pb.put_bits(3, 0b101);
        pb.flush_put_bits();
        assert_eq!(pb.output(), &[0xA0]);

        let mut pb = BitWriter::new();
        pb.put_bits(8, 0xDE);
        pb.put_bits(8, 0xAD);
        pb.put_bits(4, 0xB);
        pb.flush_put_bits();
        assert_eq!(pb.output(), &[0xDE, 0xAD, 0xB0]);
        assert_eq!(pb.bytes_output(), 3);

        let mut pb = BitWriter::new();
        pb.put_bits32(0xDEAD_BEEF);
        pb.put_bits(8, 0x42);
        pb.flush_put_bits();
        assert_eq!(pb.output(), &[0xDE, 0xAD, 0xBE, 0xEF, 0x42]);
    }

    #[test]
    fn system_header_size_mpeg1() {
        let mut m = MpegPsMuxer::new();
        m.streams.push(StreamInfo {
            id: 0xe0,
            ..StreamInfo::new()
        });
        m.streams.push(StreamInfo {
            id: 0xc0,
            ..StreamInfo::new()
        });
        assert_eq!(m.get_system_header_size(), 12 + 3 + 3);

        // private streams are coded once as 0xbd
        m.streams.push(StreamInfo {
            id: 0x80,
            ..StreamInfo::new()
        });
        m.streams.push(StreamInfo {
            id: 0x88,
            ..StreamInfo::new()
        });
        assert_eq!(m.get_system_header_size(), 12 + 3 * 3);
    }

    #[test]
    fn pack_header_mpeg1_golden() {
        // The first pack of a `-f mpeg` file produced by ffmpeg 9.1 with
        // `-muxrate 1000000` (SCR 45000): MPEG-1 pack header.
        let mut m = MpegPsMuxer::new();
        m.mux_rate = 2500;
        let mut out = Vec::new();
        let n = m.put_pack_header(&mut out, 45000);
        assert_eq!(n, 12);
        assert_eq!(
            out,
            [
                0x00, 0x00, 0x01, 0xba, 0x21, 0x00, 0x03, 0x5f, 0x91, 0x80, 0x13, 0x89
            ]
        );
    }

    #[test]
    fn pack_header_mpeg2_golden() {
        // First pack of a `-f vob` reference produced by ffmpeg 9.1 with
        // `-muxrate 1000000 -preload 0` (SCR 45000): MPEG-2 pack header.
        let mut m = MpegPsMuxer::new_vob();
        m.mux_rate = 2500;
        m.is_mpeg2 = true;
        let mut out = Vec::new();
        let n = m.put_pack_header(&mut out, 45000);
        assert_eq!(n, 14);
        assert_eq!(
            out,
            [
                0x00, 0x00, 0x01, 0xba, 0x44, 0x00, 0x0d, 0x7e, 0x44, 0x01, 0x00, 0x27, 0x13, 0xf8
            ]
        );
    }

    #[test]
    fn timestamp_golden() {
        // PES PTS field for pts=54000 (prefix 0x02), as found in the oracle
        // MPEG-1 program stream.
        let mut io = MemoryIo::new_writable();
        MpegPsMuxer::put_timestamp(&mut io, 0x02, 54000).unwrap();
        assert_eq!(io.into_bytes(), [0x21, 0x00, 0x03, 0xa5, 0xe1]);

        // PES DTS field for dts=53018 (prefix 0x01).
        let mut io = MemoryIo::new_writable();
        MpegPsMuxer::put_timestamp(&mut io, 0x01, 53018).unwrap();
        assert_eq!(io.into_bytes(), [0x11, 0x00, 0x03, 0x9e, 0x35]);
    }
}
