//! PES packet assembly and stream-type mapping:
//! `mpegts_push_data`, `new_pes_packet`, `mpegts_set_stream_info`,
//! `mpegts_find_stream_type`, `read_sl_header` (mpegts.c, release/9.1).

use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::{pkt_flag, AVPacket, AVRational, AV_NOPTS_VALUE};

use super::*;

// ---------------------------------------------------------------------------
// Stream type tables (mpegts.c)
// ---------------------------------------------------------------------------

type StreamTypeTable = &'static [(u32, i32, i32)];

pub(super) const ISO_TYPES: StreamTypeTable = &[
    (STREAM_TYPE_VIDEO_MPEG1 as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO),
    (STREAM_TYPE_VIDEO_MPEG2 as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO),
    (STREAM_TYPE_AUDIO_MPEG1 as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3),
    (STREAM_TYPE_AUDIO_MPEG2 as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3),
    (STREAM_TYPE_AUDIO_AAC as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC),
    (STREAM_TYPE_VIDEO_MPEG4 as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG4),
    // CONFIG_LOAS_DEMUXER is enabled in the reference build, so the
    // STREAM_TYPE_AUDIO_AAC_LATM entry is compiled out upstream too.
    (STREAM_TYPE_VIDEO_H264 as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264),
    (STREAM_TYPE_AUDIO_MPEG4 as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC),
    (STREAM_TYPE_VIDEO_MVC as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264),
    (STREAM_TYPE_VIDEO_JPEG2000 as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEG2000),
    (STREAM_TYPE_VIDEO_HEVC as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC),
    (STREAM_TYPE_VIDEO_JPEGXS as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEGXS),
    (STREAM_TYPE_VIDEO_LCEVC as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_LCEVC),
    (STREAM_TYPE_VIDEO_VVC as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VVC),
    (STREAM_TYPE_VIDEO_CAVS as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_CAVS),
    (STREAM_TYPE_VIDEO_DIRAC as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DIRAC),
    (STREAM_TYPE_VIDEO_AVS2 as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AVS2),
    (STREAM_TYPE_VIDEO_AVS3 as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AVS3),
    (STREAM_TYPE_VIDEO_VC1 as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VC1),
    (0, 0, 0),
];

pub(super) const HDMV_TYPES: StreamTypeTable = &[
    (STREAM_TYPE_BLURAY_AUDIO_PCM_BLURAY as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY),
    (STREAM_TYPE_BLURAY_AUDIO_AC3 as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3),
    (STREAM_TYPE_BLURAY_AUDIO_DTS as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (STREAM_TYPE_BLURAY_AUDIO_TRUEHD as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_TRUEHD),
    (STREAM_TYPE_BLURAY_AUDIO_EAC3 as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
    (STREAM_TYPE_BLURAY_AUDIO_DTS_HD as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (STREAM_TYPE_BLURAY_AUDIO_DTS_HD_MASTER as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (STREAM_TYPE_BLURAY_AUDIO_EAC3_SECONDARY as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
    (STREAM_TYPE_BLURAY_AUDIO_DTS_EXPRESS_SECONDARY as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (STREAM_TYPE_BLURAY_SUBTITLE_PGS as u32, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_HDMV_PGS_SUBTITLE),
    (STREAM_TYPE_BLURAY_SUBTITLE_TEXT as u32, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_HDMV_TEXT_SUBTITLE),
    (0, 0, 0),
];

/// SCTE types.
pub(super) const SCTE_TYPES: StreamTypeTable = &[(
    STREAM_TYPE_SCTE_DATA_SCTE_35 as u32,
    AVMEDIA_TYPE_DATA,
    AV_CODEC_ID_SCTE_35,
)];

/// ATSC?
pub(super) const MISC_TYPES: StreamTypeTable = &[
    (STREAM_TYPE_ATSC_AUDIO_AC3 as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3),
    (STREAM_TYPE_ATSC_AUDIO_EAC3 as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
    (0x8a, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (0, 0, 0),
];

/// HLS Sample Encryption Types.
pub(super) const HLS_SAMPLE_ENC_TYPES: StreamTypeTable = &[
    (STREAM_TYPE_HLS_SE_VIDEO_H264 as u32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264),
    (STREAM_TYPE_HLS_SE_AUDIO_AAC as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC),
    (STREAM_TYPE_HLS_SE_AUDIO_AC3 as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3),
    (STREAM_TYPE_HLS_SE_AUDIO_EAC3 as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
    (0, 0, 0),
];

pub(super) const REGD_TYPES: StreamTypeTable = &[
    (DRAC_REG, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DIRAC),
    (AC3_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3),
    (AC4_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC4),
    (BSSD_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_S302M),
    (DTS1_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (DTS2_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (DTS3_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (EAC3_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
    (HEVC_REG, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC),
    (VVC_REG, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VVC),
    (KLVA_REG, AVMEDIA_TYPE_DATA, AV_CODEC_ID_SMPTE_KLV),
    (VANC_REG, AVMEDIA_TYPE_DATA, AV_CODEC_ID_SMPTE_2038),
    (ID3_REG, AVMEDIA_TYPE_DATA, AV_CODEC_ID_TIMED_ID3),
    (VC1_REG, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VC1),
    (OPUS_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_OPUS),
    (0, 0, 0),
];

pub(super) const METADATA_TYPES: StreamTypeTable = &[
    (KLVA_REG, AVMEDIA_TYPE_DATA, AV_CODEC_ID_SMPTE_KLV),
    (ID3_REG, AVMEDIA_TYPE_DATA, AV_CODEC_ID_TIMED_ID3),
    (0, 0, 0),
];

/// Descriptor present.
pub(super) const DESC_TYPES: StreamTypeTable = &[
    (AC3_DESCRIPTOR as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3),
    (ENHANCED_AC3_DESCRIPTOR as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
    (DTS_DESCRIPTOR as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (TELETEXT_DESCRIPTOR as u32, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_DVB_TELETEXT),
    (SUBTITLING_DESCRIPTOR as u32, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_DVB_SUBTITLE),
    (0, 0, 0),
];

/// `opus_default_extradata` (libavcodec/opus/opus.h).
pub(super) const OPUS_DEFAULT_EXTRADATA: [u8; 30] = [
    b'O', b'p', b'u', b's', b'H', b'e', b'a', b'd', 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0,
];

pub(super) const OPUS_COUPLED_STREAM_CNT: [u8; 9] = [1, 0, 1, 1, 2, 2, 2, 3, 3];
pub(super) const OPUS_STREAM_CNT: [u8; 9] = [1, 1, 1, 2, 2, 3, 4, 4, 5];
pub(super) const OPUS_CHANNEL_MAP: [[u8; 8]; 8] = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0],
    [0, 2, 1, 0, 0, 0, 0, 0],
    [0, 1, 2, 3, 0, 0, 0, 0],
    [0, 4, 1, 2, 3, 0, 0, 0],
    [0, 4, 1, 2, 3, 5, 0, 0],
    [0, 4, 1, 2, 3, 5, 6, 0],
    [0, 6, 1, 2, 3, 4, 5, 7],
];

impl MpegTsDemuxer {
    /// `mpegts_find_stream_type`.
    fn mpegts_find_stream_type(
        ctx: &mut AVFormatContext,
        states: &mut [StreamState],
        st: i32,
        stream_type: u32,
        types: StreamTypeTable,
    ) {
        let si = st as usize;
        for &(ttype, codec_type, codec_id) in types {
            if ttype == 0 {
                break;
            }
            if stream_type == ttype {
                if ctx.streams[si].codecpar.codec_type != codec_type
                    || ctx.streams[si].codecpar.codec_id != codec_id
                {
                    ctx.streams[si].codecpar.codec_type = codec_type;
                    ctx.streams[si].codecpar.codec_id = codec_id;
                    states[si].need_context_update = true;
                }
                states[si].request_probe = 0;
                return;
            }
        }
    }

    /// Convenience wrapper for [`Self::mpegts_find_stream_type`] that borrows
    /// the per-stream state table from `self`.
    pub(super) fn find_stream_type(
        &mut self,
        ctx: &mut AVFormatContext,
        st: i32,
        stream_type: u32,
        types: StreamTypeTable,
    ) {
        Self::mpegts_find_stream_type(ctx, &mut self.stream_states, st, stream_type, types);
    }

    /// `add_pes_stream`: create a PES filter for `pid`.
    pub(super) fn add_pes_stream(&mut self, pid: u16, pcr_pid: i32) -> bool {
        let mut pes = PesContext::new(i32::from(pid));
        pes.pcr_pid = pcr_pid;
        pes.pts = AV_NOPTS_VALUE;
        pes.dts = AV_NOPTS_VALUE;
        self.open_filter(pid, FilterKind::Pes(pes))
    }

    /// `mpegts_set_stream_info`.
    pub(super) fn mpegts_set_stream_info(
        &mut self,
        ctx: &mut AVFormatContext,
        st: i32,
        pes: &mut PesContext,
        stream_type: u32,
        prog_reg_desc: u32,
    ) -> i32 {
        let si = st as usize;
        let old_codec_type = ctx.streams[si].codecpar.codec_type;
        let old_codec_id = ctx.streams[si].codecpar.codec_id;
        let old_codec_tag = ctx.streams[si].codecpar.codec_tag;

        // avpriv_set_pts_info(st, 33, 1, 90000)
        ctx.streams[si].time_base = AVRational::new(1, 90000);
        self.state(st).pts_wrap_bits = 33;
        ctx.streams[si].codecpar.codec_type = AVMEDIA_TYPE_DATA;
        ctx.streams[si].codecpar.codec_id = AV_CODEC_ID_NONE;
        self.state(st).need_parsing = AVSTREAM_PARSE_FULL;
        pes.st = st;
        pes.stream_type = stream_type as i32;

        ctx.streams[si].codecpar.codec_tag = stream_type;

        self.find_stream_type(ctx, st, pes.stream_type as u32, ISO_TYPES);
        if pes.stream_type == i32::from(STREAM_TYPE_AUDIO_MPEG2)
            || pes.stream_type == i32::from(STREAM_TYPE_AUDIO_AAC)
        {
            self.state(st).request_probe = 50;
        }
        if pes.stream_type == i32::from(STREAM_TYPE_PRIVATE_DATA) {
            self.state(st).request_probe = AVPROBE_SCORE_STREAM_RETRY;
        }
        if (prog_reg_desc == HDMV_WORD || prog_reg_desc == HDPR_WORD)
            && ctx.streams[si].codecpar.codec_id == AV_CODEC_ID_NONE
        {
            self.find_stream_type(ctx, st, pes.stream_type as u32, HDMV_TYPES);
            if pes.stream_type == i32::from(STREAM_TYPE_BLURAY_AUDIO_TRUEHD) {
                // HDMV TrueHD streams also contain an AC3 coded version of
                // the audio track - add a second stream for this.
                let sub_idx = self.new_stream(ctx);
                let ssi = sub_idx as usize;
                ctx.streams[ssi].id = pes.pid;
                ctx.streams[ssi].time_base = AVRational::new(1, 90000);
                self.state(sub_idx).pts_wrap_bits = 33;
                ctx.streams[ssi].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                ctx.streams[ssi].codecpar.codec_id = AV_CODEC_ID_AC3;
                self.state(sub_idx).need_parsing = AVSTREAM_PARSE_FULL;
                pes.sub_st = sub_idx;
            }
        }
        if ctx.streams[si].codecpar.codec_id == AV_CODEC_ID_NONE {
            self.find_stream_type(ctx, st, pes.stream_type as u32, MISC_TYPES);
        }
        if ctx.streams[si].codecpar.codec_id == AV_CODEC_ID_NONE {
            self.find_stream_type(ctx, st, pes.stream_type as u32, HLS_SAMPLE_ENC_TYPES);
        }
        if ctx.streams[si].codecpar.codec_id == AV_CODEC_ID_NONE {
            ctx.streams[si].codecpar.codec_id = old_codec_id;
            ctx.streams[si].codecpar.codec_type = old_codec_type;
        }
        if (ctx.streams[si].codecpar.codec_id == AV_CODEC_ID_NONE
            || (self.state(st).request_probe > 0
                && self.state(st).request_probe < AVPROBE_SCORE_STREAM_RETRY / 5))
            && self.state(st).probe_packets > 0
            && stream_type == STREAM_TYPE_PRIVATE_DATA as u32
        {
            ctx.streams[si].codecpar.codec_type = AVMEDIA_TYPE_DATA;
            ctx.streams[si].codecpar.codec_id = AV_CODEC_ID_BIN_DATA;
            self.state(st).request_probe = AVPROBE_SCORE_STREAM_RETRY / 5;
        }

        if old_codec_type != ctx.streams[si].codecpar.codec_type
            || old_codec_id != ctx.streams[si].codecpar.codec_id
            || old_codec_tag != ctx.streams[si].codecpar.codec_tag
        {
            self.state(st).need_context_update = true;
        }
        0
    }

    /// `mpegts_push_data`. `pes` is owned by the caller (taken out of the PID
    /// filter so `self` stays usable, as the C pointer keeps the context
    /// reachable while `ts` changes).
    ///
    /// Returns a negative AVERROR on error, 0 otherwise.
    #[allow(unused_assignments)]
    pub(super) fn push_pes_data(
        &mut self,
        ctx: &mut AVFormatContext,
        pes: &mut PesContext,
        buf: &[u8],
        is_start: bool,
        pos: i64,
    ) -> i32 {
        if !self.in_read_packet {
            return 0;
        }

        if is_start {
            if pes.state == MpegTSState::Payload && pes.data_index > 0 {
                let ret = self.new_pes_packet(ctx, pes);
                if ret < 0 {
                    return ret;
                }
                self.stop_parse = 1;
            } else {
                pes.reset_packet_state();
            }
            pes.state = MpegTSState::Header;
            pes.ts_packet_pos = pos;
        }

        let mut p = 0usize;
        let mut buf_size = buf.len();

        while buf_size > 0 {
            match pes.state {
                MpegTSState::Header => {
                    let mut len = PES_START_SIZE - pes.data_index;
                    if len > buf_size {
                        len = buf_size;
                    }
                    pes.header[pes.data_index..pes.data_index + len]
                        .copy_from_slice(&buf[p..p + len]);
                    pes.data_index += len;
                    p += len;
                    buf_size -= len;
                    if pes.data_index == PES_START_SIZE {
                        // we got all the PES or section header
                        if pes.header[0] == 0x00 && pes.header[1] == 0x00 && pes.header[2] == 0x01
                        {
                            // it must be an MPEG-2 PES stream
                            pes.stream_id = pes.header[3];
                            let st_discard = if pes.st >= 0 {
                                self.stream_discard(pes.st)
                            } else {
                                AVDISCARD_DEFAULT
                            };
                            let sub_discard = if pes.sub_st >= 0 {
                                self.stream_discard(pes.sub_st)
                            } else {
                                AVDISCARD_ALL
                            };
                            if (pes.st >= 0
                                && st_discard == AVDISCARD_ALL
                                && (pes.sub_st < 0 || sub_discard == AVDISCARD_ALL))
                                || pes.stream_id == STREAM_ID_PADDING_STREAM
                            {
                                pes.state = MpegTSState::Skip;
                                continue;
                            }

                            // stream not present in PMT
                            if pes.st < 0 {
                                if self.skip_changes != 0 {
                                    pes.state = MpegTSState::Skip;
                                    continue;
                                }
                                if self.merge_pmt_versions != 0 {
                                    // wait for PMT to merge new stream
                                    pes.state = MpegTSState::Skip;
                                    continue;
                                }
                                let idx = self.new_stream(ctx);
                                ctx.streams[idx as usize].id = pes.pid;
                                self.mpegts_set_stream_info(ctx, idx, pes, 0, 0);
                            }

                            pes.pes_packet_length =
                                (i32::from(pes.header[4]) << 8) | i32::from(pes.header[5]);
                            // NOTE: zero length means the PES size is unbounded

                            if pes.stream_id != STREAM_ID_PROGRAM_STREAM_MAP
                                && pes.stream_id != STREAM_ID_PRIVATE_STREAM_2
                                && pes.stream_id != STREAM_ID_ECM_STREAM
                                && pes.stream_id != STREAM_ID_EMM_STREAM
                                && pes.stream_id != STREAM_ID_PROGRAM_STREAM_DIRECTORY
                                && pes.stream_id != STREAM_ID_DSMCC_STREAM
                                && pes.stream_id != STREAM_ID_TYPE_E_STREAM
                            {
                                pes.state = MpegTSState::PesHeader;
                                if pes.st >= 0
                                    && ctx.streams[pes.st as usize].codecpar.codec_id
                                        == AV_CODEC_ID_NONE
                                    && self.state(pes.st).request_probe == 0
                                {
                                    self.state(pes.st).request_probe = 1;
                                }
                            } else {
                                pes.pes_header_size = 6;
                                pes.state = MpegTSState::Payload;
                                pes.data_index = 0;
                            }
                        } else {
                            // otherwise, it should be a table: skip packet
                            pes.state = MpegTSState::Skip;
                            continue;
                        }
                    }
                }
                MpegTSState::PesHeader => {
                    let len = PES_HEADER_SIZE as i32 - pes.data_index as i32;
                    if len < 0 {
                        return AVERROR_INVALIDDATA;
                    }
                    let mut len = len as usize;
                    if len > buf_size {
                        len = buf_size;
                    }
                    pes.header[pes.data_index..pes.data_index + len]
                        .copy_from_slice(&buf[p..p + len]);
                    pes.data_index += len;
                    p += len;
                    buf_size -= len;
                    if pes.data_index == PES_HEADER_SIZE {
                        pes.pes_header_size = i32::from(pes.header[8]) + 9;
                        pes.state = MpegTSState::PesHeaderFill;
                    }
                }
                MpegTSState::PesHeaderFill => {
                    let len = pes.pes_header_size - pes.data_index as i32;
                    if len < 0 {
                        return AVERROR_INVALIDDATA;
                    }
                    let mut len = len as usize;
                    if len > buf_size {
                        len = buf_size;
                    }
                    pes.header[pes.data_index..pes.data_index + len]
                        .copy_from_slice(&buf[p..p + len]);
                    pes.data_index += len;
                    p += len;
                    buf_size -= len;
                    if pes.data_index as i32 == pes.pes_header_size {
                        let flags = pes.header[7];
                        let mut r = 9usize;
                        pes.pts = AV_NOPTS_VALUE;
                        pes.dts = AV_NOPTS_VALUE;
                        if (flags & 0xc0) == 0x80 {
                            pes.dts = parse_pes_pts(&pes.header[r..r + 5]);
                            pes.pts = pes.dts;
                            r += 5;
                        } else if (flags & 0xc0) == 0xc0 {
                            pes.pts = parse_pes_pts(&pes.header[r..r + 5]);
                            r += 5;
                            pes.dts = parse_pes_pts(&pes.header[r..r + 5]);
                            r += 5;
                        }
                        pes.extended_stream_id = -1;
                        if flags & 0x01 != 0 {
                            // PES extension
                            let pes_ext = pes.header[r];
                            r += 1;
                            // Skip PES private data, program packet sequence
                            // counter and P-STD buffer
                            let mut skip = usize::from((pes_ext >> 4) & 0xb);
                            skip += skip & 0x9;
                            r += skip;
                            if (pes_ext & 0x41) == 0x01
                                && r + 2 <= pes.pes_header_size as usize
                            {
                                // PES extension 2
                                if (pes.header[r] & 0x7f) > 0 && (pes.header[r + 1] & 0x80) == 0
                                {
                                    pes.extended_stream_id = i32::from(pes.header[r + 1]);
                                }
                            }
                        }

                        // we got the full header. We parse it and get the payload
                        pes.state = MpegTSState::Payload;
                        pes.data_index = 0;
                        if pes.stream_type == i32::from(STREAM_TYPE_ISO_IEC_14496_PES)
                            && buf_size > 0
                        {
                            let sl_header_bytes =
                                self.read_sl_header(ctx, pes, &buf[p..p + buf_size]);
                            pes.pes_header_size += sl_header_bytes;
                            p += sl_header_bytes as usize;
                            // C keeps an int; a negative remainder ends the loop.
                            buf_size = buf_size.saturating_sub(sl_header_bytes as usize);
                        }
                        if pes.stream_type == i32::from(STREAM_TYPE_METADATA)
                            && pes.stream_id == STREAM_ID_METADATA_STREAM
                            && ctx.streams[pes.st as usize].codecpar.codec_id
                                == AV_CODEC_ID_SMPTE_KLV
                            && buf_size >= 5
                        {
                            // skip metadata access unit header - see MISB ST 1402
                            pes.pes_header_size += 5;
                            p += 5;
                            buf_size -= 5;
                        }
                        if self.fix_teletext_pts {
                            let codec_id = ctx.streams[pes.st as usize].codecpar.codec_id;
                            if codec_id == AV_CODEC_ID_DVB_TELETEXT
                                || codec_id == AV_CODEC_ID_DVB_SUBTITLE
                            {
                                self.fix_teletext_pts_for(ctx, pes);
                            }
                        }
                    }
                }
                MpegTSState::Payload => {
                    let mut max_packet_size = self.max_packet_size;
                    if pes.pes_packet_length != 0
                        && pes.pes_packet_length + PES_START_SIZE as i32 > pes.pes_header_size
                    {
                        let pes_payload_size =
                            pes.pes_packet_length + PES_START_SIZE as i32 - pes.pes_header_size;
                        if pes_payload_size > self.max_packet_size {
                            pes.pes_packet_length = 0;
                        } else {
                            max_packet_size = pes_payload_size;
                        }
                    }

                    if pes.data_index > 0
                        && pes.data_index as i64 + buf_size as i64 > i64::from(max_packet_size)
                    {
                        let ret = self.new_pes_packet(ctx, pes);
                        if ret < 0 {
                            return ret;
                        }
                        pes.pes_packet_length = 0;
                        max_packet_size = self.max_packet_size;
                        self.stop_parse = 1;
                    } else if pes.data_index == 0 && buf_size as i64 > i64::from(max_packet_size) {
                        // pes packet size is < ts size packet and pes data is
                        // padded with STUFFING_BYTE
                        buf_size = max_packet_size as usize;
                    }

                    let end = pes.data_index + buf_size;
                    if pes.buffer.len() < end {
                        pes.buffer.resize(end, 0);
                    }
                    pes.buffer[pes.data_index..end].copy_from_slice(&buf[p..p + buf_size]);
                    pes.data_index += buf_size;
                    // emit complete packets with known packet size
                    if self.stop_parse == 0
                        && pes.pes_packet_length != 0
                        && pes.pes_header_size as i64 + pes.data_index as i64
                            == i64::from(pes.pes_packet_length) + PES_START_SIZE as i64
                    {
                        self.stop_parse = 1;
                        let ret = self.new_pes_packet(ctx, pes);
                        pes.state = MpegTSState::Skip;
                        if ret < 0 {
                            return ret;
                        }
                    }
                    buf_size = 0;
                }
                MpegTSState::Skip => {
                    buf_size = 0;
                }
            }
        }

        0
    }

    /// `fix_teletext_pts` block of `mpegts_push_data`.
    pub(super) fn fix_teletext_pts_for(&mut self, ctx: &mut AVFormatContext, pes: &mut PesContext) {
        let st = pes.st;
        let codec_id = ctx.streams[st as usize].codecpar.codec_id;
        let mut pcr_found = false;

        // av_find_program_from_stream(pes->stream, NULL, pes->st->index)
        let mut prog_iter: Vec<usize> = self
            .av_programs
            .iter()
            .enumerate()
            .filter(|(_, pr)| pr.stream_indexes.contains(&st))
            .map(|(i, _)| i)
            .collect();
        prog_iter.sort_unstable();
        for pi in prog_iter {
            let pcr_pid = self.av_programs[pi].pcr_pid;
            if !(pcr_pid != -1 && self.av_programs[pi].discard != AVDISCARD_ALL) {
                continue;
            }
            let f = self.pids.get(pcr_pid as usize).and_then(Option::as_ref);
            if let Some(f) = f {
                let mut st_wrap: Option<(i64, i32)> = None;
                if matches!(f.kind, FilterKind::Pes(_)) {
                    if let FilterKind::Pes(pcrpes) = &f.kind {
                        if pcrpes.st >= 0 {
                            st_wrap = Some((
                                self.stream_states[pcrpes.st as usize].pts_wrap_reference,
                                self.stream_states[pcrpes.st as usize].pts_wrap_behavior,
                            ));
                        }
                    }
                } else if matches!(f.kind, FilterKind::Pcr) {
                    for &idx in &self.av_programs[pi].stream_indexes {
                        if (idx as usize) < ctx.streams.len()
                            && ctx.streams[idx as usize].codecpar.codec_type == AVMEDIA_TYPE_VIDEO
                        {
                            st_wrap = Some((
                                self.stream_states[idx as usize].pts_wrap_reference,
                                self.stream_states[idx as usize].pts_wrap_behavior,
                            ));
                        }
                    }
                }
                if f.last_pcr != -1 && f.discard == 0 {
                    // teletext packets do not always have correct timestamps
                    let pcr = f.last_pcr / SYSTEM_CLOCK_FREQUENCY_DIVISOR;
                    pcr_found = true;
                    if let Some((reference, behavior)) = st_wrap {
                        let s = &mut self.stream_states[st as usize];
                        s.pts_wrap_reference = reference;
                        s.pts_wrap_behavior = behavior;
                    }
                    if pes.dts == AV_NOPTS_VALUE || pes.dts < pcr {
                        pes.pts = pcr;
                        pes.dts = pcr;
                    } else if codec_id == AV_CODEC_ID_DVB_TELETEXT && pes.dts > pcr + 3654 + 9000 {
                        pes.pts = pcr + 3654 + 9000;
                        pes.dts = pcr + 3654 + 9000;
                    } else if codec_id == AV_CODEC_ID_DVB_SUBTITLE && pes.dts > pcr + 10 * 90000 {
                        // 10sec
                        pes.pts = pcr + 3654 + 9000;
                        pes.dts = pcr + 3654 + 9000;
                    }
                    break;
                }
            }
        }

        if codec_id == AV_CODEC_ID_DVB_TELETEXT && !pcr_found {
            pes.dts = AV_NOPTS_VALUE;
            pes.pts = AV_NOPTS_VALUE;
        }
    }

    /// `new_pes_packet`: move the assembled payload into `ts->pkt` (here
    /// `self.out_pkt`) and reset per-PES state.
    pub(super) fn new_pes_packet(&mut self, ctx: &mut AVFormatContext, pes: &mut PesContext) -> i32 {
        let mut data = std::mem::take(&mut pes.buffer);
        let mut size = pes.data_index.min(data.len());
        data.truncate(size);

        if pes.pes_packet_length != 0
            && pes.pes_header_size + pes.data_index as i32
                != pes.pes_packet_length + PES_START_SIZE as i32
        {
            pes.flags |= pkt_flag::CORRUPT;
        }

        // JPEG-XS PES payload
        if pes.stream_id == 0xbd
            && pes.stream_type == i32::from(STREAM_TYPE_VIDEO_JPEGXS)
            && size >= 8
            && &data[4..8] == b"jxes"
        {
            let header_size =
                u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
            if header_size > size {
                pes.flags |= pkt_flag::CORRUPT;
            } else {
                data.drain(..header_size);
                size -= header_size;
            }
        }
        let _ = size;
        // memset(pkt->data + pkt->size, 0, AV_INPUT_BUFFER_PADDING_SIZE):
        // zero padding is a C buffer convention; Rust slices carry the length.

        // Separate out the AC3 substream from an HDMV combined TrueHD/AC3 PID
        let stream_index = if pes.sub_st >= 0
            && pes.stream_type == i32::from(STREAM_TYPE_BLURAY_AUDIO_TRUEHD)
            && pes.extended_stream_id == 0x76
        {
            pes.sub_st
        } else {
            pes.st
        };

        let mut pkt = AVPacket::new(&data);
        pkt.stream_index = stream_index;
        pkt.pts = pes.pts;
        pkt.dts = pes.dts;
        // store position of first TS packet of this PES packet
        pkt.pos = pes.ts_packet_pos;
        pkt.flags = pes.flags;
        pkt.time_base = AVRational::new(1, 90000);

        pes.reset_packet_state();

        pkt.side_data
            .push((AV_PKT_DATA_MPEGTS_STREAM_ID, vec![pes.stream_id]));

        // timed_id3_update_metadata: documented limit (id3v2.c not ported).
        let _ = ctx;
        self.out_pkt = Some(pkt);
        0
    }

    /// `get_ts64`.
    fn get_ts64(br: &mut BitReader, bits: u32) -> u64 {
        if br.bits_left() < i64::from(bits) {
            return AV_NOPTS_VALUE as u64;
        }
        br.get_bits64(bits)
    }

    /// `read_sl_header`.
    #[allow(unused_assignments, unused_variables)]
    pub(super) fn read_sl_header(&mut self, ctx: &mut AVFormatContext, pes: &mut PesContext, buf: &[u8]) -> i32 {
        let sl = pes.sl;
        let mut au_start_flag = 0;
        let mut au_end_flag = 0;
        let mut ocr_flag = 0;
        let mut idle_flag = 0;
        let mut padding_flag = 0;
        let mut padding_bits = 0;
        let mut inst_bitrate_flag = 0;
        let mut dts_flag = -1i32;
        let mut cts_flag = -1i32;
        let mut dts = AV_NOPTS_VALUE;
        let mut cts = AV_NOPTS_VALUE;

        let buf_padded_size = buf.len().min(128);
        let mut br = BitReader::new(&buf[..buf_padded_size], buf_padded_size * 8);

        if sl.use_au_start != 0 {
            au_start_flag = br.get_bits1();
        }
        if sl.use_au_end != 0 {
            au_end_flag = br.get_bits1();
        }
        if sl.use_au_start == 0 && sl.use_au_end == 0 {
            au_start_flag = 1;
            au_end_flag = 1;
        }
        if sl.ocr_len > 0 {
            ocr_flag = br.get_bits1();
        }
        if sl.use_idle != 0 {
            idle_flag = br.get_bits1();
        }
        if sl.use_padding != 0 {
            padding_flag = br.get_bits1();
        }
        if padding_flag != 0 {
            padding_bits = br.get_bits(3);
        }

        if idle_flag == 0 && (padding_flag == 0 || padding_bits != 0) {
            if sl.packet_seq_num_len != 0 {
                br.skip_bits_long(sl.packet_seq_num_len as u32);
            }
            if sl.degr_prior_len != 0 && br.get_bits1() != 0 {
                br.skip_bits(sl.degr_prior_len as u32);
            }
            if ocr_flag != 0 {
                br.skip_bits_long(sl.ocr_len as u32);
            }
            if au_start_flag != 0 {
                if sl.use_rand_acc_pt != 0 {
                    br.get_bits1();
                }
                if sl.au_seq_num_len > 0 {
                    br.skip_bits_long(sl.au_seq_num_len as u32);
                }
                if sl.use_timestamps != 0 {
                    dts_flag = br.get_bits1();
                    cts_flag = br.get_bits1();
                }
            }
            if sl.inst_bitrate_len != 0 {
                inst_bitrate_flag = br.get_bits1();
            }
            if dts_flag == 1 {
                dts = Self::get_ts64(&mut br, sl.timestamp_len as u32) as i64;
            }
            if cts_flag == 1 {
                cts = Self::get_ts64(&mut br, sl.timestamp_len as u32) as i64;
            }
            if sl.au_len > 0 {
                br.skip_bits_long(sl.au_len as u32);
            }
            if inst_bitrate_flag != 0 {
                br.skip_bits_long(sl.inst_bitrate_len as u32);
            }
        }

        if dts != AV_NOPTS_VALUE {
            pes.dts = dts;
        }
        if cts != AV_NOPTS_VALUE {
            pes.pts = cts;
        }

        if sl.timestamp_len != 0 && sl.timestamp_res != 0 {
            if pes.st >= 0 {
                // avpriv_set_pts_info(pes->st, timestamp_len, 1, timestamp_res)
                ctx.streams[pes.st as usize].time_base =
                    AVRational::new(1, sl.timestamp_res);
                self.state(pes.st).pts_wrap_bits = sl.timestamp_len;
            }
        }

        ((br.bit_index + 7) >> 3) as i32
    }
}

// ---------------------------------------------------------------------------
// Bit reader mirroring FFmpeg's get_bits over a zero-padded buffer
// ---------------------------------------------------------------------------

struct BitReader {
    buf: [u8; 128 + AV_INPUT_BUFFER_PADDING_SIZE],
    bit_index: usize,
    total_bits: usize,
}

impl BitReader {
    fn new(src: &[u8], total_bits: usize) -> Self {
        let mut buf = [0u8; 128 + AV_INPUT_BUFFER_PADDING_SIZE];
        buf[..src.len()].copy_from_slice(src);
        Self {
            buf,
            bit_index: 0,
            total_bits,
        }
    }

    fn bits_left(&self) -> i64 {
        self.total_bits as i64 - self.bit_index as i64
    }

    fn get_bits1(&mut self) -> i32 {
        let v = if self.bit_index < (128 + AV_INPUT_BUFFER_PADDING_SIZE) * 8 {
            let b = self.buf[self.bit_index >> 3];
            (b >> (7 - (self.bit_index & 7))) & 1
        } else {
            0
        };
        self.bit_index += 1;
        i32::from(v)
    }

    fn get_bits(&mut self, n: u32) -> i32 {
        self.get_bits64(n) as i32
    }

    fn get_bits64(&mut self, n: u32) -> u64 {
        let mut v: u64 = 0;
        for _ in 0..n {
            v = (v << 1) | u64::from(self.get_bits1() as u8);
        }
        v
    }

    fn skip_bits(&mut self, n: u32) {
        self.bit_index += n as usize;
    }

    fn skip_bits_long(&mut self, n: u32) {
        self.skip_bits(n);
    }
}
