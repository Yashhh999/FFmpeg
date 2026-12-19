//! Interplay C93 demuxer - port of `libavformat/c93.c` (`ff_c93_demuxer`),
//! FFmpeg release/9.1.
//!
//! The file starts with a 2048-byte block table: 512 records of
//! `{ u16le index; u8 length; u8 frames }`. `index` addresses a 2048-byte
//! block, `frames` is the number of video frames in it (max 32) and `length`
//! only tells whether another block follows. Each block begins with 32
//! little-endian frame offsets; every frame entry is
//! `{ u16le video_size; video; u16le palette_size; palette; u16le audio_size;
//! audio }` where a 768-byte palette is flagged into the packet's first byte
//! (`C93_HAS_PALETTE`) together with `C93_FIRST_FRAME` for the very first
//! frame. A non-zero audio chunk holds a 26-byte VOC header followed by VOC
//! blocks, parsed with `ff_voc_get_packet` (libavformat/voc_packet.c).
//!
//! Upstream sets `AVFMTCTX_NOHEADER` (audio streams appear lazily) and keeps
//! VOC index entries; neither has a field in the local traits. The audio
//! stream is created on the first sizeable audio chunk like upstream, and
//! `codecpar.bits_per_coded_sample`/`bit_rate` stay at the values the demuxer
//! computes (0 on the first packet: upstream reads them before assigning the
//! codec id) - ffprobe's later values come from avformat_find_stream_info.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVPacket, AVRational, av_reduce, pkt_flag};

use crate::pcm::av_get_packet;

/// `C93_HAS_PALETTE`.
const C93_HAS_PALETTE: u8 = 0x01;
/// `C93_FIRST_FRAME`.
const C93_FIRST_FRAME: u8 = 0x02;
/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;
/// Block size used by the record `index` field.
const C93_BLOCK_SIZE: i64 = 2048;

/// `C93BlockRecord`.
#[derive(Debug, Default, Clone, Copy)]
struct C93BlockRecord {
    index: u16,
    length: u8,
    frames: u8,
}

/// `voc_type` (voc.h).
mod voc_type {
    pub const EOF: u8 = 0x00;
    pub const VOICE_DATA: u8 = 0x01;
    pub const VOICE_DATA_CONT: u8 = 0x02;
    pub const EXTENDED: u8 = 0x08;
    pub const NEW_VOICE_DATA: u8 = 0x09;
}

/// `ff_voc_codec_tags` (voc.c).
const VOC_CODEC_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_PCM_U8, 0x00),
    (AV_CODEC_ID_ADPCM_SBPRO_4, 0x01),
    (AV_CODEC_ID_ADPCM_SBPRO_3, 0x02),
    (AV_CODEC_ID_ADPCM_SBPRO_2, 0x03),
    (AV_CODEC_ID_PCM_S16LE, 0x04),
    (AV_CODEC_ID_PCM_ALAW, 0x06),
    (AV_CODEC_ID_PCM_MULAW, 0x07),
    (AV_CODEC_ID_ADPCM_CT, 0x0200),
];

/// `ff_codec_get_id(ff_voc_codec_tags, tag)`.
fn voc_codec_get_id(tag: u32) -> i32 {
    VOC_CODEC_TAGS
        .iter()
        .find(|(_, t)| *t == tag)
        .map_or(AV_CODEC_ID_NONE, |(id, _)| *id)
}

/// `av_get_exact_bits_per_sample` subset for the codecs VOC carries.
fn exact_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_ADPCM_CT => 4,
        AV_CODEC_ID_PCM_S8
        | AV_CODEC_ID_PCM_U8
        | AV_CODEC_ID_PCM_ALAW
        | AV_CODEC_ID_PCM_MULAW => 8,
        AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE | AV_CODEC_ID_PCM_U16LE | AV_CODEC_ID_PCM_U16BE => 16,
        AV_CODEC_ID_PCM_S24LE | AV_CODEC_ID_PCM_S24BE => 24,
        AV_CODEC_ID_PCM_S32LE | AV_CODEC_ID_PCM_S32BE | AV_CODEC_ID_PCM_F32LE | AV_CODEC_ID_PCM_F32BE => 32,
        AV_CODEC_ID_PCM_S64LE | AV_CODEC_ID_PCM_S64BE | AV_CODEC_ID_PCM_F64LE | AV_CODEC_ID_PCM_F64BE => 64,
        _ => 0,
    }
}

/// `av_get_bits_per_sample`.
fn bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_ADPCM_SBPRO_2 => 2,
        AV_CODEC_ID_ADPCM_SBPRO_3 => 3,
        AV_CODEC_ID_ADPCM_SBPRO_4 => 4,
        _ => exact_bits_per_sample(codec_id),
    }
}

/// `av_get_audio_frame_duration2` restricted to the codecs VOC can carry.
fn audio_frame_duration(par: &rustmpeg_codec_core::codec_par::AVCodecParameters, frame_bytes: usize) -> i64 {
    let ch = par.ch_layout.nb_channels;
    let bps = exact_bits_per_sample(par.codec_id);
    if bps > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps < 32768 {
        return frame_bytes as i64 * 8 / (i64::from(bps) * i64::from(ch));
    }
    0
}

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u16 {
    u16::from(avio_r8(io)) | (u16::from(avio_r8(io)) << 8)
}

/// `avio_rl24`.
fn avio_rl24(io: &mut dyn AvioRead) -> u32 {
    let lo = u32::from(avio_rl16(io));
    lo | (u32::from(avio_r8(io)) << 16)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = u32::from(avio_rl16(io));
    let hi = u32::from(avio_rl16(io));
    lo | (hi << 16)
}

/// `avio_skip`: seek when possible, otherwise read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

/// `ffio_read_size` (aviobuf.c).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e != AVERROR_EOF => return Err(e),
            Err(_) => break,
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `avpriv_set_pts_info`: reduced `num/den`, unchanged when invalid.
fn set_pts_info(st: &mut AVStream, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n as i32, d as i32);
    }
}

/// Interplay C93 demuxer.
#[derive(Debug)]
pub struct C93Demuxer {
    block_records: [C93BlockRecord; 512],
    current_block: usize,
    frame_offsets: [u32; 32],
    current_frame: i32,
    next_pkt_is_audio: bool,
    audio_stream: Option<usize>,
    /// `VocDecContext.remaining_size`.
    voc_remaining_size: i64,
    /// `VocDecContext.pts`.
    voc_pts: i64,
}

impl Default for C93Demuxer {
    fn default() -> Self {
        Self {
            block_records: [C93BlockRecord::default(); 512],
            current_block: 0,
            frame_offsets: [0; 32],
            current_frame: 0,
            next_pkt_is_audio: false,
            audio_stream: None,
            voc_remaining_size: 0,
            voc_pts: 0,
        }
    }
}

impl C93Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `ff_voc_get_packet` (voc_packet.c) without the index bookkeeping.
    fn voc_get_packet(
        &mut self,
        st: &mut AVStream,
        io: &mut dyn AvioRead,
        max_size_in: i32,
    ) -> Result<AVPacket, i32> {
        let par = &mut st.codecpar;
        let mut tmp_codec: i32 = -1;
        let mut sample_rate: i32 = 0;
        let mut channels: i32 = 1;
        let mut max_size: i64 = i64::from(max_size_in);

        while self.voc_remaining_size == 0 {
            if max_size < 4 {
                max_size = 0;
            }
            let block_type = avio_r8(io);
            if block_type == voc_type::EOF {
                return Err(AVERROR_EOF);
            }
            self.voc_remaining_size = i64::from(avio_rl24(io));
            if self.voc_remaining_size == 0 {
                // Length 0 means "up to the end of the file". The local AVIO
                // is seekable, so the upstream ENOSYS branch is unreachable.
                let filesize = io.avio_size();
                if filesize - io.avio_tell() > i64::from(i32::MAX) {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.voc_remaining_size = filesize - io.avio_tell();
            }
            max_size -= 4;

            match block_type {
                voc_type::VOICE_DATA => {
                    if self.voc_remaining_size < 2 {
                        self.voc_remaining_size = 0;
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if par.sample_rate == 0 {
                        let rate_byte = avio_r8(io);
                        par.sample_rate = 1_000_000 / (256 - i32::from(rate_byte));
                        if sample_rate != 0 {
                            par.sample_rate = sample_rate;
                        }
                        if par.sample_rate > 0 {
                            st.time_base = AVRational::new(1, par.sample_rate);
                        }
                        par.ch_layout.nb_channels = channels;
                        par.bits_per_coded_sample = bits_per_sample(par.codec_id);
                    } else {
                        avio_r8(io);
                    }
                    tmp_codec = i32::from(avio_r8(io));
                    self.voc_remaining_size -= 2;
                    max_size -= 2;
                    channels = 1;
                }
                voc_type::VOICE_DATA_CONT => {}
                voc_type::EXTENDED => {
                    sample_rate = i32::from(avio_rl16(io));
                    avio_r8(io); // codec, ignored
                    channels = i32::from(avio_r8(io)) + 1;
                    let den = i64::from(channels) * i64::from(65536 - sample_rate);
                    sample_rate = if den != 0 {
                        i32::try_from(256_000_000 / den).unwrap_or(0)
                    } else {
                        0
                    };
                    self.voc_remaining_size = 0;
                    max_size -= 4;
                }
                voc_type::NEW_VOICE_DATA => {
                    if self.voc_remaining_size < 12 {
                        self.voc_remaining_size = 0;
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if par.sample_rate == 0 {
                        par.sample_rate = avio_rl32(io) as i32;
                        if par.sample_rate > 0 {
                            st.time_base = AVRational::new(1, par.sample_rate);
                        }
                        par.bits_per_coded_sample = i32::from(avio_r8(io));
                        channels = i32::from(avio_r8(io));
                        par.ch_layout.nb_channels = channels;
                    } else {
                        avio_skip(io, 6);
                    }
                    tmp_codec = i32::from(avio_rl16(io));
                    avio_skip(io, 4);
                    self.voc_remaining_size -= 12;
                    max_size -= 12;
                }
                _ => {
                    // Silence / marker / text / repetition: skipped.
                    avio_skip(io, self.voc_remaining_size);
                    max_size -= self.voc_remaining_size;
                    self.voc_remaining_size = 0;
                }
            }
        }

        if par.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if tmp_codec >= 0 {
            let codec = voc_codec_get_id(tmp_codec as u32);
            if par.codec_id == AV_CODEC_ID_NONE {
                par.codec_id = codec;
            }
            if par.codec_id == AV_CODEC_ID_NONE {
                // Unknown codec tag and no configured audio codec id.
                return Err(-22); // AVERROR(EINVAL)
            }
        }

        par.bit_rate = i64::from(par.sample_rate)
            * i64::from(par.ch_layout.nb_channels)
            * i64::from(par.bits_per_coded_sample);

        if max_size <= 0 {
            max_size = 2048;
        }
        let size = self.voc_remaining_size.min(max_size);
        self.voc_remaining_size -= size;

        let mut pkt = av_get_packet(io, size as i32)?;
        pkt.dts = self.voc_pts;
        pkt.pts = self.voc_pts;
        pkt.stream_index = st.index;
        pkt.time_base = st.time_base;

        let duration = audio_frame_duration(par, size.max(0) as usize);
        if duration > 0 && self.voc_pts != AV_NOPTS_VALUE {
            self.voc_pts += duration;
        } else {
            self.voc_pts = AV_NOPTS_VALUE;
        }
        Ok(pkt)
    }
}

impl InputFormat for C93Demuxer {
    /// `probe`: the first four block records must chain by index and have
    /// non-zero length/frames. The C probe buffer is zero padded.
    fn probe(&self, data: &[u8]) -> i32 {
        if data.len() < 16 {
            return 0;
        }
        let mut index: i32 = 1;
        for i in (0..16).step_by(4) {
            let val = u16::from_le_bytes([data[i], data[i + 1]]) as i32;
            if val != index || data[i + 2] == 0 || data[i + 3] == 0 {
                return 0;
            }
            index += i32::from(data[i + 2]);
        }
        AVPROBE_SCORE_MAX
    }

    fn name(&self) -> &'static str {
        "c93"
    }

    fn long_name(&self) -> &'static str {
        "Interplay C93"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut framecount: i64 = 0;
        for i in 0..512 {
            self.block_records[i].index = avio_rl16(io);
            self.block_records[i].length = avio_r8(io);
            self.block_records[i].frames = avio_r8(io);
            if self.block_records[i].frames > 32 {
                return Err(AVERROR_INVALIDDATA);
            }
            framecount += i64::from(self.block_records[i].frames);
        }

        // Audio streams are added if audio packets are found
        // (AVFMTCTX_NOHEADER has no local field).

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_C93;
        st.codecpar.width = 320;
        st.codecpar.height = 192;
        // 4:3 320x200 with 8 empty lines
        st.sample_aspect_ratio = AVRational::new(5, 6);
        set_pts_info(st, 2, 25);
        st.nb_frames = framecount;
        st.duration = framecount;
        st.start_time = 0;

        self.current_block = 0;
        self.current_frame = 0;
        self.next_pkt_is_audio = false;
        ctx.format_name = "c93".to_string();
        ctx.format_long_name = "Interplay C93".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut br = self.block_records[self.current_block];

        if self.next_pkt_is_audio {
            self.current_frame += 1;
            self.next_pkt_is_audio = false;
            let datasize = i32::from(avio_rl16(io));
            if datasize > 42 {
                let audio_idx = match self.audio_stream {
                    Some(i) => i,
                    None => {
                        let st = ctx.new_stream();
                        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                        // avformat_new_stream() initializes the MPEG time base;
                        // the local AVStream default is 0/1.
                        st.time_base = AVRational::new(1, 90000);
                        let idx = st.index as usize;
                        self.audio_stream = Some(idx);
                        idx
                    }
                };
                avio_skip(io, 26); // VOC header
                if let Ok(pkt) = self.voc_get_packet(&mut ctx.streams[audio_idx], io, datasize - 26) {
                    if pkt.size() > 0 {
                        let mut pkt = pkt;
                        pkt.stream_index = audio_idx as i32;
                        pkt.flags |= pkt_flag::KEY;
                        return Ok(pkt);
                    }
                }
            }
        }

        if self.current_frame >= i32::from(br.frames) {
            if self.current_block >= 511 || self.block_records[self.current_block + 1].length == 0 {
                return Err(AVERROR_EOF);
            }
            self.current_block += 1;
            self.current_frame = 0;
            br = self.block_records[self.current_block];
        }

        if self.current_frame == 0 {
            let _ = io.avio_seek(i64::from(br.index) * C93_BLOCK_SIZE, 0);
            for off in &mut self.frame_offsets {
                *off = avio_rl32(io);
            }
        }

        let _ = io.avio_seek(
            i64::from(br.index) * C93_BLOCK_SIZE + i64::from(self.frame_offsets[self.current_frame as usize]),
            0,
        );
        let datasize = i32::from(avio_rl16(io)); // video frame size

        let mut data = vec![0u8; 1];
        // pkt->data[0] = 0; pkt->size = datasize + 1
        let mut payload = vec![0u8; datasize.max(0) as usize];
        ffio_read_size(io, &mut payload)?;
        data.extend_from_slice(&payload);

        let pal_size = i32::from(avio_rl16(io)); // palette size
        if pal_size != 0 {
            if pal_size != 768 {
                return Err(AVERROR_INVALIDDATA);
            }
            data[0] |= C93_HAS_PALETTE;
            let mut pal = vec![0u8; 768];
            ffio_read_size(io, &mut pal)?;
            data.extend_from_slice(&pal);
        }
        // only the first frame is guaranteed to not reference previous frames
        if self.current_block == 0 && self.current_frame == 0 {
            data[0] |= C93_FIRST_FRAME;
        }
        let mut pkt = AVPacket::new(&data);
        pkt.stream_index = 0;
        pkt.time_base = ctx.streams[0].time_base;
        if self.current_block == 0 && self.current_frame == 0 {
            pkt.flags |= pkt_flag::KEY;
        }
        self.next_pkt_is_audio = true;
        Ok(pkt)
    }
}
