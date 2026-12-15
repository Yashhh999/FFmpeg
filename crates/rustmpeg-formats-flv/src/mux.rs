//! FLV muxer — port of `libavformat/flvenc.c` (release/9.1).
//!
//! Scope (legacy, single-track FLV):
//! - FLV header + PreviousTagSize0
//! - basic `onMetaData` (duration / width / height / datarates / framerate /
//!   codec ids / audio parameters / filesize), patched after the fact by
//!   [`finish_buffer`] because [`AvioWrite`] has no seek (same convention as
//!   the WAV/AVI muxers in this workspace)
//! - video tags: H.264 sequence header (avcC extradata) + NALU tags with
//!   composition time, FLV1/VP6/VP6F/VP6A/MPEG4 simple tags
//! - audio tags: AAC sequence header + raw frames with the FLV sound flags,
//!   MP3, PCM/ADPCM/Nellymoser/mu-law/A-law
//! - millisecond timestamps (32-bit, extended byte), PreviousTagSize per tag,
//!   EOS tag for H.264/MPEG4 video
//!
//! Not ported: enhanced-FLV multitrack (`FLV_ADD_KEYFRAME_INDEX`, track ids),
//! keyframe-index metadata and HDR color-info metadata tags.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AV_TIME_BASE, AVFormatContext, OutputFormat};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_INVALIDDATA, AVPacket, AVRational, av_rescale_q, pkt_flag,
};

use crate::amf;
use crate::tags::amf_data_type as amft;
use crate::tags::*;

// `FLVFlags` (flvenc.c).
pub const FLV_AAC_SEQ_HEADER_DETECT: i32 = 1 << 0;
pub const FLV_NO_SEQUENCE_END: i32 = 1 << 1;
pub const FLV_ADD_KEYFRAME_INDEX: i32 = 1 << 2;
pub const FLV_NO_METADATA: i32 = 1 << 3;
pub const FLV_NO_DURATION_FILESIZE: i32 = 1 << 4;

const FOURCC_OPUS: u32 = mkbetag(b"Opus");
const FOURCC_FLAC: u32 = mkbetag(b"fLaC");
const FOURCC_AC3: u32 = mkbetag(b"ac-3");
const FOURCC_EAC3: u32 = mkbetag(b"ec-3");
const FOURCC_HVC1: u32 = mkbetag(b"hvc1");
const FOURCC_VVC1: u32 = mkbetag(b"vvc1");
const FOURCC_AV01: u32 = mkbetag(b"av01");
const FOURCC_VP09: u32 = mkbetag(b"vp09");

/// `flv_video_codec_ids` table.
#[must_use]
pub fn video_codec_tag(codec_id: i32) -> Option<u32> {
    Some(match codec_id {
        AV_CODEC_ID_FLV1 => FLV_CODECID_H263,
        AV_CODEC_ID_H263 => FLV_CODECID_REALH263,
        AV_CODEC_ID_MPEG4 => FLV_CODECID_MPEG4,
        AV_CODEC_ID_FLASHSV => FLV_CODECID_SCREEN,
        AV_CODEC_ID_FLASHSV2 => FLV_CODECID_SCREEN2,
        AV_CODEC_ID_VP6F | AV_CODEC_ID_VP6 => FLV_CODECID_VP6,
        AV_CODEC_ID_VP6A => FLV_CODECID_VP6A,
        AV_CODEC_ID_H264 => FLV_CODECID_H264,
        AV_CODEC_ID_HEVC => FOURCC_HVC1,
        AV_CODEC_ID_VVC => FOURCC_VVC1,
        AV_CODEC_ID_AV1 => FOURCC_AV01,
        AV_CODEC_ID_VP9 => FOURCC_VP09,
        _ => return None,
    })
}

/// `flv_audio_codec_ids` table (four-bit codec id, i.e. tag >> 4).
#[must_use]
pub fn audio_codec_tag(codec_id: i32) -> Option<u32> {
    Some(match codec_id {
        AV_CODEC_ID_MP3 => u32::from(FLV_CODECID_MP3 >> FLV_AUDIO_CODECID_OFFSET),
        AV_CODEC_ID_PCM_U8 | AV_CODEC_ID_PCM_S16BE => {
            u32::from(FLV_CODECID_PCM >> FLV_AUDIO_CODECID_OFFSET)
        }
        AV_CODEC_ID_PCM_S16LE => u32::from(FLV_CODECID_PCM_LE >> FLV_AUDIO_CODECID_OFFSET),
        AV_CODEC_ID_ADPCM_SWF => u32::from(FLV_CODECID_ADPCM >> FLV_AUDIO_CODECID_OFFSET),
        AV_CODEC_ID_AAC => u32::from(FLV_CODECID_AAC >> FLV_AUDIO_CODECID_OFFSET),
        AV_CODEC_ID_NELLYMOSER => u32::from(FLV_CODECID_NELLYMOSER >> FLV_AUDIO_CODECID_OFFSET),
        AV_CODEC_ID_PCM_MULAW => u32::from(FLV_CODECID_PCM_MULAW >> FLV_AUDIO_CODECID_OFFSET),
        AV_CODEC_ID_PCM_ALAW => u32::from(FLV_CODECID_PCM_ALAW >> FLV_AUDIO_CODECID_OFFSET),
        AV_CODEC_ID_SPEEX => u32::from(FLV_CODECID_SPEEX >> FLV_AUDIO_CODECID_OFFSET),
        AV_CODEC_ID_OPUS => FOURCC_OPUS,
        AV_CODEC_ID_FLAC => FOURCC_FLAC,
        AV_CODEC_ID_AC3 => FOURCC_AC3,
        AV_CODEC_ID_EAC3 => FOURCC_EAC3,
        _ => return None,
    })
}

/// `get_audio_flags` (flvenc.c). Returns the packed FLV audio header byte.
pub fn get_audio_flags(par: &AVCodecParameters) -> Result<u8, i32> {
    let mut flags = if par.bits_per_coded_sample == 16 {
        FLV_SAMPLESSIZE_16BIT
    } else {
        FLV_SAMPLESSIZE_8BIT
    };
    if par.codec_id == AV_CODEC_ID_AAC {
        // Specs force these parameters.
        return Ok(FLV_CODECID_AAC | FLV_SAMPLERATE_44100HZ | FLV_SAMPLESSIZE_16BIT | FLV_STEREO);
    }
    if matches!(
        par.codec_id,
        AV_CODEC_ID_OPUS | AV_CODEC_ID_FLAC | AV_CODEC_ID_AC3 | AV_CODEC_ID_EAC3
    ) {
        return Ok(FLV_CODECID_EX_HEADER);
    }
    if par.codec_id == AV_CODEC_ID_SPEEX {
        if par.sample_rate != 16000 {
            return Err(-22);
        }
        if par.ch_layout.nb_channels != 1 {
            return Err(-22);
        }
        return Ok(FLV_CODECID_SPEEX | FLV_SAMPLERATE_11025HZ | FLV_SAMPLESSIZE_16BIT);
    }
    match par.sample_rate {
        48000 => {
            // 48 kHz MP3 is stored with the 44.1 kHz identifier.
            if par.codec_id == AV_CODEC_ID_MP3 {
                flags |= FLV_SAMPLERATE_44100HZ;
            } else {
                return Err(-22);
            }
        }
        44100 => flags |= FLV_SAMPLERATE_44100HZ,
        22050 => flags |= FLV_SAMPLERATE_22050HZ,
        11025 => flags |= FLV_SAMPLERATE_11025HZ,
        16000 | 8000 | 5512 => {
            if par.codec_id != AV_CODEC_ID_MP3 {
                flags |= FLV_SAMPLERATE_SPECIAL;
            } else {
                return Err(-22);
            }
        }
        _ => return Err(-22),
    }
    if par.ch_layout.nb_channels > 1 {
        flags |= FLV_STEREO;
    }
    match par.codec_id {
        AV_CODEC_ID_MP3 => flags |= FLV_CODECID_MP3 | FLV_SAMPLESSIZE_16BIT,
        AV_CODEC_ID_PCM_U8 => flags |= FLV_CODECID_PCM | FLV_SAMPLESSIZE_8BIT,
        AV_CODEC_ID_PCM_S16BE => flags |= FLV_CODECID_PCM | FLV_SAMPLESSIZE_16BIT,
        AV_CODEC_ID_PCM_S16LE => flags |= FLV_CODECID_PCM_LE | FLV_SAMPLESSIZE_16BIT,
        AV_CODEC_ID_ADPCM_SWF => flags |= FLV_CODECID_ADPCM | FLV_SAMPLESSIZE_16BIT,
        AV_CODEC_ID_NELLYMOSER => {
            flags |= if par.sample_rate == 8000 {
                FLV_CODECID_NELLYMOSER_8KHZ_MONO
            } else if par.sample_rate == 16000 {
                FLV_CODECID_NELLYMOSER_16KHZ_MONO
            } else {
                FLV_CODECID_NELLYMOSER
            } | FLV_SAMPLESSIZE_16BIT;
        }
        AV_CODEC_ID_PCM_MULAW => flags |= FLV_CODECID_PCM_MULAW | FLV_SAMPLESSIZE_16BIT,
        AV_CODEC_ID_PCM_ALAW => flags |= FLV_CODECID_PCM_ALAW | FLV_SAMPLESSIZE_16BIT,
        AV_CODEC_ID_NONE => flags |= (par.codec_tag as u8) << 4,
        _ => return Err(-22),
    }
    Ok(flags)
}

// ----- tag writing helpers -----

fn write_u8(io: &mut dyn AvioWrite, v: u8) -> Result<(), i32> {
    io.avio_write(&[v]).map(|_| ())
}

fn write_u24be(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    io.avio_write(&v.to_be_bytes()[1..]).map(|_| ())
}

fn write_u32be(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    io.avio_write(&v.to_be_bytes()).map(|_| ())
}

/// `put_timestamp`: 24-bit low part + 7-bit extended byte.
fn put_timestamp(io: &mut dyn AvioWrite, ts: i64) -> Result<(), i32> {
    let ts = ts as u32;
    write_u24be(io, ts & 0x00ff_ffff)?;
    write_u8(io, ((ts >> 24) & 0x7f) as u8)
}

fn put_timestamp_vec(out: &mut Vec<u8>, ts: i64) {
    let ts = ts as u32;
    out.extend_from_slice(&ts.to_be_bytes()[1..]);
    out.push(((ts >> 24) & 0x7f) as u8);
}

/// One complete FLV tag: header + body + PreviousTagSize.
fn write_tag(io: &mut dyn AvioWrite, tag_type: u8, ts: i64, body: &[u8]) -> Result<(), i32> {
    write_u8(io, tag_type)?;
    write_u24be(io, body.len() as u32)?;
    put_timestamp(io, ts)?;
    write_u24be(io, 0)?; // stream id
    io.avio_write(body)?;
    write_u32be(io, body.len() as u32 + 11)
}

/// `put_eos_tag`.
fn put_eos_tag(io: &mut dyn AvioWrite, ts: i64, codec_id: i32) -> Result<(), i32> {
    let tag = video_codec_tag(codec_id).unwrap_or(0) as u8;
    let mut body = Vec::with_capacity(5);
    body.push(tag | FLV_FRAME_KEY);
    body.push(PACKET_TYPE_SEQUENCE_END);
    body.extend_from_slice(&[0, 0, 0]);
    write_tag(io, FLV_TAG_TYPE_VIDEO, ts, &body)
}

// ----- Annex-B -> AVCC (ff_nal_parse_units_buf) -----

/// Split an Annex-B H.264 bytestream into 4-byte-length-prefixed NAL units.
/// Returns `None` when no start code is found (upstream returns an error).
#[must_use]
pub fn annexb_to_mp4(data: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    let mut starts: Vec<(usize, usize)> = Vec::new(); // (start code pos, nal start)
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push((i, i + 3));
            i += 3;
        } else if i + 4 <= data.len()
            && data[i] == 0
            && data[i + 1] == 0
            && data[i + 2] == 0
            && data[i + 3] == 1
        {
            starts.push((i, i + 4));
            i += 4;
        } else {
            i += 1;
        }
    }
    if starts.is_empty() {
        return None;
    }
    for (k, &(_, nal_start)) in starts.iter().enumerate() {
        let nal_end = starts.get(k + 1).map_or(data.len(), |&(sc, _)| sc);
        // Trim trailing zero bytes that belong to the next start code.
        let mut end = nal_end;
        while end > nal_start && data[end - 1] == 0 {
            end -= 1;
        }
        let nal = &data[nal_start..end];
        if nal.is_empty() {
            continue;
        }
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    Some(out)
}

/// FLV muxer state (`FLVContext`).
pub struct FlvMuxer {
    flags: i32,
    duration_offset: i64,
    filesize_offset: i64,
    duration: i64,
    delay: i64,
    datastart_offset: i64,
    metadata_size_pos: i64,
    metadata_totalsize: i64,
    metadata_totalsize_pos: i64,
    audio_par: Option<AVCodecParameters>,
    video_par: Option<AVCodecParameters>,
    data_par: Option<AVCodecParameters>,
    framerate: f64,
    last_ts: Vec<i64>,
    track_idx_map: Vec<i32>,
    final_filesize: i64,
    configured: bool,
}

impl Default for FlvMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl FlvMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            flags: 0,
            duration_offset: 0,
            filesize_offset: 0,
            duration: 0,
            delay: AV_NOPTS_VALUE,
            datastart_offset: 0,
            metadata_size_pos: 0,
            metadata_totalsize: 0,
            metadata_totalsize_pos: 0,
            audio_par: None,
            video_par: None,
            data_par: None,
            framerate: 0.0,
            last_ts: Vec::new(),
            track_idx_map: Vec::new(),
            final_filesize: 0,
            configured: false,
        }
    }

    /// `flvflags` option value (`FLV_*` constants).
    pub fn set_flags(&mut self, flags: i32) {
        self.flags = flags;
    }

    /// Convenience: no `onMetaData` tag at all (`FLV_NO_METADATA`).
    pub fn set_no_metadata(&mut self, no_metadata: bool) {
        if no_metadata {
            self.flags |= FLV_NO_METADATA;
        } else {
            self.flags &= !FLV_NO_METADATA;
        }
    }

    /// Total duration written into the metadata (milliseconds).
    #[must_use]
    pub fn duration(&self) -> i64 {
        self.duration
    }

    /// File size recorded by the trailer (bytes).
    #[must_use]
    pub fn final_filesize(&self) -> i64 {
        self.final_filesize
    }

    /// Write the metadata tag. Offsets of the duration/filesize doubles are
    /// recorded for [`finish_buffer`] post-patching.
    fn write_metadata(&mut self, ctx: &AVFormatContext, io: &mut dyn AvioWrite, ts: i64) {
        let base = io.avio_tell();
        let mut tag: Vec<u8> = Vec::new();
        tag.push(FLV_TAG_TYPE_META);
        self.metadata_size_pos = tag.len() as i64; // 3-byte size field
        tag.extend_from_slice(&[0, 0, 0]);
        put_timestamp_vec(&mut tag, ts);
        tag.extend_from_slice(&[0, 0, 0]);

        let mut count = 0u32;

        tag.push(amft::STRING);
        amf::put_string(&mut tag, "onMetaData");
        tag.push(amft::MIXEDARRAY);
        let count_pos = tag.len();
        tag.extend_from_slice(&[0, 0, 0, 0]);

        if self.flags & FLV_NO_DURATION_FILESIZE == 0 {
            amf::put_string(&mut tag, "duration");
            self.duration_offset = base + tag.len() as i64;
            let dur = if ctx.duration == AV_NOPTS_VALUE {
                0.0
            } else {
                ctx.duration as f64 / AV_TIME_BASE as f64
            };
            amf::put_double(&mut tag, dur);
            count += 1;
        }

        if let Some(vpar) = &self.video_par {
            amf::put_string(&mut tag, "width");
            amf::put_double(&mut tag, f64::from(vpar.width));
            amf::put_string(&mut tag, "height");
            amf::put_double(&mut tag, f64::from(vpar.height));
            amf::put_string(&mut tag, "videodatarate");
            amf::put_double(&mut tag, vpar.bit_rate as f64 / 1024.0);
            if self.framerate != 0.0 {
                amf::put_string(&mut tag, "framerate");
                amf::put_double(&mut tag, self.framerate);
                count += 1;
            }
            amf::put_string(&mut tag, "videocodecid");
            amf::put_double(&mut tag, f64::from(vpar.codec_tag));
            count += 4;
        }

        if let Some(apar) = &self.audio_par {
            amf::put_string(&mut tag, "audiodatarate");
            amf::put_double(&mut tag, apar.bit_rate as f64 / 1024.0);
            amf::put_string(&mut tag, "audiosamplerate");
            amf::put_double(&mut tag, f64::from(apar.sample_rate));
            amf::put_string(&mut tag, "audiosamplesize");
            amf::put_double(
                &mut tag,
                if apar.codec_id == AV_CODEC_ID_PCM_U8 {
                    8.0
                } else {
                    16.0
                },
            );
            amf::put_string(&mut tag, "stereo");
            amf::put_bool(&mut tag, apar.ch_layout.nb_channels == 2);
            amf::put_string(&mut tag, "audiocodecid");
            amf::put_double(&mut tag, f64::from(apar.codec_tag));
            count += 5;
        }

        if self.data_par.is_some() {
            amf::put_string(&mut tag, "datastream");
            amf::put_double(&mut tag, 0.0);
            count += 1;
        }

        if self.flags & FLV_NO_DURATION_FILESIZE == 0 {
            amf::put_string(&mut tag, "filesize");
            self.filesize_offset = base + tag.len() as i64;
            amf::put_double(&mut tag, 0.0);
            count += 1;
        }

        amf::put_string(&mut tag, "");
        tag.push(AMF_END_OF_OBJECT);

        let totalsize = tag.len() as i64 - self.metadata_size_pos - 10;
        self.metadata_totalsize = totalsize;
        tag[self.metadata_size_pos as usize..self.metadata_size_pos as usize + 3]
            .copy_from_slice(&(totalsize as u32).to_be_bytes()[1..]);
        tag[count_pos..count_pos + 4].copy_from_slice(&count.to_be_bytes());
        tag.extend_from_slice(&((totalsize + 11) as u32).to_be_bytes());
        self.metadata_totalsize_pos = base + tag.len() as i64 - 4;
        let _ = io.avio_write(&tag);
    }

    /// `flv_write_codec_header` for the legacy single-track paths.
    fn write_codec_header(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut dyn AvioWrite,
        stream_index: usize,
        ts: i64,
    ) -> Result<(), i32> {
        if stream_index >= ctx.streams.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let par = &ctx.streams[stream_index].codecpar;
        let track_idx = self.track_idx_map.get(stream_index).copied().unwrap_or(0);
        if track_idx != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.codec_type == AVMEDIA_TYPE_AUDIO {
            if par.codec_id == AV_CODEC_ID_AAC {
                let mut body = Vec::new();
                body.push(get_audio_flags(par)?);
                body.push(AUDIO_PACKET_TYPE_SEQUENCE_START); // AAC sequence header
                body.extend_from_slice(&par.extradata);
                write_tag(io, FLV_TAG_TYPE_AUDIO, ts, &body)?;
                // Multichannel config tag for layouts other than mono/stereo.
                if par.ch_layout.nb_channels > 2 {
                    self.write_multichannel_header(io, par, ts)?;
                }
            }
        } else if par.codec_type == AVMEDIA_TYPE_VIDEO {
            match par.codec_id {
                AV_CODEC_ID_H264 | AV_CODEC_ID_MPEG4 => {
                    let mut body = Vec::new();
                    body.push(par.codec_tag as u8 | FLV_FRAME_KEY);
                    body.push(PACKET_TYPE_SEQUENCE_START); // AVC sequence header
                    body.extend_from_slice(&[0, 0, 0]); // composition time
                    body.extend_from_slice(&par.extradata);
                    write_tag(io, FLV_TAG_TYPE_VIDEO, ts, &body)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// `flv_write_multichannel_header` (native channel order only).
    fn write_multichannel_header(
        &mut self,
        io: &mut dyn AvioWrite,
        par: &AVCodecParameters,
        ts: i64,
    ) -> Result<(), i32> {
        let fourcc = match audio_codec_tag(par.codec_id) {
            Some(t) => t,
            None => return Ok(()),
        };
        let mut body = Vec::new();
        body.push(FLV_CODECID_EX_HEADER | AUDIO_PACKET_TYPE_MULTICHANNEL_CONFIG);
        body.extend_from_slice(&fourcc.to_be_bytes());
        body.push(AUDIO_CHANNEL_ORDER_NATIVE);
        body.push(par.ch_layout.nb_channels as u8);
        body.extend_from_slice(&(par.ch_layout.mask as u32).to_be_bytes());
        write_tag(io, FLV_TAG_TYPE_AUDIO, ts, &body)
    }
}

impl OutputFormat for FlvMuxer {
    fn name(&self) -> &'static str {
        "flv"
    }

    fn long_name(&self) -> &'static str {
        "FLV (Flash Video)"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.duration = 0;
        self.delay = AV_NOPTS_VALUE;
        self.duration_offset = 0;
        self.filesize_offset = 0;
        self.final_filesize = 0;
        self.audio_par = None;
        self.video_par = None;
        self.data_par = None;
        self.framerate = 0.0;
        self.last_ts.clear();
        self.track_idx_map.clear();
        self.configured = false;

        let mut video_ctr = 0i32;
        let mut audio_ctr = 0i32;
        for i in 0..ctx.streams.len() {
            ctx.streams[i].time_base = AVRational::new(1, 1000);
            let par = ctx.streams[i].codecpar.clone();
            match par.codec_type {
                AVMEDIA_TYPE_VIDEO => {
                    if video_ctr > 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if video_codec_tag(par.codec_id).is_none() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if ctx.streams[i].avg_frame_rate.den != 0
                        && ctx.streams[i].avg_frame_rate.num != 0
                    {
                        self.framerate = f64::from(ctx.streams[i].avg_frame_rate.num)
                            / f64::from(ctx.streams[i].avg_frame_rate.den);
                    }
                    self.track_idx_map.push(video_ctr);
                    video_ctr += 1;
                    ctx.streams[i].codecpar.codec_tag = video_codec_tag(par.codec_id).unwrap_or(0);
                    if self.video_par.is_none() {
                        self.video_par = Some(ctx.streams[i].codecpar.clone());
                    }
                }
                AVMEDIA_TYPE_AUDIO => {
                    if audio_ctr > 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if get_audio_flags(&par).is_err() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.track_idx_map.push(audio_ctr);
                    audio_ctr += 1;
                    ctx.streams[i].codecpar.codec_tag = audio_codec_tag(par.codec_id).unwrap_or(0);
                    if self.audio_par.is_none() {
                        self.audio_par = Some(ctx.streams[i].codecpar.clone());
                    }
                }
                AVMEDIA_TYPE_DATA => {
                    if par.codec_id != AV_CODEC_ID_TEXT && par.codec_id != AV_CODEC_ID_NONE {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.track_idx_map.push(0);
                    self.data_par = Some(par.clone());
                }
                AVMEDIA_TYPE_SUBTITLE => {
                    if par.codec_id != AV_CODEC_ID_TEXT {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.track_idx_map.push(0);
                    self.data_par = Some(par.clone());
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }
            self.last_ts.push(-1);
        }

        io.avio_write(b"FLV")?;
        write_u8(io, 1)?;
        let flags = if self.audio_par.is_some() {
            FLV_HEADER_FLAG_HASAUDIO
        } else {
            0
        } | if self.video_par.is_some() {
            FLV_HEADER_FLAG_HASVIDEO
        } else {
            0
        };
        write_u8(io, flags)?;
        write_u32be(io, 9)?;
        write_u32be(io, 0)?; // PreviousTagSize0

        if self.flags & FLV_NO_METADATA == 0 {
            self.write_metadata(ctx, io, 0);
        }

        for i in 0..ctx.streams.len() {
            self.write_codec_header(ctx, io, i, 0)?;
        }

        self.datastart_offset = io.avio_tell();
        self.configured = true;
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let si = pkt.stream_index as usize;
        if si >= ctx.streams.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let par = ctx.streams[si].codecpar.clone();
        let mut par = par;
        let mut pts = pkt.pts;
        let mut dts = pkt.dts;
        if pkt.time_base.num != 0
            && pkt.time_base.den != 0
            && (pkt.time_base.num != 1 || pkt.time_base.den != 1000)
        {
            if pts != AV_NOPTS_VALUE {
                pts = av_rescale_q(pts, pkt.time_base, AVRational::new(1, 1000));
            }
            if dts != AV_NOPTS_VALUE {
                dts = av_rescale_q(dts, pkt.time_base, AVRational::new(1, 1000));
            }
        }
        // A new extradata side data triggers a fresh codec header tag.
        if let Some((_, side)) = pkt
            .side_data
            .iter()
            .find(|(t, _)| *t == crate::demux::AV_PKT_DATA_NEW_EXTRADATA)
        {
            if ctx.streams[si].codecpar.extradata.as_slice() != side.as_slice() {
                ctx.streams[si].codecpar.extradata = side.clone();
                par.extradata = side.clone();
                self.write_codec_header(ctx, io, si, dts)?;
            }
        }
        if self.delay == AV_NOPTS_VALUE {
            self.delay = -dts;
        }
        if dts < -self.delay {
            return Err(-22);
        }
        let frametype = if pkt.flags & pkt_flag::KEY != 0 {
            FLV_FRAME_KEY
        } else {
            FLV_FRAME_INTER
        };
        let ts = dts;

        if matches!(
            par.codec_id,
            AV_CODEC_ID_H264
                | AV_CODEC_ID_MPEG4
                | AV_CODEC_ID_HEVC
                | AV_CODEC_ID_AV1
                | AV_CODEC_ID_VP9
                | AV_CODEC_ID_VVC
        ) && pts == AV_NOPTS_VALUE
        {
            return Err(-22);
        }

        let mut body: Vec<u8> = Vec::new();
        match par.codec_type {
            AVMEDIA_TYPE_VIDEO => {
                let tag = video_codec_tag(par.codec_id).ok_or(AVERROR_INVALIDDATA)?;
                body.push(tag as u8 | frametype);
                match par.codec_id {
                    AV_CODEC_ID_VP6 => body.push(0),
                    AV_CODEC_ID_VP6F | AV_CODEC_ID_VP6A => {
                        if !par.extradata.is_empty() {
                            body.push(par.extradata[0]);
                        } else {
                            let w = (16 - par.width.rem_euclid(16)) & 0xf;
                            let h = (16 - par.height.rem_euclid(16)) & 0xf;
                            body.push(((w << 4) | h) as u8);
                        }
                    }
                    AV_CODEC_ID_H264 | AV_CODEC_ID_MPEG4 => {
                        // Convert Annex-B to AVCC when extradata is not avcC.
                        let data = if !par.extradata.is_empty() && par.extradata[0] != 1 {
                            annexb_to_mp4(pkt.data()).ok_or(AVERROR_INVALIDDATA)?
                        } else {
                            pkt.data().to_vec()
                        };
                        body.push(PACKET_TYPE_CODED_FRAMES); // AVC NALU
                        let cts = if pts == AV_NOPTS_VALUE || dts == AV_NOPTS_VALUE {
                            0
                        } else {
                            pts.wrapping_sub(dts)
                        };
                        body.extend_from_slice(&(cts as u32).to_be_bytes()[1..]);
                        body.extend_from_slice(&data);
                    }
                    _ => body.extend_from_slice(pkt.data()),
                }
            }
            AVMEDIA_TYPE_AUDIO => {
                let flags = get_audio_flags(&par)?;
                body.push(flags);
                if par.codec_id == AV_CODEC_ID_AAC {
                    // ADTS input is rejected (use the aac_adtstoasc BSF).
                    if pkt.size() > 2
                        && (u16::from_be_bytes([pkt.data()[0], pkt.data()[1]]) & 0xfff0) == 0xfff0
                        && ctx.streams[si].nb_frames == 0
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    body.push(AUDIO_PACKET_TYPE_CODED_FRAMES); // AAC raw
                }
                body.extend_from_slice(pkt.data());
            }
            AVMEDIA_TYPE_SUBTITLE | AVMEDIA_TYPE_DATA => {
                if par.codec_id == AV_CODEC_ID_TEXT {
                    let text = String::from_utf8_lossy(pkt.data());
                    body.push(amft::STRING);
                    amf::put_string(&mut body, "onTextData");
                    body.push(amft::MIXEDARRAY);
                    body.extend_from_slice(&2u32.to_be_bytes());
                    amf::put_string(&mut body, "type");
                    body.push(amft::STRING);
                    amf::put_string(&mut body, "Text");
                    amf::put_string(&mut body, "text");
                    body.push(amft::STRING);
                    amf::put_string(&mut body, &text);
                    amf::put_string(&mut body, "");
                    body.push(AMF_END_OF_OBJECT);
                } else {
                    body.extend_from_slice(pkt.data());
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        let tag_type = match par.codec_type {
            AVMEDIA_TYPE_VIDEO => FLV_TAG_TYPE_VIDEO,
            AVMEDIA_TYPE_AUDIO => FLV_TAG_TYPE_AUDIO,
            _ => FLV_TAG_TYPE_META,
        };
        write_tag(io, tag_type, ts, &body)?;

        if par.codec_type == AVMEDIA_TYPE_VIDEO || par.codec_type == AVMEDIA_TYPE_AUDIO {
            let dur_end = if pts == AV_NOPTS_VALUE {
                AV_NOPTS_VALUE
            } else {
                pts.saturating_add(self.delay).saturating_add(pkt.duration)
            };
            if dur_end != AV_NOPTS_VALUE && dur_end > self.duration {
                self.duration = dur_end;
            }
            if self.last_ts[si] < ts {
                self.last_ts[si] = ts;
            }
        }
        Ok(())
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if self.flags & FLV_NO_SEQUENCE_END == 0 {
            for (i, st) in ctx.streams.iter().enumerate() {
                if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO
                    && matches!(st.codecpar.codec_id, AV_CODEC_ID_H264 | AV_CODEC_ID_MPEG4)
                {
                    let ts = self.last_ts.get(i).copied().unwrap_or(-1);
                    put_eos_tag(io, ts, st.codecpar.codec_id)?;
                }
            }
        }
        self.final_filesize = io.avio_tell();
        io.avio_flush()?;
        Ok(())
    }
}

/// Patch the metadata placeholders written by [`FlvMuxer`] into the final
/// output buffer (upstream does this by seeking; `AvioWrite` cannot seek).
/// Must be called after `write_trailer`.
pub fn finish_buffer(buf: &mut [u8], mux: &FlvMuxer) {
    fn patch_double(buf: &mut [u8], offset: i64, value: f64) {
        if offset <= 0 {
            return;
        }
        let o = offset as usize;
        if o + 9 <= buf.len() {
            buf[o] = amft::NUMBER;
            buf[o + 1..o + 9].copy_from_slice(&value.to_bits().to_be_bytes());
        }
    }
    patch_double(buf, mux.duration_offset, mux.duration as f64 / 1000.0);
    patch_double(buf, mux.filesize_offset, mux.final_filesize as f64);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::FlvDemuxer;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::InputFormat;
    use rustmpeg_util::AVERROR_EOF;

    fn ctx_with_streams() -> AVFormatContext {
        let mut ctx = AVFormatContext::new("out.flv");
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_H264;
            st.codecpar.width = 64;
            st.codecpar.height = 48;
            st.codecpar.extradata = vec![0x01, 0x42, 0xC0, 0x0A];
            st.avg_frame_rate = AVRational::new(10, 1);
        }
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_AAC;
            st.codecpar.sample_rate = 44100;
            st.codecpar.ch_layout = crate::demux::default_channel_layout(1);
            st.codecpar.extradata = vec![0x12, 0x08];
        }
        ctx
    }

    #[test]
    fn mux_header_layout() {
        let mut ctx = ctx_with_streams();
        let mut mux = FlvMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let bytes = io.into_bytes();
        assert_eq!(&bytes[0..3], b"FLV");
        assert_eq!(bytes[3], 1);
        assert_eq!(bytes[4], 0x05); // audio + video
        assert_eq!(
            u32::from_be_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]),
            9
        );
        assert_eq!(&bytes[9..13], &[0, 0, 0, 0]);
        assert_eq!(bytes[13], FLV_TAG_TYPE_META);
    }

    #[test]
    fn mux_then_demux_roundtrip_aac_h264() {
        let mut ctx = ctx_with_streams();
        let mut mux = FlvMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let mut v = AVPacket::new(&[0u8; 32]);
        v.stream_index = 0;
        v.pts = 40;
        v.dts = 0;
        v.duration = 100;
        v.flags = pkt_flag::KEY;
        v.time_base = AVRational::new(1, 1000);
        mux.write_packet(&mut ctx, &mut io, &v).unwrap();
        let mut a = AVPacket::new(&[0x11u8; 16]);
        a.stream_index = 1;
        a.pts = 23;
        a.dts = 23;
        a.duration = 23;
        a.time_base = AVRational::new(1, 1000);
        mux.write_packet(&mut ctx, &mut io, &a).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        finish_buffer(&mut bytes, &mux);

        let mut d = FlvDemuxer::new();
        let mut dctx = AVFormatContext::new("mem.flv");
        let mut dio = MemoryIo::from_slice(&bytes);
        d.read_header(&mut dctx, &mut dio).unwrap();
        let p1 = d.read_packet(&mut dctx, &mut dio).unwrap();
        assert_eq!(p1.stream_index, 0);
        assert_eq!(p1.dts, 0);
        assert_eq!(p1.pts, 40);
        assert_eq!(p1.size(), 32);
        let p2 = d.read_packet(&mut dctx, &mut dio).unwrap();
        assert_eq!(p2.stream_index, 1);
        assert_eq!(p2.dts, 23);
        assert_eq!(p2.size(), 16);
        assert_eq!(d.read_packet(&mut dctx, &mut dio).unwrap_err(), AVERROR_EOF);
        // The EOS tag is not emitted as a packet.
        assert_eq!(dctx.streams.len(), 2);
        assert_eq!(dctx.streams[0].codecpar.codec_id, AV_CODEC_ID_H264);
        assert_eq!(
            dctx.streams[0].codecpar.extradata,
            vec![0x01, 0x42, 0xC0, 0x0A]
        );
        assert_eq!(dctx.streams[1].codecpar.codec_id, AV_CODEC_ID_AAC);
        assert_eq!(dctx.streams[1].codecpar.extradata, vec![0x12, 0x08]);
        // onMetaData codec ids come from the muxer's codec tag table.
        assert_eq!(d.metadata().videocodecid, Some(7.0));
        assert_eq!(d.metadata().audiocodecid, Some(10.0));
        assert_eq!(d.metadata().audiosamplerate, Some(44100.0));
    }

    #[test]
    fn annexb_conversion() {
        let data = [0, 0, 0, 1, 0x67, 0xAA, 0, 0, 1, 0x68, 0xBB, 0xCC];
        let out = annexb_to_mp4(&data).unwrap();
        assert_eq!(&out[0..4], &2u32.to_be_bytes());
        assert_eq!(&out[4..6], &[0x67, 0xAA]);
        assert_eq!(&out[6..10], &3u32.to_be_bytes());
        assert_eq!(&out[10..13], &[0x68, 0xBB, 0xCC]);
        assert_eq!(annexb_to_mp4(&[1, 2, 3]), None);
    }

    #[test]
    fn audio_flags_match_upstream() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
        assert_eq!(get_audio_flags(&par).unwrap(), 0xaf);
        par.codec_id = AV_CODEC_ID_MP3;
        par.sample_rate = 44100;
        par.bits_per_coded_sample = 16;
        par.ch_layout = crate::demux::default_channel_layout(1);
        assert_eq!(get_audio_flags(&par).unwrap(), 0x2e);
        par.sample_rate = 48000;
        assert_eq!(get_audio_flags(&par).unwrap(), 0x2e);
        par.codec_id = AV_CODEC_ID_AAC;
        par.sample_rate = 12345;
        assert_eq!(get_audio_flags(&par).unwrap(), 0xaf);
    }
}
