//! DXA demuxer - port of `libavformat/dxa.c` (`ff_dxa_demuxer`), FFmpeg
//! release/9.1.
//!
//! File layout (all big-endian integers):
//!
//! ```text
//! 0   u32  'DEXA' magic (read little-endian)
//! 4   u8   flags (0x80 interlaced, 0x40 double height - either halves the height)
//! 5   u16  frame count (must be non-zero)
//! 7   i32  frame duration: > 0  -> milliseconds
//!                         < 0  -> 1/100000 s units
//!                         == 0 -> fixed 10 fps
//! 11  u16  width
//! 13  u16  height
//! 15  u32  'WAVE' (little-endian) when a WAV audio stream follows
//! ```
//!
//! With audio, the WAV chunk is embedded right after the DXA header: a
//! big-endian data size, 16 skipped bytes, the `fmt ` chunk size and body,
//! then the `data` chunk header. The video chunks live at `vidpos` and are
//! `FRAM` frames (9-byte header, big-endian payload size at offset 5), `NULL`
//! frames (4-byte tag) or `CMAP` palette chunks (772 bytes, prefixed to the
//! next frame packet). Audio packets are returned alternately with the video
//! packets, `bpc` bytes at a time.
//!
//! `ff_get_wav_header` (libavformat/riffdec.c) is ported for the
//! little-endian path DXA uses, including WAVEFORMATEXTENSIBLE. The codec-tag
//! table is `ff_codec_wav_tags` from riff.c; the subformat GUID table
//! (`ff_codec_wav_guids`) is not carried over, so unknown extensible
//! subformats map to `AV_CODEC_ID_NONE` like upstream does for unknown GUIDs.
//! `compute_bitrate()`'s ADPCM cases need codec-level frame durations and
//! return 0 here (the PCM cases are complete).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag};

use crate::pcm::av_get_packet;

/// `DXA_EXTRA_SIZE` (dxa.c).
const DXA_EXTRA_SIZE: usize = 9;
/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;
/// `AV_TIME_BASE`.
const AV_TIME_BASE: i64 = 1_000_000;

/// `MKTAG('W','A','V','E')`.
const WAVE_TAG: u32 = mktag(b'W', b'A', b'V', b'E') as u32;
/// `MKTAG('d','a','t','a')`.
const DATA_TAG: u32 = mktag(b'd', b'a', b't', b'a') as u32;
/// `MKTAG('N','U','L','L')`.
const NULL_TAG: u32 = mktag(b'N', b'U', b'L', b'L') as u32;
/// `MKTAG('C','M','A','P')`.
const CMAP_TAG: u32 = mktag(b'C', b'M', b'A', b'P') as u32;
/// `MKTAG('F','R','A','M')`.
const FRAM_TAG: u32 = mktag(b'F', b'R', b'A', b'M') as u32;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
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

/// `ffio_read_size` (aviobuf.c): fill the buffer or fail with
/// `AVERROR_INVALIDDATA`.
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

/// `ff_get_extradata` (utils.c): exact read into a fresh extradata buffer.
fn ff_get_extradata(io: &mut dyn AvioRead, size: usize) -> Result<Vec<u8>, i32> {
    let mut extra = vec![0u8; size];
    let mut filled = 0usize;
    while filled < size {
        match io.avio_read(&mut extra[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => {
                if filled == 0 {
                    return Err(e);
                }
                break;
            }
        }
    }
    if filled != size {
        // Upstream frees the buffer and returns the read result (EOF for a
        // plain short read).
        return Err(AVERROR_EOF);
    }
    Ok(extra)
}

/// `avpriv_set_pts_info`: reduce `num/den` bounded by `INT_MAX`; invalid
/// values leave the stream time base unchanged.
fn set_pts_info(st: &mut AVStream, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n as i32, d as i32);
    }
}

/// `ff_get_pcm_codec_id` (libavformat/utils.c).
fn get_pcm_codec_id(bps_in: i32, flt: bool, be: bool, sflags: i32) -> i32 {
    if bps_in <= 0 || bps_in > 64 {
        return AV_CODEC_ID_NONE;
    }
    if flt {
        return match bps_in {
            32 if be => AV_CODEC_ID_PCM_F32BE,
            32 => AV_CODEC_ID_PCM_F32LE,
            64 if be => AV_CODEC_ID_PCM_F64BE,
            64 => AV_CODEC_ID_PCM_F64LE,
            _ => AV_CODEC_ID_NONE,
        };
    }
    let bps = (bps_in + 7) >> 3;
    if sflags & (1 << (bps - 1)) != 0 {
        return match bps {
            1 => AV_CODEC_ID_PCM_S8,
            2 if be => AV_CODEC_ID_PCM_S16BE,
            2 => AV_CODEC_ID_PCM_S16LE,
            3 if be => AV_CODEC_ID_PCM_S24BE,
            3 => AV_CODEC_ID_PCM_S24LE,
            4 if be => AV_CODEC_ID_PCM_S32BE,
            4 => AV_CODEC_ID_PCM_S32LE,
            8 if be => AV_CODEC_ID_PCM_S64BE,
            8 => AV_CODEC_ID_PCM_S64LE,
            _ => AV_CODEC_ID_NONE,
        };
    }
    AV_CODEC_ID_NONE
}

/// `ff_codec_wav_tags` (libavformat/riff.c): tag -> codec, first match wins.
const WAV_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_PCM_S16LE, 0x0001),
    (AV_CODEC_ID_PCM_U8, 0x0001),
    (AV_CODEC_ID_PCM_S24LE, 0x0001),
    (AV_CODEC_ID_PCM_S32LE, 0x0001),
    (AV_CODEC_ID_PCM_S64LE, 0x0001),
    (AV_CODEC_ID_ADPCM_MS, 0x0002),
    (AV_CODEC_ID_PCM_F32LE, 0x0003),
    (AV_CODEC_ID_PCM_F64LE, 0x0003),
    (AV_CODEC_ID_PCM_ALAW, 0x0006),
    (AV_CODEC_ID_PCM_MULAW, 0x0007),
    (AV_CODEC_ID_WMAVOICE, 0x000A),
    (AV_CODEC_ID_ADPCM_IMA_OKI, 0x0010),
    (AV_CODEC_ID_ADPCM_IMA_WAV, 0x0011),
    (AV_CODEC_ID_ADPCM_ZORK, 0x0011),
    (AV_CODEC_ID_ADPCM_IMA_OKI, 0x0017),
    (AV_CODEC_ID_ADPCM_YAMAHA, 0x0020),
    (AV_CODEC_ID_TRUESPEECH, 0x0022),
    (AV_CODEC_ID_GSM_MS, 0x0031),
    (AV_CODEC_ID_GSM_MS, 0x0032),
    (AV_CODEC_ID_AMR_NB, 0x0038),
    (AV_CODEC_ID_G723_1, 0x0042),
    (AV_CODEC_ID_ADPCM_G726, 0x0045),
    (AV_CODEC_ID_ADPCM_G726, 0x0014),
    (AV_CODEC_ID_ADPCM_G726, 0x0040),
    (AV_CODEC_ID_G728, 0x0041),
    (AV_CODEC_ID_MP2, 0x0050),
    (AV_CODEC_ID_MP3, 0x0055),
    (AV_CODEC_ID_AMR_NB, 0x0057),
    (AV_CODEC_ID_AMR_WB, 0x0058),
    (AV_CODEC_ID_ADPCM_IMA_DK4, 0x0061),
    (AV_CODEC_ID_ADPCM_IMA_DK3, 0x0062),
    (AV_CODEC_ID_ADPCM_G726, 0x0064),
    (AV_CODEC_ID_ADPCM_IMA_XBOX, 0x0069),
    (AV_CODEC_ID_METASOUND, 0x0075),
    (AV_CODEC_ID_G729, 0x0083),
    (AV_CODEC_ID_AAC, 0x00ff),
    (AV_CODEC_ID_ADPCM_RHETOREX, 0x0100),
    (AV_CODEC_ID_G723_1, 0x0111),
    (AV_CODEC_ID_ADPCM_SANYO, 0x0125),
    (AV_CODEC_ID_SIPR, 0x0130),
    (AV_CODEC_ID_ACELP_KELVIN, 0x0135),
    (AV_CODEC_ID_WMAV1, 0x0160),
    (AV_CODEC_ID_WMAV2, 0x0161),
    (AV_CODEC_ID_WMAPRO, 0x0162),
    (AV_CODEC_ID_WMALOSSLESS, 0x0163),
    (AV_CODEC_ID_XMA1, 0x0165),
    (AV_CODEC_ID_XMA2, 0x0166),
    (AV_CODEC_ID_FTR, 0x0180),
    (AV_CODEC_ID_ADPCM_CT, 0x0200),
    (AV_CODEC_ID_DVAUDIO, 0x0215),
    (AV_CODEC_ID_DVAUDIO, 0x0216),
    (AV_CODEC_ID_ATRAC3, 0x0270),
    (AV_CODEC_ID_MSNSIREN, 0x028E),
    (AV_CODEC_ID_ADPCM_G722, 0x028F),
    (AV_CODEC_ID_MISC4, 0x0350),
    (AV_CODEC_ID_ADPCM_IMA_CITRIX, 0x0400),
    (AV_CODEC_ID_IMC, 0x0401),
    (AV_CODEC_ID_IAC, 0x0402),
    (AV_CODEC_ID_ON2AVC, 0x0500),
    (AV_CODEC_ID_ON2AVC, 0x0501),
    (AV_CODEC_ID_GSM_MS, 0x1500),
    (AV_CODEC_ID_TRUESPEECH, 0x1501),
    (AV_CODEC_ID_AAC, 0x1600),
    (AV_CODEC_ID_AAC_LATM, 0x1602),
    (AV_CODEC_ID_AAC, 0x1610),
    (AV_CODEC_ID_AC3, 0x2000),
    (AV_CODEC_ID_EAC3, 0x2000),
    (AV_CODEC_ID_DTS, 0x2001),
    (AV_CODEC_ID_SONIC, 0x2048),
    (AV_CODEC_ID_SONIC_LS, 0x2048),
    (AV_CODEC_ID_G729, 0x2222),
    (AV_CODEC_ID_PCM_MULAW, 0x6c75),
    (AV_CODEC_ID_AAC, 0x706d),
    (AV_CODEC_ID_AAC, 0x4143),
    (AV_CODEC_ID_FTR, 0x4180),
    (AV_CODEC_ID_XAN_DPCM, 0x594a),
    (AV_CODEC_ID_G729, 0x729A),
    (AV_CODEC_ID_FTR, 0x8180),
    (AV_CODEC_ID_G723_1, 0xA100),
    (AV_CODEC_ID_AAC, 0xA106),
    (AV_CODEC_ID_SPEEX, 0xA109),
    (AV_CODEC_ID_G728, 0xCD02),
    (AV_CODEC_ID_FLAC, 0xF1AC),
    (AV_CODEC_ID_OPUS, 0x704F),
    (AV_CODEC_ID_DFPWM, 0xFFFE),
];

/// `ff_codec_get_id(tags, tag)`.
fn codec_get_id(tags: &[(i32, u32)], tag: u32) -> i32 {
    tags.iter()
        .find(|(_, t)| *t == tag)
        .map_or(AV_CODEC_ID_NONE, |(id, _)| *id)
}

/// `ff_wav_codec_get_id`.
fn wav_codec_get_id(tag: u32, bps: i32) -> i32 {
    let id = codec_get_id(WAV_TAGS, tag);
    if id <= 0 {
        return id;
    }
    if id == AV_CODEC_ID_PCM_S16LE {
        get_pcm_codec_id(bps, false, false, !1)
    } else if id == AV_CODEC_ID_PCM_F32LE {
        get_pcm_codec_id(bps, true, false, 0)
    } else if id == AV_CODEC_ID_ADPCM_IMA_WAV && bps == 8 {
        AV_CODEC_ID_ADPCM_ZORK
    } else {
        id
    }
}

/// `compute_bitrate` (riffdec.c): PCM cases only (see module docs).
fn compute_bitrate(par: &AVCodecParameters) -> i64 {
    if par.sample_rate <= 0 || par.block_align <= 0 || par.ch_layout.nb_channels <= 0 {
        return 0;
    }
    match par.codec_id {
        AV_CODEC_ID_PCM_S8
        | AV_CODEC_ID_PCM_U8
        | AV_CODEC_ID_PCM_S16LE
        | AV_CODEC_ID_PCM_S16BE
        | AV_CODEC_ID_PCM_U16LE
        | AV_CODEC_ID_PCM_U16BE
        | AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S24BE
        | AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_S64LE
        | AV_CODEC_ID_PCM_F32LE
        | AV_CODEC_ID_PCM_F64LE
        | AV_CODEC_ID_PCM_ALAW
        | AV_CODEC_ID_PCM_MULAW => {
            let block_align =
                ((par.bits_per_coded_sample + 7) / 8) * par.ch_layout.nb_channels;
            if par.block_align != block_align {
                return 0;
            }
            i64::from(par.sample_rate) * i64::from(block_align) * 8
        }
        _ => 0,
    }
}

/// `ff_get_wav_header` (riffdec.c), little-endian path (DXA passes
/// `big_endian = 0`).
fn get_wav_header(
    io: &mut dyn AvioRead,
    par: &mut AVCodecParameters,
    mut size: i32,
) -> Result<(), i32> {
    if size < 14 {
        return Err(AVERROR_INVALIDDATA);
    }

    // av_channel_layout_uninit()
    par.ch_layout = ChannelLayout::default();
    par.codec_type = AVMEDIA_TYPE_AUDIO;

    let mut channels: i32 = 0;
    let mut bitrate: u64 = 0;

    let id = avio_rl16(io) as i32;
    if id != 0x0165 {
        channels = avio_rl16(io) as i32;
        par.sample_rate = avio_rl32(io) as i32;
        bitrate = u64::from(avio_rl32(io)) * 8;
        par.block_align = avio_rl16(io) as i32;
    }

    if size == 14 {
        par.bits_per_coded_sample = 8;
    } else {
        par.bits_per_coded_sample = avio_rl16(io) as i32;
    }

    if id == 0xFFFE {
        par.codec_tag = 0;
    } else {
        par.codec_tag = id as u32;
        par.codec_id = wav_codec_get_id(par.codec_tag, par.bits_per_coded_sample);
    }

    if size >= 18 && id != 0x0165 {
        let cb_size = avio_rl16(io) as i32; // cbSize
        size -= 18;
        let mut cb_size = cb_size.min(size);
        if cb_size >= 22 && id == 0xfffe {
            // parse_waveformatex(): wValidBitsPerSample, dwChannelMask, GUID.
            let bps = avio_rl16(io) as i32;
            if bps != 0 {
                par.bits_per_coded_sample = bps;
            }
            let mask = avio_rl32(io);
            par.ch_layout = ChannelLayout::from_mask(u64::from(mask));
            let mut subformat = [0u8; 16];
            ffio_read_size(io, &mut subformat)?;
            const AMBISONIC_BASE_GUID: [u8; 12] =
                [0x21, 0x07, 0xD3, 0x11, 0x86, 0x44, 0xC8, 0xC1, 0xCA, 0x00, 0x00, 0x00];
            const BROKEN_BASE_GUID: [u8; 12] =
                [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA];
            const MEDIASUBTYPE_BASE_GUID: [u8; 12] =
                [0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71];
            let base = &subformat[4..16];
            if base == AMBISONIC_BASE_GUID
                || base == BROKEN_BASE_GUID
                || base == MEDIASUBTYPE_BASE_GUID
            {
                par.codec_tag = u32::from_le_bytes([
                    subformat[0],
                    subformat[1],
                    subformat[2],
                    subformat[3],
                ]);
                par.codec_id = wav_codec_get_id(par.codec_tag, par.bits_per_coded_sample);
            } else {
                // ff_codec_guid_get_id(ff_codec_wav_guids, subformat): the GUID
                // table is not part of this crate; unknown stays NONE.
                par.codec_id = AV_CODEC_ID_NONE;
            }
            cb_size -= 22;
            size -= 22;
        } else if cb_size >= 12 && id == 0x1610 {
            // HEAACWAVEINFO
            let payload_type = avio_rl16(io) as i32;
            if payload_type == 3 {
                par.codec_id = AV_CODEC_ID_AAC_LATM;
            }
            avio_skip(io, 2); // wAudioProfileLevelIndication
            let struct_type = avio_rl16(io) as i32;
            if struct_type != 0 {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
            avio_skip(io, 2); // wReserved1
            avio_skip(io, 4); // dwReserved2
            cb_size -= 12;
            size -= 12;
        }
        if cb_size > 0 {
            par.extradata = ff_get_extradata(io, cb_size as usize)?;
            size -= cb_size;
        }
        // Garbage at the end of the chunk is skipped.
        if size > 0 {
            avio_skip(io, i64::from(size));
        }
    } else if id == 0x0165 && size >= 32 {
        // XMA1: the rest of the chunk is extradata.
        size -= 4;
        let extra = ff_get_extradata(io, size as usize)?;
        let nb_streams = extra
            .get(4..6)
            .map_or(0, |b| i32::from(u16::from_le_bytes([b[0], b[1]])));
        par.sample_rate = extra
            .get(12..16)
            .map_or(0, |b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i32);
        par.extradata = extra;
        channels = 0;
        bitrate = 0;
        if size < 8 + nb_streams * 20 {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..nb_streams {
            channels += i32::from(par.extradata[8 + i as usize * 20 + 17]);
        }
    }

    par.bit_rate = bitrate as i64;

    if par.sample_rate <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    if par.codec_id == AV_CODEC_ID_AAC_LATM {
        // Channels and sample_rate values are those prior to applying SBR
        // and/or PS.
        channels = 0;
        par.sample_rate = 0;
    }
    // override bits_per_coded_sample for G.726
    if par.codec_id == AV_CODEC_ID_ADPCM_G726 && par.sample_rate != 0 {
        par.bits_per_coded_sample = (par.bit_rate / i64::from(par.sample_rate)) as i32;
    }
    if par.codec_id == AV_CODEC_ID_ADPCM_RHETOREX && par.bits_per_coded_sample == 3 {
        par.sample_rate = (i64::from(par.sample_rate) * 3 / 4) as i32;
    }

    // ignore WAVEFORMATEXTENSIBLE layout if different from channel count
    if channels != par.ch_layout.nb_channels {
        par.ch_layout = ChannelLayout {
            mask: 0,
            nb_channels: channels,
        };
    }

    let expected = compute_bitrate(par);
    if expected != 0 && par.bit_rate / 8 != expected / 8 {
        par.bit_rate = expected;
    }
    Ok(())
}

/// DXA demuxer (`ff_dxa_demuxer`).
#[derive(Debug, Default)]
pub struct DxaDemuxer {
    frames: i32,
    has_sound: bool,
    bpc: i32,
    bytes_left: u32,
    wavpos: i64,
    vidpos: i64,
    readvid: bool,
}

impl DxaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for DxaDemuxer {
    /// `dxa_probe`.
    fn probe(&self, data: &[u8]) -> i32 {
        let b = |i: usize| data.get(i).copied().unwrap_or(0);
        if data.len() < 15 {
            return 0;
        }
        let w = u16::from_be_bytes([b(11), b(12)]);
        let h = u16::from_be_bytes([b(13), b(14)]);
        if b(0) == b'D' && b(1) == b'E' && b(2) == b'X' && b(3) == b'A' && w != 0 && w <= 2048 && h != 0 && h <= 2048 {
            AVPROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn name(&self) -> &'static str {
        "dxa"
    }

    fn long_name(&self) -> &'static str {
        "DXA"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        if avio_rl32(io) != mktag(b'D', b'E', b'X', b'A') as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let flags = avio_r8(io) as i32;
        self.frames = avio_rb16(io) as i32;
        if self.frames == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let fps = avio_rb32(io) as i32;
        let (mut num, mut den) = if fps > 0 {
            (fps, 1000)
        } else if fps < 0 && fps > i32::MIN {
            (-fps, 100000)
        } else {
            (1, 10)
        };

        let w = avio_rb16(io) as i32;
        let h = avio_rb16(io) as i32;
        self.has_sound = false;

        // Video stream first, like avformat_new_stream() in the C header.
        ctx.new_stream();

        if avio_rl32(io) == WAVE_TAG {
            self.has_sound = true;
            let size = avio_rb32(io);
            self.vidpos = io.avio_tell() + i64::from(size);
            avio_skip(io, 16);
            let fsize = avio_rl32(io) as i32;

            let ast = ctx.new_stream();
            get_wav_header(io, &mut ast.codecpar, fsize)?;
            if ctx.streams[1].codecpar.sample_rate > 0 {
                let rate = ctx.streams[1].codecpar.sample_rate as u32;
                set_pts_info(&mut ctx.streams[1], 1, rate);
            }

            // find 'data' chunk
            let mut data_size = fsize as u32;
            while io.avio_tell() < self.vidpos && !io.avio_eof() {
                let tag = avio_rl32(io);
                data_size = avio_rl32(io);
                if tag == DATA_TAG {
                    break;
                }
                avio_skip(io, i64::from(data_size));
            }

            let bpc = (i64::from(data_size) + i64::from(self.frames) - 1) / i64::from(self.frames);
            // C truncates the int64 quotient into an int, then checks the sign.
            self.bpc = bpc as i32;
            if self.bpc < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let block_align = ctx.streams[1].codecpar.block_align;
            if block_align != 0 {
                if self.bpc > i32::MAX.wrapping_sub(block_align).wrapping_add(1) {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.bpc = (self.bpc.wrapping_sub(1).wrapping_add(block_align) / block_align)
                    .wrapping_mul(block_align);
            }
            self.bytes_left = data_size;
            self.wavpos = io.avio_tell();
            let _ = io.avio_seek(self.vidpos, 0);
        }

        {
            let st = &mut ctx.streams[0];
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_DXA;
            st.codecpar.width = w;
            st.codecpar.height = h;
            let (n, d, _exact) = av_reduce(i64::from(den), i64::from(num), (1i64 << 31) - 1);
            // C passes &den as dst_num and &num as dst_den.
            den = n as i32;
            num = d as i32;
            set_pts_info(st, num as u32, den as u32);
            // flags & 0x80 = interlaced, flags & 0x40 = double height:
            // either way the true height is half.
            if flags & 0xC0 != 0 {
                st.codecpar.height >>= 1;
            }
        }
        self.readvid = !self.has_sound;
        self.vidpos = io.avio_tell();
        ctx.start_time = 0;
        ctx.duration = rustmpeg_util::av_rescale(
            i64::from(self.frames),
            AV_TIME_BASE * i64::from(num),
            i64::from(den),
        );
        ctx.format_name = "dxa".to_string();
        ctx.format_long_name = "DXA".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if !self.readvid && self.has_sound && self.bytes_left != 0 {
            self.readvid = true;
            let _ = io.avio_seek(self.wavpos, 0);
            let size = self.bytes_left.min(self.bpc as u32) as i32;
            let pkt = match av_get_packet(io, size) {
                Ok(p) if p.size() as i32 == size => p,
                _ => return Err(AVERROR_INVALIDDATA),
            };
            let mut pkt = pkt;
            pkt.stream_index = 1;
            pkt.time_base = ctx
                .streams
                .get(1)
                .map_or(AVRational::new(0, 1), |st| st.time_base);
            self.bytes_left = self.bytes_left.wrapping_sub(size as u32);
            self.wavpos = io.avio_tell();
            return Ok(pkt);
        }

        let _ = io.avio_seek(self.vidpos, 0);
        let mut pal = [0u8; 768 + 4];
        let mut pal_size = 0usize;
        let mut buf = [0u8; DXA_EXTRA_SIZE];

        while !io.avio_eof() && self.frames != 0 {
            match io.avio_read(&mut buf[..4]) {
                Ok(4) => {}
                Ok(_) => return Err(AVERROR_INVALIDDATA),
                Err(e) => return Err(e),
            }
            let tag = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
            match tag {
                NULL_TAG => {
                    let mut data = Vec::with_capacity(4 + pal_size);
                    data.extend_from_slice(&pal[..pal_size]);
                    data.extend_from_slice(&buf[..4]);
                    let mut pkt = AVPacket::new(&data);
                    pkt.stream_index = 0;
                    pkt.time_base = ctx.streams[0].time_base;
                    self.frames -= 1;
                    self.vidpos = io.avio_tell();
                    self.readvid = false;
                    return Ok(pkt);
                }
                CMAP_TAG => {
                    pal_size = 768 + 4;
                    pal[..4].copy_from_slice(&buf[..4]);
                    ffio_read_size(io, &mut pal[4..])?;
                }
                FRAM_TAG => {
                    match io.avio_read(&mut buf[4..]) {
                        Ok(n) if n == DXA_EXTRA_SIZE - 4 => {}
                        Ok(_) => return Err(AVERROR_INVALIDDATA),
                        Err(e) => return Err(e),
                    }
                    let size = u32::from_be_bytes([buf[5], buf[6], buf[7], buf[8]]);
                    if size > 0xFFFFFF {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut data = Vec::with_capacity(pal_size + DXA_EXTRA_SIZE + size as usize);
                    data.extend_from_slice(&pal[..pal_size]);
                    data.extend_from_slice(&buf);
                    let mut payload = vec![0u8; size as usize];
                    ffio_read_size(io, &mut payload)?;
                    data.extend_from_slice(&payload);
                    let mut pkt = AVPacket::new(&data);
                    pkt.stream_index = 0;
                    pkt.time_base = ctx.streams[0].time_base;
                    self.frames -= 1;
                    self.vidpos = io.avio_tell();
                    self.readvid = false;
                    return Ok(pkt);
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }
        }
        Err(AVERROR_EOF)
    }
}
