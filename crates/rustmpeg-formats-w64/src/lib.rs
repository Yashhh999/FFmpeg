//! Sony Wave64 (W64) demuxer & muxer - port of `libavformat/w64.c` (GUIDs),
//! `libavformat/wavdec.c` (`w64_probe`, `w64_read_header`, `wav_read_packet`,
//! `wav_read_seek`), `libavformat/wavenc.c` (`w64_write_header`,
//! `w64_write_trailer`), `libavformat/riffdec.c` (`ff_get_wav_header`),
//! `libavformat/riffenc.c` (`ff_put_wav_header`) and `libavformat/pcm.c`
//! (`ff_pcm_default_packet_size`, `ff_pcm_read_seek`).
//!
//! # Scope notes / deviations from the C plumbing
//!
//! - GUIDs: riff, wave, fmt, fact, data and summarylist are exactly the
//!   upstream byte arrays. All chunk sizes are 64-bit little endian and
//!   chunks are padded to 8-byte alignment (`FFALIGN(size, 8)`).
//! - `fmt` payload parsing is `ff_get_wav_header` (WAVEFORMAT /
//!   PCMWAVEFORMAT / WAVEFORMATEX / WAVEFORMATEXTENSIBLE). The 0x0165
//!   (XMA1) path is ported as well.
//! - `fact` is read on demux (`duration` = sample count when > 0) and
//!   written on mux for every codec whose tag is not 0x0001.
//! - Metadata: upstream's W64 demuxer only understands the `summarylist`
//!   GUID (UTF-16LE values, keys converted through `wav_metadata_conv` then
//!   `ff_riff_info_conv`). There is no `LIST`/`INFO` chunk in W64, and the
//!   W64 muxer writes no metadata at all. This port stores the summarylist
//!   dictionary on stream 0 because `AVFormatContext` here has no
//!   format-level metadata dictionary (same convention as the AU port).
//! - `AVIOContext` here is always seekable (`AvioRead` exposes `avio_seek`),
//!   so the demuxer always walks past the `data` chunk like upstream does on
//!   a seekable input.
//! - `AvioWrite` is write-only (no seek): the trailer's chunk-size / RIFF-size
//!   / fact-sample patches are applied by [`W64Muxer::patch_trailer`] on the
//!   finished byte buffer, mirroring upstream's `end_guid`/seek-back writes.
//! - Not represented in this port (no equivalent state in the local
//!   `AVStream`): `handle_stream_probing` (`request_probe`), `need_parsing =
//!   AVSTREAM_PARSE_FULL_RAW`, SPDIF probing (`set_spdif`), the SMV video
//!   stream and the XMA2 fourcc chunk of `wav_read_header`, and the `bext` /
//!   `ID3 ` / `cue ` chunks. The W64 demuxer itself only handles fmt / fact /
//!   data / summarylist, which is what is ported.
//! - `av_get_audio_frame_duration2` is ported for exact-bit-per-sample codecs,
//!   G.726 and the MP2/MP3/AC3 fixed durations (the codecs reachable from the
//!   PCM-focused WAV tag table); other compressed-codec durations return 0.
//! - The demuxer's `st->duration` is only set from a `fact` chunk, exactly
//!   like `w64_read_header` upstream. `ffprobe` additionally derives a
//!   duration from data size / bit rate in `avformat_find_stream_info`; that
//!   is not demuxer state and is not emulated here (tests check it from the
//!   packet sequence instead).
//! - A chunk size in a W64 file covers the 24-byte GUID+size header, and the
//!   muxer rounds every chunk up to 8 bytes. For a `data` chunk whose payload
//!   is not 8-byte aligned the padding is therefore counted as audio by the
//!   demuxer (verified against ffprobe: an odd-length payload yields a final
//!   packet including the pad bytes). This quirk is preserved.

#![forbid(unsafe_code)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::intreadwrite::{av_rl16, av_rl32, av_rl64, av_wl64};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational,
    AvRounding, av_gcd, av_rescale, av_rescale_rnd_raw,
};

/// `AVPROBE_SCORE_MAX` (avformat.h).
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

// ---------------------------------------------------------------------------
// GUIDs (libavformat/w64.c)
// ---------------------------------------------------------------------------

/// `ff_w64_guid_riff`.
pub const W64_GUID_RIFF: [u8; 16] = [
    b'r', b'i', b'f', b'f', 0x2E, 0x91, 0xCF, 0x11, 0xA5, 0xD6, 0x28, 0xDB, 0x04, 0xC1, 0x00, 0x00,
];

/// `ff_w64_guid_wave`.
pub const W64_GUID_WAVE: [u8; 16] = [
    b'w', b'a', b'v', b'e', 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A,
];

/// `ff_w64_guid_fmt`.
pub const W64_GUID_FMT: [u8; 16] = [
    b'f', b'm', b't', b' ', 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A,
];

/// `ff_w64_guid_fact`.
pub const W64_GUID_FACT: [u8; 16] = [
    b'f', b'a', b'c', b't', 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A,
];

/// `ff_w64_guid_data`.
pub const W64_GUID_DATA: [u8; 16] = [
    b'd', b'a', b't', b'a', 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A,
];

/// `ff_w64_guid_summarylist`.
pub const W64_GUID_SUMMARYLIST: [u8; 16] = [
    0xBC, 0x94, 0x5F, 0x92, 0x5A, 0x52, 0xD2, 0x11, 0x86, 0xDC, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A,
];

// ---------------------------------------------------------------------------
// WAV codec tags (ff_codec_wav_tags, libavformat/riff.c release/9.1)
// ---------------------------------------------------------------------------

/// `ff_codec_wav_tags` in upstream order (first match wins).
pub const WAV_TAGS: &[(i32, u32)] = &[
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
    (AV_CODEC_ID_AAC, 0x00FF),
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
    (AV_CODEC_ID_PCM_MULAW, 0x6C75),
    (AV_CODEC_ID_AAC, 0x706D),
    (AV_CODEC_ID_AAC, 0x4143),
    (AV_CODEC_ID_FTR, 0x4180),
    (AV_CODEC_ID_XAN_DPCM, 0x594A),
    (AV_CODEC_ID_G729, 0x729A),
    (AV_CODEC_ID_FTR, 0x8180),
    (AV_CODEC_ID_G723_1, 0xA100),
    (AV_CODEC_ID_AAC, 0xA106),
    (AV_CODEC_ID_SPEEX, 0xA109),
    (AV_CODEC_ID_G728, 0xCD02),
    (AV_CODEC_ID_FLAC, 0xF1AC),
    (AV_CODEC_ID_DFPWM, 0xFFFE),
    (
        AV_CODEC_ID_ADPCM_SWF,
        (((b'S' as u32) << 8) | (b'F' as u32)),
    ),
    (AV_CODEC_ID_VORBIS, (((b'V' as u32) << 8) | (b'o' as u32))),
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_codec_get_id(ff_codec_wav_tags, tag)`.
#[must_use]
pub fn wav_codec_get_id(tag: u32) -> i32 {
    for &(id, t) in WAV_TAGS {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if t == tag {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_codec_get_tag(ff_codec_wav_tags, codec_id)` (first codec match).
#[must_use]
pub fn wav_codec_get_tag(codec_id: i32) -> u32 {
    for &(id, t) in WAV_TAGS {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if id == codec_id {
            return t;
        }
    }
    0
}

/// `ff_get_pcm_codec_id(bps, flt, be, sflags)` (libavformat).
#[must_use]
pub fn ff_get_pcm_codec_id(bps_in: i32, flt: bool, be: bool, sflags: i32) -> i32 {
    if bps_in <= 0 || bps_in > 64 {
        return AV_CODEC_ID_NONE;
    }
    if flt {
        return match bps_in {
            32 => {
                if be {
                    AV_CODEC_ID_PCM_F32BE
                } else {
                    AV_CODEC_ID_PCM_F32LE
                }
            }
            64 => {
                if be {
                    AV_CODEC_ID_PCM_F64BE
                } else {
                    AV_CODEC_ID_PCM_F64LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        };
    }
    let bps = (bps_in + 7) >> 3;
    if sflags & (1 << (bps - 1)) != 0 {
        return match bps {
            1 => AV_CODEC_ID_PCM_S8,
            2 => {
                if be {
                    AV_CODEC_ID_PCM_S16BE
                } else {
                    AV_CODEC_ID_PCM_S16LE
                }
            }
            3 => {
                if be {
                    AV_CODEC_ID_PCM_S24BE
                } else {
                    AV_CODEC_ID_PCM_S24LE
                }
            }
            4 => {
                if be {
                    AV_CODEC_ID_PCM_S32BE
                } else {
                    AV_CODEC_ID_PCM_S32LE
                }
            }
            8 => {
                if be {
                    AV_CODEC_ID_PCM_S64BE
                } else {
                    AV_CODEC_ID_PCM_S64LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        };
    }
    match bps {
        1 => AV_CODEC_ID_PCM_U8,
        2 => {
            if be {
                AV_CODEC_ID_PCM_U16BE
            } else {
                AV_CODEC_ID_PCM_U16LE
            }
        }
        3 => {
            if be {
                AV_CODEC_ID_PCM_U24BE
            } else {
                AV_CODEC_ID_PCM_U24LE
            }
        }
        4 => {
            if be {
                AV_CODEC_ID_PCM_U32BE
            } else {
                AV_CODEC_ID_PCM_U32LE
            }
        }
        _ => AV_CODEC_ID_NONE,
    }
}

/// `ff_wav_codec_get_id(tag, bps)` (riffdec.c): tag lookup + PCM bit-depth
/// refinement.
#[must_use]
pub fn ff_wav_codec_get_id(tag: u32, bps: i32) -> i32 {
    let id = wav_codec_get_id(tag);
    if id <= 0 {
        return id;
    }
    if id == AV_CODEC_ID_PCM_S16LE {
        ff_get_pcm_codec_id(bps, false, false, !1)
    } else if id == AV_CODEC_ID_PCM_F32LE {
        ff_get_pcm_codec_id(bps, true, false, 0)
    } else if id == AV_CODEC_ID_ADPCM_IMA_WAV && bps == 8 {
        AV_CODEC_ID_ADPCM_ZORK
    } else {
        id
    }
}

// ---------------------------------------------------------------------------
// av_get_exact_bits_per_sample / av_get_bits_per_sample (libavcodec/utils.c)
// ---------------------------------------------------------------------------

/// `av_get_exact_bits_per_sample` (full upstream switch).
#[must_use]
pub fn exact_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_DFPWM => 1,
        AV_CODEC_ID_8SVX_EXP
        | AV_CODEC_ID_8SVX_FIB
        | AV_CODEC_ID_ADPCM_ARGO
        | AV_CODEC_ID_ADPCM_CT
        | AV_CODEC_ID_ADPCM_IMA_ALP
        | AV_CODEC_ID_ADPCM_IMA_AMV
        | AV_CODEC_ID_ADPCM_IMA_APC
        | AV_CODEC_ID_ADPCM_IMA_APM
        | AV_CODEC_ID_ADPCM_IMA_EA_SEAD
        | AV_CODEC_ID_ADPCM_IMA_MAGIX
        | AV_CODEC_ID_ADPCM_IMA_OKI
        | AV_CODEC_ID_ADPCM_IMA_WS
        | AV_CODEC_ID_ADPCM_IMA_SSI
        | AV_CODEC_ID_ADPCM_G722
        | AV_CODEC_ID_ADPCM_YAMAHA
        | AV_CODEC_ID_ADPCM_AICA
        | AV_CODEC_ID_ADPCM_RHETOREX => 4,
        AV_CODEC_ID_DSD_LSBF
        | AV_CODEC_ID_DSD_MSBF
        | AV_CODEC_ID_DSD_LSBF_PLANAR
        | AV_CODEC_ID_DSD_MSBF_PLANAR
        | AV_CODEC_ID_PCM_ALAW
        | AV_CODEC_ID_PCM_MULAW
        | AV_CODEC_ID_PCM_VIDC
        | AV_CODEC_ID_PCM_S8
        | AV_CODEC_ID_PCM_S8_PLANAR
        | AV_CODEC_ID_PCM_SGA
        | AV_CODEC_ID_PCM_U8
        | AV_CODEC_ID_SDX2_DPCM
        | AV_CODEC_ID_CBD2_DPCM
        | AV_CODEC_ID_DERF_DPCM
        | AV_CODEC_ID_WADY_DPCM
        | AV_CODEC_ID_ADPCM_CIRCUS => 8,
        AV_CODEC_ID_PCM_S16BE
        | AV_CODEC_ID_PCM_S16BE_PLANAR
        | AV_CODEC_ID_PCM_S16LE
        | AV_CODEC_ID_PCM_S16LE_PLANAR
        | AV_CODEC_ID_PCM_U16BE
        | AV_CODEC_ID_PCM_U16LE => 16,
        AV_CODEC_ID_PCM_S24DAUD
        | AV_CODEC_ID_PCM_S24BE
        | AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S24LE_PLANAR
        | AV_CODEC_ID_PCM_U24BE
        | AV_CODEC_ID_PCM_U24LE => 24,
        AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_S32LE_PLANAR
        | AV_CODEC_ID_PCM_U32BE
        | AV_CODEC_ID_PCM_U32LE
        | AV_CODEC_ID_PCM_F32BE
        | AV_CODEC_ID_PCM_F32LE
        | AV_CODEC_ID_PCM_F24LE
        | AV_CODEC_ID_PCM_F16LE => 32,
        AV_CODEC_ID_PCM_F64BE
        | AV_CODEC_ID_PCM_F64LE
        | AV_CODEC_ID_PCM_S64BE
        | AV_CODEC_ID_PCM_S64LE => 64,
        _ => 0,
    }
}

/// `av_get_bits_per_sample`.
#[must_use]
pub fn bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_DFPWM => 1,
        AV_CODEC_ID_ADPCM_IMA_CITRIX | AV_CODEC_ID_ADPCM_SBPRO_2 | AV_CODEC_ID_G728 => 2,
        AV_CODEC_ID_ADPCM_SBPRO_3 => 3,
        AV_CODEC_ID_ADPCM_SBPRO_4
        | AV_CODEC_ID_ADPCM_IMA_WAV
        | AV_CODEC_ID_ADPCM_IMA_XBOX
        | AV_CODEC_ID_ADPCM_IMA_QT
        | AV_CODEC_ID_ADPCM_SWF
        | AV_CODEC_ID_ADPCM_MS => 4,
        _ => exact_bits_per_sample(codec_id),
    }
}

/// `av_get_audio_frame_duration2` subset used by W64: exact-bits codecs,
/// G.726 (`bits_per_coded_sample`) and the fixed MP2/MP3/AC3 durations.
#[must_use]
pub fn audio_frame_duration(par: &AVCodecParameters, frame_bytes: usize) -> i64 {
    let ch = par.ch_layout.nb_channels;
    let bps = exact_bits_per_sample(par.codec_id);
    if bps > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps < 32768 {
        return (frame_bytes as i64) * 8 / (i64::from(bps) * i64::from(ch));
    }
    match par.codec_id {
        AV_CODEC_ID_MP2 | AV_CODEC_ID_MUSEPACK7 => return 1152,
        AV_CODEC_ID_MP3 => return if par.sample_rate <= 24000 { 576 } else { 1152 },
        AV_CODEC_ID_AC3 => return 1536,
        _ => {}
    }
    let bps = par.bits_per_coded_sample;
    if frame_bytes > 0
        && bps > 0
        && (par.codec_id == AV_CODEC_ID_ADPCM_G726 || par.codec_id == AV_CODEC_ID_ADPCM_G726LE)
    {
        return (frame_bytes as i64) * 8 / i64::from(bps);
    }
    0
}

// ---------------------------------------------------------------------------
// IO helpers
// ---------------------------------------------------------------------------

/// Read until `buf` is full or EOF; returns the number of bytes read.
fn read_up_to(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut off = 0;
    while off < buf.len() {
        let n = io.avio_read(&mut buf[off..])?;
        if n == 0 {
            break;
        }
        off += n;
    }
    Ok(off)
}

/// `ffio_read_size`: full read or `AVERROR_INVALIDDATA`.
fn read_exact(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    if read_up_to(io, buf)? == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

fn read_rl16(io: &mut dyn AvioRead) -> Result<u16, i32> {
    let mut b = [0u8; 2];
    read_exact(io, &mut b)?;
    Ok(av_rl16(&b))
}

fn read_rl32(io: &mut dyn AvioRead) -> Result<u32, i32> {
    let mut b = [0u8; 4];
    read_exact(io, &mut b)?;
    Ok(av_rl32(&b))
}

fn read_rl64(io: &mut dyn AvioRead) -> Result<u64, i32> {
    let mut b = [0u8; 8];
    read_exact(io, &mut b)?;
    Ok(av_rl64(&b))
}

/// `avio_rl16` EOF semantics: missing bytes read as zero.
fn read_rl16_soft(io: &mut dyn AvioRead) -> Result<u16, i32> {
    let mut b = [0u8; 2];
    let _ = read_up_to(io, &mut b)?;
    Ok(av_rl16(&b))
}

/// `avio_skip`: `avio_seek(offset, SEEK_CUR)`, including negative offsets.
fn skip(io: &mut dyn AvioRead, n: i64) -> Result<(), i32> {
    io.avio_seek(n, 1).map(|_| ())
}

/// `FFALIGN(x, 8)` for the 64-bit chunk sizes.
fn align8(x: i64) -> i64 {
    x.wrapping_add(7) & !7
}

fn write_rl64(io: &mut dyn AvioWrite, v: u64) -> Result<(), i32> {
    let mut b = [0u8; 8];
    av_wl64(&mut b, v);
    io.avio_write(&b).map(|_| ())
}

fn push_rl16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn push_rl32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

// ---------------------------------------------------------------------------
// ff_get_wav_header (libavformat/riffdec.c)
// ---------------------------------------------------------------------------

const MEDIASUBTYPE_BASE_GUID: [u8; 12] = [
    0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const AMBISONIC_BASE_GUID: [u8; 12] = [
    0x21, 0x07, 0xD3, 0x11, 0x86, 0x44, 0xC8, 0xC1, 0xCA, 0x00, 0x00, 0x00,
];
const BROKEN_BASE_GUID: [u8; 12] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA,
];

/// `ff_codec_wav_guids` (riff.c).
pub const WAV_CODEC_GUIDS: &[(i32, [u8; 16])] = &[
    (
        AV_CODEC_ID_AC3,
        [
            0x2C, 0x80, 0x6D, 0xE0, 0x46, 0xDB, 0xCF, 0x11, 0xB4, 0xD1, 0x00, 0x80, 0x5F, 0x6C,
            0xBB, 0xEA,
        ],
    ),
    (
        AV_CODEC_ID_ATRAC3P,
        [
            0xBF, 0xAA, 0x23, 0xE9, 0x58, 0xCB, 0x71, 0x44, 0xA1, 0x19, 0xFF, 0xFA, 0x01, 0xE4,
            0xCE, 0x62,
        ],
    ),
    (
        AV_CODEC_ID_ATRAC9,
        [
            0xD2, 0x42, 0xE1, 0x47, 0xBA, 0x36, 0x8D, 0x4D, 0x88, 0xFC, 0x61, 0x65, 0x4F, 0x8C,
            0x83, 0x6C,
        ],
    ),
    (
        AV_CODEC_ID_EAC3,
        [
            0xAF, 0x87, 0xFB, 0xA7, 0x02, 0x2D, 0xFB, 0x42, 0xA4, 0xD4, 0x05, 0xCD, 0x93, 0x84,
            0x3B, 0xDD,
        ],
    ),
    (
        AV_CODEC_ID_MP2,
        [
            0x2B, 0x80, 0x6D, 0xE0, 0x46, 0xDB, 0xCF, 0x11, 0xB4, 0xD1, 0x00, 0x80, 0x5F, 0x6C,
            0xBB, 0xEA,
        ],
    ),
    (
        AV_CODEC_ID_ADPCM_AGM,
        [
            0x82, 0xEC, 0x1F, 0x6A, 0xCA, 0xDB, 0x19, 0x45, 0xBD, 0xE7, 0x56, 0xD3, 0xB3, 0xEF,
            0x98, 0x1D,
        ],
    ),
    (
        AV_CODEC_ID_DFPWM,
        [
            0x3A, 0xC1, 0xFA, 0x38, 0x81, 0x1D, 0x43, 0x61, 0xA4, 0x0D, 0xCE, 0x53, 0xCA, 0x60,
            0x7C, 0xD1,
        ],
    ),
];

/// `ff_codec_guid_get_id(ff_codec_wav_guids, guid)`.
#[must_use]
pub fn codec_guid_get_id(guid: &[u8; 16]) -> i32 {
    for (id, g) in WAV_CODEC_GUIDS {
        if g == guid {
            return *id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_get_codec_guid(id, ff_codec_wav_guids)`.
#[must_use]
pub fn codec_get_guid(codec_id: i32) -> Option<[u8; 16]> {
    WAV_CODEC_GUIDS
        .iter()
        .find(|(id, _)| *id == codec_id)
        .map(|(_, g)| *g)
}

/// `parse_waveformatex` (riffdec.c).
fn parse_waveformatex(io: &mut dyn AvioRead, par: &mut AVCodecParameters) -> Result<(), i32> {
    let bps = i32::from(read_rl16(io)?);
    if bps != 0 {
        par.bits_per_coded_sample = bps;
    }
    let mask = u64::from(read_rl32(io)?);
    if mask != 0 {
        par.ch_layout = ChannelLayout {
            mask,
            nb_channels: mask.count_ones() as i32,
        };
    }
    let mut subformat = [0u8; 16];
    read_exact(io, &mut subformat)?;
    let base = &subformat[4..16];
    if base == MEDIASUBTYPE_BASE_GUID || base == AMBISONIC_BASE_GUID || base == BROKEN_BASE_GUID {
        par.codec_tag =
            u32::from_le_bytes([subformat[0], subformat[1], subformat[2], subformat[3]]);
        par.codec_id = ff_wav_codec_get_id(par.codec_tag, par.bits_per_coded_sample);
    } else {
        par.codec_id = codec_guid_get_id(&subformat);
    }
    Ok(())
}

/// `compute_bitrate` (riffdec.c) - PCM list plus ADPCM-MS/IMA-WAV.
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
            let block_align = ((par.bits_per_coded_sample + 7) / 8) * par.ch_layout.nb_channels;
            if par.block_align != block_align {
                return 0;
            }
            i64::from(par.sample_rate) * i64::from(block_align) * 8
        }
        AV_CODEC_ID_ADPCM_MS | AV_CODEC_ID_ADPCM_IMA_WAV => {
            let frame_size = audio_frame_duration(par, par.block_align.max(0) as usize);
            if frame_size <= 0 {
                return 0;
            }
            8 * i64::from(par.sample_rate) * i64::from(par.block_align) / frame_size
        }
        _ => 0,
    }
}

/// `ff_get_wav_header` (riffdec.c), the non-RIFX path W64 always uses.
///
/// # Errors
///
/// Returns `AVERROR_INVALIDDATA` for a header shorter than 14 bytes, an
/// invalid sample rate or a truncated payload, and `AVERROR_PATCHWELCOME`
/// for an unsupported HEAACWAVEINFO structure.
pub fn get_wav_header(
    io: &mut dyn AvioRead,
    par: &mut AVCodecParameters,
    size_in: i32,
) -> Result<(), i32> {
    if size_in < 14 {
        return Err(AVERROR_INVALIDDATA);
    }
    // av_channel_layout_uninit(&par->ch_layout);
    par.ch_layout = ChannelLayout::default();
    par.codec_type = AVMEDIA_TYPE_AUDIO;

    let id = i32::from(read_rl16(io)?);
    let mut channels = 0i32;
    let mut bitrate: u64 = 0;
    if id != 0x0165 {
        channels = i32::from(read_rl16(io)?);
        par.sample_rate = read_rl32(io)? as i32;
        bitrate = u64::from(read_rl32(io)?) * 8;
        par.block_align = i32::from(read_rl16(io)?);
    }
    let mut size = size_in;
    if size == 14 {
        par.bits_per_coded_sample = 8;
    } else {
        par.bits_per_coded_sample = i32::from(read_rl16(io)?);
    }
    if id == 0xFFFE {
        par.codec_tag = 0;
    } else {
        par.codec_tag = id as u32;
        par.codec_id = ff_wav_codec_get_id(par.codec_tag, par.bits_per_coded_sample);
    }
    if size >= 18 && id != 0x0165 {
        let cb_size_raw = i32::from(read_rl16(io)?);
        size -= 18;
        let mut cb_size = cb_size_raw.min(size);
        if cb_size >= 22 && id == 0xFFFE {
            parse_waveformatex(io, par)?;
            cb_size -= 22;
            size -= 22;
        } else if cb_size >= 12 && id == 0x1610 {
            // HEAACWAVEINFO
            let w_payload_type = read_rl16(io)?;
            if w_payload_type == 3 {
                par.codec_id = AV_CODEC_ID_AAC_LATM;
            }
            skip(io, 2)?; // wAudioProfileLevelIndication
            let w_struct_type = read_rl16(io)?;
            if w_struct_type != 0 {
                return Err(AVERROR_PATCHWELCOME);
            }
            skip(io, 2)?; // wReserved1
            skip(io, 4)?; // dwReserved2
            cb_size -= 12;
            size -= 12;
        }
        if cb_size > 0 {
            let mut extra = vec![0u8; cb_size as usize];
            read_exact(io, &mut extra)?;
            par.extradata = extra;
            size -= cb_size;
        }
        if size > 0 {
            skip(io, i64::from(size))?;
        }
    } else if id == 0x0165 && size >= 32 {
        size -= 4;
        let mut extra = vec![0u8; size as usize];
        read_exact(io, &mut extra)?;
        let nb_streams = usize::from(av_rl16(extra.get(4..6).unwrap_or(&[0, 0])));
        par.sample_rate = i32::from_le_bytes(
            extra
                .get(12..16)
                .unwrap_or(&[0, 0, 0, 0])
                .try_into()
                .unwrap_or([0, 0, 0, 0]),
        );
        channels = 0;
        bitrate = 0;
        if (size as usize) < 8 + nb_streams * 20 {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..nb_streams {
            channels += i32::from(extra[8 + i * 20 + 17]);
        }
        par.extradata = extra;
    }

    par.bit_rate = bitrate as i64;

    if par.sample_rate <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    if par.codec_id == AV_CODEC_ID_AAC_LATM {
        // Channels and sample_rate values are those prior to applying SBR/PS.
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

    let expected_bitrate = compute_bitrate(par);
    if expected_bitrate != 0 && par.bit_rate / 8 != expected_bitrate / 8 {
        par.bit_rate = expected_bitrate;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// ff_pcm_default_packet_size / ff_pcm_read_seek (libavformat/pcm.c)
// ---------------------------------------------------------------------------

/// `ff_pcm_default_packet_size`.
#[must_use]
pub fn pcm_default_packet_size(par: &AVCodecParameters) -> i64 {
    if par.block_align <= 0 {
        return i64::from(AVERROR_EINVAL);
    }
    let max_samples = i64::from(i32::MAX) / i64::from(par.block_align);
    let bps = bits_per_sample(par.codec_id);
    let mut bitrate = par.bit_rate;
    // Don't trust the codecpar bitrate if we can calculate it ourselves.
    if bps > 0
        && par.sample_rate > 0
        && par.ch_layout.nb_channels > 0
        && i64::from(par.sample_rate) * i64::from(par.ch_layout.nb_channels)
            < i64::MAX / i64::from(bps)
    {
        bitrate =
            i64::from(bps) * i64::from(par.sample_rate) * i64::from(par.ch_layout.nb_channels);
    }
    let nb_samples = if bitrate > 0 {
        let v = (bitrate / 8 / 10 / i64::from(par.block_align)).clamp(1, max_samples);
        1i64 << (63 - v.leading_zeros())
    } else {
        // Fallback to a size based method for a non-pcm codec with unknown bitrate.
        (4096 / i64::from(par.block_align)).clamp(1, max_samples)
    };
    i64::from(par.block_align) * nb_samples
}

/// `ff_pcm_read_seek`: seeks to `timestamp` (stream time base) and updates
/// the sample cursor. `AVSEEK_FLAG_BYTE` is ignored upstream, and only
/// `AVSEEK_FLAG_BACKWARD` changes the rounding mode (this port has no flags
/// parameter, so the default `AV_ROUND_UP` is used).
fn pcm_read_seek(
    pts: &mut i64,
    data_offset: i64,
    par: &AVCodecParameters,
    time_base: AVRational,
    io: &mut dyn AvioRead,
    timestamp: i64,
) -> Result<(), i32> {
    let block_align = if par.block_align != 0 {
        par.block_align
    } else {
        (bits_per_sample(par.codec_id) * par.ch_layout.nb_channels) >> 3
    };
    let byte_rate = if par.bit_rate != 0 {
        par.bit_rate >> 3
    } else {
        i64::from(block_align) * i64::from(par.sample_rate)
    };
    let tb_num = i64::from(time_base.num);
    let tb_den = i64::from(time_base.den);

    if block_align <= 0 || byte_rate <= 0 || timestamp.max(tb_num) > i64::MAX / byte_rate {
        return Err(-1);
    }
    let timestamp = timestamp.max(0);

    // av_rescale_rnd(timestamp * byte_rate, tb.num, tb.den * block_align,
    //                AV_ROUND_UP)
    let scaled = av_rescale_rnd_raw(
        timestamp.wrapping_mul(byte_rate),
        tb_num,
        tb_den.saturating_mul(i64::from(block_align)),
        AvRounding::Up.as_i32(),
    );
    if scaled < 0 {
        return Err(-1);
    }
    if scaled > (i64::MAX - data_offset.max(0)) / i64::from(block_align) {
        return Err(-1);
    }
    let pos = scaled * i64::from(block_align);

    // ffstream(st)->cur_dts = av_rescale(pos, tb.den, byte_rate * tb.num);
    *pts = av_rescale(pos, tb_den, byte_rate * tb_num);
    io.avio_seek(pos + data_offset, 0)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// W64 demuxer
// ---------------------------------------------------------------------------

/// W64 demuxer (upstream `WAVDemuxContext` w64 fields + `wav_read_packet`
/// cursor state).
#[derive(Debug, Default)]
pub struct W64Demuxer {
    data_end: i64,
    /// Upstream `AVFormatContext.data_offset`: first data byte.
    pub data_offset: i64,
    max_size: i64,
    pts: i64,
}

impl W64Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `w64_probe`: > 40 bytes, riff GUID at 0 and wave GUID at 24.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() <= 40 {
            return 0;
        }
        if data[0..16] == W64_GUID_RIFF && data[24..40] == W64_GUID_WAVE {
            AVPROBE_SCORE_MAX
        } else {
            0
        }
    }

    /// `find_guid`: scan chunks for `guid1`, returning its 64-bit chunk size.
    fn find_guid(io: &mut dyn AvioRead, guid1: &[u8; 16]) -> Result<i64, i32> {
        loop {
            if io.avio_eof() {
                break;
            }
            let mut guid = [0u8; 16];
            if read_up_to(io, &mut guid)? != 16 {
                break;
            }
            let size = read_rl64(io)? as i64;
            if size <= 24 || size > i64::MAX - 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            if guid == *guid1 {
                return Ok(size);
            }
            skip(io, align8(size) - 24)?;
        }
        Err(AVERROR_EOF)
    }
}

/// `avio_get_str16le` (aviobuf.c): UTF-16LE -> UTF-8, returns
/// `(string, bytes consumed)`.
fn get_str16le(io: &mut dyn AvioRead, maxlen: usize, buflen: usize) -> Result<(String, i64), i32> {
    if buflen == 0 {
        return Err(AVERROR_EINVAL);
    }
    let mut out: Vec<u8> = Vec::new();
    let mut ret: i64 = 0;
    while (ret as usize) + 1 < maxlen {
        let mut unit = if (ret + 2) <= maxlen as i64 {
            ret += 2;
            u32::from(read_rl16_soft(io)?)
        } else {
            ret += 2;
            0
        };
        if (0xD800..=0xDBFF).contains(&unit) {
            // GET_UTF16: read the low surrogate.
            let lo = if (ret + 2) <= maxlen as i64 {
                ret += 2;
                u32::from(read_rl16_soft(io)?)
            } else {
                ret += 2;
                0
            };
            if !(0xDC00..=0xDFFF).contains(&lo) {
                break;
            }
            unit = ((unit - 0xD800) << 10 | (lo - 0xDC00)) + 0x10000;
        }
        if unit == 0 {
            break;
        }
        // PUT_UTF8 with the upstream buffer-capacity check.
        let mut tmp = [0u8; 4];
        let n = encode_utf8(unit, &mut tmp);
        for &b in &tmp[..n] {
            if out.len() < buflen - 1 {
                out.push(b);
            }
        }
    }
    Ok((String::from_utf8_lossy(&out).into_owned(), ret))
}

/// `PUT_UTF8` byte encoding.
fn encode_utf8(cp: u32, out: &mut [u8; 4]) -> usize {
    if cp < 0x80 {
        out[0] = cp as u8;
        1
    } else if cp < 0x800 {
        out[0] = 0xC0 | (cp >> 6) as u8;
        out[1] = 0x80 | (cp & 0x3F) as u8;
        2
    } else if cp < 0x10000 {
        out[0] = 0xE0 | (cp >> 12) as u8;
        out[1] = 0x80 | ((cp >> 6) & 0x3F) as u8;
        out[2] = 0x80 | (cp & 0x3F) as u8;
        3
    } else {
        out[0] = 0xF0 | (cp >> 18) as u8;
        out[1] = 0x80 | ((cp >> 12) & 0x3F) as u8;
        out[2] = 0x80 | ((cp >> 6) & 0x3F) as u8;
        out[3] = 0x80 | (cp & 0x3F) as u8;
        4
    }
}

/// `av_dict_set` semantics on the local key/value vector: replace the value
/// of an existing key in place, else append.
fn dict_set(dict: &mut Vec<(String, String)>, key: String, value: String) {
    if let Some(e) = dict.iter_mut().find(|(k, _)| *k == key) {
        e.1 = value;
    } else {
        dict.push((key, value));
    }
}

fn metadata_conv(dict: &mut Vec<(String, String)>, table: &[(&str, &str)]) {
    // ff_metadata_conv rebuilds the dictionary with AV_DICT_MULTIKEY |
    // AV_DICT_DEDUP and maps keys case-insensitively (av_strcasecmp).
    let mut out: Vec<(String, String)> = Vec::with_capacity(dict.len());
    for (key, value) in dict.drain(..) {
        let mapped = table
            .iter()
            .find(|(native, _)| native.eq_ignore_ascii_case(&key))
            .map_or(key, |(_, generic)| (*generic).to_string());
        if !out.iter().any(|(k, v)| *k == mapped && *v == value) {
            out.push((mapped, value));
        }
    }
    *dict = out;
}

/// `wav_metadata_conv` (wavdec.c).
const WAV_METADATA_CONV: &[(&str, &str)] = &[
    ("description", "comment"),
    ("originator", "encoded_by"),
    ("origination_date", "date"),
    ("origination_time", "creation_time"),
];

/// `ff_riff_info_conv` (riff.c release/9.1).
const RIFF_INFO_CONV: &[(&str, &str)] = &[
    ("IART", "artist"),
    ("ICMT", "comment"),
    ("ICOP", "copyright"),
    ("ICRD", "date"),
    ("IGNR", "genre"),
    ("ILNG", "language"),
    ("INAM", "title"),
    ("IPRD", "album"),
    ("IPRT", "track"),
    ("ITRK", "track"),
    ("ISFT", "encoder"),
    ("ISMP", "timecode"),
    ("ITCH", "encoded_by"),
];

/// Summary-list chunk body -> metadata dictionary.
fn read_summary_list(
    io: &mut dyn AvioRead,
    meta: &mut Vec<(String, String)>,
    size: i64,
) -> Result<(), i32> {
    let start = io.avio_tell();
    let end = start + align8(size) - 24;
    let count = read_rl32(io)?;
    let filesize = io.avio_size();

    for _ in 0..count {
        if io.avio_eof() {
            break;
        }
        let cur = io.avio_tell();
        if cur < 0 || cur > end - 8 {
            break;
        }
        let mut key = [0u8; 4];
        // Upstream ignores the avio_read return value here.
        let _ = read_up_to(io, &mut key)?;
        // avio_rl32 returns 0 at EOF instead of erroring.
        let mut szb = [0u8; 4];
        let _ = read_up_to(io, &mut szb)?;
        let chunk_size = av_rl32(&szb);
        if chunk_size == u32::MAX || (filesize >= 0 && i64::from(chunk_size) > filesize) {
            return Err(AVERROR_INVALIDDATA);
        }
        let (value, consumed) = get_str16le(io, chunk_size as usize, chunk_size as usize)?;
        skip(io, i64::from(chunk_size) - consumed)?;
        // chunk_key is a C string: truncated at the first NUL. av_dict_set
        // rejects an empty key, and its return value is ignored upstream.
        let klen = key.iter().position(|&b| b == 0).unwrap_or(4);
        let kstr = String::from_utf8_lossy(&key[..klen]).into_owned();
        if !kstr.is_empty() {
            dict_set(meta, kstr, value);
        }
    }
    let cur = io.avio_tell();
    skip(io, end - cur)?;
    Ok(())
}

impl InputFormat for W64Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "w64"
    }

    fn long_name(&self) -> &'static str {
        "Sony Wave64"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut guid = [0u8; 16];
        read_exact(io, &mut guid)?;
        if guid != W64_GUID_RIFF {
            return Err(AVERROR_INVALIDDATA);
        }
        // riff + wave + fmt + sizes (unsigned comparison, like the C code)
        if read_rl64(io)? < 16 + 8 + 16 + 8 + 16 + 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        read_exact(io, &mut guid)?;
        if guid != W64_GUID_WAVE {
            return Err(AVERROR_INVALIDDATA);
        }

        ctx.new_stream();

        let mut data_ofs: i64 = 0;
        while !io.avio_eof() {
            let mut guid = [0u8; 16];
            if read_up_to(io, &mut guid)? != 16 {
                break;
            }
            let size = read_rl64(io)? as i64;
            if size <= 24 || i64::MAX - size - 7 < io.avio_tell() {
                if data_ofs != 0 {
                    break;
                }
                return Err(AVERROR_INVALIDDATA);
            }

            if guid == W64_GUID_FMT {
                get_wav_header(io, &mut ctx.streams[0].codecpar, (size - 24) as i32)?;
                skip(io, align8(size) - size)?;
                let par = &mut ctx.streams[0].codecpar;
                if par.block_align != 0
                    && par.ch_layout.nb_channels < FF_SANE_NB_CHANNELS
                    && par.bits_per_coded_sample < 128
                {
                    let mut block_align = i64::from(par.block_align);
                    block_align = block_align.max(
                        i64::from((par.bits_per_coded_sample + 7) / 8)
                            * i64::from(par.ch_layout.nb_channels),
                    );
                    if block_align > i64::from(par.block_align) {
                        par.block_align = block_align as i32;
                    }
                }
                ctx.streams[0].time_base = AVRational::new(1, ctx.streams[0].codecpar.sample_rate);
            } else if guid == W64_GUID_FACT {
                let samples = read_rl64(io)? as i64;
                if samples > 0 {
                    ctx.streams[0].duration = samples;
                }
                skip(io, align8(size) - 32)?;
            } else if guid == W64_GUID_DATA {
                self.data_end = io.avio_tell() + size - 24;
                data_ofs = io.avio_tell();
                // Seekable AVIO in this port: keep scanning trailing chunks.
                skip(io, size - 24)?;
            } else if guid == W64_GUID_SUMMARYLIST {
                read_summary_list(io, &mut ctx.streams[0].metadata, size)?;
            } else {
                skip(io, align8(size) - 24)?;
            }
        }

        if data_ofs == 0 {
            return Err(AVERROR_EOF);
        }

        metadata_conv(&mut ctx.streams[0].metadata, WAV_METADATA_CONV);
        metadata_conv(&mut ctx.streams[0].metadata, RIFF_INFO_CONV);
        io.avio_seek(data_ofs, 0)?;
        self.data_offset = data_ofs;
        self.pts = 0;
        let par = &ctx.streams[0].codecpar;
        let size = pcm_default_packet_size(par);
        self.max_size = if size < 0 { 4096 } else { size };
        ctx.format_name = "w64".to_string();
        ctx.format_long_name = "Sony Wave64".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let pos = io.avio_tell();
        let mut left = self.data_end - pos;
        if left <= 0 {
            match Self::find_guid(io, &W64_GUID_DATA) {
                Ok(size) => {
                    left = size - 24;
                    if left < 0 {
                        return Err(AVERROR_EOF);
                    }
                }
                Err(_) => return Err(AVERROR_EOF),
            }
            if i64::MAX - left < io.avio_tell() {
                return Err(AVERROR_INVALIDDATA);
            }
            self.data_end = io.avio_tell() + left;
        }

        let par = &ctx.streams[0].codecpar;
        let ba = par.block_align;
        let mut size = self.max_size;
        if ba > 1 {
            if size < i64::from(ba) {
                size = i64::from(ba);
            }
            size = size / i64::from(ba) * i64::from(ba);
        }
        size = size.min(left);
        if size <= 0 {
            return Err(AVERROR_EOF);
        }
        let mut buf = vec![0u8; size as usize];
        let n = read_up_to(io, &mut buf)?;
        if n == 0 {
            return Err(AVERROR_EOF);
        }
        buf.truncate(n);
        let mut pkt = AVPacket::new(&buf);
        pkt.stream_index = 0;
        pkt.pos = pos;
        pkt.pts = self.pts;
        pkt.dts = self.pts;
        pkt.duration = audio_frame_duration(&ctx.streams[0].codecpar, n);
        pkt.time_base = ctx.streams[0].time_base;
        pkt.flags = rustmpeg_util::pkt_flag::KEY;
        self.pts += pkt.duration;
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        let st = &ctx.streams[0];
        pcm_read_seek(
            &mut self.pts,
            self.data_offset,
            &st.codecpar,
            st.time_base,
            io,
            ts,
        )
    }
}

/// `FF_SANE_NB_CHANNELS` (libavformat/internal.h).
const FF_SANE_NB_CHANNELS: i32 = 63;

// ---------------------------------------------------------------------------
// W64 muxer
// ---------------------------------------------------------------------------

/// `ff_put_wav_header` (riffenc.c), returned as the header bytes.
///
/// `flags` is always 0 for W64 (no `FF_PUT_WAV_HEADER_*` options) and
/// `strict_std_compliance` is the default `FF_COMPLIANCE_NORMAL`, so the
/// channel mask is written when it is below 0x40000.
///
/// # Errors
///
/// Returns `-1` (upstream's unsupported-tag error) when `codec_tag` is 0 or
/// exceeds 16 bits, and `AVERROR(EINVAL)` for the codec combinations where
/// upstream rejects the header (ADPCM-SWF without block align, ADTS without
/// tag 0x1610, ADPCM frame size 0).
pub fn put_wav_header(par: &AVCodecParameters) -> Result<Vec<u8>, i32> {
    let mut out: Vec<u8> = Vec::new();
    if par.codec_tag == 0 || par.codec_tag > 0xffff {
        return Err(-1);
    }
    if par.codec_id == AV_CODEC_ID_ADPCM_SWF && par.block_align == 0 {
        return Err(AVERROR_EINVAL);
    }

    let frame_size = audio_frame_duration(par, par.block_align.max(0) as usize);
    let channels = par.ch_layout.nb_channels;
    let mask = par.ch_layout.mask;

    let waveformatextensible =
        (mask != 0 && !(channels == 1 && mask == 0x4) && !(channels == 2 && mask == 0x3))
            || par.sample_rate > 48000
            || par.codec_id == AV_CODEC_ID_EAC3
            || par.codec_id == AV_CODEC_ID_DFPWM
            || (bits_per_sample(par.codec_id) > 16 && par.codec_tag != 0x0003);

    if waveformatextensible {
        push_rl16(&mut out, 0xFFFE);
    } else {
        push_rl16(&mut out, par.codec_tag as u16);
    }
    push_rl16(&mut out, channels as u16);
    push_rl32(&mut out, par.sample_rate as u32);

    let bps = if matches!(
        par.codec_id,
        AV_CODEC_ID_ATRAC3
            | AV_CODEC_ID_G723_1
            | AV_CODEC_ID_G728
            | AV_CODEC_ID_MP2
            | AV_CODEC_ID_MP3
            | AV_CODEC_ID_GSM_MS
    ) {
        0
    } else {
        let b = bits_per_sample(par.codec_id);
        if b == 0 {
            if par.bits_per_coded_sample != 0 {
                par.bits_per_coded_sample
            } else {
                16
            }
        } else {
            b
        }
    };

    let blkalign: i32 = if par.codec_id == AV_CODEC_ID_MP2 {
        if par.sample_rate <= 0 {
            return Err(AVERROR_EINVAL);
        }
        ((144 * par.bit_rate - 1) / i64::from(par.sample_rate) + 1) as i32
    } else if par.codec_id == AV_CODEC_ID_MP3 {
        if par.sample_rate <= (24000 + 32000) / 2 {
            576
        } else {
            1152
        }
    } else if par.codec_id == AV_CODEC_ID_AC3 {
        3840
    } else if par.codec_id == AV_CODEC_ID_AAC {
        768 * channels
    } else if par.codec_id == AV_CODEC_ID_G723_1 {
        24
    } else if par.block_align != 0 {
        par.block_align
    } else {
        bps * channels / av_gcd(8, i64::from(bps)) as i32
    };

    let bytespersec: i32 = if matches!(
        par.codec_id,
        AV_CODEC_ID_PCM_U8
            | AV_CODEC_ID_PCM_S24LE
            | AV_CODEC_ID_PCM_S32LE
            | AV_CODEC_ID_PCM_F32LE
            | AV_CODEC_ID_PCM_F64LE
            | AV_CODEC_ID_PCM_S16LE
    ) {
        par.sample_rate.wrapping_mul(blkalign)
    } else if par.codec_id == AV_CODEC_ID_G723_1 {
        800
    } else if par.codec_id == AV_CODEC_ID_ADPCM_MS || par.codec_id == AV_CODEC_ID_ADPCM_IMA_WAV {
        if frame_size <= 0 {
            return Err(AVERROR_EINVAL);
        }
        (i64::from(par.sample_rate) * i64::from(blkalign) / frame_size) as i32
    } else {
        (par.bit_rate / 8) as i32
    };
    push_rl32(&mut out, bytespersec as u32);
    push_rl16(&mut out, blkalign as u16);
    push_rl16(&mut out, bps as u16);

    let mut extra: Vec<u8> = Vec::new();
    if par.codec_id == AV_CODEC_ID_MP3 {
        push_rl16(&mut extra, 1);
        push_rl32(&mut extra, 2);
        push_rl16(&mut extra, 1152);
        push_rl16(&mut extra, 1);
        push_rl16(&mut extra, 1393);
    } else if par.codec_id == AV_CODEC_ID_MP2 {
        push_rl16(&mut extra, 2);
        push_rl32(&mut extra, par.bit_rate as u32);
        push_rl16(&mut extra, if channels == 2 { 1 } else { 8 });
        push_rl16(&mut extra, 0);
        push_rl16(&mut extra, 1);
        push_rl16(&mut extra, 16);
        push_rl32(&mut extra, 0);
        push_rl32(&mut extra, 0);
    } else if par.codec_id == AV_CODEC_ID_G723_1 {
        push_rl32(&mut extra, 0x9ace_0002);
        push_rl32(&mut extra, 0xaea2_f732);
        push_rl16(&mut extra, 0xacde);
    } else if par.codec_id == AV_CODEC_ID_GSM_MS || par.codec_id == AV_CODEC_ID_ADPCM_IMA_WAV {
        push_rl16(&mut extra, frame_size as u16);
    } else if !par.extradata.is_empty() {
        extra.clone_from(&par.extradata);
    }

    if waveformatextensible {
        push_rl16(&mut out, (extra.len() + 22) as u16);
        push_rl16(&mut out, bps as u16);
        let write_channel_mask = mask < 0x40000;
        push_rl32(&mut out, if write_channel_mask { mask as u32 } else { 0 });
        if par.codec_id == AV_CODEC_ID_EAC3 || par.codec_id == AV_CODEC_ID_DFPWM {
            let guid = codec_get_guid(par.codec_id).ok_or(AVERROR_EINVAL)?;
            out.extend_from_slice(&guid);
        } else {
            push_rl32(&mut out, par.codec_tag);
            push_rl32(&mut out, 0x0010_0000);
            push_rl32(&mut out, 0xAA00_0080);
            push_rl32(&mut out, 0x719B_3800);
        }
    } else if par.codec_tag != 0x0001 || !extra.is_empty() {
        if par.codec_tag == 0x1610 {
            push_rl16(&mut out, (par.extradata.len() + 12) as u16);
            push_rl16(&mut out, u16::from(par.extradata.is_empty()));
            push_rl16(&mut out, 0xFE);
            push_rl16(&mut out, 0);
            push_rl16(&mut out, 0);
            push_rl32(&mut out, 0);
        } else if par.codec_tag == 0xFF && par.extradata.is_empty() {
            return Err(AVERROR_EINVAL);
        } else {
            push_rl16(&mut out, extra.len() as u16);
        }
    }
    out.extend_from_slice(&extra);
    if out.len() & 1 != 0 {
        out.push(0);
    }
    Ok(out)
}

/// W64 muxer (upstream `WAVMuxContext` fields used by the W64 paths).
#[derive(Debug)]
pub struct W64Muxer {
    /// Offset of the data GUID (patched in [`Self::patch_trailer`]).
    data_pos: i64,
    /// Offset of the fact GUID (-1 when absent).
    fact_pos: i64,
    minpts: i64,
    maxpts: i64,
    last_duration: i64,
    fact_samples: i64,
}

impl Default for W64Muxer {
    fn default() -> Self {
        Self {
            data_pos: -1,
            fact_pos: -1,
            minpts: i64::MAX,
            maxpts: 0,
            last_duration: 0,
            fact_samples: 0,
        }
    }
}

impl W64Muxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Patch the finished output buffer like upstream's seek-back writes in
    /// `w64_write_trailer` / `end_guid`:
    /// - RIFF chunk size at offset 16 = whole file size (upstream quirk: the
    ///   W64 muxer writes `file_size`, not `file_size - 8`);
    /// - data chunk size at `data_pos + 16` = end of file - data GUID start;
    /// - fact sample count at `fact_pos + 24`.
    pub fn patch_trailer(&self, buf: &mut [u8]) {
        let file_size = buf.len() as u64;
        if buf.len() >= 24 {
            buf[16..24].copy_from_slice(&file_size.to_le_bytes());
        }
        if self.data_pos >= 0 {
            let off = self.data_pos as usize + 16;
            if off + 8 <= buf.len() {
                let size = file_size.wrapping_sub(self.data_pos as u64);
                buf[off..off + 8].copy_from_slice(&size.to_le_bytes());
            }
        }
        if self.fact_pos >= 0 {
            let off = self.fact_pos as usize + 24;
            if off + 8 <= buf.len() {
                buf[off..off + 8].copy_from_slice(&(self.fact_samples as u64).to_le_bytes());
            }
        }
    }
}

impl OutputFormat for W64Muxer {
    fn name(&self) -> &'static str {
        "w64"
    }

    fn long_name(&self) -> &'static str {
        "Sony Wave64"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(AVERROR_EINVAL);
        }
        // The ffmpeg CLI fills codec_tag from the muxer's tag list before
        // write_header; do the same when the caller left it unset.
        if ctx.streams[0].codecpar.codec_tag == 0 {
            ctx.streams[0].codecpar.codec_tag = wav_codec_get_tag(ctx.streams[0].codecpar.codec_id);
        }
        let par = ctx.streams[0].codecpar.clone();
        self.fact_pos = -1;
        self.fact_samples = 0;

        io.avio_write(&W64_GUID_RIFF)?;
        write_rl64(io, u64::MAX)?; // file length, patched in the trailer
        io.avio_write(&W64_GUID_WAVE)?;

        // start_guid(fmt) ... end_guid
        let start = io.avio_tell();
        io.avio_write(&W64_GUID_FMT)?;
        let payload = put_wav_header(&par)?;
        let chunk_size = align8(24 + payload.len() as i64);
        write_rl64(io, chunk_size as u64)?;
        io.avio_write(&payload)?;
        let pad = (chunk_size - 24 - payload.len() as i64) as usize;
        if pad > 0 {
            io.avio_write(&vec![0u8; pad])?;
        }
        debug_assert_eq!(io.avio_tell() - start, chunk_size);

        if par.codec_tag != 0x0001 {
            self.fact_pos = io.avio_tell();
            io.avio_write(&W64_GUID_FACT)?;
            write_rl64(io, 32)?;
            write_rl64(io, 0)?; // sample count, patched in the trailer
        }

        self.data_pos = io.avio_tell();
        io.avio_write(&W64_GUID_DATA)?;
        write_rl64(io, i64::MAX as u64)?; // patched in the trailer

        self.minpts = i64::MAX;
        self.maxpts = 0;
        self.last_duration = 0;
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        io.avio_write(pkt.data())?;
        if pkt.pts != AV_NOPTS_VALUE {
            self.minpts = self.minpts.min(pkt.pts);
            self.maxpts = self.maxpts.max(pkt.pts);
            self.last_duration = pkt.duration;
        }
        Ok(())
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // end_guid(data): pad the data chunk to 8 bytes.
        let pos = io.avio_tell();
        let end = align8(pos);
        if end > pos {
            io.avio_write(&vec![0u8; (end - pos) as usize])?;
        }

        if ctx.streams[0].codecpar.codec_tag != 0x0001 {
            // number_of_samples = av_rescale(maxpts - minpts + last_duration,
            //     sample_rate * time_base.num, time_base.den)
            let tb = ctx.streams[0].time_base;
            let sr = ctx.streams[0].codecpar.sample_rate;
            let delta = if self.minpts == i64::MAX {
                // No packet carried a pts: upstream would overflow here.
                0
            } else {
                self.maxpts
                    .wrapping_sub(self.minpts)
                    .wrapping_add(self.last_duration)
            };
            self.fact_samples = av_rescale(
                delta,
                i64::from(sr).wrapping_mul(i64::from(tb.num)),
                i64::from(tb.den),
            );
        }
        io.avio_flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    #[test]
    fn guids_match_upstream_literals() {
        assert_eq!(&W64_GUID_RIFF[..4], b"riff");
        assert_eq!(
            W64_GUID_RIFF[4..],
            [
                0x2E, 0x91, 0xCF, 0x11, 0xA5, 0xD6, 0x28, 0xDB, 0x04, 0xC1, 0x00, 0x00
            ]
        );
        assert_eq!(&W64_GUID_WAVE[..4], b"wave");
        assert_eq!(&W64_GUID_FMT[..4], b"fmt ");
        assert_eq!(&W64_GUID_FACT[..4], b"fact");
        assert_eq!(&W64_GUID_DATA[..4], b"data");
        assert_eq!(W64_GUID_FMT[4..], W64_GUID_DATA[4..]);
        assert_eq!(W64_GUID_SUMMARYLIST[0], 0xBC);
    }

    #[test]
    fn probe_scores() {
        let mut f = Vec::new();
        f.extend_from_slice(&W64_GUID_RIFF);
        f.extend_from_slice(&100u64.to_le_bytes());
        f.extend_from_slice(&W64_GUID_WAVE);
        f.extend_from_slice(&[0u8; 40]);
        assert_eq!(W64Demuxer::probe_bytes(&f), 100);
        // <= 40 bytes never probes.
        assert_eq!(W64Demuxer::probe_bytes(&f[..40]), 0);
        // Wrong wave GUID.
        let mut bad = f.clone();
        bad[24] = b'x';
        assert_eq!(W64Demuxer::probe_bytes(&bad), 0);
        // Wrong riff GUID.
        let mut bad = f.clone();
        bad[0] = b'x';
        assert_eq!(W64Demuxer::probe_bytes(&bad), 0);
    }

    fn w64_with_fmt(fmt: &[u8], data: &[u8]) -> Vec<u8> {
        let mut f = Vec::new();
        f.extend_from_slice(&W64_GUID_RIFF);
        f.extend_from_slice(&0u64.to_le_bytes()); // patched below
        f.extend_from_slice(&W64_GUID_WAVE);
        let align = |n: usize| (n + 7) & !7;
        f.extend_from_slice(&W64_GUID_FMT);
        f.extend_from_slice(&(24 + fmt.len() as u64).to_le_bytes());
        f.extend_from_slice(fmt);
        f.resize(align(f.len()), 0);
        f.extend_from_slice(&W64_GUID_DATA);
        f.extend_from_slice(&(24 + data.len() as u64).to_le_bytes());
        f.extend_from_slice(data);
        f.resize(align(f.len()), 0);
        let len = f.len() as u64;
        f[16..24].copy_from_slice(&len.to_le_bytes());
        f
    }

    fn pcm16_fmt() -> Vec<u8> {
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&1u16.to_le_bytes()); // PCM
        fmt.extend_from_slice(&1u16.to_le_bytes()); // mono
        fmt.extend_from_slice(&8000u32.to_le_bytes());
        fmt.extend_from_slice(&16000u32.to_le_bytes());
        fmt.extend_from_slice(&2u16.to_le_bytes());
        fmt.extend_from_slice(&16u16.to_le_bytes());
        fmt
    }

    #[test]
    fn header_packets_and_eof() {
        let data: Vec<u8> = (0..800u32).map(|i| i as u8).collect();
        let file = w64_with_fmt(&pcm16_fmt(), &data);
        let mut d = W64Demuxer::new();
        let mut ctx = AVFormatContext::new("t.w64");
        let mut io = MemoryIo::from_slice(&file);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.format_name, "w64");
        assert_eq!(ctx.format_long_name, "Sony Wave64");
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(st.codecpar.codec_tag, 1);
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.codecpar.bits_per_coded_sample, 16);
        assert_eq!(st.codecpar.block_align, 2);
        assert_eq!(st.codecpar.bit_rate, 128_000);
        assert_eq!(st.time_base, AVRational::new(1, 8000));
        assert_eq!(st.start_time, AV_NOPTS_VALUE);
        assert_eq!(st.duration, AV_NOPTS_VALUE);
        assert_eq!(d.data_offset, 104); // fmt GUID(24) + fmt(16) + data GUID(24) + riff/wave(40)
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data().len(), 800);
        assert_eq!(p.pts, 0);
        assert_eq!(p.duration, 400);
        assert_eq!(p.pos, 104);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn fact_sets_duration() {
        let mut f = Vec::new();
        f.extend_from_slice(&W64_GUID_RIFF);
        f.extend_from_slice(&0u64.to_le_bytes());
        f.extend_from_slice(&W64_GUID_WAVE);
        f.extend_from_slice(&W64_GUID_FMT);
        f.extend_from_slice(&42u64.to_le_bytes());
        let mut fmt = pcm16_fmt();
        fmt.extend_from_slice(&0u16.to_le_bytes());
        f.extend_from_slice(&fmt);
        f.resize((f.len() + 7) & !7, 0);
        f.extend_from_slice(&W64_GUID_FACT);
        f.extend_from_slice(&32u64.to_le_bytes());
        f.extend_from_slice(&1234u64.to_le_bytes());
        f.extend_from_slice(&W64_GUID_DATA);
        f.extend_from_slice(&(24u64 + 4).to_le_bytes());
        f.extend_from_slice(&[1, 2, 3, 4]);
        f.resize((f.len() + 7) & !7, 0);
        let len = f.len() as u64;
        f[16..24].copy_from_slice(&len.to_le_bytes());
        let mut d = W64Demuxer::new();
        let mut ctx = AVFormatContext::new("t.w64");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].duration, 1234);
    }

    #[test]
    fn tag_mapping() {
        assert_eq!(wav_codec_get_id(0x0001), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(wav_codec_get_id(0x0003), AV_CODEC_ID_PCM_F32LE);
        assert_eq!(wav_codec_get_id(0x0006), AV_CODEC_ID_PCM_ALAW);
        assert_eq!(wav_codec_get_id(0x0007), AV_CODEC_ID_PCM_MULAW);
        assert_eq!(wav_codec_get_id(0x0055), AV_CODEC_ID_MP3);
        assert_eq!(wav_codec_get_id(0xFFFF), AV_CODEC_ID_NONE);
        assert_eq!(wav_codec_get_tag(AV_CODEC_ID_PCM_S16LE), 0x0001);
        assert_eq!(wav_codec_get_tag(AV_CODEC_ID_PCM_F32LE), 0x0003);
        assert_eq!(wav_codec_get_tag(AV_CODEC_ID_PCM_MULAW), 0x0007);
        assert_eq!(ff_wav_codec_get_id(0x0001, 16), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(ff_wav_codec_get_id(0x0001, 8), AV_CODEC_ID_PCM_U8);
        assert_eq!(ff_wav_codec_get_id(0x0001, 24), AV_CODEC_ID_PCM_S24LE);
        assert_eq!(ff_wav_codec_get_id(0x0003, 32), AV_CODEC_ID_PCM_F32LE);
        assert_eq!(ff_wav_codec_get_id(0x0003, 64), AV_CODEC_ID_PCM_F64LE);
    }

    #[test]
    fn default_packet_sizes() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.sample_rate = 8000;
        par.ch_layout.nb_channels = 1;
        par.block_align = 2;
        par.bit_rate = 128_000;
        assert_eq!(pcm_default_packet_size(&par), 1024); // 512 samples

        par.sample_rate = 44100;
        par.ch_layout.nb_channels = 2;
        par.block_align = 4;
        par.bit_rate = 1_411_200;
        assert_eq!(pcm_default_packet_size(&par), 16384); // 4096 samples

        par.sample_rate = 8000;
        par.ch_layout.nb_channels = 1;
        par.block_align = 1;
        par.codec_id = AV_CODEC_ID_PCM_ALAW;
        par.bit_rate = 64_000;
        assert_eq!(pcm_default_packet_size(&par), 512); // 512 samples of a-law
    }

    #[test]
    fn put_header_pcm16() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.codec_tag = 1;
        par.sample_rate = 44100;
        par.ch_layout = ChannelLayout {
            mask: 0x3,
            nb_channels: 2,
        };
        let h = put_wav_header(&par).unwrap();
        assert_eq!(h.len(), 16);
        assert_eq!(&h[0..2], &1u16.to_le_bytes());
        assert_eq!(&h[2..4], &2u16.to_le_bytes());
        assert_eq!(&h[4..8], &44100u32.to_le_bytes());
        assert_eq!(&h[8..12], &(44100u32 * 4).to_le_bytes());
        assert_eq!(&h[12..14], &4u16.to_le_bytes());
        assert_eq!(&h[14..16], &16u16.to_le_bytes());
    }

    #[test]
    fn put_header_s24_is_extensible() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S24LE);
        par.codec_tag = 1;
        par.sample_rate = 8000;
        par.block_align = 3;
        par.bits_per_coded_sample = 24;
        par.ch_layout = ChannelLayout {
            mask: 0x4,
            nb_channels: 1,
        };
        let h = put_wav_header(&par).unwrap();
        assert_eq!(h.len(), 40);
        assert_eq!(&h[0..2], &0xFFFEu16.to_le_bytes());
        assert_eq!(&h[16..18], &22u16.to_le_bytes()); // cbSize
        assert_eq!(&h[18..20], &24u16.to_le_bytes()); // valid bits
        assert_eq!(&h[20..24], &4u32.to_le_bytes()); // channel mask
        assert_eq!(&h[24..28], &1u32.to_le_bytes()); // subformat tag
        assert_eq!(&h[28..32], &0x0010_0000u32.to_le_bytes());
        assert_eq!(&h[32..36], &0xAA00_0080u32.to_le_bytes());
        assert_eq!(&h[36..40], &0x719B_3800u32.to_le_bytes());
    }

    #[test]
    fn mux_then_demux_roundtrip() {
        let mut out = MemoryIo::new_writable();
        let mut mux = W64Muxer::new();
        let mut ctx = AVFormatContext::new("o.w64");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
            st.codecpar.codec_tag = 1;
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout.nb_channels = 1;
            st.codecpar.block_align = 2;
            st.codecpar.bit_rate = 128_000;
            st.time_base = AVRational::new(1, 8000);
        }
        mux.write_header(&mut ctx, &mut out).unwrap();
        let samples: Vec<u8> = (0..800u32).map(|i| i as u8).collect();
        let mut pkt = AVPacket::new(&samples);
        pkt.pts = 0;
        pkt.duration = 400;
        mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
        mux.write_trailer(&mut ctx, &mut out).unwrap();
        let mut bytes = out.into_bytes();
        mux.patch_trailer(&mut bytes);
        assert_eq!(&bytes[0..16], &W64_GUID_RIFF);
        assert_eq!(
            u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            bytes.len() as u64
        );

        let mut d = W64Demuxer::new();
        let mut dctx = AVFormatContext::new("r.w64");
        let mut io = MemoryIo::from_slice(&bytes);
        d.read_header(&mut dctx, &mut io).unwrap();
        let p = d.read_packet(&mut dctx, &mut io).unwrap();
        assert_eq!(p.data(), &samples[..]);
        assert_eq!(p.pts, 0);
        assert_eq!(p.duration, 400);
    }

    #[test]
    fn summary_list_metadata() {
        // summarylist with one INAM entry, value "Hi" (UTF-16LE + NUL).
        let value: [u8; 6] = [b'H', 0, b'i', 0, 0, 0];
        let mut list = Vec::new();
        list.extend_from_slice(&1u32.to_le_bytes()); // count
        list.extend_from_slice(b"INAM");
        list.extend_from_slice(&(value.len() as u32).to_le_bytes());
        list.extend_from_slice(&value);
        while list.len() % 8 != 0 {
            list.push(0);
        }
        let mut f = Vec::new();
        f.extend_from_slice(&W64_GUID_RIFF);
        f.extend_from_slice(&0u64.to_le_bytes());
        f.extend_from_slice(&W64_GUID_WAVE);
        f.extend_from_slice(&W64_GUID_SUMMARYLIST);
        f.extend_from_slice(&((24 + list.len()) as u64).to_le_bytes());
        f.extend_from_slice(&list);
        f.extend_from_slice(&W64_GUID_FMT);
        f.extend_from_slice(&40u64.to_le_bytes());
        f.extend_from_slice(&pcm16_fmt());
        f.extend_from_slice(&W64_GUID_DATA);
        f.extend_from_slice(&(24u64 + 4).to_le_bytes());
        f.extend_from_slice(&[0, 0, 0, 0]);
        f.resize((f.len() + 7) & !7, 0);
        let len = f.len() as u64;
        f[16..24].copy_from_slice(&len.to_le_bytes());
        let mut d = W64Demuxer::new();
        let mut ctx = AVFormatContext::new("m.w64");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        // ff_riff_info_conv maps INAM -> title.
        assert_eq!(
            ctx.streams[0].metadata,
            vec![("title".to_string(), "Hi".to_string())]
        );
    }

    #[test]
    fn invalid_header_errors() {
        let mut d = W64Demuxer::new();
        let mut ctx = AVFormatContext::new("bad.w64");
        let mut io = MemoryIo::from_slice(b"not a wave64 file at all, definitely not one");
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        // Valid GUIDs but no data chunk -> AVERROR_EOF.
        let file = w64_with_fmt(&pcm16_fmt(), &[]);
        let mut no_data = Vec::new();
        no_data.extend_from_slice(&file[..40]);
        no_data.extend_from_slice(&W64_GUID_FMT);
        no_data.extend_from_slice(&40u64.to_le_bytes());
        no_data.extend_from_slice(&pcm16_fmt());
        while no_data.len() % 8 != 0 {
            no_data.push(0);
        }
        let mut d = W64Demuxer::new();
        let mut ctx = AVFormatContext::new("nodata.w64");
        let mut io = MemoryIo::from_slice(&no_data);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }
}
