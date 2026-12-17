//! Codec-side helpers used by the NUT muxer: `av_get_audio_frame_duration2`
//! (libavcodec/utils.c), the MPEG audio tables used by
//! `find_expected_header` (libavcodec/mpegaudiodata) and
//! `ff_parse_specific_params` (libavformat/riffenc.c).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;

/// `ff_mpa_freq_tab`.
pub const MPA_FREQ_TAB: [u16; 3] = [44100, 48000, 32000];

/// `ff_mpa_bitrate_tab[lsf][layer - 1][bitrate_index]` (kbps).
pub const MPA_BITRATE_TAB: [[[u16; 15]; 3]; 2] = [
    [
        [
            0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448,
        ],
        [
            0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384,
        ],
        [
            0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
        ],
    ],
    [
        [
            0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256,
        ],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    ],
];

/// `av_get_exact_bits_per_sample`.
#[must_use]
pub fn av_get_exact_bits_per_sample(codec_id: i32) -> i32 {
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
pub fn av_get_bits_per_sample(codec_id: i32) -> i32 {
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
        _ => av_get_exact_bits_per_sample(codec_id),
    }
}

#[allow(clippy::too_many_arguments)]
fn get_audio_frame_duration(
    id: i32,
    sr: i32,
    ch: i32,
    ba: i32,
    tag: u32,
    bits_per_coded_sample: i32,
    bitrate: i64,
    extradata: &[u8],
    frame_size: i32,
    frame_bytes: i32,
) -> i32 {
    let mut bps = av_get_exact_bits_per_sample(id);
    let framecount = if ba > 0 && frame_bytes / ba > 0 {
        frame_bytes / ba
    } else {
        1
    };

    /* codecs with an exact constant bits per sample */
    if bps > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps < 32768 {
        return ((frame_bytes as i64) * 8 / (i64::from(bps) * i64::from(ch))) as i32;
    }
    bps = bits_per_coded_sample;

    /* codecs with a fixed packet duration */
    match id {
        AV_CODEC_ID_ADPCM_ADX => return 32,
        AV_CODEC_ID_ADPCM_IMA_QT => return 64,
        AV_CODEC_ID_ADPCM_EA_XAS => return 128,
        AV_CODEC_ID_AMR_NB | AV_CODEC_ID_EVRC | AV_CODEC_ID_GSM | AV_CODEC_ID_QCELP
        | AV_CODEC_ID_RA_288 => return 160,
        AV_CODEC_ID_AMR_WB | AV_CODEC_ID_GSM_MS => return 320,
        AV_CODEC_ID_MP1 => return 384,
        AV_CODEC_ID_ATRAC1 => return 512,
        AV_CODEC_ID_ATRAC9 | AV_CODEC_ID_ATRAC3 => {
            if framecount > i32::MAX / 1024 {
                return 0;
            }
            return 1024 * framecount;
        }
        AV_CODEC_ID_ATRAC3P => return 2048,
        AV_CODEC_ID_MP2 | AV_CODEC_ID_MUSEPACK7 => return 1152,
        AV_CODEC_ID_AC3 => return 1536,
        AV_CODEC_ID_FTR => return 1024,
        _ => {}
    }

    if sr > 0 {
        /* calc from sample rate */
        if id == AV_CODEC_ID_TTA {
            return 256 * sr / 245;
        } else if id == AV_CODEC_ID_DST {
            return 588 * sr / 44100;
        } else if id == AV_CODEC_ID_BINKAUDIO_DCT {
            if sr / 22050 > 22 {
                return 0;
            }
            return 480 << (sr / 22050);
        }
        if id == AV_CODEC_ID_MP3 {
            return if sr <= 24000 { 576 } else { 1152 };
        }
    }

    if ba > 0 {
        /* calc from block_align */
        if id == AV_CODEC_ID_SIPR {
            match ba {
                20 => return 160,
                19 => return 144,
                29 => return 288,
                37 => return 480,
                _ => {}
            }
        } else if id == AV_CODEC_ID_ILBC {
            match ba {
                38 => return 160,
                50 => return 240,
                _ => {}
            }
        }
    }

    if frame_bytes > 0 {
        /* calc from frame_bytes only */
        let mut d: i64 = i64::MIN;
        match id {
            AV_CODEC_ID_TRUESPEECH => d = 240 * i64::from(frame_bytes / 32),
            AV_CODEC_ID_NELLYMOSER => d = 256 * i64::from(frame_bytes / 64),
            AV_CODEC_ID_RA_144 => d = 160 * i64::from(frame_bytes / 20),
            AV_CODEC_ID_APTX => d = 4 * i64::from(frame_bytes / 4),
            AV_CODEC_ID_APTX_HD => d = 4 * i64::from(frame_bytes / 6),
            _ => {}
        }
        if d > i64::MIN {
            return if i64::from(d as i32) == d && d > 0 {
                d as i32
            } else {
                0
            };
        }

        if bps > 0 {
            /* calc from frame_bytes and bits_per_coded_sample */
            if id == AV_CODEC_ID_ADPCM_G726 || id == AV_CODEC_ID_ADPCM_G726LE {
                return frame_bytes * 8 / bps;
            }
        }

        if ch > 0 && ch < i32::MAX / 16 {
            /* calc from frame_bytes and channels */
            match id {
                AV_CODEC_ID_FASTAUDIO => return frame_bytes / (40 * ch) * 256,
                AV_CODEC_ID_ADPCM_IMA_MOFLEX => {
                    return (frame_bytes - 4 * ch) / (128 * ch) * 256;
                }
                AV_CODEC_ID_ADPCM_AFC => return frame_bytes / (9 * ch) * 16,
                AV_CODEC_ID_ADPCM_N64 => {
                    let f = frame_bytes / (9 * ch);
                    if f > i32::MAX / 16 {
                        return 0;
                    }
                    return f * 16;
                }
                AV_CODEC_ID_ADPCM_PSX | AV_CODEC_ID_ADPCM_DTK => {
                    let f = frame_bytes / (16 * ch);
                    if f > i32::MAX / 28 {
                        return 0;
                    }
                    return f * 28;
                }
                AV_CODEC_ID_ADPCM_PSXC => {
                    let f = (frame_bytes - 1) / ch;
                    if f > i32::MAX / 2 {
                        return 0;
                    }
                    return f * 2;
                }
                AV_CODEC_ID_ADPCM_4XM
                | AV_CODEC_ID_ADPCM_IMA_ACORN
                | AV_CODEC_ID_ADPCM_IMA_DAT4
                | AV_CODEC_ID_ADPCM_IMA_ISS
                | AV_CODEC_ID_ADPCM_IMA_PDA => {
                    return (frame_bytes - 4 * ch) * 2 / ch;
                }
                AV_CODEC_ID_ADPCM_IMA_SMJPEG => return (frame_bytes - 4) * 2 / ch,
                AV_CODEC_ID_ADPCM_IMA_AMV => return (frame_bytes - 8) * 2,
                AV_CODEC_ID_ADPCM_THP | AV_CODEC_ID_ADPCM_THP_LE => {
                    if !extradata.is_empty() {
                        return (i64::from(frame_bytes) * 14 / (8 * i64::from(ch))) as i32;
                    }
                }
                AV_CODEC_ID_ADPCM_XA => return (frame_bytes / 128) * 224 / ch,
                AV_CODEC_ID_INTERPLAY_DPCM => return (frame_bytes - 6 - ch) / ch,
                AV_CODEC_ID_ROQ_DPCM => return (frame_bytes - 8) / ch,
                AV_CODEC_ID_XAN_DPCM => return (frame_bytes - 2 * ch) / ch,
                AV_CODEC_ID_MACE3 => return 3 * frame_bytes / ch,
                AV_CODEC_ID_MACE6 => return 6 * frame_bytes / ch,
                AV_CODEC_ID_PCM_LXF => return 2 * (frame_bytes / (5 * ch)),
                AV_CODEC_ID_IAC | AV_CODEC_ID_IMC => return 4 * frame_bytes / ch,
                _ => {}
            }

            if tag != 0 {
                /* calc from frame_bytes, channels, and codec_tag */
                if id == AV_CODEC_ID_SOL_DPCM {
                    if tag == 3 {
                        return frame_bytes / ch;
                    } else {
                        return frame_bytes * 2 / ch;
                    }
                }
            }

            if ba > 0 {
                /* calc from frame_bytes, channels, and block_align */
                let blocks = frame_bytes / ba;
                let mut tmp: i64 = 0;
                match id {
                    AV_CODEC_ID_ADPCM_IMA_XBOX => {
                        if bps != 4 {
                            return 0;
                        }
                        tmp = i64::from(blocks) * (((ba - 4 * ch) / (bps * ch) * 8) as i64);
                    }
                    AV_CODEC_ID_ADPCM_IMA_WAV => {
                        if !(2..=5).contains(&bps) {
                            return 0;
                        }
                        tmp = i64::from(blocks) * (1 + i64::from((ba - 4 * ch) / (bps * ch)) * 8);
                    }
                    AV_CODEC_ID_ADPCM_IMA_DK3 => {
                        tmp = i64::from(blocks) * (((ba - 16) * 2 / 3 * 4) / ch) as i64;
                    }
                    AV_CODEC_ID_ADPCM_IMA_DK4 => {
                        tmp = i64::from(blocks)
                            * (1 + (ba as i64 - 4 * i64::from(ch)) * 2 / i64::from(ch));
                    }
                    AV_CODEC_ID_ADPCM_IMA_RAD => {
                        tmp = i64::from(blocks)
                            * ((ba as i64 - 4 * i64::from(ch)) * 2 / i64::from(ch));
                    }
                    AV_CODEC_ID_ADPCM_MS => {
                        tmp = i64::from(blocks)
                            * (2 + (ba as i64 - 7 * i64::from(ch)) * 2 / i64::from(ch));
                    }
                    AV_CODEC_ID_ADPCM_MTAF => {
                        tmp = i64::from(blocks) * i64::from(ba - 16) * 2 / i64::from(ch);
                    }
                    AV_CODEC_ID_ADPCM_XMD => {
                        tmp = i64::from(blocks) * 32;
                    }
                    AV_CODEC_ID_ADPCM_IMA_CITRIX => {
                        if bps != 2 || ch > 2 || ba < 4 * ch || (ch == 2 && ba % 8 != 0) {
                            return 0;
                        }
                        tmp = i64::from(blocks) * (1 + i64::from(ba / ch - 4) * 4);
                    }
                    _ => {}
                }
                if tmp != 0 {
                    if tmp != i64::from(tmp as i32) {
                        return 0;
                    }
                    return tmp as i32;
                }
            }

            if bps > 0 {
                /* calc from frame_bytes, channels, and bits_per_coded_sample */
                match id {
                    AV_CODEC_ID_PCM_DVD => {
                        if bps < 4 || frame_bytes < 3 {
                            return 0;
                        }
                        return 2 * ((frame_bytes - 3) / ((bps * 2 / 8) * ch));
                    }
                    AV_CODEC_ID_PCM_BLURAY => {
                        if bps < 4 || frame_bytes < 4 {
                            return 0;
                        }
                        return (frame_bytes - 4) / (((ch + 1) & !1) * bps / 8);
                    }
                    AV_CODEC_ID_S302M => {
                        return 2 * (frame_bytes / ((bps + 4) / 4)) / ch;
                    }
                    _ => {}
                }
            }
        }
    }

    /* Fall back on using frame_size */
    if frame_size > 1 && frame_bytes != 0 {
        return frame_size;
    }

    // For WMA we currently have no other means to calculate duration thus we
    // do it here by assuming CBR, which is true for all known cases.
    if bitrate > 0 && frame_bytes > 0 && sr > 0 && ba > 1 {
        if id == AV_CODEC_ID_WMAV1 || id == AV_CODEC_ID_WMAV2 {
            return ((i64::from(frame_bytes) * 8 * i64::from(sr)) / bitrate) as i32;
        }
    }

    0
}

/// `av_get_audio_frame_duration2`.
#[must_use]
pub fn av_get_audio_frame_duration2(par: &AVCodecParameters, frame_bytes: i32) -> i32 {
    let duration = get_audio_frame_duration(
        par.codec_id,
        par.sample_rate,
        par.ch_layout.nb_channels,
        par.block_align,
        par.codec_tag,
        par.bits_per_coded_sample,
        par.bit_rate,
        &par.extradata,
        par.frame_size,
        frame_bytes,
    );
    duration.max(0)
}

/// `ff_parse_specific_params` (riffenc.c): returns
/// `(au_rate, au_ssize, au_scale)`.
#[allow(clippy::similar_names)]
#[must_use]
pub fn ff_parse_specific_params(st: &rustmpeg_format_core::context::AVStream) -> (i32, i32, i32) {
    let par = &st.codecpar;
    let mut audio_frame_size = av_get_audio_frame_duration2(par, 0);
    if audio_frame_size == 0 {
        audio_frame_size = par.frame_size;
    }
    let au_ssize = par.block_align;
    let (mut au_scale, mut au_rate);
    if audio_frame_size != 0 && par.sample_rate != 0 {
        au_scale = audio_frame_size;
        au_rate = par.sample_rate;
    } else if par.codec_type == AVMEDIA_TYPE_VIDEO
        || par.codec_type == AVMEDIA_TYPE_DATA
        || par.codec_type == AVMEDIA_TYPE_SUBTITLE
    {
        au_scale = st.time_base.num;
        au_rate = st.time_base.den;
    } else {
        au_scale = if par.block_align != 0 {
            par.block_align * 8
        } else {
            8
        };
        au_rate = if par.bit_rate != 0 {
            par.bit_rate as i32
        } else {
            8 * par.sample_rate
        };
    }
    let gcd = rustmpeg_util::av_gcd(i64::from(au_scale), i64::from(au_rate));
    // C divides by gcd unconditionally; gcd == 0 (0/0 rational) would be UB
    // there, so it is guarded here.
    if gcd > 0 {
        au_scale /= gcd as i32;
        au_rate /= gcd as i32;
    }
    (au_rate, au_ssize, au_scale)
}
