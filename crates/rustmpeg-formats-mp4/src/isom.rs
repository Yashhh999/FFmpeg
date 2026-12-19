//! `libavformat/isom.c` (FFmpeg release/9.1) literal port: ISO Media common
//! code (MPEG-4 object/audio type tags, MOV subtitle/data tags, mdhd language
//! helpers, MPEG-4 descriptor readers and the `chan` writer).
//!
//! Workspace mappings:
//! * `AVCodecTag` is defined here (libavformat `avformat.h` type).
//! * `AVIOContext` -> `rustmpeg_format_core::aviobuf::AVIOContext`.
//! * `AVStream *st` in `ff_mp4_read_dec_config_descr()` becomes
//!   `&mut AVCodecParameters` (the function only touches `st->codecpar`).
//! * `st->codecpar->ch_layout` uses the codec-core mask view
//!   (`ChannelLayout`): `AV_CHANNEL_ORDER_UNSPEC` maps to `mask = 0`.
//! * `avpriv_mpeg4audio_get_config2()` (`libavcodec/mpeg4audio.c`) is ported
//!   privately here because it is needed by the esds decoder and is not
//!   available from another crate this crate may depend on.
//!
//! Documented limits: `av_log` diagnostics and `av_malloc` failure are not
//! modeled (Rust allocation aborts).

#![allow(non_upper_case_globals)]

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::aviobuf::AVIOContext;
use rustmpeg_util::AVERROR_INVALIDDATA;

// `isom.h` descriptor tags.
pub const MP4ODescrTag: i32 = 0x01;
pub const MP4IODescrTag: i32 = 0x02;
pub const MP4ESDescrTag: i32 = 0x03;
pub const MP4DecConfigDescrTag: i32 = 0x04;
pub const MP4DecSpecificDescrTag: i32 = 0x05;
pub const MP4SLDescrTag: i32 = 0x06;

/// `AVCodecTag` (`avformat.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AVCodecTag {
    pub id: i32,
    pub tag: u32,
}

/// `AVCodecID ff_codec_get_id(const AVCodecTag *tags, unsigned int tag)`
/// (`libavformat/utils.c`): first table entry with the same tag.
pub fn ff_codec_get_id(tags: &[AVCodecTag], tag: u32) -> i32 {
    for entry in tags {
        if entry.id == AV_CODEC_ID_NONE {
            break;
        }
        if tag == entry.tag {
            return entry.id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `MKTAG(a, b, c, d)`.
pub const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

// ---------------------------------------------------------------------------
// http://www.mp4ra.org -- ordered by muxing preference
// ---------------------------------------------------------------------------

pub const ff_mp4_obj_type: &[AVCodecTag] = &[
    AVCodecTag {
        id: AV_CODEC_ID_MOV_TEXT,
        tag: 0x08,
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG4,
        tag: 0x20,
    },
    AVCodecTag {
        id: AV_CODEC_ID_H264,
        tag: 0x21,
    },
    AVCodecTag {
        id: AV_CODEC_ID_HEVC,
        tag: 0x23,
    },
    AVCodecTag {
        id: AV_CODEC_ID_VVC,
        tag: 0x33,
    },
    AVCodecTag {
        id: AV_CODEC_ID_AAC,
        tag: 0x40,
    },
    AVCodecTag {
        id: AV_CODEC_ID_MP4ALS,
        tag: 0x40,
    }, /* 14496-3 ALS */
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: 0x61,
    }, /* MPEG-2 Main */
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: 0x60,
    }, /* MPEG-2 Simple */
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: 0x62,
    }, /* MPEG-2 SNR */
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: 0x63,
    }, /* MPEG-2 Spatial */
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: 0x64,
    }, /* MPEG-2 High */
    AVCodecTag {
        id: AV_CODEC_ID_MPEG2VIDEO,
        tag: 0x65,
    }, /* MPEG-2 422 */
    AVCodecTag {
        id: AV_CODEC_ID_AAC,
        tag: 0x66,
    }, /* MPEG-2 AAC Main */
    AVCodecTag {
        id: AV_CODEC_ID_AAC,
        tag: 0x67,
    }, /* MPEG-2 AAC Low */
    AVCodecTag {
        id: AV_CODEC_ID_AAC,
        tag: 0x68,
    }, /* MPEG-2 AAC SSR */
    AVCodecTag {
        id: AV_CODEC_ID_MP3,
        tag: 0x69,
    }, /* 13818-3 */
    AVCodecTag {
        id: AV_CODEC_ID_MP2,
        tag: 0x69,
    }, /* 11172-3 */
    AVCodecTag {
        id: AV_CODEC_ID_MPEG1VIDEO,
        tag: 0x6A,
    }, /* 11172-2 */
    AVCodecTag {
        id: AV_CODEC_ID_MP3,
        tag: 0x6B,
    }, /* 11172-3 */
    AVCodecTag {
        id: AV_CODEC_ID_MJPEG,
        tag: 0x6C,
    }, /* 10918-1 */
    AVCodecTag {
        id: AV_CODEC_ID_PNG,
        tag: 0x6D,
    },
    AVCodecTag {
        id: AV_CODEC_ID_JPEG2000,
        tag: 0x6E,
    }, /* 15444-1 */
    AVCodecTag {
        id: AV_CODEC_ID_VC1,
        tag: 0xA3,
    },
    AVCodecTag {
        id: AV_CODEC_ID_DIRAC,
        tag: 0xA4,
    },
    AVCodecTag {
        id: AV_CODEC_ID_AC3,
        tag: 0xA5,
    },
    AVCodecTag {
        id: AV_CODEC_ID_EAC3,
        tag: 0xA6,
    },
    AVCodecTag {
        id: AV_CODEC_ID_DTS,
        tag: 0xA9,
    }, /* mp4ra.org */
    AVCodecTag {
        id: AV_CODEC_ID_OPUS,
        tag: 0xAD,
    }, /* mp4ra.org */
    AVCodecTag {
        id: AV_CODEC_ID_VP9,
        tag: 0xB1,
    }, /* mp4ra.org */
    AVCodecTag {
        id: AV_CODEC_ID_TSCC2,
        tag: 0xD0,
    }, /* nonstandard, camtasia uses it */
    AVCodecTag {
        id: AV_CODEC_ID_EVRC,
        tag: 0xD1,
    }, /* nonstandard, pvAuthor uses it */
    AVCodecTag {
        id: AV_CODEC_ID_VORBIS,
        tag: 0xDD,
    }, /* nonstandard, gpac uses it */
    AVCodecTag {
        id: AV_CODEC_ID_DVD_SUBTITLE,
        tag: 0xE0,
    }, /* nonstandard, see unsupported-embedded-subs-2.mp4 */
    AVCodecTag {
        id: AV_CODEC_ID_QCELP,
        tag: 0xE1,
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG4SYSTEMS,
        tag: 0x01,
    },
    AVCodecTag {
        id: AV_CODEC_ID_MPEG4SYSTEMS,
        tag: 0x02,
    },
    AVCodecTag {
        id: AV_CODEC_ID_NONE,
        tag: 0,
    },
];

pub const ff_codec_movsubtitle_tags: &[AVCodecTag] = &[
    AVCodecTag {
        id: AV_CODEC_ID_MOV_TEXT,
        tag: mktag(b't', b'e', b'x', b't'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_MOV_TEXT,
        tag: mktag(b't', b'x', b'3', b'g'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_EIA_608,
        tag: mktag(b'c', b'6', b'0', b'8'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_NONE,
        tag: 0,
    },
];

pub const ff_codec_movdata_tags: &[AVCodecTag] = &[
    AVCodecTag {
        id: AV_CODEC_ID_BIN_DATA,
        tag: mktag(b'g', b'p', b'm', b'd'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_ITUT_T35,
        tag: mktag(b'i', b't', b'3', b'5'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_NONE,
        tag: 0,
    },
];

/// `mov_mdhd_language_map[][]` (mdhd numeric language codes to ISO 639).
const MOV_MDHD_LANGUAGE_MAP: &[&str] = &[
    "eng", // 0
    "fra", // 1
    "ger", // 2
    "ita", // 3
    "dut", // 4
    "sve", // 5
    "spa", // 6
    "dan", // 7
    "por", // 8
    "nor", // 9
    "heb", // 10
    "jpn", // 11
    "ara", // 12
    "fin", // 13
    "gre", // 14
    "ice", // 15
    "mlt", // 16
    "tur", // 17
    "hr ", // 18
    "chi", // 19
    "urd", // 20
    "hin", // 21
    "tha", // 22
    "kor", // 23
    "lit", // 24
    "pol", // 25
    "hun", // 26
    "est", // 27
    "lav", // 28
    "smi", // 29
    "fo ", // 30
    "per", // 31
    "rus", // 32
    "chi", // 33
    "",    // 34
    "iri", // 35
    "alb", // 36
    "ron", // 37
    "ces", // 38
    "slk", // 39
    "slv", // 40
    "yid", // 41
    "sr ", // 42
    "mac", // 43
    "bul", // 44
    "ukr", // 45
    "bel", // 46
    "uzb", // 47
    "kaz", // 48
    "aze", // 49
    "aze", // 50
    "arm", // 51
    "geo", // 52
    "mol", // 53
    "kir", // 54
    "tgk", // 55
    "tuk", // 56
    "mon", // 57
    "",    // 58
    "pus", // 59
    "kur", // 60
    "kas", // 61
    "snd", // 62
    "tib", // 63
    "nep", // 64
    "san", // 65
    "mar", // 66
    "ben", // 67
    "asm", // 68
    "guj", // 69
    "pa ", // 70
    "ori", // 71
    "mal", // 72
    "kan", // 73
    "tam", // 74
    "tel", // 75
    "sin", // 76
    "bur", // 77
    "khm", // 78
    "lao", // 79
    "vie", // 80
    "ind", // 81
    "tgl", // 82
    "may", // 83
    "may", // 84
    "amh", // 85
    "tir", // 86
    "orm", // 87
    "som", // 88
    "swa", // 89
    "kin", // 90
    "run", // 91
    "nya", // 92
    "mlg", // 93
    "epo", // 94
    "",    // 95
    "",    // 96
    "",    // 97
    "",    // 98
    "",    // 99
    "",    // 100
    "",    // 101
    "",    // 102
    "",    // 103
    "",    // 104
    "",    // 105
    "",    // 106
    "",    // 107
    "",    // 108
    "",    // 109
    "",    // 110
    "",    // 111
    "",    // 112
    "",    // 113
    "",    // 114
    "",    // 115
    "",    // 116
    "",    // 117
    "",    // 118
    "",    // 119
    "",    // 120
    "",    // 121
    "",    // 122
    "",    // 123
    "",    // 124
    "",    // 125
    "",    // 126
    "",    // 127
    "wel", // 128
    "baq", // 129
    "cat", // 130
    "lat", // 131
    "que", // 132
    "grn", // 133
    "aym", // 134
    "tat", // 135
    "uig", // 136
    "dzo", // 137
    "jav", // 138
];

/// C string equality on byte buffers (`strcmp` on NUL-terminated data).
fn c_str_eq(a: &[u8], b: &[u8]) -> bool {
    fn upto_nul(s: &[u8]) -> &[u8] {
        &s[..s.iter().position(|&c| c == 0).unwrap_or(s.len())]
    }
    upto_nul(a) == upto_nul(b)
}

/// `ff_mov_iso639_to_lang(const char lang[4], int mp4)`.
pub fn ff_mov_iso639_to_lang(lang: &[u8; 4], mp4: i32) -> i32 {
    let mut lang = *lang;

    /* old way, only for QT? */
    for (i, name) in MOV_MDHD_LANGUAGE_MAP.iter().enumerate() {
        if lang[0] != 0 && mp4 == 0 && c_str_eq(&lang, name.as_bytes()) {
            return i as i32;
        }
    }
    /* XXX:can we do that in mov too? */
    if mp4 == 0 {
        return -1;
    }
    /* handle undefined as such */
    if lang[0] == 0 {
        lang = *b"und\0";
    }
    /* 5 bits ASCII */
    let mut code = 0u32;
    for &byte in &lang[..3] {
        let c = byte.wrapping_sub(0x60);
        if c > 0x1f {
            return -1;
        }
        code <<= 5;
        code |= u32::from(c);
    }
    code as i32
}

/// `ff_mov_lang_to_iso639(unsigned code, char to[4])`.
pub fn ff_mov_lang_to_iso639(code: u32, to: &mut [u8; 4]) -> i32 {
    *to = [0; 4];
    /* is it the mangled iso code? */
    if code >= 0x400 && code != 0x7fff {
        let mut code = code;
        for i in (0..3).rev() {
            to[i] = (0x60 + (code & 0x1f)) as u8;
            code >>= 5;
        }
        return 1;
    }
    /* old fashion apple lang code */
    if code as usize >= MOV_MDHD_LANGUAGE_MAP.len() {
        return 0;
    }
    let name = MOV_MDHD_LANGUAGE_MAP[code as usize].as_bytes();
    if name.is_empty() || name[0] == 0 {
        return 0;
    }
    let n = name.len().min(4);
    to[..n].copy_from_slice(&name[..n]);
    1
}

/// `ff_mp4_read_descr_len(AVIOContext *pb)`.
pub fn ff_mp4_read_descr_len(pb: &mut AVIOContext) -> i32 {
    let mut len = 0i32;
    for _ in 0..4 {
        let c = pb.avio_r8();
        len = (len << 7) | (c & 0x7f);
        if c & 0x80 == 0 {
            break;
        }
    }
    len
}

/// `ff_mp4_read_descr(void *logctx, AVIOContext *pb, int *tag)`.
pub fn ff_mp4_read_descr(pb: &mut AVIOContext, tag: &mut i32) -> i32 {
    *tag = pb.avio_r8();
    ff_mp4_read_descr_len(pb)
}

/// `ff_mp4_parse_es_descr(AVIOContext *pb, int *es_id)`.
pub fn ff_mp4_parse_es_descr(pb: &mut AVIOContext, es_id: Option<&mut i32>) {
    let id = pb.avio_rb16() as i32;
    if let Some(es_id) = es_id {
        *es_id = id;
    }
    let flags = pb.avio_r8();
    if flags & 0x80 != 0 {
        // streamDependenceFlag
        pb.avio_rb16();
    }
    if flags & 0x40 != 0 {
        // URL_Flag
        let len = pb.avio_r8();
        pb.avio_skip(i64::from(len));
    }
    if flags & 0x20 != 0 {
        // OCRstreamFlag
        pb.avio_rb16();
    }
}

pub const mp4_audio_types: &[AVCodecTag] = &[
    AVCodecTag {
        id: AV_CODEC_ID_MP3ON4,
        tag: AOT_PS as u32,
    }, /* old mp3on4 draft */
    AVCodecTag {
        id: AV_CODEC_ID_MP3ON4,
        tag: AOT_L1 as u32,
    }, /* layer 1 */
    AVCodecTag {
        id: AV_CODEC_ID_MP3ON4,
        tag: AOT_L2 as u32,
    }, /* layer 2 */
    AVCodecTag {
        id: AV_CODEC_ID_MP3ON4,
        tag: AOT_L3 as u32,
    }, /* layer 3 */
    AVCodecTag {
        id: AV_CODEC_ID_MP4ALS,
        tag: AOT_ALS as u32,
    }, /* MPEG-4 ALS */
    AVCodecTag {
        id: AV_CODEC_ID_NONE,
        tag: AOT_NULL as u32,
    },
];

// ---------------------------------------------------------------------------
// MPEG-4 AudioSpecificConfig (`libavcodec/mpeg4audio.c` helpers)
// ---------------------------------------------------------------------------

// AudioObjectType values (`mpeg4audio.h`).
const AOT_NULL: i32 = 0;
const AOT_AAC_MAIN: i32 = 1;
const AOT_AAC_LC: i32 = 2;
const AOT_AAC_SSR: i32 = 3;
const AOT_AAC_LTP: i32 = 4;
const AOT_SBR: i32 = 5;
const AOT_ER_AAC_LC: i32 = 17;
const AOT_ER_BSAC: i32 = 22;
const AOT_ER_AAC_LD: i32 = 23;
const AOT_PS: i32 = 29;
const AOT_ESCAPE: i32 = 31;
const AOT_L1: i32 = 32;
const AOT_L2: i32 = 33;
const AOT_L3: i32 = 34;
const AOT_ALS: i32 = 36;
const AOT_ER_AAC_ELD: i32 = 39;
const AOT_USAC: i32 = 42;

/// `ff_mpeg4audio_sample_rates[16]`.
const FF_MPEG4AUDIO_SAMPLE_RATES: [i32; 16] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350, 0, 0,
    0,
];

/// `ff_mpeg4audio_channels[15]`.
const FF_MPEG4AUDIO_CHANNELS: [i32; 15] = [0, 1, 2, 3, 4, 5, 6, 8, 0, 0, 0, 7, 8, 24, 8];

/// `ff_mpa_freq_tab[3]` (`mpegaudiodata.c`).
const FF_MPA_FREQ_TAB: [i32; 3] = [44100, 48000, 32000];

/// `MPEG4AudioConfig`.
#[derive(Clone, Copy, Default)]
struct MPEG4AudioConfig {
    object_type: i32,
    sampling_index: i32,
    sample_rate: i32,
    chan_config: i32,
    sbr: i32,
    ext_object_type: i32,
    ext_sampling_index: i32,
    ext_sample_rate: i32,
    ext_chan_config: i32,
    channels: i32,
    ps: i32,
    frame_length_short: i32,
    frame_length: i32,
}

/// `parse_config_ALS()`.
fn parse_config_als(gb: &mut GetBitContext, c: &mut MPEG4AudioConfig) -> i32 {
    if gb.bits_left() < 112 {
        return AVERROR_INVALIDDATA;
    }

    if gb.get_bits_long(32) != mktag(b'A', b'L', b'S', 0) {
        return AVERROR_INVALIDDATA;
    }

    // override AudioSpecificConfig channel configuration and sample rate
    // which are buggy in old ALS conformance files
    c.sample_rate = gb.get_bits_long(32) as i32;

    if c.sample_rate <= 0 {
        return AVERROR_INVALIDDATA;
    }

    // skip number of samples
    gb.skip_bits_long(32);

    // read number of channels
    c.chan_config = 0;
    c.channels = gb.get_bits(16) as i32 + 1;

    0
}

/// `get_object_type()`.
fn get_object_type(gb: &mut GetBitContext) -> i32 {
    let mut object_type = gb.get_bits(5) as i32;
    if object_type == AOT_ESCAPE {
        object_type = 32 + gb.get_bits(6) as i32;
    }
    object_type
}

/// `get_sample_rate()`.
fn get_sample_rate(gb: &mut GetBitContext, index: &mut i32) -> i32 {
    *index = gb.get_bits(4) as i32;
    if *index == 0x0f {
        gb.get_bits(24) as i32
    } else {
        FF_MPEG4AUDIO_SAMPLE_RATES[*index as usize]
    }
}

/// `ff_mpeg4audio_get_config_gb()`.
fn ff_mpeg4audio_get_config_gb(
    c: &mut MPEG4AudioConfig,
    gb: &mut GetBitContext,
    sync_extension: bool,
) -> i32 {
    let start_bit_index = gb.get_bits_count();
    c.object_type = get_object_type(gb);
    c.sample_rate = get_sample_rate(gb, &mut c.sampling_index);
    c.chan_config = gb.get_bits(4) as i32;
    if c.chan_config < FF_MPEG4AUDIO_CHANNELS.len() as i32 {
        c.channels = FF_MPEG4AUDIO_CHANNELS[c.chan_config as usize];
    } else {
        return AVERROR_INVALIDDATA;
    }
    c.sbr = -1;
    c.ps = -1;
    if c.object_type == AOT_SBR
        || (c.object_type == AOT_PS
            // check for W6132 Annex YYYY draft MP3onMP4
            && !(gb.show_bits(3) & 0x03 != 0 && (gb.show_bits(9) & 0x3F) == 0))
    {
        if c.object_type == AOT_PS {
            c.ps = 1;
        }
        c.ext_object_type = AOT_SBR;
        c.sbr = 1;
        c.ext_sample_rate = get_sample_rate(gb, &mut c.ext_sampling_index);
        c.object_type = get_object_type(gb);
        if c.object_type == AOT_ER_BSAC {
            c.ext_chan_config = gb.get_bits(4) as i32;
        }
    } else {
        c.ext_object_type = AOT_NULL;
        c.ext_sample_rate = 0;
    }
    let specific_config_bitindex = gb.get_bits_count();

    if c.object_type == AOT_ALS {
        gb.skip_bits(5);
        if gb.show_bits(24) != mktag(0, b'A', b'L', b'S') {
            gb.skip_bits(24);
        }

        let ret = parse_config_als(gb, c);
        if ret < 0 {
            return ret;
        }
    }
    match c.object_type {
        AOT_AAC_MAIN | AOT_AAC_LC | AOT_AAC_SSR | AOT_AAC_LTP | AOT_ER_AAC_LC => {
            c.frame_length_short = gb.get_bits1() as i32;
            c.frame_length = if c.frame_length_short != 0 { 960 } else { 1024 };
        }
        AOT_ER_AAC_LD | AOT_ER_AAC_ELD => {
            c.frame_length_short = gb.get_bits1() as i32;
            c.frame_length = if c.frame_length_short != 0 { 480 } else { 512 };
        }
        AOT_USAC => {
            if gb.get_bits(5) == 0x1f {
                // usacSamplingFrequencyIndex
                gb.skip_bits(24); // usacSamplingFrequency
            }
            let core_sbr_frame_len_idx = gb.get_bits(3) as i32;
            c.frame_length_short =
                i32::from(core_sbr_frame_len_idx == 0 || core_sbr_frame_len_idx == 2);
            let sbr_ratio = match core_sbr_frame_len_idx {
                2 => 2,
                3 => 3,
                4 => 1,
                _ => 0,
            };

            let (ratio_mult, ratio_dec) = if sbr_ratio == 2 {
                (8, 3)
            } else if sbr_ratio == 3 {
                (2, 1)
            } else if sbr_ratio == 4 {
                (4, 1)
            } else {
                (1, 1)
            };

            let frame_length = if c.frame_length_short != 0 { 768 } else { 1024 };
            c.frame_length = (frame_length * ratio_mult) / ratio_dec;
        }
        _ => {}
    }

    if c.ext_object_type != AOT_SBR && sync_extension {
        while gb.bits_left() > 15 {
            if gb.show_bits(11) == 0x2b7 {
                // sync extension
                gb.get_bits(11);
                c.ext_object_type = get_object_type(gb);
                if c.ext_object_type == AOT_SBR {
                    c.sbr = gb.get_bits1() as i32;
                }
                if c.ext_object_type == AOT_SBR && c.sbr == 1 {
                    c.ext_sample_rate = get_sample_rate(gb, &mut c.ext_sampling_index);
                    if c.ext_sample_rate == c.sample_rate {
                        c.sbr = -1;
                    }
                }
                if gb.bits_left() > 11 && gb.get_bits(11) == 0x548 {
                    c.ps = gb.get_bits1() as i32;
                }
                break;
            } else {
                gb.get_bits1(); // skip 1 bit
            }
        }
    }

    // PS requires SBR
    if c.sbr == 0 {
        c.ps = 0;
    }
    // Limit implicit PS to the HE-AACv2 Profile
    if (c.ps == -1 && c.object_type != AOT_AAC_LC) || c.channels & !0x01 != 0 {
        c.ps = 0;
    }

    specific_config_bitindex - start_bit_index
}

/// `avpriv_mpeg4audio_get_config2()` with `sync_extension = 1`.
fn mpeg4audio_get_config2(buf: &[u8]) -> Result<MPEG4AudioConfig, i32> {
    if buf.is_empty() {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut gb = GetBitContext::init_get_bits(buf);
    let mut c = MPEG4AudioConfig::default();
    let ret = ff_mpeg4audio_get_config_gb(&mut c, &mut gb, true);
    if ret < 0 {
        Err(ret)
    } else {
        Ok(c)
    }
}

/// `avpriv_mpeg4audio_get_config2()` (`sync_extension = 1`), sample rate
/// only: shared with the IAMF codec-config parser.
pub(crate) fn mpeg4audio_get_config2_sample_rate(buf: &[u8]) -> Result<i32, i32> {
    Ok(mpeg4audio_get_config2(buf)?.sample_rate)
}

// ---------------------------------------------------------------------------
// esds parsing
// ---------------------------------------------------------------------------

/// `ff_mp4_read_dec_config_descr(void *logctx, AVStream *st, AVIOContext *pb)`.
pub fn ff_mp4_read_dec_config_descr(pb: &mut AVIOContext, st: &mut AVCodecParameters) -> i32 {
    let object_type_id = pb.avio_r8();
    pb.avio_r8(); // stream type
    pb.avio_rb24(); // buffer size db
    pb.avio_rb32(); // rc_max_rate

    st.bit_rate = i64::from(pb.avio_rb32()); // avg bitrate

    let codec_id = ff_codec_get_id(ff_mp4_obj_type, object_type_id as u32);
    if codec_id != AV_CODEC_ID_NONE {
        st.codec_id = codec_id;
    }

    let mut tag = 0i32;
    let len = ff_mp4_read_descr(pb, &mut tag);
    if tag == MP4DecSpecificDescrTag {
        // As per 14496-3:2009 9.D.2.2, No decSpecificInfo is defined
        // for MPEG-1 Audio or MPEG-2 Audio; MPEG-2 AAC excluded.
        if object_type_id == 0x69 || object_type_id == 0x6b {
            return 0;
        }
        if len == 0 || (len as u32 as u64) > (1 << 30) {
            return AVERROR_INVALIDDATA;
        }

        // ff_get_extradata(): allocate + avio_read + size check
        let size = len as usize;
        st.extradata = vec![0u8; size];
        let ret = pb.avio_read(&mut st.extradata);
        if ret != len {
            st.extradata.clear();
            return if ret < 0 { ret } else { AVERROR_INVALIDDATA };
        }

        if st.codec_id == AV_CODEC_ID_AAC {
            let Ok(cfg) = mpeg4audio_get_config2(&st.extradata) else {
                return AVERROR_INVALIDDATA;
            };
            if cfg.channels != st.ch_layout.nb_channels {
                // av_channel_layout_uninit + ORDER_UNSPEC + nb_channels
                st.ch_layout = ChannelLayout {
                    mask: 0,
                    nb_channels: cfg.channels,
                };
            }
            if cfg.object_type == 29 && cfg.sampling_index < 3 {
                // old mp3on4
                st.sample_rate = FF_MPA_FREQ_TAB[cfg.sampling_index as usize];
            } else if cfg.ext_sample_rate != 0 {
                st.sample_rate = cfg.ext_sample_rate;
            } else {
                st.sample_rate = cfg.sample_rate;
            }
            match cfg.object_type {
                AOT_AAC_MAIN | AOT_AAC_LC | AOT_AAC_SSR | AOT_AAC_LTP | AOT_ER_AAC_LC
                | AOT_ER_AAC_LD | AOT_ER_AAC_ELD | AOT_USAC => {
                    st.frame_size = cfg.frame_length;
                }
                _ => {}
            }
            let id = ff_codec_get_id(mp4_audio_types, cfg.object_type as u32);
            st.codec_id = if id != AV_CODEC_ID_NONE {
                id
            } else {
                AV_CODEC_ID_AAC
            };
        }
    }
    0
}

// ---------------------------------------------------------------------------
// `chan` writing
// ---------------------------------------------------------------------------

struct MovChannelLayout {
    channel_layout: i64,
    layout_tag: u32,
}

/// `mov_channel_layout[]` (`AV_CH_LAYOUT_*` masks -> CoreAudio layout tags).
const MOV_CHANNEL_LAYOUT: &[MovChannelLayout] = &[
    MovChannelLayout {
        channel_layout: 0x4,
        layout_tag: (100 << 16) | 1,
    }, // MONO
    MovChannelLayout {
        channel_layout: 0x3,
        layout_tag: (101 << 16) | 2,
    }, // STEREO
    MovChannelLayout {
        channel_layout: 0x3,
        layout_tag: (102 << 16) | 2,
    }, // STEREO, headphones
    MovChannelLayout {
        channel_layout: 0x103,
        layout_tag: (131 << 16) | 3,
    }, // 2.1 (back)
    MovChannelLayout {
        channel_layout: 0x33,
        layout_tag: (132 << 16) | 4,
    }, // 2.2
    MovChannelLayout {
        channel_layout: 0x603,
        layout_tag: (132 << 16) | 4,
    }, // 2.2 (side)
    MovChannelLayout {
        channel_layout: 0x33,
        layout_tag: (108 << 16) | 4,
    }, // quad
    MovChannelLayout {
        channel_layout: 0x7,
        layout_tag: (113 << 16) | 3,
    }, // surround
    MovChannelLayout {
        channel_layout: 0x107,
        layout_tag: (115 << 16) | 4,
    }, // 4.0
    MovChannelLayout {
        channel_layout: 0x37,
        layout_tag: (117 << 16) | 5,
    }, // 5.0(back)
    MovChannelLayout {
        channel_layout: 0x607,
        layout_tag: (117 << 16) | 5,
    }, // 5.0
    MovChannelLayout {
        channel_layout: 0x3F,
        layout_tag: (121 << 16) | 6,
    }, // 5.1(back)
    MovChannelLayout {
        channel_layout: 0x60F,
        layout_tag: (121 << 16) | 6,
    }, // 5.1
    MovChannelLayout {
        channel_layout: 0x63F,
        layout_tag: (128 << 16) | 8,
    }, // 7.1
    MovChannelLayout {
        channel_layout: 0xFF,
        layout_tag: (126 << 16) | 8,
    }, // 7.1(wide)
    MovChannelLayout {
        channel_layout: 0x6000003F,
        layout_tag: (130 << 16) | 8,
    }, // SMPTE DTV
    MovChannelLayout {
        channel_layout: 0xB,
        layout_tag: (133 << 16) | 3,
    }, // 2.1
    MovChannelLayout {
        channel_layout: 0x10B,
        layout_tag: (134 << 16) | 4,
    }, // 2.1 + LFE
    MovChannelLayout {
        channel_layout: 0x3B,
        layout_tag: (135 << 16) | 4,
    }, // quad + LFE
    MovChannelLayout {
        channel_layout: 0x60B,
        layout_tag: (135 << 16) | 4,
    }, // 2.2 + LFE
    MovChannelLayout {
        channel_layout: 0xF,
        layout_tag: (136 << 16) | 4,
    }, // 3.1
    MovChannelLayout {
        channel_layout: 0x10F,
        layout_tag: (137 << 16) | 5,
    }, // 4.1
];

// ---------------------------------------------------------------------------
// DASH role -> track kind
// ---------------------------------------------------------------------------

use rustmpeg_format_core::context::disposition;

/// `MP4TrackKindValueMapping` (`isom.h`).
pub struct MP4TrackKindValueMapping {
    pub disposition: i32,
    pub value: &'static str,
}

/// `MP4TrackKindMapping` (`isom.h`).
pub struct MP4TrackKindMapping {
    pub scheme_uri: &'static str,
    pub value_maps: &'static [MP4TrackKindValueMapping],
}

const DASH_ROLE_MAP: &[MP4TrackKindValueMapping] = &[
    MP4TrackKindValueMapping {
        disposition: disposition::HEARING_IMPAIRED | disposition::CAPTIONS,
        value: "caption",
    },
    MP4TrackKindValueMapping {
        disposition: disposition::COMMENT,
        value: "commentary",
    },
    MP4TrackKindValueMapping {
        disposition: disposition::VISUAL_IMPAIRED | disposition::DESCRIPTIONS,
        value: "description",
    },
    MP4TrackKindValueMapping {
        disposition: disposition::DUB,
        value: "dub",
    },
    MP4TrackKindValueMapping {
        disposition: disposition::FORCED,
        value: "forced-subtitle",
    },
    MP4TrackKindValueMapping {
        disposition: 0,
        value: "",
    },
];

/// `ff_mov_track_kind_table[]`.
pub const FF_MOV_TRACK_KIND_TABLE: &[MP4TrackKindMapping] = &[
    MP4TrackKindMapping {
        scheme_uri: "urn:mpeg:dash:role:2011",
        value_maps: DASH_ROLE_MAP,
    },
    MP4TrackKindMapping {
        scheme_uri: "",
        value_maps: &[],
    },
];

/// `avio_wb32()` (`avio.h` inline).
fn avio_wb32(pb: &mut AVIOContext, val: u32) {
    pb.avio_write(&val.to_be_bytes());
}

/// `ff_mov_write_chan(AVIOContext *pb, int64_t channel_layout)`.
pub fn ff_mov_write_chan(pb: &mut AVIOContext, channel_layout: i64) {
    let mut layout_tag = 0u32;

    for layouts in MOV_CHANNEL_LAYOUT {
        if channel_layout == layouts.channel_layout {
            layout_tag = layouts.layout_tag;
            break;
        }
    }

    if layout_tag != 0 {
        avio_wb32(pb, layout_tag); // mChannelLayoutTag
        avio_wb32(pb, 0); // mChannelBitmap
    } else {
        avio_wb32(pb, 0x10000); // kCAFChannelLayoutTag_UseChannelBitmap
        avio_wb32(pb, channel_layout as u32);
    }
    avio_wb32(pb, 0); // mNumberChannelDescriptions
}
