//! WAV codec-tag table (ff_codec_wav_tags) - verbatim from libavformat/riff.c @ 6f15ff6.
//! Order matters: first match wins (ff_codec_get_id). Generated mechanically.

pub const WAV_TAGS: &[(i32, u32)] = &[
    (278, 0x0001), // AV_CODEC_ID_PCM_S16LE
    (283, 0x0001), // AV_CODEC_ID_PCM_U8
    (290, 0x0001), // AV_CODEC_ID_PCM_S24LE
    (286, 0x0001), // AV_CODEC_ID_PCM_S32LE
    (309, 0x0001), // AV_CODEC_ID_PCM_S64LE
    (323, 0x0002), // AV_CODEC_ID_ADPCM_MS
    (299, 0x0003), // AV_CODEC_ID_PCM_F32LE
    (301, 0x0003), // AV_CODEC_ID_PCM_F64LE
    (285, 0x0006), // AV_CODEC_ID_PCM_ALAW
    (284, 0x0007), // AV_CODEC_ID_PCM_MULAW
    (430, 0x000A), // AV_CODEC_ID_WMAVOICE
    (349, 0x0010), // AV_CODEC_ID_ADPCM_IMA_OKI
    (318, 0x0011), // AV_CODEC_ID_ADPCM_IMA_WAV
    (361, 0x0011), // AV_CODEC_ID_ADPCM_ZORK
    (349, 0x0017), // AV_CODEC_ID_ADPCM_IMA_OKI
    (331, 0x0020), // AV_CODEC_ID_ADPCM_YAMAHA
    (415, 0x0022), // AV_CODEC_ID_TRUESPEECH
    (424, 0x0031), // AV_CODEC_ID_GSM_MS
    (424, 0x0032), // AV_CODEC_ID_GSM_MS
    (381, 0x0038), // AV_CODEC_ID_AMR_NB
    (446, 0x0042), // AV_CODEC_ID_G723_1
    (328, 0x0045), // AV_CODEC_ID_ADPCM_G726
    (328, 0x0014), // AV_CODEC_ID_ADPCM_G726
    (328, 0x0040), // AV_CODEC_ID_ADPCM_G726
    (501, 0x0041), // AV_CODEC_ID_G728
    (394, 0x0050), // AV_CODEC_ID_MP2
    (395, 0x0055), // AV_CODEC_ID_MP3
    (381, 0x0057), // AV_CODEC_ID_AMR_NB
    (382, 0x0058), // AV_CODEC_ID_AMR_WB
    (320, 0x0061), // AV_CODEC_ID_ADPCM_IMA_DK4
    (319, 0x0062), // AV_CODEC_ID_ADPCM_IMA_DK3
    (328, 0x0064), // AV_CODEC_ID_ADPCM_G726
    (369, 0x0069), // AV_CODEC_ID_ADPCM_IMA_XBOX
    (457, 0x0075), // AV_CODEC_ID_METASOUND
    (447, 0x0083), // AV_CODEC_ID_G729
    (396, 0x00ff), // AV_CODEC_ID_AAC
    (379, 0x0100), // AV_CODEC_ID_ADPCM_RHETOREX
    (446, 0x0111), // AV_CODEC_ID_G723_1
    (370, 0x0125), // AV_CODEC_ID_ADPCM_SANYO
    (435, 0x0130), // AV_CODEC_ID_SIPR
    (484, 0x0135), // AV_CODEC_ID_ACELP_KELVIN
    (401, 0x0160), // AV_CODEC_ID_WMAV1
    (402, 0x0161), // AV_CODEC_ID_WMAV2
    (431, 0x0162), // AV_CODEC_ID_WMAPRO
    (432, 0x0163), // AV_CODEC_ID_WMALOSSLESS
    (473, 0x0165), // AV_CODEC_ID_XMA1
    (474, 0x0166), // AV_CODEC_ID_XMA2
    (494, 0x0180), // AV_CODEC_ID_FTR
    (329, 0x0200), // AV_CODEC_ID_ADPCM_CT
    (400, 0x0215), // AV_CODEC_ID_DVAUDIO
    (400, 0x0216), // AV_CODEC_ID_DVAUDIO
    (425, 0x0270), // AV_CODEC_ID_ATRAC3
    (489, 0x028E), // AV_CODEC_ID_MSNSIREN
    (345, 0x028F), // AV_CODEC_ID_ADPCM_G722
    (492, 0x0350), // AV_CODEC_ID_MISC4
    (380, 0x0400), // AV_CODEC_ID_ADPCM_IMA_CITRIX
    (421, 0x0401), // AV_CODEC_ID_IMC
    (452, 0x0402), // AV_CODEC_ID_IAC
    (459, 0x0500), // AV_CODEC_ID_ON2AVC
    (459, 0x0501), // AV_CODEC_ID_ON2AVC
    (424, 0x1500), // AV_CODEC_ID_GSM_MS
    (415, 0x1501), // AV_CODEC_ID_TRUESPEECH
    (396, 0x1600), // AV_CODEC_ID_AAC
    (443, 0x1602), // AV_CODEC_ID_AAC_LATM
    (396, 0x1610), // AV_CODEC_ID_AAC
    (397, 0x2000), // AV_CODEC_ID_AC3
    (434, 0x2000), // AV_CODEC_ID_EAC3
    (398, 0x2001), // AV_CODEC_ID_DTS
    (463, 0x2048), // AV_CODEC_ID_SONIC
    (464, 0x2048), // AV_CODEC_ID_SONIC_LS
    (447, 0x2222), // AV_CODEC_ID_G729
    (284, 0x6c75), // AV_CODEC_ID_PCM_MULAW
    (396, 0x706d), // AV_CODEC_ID_AAC
    (396, 0x4143), // AV_CODEC_ID_AAC
    (494, 0x4180), // AV_CODEC_ID_FTR
    (387, 0x594a), // AV_CODEC_ID_XAN_DPCM
    (447, 0x729A), // AV_CODEC_ID_G729
    (494, 0x8180), // AV_CODEC_ID_FTR
    (446, 0xA100), // AV_CODEC_ID_G723_1
    (396, 0xA106), // AV_CODEC_ID_AAC
    (429, 0xA109), // AV_CODEC_ID_SPEEX
    (501, 0xCD02), // AV_CODEC_ID_G728
    (406, 0xF1AC), // AV_CODEC_ID_FLAC
    (454, 0x704F), // AV_CODEC_ID_OPUS
    (490, 0xFFFE), // AV_CODEC_ID_DFPWM
    (0, 0), // AV_CODEC_ID_NONE
];

/// `ff_codec_get_id(tags, tag)` - first match (0/NONE when absent).
pub fn wav_codec_get_id(tag: u32) -> i32 {
    WAV_TAGS.iter().find(|e| e.1 == tag).map(|e| e.0).unwrap_or(0)
}

/// Reverse: `ff_codec_get_tag` - first codec match (0 when absent).
pub fn wav_codec_get_tag(codec_id: i32) -> u32 {
    WAV_TAGS.iter().find(|e| e.0 == codec_id).map(|e| e.1).unwrap_or(0)
}
