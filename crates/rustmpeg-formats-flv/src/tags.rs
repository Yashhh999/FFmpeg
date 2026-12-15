//! FLV common header constants — port of `libavformat/flv.h` (release/9.1).
//!
//! Offsets/masks for packed audio and video flags, tag types, stream type
//! indices, enhanced-FLV packet types and the AMF0 data type tags.

// Offsets for packed values.
pub const FLV_AUDIO_SAMPLESSIZE_OFFSET: u8 = 1;
pub const FLV_AUDIO_SAMPLERATE_OFFSET: u8 = 2;
pub const FLV_AUDIO_CODECID_OFFSET: u8 = 4;
pub const FLV_VIDEO_FRAMETYPE_OFFSET: u8 = 4;

/// Extended VideoTagHeader (`FLV_IS_EX_HEADER`).
pub const FLV_IS_EX_HEADER: u8 = 0x80;

// Bitmasks to isolate specific values.
pub const FLV_AUDIO_CHANNEL_MASK: u8 = 0x01;
pub const FLV_AUDIO_SAMPLESIZE_MASK: u8 = 0x02;
pub const FLV_AUDIO_SAMPLERATE_MASK: u8 = 0x0c;
pub const FLV_AUDIO_CODECID_MASK: u8 = 0xf0;

pub const FLV_VIDEO_CODECID_MASK: u8 = 0x0f;
pub const FLV_VIDEO_FRAMETYPE_MASK: u8 = 0x70;

pub const AMF_END_OF_OBJECT: u8 = 0x09;

pub const KEYFRAMES_TAG: &str = "keyframes";
pub const KEYFRAMES_TIMESTAMP_TAG: &str = "times";
pub const KEYFRAMES_BYTEOFFSET_TAG: &str = "filepositions";

pub const FLV_HEADER_FLAG_HASVIDEO: u8 = 1;
pub const FLV_HEADER_FLAG_HASAUDIO: u8 = 4;

/// `enum FlvTagType`.
pub const FLV_TAG_TYPE_AUDIO: u8 = 0x08;
pub const FLV_TAG_TYPE_VIDEO: u8 = 0x09;
pub const FLV_TAG_TYPE_META: u8 = 0x12;

/// `FLV_STREAM_TYPE_*` indices.
pub const FLV_STREAM_TYPE_VIDEO: usize = 0;
pub const FLV_STREAM_TYPE_AUDIO: usize = 1;
pub const FLV_STREAM_TYPE_SUBTITLE: usize = 2;
pub const FLV_STREAM_TYPE_DATA: usize = 3;
pub const FLV_STREAM_TYPE_NB: usize = 4;

pub const FLV_MONO: u8 = 0;
pub const FLV_STEREO: u8 = 1;

pub const FLV_SAMPLESSIZE_8BIT: u8 = 0;
pub const FLV_SAMPLESSIZE_16BIT: u8 = 1 << FLV_AUDIO_SAMPLESSIZE_OFFSET;

pub const FLV_SAMPLERATE_SPECIAL: u8 = 0;
pub const FLV_SAMPLERATE_11025HZ: u8 = 1 << FLV_AUDIO_SAMPLERATE_OFFSET;
pub const FLV_SAMPLERATE_22050HZ: u8 = 2 << FLV_AUDIO_SAMPLERATE_OFFSET;
pub const FLV_SAMPLERATE_44100HZ: u8 = 3 << FLV_AUDIO_SAMPLERATE_OFFSET;

pub const FLV_CODECID_PCM: u8 = 0;
pub const FLV_CODECID_ADPCM: u8 = 1 << FLV_AUDIO_CODECID_OFFSET;
pub const FLV_CODECID_MP3: u8 = 2 << FLV_AUDIO_CODECID_OFFSET;
pub const FLV_CODECID_PCM_LE: u8 = 3 << FLV_AUDIO_CODECID_OFFSET;
pub const FLV_CODECID_NELLYMOSER_16KHZ_MONO: u8 = 4 << FLV_AUDIO_CODECID_OFFSET;
pub const FLV_CODECID_NELLYMOSER_8KHZ_MONO: u8 = 5 << FLV_AUDIO_CODECID_OFFSET;
pub const FLV_CODECID_NELLYMOSER: u8 = 6 << FLV_AUDIO_CODECID_OFFSET;
pub const FLV_CODECID_PCM_ALAW: u8 = 7 << FLV_AUDIO_CODECID_OFFSET;
pub const FLV_CODECID_PCM_MULAW: u8 = 8 << FLV_AUDIO_CODECID_OFFSET;
pub const FLV_CODECID_EX_HEADER: u8 = 9 << FLV_AUDIO_CODECID_OFFSET;
pub const FLV_CODECID_AAC: u8 = 10 << FLV_AUDIO_CODECID_OFFSET;
pub const FLV_CODECID_SPEEX: u8 = 11 << FLV_AUDIO_CODECID_OFFSET;

pub const FLV_CODECID_H263: u32 = 2;
pub const FLV_CODECID_SCREEN: u32 = 3;
pub const FLV_CODECID_VP6: u32 = 4;
pub const FLV_CODECID_VP6A: u32 = 5;
pub const FLV_CODECID_SCREEN2: u32 = 6;
pub const FLV_CODECID_H264: u32 = 7;
pub const FLV_CODECID_REALH263: u32 = 8;
pub const FLV_CODECID_MPEG4: u32 = 9;
/// Non-standard protocol extension in use in the wild.
pub const FLV_CODECID_X_HEVC: u32 = 12;

/// `MKBETAG(a,b,c,d)` — big-endian fourcc packing.
#[must_use]
pub const fn mkbetag(s: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*s)
}

/// `enum PacketType*` (enhanced FLV video).
pub const PACKET_TYPE_SEQUENCE_START: u8 = 0;
pub const PACKET_TYPE_CODED_FRAMES: u8 = 1;
pub const PACKET_TYPE_SEQUENCE_END: u8 = 2;
pub const PACKET_TYPE_CODED_FRAMES_X: u8 = 3;
pub const PACKET_TYPE_METADATA: u8 = 4;
pub const PACKET_TYPE_MPEG2TS_SEQUENCE_START: u8 = 5;
pub const PACKET_TYPE_MULTITRACK: u8 = 6;
pub const PACKET_TYPE_MOD_EX: u8 = 7;

/// `enum AudioPacketType*` (enhanced FLV audio).
pub const AUDIO_PACKET_TYPE_SEQUENCE_START: u8 = 0;
pub const AUDIO_PACKET_TYPE_CODED_FRAMES: u8 = 1;
pub const AUDIO_PACKET_TYPE_MULTICHANNEL_CONFIG: u8 = 4;
pub const AUDIO_PACKET_TYPE_MULTITRACK: u8 = 5;

pub const PACKET_MOD_EX_TYPE_TIMESTAMP_OFFSET_NANO: u8 = 0;

pub const AUDIO_CHANNEL_ORDER_UNSPECIFIED: u8 = 0;
pub const AUDIO_CHANNEL_ORDER_NATIVE: u8 = 1;
pub const AUDIO_CHANNEL_ORDER_CUSTOM: u8 = 2;

pub const MULTITRACK_TYPE_ONE_TRACK: u8 = 0x00;
pub const MULTITRACK_TYPE_MANY_TRACKS: u8 = 0x10;
pub const MULTITRACK_TYPE_MANY_TRACKS_MANY_CODECS: u8 = 0x20;

pub const FLV_FRAME_KEY: u8 = 1 << FLV_VIDEO_FRAMETYPE_OFFSET;
pub const FLV_FRAME_INTER: u8 = 2 << FLV_VIDEO_FRAMETYPE_OFFSET;
pub const FLV_FRAME_DISP_INTER: u8 = 3 << FLV_VIDEO_FRAMETYPE_OFFSET;
pub const FLV_FRAME_GENERATED_KEY: u8 = 4 << FLV_VIDEO_FRAMETYPE_OFFSET;
pub const FLV_FRAME_VIDEO_INFO_CMD: u8 = 5 << FLV_VIDEO_FRAMETYPE_OFFSET;

/// `AMFDataType` (flv.h).
pub mod amf_data_type {
    pub const NUMBER: u8 = 0x00;
    pub const BOOL: u8 = 0x01;
    pub const STRING: u8 = 0x02;
    pub const OBJECT: u8 = 0x03;
    pub const NULL: u8 = 0x05;
    pub const UNDEFINED: u8 = 0x06;
    pub const REFERENCE: u8 = 0x07;
    pub const MIXEDARRAY: u8 = 0x08;
    pub const OBJECT_END: u8 = 0x09;
    pub const ARRAY: u8 = 0x0a;
    pub const DATE: u8 = 0x0b;
    pub const LONG_STRING: u8 = 0x0c;
    pub const UNSUPPORTED: u8 = 0x0d;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_packing_matches_flv_h() {
        // FLV_SAMPLERATE_44100HZ | FLV_SAMPLESSIZE_16BIT | FLV_STEREO |
        // FLV_CODECID_AAC == 0xaf (the canonical AAC tag header).
        assert_eq!(
            FLV_CODECID_AAC | FLV_SAMPLERATE_44100HZ | FLV_SAMPLESSIZE_16BIT | FLV_STEREO,
            0xaf
        );
        assert_eq!(FLV_CODECID_H264 as u8 | FLV_FRAME_KEY, 0x17);
        assert_eq!(mkbetag(b"avc1"), 0x6176_6331);
    }
}
