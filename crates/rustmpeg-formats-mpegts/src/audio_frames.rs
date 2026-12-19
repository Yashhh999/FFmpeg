//! Elementary audio frame header parsing used to split PES payloads into
//! frames like FFmpeg's `AVSTREAM_PARSE_FULL` parsers do for MPEG audio
//! (`mpegaudio_parser.c`), AC-3/E-AC-3 (`ac3_parser.c`) and AAC ADTS
//! (`aac_ac3_parser.c` / `adts_header`).

use rustmpeg_codec_core::codec_id::*;

/// Result of parsing one audio frame header at the start of a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioFrameInfo {
    /// Total frame size in bytes including header.
    pub size: usize,
    /// Frame duration in 90 kHz stream ticks (`av_rescale(samples, 90000, rate)`).
    pub duration_90k: i64,
    /// Samples per frame.
    pub samples: u32,
    /// Sample rate in Hz.
    pub sample_rate: u32,
}

/// Returns true for codecs whose PES payloads are split into elementary
/// audio frames by the demuxer's parser stage.
#[must_use]
pub fn is_parsed_audio_codec(codec_id: i32) -> bool {
    matches!(
        codec_id,
        AV_CODEC_ID_MP2 | AV_CODEC_ID_MP3 | AV_CODEC_ID_AC3 | AV_CODEC_ID_EAC3 | AV_CODEC_ID_AAC
    )
}

/// Parse one audio frame header for `codec_id` at the start of `buf`.
/// Returns `None` when more bytes are needed or the sync/header is invalid.
#[must_use]
pub fn parse_audio_frame(codec_id: i32, buf: &[u8]) -> Option<AudioFrameInfo> {
    match codec_id {
        AV_CODEC_ID_MP2 | AV_CODEC_ID_MP3 => parse_mpeg_audio(buf),
        AV_CODEC_ID_AC3 | AV_CODEC_ID_EAC3 => parse_ac3(buf),
        AV_CODEC_ID_AAC => parse_adts(buf),
        _ => None,
    }
}

const MPEG1_L1_BR: [u32; 16] = [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 0];
const MPEG1_L2_BR: [u32; 16] = [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 0];
const MPEG1_L3_BR: [u32; 16] = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0];
const MPEG2_L1_BR: [u32; 16] = [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 0];
const MPEG2_L23_BR: [u32; 16] = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0];

fn parse_mpeg_audio(buf: &[u8]) -> Option<AudioFrameInfo> {
    if buf.len() < 4 {
        return None;
    }
    let b0 = buf[0];
    let b1 = buf[1];
    let b2 = buf[2];
    let b3 = buf[3];
    if b0 != 0xFF || (b1 & 0xE0) != 0xE0 {
        return None;
    }
    let version = (b1 >> 3) & 0x03; // 3=MPEG1, 2=MPEG2, 0=MPEG2.5
    let layer = (b1 >> 1) & 0x03; // 1=L3, 2=L2, 3=L1
    if version == 1 || layer == 0 {
        return None;
    }
    let br_idx = (b2 >> 4) & 0x0F;
    let sr_idx = (b2 >> 2) & 0x03;
    let padding = ((b2 >> 1) & 1) as u32;
    if br_idx == 0 || br_idx == 15 || sr_idx == 3 {
        return None;
    }
    let bitrate_kbps = if version == 3 {
        match layer {
            3 => MPEG1_L1_BR[br_idx as usize],
            2 => MPEG1_L2_BR[br_idx as usize],
            _ => MPEG1_L3_BR[br_idx as usize],
        }
    } else {
        match layer {
            3 => MPEG2_L1_BR[br_idx as usize],
            _ => MPEG2_L23_BR[br_idx as usize],
        }
    };
    if bitrate_kbps == 0 {
        return None;
    }
    let base_sr = [44100u32, 48000, 32000][sr_idx as usize];
    let sample_rate = match version {
        3 => base_sr,
        2 => base_sr / 2,
        _ => base_sr / 4,
    };
    let bitrate = bitrate_kbps * 1000;
    let (frame_bytes, samples) = match layer {
        3 => {
            // Layer I: 384 samples, 4-byte slots.
            let slots = (12 * bitrate / sample_rate + padding) * 4;
            (slots, 384u32)
        }
        2 => {
            // Layer II: 1152 samples.
            (144 * bitrate / sample_rate + padding, 1152u32)
        }
        _ => {
            // Layer III.
            if version == 3 {
                (144 * bitrate / sample_rate + padding, 1152u32)
            } else {
                (72 * bitrate / sample_rate + padding, 576u32)
            }
        }
    };
    // Free-format/CRC sanity: frame must be at least 4 bytes.
    let _ = b3;
    if frame_bytes < 4 {
        return None;
    }
    let duration_90k = i64::from(samples) * 90_000 / i64::from(sample_rate);
    Some(AudioFrameInfo {
        size: frame_bytes as usize,
        duration_90k,
        samples,
        sample_rate,
    })
}

/// AC-3 frame size in 16-bit words: `ff_ac3_frame_size_tab[38][3]`
/// (indexed by frmsizecod, then fscod 0=48k / 1=44.1k / 2=32k).
const AC3_FRAME_SIZE_TAB: [[u16; 3]; 38] = [
    [64, 69, 96],
    [64, 70, 96],
    [80, 87, 120],
    [80, 88, 120],
    [96, 104, 144],
    [96, 105, 144],
    [112, 121, 168],
    [112, 122, 168],
    [128, 139, 192],
    [128, 140, 192],
    [160, 174, 240],
    [160, 175, 240],
    [192, 208, 288],
    [192, 209, 288],
    [224, 243, 336],
    [224, 244, 336],
    [256, 278, 384],
    [256, 279, 384],
    [320, 348, 480],
    [320, 349, 480],
    [384, 417, 576],
    [384, 418, 576],
    [448, 487, 672],
    [448, 488, 672],
    [512, 557, 768],
    [512, 558, 768],
    [640, 696, 960],
    [640, 697, 960],
    [768, 835, 1152],
    [768, 836, 1152],
    [896, 975, 1344],
    [896, 976, 1344],
    [1024, 1114, 1536],
    [1024, 1115, 1536],
    [1152, 1253, 1728],
    [1152, 1254, 1728],
    [1280, 1393, 1920],
    [1280, 1394, 1920],
];

fn parse_ac3(buf: &[u8]) -> Option<AudioFrameInfo> {
    if buf.len() < 5 {
        return None;
    }
    if buf[0] != 0x0B || buf[1] != 0x77 {
        return None;
    }
    // bsid lives in byte 5 (bits 3..7); wait for 6 bytes for the bsid check.
    let bsid = if buf.len() >= 6 { (buf[5] >> 3) & 0x1F } else { 0 };
    if bsid <= 10 {
        // AC-3: fscod/frmsizecod in byte 4.
        if buf.len() < 6 {
            return None;
        }
        let fscod = (buf[4] >> 6) as usize;
        let frmsizecod = (buf[4] & 0x3F) as usize;
        if frmsizecod > 37 || fscod > 2 {
            return None;
        }
        let words = AC3_FRAME_SIZE_TAB[frmsizecod][fscod];
        let size = words as usize * 2;
        if size < 6 {
            return None;
        }
        let sample_rate = [48000u32, 44100, 32000][fscod];
        let samples = 1536u32;
        Some(AudioFrameInfo {
            size,
            duration_90k: i64::from(samples) * 90_000 / i64::from(sample_rate),
            samples,
            sample_rate,
        })
    } else {
        // E-AC-3: frmsiz (11 bits, 1-based in 16-bit words) after 5-bit header.
        let frmsiz = (u32::from(buf[2] & 0x07) << 8) | u32::from(buf[3]);
        let size = (frmsiz as usize + 1) * 2;
        if size < 6 || buf.len() < 6 {
            return None;
        }
        let fscod = buf[4] >> 6;
        let numblkscod = (buf[4] >> 4) & 0x03;
        let sample_rate = match fscod {
            0 => 48000u32,
            1 => 44100,
            2 => 32000,
            _ => 48000,
        };
        let blocks: u32 = match numblkscod {
            0 => 1,
            1 => 2,
            2 => 3,
            _ => 6,
        };
        let samples = blocks * 256;
        Some(AudioFrameInfo {
            size,
            duration_90k: i64::from(samples) * 90_000 / i64::from(sample_rate),
            samples,
            sample_rate,
        })
    }
}

const AAC_SAMPLE_RATES: [u32; 13] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
];

fn parse_adts(buf: &[u8]) -> Option<AudioFrameInfo> {
    if buf.len() < 7 {
        return None;
    }
    if buf[0] != 0xFF || (buf[1] & 0xF6) != 0xF0 {
        return None;
    }
    let protection_absent = buf[1] & 0x01;
    let profile = (buf[2] >> 6) & 0x03;
    if profile == 3 {
        return None;
    }
    let sr_idx = ((buf[2] >> 2) & 0x0F) as usize;
    if sr_idx >= AAC_SAMPLE_RATES.len() {
        return None;
    }
    let channel_config = ((buf[2] & 0x01) << 2) | ((buf[3] >> 6) & 0x03);
    if channel_config == 0 {
        return None;
    }
    let frame_length = ((usize::from(buf[3] & 0x03)) << 11)
        | (usize::from(buf[4]) << 3)
        | usize::from(buf[5] >> 5);
    let header_len = if protection_absent != 0 { 7 } else { 9 };
    if frame_length < header_len {
        return None;
    }
    let blocks = u32::from(buf[6] & 0x03) + 1;
    let sample_rate = AAC_SAMPLE_RATES[sr_idx];
    let samples = 1024 * blocks;
    Some(AudioFrameInfo {
        size: frame_length,
        duration_90k: i64::from(samples) * 90_000 / i64::from(sample_rate),
        samples,
        sample_rate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mp2_48k_128k_layer2() {
        // MPEG-1 Layer II 128 kbps 48 kHz, no padding: 144*128000/48000 = 384 bytes.
        let hdr = [0xFF, 0xFD, 0x84, 0x00];
        let info = parse_mpeg_audio(&hdr).unwrap();
        assert_eq!(info.size, 384);
        assert_eq!(info.samples, 1152);
        assert_eq!(info.sample_rate, 48000);
        assert_eq!(info.duration_90k, 2160);
    }

    #[test]
    fn ac3_48k_128k() {
        // syncword, crc1(2), fscod=0 frmsizecod=16 (128 kbps) at byte 4, bsid=8.
        let hdr = [0x0B, 0x77, 0x00, 0x00, 0x10, 0x40];
        let info = parse_ac3(&hdr).unwrap();
        assert_eq!(info.size, 512);
        assert_eq!(info.samples, 1536);
        assert_eq!(info.duration_90k, 2880);
    }

    #[test]
    fn adts_48k_frame_length() {
        // 0xFFF1: MPEG-4, layer 00, no CRC. profile=1(LC), sr_idx=3(48k), ch=1.
        // frame_length = 0x0C8 = 200.
        let hdr = [0xFF, 0xF1, 0x4C, 0x40, 0x19, 0x00, 0xFC];
        let info = parse_adts(&hdr).unwrap();
        assert_eq!(info.size, 200);
        assert_eq!(info.samples, 1024);
        assert_eq!(info.duration_90k, 1920);
    }
}
