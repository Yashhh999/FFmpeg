//! Elementary stream header parsing used both for `codecpar` probing and
//! for the parser-equivalent packetizers (`AVSTREAM_PARSE_FULL` mirroring).
//!
//! Ports of the header parsers FFmpeg's decoders/parsers use:
//! - MPEG-1/2 video sequence header (`mpegvideo_parser.c`,
//!   `mpeg12data.c` frame rate table)
//! - MPEG audio header (`mpegaudiodecheader.c`)
//! - AC-3/E-AC-3 header (`ac3_parser.c`/`ac3tab.c` frame size table)
//! - DVD LPCM substream header (`pcm-dvd.c`)
//! - DTS core header (`dca.c` sample-rate table)

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::context::AVStream;

/// `ff_mpeg12_frame_rate_tab` (mpeg12data.c).
pub const MPEG12_FRAME_RATE_TAB: [(i32, i32); 16] = [
    (0, 0),
    (24000, 1001),
    (24, 1),
    (25, 1),
    (30000, 1001),
    (30, 1),
    (50, 1),
    (60000, 1001),
    (60, 1),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
];

/// Parsed MPEG audio frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MpgaHeader {
    pub codec_id: i32,
    pub sample_rate: i32,
    pub channels: i32,
    /// Frame size in bytes (0 for free format).
    pub frame_size: usize,
    /// Samples per frame.
    pub samples: u32,
    pub layer: u8,
}

const MPEG1_L1_BR: [u32; 16] = [
    0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 0,
];
const MPEG1_L2_BR: [u32; 16] = [
    0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 0,
];
const MPEG1_L3_BR: [u32; 16] = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
];
const MPEG2_L1_BR: [u32; 16] = [
    0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 0,
];
const MPEG2_L23_BR: [u32; 16] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0,
];

/// Parse an MPEG audio (MP1/MP2/MP3) header at `buf[0]`.
#[must_use]
pub fn parse_mpga_header(buf: &[u8]) -> Option<MpgaHeader> {
    if buf.len() < 4 {
        return None;
    }
    let (b0, b1, b2) = (buf[0], buf[1], buf[2]);
    if b0 != 0xFF || (b1 & 0xE0) != 0xE0 {
        return None;
    }
    let version = (b1 >> 3) & 0x03; // 3=MPEG1, 2=MPEG2, 0=MPEG2.5
    let layer_bits = (b1 >> 1) & 0x03; // 1=L3, 2=L2, 3=L1
    if version == 1 || layer_bits == 0 {
        return None;
    }
    let br_idx = (b2 >> 4) & 0x0F;
    let sr_idx = (b2 >> 2) & 0x03;
    let padding = u32::from((b2 >> 1) & 1);
    if br_idx == 0 || br_idx == 15 || sr_idx == 3 {
        return None;
    }
    let bitrate_kbps = if version == 3 {
        match layer_bits {
            3 => MPEG1_L1_BR[br_idx as usize],
            2 => MPEG1_L2_BR[br_idx as usize],
            _ => MPEG1_L3_BR[br_idx as usize],
        }
    } else {
        match layer_bits {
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
    let (frame_bytes, samples) = match layer_bits {
        3 => ((12 * bitrate / sample_rate + padding) * 4, 384u32),
        2 => (144 * bitrate / sample_rate + padding, 1152u32),
        _ => {
            if version == 3 {
                (144 * bitrate / sample_rate + padding, 1152u32)
            } else {
                (72 * bitrate / sample_rate + padding, 576u32)
            }
        }
    };
    if frame_bytes < 4 {
        return None;
    }
    let codec_id = match layer_bits {
        3 => AV_CODEC_ID_MP1,
        2 => AV_CODEC_ID_MP2,
        _ => AV_CODEC_ID_MP3,
    };
    let channels = if ((b2 >> 6) & 3) == 3 { 1 } else { 2 };
    Some(MpgaHeader {
        codec_id,
        sample_rate: sample_rate as i32,
        channels,
        frame_size: frame_bytes as usize,
        samples,
        layer: (4 - layer_bits) as u8,
    })
}

/// AC-3 frame size in 16-bit words for 48 kHz, indexed by `frmsizecod`.
const AC3_FRMSIZE_48: [u16; 38] = [
    64, 64, 80, 80, 96, 96, 112, 112, 128, 128, 160, 160, 192, 192, 224, 224, 256, 256, 320, 320,
    384, 384, 448, 448, 512, 512, 640, 640, 768, 768, 896, 896, 1024, 1024, 1280, 1280, 1536, 1536,
];
/// AC-3 frame size in 16-bit words for 44.1 kHz (`frmsizecod / 2`).
const AC3_FRMSIZE_44: [u16; 19] = [
    69, 87, 104, 121, 139, 174, 208, 243, 278, 348, 417, 487, 557, 696, 835, 975, 1114, 1253, 1393,
];

/// Parsed AC-3/E-AC-3 header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ac3Header {
    pub codec_id: i32,
    pub sample_rate: i32,
    pub channels: i32,
    pub frame_size: usize,
    pub samples: u32,
}

/// `ff_ac3_channel_counts[acmod]` (ac3tab.c): channels without LFE.
const AC3_CHANNEL_COUNTS: [i32; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

/// Parse an AC-3/E-AC-3 header at `buf[0]`.
#[must_use]
pub fn parse_ac3_header(buf: &[u8]) -> Option<Ac3Header> {
    if buf.len() < 7 || buf[0] != 0x0B || buf[1] != 0x77 {
        return None;
    }
    // Bit reader over the header bytes (big endian).
    let mut bits = BitReader::new(&buf[2..]);
    let _crc1 = bits.read(16)?;
    let fscod = bits.read(2)? as usize;
    let frmsizecod = bits.read(6)? as usize;
    let bsid = bits.read(5)?;
    let _bsmod = bits.read(3)?;
    let acmod = bits.read(3)? as usize;
    if acmod > 7 {
        return None;
    }
    if (acmod & 1) != 0 && acmod != 1 {
        let _cmixlev = bits.read(2)?;
    }
    if acmod & 4 != 0 {
        let _surmixlev = bits.read(2)?;
    }
    if acmod == 2 {
        let _dsurmod = bits.read(2)?;
    }
    let lfeon = bits.read(1)?;
    if bsid <= 10 {
        // AC-3
        if fscod == 3 || frmsizecod > 37 {
            return None;
        }
        let words = match fscod {
            0 => AC3_FRMSIZE_48[frmsizecod],
            1 => AC3_FRMSIZE_44[frmsizecod / 2],
            _ => AC3_FRMSIZE_48[frmsizecod] * 3 / 2,
        };
        let size = words as usize * 2;
        if size < 6 {
            return None;
        }
        let sample_rate = [48000, 44100, 32000][fscod];
        Some(Ac3Header {
            codec_id: AV_CODEC_ID_AC3,
            sample_rate,
            channels: AC3_CHANNEL_COUNTS[acmod] + lfeon as i32,
            frame_size: size,
            samples: 1536,
        })
    } else {
        // E-AC-3: frame size is 11 bits right after the 16-bit syncword/strmtyp
        // header. Re-read from the start of the header.
        let frmsiz = ((u32::from(buf[2]) & 0x07) << 8) | u32::from(buf[3]);
        let size = (frmsiz as usize + 1) * 2;
        let fscod = buf[4] >> 6;
        let numblkscod = (buf[4] >> 4) & 0x03;
        let sample_rate = match fscod {
            0 => 48000,
            1 => 44100,
            2 => 32000,
            _ => 48000,
        };
        let blocks = match numblkscod {
            0 => 1,
            1 => 2,
            2 => 3,
            _ => 6,
        };
        Some(Ac3Header {
            codec_id: AV_CODEC_ID_EAC3,
            sample_rate,
            channels: AC3_CHANNEL_COUNTS[acmod] + lfeon as i32,
            frame_size: size,
            samples: blocks * 256,
        })
    }
}

/// DVD LPCM header (`pcm_dvd`): sample rate index, channels, bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LpcmHeader {
    pub sample_rate: i32,
    pub channels: i32,
    pub bits_per_sample: i32,
}

/// `lpcm_freq_tab` (mpeg.h).
pub const LPCM_FREQ_TAB: [i32; 4] = [48000, 96000, 44100, 32000];

/// Parse the 6-byte DVD LPCM substream header.
#[must_use]
pub fn parse_lpcm_header(buf: &[u8]) -> Option<LpcmHeader> {
    if buf.len() < 6 {
        return None;
    }
    // header[4]: emphasis(1) mute(1) frame number(1)? DVD spec layout used by
    // FFmpeg's pcm-dvd decoder: byte 4 = audio frame info:
    //   bits 7-6: reserved, 5-4: sample rate index, 3: reserved,
    //   2-0: channels - 1
    let sample_rate = LPCM_FREQ_TAB[usize::from((buf[4] >> 4) & 3)];
    let channels = i32::from(buf[4] & 7) + 1;
    let bits_per_sample = match (buf[5] >> 6) & 3 {
        0 => 16,
        1 => 20,
        2 => 24,
        _ => 16,
    };
    Some(LpcmHeader {
        sample_rate,
        channels,
        bits_per_sample,
    })
}

/// Parsed DTS core header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DtsHeader {
    pub sample_rate: i32,
    pub channels: i32,
    pub frame_size: usize,
    pub samples: u32,
}

const DTS_SAMPLE_RATES: [i32; 16] = [
    0, 8000, 16000, 32000, 0, 0, 11025, 22050, 44100, 0, 0, 12000, 24000, 48000, 96000, 192000,
];

/// Parse a DTS core frame header at `buf[0]` (`0x7FFE8001`).
#[must_use]
pub fn parse_dts_header(buf: &[u8]) -> Option<DtsHeader> {
    if buf.len() < 12 {
        return None;
    }
    if buf[0] != 0x7f || buf[1] != 0xfe || buf[2] != 0x80 || buf[3] != 0x01 {
        return None;
    }
    let mut bits = BitReader::new(&buf[4..]);
    let _frame_type = bits.read(1)?;
    let _deficit = bits.read(5)?;
    let _crc = bits.read(1)?;
    let npcm = bits.read(7)?;
    let sfreq = bits.read(4)? as usize;
    let nblks = bits.read(5)?;
    let fsize = bits.read(14)?;
    let amode = bits.read(6)?;
    let sample_rate = DTS_SAMPLE_RATES[sfreq];
    if sample_rate == 0 {
        return None;
    }
    let channels = match amode {
        0 => 1,
        1 => 2,
        2 => 2,
        3 => 2,
        4 => 2,
        5 => 2,
        6 => 2,
        7 => 2,
        8 => 2,
        9 => 2,
        _ => 2,
    };
    let _ = npcm;
    Some(DtsHeader {
        sample_rate,
        channels,
        frame_size: fsize as usize + 1,
        samples: (nblks + 1) * 32,
    })
}

/// Parsed MPEG-1/2 video sequence header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mpeg12Header {
    pub codec_id: i32,
    pub width: i32,
    pub height: i32,
    pub framerate: (i32, i32),
    pub bit_rate: i32,
    pub has_sequence_extension: bool,
}

/// Scan an elementary stream for an MPEG-1/2 sequence header and determine
/// MPEG-1 vs MPEG-2 from an adjacent sequence extension.
#[must_use]
pub fn parse_mpeg12_header(data: &[u8]) -> Option<Mpeg12Header> {
    let mut i = 0usize;
    while i + 8 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            let sc = data[i + 3];
            if sc == 0xb3 {
                let b0 = data[i + 4];
                let b1 = data[i + 5];
                let b2 = data[i + 6];
                let b3 = data[i + 7];
                let width = (i32::from(b0) << 4) | i32::from(b1 >> 4);
                let height = (i32::from(b1 & 0x0f) << 8) | i32::from(b2);
                let frame_rate_index = usize::from(b3 & 0xf);
                let bit_rate = if i + 11 <= data.len() {
                    (i32::from(data[i + 8]) << 10)
                        | (i32::from(data[i + 9]) << 2)
                        | i32::from(data[i + 10] >> 6)
                } else {
                    0
                };
                // Look for a sequence extension before the first picture/slice.
                let mut j = i + 4;
                let mut has_seq_ext = false;
                while j + 4 <= data.len() {
                    if data[j] == 0 && data[j + 1] == 0 && data[j + 2] == 1 {
                        let sc2 = data[j + 3];
                        if sc2 == 0xb5 && j + 4 < data.len() && (data[j + 4] >> 4) == 1 {
                            has_seq_ext = true;
                            break;
                        }
                        if sc2 == 0x00 || (0x01..=0xaf).contains(&sc2) {
                            break;
                        }
                        j += 4;
                    } else {
                        j += 1;
                    }
                }
                let codec_id = if has_seq_ext {
                    AV_CODEC_ID_MPEG2VIDEO
                } else {
                    AV_CODEC_ID_MPEG1VIDEO
                };
                return Some(Mpeg12Header {
                    codec_id,
                    width,
                    height,
                    framerate: MPEG12_FRAME_RATE_TAB[frame_rate_index],
                    bit_rate,
                    has_sequence_extension: has_seq_ext,
                });
            }
        }
        i += 1;
    }
    None
}

/// Conservative H.264 Annex-B detection (SPS/PPS/AUD NAL at stream start).
#[must_use]
pub fn looks_like_h264(data: &[u8]) -> bool {
    let mut i = 0usize;
    while i + 4 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            let nal = data[i + 3] & 0x1f;
            if nal == 7 || nal == 9 || nal == 6 {
                return true;
            }
            if nal == 1 || nal == 5 {
                return false;
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    false
}

/// Fill `codecpar` fields of `st` from the first elementary payload bytes,
/// mirroring what FFmpeg's `find_stream_info` parsers/decoders deduce.
/// Only unset fields are filled, so repeated calls are harmless.
pub fn probe_stream_params(st: &mut AVStream, data: &[u8]) {
    match st.codecpar.codec_type {
        AVMEDIA_TYPE_VIDEO => {
            let cid = st.codecpar.codec_id;
            if st.codecpar.width != 0 && cid != AV_CODEC_ID_NONE {
                return;
            }
            if cid == AV_CODEC_ID_NONE
                || cid == AV_CODEC_ID_MPEG1VIDEO
                || cid == AV_CODEC_ID_MPEG2VIDEO
            {
                if let Some(h) = parse_mpeg12_header(data) {
                    if st.codecpar.width == 0 {
                        st.codecpar.width = h.width;
                        st.codecpar.height = h.height;
                        st.codecpar.framerate =
                            rustmpeg_util::AVRational::new(h.framerate.0, h.framerate.1);
                    }
                    if cid == AV_CODEC_ID_NONE {
                        st.codecpar.codec_id = h.codec_id;
                    }
                }
            }
            if st.codecpar.codec_id == AV_CODEC_ID_NONE {
                if looks_like_h264(data) {
                    st.codecpar.codec_id = AV_CODEC_ID_H264;
                } else if data.len() >= 4 && data[0] == 0 && data[1] == 0 && data[2] == 1 {
                    st.codecpar.codec_id = match data[3] {
                        0xb0 => AV_CODEC_ID_MPEG4,
                        0x0f => AV_CODEC_ID_VC1,
                        _ => AV_CODEC_ID_NONE,
                    };
                }
            }
        }
        AVMEDIA_TYPE_AUDIO => {
            let cid = st.codecpar.codec_id;
            if st.codecpar.sample_rate != 0 {
                return;
            }
            if matches!(cid, AV_CODEC_ID_MP2 | AV_CODEC_ID_MP3 | AV_CODEC_ID_MP1) {
                if st.codecpar.sample_rate == 0 {
                    if let Some(idx) = find_mpga_sync(data) {
                        if let Some(h) = parse_mpga_header(&data[idx..]) {
                            st.codecpar.sample_rate = h.sample_rate;
                            st.codecpar.ch_layout =
                                rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(
                                    if h.channels == 1 { 0x4 } else { 0x3 },
                                );
                            st.codecpar.codec_id = h.codec_id;
                        }
                    }
                }
            } else if matches!(cid, AV_CODEC_ID_AC3 | AV_CODEC_ID_EAC3) {
                if st.codecpar.sample_rate == 0 {
                    if let Some(idx) = find_ac3_sync(data) {
                        if let Some(h) = parse_ac3_header(&data[idx..]) {
                            st.codecpar.sample_rate = h.sample_rate;
                            let mask = match h.channels {
                                1 => 0x4,
                                2 => 0x3,
                                3 => 0x103, // 2.1: FL+FR+LFE
                                6 => 0x3f,
                                _ => 0,
                            };
                            st.codecpar.ch_layout =
                                rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(mask);
                            if cid == AV_CODEC_ID_AC3 || cid == AV_CODEC_ID_EAC3 {
                                st.codecpar.codec_id = h.codec_id;
                            }
                        }
                    }
                }
            } else if cid == AV_CODEC_ID_PCM_DVD || cid == AV_CODEC_ID_PCM_DVDA {
                if st.codecpar.sample_rate == 0 {
                    if let Some(h) = parse_lpcm_header(data) {
                        st.codecpar.sample_rate = h.sample_rate;
                        st.codecpar.ch_layout =
                            rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(
                                (1u64 << h.channels.min(63)) - 1,
                            );
                        st.codecpar.bits_per_coded_sample = h.bits_per_sample;
                    }
                }
            } else if cid == AV_CODEC_ID_DTS {
                if st.codecpar.sample_rate == 0 {
                    if let Some(idx) = find_dts_sync(data) {
                        if let Some(h) = parse_dts_header(&data[idx..]) {
                            st.codecpar.sample_rate = h.sample_rate;
                            if h.channels == 1 {
                                st.codecpar.ch_layout =
                                    rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(0x4);
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Find the first MPEG audio sync word in `data`.
#[must_use]
pub fn find_mpga_sync(data: &[u8]) -> Option<usize> {
    (0..data.len().saturating_sub(3)).find(|&i| {
        data[i] == 0xff && (data[i + 1] & 0xe0) == 0xe0 && parse_mpga_header(&data[i..]).is_some()
    })
}

/// Find the first AC-3 sync word in `data`.
#[must_use]
pub fn find_ac3_sync(data: &[u8]) -> Option<usize> {
    (0..data.len().saturating_sub(6))
        .find(|&i| data[i] == 0x0b && data[i + 1] == 0x77 && parse_ac3_header(&data[i..]).is_some())
}

/// Find the first DTS sync word in `data`.
#[must_use]
pub fn find_dts_sync(data: &[u8]) -> Option<usize> {
    (0..data.len().saturating_sub(11)).find(|&i| {
        data[i] == 0x7f
            && data[i + 1] == 0xfe
            && data[i + 2] == 0x80
            && data[i + 3] == 0x01
            && parse_dts_header(&data[i..]).is_some()
    })
}

/// Big-endian MSB-first bit reader.
pub struct BitReader<'a> {
    data: &'a [u8],
    bitpos: usize,
}

impl<'a> BitReader<'a> {
    #[must_use]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bitpos: 0 }
    }

    /// Read `n` bits (n <= 32); `None` past the end.
    pub fn read(&mut self, n: u32) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = *self.data.get(self.bitpos >> 3)?;
            let bit = (byte >> (7 - (self.bitpos & 7))) & 1;
            v = (v << 1) | u32::from(bit);
            self.bitpos += 1;
        }
        Some(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mp2_header() {
        // MPEG-1 Layer II 128 kbps 48 kHz no padding -> 384 bytes.
        let h = parse_mpga_header(&[0xFF, 0xFD, 0x84, 0x00]).unwrap();
        assert_eq!(h.codec_id, AV_CODEC_ID_MP2);
        assert_eq!(h.sample_rate, 48000);
        assert_eq!(h.channels, 2);
        assert_eq!(h.frame_size, 384);
        assert_eq!(h.samples, 1152);
        assert_eq!(h.layer, 2);
    }

    #[test]
    fn mp3_header() {
        // MPEG-1 Layer III 128 kbps 44.1 kHz -> 417 bytes.
        let h = parse_mpga_header(&[0xFF, 0xFB, 0x90, 0x00]).unwrap();
        assert_eq!(h.codec_id, AV_CODEC_ID_MP3);
        assert_eq!(h.sample_rate, 44100);
        assert_eq!(h.frame_size, 417);
    }

    #[test]
    fn ac3_header_parses() {
        // 48 kHz, frmsizecod=16, bsid=8, acmod=2 (stereo), no lfe.
        let h = parse_ac3_header(&[0x0B, 0x77, 0x00, 0x00, 0x10, 0x40, 0x11]).unwrap();
        assert_eq!(h.codec_id, AV_CODEC_ID_AC3);
        assert_eq!(h.sample_rate, 48000);
        assert_eq!(h.frame_size, 512);
        assert_eq!(h.samples, 1536);
    }

    #[test]
    fn mpeg2_sequence_header() {
        // Sequence header 64x48 + sequence extension.
        let mut data = Vec::new();
        data.extend_from_slice(&[
            0x00, 0x00, 0x01, 0xb3, 0x04, 0x00, 0x30, 0x24, 0x00, 0x28, 0xff,
        ]);
        data.extend_from_slice(&[0x00, 0x00, 0x01, 0xb5, 0x14, 0x8a, 0x00, 0x01, 0x00, 0x00]);
        data.extend_from_slice(&[0x00, 0x00, 0x01, 0x00, 0x00, 0x08]);
        let h = parse_mpeg12_header(&data).unwrap();
        assert_eq!(h.codec_id, AV_CODEC_ID_MPEG2VIDEO);
        assert_eq!(h.width, 64);
        assert_eq!(h.height, 48);
        assert!(h.has_sequence_extension);
    }
}
