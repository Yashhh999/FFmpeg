//! DV audio parser - literal port of `libavcodec/dvaudio_parser.c` and
//! `dv_get_audio_sample_count` from `libavcodec/dvaudio.h`.
//!
//! This parser does not split or combine packets: it only derives the packet
//! duration (number of audio samples) from the DV audio header, which lives
//! at byte offset 244 of every packet. `block_align == 8640` selects the
//! 48 kHz "DSF" variant.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVAUDIO;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `dv_get_audio_sample_count` (`dvaudio.h`).
#[must_use]
pub fn dv_get_audio_sample_count(buffer: &[u8], dsf: bool) -> i32 {
    // C reads buffer[0] and buffer[3]; missing bytes are treated as zero.
    let b0 = buffer.first().copied().unwrap_or(0);
    let b3 = buffer.get(3).copied().unwrap_or(0);
    let samples = i32::from(b0 & 0x3f); // samples in this frame - min samples

    match (b3 >> 3) & 0x07 {
        0 => samples + if dsf { 1896 } else { 1580 },
        1 => samples + if dsf { 1742 } else { 1452 },
        _ => samples + if dsf { 1264 } else { 1053 },
    }
}

/// DV audio parser (`dvaudio_parser.c`).
#[derive(Debug)]
pub struct DvAudioParser {
    /// `avctx->block_align == 8640`.
    dsf: bool,
    /// `s1->duration` set by the last [`DvAudioParser::parse_packet`] call.
    pub duration: i32,
}

impl DvAudioParser {
    /// `block_align` is the codec context's block alignment (8640 = DSF).
    #[must_use]
    pub fn new(block_align: i32) -> Self {
        Self { dsf: block_align == 8640, duration: 0 }
    }

    /// `dvaudio_parse`: always returns the whole packet, only analysing it.
    pub fn parse_packet<'a>(&mut self, buf: &'a [u8]) -> &'a [u8] {
        if buf.len() >= 248 {
            self.duration = dv_get_audio_sample_count(&buf[244..], self.dsf);
        }
        buf
    }
}

impl Default for DvAudioParser {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Parser for DvAudioParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let out = self.parse_packet(data);
        if out.is_empty() {
            Ok((0, None))
        } else {
            Ok((out.len(), Some(AVPacket::new(out))))
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DVAUDIO
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passthrough_and_duration() {
        let mut p = DvAudioParser::new(0);
        let mut buf = vec![0u8; 248];
        buf[244] = 0x10; // samples = 16
        buf[247] = 0 << 3; // case 0 -> 1580
        let out = p.parse_packet(&buf);
        assert_eq!(out, &buf[..]);
        assert_eq!(p.duration, 16 + 1580);

        let mut p = DvAudioParser::new(8640);
        let out = p.parse_packet(&buf);
        assert_eq!(out.len(), 248);
        assert_eq!(p.duration, 16 + 1896);
    }

    #[test]
    fn short_packet_keeps_duration() {
        let mut p = DvAudioParser::new(0);
        p.duration = 42;
        assert_eq!(p.parse_packet(&[1, 2, 3]), &[1, 2, 3]);
        assert_eq!(p.duration, 42);
    }

    #[test]
    fn parser_trait_passthrough() {
        use rustmpeg_codec_core::traits::Parser;
        let mut p = DvAudioParser::new(0);
        let mut buf = vec![0u8; 300];
        buf[244] = 0x10;
        buf[247] = 0x08; // case 1 -> 1452 minimum
        let (consumed, pkt) = p.parse(&buf).unwrap();
        assert_eq!(consumed, buf.len());
        assert_eq!(pkt.unwrap().data(), &buf[..]);
        assert_eq!(p.duration, 16 + 1452);
        let (consumed, pkt) = p.parse(&[]).unwrap();
        assert_eq!(consumed, 0);
        assert!(pkt.is_none());
    }

    #[test]
    fn truncation_never_panics() {
        for n in 0..260 {
            let buf = vec![0xffu8; n];
            let mut p = DvAudioParser::new(8640);
            let _ = p.parse_packet(&buf);
        }
    }
}
