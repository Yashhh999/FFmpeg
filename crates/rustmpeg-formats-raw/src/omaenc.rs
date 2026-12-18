//! Sony OpenMG (OMA/AA3) muxer - port of `libavformat/omaenc.c`
//! (`ff_oma_muxer`), reusing the OMA common data from [`crate::oma`]
//! (FFmpeg release/9.1).
//!
//! Output layout:
//!
//! ```text
//! ID3v2.3 tag with the "ea3" magic and no frames:
//!   "ea3", 0x03, 0x00, flags 0x00, syncsafe size 10, 10 zero padding bytes
//! EA3 header, 96 bytes:
//!   [0..3)   "EA3"
//!   [3]      0
//!   [4]      96 >> 7
//!   [5]      96 & 0x7f
//!   [6..8)   0xffff little endian (not encrypted)
//!   [8..32)  padding + DRM id (zero)
//!   [32..36) codec word, big endian
//!   [36..96) padding (zero)
//! [payload]  raw packets (ff_raw_write_packet)
//! ```
//!
//! The codec word is `(codec << 24) | (joint_stereo << 17) | (srate_index << 13)
//! | block_align/8` for ATRAC3 and `(codec << 24) | (srate_index << 13) |
//! (channels << 10) | (block_align/8 - 1)` for ATRAC3+.
//!
//! Port limits: the local `AVFormatContext` has no metadata dictionary, so the
//! ID3v2 tag is always the empty tag with the default 10-byte padding
//! (upstream writes `s->metadata` frames when present).

use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_util::AVPacket;

use crate::oma::{EA3_HEADER_SIZE, OMA_SRATE_TAB, codecid};

/// `AVERROR(EINVAL)` for unsupported muxer parameters.
const AVERROR_EINVAL: i32 = -22;

/// `ID3v2_EA3_MAGIC`.
const ID3V2_EA3_MAGIC: &[u8; 3] = b"ea3";

/// `ff_id3v2_finish` default padding when `metadata_header_padding` is 0.
const ID3V2_DEFAULT_PADDING: usize = 10;

/// OMA muxer (`ff_oma_muxer`).
#[derive(Debug, Default)]
pub struct OmaMuxer;

impl OmaMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for OmaMuxer {
    fn name(&self) -> &'static str {
        "oma"
    }

    fn long_name(&self) -> &'static str {
        "Sony OpenMG audio"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let par = ctx.streams.first().ok_or(AVERROR_EINVAL)?.codecpar.clone();

        // Check for support of the format first.
        let mut srate_index: usize = 0;
        loop {
            if srate_index >= OMA_SRATE_TAB.len() || OMA_SRATE_TAB[srate_index] == 0 {
                return Err(AVERROR_EINVAL);
            }
            if i32::from(OMA_SRATE_TAB[srate_index]) * 100 == par.sample_rate {
                break;
            }
            srate_index += 1;
        }

        // Metadata; OpenMG does not support ID3v2.4.
        // ff_id3v2_write_simple(s, 3, ID3v2_EA3_MAGIC) with no metadata:
        // header + the default 10 bytes of padding, size patched to 10.
        let mut id3 = Vec::with_capacity(20);
        id3.extend_from_slice(ID3V2_EA3_MAGIC);
        id3.extend_from_slice(&[3, 0, 0]); // version 2.3, revision 0, flags
        id3.extend_from_slice(&[0, 0, 0, ID3V2_DEFAULT_PADDING as u8]); // syncsafe size
        id3.resize(20, 0);
        io.avio_write(&id3)?;

        // The EA3 header is written incrementally upstream: everything before
        // the codec word is already on the output when the codec checks fail.
        let mut prefix = Vec::with_capacity(32);
        prefix.extend_from_slice(b"EA3\0");
        prefix.push((EA3_HEADER_SIZE >> 7) as u8);
        prefix.push((EA3_HEADER_SIZE & 0x7F) as u8);
        prefix.extend_from_slice(&0xFFFFu16.to_le_bytes()); // not encrypted
        prefix.resize(4 + 2 + 2 + 6 * 4, 0); // Padding + DRM id
        io.avio_write(&prefix)?;

        let word = match par.codec_tag {
            tag if tag == u32::from(codecid::ATRAC3) => {
                if par.ch_layout.nb_channels != 2 {
                    return Err(AVERROR_EINVAL);
                }
                let isjointstereo = match par.extradata.len() {
                    14 => par.extradata[6] != 0,    // WAV format extradata
                    10 => par.extradata[8] == 0x12, // RM format extradata
                    _ => return Err(AVERROR_EINVAL),
                };
                (u32::from(codecid::ATRAC3) << 24)
                    | (u32::from(isjointstereo) << 17)
                    | ((srate_index as u32) << 13)
                    | ((par.block_align / 8) as u32)
            }
            tag if tag == u32::from(codecid::ATRAC3P) => {
                (u32::from(codecid::ATRAC3P) << 24)
                    | ((srate_index as u32) << 13)
                    | ((par.ch_layout.nb_channels as u32) << 10)
                    | ((par.block_align / 8 - 1) as u32)
            }
            _ => return Err(AVERROR_EINVAL),
        };
        io.avio_write(&word.to_be_bytes())?;
        // Padding
        let written = 32 + 4;
        io.avio_write(&vec![0u8; EA3_HEADER_SIZE - written])?;
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // ff_raw_write_packet
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}
