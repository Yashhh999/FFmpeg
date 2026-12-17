//! `hapqa_extract` bitstream filter
//! (`libavcodec/bsf/hapqa_extract.c`, release/9.1).
//!
//! HAPQA frames pack two textures (HapQ colour + HapAlphaOnly alpha) inside
//! a container section.  This filter keeps one of them: it parses the
//! container header, then the two texture section headers, and outputs the
//! selected texture section (header included) as the packet payload.
//!
//! The `texture` option selects `0` (colour, HapQ texture) or `1` (alpha,
//! HapAlphaOnly texture).  Section headers use the HAP layout: a 24-bit
//! little-endian size, a type byte, and a 32-bit little-endian size when the
//! 24-bit one is zero (`ff_hap_parse_section_header`, `libavcodec/hap.c`).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HAP;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{error::averror, error::AVERROR_INVALIDDATA, AVPacket};

use crate::ByteReader;

/// `ff_hap_parse_section_header` (`libavcodec/hap.c`), literal port.
fn parse_section_header(gbc: &mut ByteReader) -> Result<(i32, u8), i32> {
    if gbc.bytes_left() < 4 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut section_size = gbc.get_le24() as i32;
    let section_type = gbc.get_byte();

    if section_size == 0 {
        if gbc.bytes_left() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        section_size = gbc.get_le32() as i32;
    }

    if section_size < 0 || i64::from(section_size) > gbc.bytes_left() {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok((section_size, section_type))
}

/// `check_texture`: does the section hold the texture we want to keep?
fn check_texture(texture: i32, section_type: u8) -> bool {
    ((texture == 0) && ((section_type & 0x0F) == 0x0F))
        || ((texture == 1) && ((section_type & 0x0F) == 0x01))
}

/// The `hapqa_extract` bitstream filter.
#[derive(Debug, Default, Clone, Copy)]
pub struct HapqaExtractBsf {
    texture: i32,
}

impl HapqaExtractBsf {
    #[must_use]
    pub const fn new() -> Self {
        Self { texture: 0 }
    }

    /// `texture` option: 0 = colour (HapQ), 1 = alpha (HapAlphaOnly).
    #[must_use]
    pub const fn texture(mut self, value: i32) -> Self {
        self.texture = value;
        self
    }
}

impl BitstreamFilter for HapqaExtractBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // codec_ids = { AV_CODEC_ID_HAP, AV_CODEC_ID_NONE }
        if par.codec_id != AV_CODEC_ID_HAP {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let data = packet.data();
        let mut gbc = ByteReader::new(data);

        let (_section_size, section_type) = parse_section_header(&mut gbc)?;
        if (section_type & 0x0F) != 0x0D {
            // "Invalid section type for HAPQA".
            return Err(AVERROR_INVALIDDATA);
        }

        let mut start_section_size = 4usize;
        gbc.seek(start_section_size); // go to start of the first texture

        let (mut section_size, mut section_type) = parse_section_header(&mut gbc)?;
        let mut target_packet_size = section_size + 4;

        if !check_texture(self.texture, section_type) {
            // The texture is not the one to keep: try the second one.
            start_section_size += 4 + section_size as usize;
            gbc.seek(start_section_size);

            let parsed = parse_section_header(&mut gbc)?;
            section_size = parsed.0;
            section_type = parsed.1;
            target_packet_size = section_size + 4;

            if !check_texture(self.texture, section_type) {
                // "No valid texture found."
                return Err(AVERROR_INVALIDDATA);
            }
        }

        let start = start_section_size;
        let end = start + target_packet_size as usize;
        let out = data[start..end].to_vec();
        Ok(Some(crate::packet_with_data(packet, out)))
    }

    fn name(&self) -> &'static str {
        "hapqa_extract"
    }
}
