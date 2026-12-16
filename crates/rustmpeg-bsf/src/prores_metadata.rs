//! `prores_metadata` bitstream filter
//! (`libavcodec/bsf/prores_metadata.c`, release/9.1).
//!
//! Overwrites the colour metadata bytes of every ProRes frame header:
//! `buf[8 + 14]` = colour primaries, `buf[8 + 15]` = transfer
//! characteristics, `buf[8 + 16]` = matrix coefficients.
//!
//! A packet is rejected with `AVERROR_INVALIDDATA` when it is shorter than 28
//! bytes, does not carry the `icpf` frame header at offset 4, or declares a
//! frame header size (`AV_RB16(buf + 8)`) smaller than 28.
//!
//! Options are the C `AVOption`s as constructor arguments (`-1` = keep the
//! existing value):
//! * [`ProresMetadataBsf::color_primaries`] (`-1..12`, default `-1`)
//! * [`ProresMetadataBsf::color_trc`] (`-1..18`, default `-1`)
//! * [`ProresMetadataBsf::colorspace`] (`-1..9`, default `-1`)
//!
//! `init` validates `color_primaries` and `colorspace` exactly like the C
//! `init` (returning `AVERROR(EINVAL)`), while `color_trc` is range-checked
//! here because in C the `AVOption` layer rejects out-of-range values before
//! `init` ever runs. The codec-id check (`AV_CODEC_ID_PRORES`) mirrors the
//! `codec_ids` list enforced by `av_bsf_init`. The filter never changes
//! `par_out` (it stays a copy of `par_in`), so there is nothing to expose.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PRORES;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{AVPacket, error::AVERROR_INVALIDDATA, error::averror};

// `libavutil/pixfmt.h` enum values.
const AVCOL_PRI_BT709: i32 = 1;
const AVCOL_PRI_BT470BG: i32 = 5;
const AVCOL_PRI_SMPTE170M: i32 = 6;
const AVCOL_PRI_BT2020: i32 = 9;
const AVCOL_PRI_SMPTE431: i32 = 11;
const AVCOL_PRI_SMPTE432: i32 = 12;

const AVCOL_SPC_BT709: i32 = 1;
const AVCOL_SPC_SMPTE170M: i32 = 6;
const AVCOL_SPC_BT2020_NCL: i32 = 9;

/// `AVCOL_TRC_NB`: one past the last transfer characteristic.
const AVCOL_TRC_NB: i32 = 19;

/// The `prores_metadata` bitstream filter.
#[derive(Debug, Clone)]
pub struct ProresMetadataBsf {
    color_primaries: i32,
    transfer_characteristics: i32,
    matrix_coefficients: i32,
}

impl Default for ProresMetadataBsf {
    fn default() -> Self {
        Self {
            color_primaries: -1,
            transfer_characteristics: -1,
            matrix_coefficients: -1,
        }
    }
}

impl ProresMetadataBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `color_primaries` option (`-1..12`, default -1).
    #[must_use]
    pub fn color_primaries(mut self, value: i32) -> Self {
        self.color_primaries = value;
        self
    }

    /// `color_trc` option (`-1..18`, default -1).
    #[must_use]
    pub fn color_trc(mut self, value: i32) -> Self {
        self.transfer_characteristics = value;
        self
    }

    /// `colorspace` option (`-1..9`, default -1).
    #[must_use]
    pub fn colorspace(mut self, value: i32) -> Self {
        self.matrix_coefficients = value;
        self
    }
}

impl BitstreamFilter for ProresMetadataBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_PRORES {
            return Err(averror(22)); // AVERROR(EINVAL)
        }

        match self.color_primaries {
            -1 | 0 | AVCOL_PRI_BT709 | AVCOL_PRI_BT470BG | AVCOL_PRI_SMPTE170M
            | AVCOL_PRI_BT2020 | AVCOL_PRI_SMPTE431 | AVCOL_PRI_SMPTE432 => {}
            _ => return Err(averror(22)), // "Color primaries %d is not a valid value"
        }

        match self.matrix_coefficients {
            -1 | 0 | AVCOL_SPC_BT709 | AVCOL_SPC_SMPTE170M | AVCOL_SPC_BT2020_NCL => {}
            _ => return Err(averror(22)), // "Colorspace %d is not a valid value"
        }

        // AVOption range of color_trc (not checked by the C init itself).
        if self.transfer_characteristics < -1 || self.transfer_characteristics > AVCOL_TRC_NB - 1 {
            return Err(averror(22));
        }

        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let buf = packet.data();

        // check start of the prores frame
        if buf.len() < 28 {
            // "not enough data in prores frame"
            return Err(AVERROR_INVALIDDATA);
        }

        if crate::rl32(buf.get(4..).unwrap_or(&[])) != u32::from_le_bytes(*b"icpf") {
            // "invalid frame header"
            return Err(AVERROR_INVALIDDATA);
        }

        if crate::rb16(buf.get(8..).unwrap_or(&[])) < 28 {
            // "invalid frame header size"
            return Err(AVERROR_INVALIDDATA);
        }

        // set the new values
        let mut data = buf.to_vec();
        if self.color_primaries != -1 {
            data[8 + 14] = self.color_primaries as u8;
        }
        if self.transfer_characteristics != -1 {
            data[8 + 15] = self.transfer_characteristics as u8;
        }
        if self.matrix_coefficients != -1 {
            data[8 + 16] = self.matrix_coefficients as u8;
        }

        // av_packet_make_writable + in-place edit: all packet properties are
        // kept, only the payload bytes change.
        Ok(Some(crate::packet_with_data(packet, data)))
    }

    fn name(&self) -> &'static str {
        "prores_metadata"
    }
}
