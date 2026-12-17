//! `eac3_core` bitstream filter (`libavcodec/bsf/eac3_core.c`, release/9.1).
//!
//! Keeps only the core part of an E-AC-3 packet:
//!
//! * an independent frame (or an AC-3 frame, which the parser reports as
//!   `EAC3_FRAME_TYPE_AC3_CONVERT`) is truncated to its own frame size;
//! * a dependent frame is dropped (`size = 0`) unless a second independent
//!   frame follows it in the same packet, in which case the leading
//!   dependent frame is skipped and the independent frame is kept;
//! * a parse error unrefs the packet and returns `AVERROR_INVALIDDATA`.
//!
//! The header parser is a literal port of `ff_ac3_parse_header`
//! (`libavcodec/ac3_parser.c`) including its bit reads and error paths; only
//! the fields the filter uses (`frame_type`, `frame_size`) and the state that
//! drives the error checks are kept.  The `init` sets
//! `par_out->profile = AV_PROFILE_UNKNOWN`, exposed here through
//! [`Eac3CoreBsf::profile_out`] (the shared trait has no `par_out`).

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_EAC3;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, AV_PROFILE_UNKNOWN};
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{error::AVERROR_INVALIDDATA, AVPacket};

// ---------------------------------------------------------------------------
// ac3defs.h
// ---------------------------------------------------------------------------

const AC3_CHMODE_STEREO: i32 = 0;
const AC3_CHMODE_2F2R: i32 = 4;
const EAC3_FRAME_TYPE_INDEPENDENT: i32 = 0;
const EAC3_FRAME_TYPE_DEPENDENT: i32 = 1;
const EAC3_FRAME_TYPE_AC3_CONVERT: i32 = 2;
const EAC3_FRAME_TYPE_RESERVED: i32 = 3;
/// `EAC3_MAX_CHANNELS`.
const EAC3_MAX_CHANNELS: u32 = 16;

/// `ff_ac3_frame_size_tab[38][3]` (`ac3tab.c`).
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

/// `eac3_blocks[4]` (`ac3_parser.c`).
const EAC3_BLOCKS: [i32; 4] = [1, 2, 3, 6];

/// Number of channels per `(av_popcount64(channel_layout))` entry of
/// `ff_eac3_custom_channel_map_locations` (the masks are disjoint, so the
/// popcount of their union is the sum of these).
const EAC3_CUSTOM_CHANNEL_MAP_POPCOUNT: [u32; 16] =
    [1, 1, 1, 1, 1, 2, 2, 1, 1, 2, 2, 2, 1, 2, 1, 1];

/// Fields of `AC3HeaderInfo` that the filter uses.
#[derive(Debug, Clone, Copy, Default)]
struct Ac3HeaderInfo {
    frame_type: i32,
    frame_size: i32,
    bitstream_id: i32,
    num_blocks: i32,
    sr_code: i32,
    channel_mode: i32,
    lfe_on: i32,
    substreamid: i32,
}

/// `ac3_parse_header` (`ac3_parser.c`): reads the rest of the BSI.
fn ac3_parse_header(gbc: &mut GetBitContext<'_>, hdr: &mut Ac3HeaderInfo) -> Result<(), i32> {
    // read twice for dual mono mode
    let nserv = if hdr.channel_mode != 0 { 1 } else { 2 };
    for _ in 0..nserv {
        let _dialog_normalization = -(gbc.get_bits(5) as i32);
        let compression_exists = gbc.get_bits1() != 0;
        if compression_exists {
            let _heavy_dynamic_range = gbc.get_bits(8);
        }
        if gbc.get_bits1() != 0 {
            gbc.skip_bits(8); // skip language code
        }
        if gbc.get_bits1() != 0 {
            gbc.skip_bits(7); // skip audio production information
        }
    }

    gbc.skip_bits(2); // skip copyright bit and original bitstream bit

    if hdr.bitstream_id != 6 {
        if gbc.get_bits1() != 0 {
            gbc.skip_bits(14); // skip timecode1
        }
        if gbc.get_bits1() != 0 {
            gbc.skip_bits(14); // skip timecode2
        }
    } else if gbc.get_bits1() != 0 {
        // Alternate Bit Stream Syntax
        gbc.skip_bits(2 + 3 + 3 + 3 + 3); // downmix + mix levels
    }

    // skip additional bitstream info
    if gbc.get_bits1() != 0 {
        let mut i = gbc.get_bits(6) as i32;
        loop {
            gbc.skip_bits(8);
            i -= 1;
            if i < 0 {
                break;
            }
        }
    }
    Ok(())
}

/// `eac3_parse_header` (`ac3_parser.c`), keeping the same bit reads and
/// error returns.
fn eac3_parse_header(gbc: &mut GetBitContext<'_>, hdr: &mut Ac3HeaderInfo) -> Result<(), i32> {
    if hdr.frame_type == EAC3_FRAME_TYPE_RESERVED {
        return Err(AVERROR_INVALIDDATA);
    }
    if hdr.substreamid != 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    gbc.skip_bits(5); // skip bitstream id

    // volume control params
    let nserv = if hdr.channel_mode != 0 { 1 } else { 2 };
    for _ in 0..nserv {
        let _dialog_normalization = -(gbc.get_bits(5) as i32);
        let compression_exists = gbc.get_bits1() != 0;
        if compression_exists {
            gbc.skip_bits(8); // heavy compression
        }
    }

    // dependent stream channel map
    if hdr.frame_type == EAC3_FRAME_TYPE_DEPENDENT && gbc.get_bits1() != 0 {
        let channel_map = gbc.get_bits(16) as i32;
        let mut popcount = 0u32;
        for i in 0..16 {
            if channel_map & (1 << (EAC3_MAX_CHANNELS as i32 - i as i32 - 1)) != 0 {
                popcount += EAC3_CUSTOM_CHANNEL_MAP_POPCOUNT[i];
            }
        }
        if popcount > EAC3_MAX_CHANNELS {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    // mixing metadata
    if gbc.get_bits1() != 0 {
        if hdr.channel_mode > AC3_CHMODE_STEREO {
            gbc.skip_bits(2); // preferred downmix
            if hdr.channel_mode & 1 != 0 {
                gbc.skip_bits(3 + 3); // center mix levels
            }
            if hdr.channel_mode & 4 != 0 {
                gbc.skip_bits(3 + 3); // surround mix levels
            }
        }
        if hdr.lfe_on != 0 && gbc.get_bits1() != 0 {
            gbc.skip_bits(5); // lfe mix level
        }
        if hdr.frame_type == EAC3_FRAME_TYPE_INDEPENDENT {
            for _ in 0..nserv {
                if gbc.get_bits1() != 0 {
                    gbc.skip_bits(6); // program scale factor
                }
            }
            if gbc.get_bits1() != 0 {
                gbc.skip_bits(6); // external program scale factor
            }
            match gbc.get_bits(2) {
                1 => gbc.skip_bits(5),
                2 => gbc.skip_bits(12),
                3 => {
                    let mix_data_size = ((gbc.get_bits(5) as i32) + 2) << 3;
                    gbc.skip_bits_long(mix_data_size);
                }
                _ => {}
            }
            if hdr.channel_mode < AC3_CHMODE_STEREO {
                for _ in 0..nserv {
                    if gbc.get_bits1() != 0 {
                        gbc.skip_bits(8);
                        gbc.skip_bits(6);
                    }
                }
            }
            if gbc.get_bits1() != 0 {
                for _ in 0..hdr.num_blocks {
                    if hdr.num_blocks == 1 || gbc.get_bits1() != 0 {
                        gbc.skip_bits(5);
                    }
                }
            }
        }
    }

    // informational metadata
    if gbc.get_bits1() != 0 {
        gbc.skip_bits(3); // bitstream mode
        gbc.skip_bits(2); // copyright + original
        if hdr.channel_mode == AC3_CHMODE_STEREO {
            gbc.skip_bits(2 + 2); // dolby surround + headphone mode
        }
        if hdr.channel_mode >= AC3_CHMODE_2F2R {
            gbc.skip_bits(2); // dolby surround ex mode
        }
        for _ in 0..nserv {
            if gbc.get_bits1() != 0 {
                gbc.skip_bits(8);
            }
        }
        if hdr.sr_code != 3 {
            gbc.skip_bits1(); // source sample rate code
        }
    }

    // converter synchronization flag
    if hdr.frame_type == EAC3_FRAME_TYPE_INDEPENDENT && hdr.num_blocks != 6 {
        gbc.skip_bits1();
    }

    // original frame size code if converted from AC-3
    if hdr.frame_type == EAC3_FRAME_TYPE_AC3_CONVERT
        && (hdr.num_blocks == 6 || gbc.get_bits1() != 0)
    {
        gbc.skip_bits(6);
    }

    // additional bitstream info
    if gbc.get_bits1() != 0 {
        let addbsil = gbc.get_bits(6) as i32;
        let mut i = 0i32;
        while i < addbsil + 1 {
            if i == 0 {
                gbc.skip_bits(7);
                if gbc.get_bits1() != 0 {
                    gbc.skip_bits(8); // complexity index type a
                    i += 1;
                }
            } else {
                gbc.skip_bits(8);
            }
            i += 1;
        }
    }

    Ok(())
}

/// `ff_ac3_parse_header` (`ac3_parser.c`): on success fills `frame_type`
/// and `frame_size`.
fn ff_ac3_parse_header(gbc: &mut GetBitContext<'_>) -> Result<Ac3HeaderInfo, i32> {
    let mut hdr = Ac3HeaderInfo::default();

    let sync_word = gbc.get_bits(16);
    if sync_word != 0x0B77 {
        return Err(AVERROR_INVALIDDATA);
    }

    // read ahead to bsid to distinguish between AC-3 and E-AC-3
    hdr.bitstream_id = (gbc.show_bits_long(29) & 0x1F) as i32;
    if hdr.bitstream_id > 16 {
        return Err(AVERROR_INVALIDDATA);
    }

    hdr.num_blocks = 6;

    if hdr.bitstream_id <= 10 {
        // Normal AC-3
        let _crc1 = gbc.get_bits(16);
        hdr.sr_code = gbc.get_bits(2) as i32;
        if hdr.sr_code == 3 {
            return Err(AVERROR_INVALIDDATA);
        }

        let frame_size_code = gbc.get_bits(6) as usize;
        if frame_size_code > 37 {
            return Err(AVERROR_INVALIDDATA);
        }

        gbc.skip_bits(5); // skip bsid, already got it

        let _bitstream_mode = gbc.get_bits(3);
        hdr.channel_mode = gbc.get_bits(3) as i32;

        if hdr.channel_mode == AC3_CHMODE_STEREO {
            gbc.skip_bits(2); // dolby surround mode
        } else {
            if (hdr.channel_mode & 1) != 0 && hdr.channel_mode != 1 {
                gbc.skip_bits(2); // center mix level
            }
            if hdr.channel_mode & 4 != 0 {
                gbc.skip_bits(2); // surround mix level
            }
        }
        hdr.lfe_on = gbc.get_bits1() as i32;

        hdr.frame_size = (AC3_FRAME_SIZE_TAB[frame_size_code][hdr.sr_code as usize] as i32) * 2;
        hdr.frame_type = EAC3_FRAME_TYPE_AC3_CONVERT;
        hdr.substreamid = 0;

        ac3_parse_header(gbc, &mut hdr)?;
    } else {
        // Enhanced AC-3
        hdr.frame_type = gbc.get_bits(2) as i32;
        if hdr.frame_type == EAC3_FRAME_TYPE_RESERVED {
            return Err(AVERROR_INVALIDDATA);
        }

        hdr.substreamid = gbc.get_bits(3) as i32;

        hdr.frame_size = ((gbc.get_bits(11) as i32) + 1) << 1;
        if hdr.frame_size < 7 {
            return Err(AVERROR_INVALIDDATA);
        }

        hdr.sr_code = gbc.get_bits(2) as i32;
        if hdr.sr_code == 3 {
            let sr_code2 = gbc.get_bits(2);
            if sr_code2 == 3 {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            hdr.num_blocks = EAC3_BLOCKS[gbc.get_bits(2) as usize];
        }

        hdr.channel_mode = gbc.get_bits(3) as i32;
        hdr.lfe_on = gbc.get_bits1() as i32;

        eac3_parse_header(gbc, &mut hdr)?;
    }

    Ok(hdr)
}

/// The `eac3_core` bitstream filter.
#[derive(Debug, Clone, Default)]
pub struct Eac3CoreBsf {
    profile_out: i32,
}

impl Eac3CoreBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `AVBSFContext.par_out.profile` after `init` (always
    /// `AV_PROFILE_UNKNOWN`; there is no `par_out` in the shared trait).
    #[must_use]
    pub fn profile_out(&self) -> i32 {
        self.profile_out
    }
}

impl BitstreamFilter for Eac3CoreBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_EAC3 {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }
        // eac3_core_init: ctx->par_out->profile = AV_PROFILE_UNKNOWN;
        self.profile_out = AV_PROFILE_UNKNOWN;
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let data = packet.data();
        if data.len() > i32::MAX as usize / 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gbc = GetBitContext::init_get_bits(data);

        let hdr = ff_ac3_parse_header(&mut gbc)?;

        let out: Vec<u8> = if hdr.frame_type == EAC3_FRAME_TYPE_INDEPENDENT
            || hdr.frame_type == EAC3_FRAME_TYPE_AC3_CONVERT
        {
            let size = (hdr.frame_size as i64).min(data.len() as i64).max(0) as usize;
            data[..size].to_vec()
        } else if hdr.frame_type == EAC3_FRAME_TYPE_DEPENDENT
            && data.len() as i64 > i64::from(hdr.frame_size)
        {
            let fs = hdr.frame_size.max(0) as usize;
            let mut gbc2 = GetBitContext::init_get_bits(&data[fs..]);
            let hdr2 = ff_ac3_parse_header(&mut gbc2)?;

            if hdr2.frame_type == EAC3_FRAME_TYPE_INDEPENDENT
                || hdr2.frame_type == EAC3_FRAME_TYPE_AC3_CONVERT
            {
                data[fs..].to_vec()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        Ok(Some(crate::packet_with_data(packet, out)))
    }

    fn name(&self) -> &'static str {
        "eac3_core"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AC3;

    fn init(bsf: &mut Eac3CoreBsf) {
        bsf.init(&AVCodecParameters::new(1, AV_CODEC_ID_EAC3))
            .unwrap();
    }

    #[test]
    fn invalid_sync_is_rejected() {
        let mut bsf = Eac3CoreBsf::new();
        init(&mut bsf);
        let err = bsf
            .filter(&AVPacket::new(&[0x00, 0x00, 0x00, 0x00]))
            .unwrap_err();
        assert_eq!(err, AVERROR_INVALIDDATA);
    }

    #[test]
    fn wrong_codec_is_rejected() {
        let mut bsf = Eac3CoreBsf::new();
        let p = AVCodecParameters::new(1, AV_CODEC_ID_AC3);
        assert_eq!(bsf.init(&p), Err(rustmpeg_util::error::averror(22)));
    }

    #[test]
    fn profile_out_is_unknown() {
        let mut bsf = Eac3CoreBsf::new();
        init(&mut bsf);
        assert_eq!(bsf.profile_out(), AV_PROFILE_UNKNOWN);
    }
}
