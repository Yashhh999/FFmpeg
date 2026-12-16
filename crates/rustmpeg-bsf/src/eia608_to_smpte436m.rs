//! `eia608_to_smpte436m` bitstream filter
//! (`libavcodec/bsf/eia608_to_smpte436m.c`, release/9.1).
//!
//! Wraps EIA-608/CTA-708 triples (`cc_data`, 3 bytes each) into a Caption
//! Distribution Packet (CDP) and then into a single SMPTE 291M ANC packet
//! carried by a SMPTE 436M ANC frame, the representation used by MXF.
//!
//! Output payload layout (all multi-byte values big endian):
//!
//! ```text
//! 00 01                     anc_packet_count
//! line_number:u16 wrapping_type:u8 sample_coding:u8 sample_count:u16
//! payload_array_length:u32 00000001
//!   61 01                   ANC did/sdid for CTA-708
//!   data_count:u8
//!   96 69 cdp_len rate flags seq:u16 72 cc_count|0xE0
//!   (cc_valid/type|0xF8 b1 b2) * cc_count
//!   74 seq:u16 checksum:u8
//!   anc_checksum:u8
//!   zero padding to a 4-byte payload array boundary
//! ```
//!
//! Options (C `AVOption` defaults): `line_number` = 9, `wrapping_type` =
//! `vanc_frame` (1), `sample_coding` = `8bit_luma` (4),
//! `initial_cdp_sequence_cntr` = 0, `cdp_frame_rate` = 30000/1001.
//!
//! `par_out` becomes `AVMEDIA_TYPE_DATA`/`AV_CODEC_ID_SMPTE_436M_ANC`
//! (`output_codec_id`). Input codec must be `AV_CODEC_ID_EIA_608`, else
//! `AVERROR(EINVAL)`.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_EIA_608, AV_CODEC_ID_SMPTE_436M_ANC};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{AVPacket, AVRational, error::averror};

use crate::smpte_436m::{
    ANC_PAYLOAD_CAPACITY, Anc8bit, CodedAnc, anc_8bit_encode, anc_encode, sample_coding,
};

/// The `AVSmpte291mAnc8bit test_anc` used to validate the options in `init`.
fn test_anc() -> Anc8bit {
    let mut anc = Anc8bit::default();
    anc.did = 0x61;
    anc.sdid_or_dbn = 0x01;
    anc.data_count = 0x49;
    let payload: &[u8] = &[
        // header
        0x96, 0x69, 0x49, 0x7F, 0x43, 0xFA, 0x8D, 0x72, 0xF4,
        // 608 triples
        0xFC, 0x80, 0x80, 0xFD, 0x80, 0x80,
        // 708 padding
        0xFA, 0x00, 0x00, 0xFA, 0x00, 0x00, 0xFA, 0x00, 0x00, 0xFA, 0x00, 0x00, 0xFA, 0x00, 0x00, 0xFA,
        0x00, 0x00, 0xFA, 0x00, 0x00, 0xFA, 0x00, 0x00, 0xFA, 0x00, 0x00, 0xFA, 0x00, 0x00, 0xFA, 0x00,
        0x00, 0xFA, 0x00, 0x00, 0xFA, 0x00, 0x00, 0xFA, 0x00, 0x00,
        // footer
        0x74, 0xFA, 0x8D, 0x81,
    ];
    anc.payload[..payload.len()].copy_from_slice(payload);
    anc.checksum = 0xAB;
    anc
}

/// The `eia608_to_smpte436m` bitstream filter.
#[derive(Debug, Clone)]
pub struct Eia608ToSmpte436mBsf {
    /// `line_number` option (default 9).
    line_number: u32,
    /// `initial_cdp_sequence_cntr` option (default 0).
    cdp_sequence_cntr: u32,
    /// `wrapping_type` option (default vanc_frame).
    wrapping_type_opt: u32,
    /// `sample_coding` option (default 8bit_luma).
    sample_coding_opt: u32,
    /// `cdp_frame_rate` option (default 30000/1001).
    cdp_frame_rate: AVRational,

    wrapping_type: u8,
    sample_coding: u8,
    cdp_frame_rate_byte: u8,
}

impl Default for Eia608ToSmpte436mBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl Eia608ToSmpte436mBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            line_number: 9,
            cdp_sequence_cntr: 0,
            wrapping_type_opt: u32::from(crate::smpte_436m::wrapping_type::VANC_FRAME),
            sample_coding_opt: u32::from(sample_coding::EIGHT_BIT_LUMA),
            cdp_frame_rate: AVRational::new(30000, 1001),
            wrapping_type: 0,
            sample_coding: 0,
            cdp_frame_rate_byte: 0,
        }
    }

    /// `line_number` option (0..=0xFFFF), "you probably want 9 or 11".
    #[must_use]
    pub fn line_number(mut self, line_number: u32) -> Self {
        self.line_number = line_number;
        self
    }

    /// `wrapping_type` option (0..=0xFF).
    #[must_use]
    pub fn wrapping_type(mut self, wrapping_type: u32) -> Self {
        self.wrapping_type_opt = wrapping_type;
        self
    }

    /// `sample_coding` option (0..=0xFF).
    #[must_use]
    pub fn sample_coding(mut self, sample_coding: u32) -> Self {
        self.sample_coding_opt = sample_coding;
        self
    }

    /// `initial_cdp_sequence_cntr` option (0..=0xFFFF).
    #[must_use]
    pub fn initial_cdp_sequence_cntr(mut self, value: u32) -> Self {
        self.cdp_sequence_cntr = value;
        self
    }

    /// `cdp_frame_rate` option.
    #[must_use]
    pub fn cdp_frame_rate(mut self, frame_rate: AVRational) -> Self {
        self.cdp_frame_rate = frame_rate;
        self
    }

    /// `AVBSFContext.par_out.codec_id` after `init`.
    #[must_use]
    pub fn output_codec_id(&self) -> i32 {
        AV_CODEC_ID_SMPTE_436M_ANC
    }

    /// `AVBSFContext.par_out.codec_type` after `init` (`AVMEDIA_TYPE_DATA`).
    #[must_use]
    pub fn output_codec_type(&self) -> i32 {
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_DATA
    }
}

impl BitstreamFilter for Eia608ToSmpte436mBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_EIA_608 {
            return Err(averror(22)); // AVERROR(EINVAL)
        }

        self.wrapping_type = self.wrapping_type_opt as u8;
        self.sample_coding = self.sample_coding_opt as u8;

        // validate we can handle the selected wrapping type and sample coding
        let mut coded_anc = CodedAnc::default();
        let ret = anc_8bit_encode(
            &mut coded_anc,
            self.line_number as u16,
            self.wrapping_type,
            self.sample_coding,
            &test_anc(),
        );
        if ret < 0 {
            return Err(ret);
        }

        const KNOWN_FRAME_RATES: [((i32, i32), u8); 8] = [
            ((24000, 1001), 0x1F),
            ((24, 1), 0x2F),
            ((25, 1), 0x3F),
            ((30000, 1001), 0x4F),
            ((30, 1), 0x5F),
            ((50, 1), 0x6F),
            ((60000, 1001), 0x7F),
            ((60, 1), 0x8F),
        ];

        self.cdp_frame_rate_byte = 0;
        for ((num, den), byte) in KNOWN_FRAME_RATES {
            if num == self.cdp_frame_rate.num && den == self.cdp_frame_rate.den {
                self.cdp_frame_rate_byte = byte;
                break;
            }
        }
        if self.cdp_frame_rate_byte == 0 {
            // "cdp_frame_rate not supported"
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let in_data = packet.data();
        let mut anc = Anc8bit {
            did: 0x61,
            sdid_or_dbn: 0x1,
            ..Anc8bit::default()
        };

        // p walks anc.payload; the array is 255 bytes (C: AV_SMPTE_291M_ANC_PAYLOAD_CAPACITY).
        let mut p = 0usize;

        anc.payload[p] = 0x96; // cdp_identifier -- always 0x9669
        p += 1;
        anc.payload[p] = 0x69;
        p += 1;

        let cdp_length_p = p;
        p += 1;

        anc.payload[p] = self.cdp_frame_rate_byte;
        p += 1;

        const FLAG_CC_DATA_PRESENT: u8 = 0x40;
        const FLAG_CAPTION_SERVICE_ACTIVE: u8 = 0x2;
        const FLAG_RESERVED: u8 = 0x1; // must always be set
        anc.payload[p] = FLAG_CC_DATA_PRESENT | FLAG_CAPTION_SERVICE_ACTIVE | FLAG_RESERVED;
        p += 1;

        anc.payload[p..p + 2].copy_from_slice(&(self.cdp_sequence_cntr as u16).to_be_bytes());
        p += 2;

        const CC_DATA_SECTION_ID: u8 = 0x72;
        anc.payload[p] = CC_DATA_SECTION_ID;
        p += 1;

        let cc_count_p = p;
        p += 1;

        const CC_COUNT_MASK: i32 = 0x1F;
        const CDP_FOOTER_SIZE: i32 = 4;

        // in->size / 3 (C int arithmetic)
        let mut cc_count = (in_data.len() / 3) as i32;
        let space_left = ANC_PAYLOAD_CAPACITY as i32 - p as i32;
        let cc_data_space_left = space_left - CDP_FOOTER_SIZE;
        let max_cc_count = std::cmp::max(cc_data_space_left / 3, CC_COUNT_MASK);

        if cc_count > max_cc_count {
            // "cc_count is bigger than the maximum supported, truncating"
            cc_count = max_cc_count;
        }

        anc.payload[cc_count_p] = (cc_count | !CC_COUNT_MASK) as u8;

        for i in 0..cc_count as usize {
            let start = i * 3;
            anc.payload[p] = in_data[start] | 0xF8; // fill reserved bits with ones
            p += 1;
            anc.payload[p] = in_data[start + 1];
            p += 1;
            anc.payload[p] = in_data[start + 2];
            p += 1;
        }

        const CDP_FOOTER_ID: u8 = 0x74;
        anc.payload[p] = CDP_FOOTER_ID;
        p += 1;

        anc.payload[p..p + 2].copy_from_slice(&(self.cdp_sequence_cntr as u16).to_be_bytes());
        p += 2;

        let packet_checksum_p = p;
        anc.payload[p] = 0;
        p += 1;

        anc.data_count = p as u8;
        anc.payload[cdp_length_p] = anc.data_count;

        let mut sum: i32 = 0;
        for i in 0..anc.data_count as usize {
            sum += i32::from(anc.payload[i]);
        }
        // set to an 8-bit value such that the sum of the bytes of the whole
        // CDP mod 2^8 is 0
        anc.payload[packet_checksum_p] = (-sum) as u8;

        self.cdp_sequence_cntr = self.cdp_sequence_cntr.wrapping_add(1);
        // cdp_sequence_cntr wraps around at 16-bits
        self.cdp_sequence_cntr &= 0xFFFF;

        crate::smpte_436m::anc_8bit_fill_checksum(&mut anc);

        let mut coded_anc = CodedAnc::default();
        let ret = anc_8bit_encode(
            &mut coded_anc,
            self.line_number as u16,
            self.wrapping_type,
            self.sample_coding,
            &anc,
        );
        if ret < 0 {
            return Err(ret);
        }

        let size = anc_encode(None, std::slice::from_ref(&coded_anc));
        if size < 0 {
            return Err(size);
        }
        let mut out = vec![0u8; size as usize];
        let ret = anc_encode(Some(&mut out), std::slice::from_ref(&coded_anc));
        if ret < 0 {
            return Err(ret);
        }

        Ok(Some(crate::packet_with_data(packet, out)))
    }

    fn name(&self) -> &'static str {
        "eia608_to_smpte436m"
    }
}
