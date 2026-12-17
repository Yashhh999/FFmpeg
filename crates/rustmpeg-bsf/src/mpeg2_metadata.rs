//! `mpeg2_metadata` bitstream filter
//! (`libavcodec/bsf/mpeg2_metadata.c`, release/9.1).
//!
//! Edits MPEG-2 sequence-level metadata through the Coded Bitstream layer:
//!
//! * `display_aspect_ratio` - reduces the requested ratio (bounded by 65535)
//!   and maps 4:3 / 16:9 / 221:100 to `aspect_ratio_information` 2 / 3 / 4,
//!   any other ratio to 1 (square);
//! * `frame_rate` - `ff_mpeg12_find_best_frame_rate` (nonstandard = 0) sets
//!   `frame_rate_code` and the sequence-extension `frame_rate_extension_n/d`;
//! * `video_format`, `colour_primaries`, `transfer_characteristics`,
//!   `matrix_coefficients` - edit (or insert, right after the sequence
//!   extension) a sequence display extension.
//!
//! The C implementation runs the whole fragment through `cbs_mpeg2` read and
//! write.  This port reproduces the split/assemble logic of
//! `cbs_mpeg2_split_fragment` / `cbs_mpeg2_assemble_fragment` (each unit is
//! re-emitted as `00 00 01` + unit data, start-code padding normalised) and
//! parses/writes the sequence header, sequence extension and sequence display
//! extension with the exact syntax template field order.  Other unit types
//! (picture header, picture coding extension, slices, user data, ...) are
//! carried through byte-identically: the C read/write round trip of those
//! units is the identity for valid streams (verified against the oracle with
//! a no-op run), and their content never influences this filter.
//!
//! Options are builder methods with upstream's defaults and ranges.
//! `par_out.extradata` (the C generic init re-writes the input extradata) is
//! exposed through [`Mpeg2MetadataBsf::extradata_out`].

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG2VIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{error::AVERROR_INVALIDDATA, rational::av_cmp_q, AVPacket, AVRational};

use crate::extract_extradata::avpriv_find_start_code;

/// MPEG-2 start codes (`mpeg12.h`, `mpeg12data`).
#[allow(dead_code)] // full start-code table, as in the C header
const MPEG2_START_PICTURE: u8 = 0x00;
#[allow(dead_code)]
const MPEG2_START_USER_DATA: u8 = 0xB2;
const MPEG2_START_SEQUENCE_HEADER: u8 = 0xB3;
const MPEG2_START_EXTENSION: u8 = 0xB5;
#[allow(dead_code)]
const MPEG2_START_SEQUENCE_END: u8 = 0xB7;
#[allow(dead_code)]
const MPEG2_START_GROUP: u8 = 0xB8;

/// `MPEG2_EXTENSION_SEQUENCE`, `MPEG2_EXTENSION_SEQUENCE_DISPLAY`.
const MPEG2_EXTENSION_SEQUENCE: u8 = 1;
const MPEG2_EXTENSION_SEQUENCE_DISPLAY: u8 = 2;

/// `ff_mpeg12_frame_rate_tab[16]` (`mpeg12framerate.c`).
const MPEG12_FRAME_RATE_TAB: [AVRational; 16] = [
    AVRational::new(0, 0),
    AVRational::new(24000, 1001),
    AVRational::new(24, 1),
    AVRational::new(25, 1),
    AVRational::new(30000, 1001),
    AVRational::new(30, 1),
    AVRational::new(50, 1),
    AVRational::new(60000, 1001),
    AVRational::new(60, 1),
    AVRational::new(15, 1),
    AVRational::new(5, 1),
    AVRational::new(10, 1),
    AVRational::new(12, 1),
    AVRational::new(15, 1),
    AVRational::new(0, 0),
    AVRational::new(0, 0),
];

/// `ff_mpeg12_find_best_frame_rate` (`mpeg12framerate.c`) with
/// `nonstandard = 0` and `ext_n`/`ext_d` present (`mpeg2 = 1`).
fn find_best_frame_rate(frame_rate: AVRational) -> (i32, i32, i32) {
    let max_code = 8;
    let mut best_c = 4;
    let mut best_n = 1;
    let mut best_d = 1;
    let mut best_error = AVRational::new(i32::MAX, 1);
    let mut found = false;

    for c in 1..=max_code {
        if av_cmp_q(frame_rate, MPEG12_FRAME_RATE_TAB[c as usize]) == 0 {
            best_c = c;
            found = true;
            break;
        }
    }

    if !found {
        for c in 1..=max_code {
            for n in 1..=4 {
                for d in 1..=32 {
                    let test = MPEG12_FRAME_RATE_TAB[c as usize].mul_q(AVRational::new(n, d));
                    let cmp = av_cmp_q(test, frame_rate);
                    if cmp == 0 {
                        best_c = c;
                        best_n = n;
                        best_d = d;
                        found = true;
                        break;
                    }
                    let error = if cmp < 0 {
                        frame_rate.div_q(test)
                    } else {
                        test.div_q(frame_rate)
                    };
                    let cmp = av_cmp_q(error, best_error);
                    if cmp < 0 || (cmp == 0 && n == 1 && d == 1) {
                        best_c = c;
                        best_n = n;
                        best_d = d;
                        best_error = error;
                    }
                }
                if found {
                    break;
                }
            }
            if found {
                break;
            }
        }
    }

    (best_c, best_n - 1, best_d - 1)
}

// ---------------------------------------------------------------------------
// CBS primitives (cbs_internal.h) over the shared bit reader/writer
// ---------------------------------------------------------------------------

fn read_ui(gb: &mut GetBitContext<'_>, width: i32) -> u32 {
    gb.get_bits(width)
}

/// `ff_cbs_read_unsigned` with a `[range_min, range_max]` check.
fn read_ur(
    gb: &mut GetBitContext<'_>,
    width: i32,
    range_min: u32,
    range_max: u32,
) -> Result<u32, i32> {
    let value = read_ui(gb, width);
    if value < range_min || value > range_max {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(value)
}

/// `ff_cbs_write_unsigned` with a `[range_min, range_max]` check.
fn write_ur(
    pb: &mut PutBitContext,
    width: i32,
    value: u32,
    range_min: u32,
    range_max: u32,
) -> Result<(), i32> {
    if value < range_min || value > range_max {
        return Err(AVERROR_INVALIDDATA);
    }
    pb.put_bits(width, u64::from(value));
    Ok(())
}

/// `uir`: range `[1, MAX_UINT_BITS(width)]`.
fn read_uir(gb: &mut GetBitContext<'_>, width: i32) -> Result<u32, i32> {
    read_ur(
        gb,
        width,
        1,
        if width >= 32 {
            u32::MAX
        } else {
            (1u32 << width) - 1
        },
    )
}

fn write_uir(pb: &mut PutBitContext, width: i32, value: u32) -> Result<(), i32> {
    write_ur(
        pb,
        width,
        value,
        1,
        if width >= 32 {
            u32::MAX
        } else {
            (1u32 << width) - 1
        },
    )
}

/// `marker_bit()`: read checks 1, write emits 1.
fn read_marker(gb: &mut GetBitContext<'_>) -> Result<(), i32> {
    if gb.get_bits1() != 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

fn write_marker(pb: &mut PutBitContext) {
    pb.put_bits(1, 1);
}

// ---------------------------------------------------------------------------
// Syntax structures
// ---------------------------------------------------------------------------

/// `MPEG2RawSequenceHeader` (`cbs_mpeg2.h`).
#[derive(Debug, Clone)]
struct SequenceHeader {
    sequence_header_code: u8,
    horizontal_size_value: u16,
    vertical_size_value: u16,
    aspect_ratio_information: u8,
    frame_rate_code: u8,
    bit_rate_value: u32,
    vbv_buffer_size_value: u16,
    constrained_parameters_flag: u8,
    load_intra_quantiser_matrix: u8,
    intra_quantiser_matrix: [u8; 64],
    load_non_intra_quantiser_matrix: u8,
    non_intra_quantiser_matrix: [u8; 64],
}

impl Default for SequenceHeader {
    fn default() -> Self {
        Self {
            sequence_header_code: 0,
            horizontal_size_value: 0,
            vertical_size_value: 0,
            aspect_ratio_information: 0,
            frame_rate_code: 0,
            bit_rate_value: 0,
            vbv_buffer_size_value: 0,
            constrained_parameters_flag: 0,
            load_intra_quantiser_matrix: 0,
            intra_quantiser_matrix: [0; 64],
            load_non_intra_quantiser_matrix: 0,
            non_intra_quantiser_matrix: [0; 64],
        }
    }
}

/// `MPEG2RawSequenceExtension`.
#[derive(Debug, Clone, Default)]
struct SequenceExtension {
    profile_and_level_indication: u8,
    progressive_sequence: u8,
    chroma_format: u8,
    horizontal_size_extension: u8,
    vertical_size_extension: u8,
    bit_rate_extension: u16,
    vbv_buffer_size_extension: u8,
    low_delay: u8,
    frame_rate_extension_n: u8,
    frame_rate_extension_d: u8,
}

/// `MPEG2RawSequenceDisplayExtension`.
#[derive(Debug, Clone, Default)]
struct SequenceDisplayExtension {
    video_format: u8,
    colour_description: u8,
    colour_primaries: u8,
    transfer_characteristics: u8,
    matrix_coefficients: u8,
    display_horizontal_size: u16,
    display_vertical_size: u16,
}

/// `MPEG2RawExtensionData.data` union (only the members this filter uses).
#[derive(Debug, Clone)]
enum ExtensionKind {
    Sequence(SequenceExtension),
    SequenceDisplay(SequenceDisplayExtension),
    /// Any other extension identifier: bytes are carried through.
    Other,
}

/// `MPEG2RawExtensionData`.
#[derive(Debug, Clone)]
struct ExtensionData {
    extension_start_code: u8,
    extension_start_code_identifier: u8,
    data: ExtensionKind,
}

/// Parsed content of a fragment unit.
#[derive(Debug, Clone)]
enum Content {
    None,
    SequenceHeader(SequenceHeader),
    Extension(ExtensionData),
}

/// One `CodedBitstreamUnit` of the MPEG-2 fragment.
#[derive(Debug, Clone)]
struct Mpeg2Unit {
    type_: u8,
    data: Vec<u8>,
    content: Content,
}

fn read_sequence_header(gb: &mut GetBitContext<'_>) -> Result<SequenceHeader, i32> {
    let mut sh = SequenceHeader::default();
    sh.sequence_header_code = read_ui(gb, 8) as u8;
    sh.horizontal_size_value = read_uir(gb, 12)? as u16;
    sh.vertical_size_value = read_uir(gb, 12)? as u16;
    sh.aspect_ratio_information = read_uir(gb, 4)? as u8;
    sh.frame_rate_code = read_uir(gb, 4)? as u8;
    sh.bit_rate_value = read_ui(gb, 18);
    read_marker(gb)?;
    sh.vbv_buffer_size_value = read_ui(gb, 10) as u16;
    sh.constrained_parameters_flag = read_ui(gb, 1) as u8;
    sh.load_intra_quantiser_matrix = read_ui(gb, 1) as u8;
    if sh.load_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            sh.intra_quantiser_matrix[i] = read_uir(gb, 8)? as u8;
        }
    }
    sh.load_non_intra_quantiser_matrix = read_ui(gb, 1) as u8;
    if sh.load_non_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            sh.non_intra_quantiser_matrix[i] = read_uir(gb, 8)? as u8;
        }
    }
    Ok(sh)
}

fn write_sequence_header(pb: &mut PutBitContext, sh: &SequenceHeader) -> Result<(), i32> {
    pb.put_bits(8, u64::from(sh.sequence_header_code));
    write_uir(pb, 12, u32::from(sh.horizontal_size_value))?;
    write_uir(pb, 12, u32::from(sh.vertical_size_value))?;
    write_uir(pb, 4, u32::from(sh.aspect_ratio_information))?;
    write_uir(pb, 4, u32::from(sh.frame_rate_code))?;
    pb.put_bits(18, u64::from(sh.bit_rate_value));
    write_marker(pb);
    pb.put_bits(10, u64::from(sh.vbv_buffer_size_value));
    pb.put_bits(1, u64::from(sh.constrained_parameters_flag));
    pb.put_bits(1, u64::from(sh.load_intra_quantiser_matrix));
    if sh.load_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            write_uir(pb, 8, u32::from(sh.intra_quantiser_matrix[i]))?;
        }
    }
    pb.put_bits(1, u64::from(sh.load_non_intra_quantiser_matrix));
    if sh.load_non_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            write_uir(pb, 8, u32::from(sh.non_intra_quantiser_matrix[i]))?;
        }
    }
    Ok(())
}

fn read_sequence_extension(gb: &mut GetBitContext<'_>) -> Result<SequenceExtension, i32> {
    Ok(SequenceExtension {
        profile_and_level_indication: read_ui(gb, 8) as u8,
        progressive_sequence: read_ui(gb, 1) as u8,
        chroma_format: read_ui(gb, 2) as u8,
        horizontal_size_extension: read_ui(gb, 2) as u8,
        vertical_size_extension: read_ui(gb, 2) as u8,
        bit_rate_extension: read_ui(gb, 12) as u16,
        vbv_buffer_size_extension: {
            read_marker(gb)?;
            read_ui(gb, 8) as u8
        },
        low_delay: read_ui(gb, 1) as u8,
        frame_rate_extension_n: read_ui(gb, 2) as u8,
        frame_rate_extension_d: read_ui(gb, 5) as u8,
    })
}

fn write_sequence_extension(pb: &mut PutBitContext, se: &SequenceExtension) {
    pb.put_bits(8, u64::from(se.profile_and_level_indication));
    pb.put_bits(1, u64::from(se.progressive_sequence));
    pb.put_bits(2, u64::from(se.chroma_format));
    pb.put_bits(2, u64::from(se.horizontal_size_extension));
    pb.put_bits(2, u64::from(se.vertical_size_extension));
    pb.put_bits(12, u64::from(se.bit_rate_extension));
    write_marker(pb);
    pb.put_bits(8, u64::from(se.vbv_buffer_size_extension));
    pb.put_bits(1, u64::from(se.low_delay));
    pb.put_bits(2, u64::from(se.frame_rate_extension_n));
    pb.put_bits(5, u64::from(se.frame_rate_extension_d));
}

fn read_sequence_display_extension(
    gb: &mut GetBitContext<'_>,
) -> Result<SequenceDisplayExtension, i32> {
    let mut sde = SequenceDisplayExtension {
        video_format: read_ui(gb, 3) as u8,
        ..SequenceDisplayExtension::default()
    };
    sde.colour_description = read_ui(gb, 1) as u8;
    if sde.colour_description != 0 {
        // READ_AND_PATCH: value 0 is invalid, replaced by 2 (unknown).
        sde.colour_primaries = read_ui(gb, 8) as u8;
        if sde.colour_primaries == 0 {
            sde.colour_primaries = 2;
        }
        sde.transfer_characteristics = read_ui(gb, 8) as u8;
        if sde.transfer_characteristics == 0 {
            sde.transfer_characteristics = 2;
        }
        sde.matrix_coefficients = read_ui(gb, 8) as u8;
        if sde.matrix_coefficients == 0 {
            sde.matrix_coefficients = 2;
        }
    } else {
        sde.colour_primaries = 2;
        sde.transfer_characteristics = 2;
        sde.matrix_coefficients = 2;
    }
    sde.display_horizontal_size = read_ui(gb, 14) as u16;
    read_marker(gb)?;
    sde.display_vertical_size = read_ui(gb, 14) as u16;
    Ok(sde)
}

fn write_sequence_display_extension(
    pb: &mut PutBitContext,
    sde: &SequenceDisplayExtension,
) -> Result<(), i32> {
    pb.put_bits(3, u64::from(sde.video_format));
    pb.put_bits(1, u64::from(sde.colour_description));
    if sde.colour_description != 0 {
        write_uir(pb, 8, u32::from(sde.colour_primaries))?;
        write_uir(pb, 8, u32::from(sde.transfer_characteristics))?;
        write_uir(pb, 8, u32::from(sde.matrix_coefficients))?;
    }
    pb.put_bits(14, u64::from(sde.display_horizontal_size));
    write_marker(pb);
    pb.put_bits(14, u64::from(sde.display_vertical_size));
    Ok(())
}

fn read_extension_data(gb: &mut GetBitContext<'_>) -> Result<ExtensionData, i32> {
    let extension_start_code = read_ui(gb, 8) as u8;
    let extension_start_code_identifier = read_ui(gb, 4) as u8;
    let data = match extension_start_code_identifier {
        MPEG2_EXTENSION_SEQUENCE => ExtensionKind::Sequence(read_sequence_extension(gb)?),
        MPEG2_EXTENSION_SEQUENCE_DISPLAY => {
            ExtensionKind::SequenceDisplay(read_sequence_display_extension(gb)?)
        }
        // The C code returns AVERROR_PATCHWELCOME for unsupported extension
        // IDs.  Since those units are carried through raw here (they never
        // influence the filter), they are accepted as `Other`.
        _ => ExtensionKind::Other,
    };
    Ok(ExtensionData {
        extension_start_code,
        extension_start_code_identifier,
        data,
    })
}

fn write_extension_data(pb: &mut PutBitContext, ext: &ExtensionData) -> Result<(), i32> {
    pb.put_bits(8, u64::from(ext.extension_start_code));
    pb.put_bits(4, u64::from(ext.extension_start_code_identifier));
    match &ext.data {
        ExtensionKind::Sequence(se) => write_sequence_extension(pb, se),
        ExtensionKind::SequenceDisplay(sde) => {
            write_sequence_display_extension(pb, sde)?;
        }
        ExtensionKind::Other => {}
    }
    Ok(())
}

/// `cbs_mpeg2_split_fragment`: splits a packet into start-code units.
fn split_fragment(data: &[u8]) -> Result<Vec<Mpeg2Unit>, i32> {
    let end = data.len();
    let mut start_code: u32 = u32::MAX;
    let mut start = avpriv_find_start_code(data, 0, end, &mut start_code);
    if start_code >> 8 != 0x000001 {
        // No start code found.
        return Err(AVERROR_INVALIDDATA);
    }
    let mut units = Vec::new();
    loop {
        let unit_type = (start_code & 0xff) as u8;
        start_code = u32::MAX;
        // C: end = avpriv_find_start_code(start--, ...) -- the call uses the
        // old start (after the identifier), then start points at the
        // identifier for the unit extraction below.
        let ident_pos = start.saturating_sub(1);
        let unit_end = avpriv_find_start_code(data, start, end, &mut start_code);
        let unit_size = if start_code >> 8 == 0x000001 {
            // Unit runs from the identifier to the beginning of the next
            // start code (including any padding zeroes): (end - 4) - start.
            (unit_end - 4).saturating_sub(ident_pos)
        } else {
            unit_end.saturating_sub(ident_pos)
        };
        let unit_data = data[ident_pos.min(end)..(ident_pos + unit_size).min(end)].to_vec();
        units.push(Mpeg2Unit {
            type_: unit_type,
            data: unit_data,
            content: Content::None,
        });
        start = unit_end;
        if start_code >> 8 != 0x000001 {
            break;
        }
    }
    Ok(units)
}

/// The `mpeg2_metadata` bitstream filter.
#[derive(Debug, Clone)]
pub struct Mpeg2MetadataBsf {
    /// `MPEG2MetadataContext.sequence_display_extension` (persistent).
    sequence_display_extension: ExtensionData,
    display_aspect_ratio: AVRational,
    frame_rate: AVRational,
    video_format: i32,
    colour_primaries: i32,
    transfer_characteristics: i32,
    matrix_coefficients: i32,
    mpeg1_warned: bool,
    /// `AVBSFContext.par_out.extradata` after `init`.
    extradata_out: Vec<u8>,
}

impl Default for Mpeg2MetadataBsf {
    fn default() -> Self {
        Self {
            sequence_display_extension: ExtensionData {
                extension_start_code: MPEG2_START_EXTENSION,
                extension_start_code_identifier: MPEG2_EXTENSION_SEQUENCE_DISPLAY,
                data: ExtensionKind::SequenceDisplay(SequenceDisplayExtension::default()),
            },
            display_aspect_ratio: AVRational::new(0, 1),
            frame_rate: AVRational::new(0, 1),
            video_format: -1,
            colour_primaries: -1,
            transfer_characteristics: -1,
            matrix_coefficients: -1,
            mpeg1_warned: false,
            extradata_out: Vec::new(),
        }
    }
}

impl Mpeg2MetadataBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `display_aspect_ratio` option (default 0/1, range 0..65535).
    #[must_use]
    pub fn display_aspect_ratio(mut self, ratio: AVRational) -> Self {
        self.display_aspect_ratio = ratio;
        self
    }

    /// `frame_rate` option (default 0/1).
    #[must_use]
    pub fn frame_rate(mut self, rate: AVRational) -> Self {
        self.frame_rate = rate;
        self
    }

    /// `video_format` option (default -1, range -1..7).
    #[must_use]
    pub fn video_format(mut self, v: i32) -> Self {
        self.video_format = v;
        self
    }

    /// `colour_primaries` option (default -1, range -1..255).
    #[must_use]
    pub fn colour_primaries(mut self, v: i32) -> Self {
        self.colour_primaries = v;
        self
    }

    /// `transfer_characteristics` option (default -1, range -1..255).
    #[must_use]
    pub fn transfer_characteristics(mut self, v: i32) -> Self {
        self.transfer_characteristics = v;
        self
    }

    /// `matrix_coefficients` option (default -1, range -1..255).
    #[must_use]
    pub fn matrix_coefficients(mut self, v: i32) -> Self {
        self.matrix_coefficients = v;
        self
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// Parse a fragment into units with content (the C `read_unit`).
    fn read_units(&self, data: &[u8]) -> Result<Vec<Mpeg2Unit>, i32> {
        let mut units = split_fragment(data)?;
        for unit in &mut units {
            let mut gb = GetBitContext::init_get_bits(&unit.data);
            match unit.type_ {
                MPEG2_START_SEQUENCE_HEADER => {
                    unit.content = Content::SequenceHeader(read_sequence_header(&mut gb)?);
                }
                MPEG2_START_EXTENSION => {
                    unit.content = Content::Extension(read_extension_data(&mut gb)?);
                }
                // Picture header / user data / group / sequence end / slices
                // are not needed by the update function: kept raw.
                _ => {}
            }
        }
        Ok(units)
    }

    /// Write units back to a byte stream (the C `write_unit` +
    /// `assemble_fragment`).
    fn write_units(&self, units: &[Mpeg2Unit]) -> Result<Vec<u8>, i32> {
        let mut out = Vec::new();
        for unit in units {
            let data = match &unit.content {
                Content::None => unit.data.clone(),
                Content::SequenceHeader(sh) => {
                    let mut pb = PutBitContext::new();
                    write_sequence_header(&mut pb, sh)?;
                    pb.flush_put_bits();
                    pb.output().to_vec()
                }
                Content::Extension(ext) => match ext.data {
                    ExtensionKind::Other => unit.data.clone(),
                    _ => {
                        let mut pb = PutBitContext::new();
                        write_extension_data(&mut pb, ext)?;
                        pb.flush_put_bits();
                        pb.output().to_vec()
                    }
                },
            };
            out.extend_from_slice(&[0, 0, 1]);
            out.extend_from_slice(&data);
        }
        Ok(out)
    }

    /// `mpeg2_metadata_update_fragment` (pkt is only used for logging).
    fn update_fragment(&mut self, units: &mut Vec<Mpeg2Unit>) -> Result<(), i32> {
        let mut sh_idx = None;
        let mut se_idx = None;
        let mut sde_idx = None;
        for (i, unit) in units.iter().enumerate() {
            match (&unit.content, unit.type_) {
                (Content::SequenceHeader(_), _) => sh_idx = Some(i),
                (Content::Extension(ext), _) => match ext.data {
                    ExtensionKind::Sequence(_) => se_idx = Some(i),
                    ExtensionKind::SequenceDisplay(_) => sde_idx = Some(i),
                    ExtensionKind::Other => {}
                },
                _ => {}
            }
        }

        let (Some(sh_i), Some(se_i)) = (sh_idx, se_idx) else {
            // No sequence header and sequence extension: not MPEG-2 video.
            if sh_idx.is_some() && !self.mpeg1_warned {
                // "Stream contains a sequence header but not a sequence
                // extension: maybe it's actually MPEG-1?"
                self.mpeg1_warned = true;
            }
            return Ok(());
        };

        let mut sh = match &units[sh_i].content {
            Content::SequenceHeader(sh) => sh.clone(),
            _ => unreachable!(),
        };
        let mut se = match &units[se_i].content {
            Content::Extension(ExtensionData {
                data: ExtensionKind::Sequence(se),
                ..
            }) => se.clone(),
            _ => unreachable!(),
        };

        if self.display_aspect_ratio.num != 0 && self.display_aspect_ratio.den != 0 {
            let (num, den, _) = rustmpeg_util::rational::av_reduce(
                i64::from(self.display_aspect_ratio.num),
                i64::from(self.display_aspect_ratio.den),
                65535,
            );
            sh.aspect_ratio_information = if num == 4 && den == 3 {
                2
            } else if num == 16 && den == 9 {
                3
            } else if num == 221 && den == 100 {
                4
            } else {
                1
            };
        }

        if self.frame_rate.num != 0 && self.frame_rate.den != 0 {
            let (code, ext_n, ext_d) = find_best_frame_rate(self.frame_rate);
            sh.frame_rate_code = code as u8;
            se.frame_rate_extension_n = ext_n as u8;
            se.frame_rate_extension_d = ext_d as u8;
        }

        if self.video_format >= 0
            || self.colour_primaries >= 0
            || self.transfer_characteristics >= 0
            || self.matrix_coefficients >= 0
        {
            let mut sde = match sde_idx {
                Some(i) => match &units[i].content {
                    Content::Extension(ExtensionData {
                        data: ExtensionKind::SequenceDisplay(sde),
                        ..
                    }) => sde.clone(),
                    _ => unreachable!(),
                },
                None => {
                    let sde = SequenceDisplayExtension {
                        video_format: 5,
                        colour_description: 0,
                        colour_primaries: 2,
                        transfer_characteristics: 2,
                        matrix_coefficients: 2,
                        display_horizontal_size: (u16::from(se.horizontal_size_extension) << 12)
                            | sh.horizontal_size_value,
                        display_vertical_size: (u16::from(se.vertical_size_extension) << 12)
                            | sh.vertical_size_value,
                    };
                    if let ExtensionData {
                        data: ExtensionKind::SequenceDisplay(d),
                        ..
                    } = &mut self.sequence_display_extension
                    {
                        *d = sde.clone();
                    }
                    let ext = self.sequence_display_extension.clone();
                    // ff_cbs_insert_unit_content(frag, se_pos + 1, ...)
                    units.insert(
                        se_i + 1,
                        Mpeg2Unit {
                            type_: MPEG2_START_EXTENSION,
                            data: Vec::new(),
                            content: Content::Extension(ext),
                        },
                    );
                    // Re-find the SDE index after the insertion.
                    sde_idx = Some(se_i + 1);
                    sde
                }
            };

            if self.video_format >= 0 {
                sde.video_format = self.video_format as u8;
            }

            if self.colour_primaries >= 0
                || self.transfer_characteristics >= 0
                || self.matrix_coefficients >= 0
            {
                sde.colour_description = 1;
                if self.colour_primaries >= 0 {
                    sde.colour_primaries = self.colour_primaries as u8;
                }
                if self.transfer_characteristics >= 0 {
                    sde.transfer_characteristics = self.transfer_characteristics as u8;
                }
                if self.matrix_coefficients >= 0 {
                    sde.matrix_coefficients = self.matrix_coefficients as u8;
                }
            }

            if let Some(i) = sde_idx {
                if let Content::Extension(ext) = &mut units[i].content {
                    ext.data = ExtensionKind::SequenceDisplay(sde);
                }
            }
        }

        // Store the possibly modified sequence header / extension back.
        if let Content::SequenceHeader(dst) = &mut units[sh_i].content {
            *dst = sh;
        }
        if let Content::Extension(ext) = &mut units[se_i].content {
            ext.data = ExtensionKind::Sequence(se);
        }

        Ok(())
    }

    /// One `ff_cbs_bsf_generic_filter` pass over a fragment.
    fn filter_fragment(&mut self, data: &[u8]) -> Result<Vec<u8>, i32> {
        let mut units = self.read_units(data)?;
        if units.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        self.update_fragment(&mut units)?;
        self.write_units(&units)
    }
}

impl BitstreamFilter for Mpeg2MetadataBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_MPEG2VIDEO {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }
        // VALIDITY_CHECK(colour_primaries); ... : 0 is forbidden.
        if self.colour_primaries == 0
            || self.transfer_characteristics == 0
            || self.matrix_coefficients == 0
        {
            return Err(rustmpeg_util::error::averror(22));
        }

        // ff_cbs_bsf_generic_init: process par_in extradata.
        self.extradata_out.clear();
        if !par.extradata.is_empty() {
            self.extradata_out = self.filter_fragment(&par.extradata)?;
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let out = self.filter_fragment(packet.data())?;
        Ok(Some(crate::packet_with_data(packet, out)))
    }

    fn name(&self) -> &'static str {
        "mpeg2_metadata"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG1VIDEO;

    #[test]
    fn mpeg1_sequence_header_passes_through() {
        // Sequence header without a sequence extension: not MPEG-2, the
        // filter warns once and writes the fragment unchanged.
        let mut bsf = Mpeg2MetadataBsf::new();
        bsf.init(&AVCodecParameters::new(0, AV_CODEC_ID_MPEG2VIDEO))
            .unwrap();
        let data = [
            0u8, 0, 1, 0xB3, 0x04, 0x00, 0x30, 0x23, 0xFF, 0xFF, 0xE0, 0x18,
        ];
        let pkt = AVPacket::new(&data);
        let out = bsf.filter(&pkt).unwrap().unwrap();
        assert_eq!(out.data(), &data);
    }

    #[test]
    fn zero_colour_primaries_is_rejected_at_init() {
        let mut bsf = Mpeg2MetadataBsf::new().colour_primaries(0);
        assert_eq!(
            bsf.init(&AVCodecParameters::new(0, AV_CODEC_ID_MPEG2VIDEO)),
            Err(rustmpeg_util::error::averror(22))
        );
    }

    #[test]
    fn no_start_code_is_rejected() {
        let mut bsf = Mpeg2MetadataBsf::new();
        bsf.init(&AVCodecParameters::new(0, AV_CODEC_ID_MPEG2VIDEO))
            .unwrap();
        let err = bsf.filter(&AVPacket::new(&[1, 2, 3, 4])).unwrap_err();
        assert_eq!(err, AVERROR_INVALIDDATA);
    }

    #[test]
    fn wrong_codec_is_rejected() {
        let mut bsf = Mpeg2MetadataBsf::new();
        let p = AVCodecParameters::new(0, AV_CODEC_ID_MPEG1VIDEO);
        assert_eq!(bsf.init(&p), Err(rustmpeg_util::error::averror(22)));
    }
}
