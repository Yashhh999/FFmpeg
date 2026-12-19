//! `libavformat/dovi_isom.c` (`FFmpeg` release/9.1) literal port: DOVI ISO
//! Media common code, i.e. the Dolby Vision decoder configuration record
//! carried in `dvcC`/`dvvC`/`dvwC` boxes.
//!
//! Workspace mappings:
//! * `AVDOVIDecoderConfigurationRecord` (`libavutil/dovi_meta.h`) is defined
//!   here as [`DoviDecoderConfigurationRecord`]. It is nine `uint8_t` fields
//!   with no padding, so [`DoviDecoderConfigurationRecord::to_bytes`] is the
//!   exact C in-memory image. `rustmpeg-bsf` is not a dependency of this
//!   crate, so its record type cannot be reused.
//! * `av_dovi_alloc()`/`av_free()` (`libavutil/dovi_meta.c`, not part of
//!   `dovi_isom.c`) become `Default`/drop: `av_dovi_alloc` is
//!   `av_mallocz(sizeof(record))` and reports `sizeof(record)` = 9 through
//!   `size`, modelled by [`DOVI_CONF_SIZE`].
//! * `AVStream *st` / `st->codecpar->coded_side_data` becomes an explicit
//!   `&mut Vec<(i32, Vec<u8>)>` argument because the workspace
//!   `AVCodecParameters` has no `coded_side_data` field (same convention as
//!   `rustmpeg-bsf`).
//! * `av_log(logctx, ...)` diagnostics are not modeled.
//! * Allocation failure is not modeled (Rust allocation aborts), so the
//!   `AVERROR(ENOMEM)` paths of `av_dovi_alloc`/`av_packet_side_data_add`
//!   are unreachable here.
//!
//! Documented limits: the C `uint64_t size` parameter is the slice length
//! (the mov demuxer already clamps it to `ISOM_DVCC_DVVC_SIZE`). Bits past
//! the 38 meaningful bits of the record are ignored on parse and written as
//! zero, exactly like C, so a box with non-zero reserved bits does not round
//! trip byte-identically (it is canonicalised).

use rustmpeg_bitstream::PutBitContext;
use rustmpeg_util::AVERROR_INVALIDDATA;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// `ISOM_DVCC_DVVC_SIZE` (`dovi_isom.h`): payload size of a
/// `dvcC`/`dvvC`/`dvwC` box (24 bytes).
pub const ISOM_DVCC_DVVC_SIZE: usize = 24;

/// `sizeof(AVDOVIDecoderConfigurationRecord)` (`libavutil/dovi_meta.h`).
pub const DOVI_CONF_SIZE: usize = 9;

/// `AV_PKT_DATA_DOVI_CONF` (`libavcodec/packet.h`).
pub const AV_PKT_DATA_DOVI_CONF: i32 = 29;

/// `AV_DOVI_COMPRESSION_*` (`libavutil/dovi_meta.h`).
pub const AV_DOVI_COMPRESSION_NONE: i32 = 0;
pub const AV_DOVI_COMPRESSION_LIMITED: i32 = 1;
pub const AV_DOVI_COMPRESSION_RESERVED: i32 = 2;
pub const AV_DOVI_COMPRESSION_EXTENDED: i32 = 3;

// ---------------------------------------------------------------------------
// AVDOVIDecoderConfigurationRecord
// ---------------------------------------------------------------------------

/// `AVDOVIDecoderConfigurationRecord` (`libavutil/dovi_meta.h`): nine
/// packed one-byte fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DoviDecoderConfigurationRecord {
    pub dv_version_major: u8,
    pub dv_version_minor: u8,
    pub dv_profile: u8,
    pub dv_level: u8,
    pub rpu_present_flag: u8,
    pub el_present_flag: u8,
    pub bl_present_flag: u8,
    pub dv_bl_signal_compatibility_id: u8,
    pub dv_md_compression: u8,
}

impl DoviDecoderConfigurationRecord {
    /// Reads the record from its nine-byte C image (`AV_PKT_DATA_DOVI_CONF`
    /// side data). Short input zero-fills the tail, matching a zero-padded
    /// struct read.
    #[must_use]
    pub fn from_bytes(data: &[u8]) -> Self {
        let b = |i: usize| data.get(i).copied().unwrap_or(0);
        Self {
            dv_version_major: b(0),
            dv_version_minor: b(1),
            dv_profile: b(2),
            dv_level: b(3),
            rpu_present_flag: b(4),
            el_present_flag: b(5),
            bl_present_flag: b(6),
            dv_bl_signal_compatibility_id: b(7),
            dv_md_compression: b(8),
        }
    }

    /// Serialises the record to its nine-byte C image.
    #[must_use]
    pub fn to_bytes(self) -> [u8; DOVI_CONF_SIZE] {
        [
            self.dv_version_major,
            self.dv_version_minor,
            self.dv_profile,
            self.dv_level,
            self.rpu_present_flag,
            self.el_present_flag,
            self.bl_present_flag,
            self.dv_bl_signal_compatibility_id,
            self.dv_md_compression,
        ]
    }
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

/// `if (size > (1 << 30) || size < 4) return AVERROR_INVALIDDATA;`
fn dvcc_dvvc_size_valid(size: u64) -> bool {
    (4..=(1 << 30)).contains(&size)
}

/// The record-reading part of `ff_isom_parse_dvcc_dvvc()`: reads the
/// bit-packed payload into a [`DoviDecoderConfigurationRecord`].
///
/// # Errors
/// [`AVERROR_INVALIDDATA`] when `buf_ptr.len()` is outside `[4, 1 << 30]`.
pub fn parse_dvcc_dvvc(buf_ptr: &[u8]) -> Result<DoviDecoderConfigurationRecord, i32> {
    let size = buf_ptr.len() as u64;
    if !dvcc_dvvc_size_valid(size) {
        return Err(AVERROR_INVALIDDATA);
    }

    // av_dovi_alloc(&dovi_size): zeroed record, dovi_size = 9.
    let buf = (u32::from(buf_ptr[2]) << 8) | u32::from(buf_ptr[3]);
    let mut dovi = DoviDecoderConfigurationRecord {
        dv_version_major: buf_ptr[0], // 8 bits
        dv_version_minor: buf_ptr[1], // 8 bits
        dv_profile: ((buf >> 9) & 0x7f) as u8, // 7 bits
        dv_level: ((buf >> 3) & 0x3f) as u8, // 6 bits
        rpu_present_flag: ((buf >> 2) & 0x01) as u8, // 1 bit
        el_present_flag: ((buf >> 1) & 0x01) as u8, // 1 bit
        bl_present_flag: (buf & 0x01) as u8, // 1 bit
        dv_bl_signal_compatibility_id: 0,
        dv_md_compression: 0,
    };

    // Has enough remaining data
    if size >= 5 {
        let byte = buf_ptr[4];
        dovi.dv_bl_signal_compatibility_id = (byte >> 4) & 0x0f; // 4 bits
        dovi.dv_md_compression = (byte >> 2) & 0x03; // 2 bits
    } else {
        // 0 stands for None
        // Dolby Vision V1.2.93 profiles and levels
        dovi.dv_bl_signal_compatibility_id = 0;
        // AV_DOVI_COMPRESSION_NONE is 0, in range of the 2-bit field.
        #[allow(clippy::cast_possible_truncation)]
        {
            dovi.dv_md_compression = AV_DOVI_COMPRESSION_NONE as u8;
        }
    }

    Ok(dovi)
}

/// `ff_isom_parse_dvcc_dvvc()`: parses a `dvcC`/`dvvC`/`dvwC` payload and adds
/// the record as `AV_PKT_DATA_DOVI_CONF` coded side data.
///
/// `coded_side_data` models `st->codecpar->coded_side_data` +
/// `nb_coded_side_data`; `av_packet_side_data_add()` replaces an existing
/// entry of the same type, otherwise appends.
///
/// # Errors
/// [`AVERROR_INVALIDDATA`] for a payload shorter than 4 bytes or longer than
/// `1 << 30`.
pub fn ff_isom_parse_dvcc_dvvc(
    coded_side_data: &mut Vec<(i32, Vec<u8>)>,
    buf_ptr: &[u8],
) -> Result<(), i32> {
    let dovi = parse_dvcc_dvvc(buf_ptr)?;

    // av_packet_side_data_add(..., AV_PKT_DATA_DOVI_CONF, (uint8_t *)dovi,
    //                         dovi_size, 0): packet_side_data_add() replaces
    //                         the data of a same-type entry, else appends.
    let data = dovi.to_bytes().to_vec();
    if let Some(entry) = coded_side_data
        .iter_mut()
        .find(|(ty, _)| *ty == AV_PKT_DATA_DOVI_CONF)
    {
        entry.1 = data;
    } else {
        coded_side_data.push((AV_PKT_DATA_DOVI_CONF, data));
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

/// `ff_isom_put_dvcc_dvvc()`: writes the 24-byte payload of a
/// `dvcC`/`dvvC`/`dvwC` box (the caller picks the fourcc from
/// `dv_profile`: `dvcC` for <= 7, `dvvC` for 8..10, `dvwC` for > 10).
pub fn ff_isom_put_dvcc_dvvc(
    out: &mut [u8; ISOM_DVCC_DVVC_SIZE],
    dovi: &DoviDecoderConfigurationRecord,
) {
    let mut pb = PutBitContext::with_capacity(ISOM_DVCC_DVVC_SIZE);

    pb.put_bits(8, u64::from(dovi.dv_version_major));
    pb.put_bits(8, u64::from(dovi.dv_version_minor));
    pb.put_bits(7, u64::from(dovi.dv_profile & 0x7f));
    pb.put_bits(6, u64::from(dovi.dv_level & 0x3f));
    pb.put_bits(1, u64::from(dovi.rpu_present_flag != 0));
    pb.put_bits(1, u64::from(dovi.el_present_flag != 0));
    pb.put_bits(1, u64::from(dovi.bl_present_flag != 0));
    pb.put_bits(4, u64::from(dovi.dv_bl_signal_compatibility_id & 0x0f));
    pb.put_bits(2, u64::from(dovi.dv_md_compression & 0x03));

    pb.put_bits(26, 0); // reserved
    pb.put_bits32(0); // reserved
    pb.put_bits32(0); // reserved
    pb.put_bits32(0); // reserved
    pb.put_bits32(0); // reserved

    pb.flush_put_bits();

    out.copy_from_slice(&pb.output()[..ISOM_DVCC_DVVC_SIZE]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The C size guard is `size > (1 << 30) || size < 4`; the upper bound is
    /// not reachable from an integration test without a 1 GiB allocation.
    #[test]
    fn size_guard_boundaries() {
        for size in [0u64, 1, 2, 3] {
            assert!(!dvcc_dvvc_size_valid(size), "size {size}");
        }
        for size in [4u64, 5, 8, 9, 24, (1 << 30) - 1, 1 << 30] {
            assert!(dvcc_dvvc_size_valid(size), "size {size}");
        }
        for size in [(1 << 30) + 1, u64::MAX] {
            assert!(!dvcc_dvvc_size_valid(size), "size {size}");
        }
    }

    #[test]
    fn record_image_round_trips() {
        let rec = DoviDecoderConfigurationRecord {
            dv_version_major: 1,
            dv_version_minor: 0,
            dv_profile: 8,
            dv_level: 6,
            rpu_present_flag: 1,
            el_present_flag: 0,
            bl_present_flag: 1,
            dv_bl_signal_compatibility_id: 4,
            dv_md_compression: 0,
        };
        assert_eq!(DoviDecoderConfigurationRecord::from_bytes(&rec.to_bytes()), rec);
        assert_eq!(rec.to_bytes().len(), DOVI_CONF_SIZE);
    }
}
