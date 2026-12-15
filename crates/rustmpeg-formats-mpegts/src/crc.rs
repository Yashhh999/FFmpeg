//! MPEG-2 CRC-32 (ISO/IEC 13818-1 Annex A): polynomial 0x04C11DB7,
//! non-reflected, init 0xFFFFFFFF, no final XOR.
//!
//! FFmpeg implements this through `av_crc(av_crc_get_table(AV_CRC_32_IEEE),
//! -1, ...)`: the util table is stored byte-swapped and `av_crc` shifts
//! right, so the raw return value is the byte-swap of the standard
//! big-endian CRC value. A valid section fed through `av_crc` yields 0.

use rustmpeg_util::{av_crc_with, AvCrcId};

const INIT: u32 = 0xFFFF_FFFF;

/// Raw FFmpeg-style CRC value (`av_crc(table, -1, data)`).
/// For a complete valid section (including its 4 CRC bytes) this is 0.
#[must_use]
pub fn crc32_mpeg2_raw(data: &[u8]) -> u32 {
    av_crc_with(AvCrcId::Crc32Ieee, INIT, data)
}

/// Standard CRC-32/MPEG-2 value (as stored big-endian in sections).
#[must_use]
pub fn crc32_mpeg2(data: &[u8]) -> u32 {
    crc32_mpeg2_raw(data).swap_bytes()
}

/// Returns the 4 CRC bytes to append to a section body, matching
/// `mpegts_write_section` (big-endian standard CRC / little-endian raw).
#[must_use]
pub fn crc32_mpeg2_bytes(body: &[u8]) -> [u8; 4] {
    crc32_mpeg2_raw(body).to_le_bytes()
}

/// `write_section_data` CRC check: appends nothing; the section must include
/// its trailing 4 CRC bytes.
#[must_use]
pub fn section_crc_valid(section: &[u8]) -> bool {
    section.len() >= 4 && crc32_mpeg2_raw(section) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PAT section from an oracle ffmpeg 9.1 generated TS file
    /// (PID 0, TID 0, TSID 1, program 1 -> PMT PID 0x1000, CRC 2a b1 04 b2).
    const ORACLE_PAT: [u8; 16] = [
        0x00, 0xb0, 0x0d, 0x00, 0x01, 0xc1, 0x00, 0x00, 0x00, 0x01, 0xf0, 0x00, 0x2a, 0xb1, 0x04,
        0xb2,
    ];

    #[test]
    fn standard_check_value() {
        // CRC-32/MPEG-2 check("123456789") = 0x0376E6E7.
        assert_eq!(crc32_mpeg2(b"123456789"), 0x0376_E6E7);
    }

    #[test]
    fn oracle_pat_section_crc() {
        assert_eq!(crc32_mpeg2(&ORACLE_PAT[..12]), 0x2AB1_04B2);
        assert_eq!(crc32_mpeg2_bytes(&ORACLE_PAT[..12]), [0x2a, 0xb1, 0x04, 0xb2]);
        assert!(section_crc_valid(&ORACLE_PAT));
        let mut bad = ORACLE_PAT;
        bad[5] ^= 1;
        assert!(!section_crc_valid(&bad));
    }

    #[test]
    fn roundtrip_arbitrary() {
        let body: Vec<u8> = (0..97u8).map(|i| i.wrapping_mul(37) ^ 0x5a).collect();
        let crc = crc32_mpeg2_bytes(&body);
        let mut sec = body.clone();
        sec.extend_from_slice(&crc);
        assert!(section_crc_valid(&sec));
        assert_eq!(crc32_mpeg2(&body), u32::from_be_bytes(crc));
    }
}
