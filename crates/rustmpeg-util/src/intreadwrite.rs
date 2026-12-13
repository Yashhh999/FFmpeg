//! Unaligned integer load/store helpers (`libavutil/intreadwrite.h`).
//!
//! C uses memcpy + bswap on little-endian hosts; these safe equivalents
//! produce identical byte layouts. All 16/24/32/48/64-bit variants, both
//! endians, plus the `AV_RN/RL/RB/WN/WL/WB` naming convention.

#[inline]
pub const fn av_rb16(p: &[u8]) -> u16 {
    ((p[0] as u16) << 8) | (p[1] as u16)
}
#[inline]
pub const fn av_rl16(p: &[u8]) -> u16 {
    (p[0] as u16) | ((p[1] as u16) << 8)
}
#[inline]
pub const fn av_rb24(p: &[u8]) -> u32 {
    ((p[0] as u32) << 16) | ((p[1] as u32) << 8) | (p[2] as u32)
}
#[inline]
pub const fn av_rl24(p: &[u8]) -> u32 {
    (p[0] as u32) | ((p[1] as u32) << 8) | ((p[2] as u32) << 16)
}
#[inline]
pub const fn av_rb32(p: &[u8]) -> u32 {
    ((p[0] as u32) << 24) | ((p[1] as u32) << 16) | ((p[2] as u32) << 8) | (p[3] as u32)
}
#[inline]
pub const fn av_rl32(p: &[u8]) -> u32 {
    (p[0] as u32) | ((p[1] as u32) << 8) | ((p[2] as u32) << 16) | ((p[3] as u32) << 24)
}
#[inline]
pub const fn av_rb48(p: &[u8]) -> u64 {
    ((p[0] as u64) << 40)
        | ((p[1] as u64) << 32)
        | ((p[2] as u64) << 24)
        | ((p[3] as u64) << 16)
        | ((p[4] as u64) << 8)
        | (p[5] as u64)
}
#[inline]
pub const fn av_rl48(p: &[u8]) -> u64 {
    (p[0] as u64)
        | ((p[1] as u64) << 8)
        | ((p[2] as u64) << 16)
        | ((p[3] as u64) << 24)
        | ((p[4] as u64) << 32)
        | ((p[5] as u64) << 40)
}
#[inline]
pub const fn av_rb64(p: &[u8]) -> u64 {
    ((p[0] as u64) << 56)
        | ((p[1] as u64) << 48)
        | ((p[2] as u64) << 40)
        | ((p[3] as u64) << 32)
        | ((p[4] as u64) << 24)
        | ((p[5] as u64) << 16)
        | ((p[6] as u64) << 8)
        | (p[7] as u64)
}
#[inline]
pub const fn av_rl64(p: &[u8]) -> u64 {
    (p[0] as u64)
        | ((p[1] as u64) << 8)
        | ((p[2] as u64) << 16)
        | ((p[3] as u64) << 24)
        | ((p[4] as u64) << 32)
        | ((p[5] as u64) << 40)
        | ((p[6] as u64) << 48)
        | ((p[7] as u64) << 56)
}

/// Native-endian read of an unaligned word (C `AV_RN*`).
#[inline]
pub const fn av_rn16(p: &[u8]) -> u16 {
    if cfg!(target_endian = "little") { av_rl16(p) } else { av_rb16(p) }
}
#[inline]
pub const fn av_rn32(p: &[u8]) -> u32 {
    if cfg!(target_endian = "little") { av_rl32(p) } else { av_rb32(p) }
}
#[inline]
pub const fn av_rn64(p: &[u8]) -> u64 {
    if cfg!(target_endian = "little") { av_rl64(p) } else { av_rb64(p) }
}

#[inline]
pub const fn av_wb16(p: &mut [u8], v: u16) {
    p[0] = (v >> 8) as u8;
    p[1] = v as u8;
}
#[inline]
pub const fn av_wl16(p: &mut [u8], v: u16) {
    p[0] = v as u8;
    p[1] = (v >> 8) as u8;
}
#[inline]
pub const fn av_wb24(p: &mut [u8], v: u32) {
    p[0] = (v >> 16) as u8;
    p[1] = (v >> 8) as u8;
    p[2] = v as u8;
}
#[inline]
pub const fn av_wl24(p: &mut [u8], v: u32) {
    p[0] = v as u8;
    p[1] = (v >> 8) as u8;
    p[2] = (v >> 16) as u8;
}
#[inline]
pub const fn av_wb32(p: &mut [u8], v: u32) {
    p[0] = (v >> 24) as u8;
    p[1] = (v >> 16) as u8;
    p[2] = (v >> 8) as u8;
    p[3] = v as u8;
}
#[inline]
pub const fn av_wl32(p: &mut [u8], v: u32) {
    p[0] = v as u8;
    p[1] = (v >> 8) as u8;
    p[2] = (v >> 16) as u8;
    p[3] = (v >> 24) as u8;
}
#[inline]
pub const fn av_wb48(p: &mut [u8], v: u64) {
    p[0] = (v >> 40) as u8;
    p[1] = (v >> 32) as u8;
    p[2] = (v >> 24) as u8;
    p[3] = (v >> 16) as u8;
    p[4] = (v >> 8) as u8;
    p[5] = v as u8;
}
#[inline]
pub const fn av_wl48(p: &mut [u8], v: u64) {
    p[0] = v as u8;
    p[1] = (v >> 8) as u8;
    p[2] = (v >> 16) as u8;
    p[3] = (v >> 24) as u8;
    p[4] = (v >> 32) as u8;
    p[5] = (v >> 40) as u8;
}
#[inline]
pub const fn av_wb64(p: &mut [u8], v: u64) {
    p[0] = (v >> 56) as u8;
    p[1] = (v >> 48) as u8;
    p[2] = (v >> 40) as u8;
    p[3] = (v >> 32) as u8;
    p[4] = (v >> 24) as u8;
    p[5] = (v >> 16) as u8;
    p[6] = (v >> 8) as u8;
    p[7] = v as u8;
}
#[inline]
pub const fn av_wl64(p: &mut [u8], v: u64) {
    p[0] = v as u8;
    p[1] = (v >> 8) as u8;
    p[2] = (v >> 16) as u8;
    p[3] = (v >> 24) as u8;
    p[4] = (v >> 32) as u8;
    p[5] = (v >> 40) as u8;
    p[6] = (v >> 48) as u8;
    p[7] = (v >> 56) as u8;
}

#[inline]
pub const fn av_wn16(p: &mut [u8], v: u16) {
    if cfg!(target_endian = "little") { av_wl16(p, v) } else { av_wb16(p, v) }
}
#[inline]
pub const fn av_wn32(p: &mut [u8], v: u32) {
    if cfg!(target_endian = "little") { av_wl32(p, v) } else { av_wb32(p, v) }
}
#[inline]
pub const fn av_wn64(p: &mut [u8], v: u64) {
    if cfg!(target_endian = "little") { av_wl64(p, v) } else { av_wb64(p, v) }
}

/// Safe bounded slice read: returns None when `p` is too short (the C code
/// would read OOB; Rust callers use checked variants at trust boundaries
/// and the unchecked slicing above only on guaranteed-length buffers).
#[inline]
pub fn rb64(p: &[u8]) -> Option<u64> {
    p.get(..8).map(av_rb64)
}
#[inline]
pub fn rl32(p: &[u8]) -> Option<u32> {
    p.get(..4).map(|s| {
        let mut a = [0u8; 4];
        a.copy_from_slice(s);
        av_rl32(&a)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        let mut b = [0u8; 8];
        av_wb64(&mut b, 0x0102_0304_0506_0708);
        assert_eq!(b, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(av_rb64(&b), 0x0102_0304_0506_0708);
        assert_eq!(av_rl64(&b), 0x0807_0605_0403_0201);
        av_wl32(&mut b[..4], 0xDEADBEEF);
        assert_eq!(&b[..4], &[0xEF, 0xBE, 0xAD, 0xDE]);
        assert_eq!(av_rl32(&b[..4]), 0xDEADBEEF);
        assert_eq!(av_rb32(&b[..4]), 0xEFBEADDE);
        av_wb24(&mut b[..3], 0xA1B2C3);
        assert_eq!(&b[..3], &[0xA1, 0xB2, 0xC3]);
        assert_eq!(av_rb24(&b[..3]), 0xA1B2C3);
        assert_eq!(av_rl24(&b[..3]), 0xC3B2A1);
        av_wl48(&mut b[..6], 0x0102_0304_0506);
        assert_eq!(av_rl48(&b[..6]), 0x0102_0304_0506);
        assert_eq!(rb64(&b[..4]), None);
        assert!(rl32(&b[..4]).is_some());
    }
}
