//! Generic hashing API — literal port of `libavutil/hash.c` (release/9.1).
//!
//! `AVHashContext` dispatches by name to the individual libavutil hashes
//! (MD5, Murmur3, RIPEMD-128/160/256/320, SHA-1/224/256, SHA-512/224,
//! SHA-512/256, SHA-384, SHA-512, CRC32 and Adler-32). The C API's
//! `AVHashContext **` out-parameters become Rust return values, and the
//! `(dst, size)` pairs become slices; the byte-level behaviour (including
//! `snprintf` truncation in `av_hash_final_hex`) is unchanged.

use crate::crc::{av_crc, av_crc_get_table, AvCrcId};
use crate::error::AvError;
use crate::hashes::{
    av_adler32_update, av_base64_encode, av_base64_size, av_md5_final, av_md5_init, av_md5_update,
    av_murmur3_final, av_murmur3_init, av_murmur3_update, av_ripemd_final, av_ripemd_init,
    av_ripemd_update, av_sha512_final, av_sha512_init, av_sha512_update, av_sha_final, av_sha_init,
    av_sha_update, AvMd5, AvMurMur3, AvRipemd, AvSha, AvSha512,
};
use crate::opt::av_strcasecmp;

/// `AV_HASH_MAX_SIZE` (hash.h).
pub const AV_HASH_MAX_SIZE: usize = 64;

/// `enum hashtype` (hash.c), in `HASHES()` order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AvHashType {
    Md5,
    Murmur3,
    Ripemd128,
    Ripemd160,
    Ripemd256,
    Ripemd320,
    Sha160,
    Sha224,
    Sha256,
    Sha512_224,
    Sha512_256,
    Sha384,
    Sha512,
    Crc32,
    Adler32,
}

/// `NUM_HASHES`.
pub const AV_NUM_HASHES: usize = 15;

/// `hashdesc[]`: `(type, name, size)` in registry order.
static HASH_DESC: [(AvHashType, &str, i32); AV_NUM_HASHES] = [
    (AvHashType::Md5, "MD5", 16),
    (AvHashType::Murmur3, "murmur3", 16),
    (AvHashType::Ripemd128, "RIPEMD128", 16),
    (AvHashType::Ripemd160, "RIPEMD160", 20),
    (AvHashType::Ripemd256, "RIPEMD256", 32),
    (AvHashType::Ripemd320, "RIPEMD320", 40),
    (AvHashType::Sha160, "SHA160", 20),
    (AvHashType::Sha224, "SHA224", 28),
    (AvHashType::Sha256, "SHA256", 32),
    (AvHashType::Sha512_224, "SHA512/224", 28),
    (AvHashType::Sha512_256, "SHA512/256", 32),
    (AvHashType::Sha384, "SHA384", 48),
    (AvHashType::Sha512, "SHA512", 64),
    (AvHashType::Crc32, "CRC32", 4),
    (AvHashType::Adler32, "adler32", 4),
];

/// The `void *ctx` of `AVHashContext`: one boxed context per hash family,
/// or `None` for the hashes that only keep `crc` (CRC32 / Adler-32).
#[derive(Debug)]
enum HashState {
    Md5(AvMd5),
    Murmur3(AvMurMur3),
    Ripemd(AvRipemd),
    Sha(AvSha),
    Sha512(AvSha512),
    None,
}

/// `AVHashContext` (hash.c).
#[derive(Debug)]
pub struct AvHashContext {
    state: HashState,
    type_: AvHashType,
    crctab: Option<&'static [u32; 1024]>,
    crc: u32,
}

/// `av_hash_names(i)` — name of hash `i`, or `None` (C: NULL) when out of
/// range.
pub fn av_hash_names(i: i32) -> Option<&'static str> {
    if i < 0 || i as usize >= AV_NUM_HASHES {
        return None;
    }
    Some(HASH_DESC[i as usize].1)
}

/// `av_hash_get_name(ctx)`.
pub fn av_hash_get_name(ctx: &AvHashContext) -> &'static str {
    HASH_DESC[ctx.type_ as usize].1
}

/// `av_hash_get_size(ctx)`.
pub fn av_hash_get_size(ctx: &AvHashContext) -> i32 {
    HASH_DESC[ctx.type_ as usize].2
}

/// `av_hash_alloc(&ctx, name)` — the `AVHashContext **` out-parameter is
/// the return value. Fails with `AVERROR(EINVAL)` (-22) for an unknown
/// name (C's ENOMEM path cannot happen in Rust).
pub fn av_hash_alloc(name: &str) -> Result<Box<AvHashContext>, AvError> {
    let mut found: Option<usize> = None;
    for (i, (_, n, _)) in HASH_DESC.iter().enumerate() {
        if av_strcasecmp(name, n) == 0 {
            found = Some(i);
            break;
        }
    }
    let Some(i) = found else {
        return Err(AvError::from_errno(22));
    };
    let type_ = HASH_DESC[i].0;
    let mut crctab = None;
    let state = match type_ {
        AvHashType::Md5 => HashState::Md5(AvMd5::zeroed()),
        AvHashType::Murmur3 => HashState::Murmur3(AvMurMur3::zeroed()),
        AvHashType::Ripemd128
        | AvHashType::Ripemd160
        | AvHashType::Ripemd256
        | AvHashType::Ripemd320 => HashState::Ripemd(AvRipemd::zeroed()),
        AvHashType::Sha160 | AvHashType::Sha224 | AvHashType::Sha256 => {
            HashState::Sha(AvSha::zeroed())
        }
        AvHashType::Sha512_224
        | AvHashType::Sha512_256
        | AvHashType::Sha384
        | AvHashType::Sha512 => HashState::Sha512(AvSha512::zeroed()),
        AvHashType::Crc32 => {
            crctab = av_crc_get_table(AvCrcId::Crc32IeeeLe);
            HashState::None
        }
        AvHashType::Adler32 => HashState::None,
    };
    Ok(Box::new(AvHashContext {
        state,
        type_,
        crctab,
        crc: 0,
    }))
}

fn ripemd_bits(t: AvHashType) -> i32 {
    match t {
        AvHashType::Ripemd128 => 128,
        AvHashType::Ripemd160 => 160,
        AvHashType::Ripemd256 => 256,
        AvHashType::Ripemd320 => 320,
        _ => 0,
    }
}

fn sha_bits(t: AvHashType) -> i32 {
    match t {
        AvHashType::Sha160 => 160,
        AvHashType::Sha224 => 224,
        AvHashType::Sha256 => 256,
        _ => 0,
    }
}

fn sha512_bits(t: AvHashType) -> i32 {
    match t {
        AvHashType::Sha512_224 => 224,
        AvHashType::Sha512_256 => 256,
        AvHashType::Sha384 => 384,
        AvHashType::Sha512 => 512,
        _ => 0,
    }
}

/// `av_hash_init(ctx)`.
pub fn av_hash_init(ctx: &mut AvHashContext) {
    match &mut ctx.state {
        HashState::Md5(c) => av_md5_init(c),
        HashState::Murmur3(c) => av_murmur3_init(c),
        HashState::Ripemd(c) => {
            let _ = av_ripemd_init(c, ripemd_bits(ctx.type_));
        }
        HashState::Sha(c) => {
            let _ = av_sha_init(c, sha_bits(ctx.type_));
        }
        HashState::Sha512(c) => {
            let _ = av_sha512_init(c, sha512_bits(ctx.type_));
        }
        HashState::None => match ctx.type_ {
            AvHashType::Crc32 => ctx.crc = u32::MAX,
            AvHashType::Adler32 => ctx.crc = 1,
            _ => {}
        },
    }
}

/// `av_hash_update(ctx, src, len)`.
pub fn av_hash_update(ctx: &mut AvHashContext, src: &[u8]) {
    match &mut ctx.state {
        HashState::Md5(c) => av_md5_update(c, src),
        HashState::Murmur3(c) => av_murmur3_update(c, src),
        HashState::Ripemd(c) => av_ripemd_update(c, src),
        HashState::Sha(c) => av_sha_update(c, src),
        HashState::Sha512(c) => av_sha512_update(c, src),
        HashState::None => match ctx.type_ {
            AvHashType::Crc32 => {
                if let Some(tab) = ctx.crctab {
                    ctx.crc = av_crc(tab, ctx.crc, src);
                }
            }
            AvHashType::Adler32 => ctx.crc = av_adler32_update(ctx.crc, src),
            _ => {}
        },
    }
}

/// `av_hash_final(ctx, dst)`.
pub fn av_hash_final(ctx: &mut AvHashContext, dst: &mut [u8]) {
    match &mut ctx.state {
        HashState::Md5(c) => av_md5_final(c, dst),
        HashState::Murmur3(c) => av_murmur3_final(c, dst),
        HashState::Ripemd(c) => av_ripemd_final(c, dst),
        HashState::Sha(c) => av_sha_final(c, dst),
        HashState::Sha512(c) => av_sha512_final(c, dst),
        HashState::None => match ctx.type_ {
            AvHashType::Crc32 => {
                // AV_WB32(dst, ctx->crc ^ UINT32_MAX)
                dst[..4].copy_from_slice(&(ctx.crc ^ u32::MAX).to_be_bytes());
            }
            AvHashType::Adler32 => {
                // AV_WB32(dst, ctx->crc)
                dst[..4].copy_from_slice(&ctx.crc.to_be_bytes());
            }
            _ => {}
        },
    }
}

/// `av_hash_final_bin(ctx, dst, size)` — truncates at the hash size,
/// zero-pads past it.
pub fn av_hash_final_bin(ctx: &mut AvHashContext, dst: &mut [u8], size: usize) {
    let mut buf = [0u8; AV_HASH_MAX_SIZE];
    let rsize = av_hash_get_size(ctx) as usize;

    av_hash_final(ctx, &mut buf);
    let n = size.min(rsize);
    dst[..n].copy_from_slice(&buf[..n]);
    if size > rsize {
        dst[rsize..size].fill(0);
    }
}

/// `av_hash_final_hex(ctx, dst, size)` — the C loop calls
/// `snprintf(dst + i*2, size - i*2, "%02x", buf[i])`, so a short buffer
/// truncates mid-string exactly like `snprintf` (always NUL-terminated
/// when `size > 0`).
pub fn av_hash_final_hex(ctx: &mut AvHashContext, dst: &mut [u8], size: usize) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; AV_HASH_MAX_SIZE];
    let rsize = av_hash_get_size(ctx) as usize;

    av_hash_final(ctx, &mut buf);
    let limit = rsize.min(size - size / 2);
    for i in 0..limit {
        let cap = size - i * 2;
        if cap == 0 {
            continue;
        }
        let hex = [HEX[(buf[i] >> 4) as usize], HEX[(buf[i] & 0x0F) as usize]];
        let n = 2.min(cap - 1);
        dst[i * 2..i * 2 + n].copy_from_slice(&hex[..n]);
        dst[i * 2 + n] = 0;
    }
}

/// `av_hash_final_b64(ctx, dst, size)`.
pub fn av_hash_final_b64(ctx: &mut AvHashContext, dst: &mut [u8], size: usize) {
    let mut buf = [0u8; AV_HASH_MAX_SIZE];
    let mut b64 = [0u8; av_base64_size(AV_HASH_MAX_SIZE)];
    let rsize = av_hash_get_size(ctx) as usize;

    av_hash_final(ctx, &mut buf);
    let _ = av_base64_encode(&mut b64, &buf[..rsize]);
    let osize = av_base64_size(rsize);
    let n = osize.min(size);
    dst[..n].copy_from_slice(&b64[..n]);
    if size < osize && size > 0 {
        dst[size - 1] = 0;
    }
}

/// `av_hash_freep(&ctx)`.
pub fn av_hash_freep(ctx: &mut Option<Box<AvHashContext>>) {
    *ctx = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest_hex(name: &str, data: &[u8]) -> String {
        let mut ctx = av_hash_alloc(name).unwrap();
        av_hash_init(&mut ctx);
        av_hash_update(&mut ctx, data);
        let mut dst = [0u8; AV_HASH_MAX_SIZE];
        av_hash_final(&mut ctx, &mut dst);
        let size = av_hash_get_size(&ctx) as usize;
        dst[..size].iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn names_and_sizes_registry() {
        let expected = [
            ("MD5", 16),
            ("murmur3", 16),
            ("RIPEMD128", 16),
            ("RIPEMD160", 20),
            ("RIPEMD256", 32),
            ("RIPEMD320", 40),
            ("SHA160", 20),
            ("SHA224", 28),
            ("SHA256", 32),
            ("SHA512/224", 28),
            ("SHA512/256", 32),
            ("SHA384", 48),
            ("SHA512", 64),
            ("CRC32", 4),
            ("adler32", 4),
        ];
        for (i, (name, size)) in expected.iter().enumerate() {
            assert_eq!(av_hash_names(i as i32), Some(*name));
            let ctx = av_hash_alloc(name).unwrap();
            assert_eq!(av_hash_get_name(&ctx), *name);
            assert_eq!(av_hash_get_size(&ctx), *size);
        }
        assert_eq!(av_hash_names(-1), None);
        assert_eq!(av_hash_names(expected.len() as i32), None);
        // names are matched case-insensitively
        assert!(av_hash_alloc("sha512").is_ok());
        assert!(av_hash_alloc("ripemd160").is_ok());
        assert_eq!(av_hash_alloc("nope").unwrap_err().code(), -22);
    }

    #[test]
    fn known_answers() {
        assert_eq!(digest_hex("MD5", b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(digest_hex("MD5", b"abc"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(
            digest_hex("SHA160", b"abc"),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            digest_hex("SHA256", b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            digest_hex("SHA512", b"abc"),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
             2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );
        assert_eq!(
            digest_hex("RIPEMD160", b"abc"),
            "8eb208f7e05d987a9b044a8e98c6b087f15a0bfc"
        );
        // CRC32: init 0xFFFFFFFF, final xor 0xFFFFFFFF -> the standard check value.
        assert_eq!(digest_hex("CRC32", b"123456789"), "cbf43926");
        assert_eq!(digest_hex("adler32", b"Wikipedia"), "11e60398");
    }

    #[test]
    fn final_hex_truncates_like_snprintf() {
        let md5_abc = "900150983cd24fb0d6963f7d28e17f72";
        for size in 1..=17usize {
            let mut ctx = av_hash_alloc("MD5").unwrap();
            av_hash_init(&mut ctx);
            av_hash_update(&mut ctx, b"abc");
            let mut dst = [0xAAu8; 64];
            av_hash_final_hex(&mut ctx, &mut dst, size);
            // snprintf semantics: dst holds at most size-1 hex chars, NUL-terminated.
            let text = std::str::from_utf8(&dst[..size]).unwrap();
            let text = text.trim_end_matches('\0');
            assert!(md5_abc.starts_with(text), "size={size} got {text:?}");
            assert_eq!(dst[size - 1], 0, "size={size}");
        }
    }

    #[test]
    fn final_bin_and_b64_sizes() {
        let mut ctx = av_hash_alloc("MD5").unwrap();
        av_hash_init(&mut ctx);
        av_hash_update(&mut ctx, b"abc");
        let mut dst = [0xAAu8; 32];
        av_hash_final_bin(&mut ctx, &mut dst, 24);
        assert_eq!(&dst[..16], &AvMd5::digest(b"abc"));
        assert!(dst[16..24].iter().all(|&b| b == 0));
        assert!(dst[24..].iter().all(|&b| b == 0xAA));

        let mut ctx = av_hash_alloc("MD5").unwrap();
        av_hash_init(&mut ctx);
        av_hash_update(&mut ctx, b"abc");
        let mut dst = [0xAAu8; 64];
        av_hash_final_b64(&mut ctx, &mut dst, 64);
        assert_eq!(&dst[..25], b"kAFQmDzST7DWlj99KOF/cg==\0");

        let mut ctx = av_hash_alloc("MD5").unwrap();
        av_hash_init(&mut ctx);
        av_hash_update(&mut ctx, b"abc");
        let mut dst = [0xAAu8; 64];
        av_hash_final_b64(&mut ctx, &mut dst, 10);
        assert_eq!(&dst[..10], b"kAFQmDzST\0");
    }

    #[test]
    fn freep_clears_context() {
        let mut ctx = Some(av_hash_alloc("SHA256").unwrap());
        assert!(ctx.is_some());
        av_hash_freep(&mut ctx);
        assert!(ctx.is_none());
    }
}
