//! Hash functions and Base64 — literal ports of `libavutil/adler32.c`,
//! `libavutil/md5.c`, `libavutil/sha.c`, and `libavutil/base64.c`
//! (with `base64_internal.h`'s `ff_base64_encode_c`).
//!
//! Padding/length semantics are exactly upstream's: MD5 appends `0x80`,
//! then NUL bytes (the C `""` literal read as one byte) until the length
//! is 56 mod 64, then the bit length little-endian; SHA-1/224/256 do the
//! same but store the bit length big-endian. In both cases `final`
//! drives the padding through the ordinary `update` path, so the
//! context's byte count keeps advancing exactly as in C. The
//! `CONFIG_SMALL` transform loops from upstream are used; they are
//! bit-identical to the unrolled variants.

use crate::error::{averror, AvError, AVERROR_INVALIDDATA};

/// `AVAdler` — an Adler-32 checksum word (adler32.h).
pub type AvAdler = u32;

/// Largest prime smaller than 65536 (adler32.c `BASE`).
const ADLER_BASE: u64 = 65521;

/// `av_adler32_update(adler, buf, len)` — port of the generic
/// (non-`HAVE_FAST_64BIT`) path of adler32.c: consume four bytes at a
/// time while `s2 < 2^31`, then one byte, then reduce both halves
/// modulo `BASE`. Passing the result into a later call continues a
/// checksum as if the buffers were concatenated.
pub fn av_adler32_update(adler: AvAdler, mut buf: &[u8]) -> AvAdler {
    let mut s1 = (adler & 0xFFFF) as u64;
    let mut s2 = (adler >> 16) as u64;
    while !buf.is_empty() {
        while buf.len() > 4 && s2 < (1u64 << 31) {
            // DO4
            for _ in 0..4 {
                s1 += buf[0] as u64;
                s2 += s1;
                buf = &buf[1..];
            }
        }
        // DO1
        s1 += buf[0] as u64;
        s2 += s1;
        buf = &buf[1..];
        s1 %= ADLER_BASE;
        s2 %= ADLER_BASE;
    }
    ((s2 as u32) << 16) | s1 as u32
}

// ---------------------------------------------------------------- MD5

/// `AVMD5` context (md5.c). `abcd` is upstream's `ABCD[4]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AvMd5 {
    /// Total bytes fed so far (`ctx->len`).
    pub len: u64,
    /// Partial 64-byte block (`ctx->block`).
    pub block: [u8; 64],
    /// Chaining state in upstream's reversed order (`ctx->ABCD`).
    pub abcd: [u32; 4],
}

/// C-spelling alias for [`AvMd5`].
pub type AVMD5 = AvMd5;

/// `av_md5_size` — `sizeof(AVMD5)`.
pub const AV_MD5_SIZE: usize = core::mem::size_of::<AvMd5>();

static MD5_S: [[u32; 4]; 4] = [
    [7, 12, 17, 22],
    [5, 9, 14, 20],
    [4, 11, 16, 23],
    [6, 10, 15, 21],
];

static MD5_T: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

/// One `CORE(i, a, b, c, d)` step from md5.c (`X` = the 64-byte block,
/// `AV_RL32` = little-endian load).
fn md5_core(i: usize, x: &[u8], a: &mut u32, b: &mut u32, c: &mut u32, d: &mut u32) {
    let t = MD5_S[i >> 4][i & 3];
    let mut a_val = a.wrapping_add(MD5_T[i]);
    let (f, msg_idx) = if i < 32 {
        if i < 16 {
            (*d ^ (*b & (*c ^ *d)), i & 15)
        } else {
            ((*d & *b) | (!*d & *c), (1 + 5 * i) & 15)
        }
    } else if i < 48 {
        (*b ^ *c ^ *d, (5 + 3 * i) & 15)
    } else {
        (*c ^ (*b | !*d), (7 * i) & 15)
    };
    let msg = u32::from_le_bytes([
        x[4 * msg_idx],
        x[4 * msg_idx + 1],
        x[4 * msg_idx + 2],
        x[4 * msg_idx + 3],
    ]);
    a_val = a_val.wrapping_add(f).wrapping_add(msg);
    *a = b.wrapping_add(a_val.rotate_left(t));
}

/// `body(ABCD, src, nblocks)` — the `CONFIG_SMALL` loop of md5.c.
fn md5_body(abcd: &mut [u32; 4], src: &[u8], nblocks: usize) {
    for n in 0..nblocks {
        let x = &src[n * 64..n * 64 + 64];
        let (mut a, mut b, mut c, mut d) = (abcd[3], abcd[2], abcd[1], abcd[0]);
        for i in 0..64 {
            md5_core(i, x, &mut a, &mut b, &mut c, &mut d);
            let t = d;
            d = c;
            c = b;
            b = a;
            a = t;
        }
        abcd[0] = abcd[0].wrapping_add(d);
        abcd[1] = abcd[1].wrapping_add(c);
        abcd[2] = abcd[2].wrapping_add(b);
        abcd[3] = abcd[3].wrapping_add(a);
    }
}

impl AvMd5 {
    /// Zeroed context, as from `av_md5_alloc` (not yet initialized).
    pub const fn zeroed() -> Self {
        Self {
            len: 0,
            block: [0; 64],
            abcd: [0; 4],
        }
    }

    /// Initialized, ready-to-update context.
    pub fn new() -> Self {
        let mut ctx = Self::zeroed();
        av_md5_init(&mut ctx);
        ctx
    }

    pub fn update(&mut self, src: &[u8]) {
        av_md5_update(self, src);
    }

    pub fn finalize(&mut self, dst: &mut [u8]) {
        av_md5_final(self, dst);
    }

    /// One-shot MD5 of `data`.
    pub fn digest(data: &[u8]) -> [u8; 16] {
        let mut dst = [0u8; 16];
        av_md5_sum(&mut dst, data);
        dst
    }
}

impl Default for AvMd5 {
    fn default() -> Self {
        Self::new()
    }
}

/// `av_md5_alloc` — zeroed context (then `av_md5_init` it, as in C).
pub fn av_md5_alloc() -> Box<AvMd5> {
    Box::new(AvMd5::zeroed())
}

/// `av_md5_init(ctx)`.
pub fn av_md5_init(ctx: &mut AvMd5) {
    ctx.len = 0;
    ctx.abcd[0] = 0x10325476;
    ctx.abcd[1] = 0x98badcfe;
    ctx.abcd[2] = 0xefcdab89;
    ctx.abcd[3] = 0x67452301;
}

/// `av_md5_update(ctx, src, len)`.
pub fn av_md5_update(ctx: &mut AvMd5, src: &[u8]) {
    let mut src = src;
    let mut len = src.len();
    let j = (ctx.len & 63) as usize;
    ctx.len = ctx.len.wrapping_add(len as u64);
    if j != 0 {
        let cnt = len.min(64 - j);
        ctx.block[j..j + cnt].copy_from_slice(&src[..cnt]);
        src = &src[cnt..];
        len -= cnt;
        if j + cnt < 64 {
            return;
        }
        let block = ctx.block;
        md5_body(&mut ctx.abcd, &block, 1);
    }
    // Upstream sends unaligned input through ctx->block one block at a
    // time; the result is identical, so always take the direct path.
    let nblocks = len / 64;
    if nblocks != 0 {
        md5_body(&mut ctx.abcd, &src[..nblocks * 64], nblocks);
        src = &src[nblocks * 64..];
    }
    len &= 63;
    if len > 0 {
        ctx.block[..len].copy_from_slice(&src[..len]);
    }
}

/// `av_md5_final(ctx, dst)` — writes the 16-byte digest to `dst`.
pub fn av_md5_final(ctx: &mut AvMd5, dst: &mut [u8]) {
    let finalcount = (ctx.len << 3).to_le_bytes();
    av_md5_update(ctx, &[0x80]);
    while ctx.len & 63 != 56 {
        // C passes "" with length 1: a single NUL byte.
        av_md5_update(ctx, &[0u8]);
    }
    av_md5_update(ctx, &finalcount);
    for i in 0..4 {
        dst[4 * i..4 * i + 4].copy_from_slice(&ctx.abcd[3 - i].to_le_bytes());
    }
}

/// `av_md5_sum(dst, src, len)` — one-shot MD5.
pub fn av_md5_sum(dst: &mut [u8], src: &[u8]) {
    let mut ctx = AvMd5::new();
    av_md5_update(&mut ctx, src);
    av_md5_final(&mut ctx, dst);
}

/// Convenience one-shot MD5 returning the digest by value.
pub fn av_md5_digest(src: &[u8]) -> [u8; 16] {
    AvMd5::digest(src)
}

// ---------------------------------------------------------------- SHA

/// Which block transform an [`AvSha`] uses — the Rust stand-in for
/// upstream's `transform` function pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum AvShaTransform {
    #[default]
    Sha1,
    Sha256,
}

/// `AVSHA` context (sha.c).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AvSha {
    /// Digest length in 32-bit words (`ctx->digest_len`).
    pub digest_len: u8,
    /// Number of bytes fed so far (`ctx->count`).
    pub count: u64,
    /// Partial 64-byte block (`ctx->buffer`).
    pub buffer: [u8; 64],
    /// Chaining state (`ctx->state`); SHA-1 uses the first five words.
    pub state: [u32; 8],
    transform: AvShaTransform,
}

/// C-spelling alias for [`AvSha`].
pub type AVSHA = AvSha;

/// `av_sha_size` — `sizeof(AVSHA)`.
pub const AV_SHA_SIZE: usize = core::mem::size_of::<AvSha>();

#[inline]
const fn rol(value: u32, bits: u32) -> u32 {
    value.rotate_left(bits)
}

/// `sha1_transform` — the `CONFIG_SMALL` loop of sha.c.
fn sha1_transform(state: &mut [u32; 8], buffer: &[u8; 64]) {
    let mut block = [0u32; 80];
    let (mut a, mut b, mut c, mut d, mut e) = (state[0], state[1], state[2], state[3], state[4]);
    for i in 0..80 {
        let mut t = if i < 16 {
            u32::from_be_bytes([
                buffer[4 * i],
                buffer[4 * i + 1],
                buffer[4 * i + 2],
                buffer[4 * i + 3],
            ])
        } else {
            rol(
                block[i - 3] ^ block[i - 8] ^ block[i - 14] ^ block[i - 16],
                1,
            )
        };
        block[i] = t;
        t = t.wrapping_add(e).wrapping_add(rol(a, 5));
        if i < 40 {
            if i < 20 {
                t = t.wrapping_add(((b & (c ^ d)) ^ d).wrapping_add(0x5A82_7999));
            } else {
                t = t.wrapping_add((b ^ c ^ d).wrapping_add(0x6ED9_EBA1));
            }
        } else if i < 60 {
            t = t.wrapping_add((((b | c) & d) | (b & c)).wrapping_add(0x8F1B_BCDC));
        } else {
            t = t.wrapping_add((b ^ c ^ d).wrapping_add(0xCA62_C1D6));
        }
        e = d;
        d = c;
        c = rol(b, 30);
        b = a;
        a = t;
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
}

static K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[inline]
const fn ch256(x: u32, y: u32, z: u32) -> u32 {
    (x & (y ^ z)) ^ z
}

#[inline]
const fn maj256(a: u32, b: u32, c: u32) -> u32 {
    // Upstream Maj(z,y,x) invoked as Maj(a,b,c): (((c)|(b))&(a))|((c)&(b)).
    ((c | b) & a) | (c & b)
}

#[inline]
const fn sigma0_256(x: u32) -> u32 {
    rol(x, 25) ^ rol(x, 14) ^ (x >> 3)
}

#[inline]
const fn sigma1_256(x: u32) -> u32 {
    rol(x, 15) ^ rol(x, 13) ^ (x >> 10)
}

#[inline]
const fn big_sigma0_256(x: u32) -> u32 {
    rol(x, 30) ^ rol(x, 19) ^ rol(x, 10)
}

#[inline]
const fn big_sigma1_256(x: u32) -> u32 {
    rol(x, 26) ^ rol(x, 21) ^ rol(x, 7)
}

/// `sha256_transform` — the `CONFIG_SMALL` loop of sha.c.
fn sha256_transform(state: &mut [u32; 8], buffer: &[u8; 64]) {
    let mut block = [0u32; 64];
    let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (
        state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
    );
    for i in 0..64 {
        let mut t1 = if i < 16 {
            u32::from_be_bytes([
                buffer[4 * i],
                buffer[4 * i + 1],
                buffer[4 * i + 2],
                buffer[4 * i + 3],
            ])
        } else {
            block[i - 16]
                .wrapping_add(sigma0_256(block[i - 15]))
                .wrapping_add(sigma1_256(block[i - 2]))
                .wrapping_add(block[i - 7])
        };
        block[i] = t1;
        t1 = t1
            .wrapping_add(h)
            .wrapping_add(big_sigma1_256(e))
            .wrapping_add(ch256(e, f, g))
            .wrapping_add(K256[i]);
        let t2 = big_sigma0_256(a).wrapping_add(maj256(a, b, c));
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

impl AvSha {
    /// Zeroed context, as from `av_sha_alloc` (not yet initialized).
    pub const fn zeroed() -> Self {
        Self {
            digest_len: 0,
            count: 0,
            buffer: [0; 64],
            state: [0; 8],
            transform: AvShaTransform::Sha1,
        }
    }

    /// Initialized context for `bits` (160, 224, or 256).
    pub fn new(bits: i32) -> Result<Self, AvError> {
        let mut ctx = Self::zeroed();
        let ret = av_sha_init(&mut ctx, bits);
        if ret < 0 {
            Err(AvError::new(ret))
        } else {
            Ok(ctx)
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        av_sha_update(self, data);
    }

    pub fn finalize(&mut self, digest: &mut [u8]) {
        av_sha_final(self, digest);
    }

    fn transform(&mut self, buffer: &[u8; 64]) {
        match self.transform {
            AvShaTransform::Sha1 => sha1_transform(&mut self.state, buffer),
            AvShaTransform::Sha256 => sha256_transform(&mut self.state, buffer),
        }
    }
}

impl Default for AvSha {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// `av_sha_alloc` — zeroed context (then `av_sha_init` it, as in C).
pub fn av_sha_alloc() -> Box<AvSha> {
    Box::new(AvSha::zeroed())
}

/// `av_sha_init(ctx, bits)` — returns 0, or `AVERROR(EINVAL)` (-22) for
/// an unsupported digest size. As in C, `digest_len` is set from
/// `bits >> 5` before the size switch, so it is updated even on error.
pub fn av_sha_init(ctx: &mut AvSha, bits: i32) -> i32 {
    ctx.digest_len = (bits >> 5) as u8;
    match bits {
        160 => {
            // SHA-1
            ctx.state[0] = 0x67452301;
            ctx.state[1] = 0xEFCDAB89;
            ctx.state[2] = 0x98BADCFE;
            ctx.state[3] = 0x10325476;
            ctx.state[4] = 0xC3D2E1F0;
            ctx.transform = AvShaTransform::Sha1;
        }
        224 => {
            // SHA-224
            ctx.state[0] = 0xC1059ED8;
            ctx.state[1] = 0x367CD507;
            ctx.state[2] = 0x3070DD17;
            ctx.state[3] = 0xF70E5939;
            ctx.state[4] = 0xFFC00B31;
            ctx.state[5] = 0x68581511;
            ctx.state[6] = 0x64F98FA7;
            ctx.state[7] = 0xBEFA4FA4;
            ctx.transform = AvShaTransform::Sha256;
        }
        256 => {
            // SHA-256
            ctx.state[0] = 0x6A09E667;
            ctx.state[1] = 0xBB67AE85;
            ctx.state[2] = 0x3C6EF372;
            ctx.state[3] = 0xA54FF53A;
            ctx.state[4] = 0x510E527F;
            ctx.state[5] = 0x9B05688C;
            ctx.state[6] = 0x1F83D9AB;
            ctx.state[7] = 0x5BE0CD19;
            ctx.transform = AvShaTransform::Sha256;
        }
        _ => return averror(22),
    }
    ctx.count = 0;
    0
}

/// `av_sha_update(ctx, data, len)` — the non-`CONFIG_SMALL` path of sha.c.
pub fn av_sha_update(ctx: &mut AvSha, mut data: &[u8]) {
    let mut len = data.len();
    let mut j = (ctx.count & 63) as usize;
    ctx.count = ctx.count.wrapping_add(len as u64);
    if len >= 64 - j {
        let n = 64 - j;
        ctx.buffer[j..j + n].copy_from_slice(&data[..n]);
        let buffer = ctx.buffer;
        ctx.transform(&buffer);
        data = &data[n..];
        len -= n;
        let nfull = len & !63;
        for chunk in data[..nfull].chunks_exact(64) {
            let buffer: &[u8; 64] = chunk.try_into().expect("64-byte chunk");
            ctx.transform(buffer);
        }
        data = &data[nfull..];
        len %= 64;
        j = 0;
    }
    ctx.buffer[j..j + len].copy_from_slice(&data[..len]);
}

/// `av_sha_final(ctx, digest)` — writes `digest_len * 4` bytes.
pub fn av_sha_final(ctx: &mut AvSha, digest: &mut [u8]) {
    let finalcount = (ctx.count << 3).to_be_bytes();
    av_sha_update(ctx, &[0x80]);
    while ctx.count & 63 != 56 {
        // C passes "" with length 1: a single NUL byte.
        av_sha_update(ctx, &[0u8]);
    }
    av_sha_update(ctx, &finalcount); // causes a final transform
    for i in 0..ctx.digest_len as usize {
        digest[4 * i..4 * i + 4].copy_from_slice(&ctx.state[i].to_be_bytes());
    }
}

/// Convenience one-shot SHA-1 digest.
pub fn av_sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut ctx = AvSha::new(160).expect("160 is a valid SHA size");
    let mut dst = [0u8; 20];
    ctx.update(data);
    ctx.finalize(&mut dst);
    dst
}

/// Convenience one-shot SHA-256 digest.
pub fn av_sha256_digest(data: &[u8]) -> [u8; 32] {
    let mut ctx = AvSha::new(256).expect("256 is a valid SHA size");
    let mut dst = [0u8; 32];
    ctx.update(data);
    ctx.finalize(&mut dst);
    dst
}

// -------------------------------------------------------------- Base64

/// Output size needed to base64-encode `x` bytes including the NUL
/// terminator (`AV_BASE64_SIZE(x)` from base64.h).
pub const fn av_base64_size(x: usize) -> usize {
    ((x + 2) / 3) * 4 + 1
}

/// Size needed to decode a base64 string of length `x`
/// (`AV_BASE64_DECODE_SIZE(x)` from base64.h).
pub const fn av_base64_decode_size(x: usize) -> usize {
    (x * 3) / 4
}

const BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Upstream's `map2` decode table (base64.c), generated: `0xfe` for
/// `'='` and the terminating NUL, `0xff` for every other invalid byte,
/// otherwise the 6-bit value.
const fn gen_map2() -> [u8; 256] {
    let mut m = [0xffu8; 256];
    m[0] = 0xfe;
    m[b'+' as usize] = 0x3e;
    m[b'/' as usize] = 0x3f;
    m[b'=' as usize] = 0xfe;
    let mut i = 0usize;
    while i < 10 {
        m[b'0' as usize + i] = 0x34 + i as u8;
        i += 1;
    }
    i = 0;
    while i < 26 {
        m[b'A' as usize + i] = i as u8;
        m[b'a' as usize + i] = 26 + i as u8;
        i += 1;
    }
    m
}

const BASE64_MAP2: [u8; 256] = gen_map2();

/// `av_base64_encode(out, out_size, in, in_size)` — slice adaptation:
/// `out` carries both the buffer and its size. Returns `Some(n)` with
/// the encoded length excluding the NUL terminator (which is written,
/// as in C), or `None` (C: `NULL`) when `out` is smaller than
/// `AV_BASE64_SIZE(in_size)`.
pub fn av_base64_encode(out: &mut [u8], input: &[u8]) -> Option<usize> {
    if input.len() >= (u32::MAX as usize) / 4 || out.len() < av_base64_size(input.len()) {
        return None;
    }
    // ff_base64_encode_c (base64_internal.h).
    let mut dst = 0usize;
    let mut src = 0usize;
    let mut bytes_remaining = input.len();
    while bytes_remaining > 3 {
        let i_bits =
            u32::from_be_bytes([input[src], input[src + 1], input[src + 2], input[src + 3]]);
        src += 3;
        bytes_remaining -= 3;
        out[dst] = BASE64_ALPHABET[(i_bits >> 26) as usize];
        dst += 1;
        out[dst] = BASE64_ALPHABET[((i_bits >> 20) & 0x3F) as usize];
        dst += 1;
        out[dst] = BASE64_ALPHABET[((i_bits >> 14) & 0x3F) as usize];
        dst += 1;
        out[dst] = BASE64_ALPHABET[((i_bits >> 8) & 0x3F) as usize];
        dst += 1;
    }
    let mut i_bits: u32 = 0;
    let mut i_shift: i32 = 0;
    while bytes_remaining > 0 {
        i_bits = (i_bits << 8) + input[src] as u32;
        src += 1;
        bytes_remaining -= 1;
        i_shift += 8;
    }
    while i_shift > 0 {
        out[dst] = BASE64_ALPHABET[(((i_bits << 6) >> i_shift) & 0x3F) as usize];
        dst += 1;
        i_shift -= 6;
    }
    while dst & 3 != 0 {
        out[dst] = b'=';
        dst += 1;
    }
    out[dst] = 0;
    Some(dst)
}

/// Encode `input` into a fresh buffer (encoded bytes, no NUL).
pub fn av_base64_encode_to_vec(input: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; av_base64_size(input.len())];
    let n = av_base64_encode(&mut out, input).unwrap_or(0);
    out.truncate(n);
    out
}

/// One `BASE64_DEC_STEP(i)`: reads past the end of `input` as the NUL
/// terminator C relies on. `Err(())` is the C `goto out<i>` case
/// (the byte's map2 entry has the 0x80 bit set).
fn base64_dec_step(
    input: &[u8],
    pos: usize,
    step: u32,
    v: &mut u32,
    bits: &mut u32,
) -> Result<(), ()> {
    let b = if pos < input.len() { input[pos] } else { 0 };
    *bits = BASE64_MAP2[b as usize] as u32;
    if *bits & 0x80 != 0 {
        return Err(());
    }
    if step == 0 {
        *v = *bits;
    } else {
        *v = (*v << 6) + *bits;
    }
    Ok(())
}

/// `av_base64_decode(out, in, out_size)` — slice adaptation: `out`
/// carries the buffer and its size; `input` need not be NUL-terminated
/// (past-the-end reads as NUL, exactly like the C string terminator).
/// Returns the number of bytes written (truncated at `out.len()`), or
/// `AVERROR_INVALIDDATA` if an invalid byte (`map2 == 0xff`) stopped
/// decoding — note bytes up to the stop point are still written, as
/// in C. An empty `out` reproduces C's `NULL`-out validity check.
#[allow(unused_assignments)] // loop only exits via `break 'decode` after assigning `stop`
#[allow(clippy::never_loop)] // mirrors C goto state machine: single pass with labeled breaks
pub fn av_base64_decode(out: &mut [u8], input: &[u8]) -> i32 {
    let mut dst = 0usize;
    let mut inp = 0usize;
    let mut bits: u32 = 0xff;
    let mut v: u32 = 0;
    let mut stop: Option<u32> = None;

    'decode: loop {
        while out.len() - dst > 3 {
            if base64_dec_step(input, inp, 0, &mut v, &mut bits).is_err() {
                stop = Some(0);
                break 'decode;
            }
            if base64_dec_step(input, inp + 1, 1, &mut v, &mut bits).is_err() {
                stop = Some(1);
                break 'decode;
            }
            if base64_dec_step(input, inp + 2, 2, &mut v, &mut bits).is_err() {
                stop = Some(2);
                break 'decode;
            }
            if base64_dec_step(input, inp + 3, 3, &mut v, &mut bits).is_err() {
                stop = Some(3);
                break 'decode;
            }
            // AV_WN32(dst, av_be2ne32(v << 8)): three decoded bytes
            // plus a trailing zero byte the next group overwrites.
            out[dst] = (v >> 16) as u8;
            out[dst + 1] = (v >> 8) as u8;
            out[dst + 2] = v as u8;
            out[dst + 3] = 0;
            dst += 3;
            inp += 4;
        }
        if out.len() - dst > 0 {
            if base64_dec_step(input, inp, 0, &mut v, &mut bits).is_err() {
                stop = Some(0);
                break 'decode;
            }
            if base64_dec_step(input, inp + 1, 1, &mut v, &mut bits).is_err() {
                stop = Some(1);
                break 'decode;
            }
            if base64_dec_step(input, inp + 2, 2, &mut v, &mut bits).is_err() {
                stop = Some(2);
                break 'decode;
            }
            if base64_dec_step(input, inp + 3, 3, &mut v, &mut bits).is_err() {
                stop = Some(3);
                break 'decode;
            }
            out[dst] = (v >> 16) as u8;
            dst += 1;
            if out.len() - dst > 0 {
                out[dst] = (v >> 8) as u8;
                dst += 1;
            }
            if out.len() - dst > 0 {
                out[dst] = v as u8;
                dst += 1;
            }
            inp += 4;
        }
        // validity_check: scan the rest without writing.
        loop {
            if base64_dec_step(input, inp, 0, &mut v, &mut bits).is_err() {
                stop = Some(0);
                break 'decode;
            }
            inp += 1;
            if base64_dec_step(input, inp, 0, &mut v, &mut bits).is_err() {
                stop = Some(0);
                break 'decode;
            }
            inp += 1;
            if base64_dec_step(input, inp, 0, &mut v, &mut bits).is_err() {
                stop = Some(0);
                break 'decode;
            }
            inp += 1;
            if base64_dec_step(input, inp, 0, &mut v, &mut bits).is_err() {
                stop = Some(0);
                break 'decode;
            }
            inp += 1;
        }
    }

    // out3 -> out2 fallthrough, then out1/out0 (no bytes).
    match stop {
        Some(3) => {
            if out.len() - dst > 0 {
                out[dst] = (v >> 10) as u8;
                dst += 1;
            }
            v <<= 2;
            if out.len() - dst > 0 {
                out[dst] = (v >> 4) as u8;
                dst += 1;
            }
        }
        Some(2) => {
            if out.len() - dst > 0 {
                out[dst] = (v >> 4) as u8;
                dst += 1;
            }
        }
        _ => {}
    }
    if bits & 1 != 0 {
        AVERROR_INVALIDDATA
    } else {
        dst as i32
    }
}

/// Decode `input` into a fresh buffer; `Err` carries the exact
/// `AVERROR_INVALIDDATA` code (payload discarded, as the C API's
/// negative return discards the count).
pub fn av_base64_decode_to_vec(input: &[u8]) -> Result<Vec<u8>, AvError> {
    let mut out = vec![0u8; av_base64_decode_size(input.len())];
    let n = av_base64_decode(&mut out, input);
    if n < 0 {
        return Err(AvError::new(n));
    }
    out.truncate(n as usize);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    fn md5_hex(data: &[u8]) -> String {
        hex(&AvMd5::digest(data))
    }

    fn sha_hex(bits: i32, data: &[u8]) -> String {
        let mut ctx = AvSha::new(bits).unwrap();
        let mut dst = vec![0u8; (bits / 8) as usize];
        ctx.update(data);
        ctx.finalize(&mut dst);
        hex(&dst)
    }

    /// 56-byte RFC 1321 / FIPS example: length ≡ 56 (mod 64) forces
    /// the padding into a second block — the padding edge case.
    const MSG56: &[u8] = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";

    fn sample_data() -> Vec<u8> {
        (0..1000u32).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect()
    }

    #[test]
    fn md5_known_answers() {
        assert_eq!(md5_hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(md5_hex(b"a"), "0cc175b9c0f1b6a831c399e269772661");
        assert_eq!(md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(
            md5_hex(b"message digest"),
            "f96b697d7cb7938d525a2f31aaf161d0"
        );
        assert_eq!(
            md5_hex(b"abcdefghijklmnopqrstuvwxyz"),
            "c3fcd3d76192e4007dfb496cca67e13b"
        );
        assert_eq!(
            md5_hex(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"),
            "d174ab98d277d9f5a5611c2c9f419d9f"
        );
        // 80 bytes: crosses a block boundary.
        let eighty: Vec<u8> = b"1234567890".repeat(8);
        assert_eq!(md5_hex(&eighty), "57edf4a22be3c955ac49da2e2107b67a");
        assert_eq!(md5_hex(MSG56), "8215ef0796a20bcaaae116d3876c664a");
    }

    #[test]
    fn md5_sum_and_alloc_api() {
        let mut dst = [0u8; 16];
        av_md5_sum(&mut dst, b"abc");
        assert_eq!(hex(&dst), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(av_md5_digest(b"abc"), dst);
        let mut ctx = av_md5_alloc();
        assert_eq!(ctx.len, 0); // mallocz: zeroed, uninitialized state
        av_md5_init(&mut ctx);
        av_md5_update(&mut ctx, b"abc");
        let mut out = [0u8; 16];
        av_md5_final(&mut ctx, &mut out);
        assert_eq!(out, dst);
    }

    #[test]
    fn sha_known_answers() {
        assert_eq!(
            sha_hex(160, b""),
            "da39a3ee5e6b4b0d3255bfef95601890afd80709"
        );
        assert_eq!(
            sha_hex(160, b"abc"),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            sha_hex(160, MSG56),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
        assert_eq!(
            sha_hex(224, b"abc"),
            "23097d223405d8228642a477bda255b32aadbce4bda0b3f7e36c9da7"
        );
        assert_eq!(
            sha_hex(256, b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha_hex(256, b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha_hex(256, MSG56),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            hex(&av_sha1_digest(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            hex(&av_sha256_digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn sha_init_rejects_bad_sizes() {
        let mut ctx = AvSha::zeroed();
        assert_eq!(av_sha_init(&mut ctx, 256), 0);
        assert_eq!(ctx.digest_len, 8);
        assert_eq!(av_sha_init(&mut ctx, 512), -22); // AVERROR(EINVAL)
                                                     // digest_len is still bits>>5, as in C (set before the switch).
        assert_eq!(ctx.digest_len, 16);
        assert!(AvSha::new(42).is_err());
        assert_eq!(AvSha::new(160).unwrap().digest_len, 5);
        assert_eq!(AvSha::new(224).unwrap().digest_len, 7);
    }

    #[test]
    fn adler32_known_answers() {
        assert_eq!(av_adler32_update(1, b"Wikipedia"), 0x11E6_0398);
        assert_eq!(av_adler32_update(1, b""), 1);
        assert_eq!(av_adler32_update(0, b""), 0);
        assert_eq!(av_adler32_update(1, b"a"), 0x0062_0062);
        assert_eq!(av_adler32_update(1, b"abc"), 0x024D_0127);
    }

    #[test]
    fn split_update_invariance() {
        let data = sample_data();
        // MD5: byte-by-byte and 7-byte chunks vs whole.
        let whole = AvMd5::digest(&data);
        let mut ctx = AvMd5::new();
        for &b in &data {
            ctx.update(&[b]);
        }
        let mut d1 = [0u8; 16];
        ctx.finalize(&mut d1);
        assert_eq!(whole, d1);
        let mut ctx = AvMd5::new();
        for chunk in data.chunks(7) {
            ctx.update(chunk);
        }
        let mut d2 = [0u8; 16];
        ctx.finalize(&mut d2);
        assert_eq!(whole, d2);

        // SHA-1 and SHA-256.
        for bits in [160, 256] {
            let whole = sha_hex(bits, &data);
            let mut ctx = AvSha::new(bits).unwrap();
            for &b in &data {
                ctx.update(&[b]);
            }
            let mut dst = vec![0u8; (bits / 8) as usize];
            ctx.finalize(&mut dst);
            assert_eq!(whole, hex(&dst), "bits={bits} byte-by-byte");
            let mut ctx = AvSha::new(bits).unwrap();
            for chunk in data.chunks(13) {
                ctx.update(chunk);
            }
            let mut dst = vec![0u8; (bits / 8) as usize];
            ctx.finalize(&mut dst);
            assert_eq!(whole, hex(&dst), "bits={bits} chunked");
        }

        // Adler-32.
        let whole = av_adler32_update(1, &data);
        let mut acc = 1u32;
        for &b in &data {
            acc = av_adler32_update(acc, &[b]);
        }
        assert_eq!(whole, acc);
        let mut acc = 1u32;
        for chunk in data.chunks(7) {
            acc = av_adler32_update(acc, chunk);
        }
        assert_eq!(whole, acc);
    }

    #[test]
    fn base64_encode_known_answers() {
        let cases: &[(&[u8], &str)] = &[
            (b"", ""),
            (b"f", "Zg=="),
            (b"fo", "Zm8="),
            (b"foo", "Zm9v"),
            (b"foob", "Zm9vYg=="),
            (b"fooba", "Zm9vYmE="),
            (b"foobar", "Zm9vYmFy"),
        ];
        for &(input, expected) in cases {
            assert_eq!(
                av_base64_encode_to_vec(input),
                expected.as_bytes(),
                "{input:?}"
            );
            // C API: NUL-terminated into a AV_BASE64_SIZE buffer.
            let mut out = vec![0xAAu8; av_base64_size(input.len())];
            assert_eq!(av_base64_encode(&mut out, input), Some(expected.len()));
            assert_eq!(&out[..expected.len()], expected.as_bytes());
            assert_eq!(out[expected.len()], 0);
        }
        // Too-small output -> None (C: NULL).
        let mut tiny = [0u8; 4];
        assert_eq!(av_base64_encode(&mut tiny, b"foobar"), None);
        assert_eq!(av_base64_size(0), 1);
        assert_eq!(av_base64_size(3), 5);
        assert_eq!(av_base64_decode_size(4), 3);
    }

    #[test]
    fn base64_decode_known_answers() {
        let cases: &[(&[u8], &[u8])] = &[
            (b"", b""),
            (b"Zg==", b"f"),
            (b"Zm8=", b"fo"),
            (b"Zm9v", b"foo"),
            (b"Zm9vYg==", b"foob"),
            (b"Zm9vYmE=", b"fooba"),
            (b"Zm9vYmFy", b"foobar"),
            (b"Zg", b"f"), // unterminated padding still decodes
            (b"Zm8", b"fo"),
            (b"Z", b""),          // single char: no full byte
            (b"Zm9vYg", b"foob"), // partial final group, as in C's out2
        ];
        for &(input, expected) in cases {
            let mut out = vec![0u8; av_base64_decode_size(input.len()) + 3];
            let n = av_base64_decode(&mut out, input);
            assert_eq!(n, expected.len() as i32, "{input:?}");
            assert_eq!(&out[..n as usize], expected, "{input:?}");
            assert_eq!(
                av_base64_decode_to_vec(input).unwrap(),
                expected,
                "{input:?}"
            );
        }
    }

    #[test]
    fn base64_decode_invalid_and_truncated() {
        // 0xff map2 entry -> AVERROR_INVALIDDATA.
        let mut out = [0u8; 16];
        assert_eq!(av_base64_decode(&mut out, b"Zg$="), AVERROR_INVALIDDATA);
        assert_eq!(av_base64_decode(&mut out, b"####"), AVERROR_INVALIDDATA);
        assert_eq!(av_base64_decode(&mut out, b"Zm9v####"), AVERROR_INVALIDDATA);
        assert!(av_base64_decode_to_vec(b"Zg$=").is_err());
        // Bytes decoded before the invalid byte are still written.
        assert_eq!(&out[..3], b"foo");
        // Empty out buffer = C's NULL-out validity check.
        let mut none: [u8; 0] = [];
        assert_eq!(av_base64_decode(&mut none, b"Zm9v"), 0);
        assert_eq!(av_base64_decode(&mut none, b"Zm9$"), AVERROR_INVALIDDATA);
        // Output truncated at buffer size; validity still enforced.
        let mut small = [0u8; 2];
        assert_eq!(av_base64_decode(&mut small, b"Zm9vYmFy"), 2);
        assert_eq!(&small, b"fo");
        assert_eq!(
            av_base64_decode(&mut small, b"Zm9v####"),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn base64_roundtrip_all_bytes() {
        let data: Vec<u8> = (0u32..256).map(|i| i as u8).collect();
        let encoded = av_base64_encode_to_vec(&data);
        assert_eq!(encoded.len() % 4, 0);
        assert_eq!(av_base64_decode_to_vec(&encoded).unwrap(), data);
    }

    #[test]
    fn map2_matches_upstream_table() {
        assert_eq!(BASE64_MAP2[0], 0xfe); // NUL terminator
        assert_eq!(BASE64_MAP2[b'=' as usize], 0xfe);
        assert_eq!(BASE64_MAP2[b'+' as usize], 0x3e);
        assert_eq!(BASE64_MAP2[b'/' as usize], 0x3f);
        assert_eq!(BASE64_MAP2[b'0' as usize], 0x34);
        assert_eq!(BASE64_MAP2[b'9' as usize], 0x3d);
        assert_eq!(BASE64_MAP2[b'A' as usize], 0x00);
        assert_eq!(BASE64_MAP2[b'Z' as usize], 0x19);
        assert_eq!(BASE64_MAP2[b'a' as usize], 0x1a);
        assert_eq!(BASE64_MAP2[b'z' as usize], 0x33);
        assert_eq!(BASE64_MAP2[b'$' as usize], 0xff);
        assert_eq!(BASE64_MAP2[b' ' as usize], 0xff);
    }
}
