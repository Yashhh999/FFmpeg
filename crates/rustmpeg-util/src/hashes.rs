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

// ------------------------------------------------------------- SHA-512

/// `AVSHA512` context (sha512.h / sha512.c).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AvSha512 {
    /// Digest length in 64-bit words (`ctx->digest_len`).
    pub digest_len: u8,
    /// Number of bytes fed so far (`ctx->count`).
    pub count: u64,
    /// Partial 128-byte block (`ctx->buffer`).
    pub buffer: [u8; 128],
    /// Chaining state (`ctx->state`).
    pub state: [u64; 8],
}

/// C-spelling alias for [`AvSha512`].
pub type AVSHA512 = AvSha512;

/// `av_sha512_size` — `sizeof(AVSHA512)`.
pub const AV_SHA512_SIZE: usize = core::mem::size_of::<AvSha512>();

static K512: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

/// C `ror(value, bits)`.
#[inline]
const fn ror64(value: u64, bits: u32) -> u64 {
    value.rotate_right(bits)
}

/// C `Ch(x,y,z)`.
#[inline]
const fn ch512(x: u64, y: u64, z: u64) -> u64 {
    (x & (y ^ z)) ^ z
}

/// C `Maj(z,y,x)`; call as `maj512(a, b, c)` exactly like `Maj(a,b,c)`.
#[inline]
const fn maj512(z: u64, y: u64, x: u64) -> u64 {
    ((x | y) & z) | (x & y)
}

#[inline]
const fn big_sigma0_512(x: u64) -> u64 {
    ror64(x, 28) ^ ror64(x, 34) ^ ror64(x, 39)
}

#[inline]
const fn big_sigma1_512(x: u64) -> u64 {
    ror64(x, 14) ^ ror64(x, 18) ^ ror64(x, 41)
}

#[inline]
const fn sigma0_512(x: u64) -> u64 {
    ror64(x, 1) ^ ror64(x, 8) ^ (x >> 7)
}

#[inline]
const fn sigma1_512(x: u64) -> u64 {
    ror64(x, 19) ^ ror64(x, 61) ^ (x >> 6)
}

/// `sha512_transform` — the `CONFIG_SMALL` loop of sha512.c.
fn sha512_transform(state: &mut [u64; 8], buffer: &[u8; 128]) {
    let mut block = [0u64; 80];
    let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (
        state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
    );
    for i in 0..80 {
        let mut t1 = if i < 16 {
            // blk0(i): block[i] = AV_RB64(buffer + 8*i)
            block[i] = u64::from_be_bytes(
                buffer[8 * i..8 * i + 8]
                    .try_into()
                    .expect("8-byte big-endian word"),
            );
            block[i]
        } else {
            // blk(i)
            block[i] = block[i - 16]
                .wrapping_add(sigma0_512(block[i - 15]))
                .wrapping_add(sigma1_512(block[i - 2]))
                .wrapping_add(block[i - 7]);
            block[i]
        };
        t1 = t1
            .wrapping_add(h)
            .wrapping_add(big_sigma1_512(e))
            .wrapping_add(ch512(e, f, g))
            .wrapping_add(K512[i]);
        let t2 = big_sigma0_512(a).wrapping_add(maj512(a, b, c));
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

impl AvSha512 {
    /// Zeroed context, as from `av_sha512_alloc` (not yet initialized).
    pub const fn zeroed() -> Self {
        Self {
            digest_len: 0,
            count: 0,
            buffer: [0; 128],
            state: [0; 8],
        }
    }

    /// Initialized context for `bits` (224, 256, 384 or 512).
    pub fn new(bits: i32) -> Result<Self, AvError> {
        let mut ctx = Self::zeroed();
        let ret = av_sha512_init(&mut ctx, bits);
        if ret < 0 {
            Err(AvError::new(ret))
        } else {
            Ok(ctx)
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        av_sha512_update(self, data);
    }

    pub fn finalize(&mut self, digest: &mut [u8]) {
        av_sha512_final(self, digest);
    }
}

impl Default for AvSha512 {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// `av_sha512_alloc` — zeroed context (then `av_sha512_init` it, as in C).
pub fn av_sha512_alloc() -> Box<AvSha512> {
    Box::new(AvSha512::zeroed())
}

/// `av_sha512_init(ctx, bits)` — returns 0, or `AVERROR(EINVAL)` (-22)
/// for an unsupported digest size. `digest_len` is `bits >> 6` and is set
/// before the size switch, so it is updated even on error.
pub fn av_sha512_init(ctx: &mut AvSha512, bits: i32) -> i32 {
    ctx.digest_len = (bits >> 6) as u8;
    match bits {
        224 => {
            // SHA-512/224
            ctx.state[0] = 0x8C3D37C819544DA2;
            ctx.state[1] = 0x73E1996689DCD4D6;
            ctx.state[2] = 0x1DFAB7AE32FF9C82;
            ctx.state[3] = 0x679DD514582F9FCF;
            ctx.state[4] = 0x0F6D2B697BD44DA8;
            ctx.state[5] = 0x77E36F7304C48942;
            ctx.state[6] = 0x3F9D85A86A1D36C8;
            ctx.state[7] = 0x1112E6AD91D692A1;
        }
        256 => {
            // SHA-512/256
            ctx.state[0] = 0x22312194FC2BF72C;
            ctx.state[1] = 0x9F555FA3C84C64C2;
            ctx.state[2] = 0x2393B86B6F53B151;
            ctx.state[3] = 0x963877195940EABD;
            ctx.state[4] = 0x96283EE2A88EFFE3;
            ctx.state[5] = 0xBE5E1E2553863992;
            ctx.state[6] = 0x2B0199FC2C85B8AA;
            ctx.state[7] = 0x0EB72DDC81C52CA2;
        }
        384 => {
            // SHA-384
            ctx.state[0] = 0xCBBB9D5DC1059ED8;
            ctx.state[1] = 0x629A292A367CD507;
            ctx.state[2] = 0x9159015A3070DD17;
            ctx.state[3] = 0x152FECD8F70E5939;
            ctx.state[4] = 0x67332667FFC00B31;
            ctx.state[5] = 0x8EB44A8768581511;
            ctx.state[6] = 0xDB0C2E0D64F98FA7;
            ctx.state[7] = 0x47B5481DBEFA4FA4;
        }
        512 => {
            // SHA-512
            ctx.state[0] = 0x6A09E667F3BCC908;
            ctx.state[1] = 0xBB67AE8584CAA73B;
            ctx.state[2] = 0x3C6EF372FE94F82B;
            ctx.state[3] = 0xA54FF53A5F1D36F1;
            ctx.state[4] = 0x510E527FADE682D1;
            ctx.state[5] = 0x9B05688C2B3E6C1F;
            ctx.state[6] = 0x1F83D9ABFB41BD6B;
            ctx.state[7] = 0x5BE0CD19137E2179;
        }
        _ => return averror(22),
    }
    ctx.count = 0;
    0
}

/// `av_sha512_update(ctx, data, len)` — the non-`CONFIG_SMALL` path.
pub fn av_sha512_update(ctx: &mut AvSha512, mut data: &[u8]) {
    let mut j = (ctx.count & 127) as usize;
    ctx.count = ctx.count.wrapping_add(data.len() as u64);
    let mut len = data.len();
    if len >= 128 - j {
        let n = 128 - j;
        ctx.buffer[j..j + n].copy_from_slice(&data[..n]);
        let buffer = ctx.buffer;
        sha512_transform(&mut ctx.state, &buffer);
        data = &data[n..];
        len -= n;
        let nfull = len & !127;
        for chunk in data[..nfull].chunks_exact(128) {
            let buffer: &[u8; 128] = chunk.try_into().expect("128-byte chunk");
            sha512_transform(&mut ctx.state, buffer);
        }
        data = &data[nfull..];
        len %= 128;
        j = 0;
    }
    ctx.buffer[j..j + len].copy_from_slice(&data[..len]);
}

/// `av_sha512_final(ctx, digest)` — writes `digest_len * 8` bytes, plus
/// the top half of one more word when `digest_len` is odd (SHA-512/224).
pub fn av_sha512_final(ctx: &mut AvSha512, digest: &mut [u8]) {
    // av_be2ne64(count << 3) then a host-endian write is the big-endian
    // byte order on every host.
    let finalcount = (ctx.count << 3).to_be_bytes();
    av_sha512_update(ctx, &[0x80]);
    while ctx.count & 127 != 112 {
        // C passes "" with length 1: a single NUL byte.
        av_sha512_update(ctx, &[0u8]);
    }
    av_sha512_update(ctx, &[0u8; 8]);
    av_sha512_update(ctx, &finalcount); // Should cause a transform()
    let mut i = 0usize;
    while i < ctx.digest_len as usize {
        digest[8 * i..8 * i + 8].copy_from_slice(&ctx.state[i].to_be_bytes());
        i += 1;
    }
    // SHA512/224 is 28 bytes, and is not divisible by 8.
    if ctx.digest_len & 1 != 0 {
        digest[8 * i..8 * i + 4].copy_from_slice(&((ctx.state[i] >> 32) as u32).to_be_bytes());
    }
}

// ------------------------------------------------------------- Murmur3

/// `AVMurMur3` context (murmur3.c) — MurmurHash3 x64 128-bit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AvMurMur3 {
    pub h1: u64,
    pub h2: u64,
    /// Partial 16-byte block (`c->state`).
    pub state: [u8; 16],
    /// Bytes held in `state` (`c->state_pos`, an `int` in C; 0..=16).
    pub state_pos: i32,
    /// Total bytes fed (`c->len`).
    pub len: u64,
}

/// C-spelling alias for [`AvMurMur3`].
pub type AVMurMur3 = AvMurMur3;

const MURMUR_C1: u64 = 0x87c37b91114253d5;
const MURMUR_C2: u64 = 0x4cf5ad432745937f;

/// C `ROT(a, b)`.
#[inline]
const fn rot64(a: u64, b: u32) -> u64 {
    (a << b) | (a >> (64 - b))
}

/// `get_k1(src)`.
#[inline]
fn murmur_get_k1(src: &[u8]) -> u64 {
    let mut k = u64::from_le_bytes(src[..8].try_into().expect("8-byte little-endian word"));
    k = k.wrapping_mul(MURMUR_C1);
    k = rot64(k, 31);
    k = k.wrapping_mul(MURMUR_C2);
    k
}

/// `get_k2(src)`.
#[inline]
fn murmur_get_k2(src: &[u8]) -> u64 {
    let mut k = u64::from_le_bytes(src[8..16].try_into().expect("8-byte little-endian word"));
    k = k.wrapping_mul(MURMUR_C2);
    k = rot64(k, 33);
    k = k.wrapping_mul(MURMUR_C1);
    k
}

#[inline]
fn murmur_update_h1(k: u64, h1: u64, h2: u64) -> u64 {
    let k = k ^ h1;
    let k = rot64(k, 27);
    let k = k.wrapping_add(h2);
    let k = k.wrapping_mul(5);
    k.wrapping_add(0x52dce729)
}

#[inline]
fn murmur_update_h2(k: u64, h1: u64, h2: u64) -> u64 {
    let k = k ^ h2;
    let k = rot64(k, 31);
    let k = k.wrapping_add(h1);
    let k = k.wrapping_mul(5);
    k.wrapping_add(0x38495ab5)
}

impl AvMurMur3 {
    /// Zeroed context, as from `av_murmur3_alloc` (not yet initialized).
    pub const fn zeroed() -> Self {
        Self {
            h1: 0,
            h2: 0,
            state: [0; 16],
            state_pos: 0,
            len: 0,
        }
    }

    /// `av_murmur3_init` seeded context.
    pub fn new() -> Self {
        let mut c = Self::zeroed();
        av_murmur3_init(&mut c);
        c
    }

    pub fn update(&mut self, data: &[u8]) {
        av_murmur3_update(self, data);
    }

    pub fn finalize(&mut self, dst: &mut [u8]) {
        av_murmur3_final(self, dst);
    }
}

impl Default for AvMurMur3 {
    fn default() -> Self {
        Self::new()
    }
}

/// `av_murmur3_alloc` — zeroed context (then `av_murmur3_init` it, as in C).
pub fn av_murmur3_alloc() -> Box<AvMurMur3> {
    Box::new(AvMurMur3::zeroed())
}

/// `av_murmur3_init_seeded(c, seed)` — `memset(c, 0, sizeof(*c))` then
/// `h1 = h2 = seed`.
pub fn av_murmur3_init_seeded(c: &mut AvMurMur3, seed: u64) {
    *c = AvMurMur3::zeroed();
    c.h1 = seed;
    c.h2 = seed;
}

/// `av_murmur3_init(c)`.
pub fn av_murmur3_init(c: &mut AvMurMur3) {
    // arbitrary random number as seed
    av_murmur3_init_seeded(c, 0x725acc55daddca55);
}

/// `av_murmur3_update(c, src, len)`.
pub fn av_murmur3_update(c: &mut AvMurMur3, mut src: &[u8]) {
    let mut len = src.len();
    let mut h1 = c.h1;
    let mut h2 = c.h2;
    if len == 0 {
        return;
    }
    c.len = c.len.wrapping_add(len as u64);
    if c.state_pos > 0 {
        while c.state_pos < 16 {
            c.state[c.state_pos as usize] = src[0];
            c.state_pos += 1;
            src = &src[1..];
            len -= 1;
            if len == 0 {
                return;
            }
        }
        c.state_pos = 0;
        let k1 = murmur_get_k1(&c.state);
        let k2 = murmur_get_k2(&c.state);
        h1 = murmur_update_h1(k1, h1, h2);
        h2 = murmur_update_h2(k2, h1, h2);
    }

    let end = len & !15;
    let mut pos = 0usize;
    while pos < end {
        // These could be done sequentially instead of interleaved, but
        // like this is over 10% faster (upstream comment).
        let k1 = murmur_get_k1(&src[pos..]);
        let k2 = murmur_get_k2(&src[pos..]);
        h1 = murmur_update_h1(k1, h1, h2);
        h2 = murmur_update_h2(k2, h1, h2);
        pos += 16;
    }
    c.h1 = h1;
    c.h2 = h2;

    len &= 15;
    if len > 0 {
        c.state[..len].copy_from_slice(&src[end..end + len]);
        c.state_pos = len as i32;
    }
}

/// C `fmix(k)`.
#[inline]
fn fmix(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51afd7ed558ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ceb9fe1a85ec53);
    k ^= k >> 33;
    k
}

/// `av_murmur3_final(c, dst)` — writes 16 bytes little-endian.
pub fn av_murmur3_final(c: &mut AvMurMur3, dst: &mut [u8]) {
    let mut h1 = c.h1;
    let mut h2 = c.h2;
    c.state[c.state_pos as usize..].fill(0);
    h1 ^= murmur_get_k1(&c.state) ^ c.len;
    h2 ^= murmur_get_k2(&c.state) ^ c.len;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix(h1);
    h2 = fmix(h2);
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    dst[..8].copy_from_slice(&h1.to_le_bytes());
    dst[8..16].copy_from_slice(&h2.to_le_bytes());
}

// ------------------------------------------------------------- RIPEMD

/// Transform selected by `av_ripemd_init` (upstream's function pointer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum RipemdTransform {
    #[default]
    R128,
    R160,
    R256,
    R320,
}

/// `AVRIPEMD` context (ripemd.h / ripemd.c).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AvRipemd {
    /// Digest length in 32-bit words (`ctx->digest_len`).
    pub digest_len: u8,
    /// Number of bytes fed so far (`ctx->count`).
    pub count: u64,
    /// Partial 64-byte block (`ctx->buffer`).
    pub buffer: [u8; 64],
    /// Chaining state (`ctx->state`).
    pub state: [u32; 10],
    transform: RipemdTransform,
}

/// C-spelling alias for [`AvRipemd`].
pub type AVRIPEMD = AvRipemd;

/// `av_ripemd_size` — `sizeof(AVRIPEMD)`.
pub const AV_RIPEMD_SIZE: usize = core::mem::size_of::<AvRipemd>();

static KA: [u32; 4] = [0x5a827999, 0x6ed9eba1, 0x8f1bbcdc, 0xa953fd4e];
static KB: [u32; 4] = [0x50a28be6, 0x5c4dd124, 0x6d703ef3, 0x7a6d76e9];

static ROTA: [u32; 80] = [
    11, 14, 15, 12, 5, 8, 7, 9, 11, 13, 14, 15, 6, 7, 9, 8, 7, 6, 8, 13, 11, 9, 7, 15, 7, 12, 15,
    9, 11, 7, 13, 12, 11, 13, 6, 7, 14, 9, 13, 15, 14, 8, 13, 6, 5, 12, 7, 5, 11, 12, 14, 15, 14,
    15, 9, 8, 9, 14, 5, 6, 8, 6, 5, 12, 9, 15, 5, 11, 6, 8, 13, 12, 5, 12, 13, 14, 11, 8, 5, 6,
];

static ROTB: [u32; 80] = [
    8, 9, 9, 11, 13, 15, 15, 5, 7, 7, 8, 11, 14, 14, 12, 6, 9, 13, 15, 7, 12, 8, 9, 11, 7, 7, 12,
    7, 6, 15, 13, 11, 9, 7, 15, 11, 8, 6, 6, 14, 12, 13, 5, 14, 13, 13, 7, 5, 15, 5, 8, 11, 14,
    14, 6, 14, 6, 9, 12, 9, 12, 5, 15, 8, 8, 5, 12, 9, 12, 5, 14, 6, 8, 13, 6, 5, 15, 13, 11, 11,
];

static WA: [usize; 80] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 7, 4, 13, 1, 10, 6, 15, 3, 12, 0, 9, 5,
    2, 14, 11, 8, 3, 10, 14, 4, 9, 15, 8, 1, 2, 7, 0, 6, 13, 11, 5, 12, 1, 9, 11, 10, 0, 8, 12,
    4, 13, 3, 7, 15, 14, 5, 6, 2, 4, 0, 5, 9, 7, 12, 2, 10, 14, 1, 3, 8, 11, 6, 15, 13,
];

static WB: [usize; 80] = [
    5, 14, 7, 0, 9, 2, 11, 4, 13, 6, 15, 8, 1, 10, 3, 12, 6, 11, 3, 7, 0, 13, 5, 10, 14, 15, 8, 12,
    4, 9, 1, 2, 15, 5, 1, 3, 7, 14, 6, 9, 11, 8, 12, 2, 10, 0, 4, 13, 8, 6, 4, 1, 3, 11, 15, 0, 5,
    12, 2, 13, 9, 7, 10, 14, 12, 15, 10, 4, 1, 5, 8, 7, 6, 2, 13, 14, 0, 3, 9, 11,
];

// The ROUND macros below are literal transcriptions of ripemd.c's, with
// C's unsigned wraparound spelled out as `wrapping_add` and `rol` as
// `rotate_left`.
macro_rules! round128_0_15 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $block:ident, $n:ident) => {{
        $a = $a
            .wrapping_add(($b ^ $c ^ $d).wrapping_add($block[WA[$n]]))
            .rotate_left(ROTA[$n]);
        $e = $e
            .wrapping_add(
                ((($f ^ $g) & $h) ^ $g)
                    .wrapping_add($block[WB[$n]])
                    .wrapping_add(KB[0]),
            )
            .rotate_left(ROTB[$n]);
        $n += 1;
    }};
}

macro_rules! round128_16_31 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $block:ident, $n:ident) => {{
        $a = $a
            .wrapping_add(
                ((($c ^ $d) & $b) ^ $d)
                    .wrapping_add($block[WA[$n]])
                    .wrapping_add(KA[0]),
            )
            .rotate_left(ROTA[$n]);
        $e = $e
            .wrapping_add(
                ((!$g | $f) ^ $h)
                    .wrapping_add($block[WB[$n]])
                    .wrapping_add(KB[1]),
            )
            .rotate_left(ROTB[$n]);
        $n += 1;
    }};
}

macro_rules! round128_32_47 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $block:ident, $n:ident) => {{
        $a = $a
            .wrapping_add(
                ((!$c | $b) ^ $d)
                    .wrapping_add($block[WA[$n]])
                    .wrapping_add(KA[1]),
            )
            .rotate_left(ROTA[$n]);
        $e = $e
            .wrapping_add(
                ((($g ^ $h) & $f) ^ $h)
                    .wrapping_add($block[WB[$n]])
                    .wrapping_add(KB[2]),
            )
            .rotate_left(ROTB[$n]);
        $n += 1;
    }};
}

macro_rules! round128_48_63 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $block:ident, $n:ident) => {{
        $a = $a
            .wrapping_add(
                ((($b ^ $c) & $d) ^ $c)
                    .wrapping_add($block[WA[$n]])
                    .wrapping_add(KA[2]),
            )
            .rotate_left(ROTA[$n]);
        $e = $e
            .wrapping_add(($f ^ $g ^ $h).wrapping_add($block[WB[$n]]))
            .rotate_left(ROTB[$n]);
        $n += 1;
    }};
}

macro_rules! round160_0_15 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $i:ident, $j:ident, $block:ident, $n:ident) => {{
        $a = $a
            .wrapping_add(($b ^ $c ^ $d).wrapping_add($block[WA[$n]]))
            .rotate_left(ROTA[$n])
            .wrapping_add($e);
        $f = $f
            .wrapping_add(
                ((!$i | $h) ^ $g)
                    .wrapping_add($block[WB[$n]])
                    .wrapping_add(KB[0]),
            )
            .rotate_left(ROTB[$n])
            .wrapping_add($j);
        // ROTATE(c, h)
        $c = $c.rotate_left(10);
        $h = $h.rotate_left(10);
        $n += 1;
    }};
}

macro_rules! round160_16_31 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $i:ident, $j:ident, $block:ident, $n:ident) => {{
        $a = $a
            .wrapping_add(
                ((($c ^ $d) & $b) ^ $d)
                    .wrapping_add($block[WA[$n]])
                    .wrapping_add(KA[0]),
            )
            .rotate_left(ROTA[$n])
            .wrapping_add($e);
        $f = $f
            .wrapping_add(
                ((($g ^ $h) & $i) ^ $h)
                    .wrapping_add($block[WB[$n]])
                    .wrapping_add(KB[1]),
            )
            .rotate_left(ROTB[$n])
            .wrapping_add($j);
        $c = $c.rotate_left(10);
        $h = $h.rotate_left(10);
        $n += 1;
    }};
}

macro_rules! round160_32_47 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $i:ident, $j:ident, $block:ident, $n:ident) => {{
        $a = $a
            .wrapping_add(
                ((!$c | $b) ^ $d)
                    .wrapping_add($block[WA[$n]])
                    .wrapping_add(KA[1]),
            )
            .rotate_left(ROTA[$n])
            .wrapping_add($e);
        $f = $f
            .wrapping_add(
                ((!$h | $g) ^ $i)
                    .wrapping_add($block[WB[$n]])
                    .wrapping_add(KB[2]),
            )
            .rotate_left(ROTB[$n])
            .wrapping_add($j);
        $c = $c.rotate_left(10);
        $h = $h.rotate_left(10);
        $n += 1;
    }};
}

macro_rules! round160_48_63 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $i:ident, $j:ident, $block:ident, $n:ident) => {{
        $a = $a
            .wrapping_add(
                ((($b ^ $c) & $d) ^ $c)
                    .wrapping_add($block[WA[$n]])
                    .wrapping_add(KA[2]),
            )
            .rotate_left(ROTA[$n])
            .wrapping_add($e);
        $f = $f
            .wrapping_add(
                ((($h ^ $i) & $g) ^ $i)
                    .wrapping_add($block[WB[$n]])
                    .wrapping_add(KB[3]),
            )
            .rotate_left(ROTB[$n])
            .wrapping_add($j);
        $c = $c.rotate_left(10);
        $h = $h.rotate_left(10);
        $n += 1;
    }};
}

macro_rules! round160_64_79 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $i:ident, $j:ident, $block:ident, $n:ident) => {{
        $a = $a
            .wrapping_add(
                ((!$d | $c) ^ $b)
                    .wrapping_add($block[WA[$n]])
                    .wrapping_add(KA[3]),
            )
            .rotate_left(ROTA[$n])
            .wrapping_add($e);
        $f = $f
            .wrapping_add(($g ^ $h ^ $i).wrapping_add($block[WB[$n]]))
            .rotate_left(ROTB[$n])
            .wrapping_add($j);
        $c = $c.rotate_left(10);
        $h = $h.rotate_left(10);
        $n += 1;
    }};
}

fn ripemd128_transform(state: &mut [u32; 10], buffer: &[u8; 64]) {
    let mut block = [0u32; 16];
    for (n, slot) in block.iter_mut().enumerate() {
        *slot = u32::from_le_bytes(buffer[4 * n..4 * n + 4].try_into().expect("4-byte word"));
    }
    let (mut a, mut b, mut c, mut d) = (state[0], state[1], state[2], state[3]);
    let (mut e, mut f, mut g, mut h) = (state[0], state[1], state[2], state[3]);
    let mut n = 0usize;

    for _ in 0..16 {
        round128_0_15!(a, b, c, d, e, f, g, h, block, n);
        let t = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = h;
        h = g;
        g = f;
        f = e;
        e = t;
    }
    for _ in 0..16 {
        round128_16_31!(a, b, c, d, e, f, g, h, block, n);
        let t = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = h;
        h = g;
        g = f;
        f = e;
        e = t;
    }
    for _ in 0..16 {
        round128_32_47!(a, b, c, d, e, f, g, h, block, n);
        let t = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = h;
        h = g;
        g = f;
        f = e;
        e = t;
    }
    for _ in 0..16 {
        round128_48_63!(a, b, c, d, e, f, g, h, block, n);
        let t = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = h;
        h = g;
        g = f;
        f = e;
        e = t;
    }

    h = h.wrapping_add(c).wrapping_add(state[1]);
    state[1] = state[2].wrapping_add(d).wrapping_add(e);
    state[2] = state[3].wrapping_add(a).wrapping_add(f);
    state[3] = state[0].wrapping_add(b).wrapping_add(g);
    state[0] = h;
}

fn ripemd256_transform(state: &mut [u32; 10], buffer: &[u8; 64]) {
    let mut block = [0u32; 16];
    for (n, slot) in block.iter_mut().enumerate() {
        *slot = u32::from_le_bytes(buffer[4 * n..4 * n + 4].try_into().expect("4-byte word"));
    }
    let (mut a, mut b, mut c, mut d) = (state[0], state[1], state[2], state[3]);
    let (mut e, mut f, mut g, mut h) = (state[4], state[5], state[6], state[7]);
    let mut n = 0usize;

    for _ in 0..16 {
        round128_0_15!(a, b, c, d, e, f, g, h, block, n);
        let t = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = h;
        h = g;
        g = f;
        f = e;
        e = t;
    }
    core::mem::swap(&mut a, &mut e);
    for _ in 0..16 {
        round128_16_31!(a, b, c, d, e, f, g, h, block, n);
        let t = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = h;
        h = g;
        g = f;
        f = e;
        e = t;
    }
    core::mem::swap(&mut b, &mut f);
    for _ in 0..16 {
        round128_32_47!(a, b, c, d, e, f, g, h, block, n);
        let t = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = h;
        h = g;
        g = f;
        f = e;
        e = t;
    }
    core::mem::swap(&mut c, &mut g);
    for _ in 0..16 {
        round128_48_63!(a, b, c, d, e, f, g, h, block, n);
        let t = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = h;
        h = g;
        g = f;
        f = e;
        e = t;
    }
    core::mem::swap(&mut d, &mut h);

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

fn ripemd160_transform(state: &mut [u32; 10], buffer: &[u8; 64]) {
    let mut block = [0u32; 16];
    for (n, slot) in block.iter_mut().enumerate() {
        *slot = u32::from_le_bytes(buffer[4 * n..4 * n + 4].try_into().expect("4-byte word"));
    }
    let (mut a, mut b, mut c, mut d, mut e) = (state[0], state[1], state[2], state[3], state[4]);
    let (mut f, mut g, mut h, mut i, mut j) = (state[0], state[1], state[2], state[3], state[4]);
    let mut n = 0usize;

    for _ in 0..16 {
        round160_0_15!(a, b, c, d, e, f, g, h, i, j, block, n);
        let t = e;
        e = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = j;
        j = i;
        i = h;
        h = g;
        g = f;
        f = t;
    }
    for _ in 0..16 {
        round160_16_31!(a, b, c, d, e, f, g, h, i, j, block, n);
        let t = e;
        e = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = j;
        j = i;
        i = h;
        h = g;
        g = f;
        f = t;
    }
    for _ in 0..16 {
        round160_32_47!(a, b, c, d, e, f, g, h, i, j, block, n);
        let t = e;
        e = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = j;
        j = i;
        i = h;
        h = g;
        g = f;
        f = t;
    }
    for _ in 0..16 {
        round160_48_63!(a, b, c, d, e, f, g, h, i, j, block, n);
        let t = e;
        e = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = j;
        j = i;
        i = h;
        h = g;
        g = f;
        f = t;
    }
    for _ in 0..16 {
        round160_64_79!(a, b, c, d, e, f, g, h, i, j, block, n);
        let t = e;
        e = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = j;
        j = i;
        i = h;
        h = g;
        g = f;
        f = t;
    }

    i = i.wrapping_add(c).wrapping_add(state[1]);
    state[1] = state[2].wrapping_add(d).wrapping_add(j);
    state[2] = state[3].wrapping_add(e).wrapping_add(f);
    state[3] = state[4].wrapping_add(a).wrapping_add(g);
    state[4] = state[0].wrapping_add(b).wrapping_add(h);
    state[0] = i;
}

fn ripemd320_transform(state: &mut [u32; 10], buffer: &[u8; 64]) {
    let mut block = [0u32; 16];
    for (n, slot) in block.iter_mut().enumerate() {
        *slot = u32::from_le_bytes(buffer[4 * n..4 * n + 4].try_into().expect("4-byte word"));
    }
    let (mut a, mut b, mut c, mut d, mut e) = (state[0], state[1], state[2], state[3], state[4]);
    let (mut f, mut g, mut h, mut i, mut j) = (state[5], state[6], state[7], state[8], state[9]);
    let mut n = 0usize;

    for _ in 0..16 {
        round160_0_15!(a, b, c, d, e, f, g, h, i, j, block, n);
        let t = e;
        e = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = j;
        j = i;
        i = h;
        h = g;
        g = f;
        f = t;
    }
    core::mem::swap(&mut b, &mut g);
    for _ in 0..16 {
        round160_16_31!(a, b, c, d, e, f, g, h, i, j, block, n);
        let t = e;
        e = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = j;
        j = i;
        i = h;
        h = g;
        g = f;
        f = t;
    }
    core::mem::swap(&mut d, &mut i);
    for _ in 0..16 {
        round160_32_47!(a, b, c, d, e, f, g, h, i, j, block, n);
        let t = e;
        e = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = j;
        j = i;
        i = h;
        h = g;
        g = f;
        f = t;
    }
    core::mem::swap(&mut a, &mut f);
    for _ in 0..16 {
        round160_48_63!(a, b, c, d, e, f, g, h, i, j, block, n);
        let t = e;
        e = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = j;
        j = i;
        i = h;
        h = g;
        g = f;
        f = t;
    }
    core::mem::swap(&mut c, &mut h);
    for _ in 0..16 {
        round160_64_79!(a, b, c, d, e, f, g, h, i, j, block, n);
        let t = e;
        e = d;
        d = c;
        c = b;
        b = a;
        a = t;
        let t = j;
        j = i;
        i = h;
        h = g;
        g = f;
        f = t;
    }
    core::mem::swap(&mut e, &mut j);

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
    state[8] = state[8].wrapping_add(i);
    state[9] = state[9].wrapping_add(j);
}

fn ripemd_do_transform(transform: RipemdTransform, state: &mut [u32; 10], buffer: &[u8; 64]) {
    match transform {
        RipemdTransform::R128 => ripemd128_transform(state, buffer),
        RipemdTransform::R160 => ripemd160_transform(state, buffer),
        RipemdTransform::R256 => ripemd256_transform(state, buffer),
        RipemdTransform::R320 => ripemd320_transform(state, buffer),
    }
}

impl AvRipemd {
    /// Zeroed context, as from `av_ripemd_alloc` (not yet initialized).
    pub const fn zeroed() -> Self {
        Self {
            digest_len: 0,
            count: 0,
            buffer: [0; 64],
            state: [0; 10],
            transform: RipemdTransform::R128,
        }
    }

    /// Initialized context for `bits` (128, 160, 256 or 320).
    pub fn new(bits: i32) -> Result<Self, AvError> {
        let mut ctx = Self::zeroed();
        let ret = av_ripemd_init(&mut ctx, bits);
        if ret < 0 {
            Err(AvError::new(ret))
        } else {
            Ok(ctx)
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        av_ripemd_update(self, data);
    }

    pub fn finalize(&mut self, digest: &mut [u8]) {
        av_ripemd_final(self, digest);
    }
}

impl Default for AvRipemd {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// `av_ripemd_alloc` — zeroed context (then `av_ripemd_init` it, as in C).
pub fn av_ripemd_alloc() -> Box<AvRipemd> {
    Box::new(AvRipemd::zeroed())
}

/// `av_ripemd_init(ctx, bits)`.
pub fn av_ripemd_init(ctx: &mut AvRipemd, bits: i32) -> i32 {
    ctx.digest_len = (bits >> 5) as u8;
    match bits {
        128 => {
            // RIPEMD-128
            ctx.state[0] = 0x67452301;
            ctx.state[1] = 0xEFCDAB89;
            ctx.state[2] = 0x98BADCFE;
            ctx.state[3] = 0x10325476;
            ctx.transform = RipemdTransform::R128;
        }
        160 => {
            // RIPEMD-160
            ctx.state[0] = 0x67452301;
            ctx.state[1] = 0xEFCDAB89;
            ctx.state[2] = 0x98BADCFE;
            ctx.state[3] = 0x10325476;
            ctx.state[4] = 0xC3D2E1F0;
            ctx.transform = RipemdTransform::R160;
        }
        256 => {
            // RIPEMD-256
            ctx.state[0] = 0x67452301;
            ctx.state[1] = 0xEFCDAB89;
            ctx.state[2] = 0x98BADCFE;
            ctx.state[3] = 0x10325476;
            ctx.state[4] = 0x76543210;
            ctx.state[5] = 0xFEDCBA98;
            ctx.state[6] = 0x89ABCDEF;
            ctx.state[7] = 0x01234567;
            ctx.transform = RipemdTransform::R256;
        }
        320 => {
            // RIPEMD-320
            ctx.state[0] = 0x67452301;
            ctx.state[1] = 0xEFCDAB89;
            ctx.state[2] = 0x98BADCFE;
            ctx.state[3] = 0x10325476;
            ctx.state[4] = 0xC3D2E1F0;
            ctx.state[5] = 0x76543210;
            ctx.state[6] = 0xFEDCBA98;
            ctx.state[7] = 0x89ABCDEF;
            ctx.state[8] = 0x01234567;
            ctx.state[9] = 0x3C2D1E0F;
            ctx.transform = RipemdTransform::R320;
        }
        _ => return averror(22),
    }
    ctx.count = 0;
    0
}

/// `av_ripemd_update(ctx, data, len)` — the non-`CONFIG_SMALL` path.
pub fn av_ripemd_update(ctx: &mut AvRipemd, mut data: &[u8]) {
    let mut j = (ctx.count & 63) as usize;
    ctx.count = ctx.count.wrapping_add(data.len() as u64);
    let mut len = data.len();
    if len >= 64 - j {
        let n = 64 - j;
        ctx.buffer[j..j + n].copy_from_slice(&data[..n]);
        let buffer = ctx.buffer;
        ripemd_do_transform(ctx.transform, &mut ctx.state, &buffer);
        data = &data[n..];
        len -= n;
        let nfull = len & !63;
        for chunk in data[..nfull].chunks_exact(64) {
            let buffer: &[u8; 64] = chunk.try_into().expect("64-byte chunk");
            ripemd_do_transform(ctx.transform, &mut ctx.state, buffer);
        }
        data = &data[nfull..];
        len %= 64;
        j = 0;
    }
    ctx.buffer[j..j + len].copy_from_slice(&data[..len]);
}

/// `av_ripemd_final(ctx, digest)`.
pub fn av_ripemd_final(ctx: &mut AvRipemd, digest: &mut [u8]) {
    // av_le2ne64(count << 3) then a host-endian write is little-endian on
    // every host.
    let finalcount = (ctx.count << 3).to_le_bytes();
    av_ripemd_update(ctx, &[0x80]);
    while ctx.count & 63 != 56 {
        // C passes "" with length 1: a single NUL byte.
        av_ripemd_update(ctx, &[0u8]);
    }
    av_ripemd_update(ctx, &finalcount); // Should cause a transform()
    for i in 0..ctx.digest_len as usize {
        digest[4 * i..4 * i + 4].copy_from_slice(&ctx.state[i].to_le_bytes());
    }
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
