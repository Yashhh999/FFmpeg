//! Oracle batch 3 for the `libavutil/sha512.c`, `murmur3.c`, `ripemd.c` and
//! `hash.c` ports (release/9.1), differential against system ffmpeg 9.1
//! (9.1-full_build-www.gyan.dev) where the CLI exposes the values, plus
//! known-answer vectors derived from the C sources and their upstream
//! `libavutil/tests/{sha512,murmur3,ripemd,hash}.c` programs.
//!
//! CLI oracle used here:
//! * `ffmpeg -f lavfi -i "color=black:s=8x8:r=1:d=1,format=gray" \
//!         -f hash -hash <name> -`
//!   feeds 64 zero bytes through `AVHashContext` (hash.c) and prints
//!   `<NAME>=<hex>`; all 15 registered hashes are compared this way.

use rustmpeg_util::hash::*;
use rustmpeg_util::hashes::*;

use std::process::Command;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Locate the system ffmpeg oracle.
///
/// The workspace's own `target/debug/ffmpeg.exe` (the Rust port) can appear on
/// the test process' PATH, so candidates are probed and the first one whose
/// `-version` does not say "rustmpeg" wins. `ORACLE_FFMPEG` overrides.
fn oracle_ffmpeg() -> std::path::PathBuf {
    use std::sync::OnceLock;
    static ORACLE: OnceLock<std::path::PathBuf> = OnceLock::new();
    ORACLE
        .get_or_init(|| {
            if let Some(p) = std::env::var_os("ORACLE_FFMPEG") {
                return p.into();
            }
            let exe = if cfg!(windows) {
                "ffmpeg.exe"
            } else {
                "ffmpeg"
            };
            let path = std::env::var_os("PATH").unwrap_or_default();
            for dir in std::env::split_paths(&path) {
                let candidate = dir.join(exe);
                if !candidate.is_file() {
                    continue;
                }
                if let Ok(out) = Command::new(&candidate).arg("-version").output() {
                    let text = String::from_utf8_lossy(&out.stdout);
                    if text.contains("ffmpeg version") && !text.contains("rustmpeg") {
                        return candidate;
                    }
                }
            }
            panic!("no system ffmpeg 9.1 oracle found on PATH (set ORACLE_FFMPEG)");
        })
        .clone()
}

/// Run the oracle with the 64-zero-byte gray frame and return the hash hex.
fn oracle_hash_hex(name: &str) -> String {
    let out = Command::new(oracle_ffmpeg())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=8x8:r=1:d=1,format=gray",
            "-f",
            "hash",
            "-hash",
            name,
            "-",
        ])
        .output()
        .expect("spawn oracle ffmpeg");
    assert!(
        out.status.success(),
        "oracle failed for {name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.trim();
    let (_, hex) = line
        .split_once('=')
        .unwrap_or_else(|| panic!("unexpected oracle line {line:?}"));
    hex.to_owned()
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Independent base64 encoder (the C `av_hash_final_b64` contracts are
/// checked against it, not against `hashes::av_base64_encode`).
fn b64(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let v = (b0 << 16) | (b1 << 8) | b2;
        out.push(A[(v >> 18) as usize & 63] as char);
        out.push(A[(v >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            A[(v >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            A[v as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn sha512_hex(bits: i32, data: &[u8]) -> String {
    let mut ctx = AvSha512::new(bits).unwrap();
    ctx.update(data);
    let mut dst = vec![0u8; (bits / 8) as usize];
    ctx.finalize(&mut dst);
    hex(&dst)
}

fn ripemd_hex(bits: i32, data: &[u8]) -> String {
    let mut ctx = AvRipemd::new(bits).unwrap();
    ctx.update(data);
    let mut dst = vec![0u8; (bits / 8) as usize];
    ctx.finalize(&mut dst);
    hex(&dst)
}

fn murmur3_hex(seed: u64, data: &[u8]) -> String {
    let mut ctx = AvMurMur3::zeroed();
    av_murmur3_init_seeded(&mut ctx, seed);
    ctx.update(data);
    let mut dst = [0u8; 16];
    ctx.finalize(&mut dst);
    hex(&dst)
}

/// 56-byte message shared by the SHA-512 and RIPEMD upstream tests.
const MSG56: &[u8] = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
/// The 112-byte message from the SHA-512 upstream test.
const MSG112: &[u8] = b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmn\
hijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";

/// One million `'a'` bytes, fed in chunks (equivalent to the C test's
/// byte-at-a-time updates; streaming invariance is covered separately).
fn million_a() -> Vec<u8> {
    vec![b'a'; 1_000_000]
}

fn sample_data() -> Vec<u8> {
    (0..1000u32).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect()
}

// ---------------------------------------------------------------------------
// sha512.c
// ---------------------------------------------------------------------------

#[test]
fn sha512_upstream_test_vectors() {
    // Expected digests are FIPS PUB 180-4 Appendix A vectors as printed by
    // libavutil/tests/sha512.c.
    let m = million_a();
    let cases: &[(i32, &str, &str, &str)] = &[
        (
            224,
            "4634270f707b6a54daae7530460842e20e37ed265ceee9a43e8924aa",
            "23fec5bb94d60b23308192640b0c453335d664734fe40e7268674af9",
            "37ab331d76f0d36de422bd0edeb22a28accd487b7a8453ae965dd287",
        ),
        (
            256,
            "53048e2681941ef99b2e29b76b4c7dabe4c2d0c634fc6d46e0e2f13107e7af23",
            "3928e184fb8690f840da3988121d31be65cb9d3ef83ee6146feac861e19b563a",
            "9a59a052930187a97038cae692f30708aa6491923ef5194394dc68d56c74fb21",
        ),
        (
            384,
            "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed\
             8086072ba1e7cc2358baeca134c825a7",
            "09330c33f71147e83d192fc782cd1b4753111b173b3b05d22fa08086e3b0f712\
             fcc7c71a557e2db966c3e9fa91746039",
            "9d0e1809716474cb086e834e310a4a1ced149e9c00f248527972cec5704c2a5b\
             07b8b3dc38ecc4ebae97ddd87f3d8985",
        ),
        (
            512,
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
             2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
            "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018\
             501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909",
            "e718483d0ce769644e2e42c7bc15b4638e1f98b13b2044285632a803afa973eb\
             de0ff244877ea60a4cb0432ce577c31beb009c5c2c49aa2e4eadb217ad8cc09b",
        ),
    ];
    for &(bits, abc, msg112, mil) in cases {
        assert_eq!(sha512_hex(bits, b"abc"), abc, "SHA-{bits} abc");
        assert_eq!(sha512_hex(bits, MSG112), msg112, "SHA-{bits} 112-byte");
        assert_eq!(sha512_hex(bits, &m), mil, "SHA-{bits} million a");
    }
}

#[test]
fn sha512_init_rejects_bad_sizes() {
    let mut ctx = AvSha512::zeroed();
    assert_eq!(av_sha512_init(&mut ctx, 512), 0);
    assert_eq!(ctx.digest_len, 8);
    assert_eq!(av_sha512_init(&mut ctx, 224), 0);
    assert_eq!(ctx.digest_len, 3); // 224 >> 6 == 3, plus the odd half-word
    assert_eq!(av_sha512_init(&mut ctx, 128), -22); // AVERROR(EINVAL)
    assert_eq!(ctx.digest_len, 2); // set before the switch, as in C
    assert!(AvSha512::new(42).is_err());
}

// ---------------------------------------------------------------------------
// ripemd.c
// ---------------------------------------------------------------------------

#[test]
fn ripemd_upstream_test_vectors() {
    // Expected digests from ISO:IEC 10118-3 (2004) and
    // http://homes.esat.kuleuven.be/~bosselae/ripemd160.html as printed by
    // libavutil/tests/ripemd.c.
    let m = million_a();
    let cases: &[(i32, &str, &str, &str)] = &[
        (
            128,
            "c14a12199c66e4ba84636b0f69144c77",
            "a1aa0689d0fafa2ddc22e88b49133a06",
            "4a7f5723f954eba1216c9d8f6320431f",
        ),
        (
            160,
            "8eb208f7e05d987a9b044a8e98c6b087f15a0bfc",
            "12a053384a9c0c88e405a06c27dcf49ada62eb2b",
            "52783243c1697bdbe16d37f97f68f08325dc1528",
        ),
        (
            256,
            "afbd6e228b9d8cbbcef5ca2d03e6dba10ac0bc7dcbe4680e1e42d2e975459b65",
            "3843045583aac6c8c8d9128573e7a9809afb2a0f34ccc36ea9e72f16f6368e3f",
            "ac953744e10e31514c150d4d8d7b677342e33399788296e43ae4850ce4f97978",
        ),
        (
            320,
            "de4c01b3054f8930a79d09ae738e92301e5a17085beffdc1b8d116713e74f82f\
             a942d64cdbc4682d",
            "d034a7950cf722021ba4b84df769a5de2060e259df4c9bb4a4268c0e935bbc74\
             70a969c9d072a1ac",
            "bdee37f4371e20646b8b0d862dda16292ae36f40965e8c8509e63d1dbddecc50\
             3e2b63eb9245bb66",
        ),
    ];
    for &(bits, abc, msg56, mil) in cases {
        assert_eq!(ripemd_hex(bits, b"abc"), abc, "RIPEMD-{bits} abc");
        assert_eq!(ripemd_hex(bits, MSG56), msg56, "RIPEMD-{bits} 56-byte");
        assert_eq!(ripemd_hex(bits, &m), mil, "RIPEMD-{bits} million a");
    }
}

#[test]
fn ripemd_init_rejects_bad_sizes() {
    let mut ctx = AvRipemd::zeroed();
    assert_eq!(av_ripemd_init(&mut ctx, 160), 0);
    assert_eq!(ctx.digest_len, 5);
    assert_eq!(av_ripemd_init(&mut ctx, 512), -22); // AVERROR(EINVAL)
    assert_eq!(ctx.digest_len, 16); // set before the switch, as in C
    assert!(AvRipemd::new(42).is_err());
}

// ---------------------------------------------------------------------------
// murmur3.c
// ---------------------------------------------------------------------------

#[test]
fn murmur3_upstream_test() {
    // libavutil/tests/murmur3.c: hash i bytes of {0,1,...,i-1} with seed
    // 256-i for i in 0..256, concatenate the 256 16-byte digests, then hash
    // that with seed 0. The official reference value is 32-bit.
    let mut ctx = av_murmur3_alloc();
    let mut input = [0u8; 256];
    let mut hashes = vec![0u8; 256 * 16];
    for i in 0..256 {
        input[i] = i as u8;
        av_murmur3_init_seeded(&mut ctx, 256 - i as u64);
        // Note: this actually tests hashing 0 bytes (upstream comment).
        av_murmur3_update(&mut ctx, &input[..i]);
        let mut out = [0u8; 16];
        av_murmur3_final(&mut ctx, &mut out);
        hashes[16 * i..16 * i + 16].copy_from_slice(&out);
    }
    av_murmur3_init_seeded(&mut ctx, 0);
    av_murmur3_update(&mut ctx, &hashes);
    let mut result = [0u8; 16];
    av_murmur3_final(&mut ctx, &mut result);
    let reference = u32::from_le_bytes(result[..4].try_into().unwrap());
    assert_eq!(reference, 0x6384ba69, "full digest {}", hex(&result));
}

#[test]
fn murmur3_cli() {
    // Seed-dependent: only check the default-seeded context against the CLI.
    let mut ctx = av_murmur3_alloc();
    av_murmur3_init(&mut ctx);
    av_murmur3_update(&mut ctx, &[0u8; 64]);
    let mut dst = [0u8; 16];
    av_murmur3_final(&mut ctx, &mut dst);
    assert_eq!(hex(&dst), oracle_hash_hex("murmur3"));
}

// ---------------------------------------------------------------------------
// hash.c
// ---------------------------------------------------------------------------

#[test]
fn hash_registry_cli() {
    // Every registered hash on 64 zero bytes: AVHashContext hex output must
    // equal the `-f hash` muxer output of the system ffmpeg.
    let mut i = 0;
    while let Some(name) = av_hash_names(i) {
        let mut ctx = av_hash_alloc(name).unwrap();
        assert_eq!(av_hash_get_name(&ctx), name);
        av_hash_init(&mut ctx);
        av_hash_update(&mut ctx, &[0u8; 64]);
        // The C test uses DST_BUF_SIZE = AV_HASH_MAX_SIZE * 8.
        let mut dst = [0u8; AV_HASH_MAX_SIZE * 8];
        av_hash_final_hex(&mut ctx, &mut dst, AV_HASH_MAX_SIZE * 8);
        let text = std::str::from_utf8(&dst).unwrap();
        let text = text.trim_end_matches('\0');
        assert_eq!(text, oracle_hash_hex(name), "hash {name}");
        i += 1;
    }
    assert_eq!(i as usize, AV_NUM_HASHES);
    assert_eq!(av_hash_names(i), None);
}

#[test]
fn hash_final_bin_b64_cli() {
    // bin and b64 variants of every hash against the oracle hex.
    let mut i = 0;
    while let Some(name) = av_hash_names(i) {
        let expected = oracle_hash_hex(name);
        let bytes: Vec<u8> = (0..expected.len() / 2)
            .map(|k| u8::from_str_radix(&expected[2 * k..2 * k + 2], 16).unwrap())
            .collect();

        let mut ctx = av_hash_alloc(name).unwrap();
        av_hash_init(&mut ctx);
        av_hash_update(&mut ctx, &[0u8; 64]);
        let mut bin = [0xAAu8; AV_HASH_MAX_SIZE + 8];
        let size = av_hash_get_size(&ctx) as usize;
        av_hash_final_bin(&mut ctx, &mut bin, size + 8);
        assert_eq!(&bin[..size], &bytes[..], "hash {name} bin");
        assert!(bin[size..size + 8].iter().all(|&b| b == 0), "hash {name} pad");

        let mut ctx = av_hash_alloc(name).unwrap();
        av_hash_init(&mut ctx);
        av_hash_update(&mut ctx, &[0u8; 64]);
        // Zero-filled like the C test's memset(dst, 0, DST_BUF_SIZE).
        let mut text = [0u8; AV_HASH_MAX_SIZE * 2];
        av_hash_final_b64(&mut ctx, &mut text, AV_HASH_MAX_SIZE * 2);
        let text = std::str::from_utf8(&text).unwrap();
        let text = text.trim_end_matches('\0');
        assert_eq!(text, b64(&bytes), "hash {name} b64");
        i += 1;
    }
}

#[test]
fn hash_alloc_rejects_unknown_name() {
    let err = av_hash_alloc("SHA-256").unwrap_err(); // upstream spells it SHA256
    assert_eq!(err.code(), -22);
}

// ---------------------------------------------------------------------------
// streaming invariance across all new contexts
// ---------------------------------------------------------------------------

#[test]
fn streaming_update_invariance() {
    let data = sample_data();

    for bits in [224, 256, 384, 512] {
        let whole = sha512_hex(bits, &data);
        let mut ctx = AvSha512::new(bits).unwrap();
        for &b in &data {
            ctx.update(&[b]);
        }
        let mut dst = vec![0u8; (bits / 8) as usize];
        ctx.finalize(&mut dst);
        assert_eq!(hex(&dst), whole, "SHA-{bits} byte-by-byte");

        let mut ctx = AvSha512::new(bits).unwrap();
        for chunk in data.chunks(13) {
            ctx.update(chunk);
        }
        let mut dst = vec![0u8; (bits / 8) as usize];
        ctx.finalize(&mut dst);
        assert_eq!(hex(&dst), whole, "SHA-{bits} 13-byte chunks");
    }

    for bits in [128, 160, 256, 320] {
        let whole = ripemd_hex(bits, &data);
        let mut ctx = AvRipemd::new(bits).unwrap();
        for &b in &data {
            ctx.update(&[b]);
        }
        let mut dst = vec![0u8; (bits / 8) as usize];
        ctx.finalize(&mut dst);
        assert_eq!(hex(&dst), whole, "RIPEMD-{bits} byte-by-byte");

        let mut ctx = AvRipemd::new(bits).unwrap();
        for chunk in data.chunks(7) {
            ctx.update(chunk);
        }
        let mut dst = vec![0u8; (bits / 8) as usize];
        ctx.finalize(&mut dst);
        assert_eq!(hex(&dst), whole, "RIPEMD-{bits} 7-byte chunks");
    }

    for seed in [0u64, 1, 0x725acc55daddca55, u64::MAX] {
        let whole = murmur3_hex(seed, &data);
        let mut ctx = AvMurMur3::zeroed();
        av_murmur3_init_seeded(&mut ctx, seed);
        for &b in &data {
            ctx.update(&[b]);
        }
        let mut dst = [0u8; 16];
        ctx.finalize(&mut dst);
        assert_eq!(hex(&dst), whole, "murmur3 seed {seed} byte-by-byte");

        let mut ctx = AvMurMur3::zeroed();
        av_murmur3_init_seeded(&mut ctx, seed);
        for chunk in data.chunks(5) {
            ctx.update(chunk);
        }
        let mut dst = [0u8; 16];
        ctx.finalize(&mut dst);
        assert_eq!(hex(&dst), whole, "murmur3 seed {seed} 5-byte chunks");
    }
}
