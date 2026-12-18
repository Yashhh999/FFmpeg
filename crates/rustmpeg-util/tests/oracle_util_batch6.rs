//! Oracle batch 6 for the `libavutil/aes.c`, `cast5.c`, `rc4.c` and
//! `float_dsp.c` ports (release/9.1).
//!
//! Oracle sources:
//! * `libavutil/tests/{aes,cast5,rc4}.c` (release/9.1) for the upstream
//!   known-answer vectors and round-trip harnesses.
//! * A C harness compiled from the unmodified upstream sources
//!   (`aes.c`, `cast5.c`, `rc4.c`, `float_dsp.c`) with minimal config stubs
//!   and `-O2 -ffp-contract=off`, for the 128/192/256-bit AES ECB/CBC
//!   ciphertexts, the CAST5 key-size sweep, the RC4 long keystream and every
//!   `float_dsp` kernel output (printed as raw IEEE-754 bit patterns).
//!
//! No ffmpeg CLI option routes these primitives through the command line,
//! so the compiled upstream tests/harness are the oracle.

use rustmpeg_util::aes::*;
use rustmpeg_util::cast5::*;
use rustmpeg_util::float_dsp::*;
use rustmpeg_util::rc4::*;

fn hex(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn pattern(n: usize, step: usize, start: usize) -> Vec<u8> {
    (0..n).map(|i| (i * step + start) as u8).collect()
}

fn f32s(bits: &[u32]) -> Vec<f32> {
    bits.iter().map(|&b| f32::from_bits(b)).collect()
}
fn f64s(bits: &[u64]) -> Vec<f64> {
    bits.iter().map(|&b| f64::from_bits(b)).collect()
}
fn f32bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}
fn f64bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|f| f.to_bits()).collect()
}

// ---------------------------------------------------------------------------
// libavutil/aes.c
// ---------------------------------------------------------------------------

#[test]
fn aes_upstream_test_vectors() {
    // libavutil/tests/aes.c: rkey/rct/rpt; av_aes_init(.., 128, 1) then
    // av_aes_crypt(.., rct, 1, NULL, 1) must reproduce rpt.
    let rkey = [
        hex("00000000000000000000000000000000"),
        hex("10a58869d74be5a374cf867cfb473859"),
    ];
    let rct = [
        hex("732281c0a0aab8f7a54a0c67a0c45ecf"),
        hex("6d251e6944b051e04eaa6fb4dbf78465"),
    ];
    let rpt = [
        hex("6a84867cd77e12ad07ea1be895c53fa3"),
        hex("00000000000000000000000000000000"),
    ];
    for i in 0..2 {
        let mut a = av_aes_alloc();
        assert_eq!(av_aes_init(&mut a, &rkey[i], 128, 1), 0);
        let mut out = vec![0u8; 16];
        av_aes_crypt(&mut a, &mut out, &rct[i], 1, None, true);
        assert_eq!(out, rpt[i], "upstream aes vector {i}");
    }
}

#[test]
fn aes_ecb_kat_128_192_256() {
    let key = pattern(32, 7, 1);
    let pt = pattern(64, 13, 5);

    let expected128 = hex(
        "170ebd13cefc8ed641cdd8a1dec5e6982134e126ed62e72020d058884e236a3c44ab6acf2a428420\
         a9abe10f804dc9d5b457730baf4ca40d1c519c122d410935",
    );
    let expected192 = hex(
        "169209afc1ea3a07c7538be4b6fb42eeb36cf278e4eeafa6453947fbc6a9ca1942153c32d90c5383\
         b22d77814025d2046b15f7112cb501e51a0583d874dc5674",
    );
    let expected256 = hex(
        "f398e3e891b8ab93103a2569041f498503234244afdce5fa4dc7af13bac978134160ff949524d006\
         88afcfa853db96e7bd4a8dbc2e0d30d6b0ad3bcbc8d0ab2a",
    );
    let expected = [(128, expected128), (192, expected192), (256, expected256)];

    for (bits, exp) in expected {
        let mut a = av_aes_alloc();
        assert_eq!(av_aes_init(&mut a, &key, bits, 0), 0);
        let mut out = vec![0u8; 64];
        av_aes_crypt(&mut a, &mut out, &pt, 4, None, false);
        assert_eq!(out, exp, "aes-{bits} ECB");

        // ECB decrypt returns the plaintext.
        let mut ad = av_aes_alloc();
        assert_eq!(av_aes_init(&mut ad, &key, bits, 1), 0);
        let mut back = vec![0u8; 64];
        av_aes_crypt(&mut ad, &mut back, &exp, 4, None, true);
        assert_eq!(back, pt, "aes-{bits} ECB decrypt");
    }
}

#[test]
fn aes_cbc_kat_192() {
    let key = pattern(32, 7, 1);
    let pt = pattern(64, 13, 5);
    let iv = pattern(16, 11, 3);
    let expected_ct = hex(
        "c7ce6aed9a857220cc41269b61757bc3f10b90c307cbab9663f5fac3d19b615cea8319efceed3597\
         6f3a3cef06f31833ce0a0d4dcf0664498e12c21dfd560075",
    );
    let expected_iv = hex("ce0a0d4dcf0664498e12c21dfd560075");

    let mut a = av_aes_alloc();
    assert_eq!(av_aes_init(&mut a, &key, 192, 0), 0);
    let mut out = vec![0u8; 64];
    let mut iv_enc = iv.clone();
    av_aes_crypt(&mut a, &mut out, &pt, 4, Some(&mut iv_enc), false);
    assert_eq!(out, expected_ct, "aes-192 CBC ciphertext");
    assert_eq!(iv_enc, expected_iv, "aes-192 CBC chained iv");

    let mut ad = av_aes_alloc();
    assert_eq!(av_aes_init(&mut ad, &key, 192, 1), 0);
    let mut back = vec![0u8; 64];
    let mut iv_dec = iv.clone();
    av_aes_crypt(&mut ad, &mut back, &expected_ct, 4, Some(&mut iv_dec), true);
    assert_eq!(back, pt, "aes-192 CBC decrypt");
    assert_eq!(iv_dec, expected_iv, "aes-192 CBC decrypt iv");
}

#[test]
fn aes_init_return_values() {
    let key = pattern(32, 7, 1);
    let mut a = av_aes_alloc();
    assert_eq!(av_aes_init(&mut a, &key, 128, 0), 0);
    assert_eq!(av_aes_init(&mut a, &key, 100, 0), -22);
    assert_eq!(av_aes_init(&mut a, &key, 0, 0), -22);
}

#[test]
fn aes_crypt_inplace_matches() {
    let key = pattern(32, 7, 1);
    let pt = pattern(64, 13, 5);
    let mut a = av_aes_alloc();
    assert_eq!(av_aes_init(&mut a, &key, 256, 0), 0);
    let mut out = vec![0u8; 64];
    av_aes_crypt(&mut a, &mut out, &pt, 4, None, false);

    let mut b = av_aes_alloc();
    assert_eq!(av_aes_init(&mut b, &key, 256, 0), 0);
    let mut buf = pt.clone();
    av_aes_crypt_inplace(&mut b, &mut buf, 4, None, false);
    assert_eq!(buf, out);
}

#[test]
fn aes_upstream_lfg_roundtrip() {
    // libavutil/tests/aes.c "-t": CBC and ECB encrypt/decrypt round trips
    // driven by av_lfg, 10000 iterations.
    use rustmpeg_util::lfg::{av_lfg_get, av_lfg_init, AVLFG};

    let key = b"PI=3.141592654..";
    let mut ae = av_aes_alloc();
    let mut ad = av_aes_alloc();
    assert_eq!(av_aes_init(&mut ae, key, 128, 0), 0);
    assert_eq!(av_aes_init(&mut ad, key, 128, 1), 0);

    let mut prng = AVLFG::default();
    av_lfg_init(&mut prng, 1);

    let mut pt = [0u8; 32];
    let mut temp = [0u8; 32];
    let mut iv = [[0u8; 16]; 2];
    for i in 0..10000 {
        for p in pt.iter_mut() {
            *p = av_lfg_get(&mut prng) as u8;
        }
        for b in 0..16 {
            iv[0][b] = av_lfg_get(&mut prng) as u8;
            iv[1][b] = iv[0][b];
        }
        av_aes_crypt(&mut ae, &mut temp, &pt, 2, Some(&mut iv[0]), false);
        av_aes_crypt_inplace(&mut ad, &mut temp, 2, Some(&mut iv[1]), true);
        av_aes_crypt(&mut ae, &mut temp, &pt, 2, None, false);
        av_aes_crypt_inplace(&mut ad, &mut temp, 2, None, true);
        for j in 0..32 {
            assert_eq!(pt[j], temp[j], "aes lfg roundtrip i={i} j={j}");
        }
    }
}

// ---------------------------------------------------------------------------
// libavutil/cast5.c
// ---------------------------------------------------------------------------

fn cast5_keys() -> [[u8; 16]; 3] {
    [
        [
            0x01, 0x23, 0x45, 0x67, 0x12, 0x34, 0x56, 0x78, 0x23, 0x45, 0x67, 0x89, 0x34, 0x56,
            0x78, 0x9a,
        ],
        [
            0x01, 0x23, 0x45, 0x67, 0x12, 0x34, 0x56, 0x78, 0x23, 0x45, 0, 0, 0, 0, 0, 0,
        ],
        [0x01, 0x23, 0x45, 0x67, 0x12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ]
}

#[test]
fn cast5_upstream_test_vectors() {
    // C: sizeof(AVCAST5) = 2 * 17 * 4 + 4.
    assert_eq!(AV_CAST5_SIZE, 140);
    // libavutil/tests/cast5.c: RFC 2144 vectors for 128/80/40-bit keys.
    let keys = cast5_keys();
    let key_bits = [128, 80, 40];
    let pt = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef];
    let ct = [
        [0x23, 0x8b, 0x4f, 0xe5, 0x84, 0x7e, 0x44, 0xb2],
        [0xeb, 0x6a, 0x71, 0x1a, 0x2c, 0x02, 0x27, 0x1b],
        [0x7a, 0xc8, 0x16, 0xd1, 0x6e, 0x9b, 0x30, 0x2e],
    ];
    for j in 0..3 {
        let mut cs = av_cast5_alloc();
        assert_eq!(av_cast5_init(&mut cs, &keys[j], key_bits[j]), 0);
        let mut out = [0u8; 8];
        av_cast5_crypt(&cs, &mut out, &pt, 1, false);
        assert_eq!(out, ct[j], "cast5 encrypt {j}");
        let mut back = [0u8; 8];
        av_cast5_crypt(&cs, &mut back, &out, 1, true);
        assert_eq!(back, pt, "cast5 decrypt {j}");
    }
}

#[test]
fn cast5_cbc() {
    let keys = cast5_keys();
    let iv = [0xee, 0xa9, 0xd0, 0xa2, 0x49, 0xfd, 0x3b, 0xa6];
    let pt = hex("eea9d0a249fd3ba6b3436fb89d6dca92");
    let expected = hex("35d121e4b385cab2bc164e59f8ecc273");
    let expected_iv = hex("bc164e59f8ecc273");

    let mut cs = av_cast5_alloc();
    assert_eq!(av_cast5_init(&mut cs, &keys[0], 128), 0);
    let mut out = [0u8; 16];
    let mut iv_enc = iv;
    av_cast5_crypt2(&cs, &mut out, &pt, 2, Some(&mut iv_enc), false);
    assert_eq!(&out[..], &expected[..]);
    assert_eq!(&iv_enc[..], &expected_iv[..]);

    let mut back = [0u8; 16];
    let mut iv_dec = iv;
    av_cast5_crypt2(&cs, &mut back, &expected, 2, Some(&mut iv_dec), true);
    assert_eq!(&back[..], &pt[..]);
    assert_eq!(&iv_dec[..], &expected_iv[..]);
}

#[test]
fn cast5_key_size_sweep() {
    // C harness: key[i] = i*3+1, block 01..08, ECB encrypt.
    let key = pattern(16, 3, 1);
    let block = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let expected = [
        (40, hex("fc51c3c6a16f1470")),
        (48, hex("ca03ddc0c187159a")),
        (56, hex("81940a564d9a8be6")),
        (64, hex("ff95eb7b4d01568a")),
        (72, hex("644b1d2f3d95eb52")),
        (80, hex("7c98e35c32569ff4")),
        (88, hex("a967aa90b03be881")),
        (96, hex("cf401ddea2dcc88a")),
        (104, hex("0e50974722a651b6")),
        (112, hex("c19ceb4d36ef4808")),
        (120, hex("a86a0ac0771a0932")),
        (128, hex("ca20e46e206f92c2")),
    ];
    for (bits, exp) in expected {
        let mut cs = av_cast5_alloc();
        assert_eq!(av_cast5_init(&mut cs, &key, bits), 0);
        let mut out = [0u8; 8];
        av_cast5_crypt(&cs, &mut out, &block, 1, false);
        assert_eq!(&out[..], &exp[..], "cast5 key bits {bits}");
    }
}

#[test]
fn cast5_init_return_values() {
    let key = pattern(16, 3, 1);
    let mut cs = av_cast5_alloc();
    assert_eq!(av_cast5_init(&mut cs, &key, 40), 0);
    assert_eq!(av_cast5_init(&mut cs, &key, 39), -22);
    assert_eq!(av_cast5_init(&mut cs, &key, 129), -22);
    assert_eq!(av_cast5_init(&mut cs, &key, 41), -22);
}

#[test]
fn cast5_chain_one_million() {
    // libavutil/tests/cast5.c: one million double chaining steps starting
    // from the 128-bit key; rct2 is the upstream expected value.
    let keys = cast5_keys();
    let expected = [
        hex("eea9d0a249fd3ba6b3436fb89d6dca92"),
        hex("b2c95eb00c31ad7180ac05b8e83d696e"),
    ];
    let mut rpt2 = [[0u8; 16]; 2];
    rpt2[0].copy_from_slice(&keys[0]);
    rpt2[1].copy_from_slice(&keys[0]);
    let mut cs = av_cast5_alloc();
    for _ in 0..1_000_000 {
        av_cast5_init(&mut cs, &rpt2[1], 128);
        av_cast5_crypt_inplace(&cs, &mut rpt2[0], 2, false);
        av_cast5_init(&mut cs, &rpt2[0], 128);
        av_cast5_crypt_inplace(&cs, &mut rpt2[1], 2, false);
    }
    assert_eq!(&rpt2[0][..], &expected[0][..]);
    assert_eq!(&rpt2[1][..], &expected[1][..]);
}

// ---------------------------------------------------------------------------
// libavutil/rc4.c
// ---------------------------------------------------------------------------

#[test]
fn rc4_rfc6229_keystream() {
    // libavutil/tests/rc4.c: first 8 keystream bytes (src == NULL).
    let key = hex("0102030405060708090a0b0c0d0e0f10");
    let cases = [
        (40, hex("b2396305f03dc027")),
        (56, hex("293f02d47f37c9b6")),
        (64, hex("97ab8a1bf0afb961")),
        (128, hex("9ac7cc9a609d1ef7")),
    ];
    for (bits, exp) in cases {
        let mut r = av_rc4_alloc();
        assert_eq!(av_rc4_init(&mut r, &key, bits, false), 0);
        let mut out = [0u8; 8];
        av_rc4_crypt(&mut r, &mut out, None, 8, None, false);
        assert_eq!(out[..], exp[..], "rc4 {bits}-bit keystream");
    }
}

#[test]
fn rc4_long_keystream_128() {
    // C harness: 64 keystream bytes for the RFC 6229 128-bit key.
    let key = hex("0102030405060708090a0b0c0d0e0f10");
    let expected = hex(
        "9ac7cc9a609d1ef7b2932899cde41b975248c4959014126a6e8a84f11d1a9e1c\
         0b9de3e45521a0bf5b9a607bf634ccf5b514bc34bc220c8e8f33b18ad5773d7e",
    );
    let mut r = av_rc4_alloc();
    assert_eq!(av_rc4_init(&mut r, &key, 128, false), 0);
    let mut out = [0u8; 64];
    av_rc4_crypt(&mut r, &mut out, None, 64, None, false);
    assert_eq!(out[..], expected[..]);
}

#[test]
fn rc4_encrypt_decrypt_and_inplace() {
    let key = hex("0102030405");
    let pt = b"TestData";
    let expected_ct = hex("e65c1071b45cb446");

    let mut r = av_rc4_alloc();
    assert_eq!(av_rc4_init(&mut r, &key, 40, false), 0);
    let mut enc = [0u8; 8];
    av_rc4_crypt(&mut r, &mut enc, Some(pt), 8, None, false);
    assert_eq!(enc[..], expected_ct[..]);

    let mut r2 = av_rc4_alloc();
    assert_eq!(av_rc4_init(&mut r2, &key, 40, false), 0);
    let mut dec = [0u8; 8];
    av_rc4_crypt(&mut r2, &mut dec, Some(&enc), 8, None, false);
    assert_eq!(&dec[..], pt);

    // in-place round trip
    let key8 = hex("fedcba9876543210");
    let mut buf = *b"InPlace!";
    let mut r3 = av_rc4_alloc();
    assert_eq!(av_rc4_init(&mut r3, &key8, 64, false), 0);
    av_rc4_crypt_inplace(&mut r3, &mut buf, 8);
    assert_ne!(&buf, b"InPlace!");
    let mut r4 = av_rc4_alloc();
    assert_eq!(av_rc4_init(&mut r4, &key8, 64, false), 0);
    av_rc4_crypt_inplace(&mut r4, &mut buf, 8);
    assert_eq!(&buf, b"InPlace!");
}

#[test]
fn rc4_state_carries_across_calls() {
    // C keeps x/y in the context between av_rc4_crypt() calls.
    let key = hex("0102030405060708090a0b0c0d0e0f10");
    let mut r = av_rc4_alloc();
    assert_eq!(av_rc4_init(&mut r, &key, 128, false), 0);
    let mut whole = [0u8; 64];
    av_rc4_crypt(&mut r, &mut whole, None, 64, None, false);

    let mut r2 = av_rc4_alloc();
    assert_eq!(av_rc4_init(&mut r2, &key, 128, false), 0);
    let mut chunks = [0u8; 64];
    av_rc4_crypt(&mut r2, &mut chunks[..5], None, 5, None, false);
    av_rc4_crypt(&mut r2, &mut chunks[5..21], None, 16, None, false);
    av_rc4_crypt(&mut r2, &mut chunks[21..], None, 43, None, false);
    assert_eq!(whole, chunks);
}

#[test]
fn rc4_invalid_key_bits() {
    let mut r = av_rc4_alloc();
    assert_eq!(av_rc4_init(&mut r, &[0x01], 7, false), -22);
}

// ---------------------------------------------------------------------------
// libavutil/float_dsp.c
// ---------------------------------------------------------------------------

// C harness LCG inputs (raw bit patterns, reproduced exactly).
const FDSP_A: [u32; 16] = [
    0x3f391c44, 0xbf77b1b8, 0xbf1a046c, 0xbf3f4860, 0x3f7ff194, 0xbf61b408, 0x3f0b83bc,
    0x3f3994b0, 0x3f715ae4, 0x3f758a58, 0xbf7a170c, 0xbf183500, 0x3f025834, 0xbf7834a8,
    0x3f7abe5c, 0x3f402950,
];
const FDSP_B: [u32; 16] = [
    0x3f3c7ad3, 0x3f4a49b7, 0xbf1034db, 0x3f5be03f, 0xbf232fe3, 0xbf6847c7, 0x3f5d8beb,
    0xbf49a04f, 0x3f2b68f3, 0xbf1e09d7, 0xbf7ce6fb, 0x3f47a45f, 0xbf462603, 0xbf6c8fe7,
    0xbf7f460b, 0xbf76ec6f,
];
const FDSP_C: [u32; 16] = [
    0xbf0c4216, 0x3f729baa, 0x3f33e47e, 0xbf197092, 0x3f77d3e6, 0x3f42e27a, 0xbf61b04e,
    0x3f429162, 0xbf2f19b6, 0x3f601d4a, 0xbf51b01e, 0xbf572632, 0x3f6f1386, 0x3f574c1a,
    0xbf60e3ee, 0xbf042f02,
];
const FDSP_W: [u32; 16] = [
    0xbf09127d, 0xbf609701, 0xbf69c1c5, 0x3f55d6c9, 0xbf685a0d, 0x3f7b0f91, 0x3f41fb55,
    0x3f4f6159, 0xbf57c59d, 0x3f35ec21, 0xbf2ed8e5, 0xbf75cfe9, 0xbf70552d, 0x3f3a2cb1,
    0xbf695a75, 0x3f122279,
];
const FDSP_D: [u32; 32] = [
    0xbf67e984, 0x3f34c156, 0xbf6eb2f8, 0x3f756eea, 0xbf6279ac, 0xbf2c4bbe, 0x3f5671a0,
    0xbf36abd2, 0xbf170ed4, 0xbf3d2326, 0xbf1e0548, 0x3f4785ba, 0xbf4648fc, 0xbf10e78e,
    0x3f400df0, 0xbf1b9ca2, 0x3f44c824, 0xbf0538f6, 0x3f0b2b98, 0xbf1a908a, 0xbf7b2c4c,
    0x3f2bb75e, 0xbf21fe40, 0x3f200172, 0x3f661574, 0xbf4a02c6, 0xbf7b25e8, 0xbf7b8f5a,
    0x3f16239c, 0xbf59bb2e, 0xbf614290, 0x3f70da42,
];
const FDSP_E: [u32; 32] = [
    0x3f246713, 0xbf0b08bd, 0x3f14d9f7, 0x3f70d141, 0xbf35a91b, 0x3f6a8005, 0xbf38787f,
    0x3f2d5909, 0xbf372c23, 0xbf40e04d, 0xbf17e807, 0xbf02d9d1, 0x3f31102b, 0xbf6b4995,
    0xbf2d488f, 0x3f107399, 0xbf2f7533, 0x3f6adbdd, 0x3f36ba17, 0x3f594661, 0xbf427b3b,
    0xbf64b725, 0xbf365c9f, 0xbf447229, 0x3f7e4243, 0xbf21fb6d, 0x3f725027, 0x3f1d16f1,
    0x3f7aea4b, 0xbf0fc8b5, 0x3f74b4af, 0xbf1254b9,
];
const FDSP_DA: [u64; 8] = [
    0xbfeff6c42f549353, 0x3fe2f438580baa37, 0xbfec2eec732b5d5b, 0x3fe2dae05ac950bf,
    0x3fe76c14a0236863, 0xbfe796882403c847, 0xbfe24e3ca364d46b, 0xbfebc7305c5530cf,
];
const FDSP_DB: [u64; 8] = [
    0xbfe880969a3f3efd, 0xbfe7822ac5374b81, 0x3fe7f2fe7d657e45, 0xbfeb271262031b49,
    0xbfedb26672dba68d, 0x3feb68fa9a50e411, 0x3fe35ece759ed7d5, 0xbfebe7e21f5fc5d9,
];

#[test]
fn float_dsp_vector_fmul() {
    let (a, b) = (f32s(&FDSP_A), f32s(&FDSP_B));
    let mut out = [0f32; 16];
    vector_fmul(&mut out, &a, &b, 16);
    assert_eq!(
        f32bits(&out),
        [
            0x3f084992, 0xbf43b98e, 0x3ead8493, 0xbf244a79, 0xbf2326b2, 0x3f4cca70, 0x3ef179f4,
            0xbf1229f4, 0x3f219aa8, 0xbf1794d2, 0x3f771056, 0xbeed65db, 0xbec9c726, 0x3f655c10,
            0xbf7a0838, 0xbf39592c,
        ]
    );
    let (da, db) = (f64s(&FDSP_DA), f64s(&FDSP_DB));
    let mut dout = [0f64; 8];
    vector_dmul(&mut dout, &da, &db, 8);
    assert_eq!(
        f64bits(&dout),
        [
            0x3fe87984a3071b89, 0xbfdbd943f3108144, 0xbfe517bcf1d3a425, 0xbfdfff65c5cdb077,
            0xbfe5bc86e06e690f, 0xbfe43464d29fe643, 0xbfd6295fdc263b42, 0x3fe8395afd040e30,
        ]
    );
}

#[test]
fn float_dsp_scalar_kernels() {
    let (a, b) = (f32s(&FDSP_A), f32s(&FDSP_B));
    let d = f32s(&FDSP_D);

    let mut fmac = d[..16].to_vec();
    vector_fmac_scalar(&mut fmac, &a, 0.75f32, 16);
    assert_eq!(
        f32bits(&fmac),
        [
            0xbeba28a2, 0xbca07e80, 0xbfb11b24, 0x3ecbf144, 0xbe0a11f4, 0xbfaac962, 0x3f9f8a36,
            0xbe2df138, 0x3defaab8, 0xbc9f6c80, 0xbfaccb48, 0x3eaabbf4, 0xbec90daa, 0xbfa58786,
            0x3fbe0e5a, 0xbd37da60,
        ]
    );

    let (da, db) = (f64s(&FDSP_DA), f64s(&FDSP_DB));
    let mut dmac = da.clone();
    vector_dmac_scalar(&mut dmac, &db, 0.75f64, 8);
    assert_eq!(
        f64bits(&dmac),
        [
            0xbff92b9a91820148, 0x3fa5298442231960, 0xbfd4715b2a3e7d4e, 0xbfa826d6eb903b80,
            0x3fa2647c9feab790, 0xbfb83e618238e9d0, 0xbfbe390e596d9458, 0xbff85a8cf9ee8299,
        ]
    );

    let mut fmulc = [0f32; 16];
    vector_fmul_scalar(&mut fmulc, &a, -0.5f32, 16);
    assert_eq!(
        f32bits(&fmulc),
        [
            0xbeb91c44, 0x3ef7b1b8, 0x3e9a046c, 0x3ebf4860, 0xbefff194, 0x3ee1b408, 0xbe8b83bc,
            0xbeb994b0, 0xbef15ae4, 0xbef58a58, 0x3efa170c, 0x3e983500, 0xbe825834, 0x3ef834a8,
            0xbefabe5c, 0xbec02950,
        ]
    );

    let mut dmulc = [0f64; 8];
    vector_dmul_scalar(&mut dmulc, &da, -0.5f64, 8);
    assert_eq!(
        f64bits(&dmulc),
        [
            0x3fdff6c42f549353, 0xbfd2f438580baa37, 0x3fdc2eec732b5d5b, 0xbfd2dae05ac950bf,
            0xbfd76c14a0236863, 0x3fd796882403c847, 0x3fd24e3ca364d46b, 0x3fdbc7305c5530cf,
        ]
    );
    // keep b used
    assert_eq!(b[0].to_bits(), FDSP_B[0]);
}

#[test]
fn float_dsp_window_add_reverse() {
    let (a, b, c, w) = (f32s(&FDSP_A), f32s(&FDSP_B), f32s(&FDSP_C), f32s(&FDSP_W));
    let d = f32s(&FDSP_D);
    let e = f32s(&FDSP_E);

    let mut win = [0f32; 16];
    vector_fmul_window(&mut win, &d, &e, &w, 8);
    assert_eq!(
        f32bits(&win),
        [
            0xbe1e44f6, 0xbfa34d0a, 0x3e222140, 0xbe9d570e, 0x3fda045c, 0xbde26a68, 0x3f80df1c,
            0x3da64b98, 0xbf8f45ef, 0x3e7ec31a, 0xbf875180, 0xbdcd6f50, 0x3fbbc717, 0x3fc23fc2,
            0x3d193100, 0x3f5f20d6,
        ]
    );

    let mut add = [0f32; 16];
    vector_fmul_add(&mut add, &a, &b, &c, 16);
    assert_eq!(
        f32bits(&add),
        [
            0xbc7e2100, 0x3e3b8870, 0x3f855364, 0xbf9edd86, 0x3ea95a68, 0x3fc7d675, 0xbed1e6a8,
            0x3e419db8, 0xbd57f0e0, 0x3e9110f0, 0x3e1580e0, 0xbfa6ec90, 0x3f0a2ff3, 0x3fde5415,
            0xbfed7613, 0xbf9ec417,
        ]
    );

    let mut rev = [0f32; 16];
    vector_fmul_reverse(&mut rev, &a, &d, 16);
    assert_eq!(
        f32bits(&rev),
        [
            0xbee10abf, 0xbf39d2c6, 0x3eae5b98, 0x3f142883, 0x3f477a7d, 0x3f0b51c5, 0xbece26d3,
            0xbedb02e7, 0xbf2c389c, 0x3f4daea1, 0x3f28517a, 0x3f06a721, 0x3ef9edc6, 0x3f676e79,
            0x3f310b36, 0xbf2e1490,
        ]
    );
}

#[test]
fn float_dsp_butterflies_and_scalarproduct() {
    let a = f32s(&FDSP_A);
    let b = f32s(&FDSP_B);
    let mut v1 = a.clone();
    let mut v2 = b.clone();
    butterflies_float(&mut v1, &mut v2, 16);
    assert_eq!(
        f32bits(&v1),
        [
            0x3fbacb8c, 0xbe35a004, 0xbf951ca4, 0x3de4bef8, 0x3eb98362, 0xbfe4fde8, 0x3fb487d4,
            0xbd805cf8, 0x3fce61ec, 0x3eaf0102, 0xbffb7f04, 0x3e3dbd7c, 0xbe879b9e, 0xbff26248,
            0xbc90f5e0, 0xbe5b0c7c,
        ]
    );
    assert_eq!(
        f32bits(&v2),
        [
            0xbc57a3c0, 0xbfe0fdb8, 0xbd1cf910, 0xbfcd9450, 0x3fd190bc, 0x3cd277e0, 0xbea4105e,
            0x3fc19a80, 0x3e8be3e2, 0x3fc9ca18, 0x3c33fbc0, 0xbfafecb0, 0x3fa43f1c, 0xbd3a4c10,
            0x3ffd0234, 0x3fdb8ae0,
        ]
    );

    let spf = ff_scalarproduct_float_c(&a, &b, 16);
    assert_eq!(spf.to_bits(), 0xbf90a388);
    let spd = ff_scalarproduct_double_c(&f64s(&FDSP_DA), &f64s(&FDSP_DB), 8);
    assert_eq!(spd.to_bits(), 0xbffbab66e7ac801e);
}

#[test]
fn float_dsp_context_dispatches_to_c_kernels() {
    let fdsp = avpriv_float_dsp_alloc(1);
    let (a, b) = (f32s(&FDSP_A), f32s(&FDSP_B));
    let mut out = [0f32; 16];
    (fdsp.vector_fmul)(&mut out, &a, &b, 16);
    let mut direct = [0f32; 16];
    vector_fmul(&mut direct, &a, &b, 16);
    assert_eq!(out, direct);

    let da = f64s(&FDSP_DA);
    let db = f64s(&FDSP_DB);
    assert_eq!(
        (fdsp.scalarproduct_double)(&da, &db, 8).to_bits(),
        0xbffbab66e7ac801e
    );
    assert_eq!(
        (fdsp.scalarproduct_float)(&a, &b, 16).to_bits(),
        0xbf90a388
    );
}
