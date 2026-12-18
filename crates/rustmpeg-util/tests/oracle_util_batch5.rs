//! Oracle batch 5 for the `libavutil/lfg.c`, `tea.c`, `xtea.c` and
//! `twofish.c` ports (release/9.1).
//!
//! Oracle sources:
//! * `libavutil/tests/{lfg,tea,xtea,twofish}.c` (release/9.1) for the
//!   upstream test vectors and the LFG statistical harness.
//! * A C harness linked against the unmodified upstream `libavutil.a`
//!   (built from the release/9.1 checkout with gcc) for the exact LFG
//!   word sequences, the Box-Muller doubles (`%.17g`), the `init_from_data`
//!   state and the CBC ciphertexts (the upstream unit tests only
//!   round-trip CBC without fixed expectations).
//!
//! No ffmpeg CLI option routes TEA/XTEA/Twofish or AVLFG through the command
//! line, so the compiled upstream test/harness binaries are the oracle.

use rustmpeg_util::averror;
use rustmpeg_util::lfg::*;
use rustmpeg_util::tea::*;
use rustmpeg_util::twofish::*;
use rustmpeg_util::xtea::*;

fn hex(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

// ---------------------------------------------------------------------------
// libavutil/lfg.c
// ---------------------------------------------------------------------------

#[test]
fn lfg_get_sequence_matches_c() {
    // Upstream av_lfg_init(0xdeadbeef) followed by 16 av_lfg_get(), captured
    // from the C harness linked against release/9.1 libavutil.
    let expected: [u32; 16] = [
        0xA89688CC, 0xCF4EB0F3, 0xDF461DEE, 0xA734E989, 0x24592A9F, 0xC475EBBE, 0x7145FB00,
        0x66A1F6A2, 0x49981774, 0xF057B24B, 0x6003FF6E, 0x65241A22, 0x55F2E506, 0x633BF13F,
        0x97E77B64, 0x0C82BC09,
    ];
    let mut c = AVLFG::default();
    av_lfg_init(&mut c, 0xdeadbeef);
    assert_eq!(c.index, 0);
    for (i, &e) in expected.iter().enumerate() {
        assert_eq!(av_lfg_get(&mut c), e, "av_lfg_get #{i}");
    }
    assert_eq!(c.index, 16);
}

#[test]
fn lfg_mlfg_sequence_matches_c() {
    // av_lfg_init(42) then 8 av_mlfg_get(), C harness.
    let expected: [u32; 8] = [
        0xDD991A9E, 0xFB6D45F3, 0x82AAD75C, 0xFF0AF35E, 0x68A327F9, 0x008C6273, 0x1ADDED8A,
        0xE0A8F34E,
    ];
    let mut c = AVLFG::default();
    av_lfg_init(&mut c, 42);
    for (i, &e) in expected.iter().enumerate() {
        assert_eq!(av_mlfg_get(&mut c), e, "av_mlfg_get #{i}");
    }
}

#[test]
fn lfg_bmg_matches_c() {
    // av_lfg_init(42) then av_bmg_get(), doubles printed with %.17g by the
    // C harness (17 significant digits round-trip an IEEE double).
    let expected: [(f64, f64); 4] = [
        (-0.11348190810641719, 0.64127235097005975),
        (0.89929378003600691, 1.2058915021381689),
        (-0.16657016285839552, -0.34462815705293626),
        (-0.55922303344548596, -0.026426219956605955),
    ];
    let mut c = AVLFG::default();
    av_lfg_init(&mut c, 42);
    for (i, &(e0, e1)) in expected.iter().enumerate() {
        let mut out = [0.0f64; 2];
        av_bmg_get(&mut c, &mut out);
        assert_eq!(out[0], e0, "bmg #{i} first");
        assert_eq!(out[1], e1, "bmg #{i} second");
    }
}

#[test]
fn lfg_init_from_data_matches_c() {
    // 37-byte pattern data[i] = i*7+3; C harness: init_from_data returns 0,
    // then eight av_lfg_get().
    let data: Vec<u8> = (0..37u32).map(|i| (i * 7 + 3) as u8).collect();
    let expected: [u32; 8] = [
        0xF1972E48, 0xC523A14A, 0xC523A14A, 0x245FB60D, 0xF30E0D0B, 0xF30E0D0B, 0x8584E704,
        0x8584E704,
    ];
    let mut c = AVLFG::default();
    assert_eq!(av_lfg_init_from_data(&mut c, &data), 0);
    assert_eq!(c.index, 0);
    for (i, &e) in expected.iter().enumerate() {
        assert_eq!(av_lfg_get(&mut c), e, "from_data get #{i}");
    }
}

#[test]
fn lfg_init_from_data_empty_and_oversized() {
    // Empty input: every segment is the running crc 1 (C harness: s0=s63=1,
    // index 0).
    let mut c = AVLFG::default();
    av_lfg_init(&mut c, 123);
    assert_eq!(av_lfg_init_from_data(&mut c, &[]), 0);
    assert_eq!(c.index, 0);
    assert!(c.state.iter().all(|&s| s == 1));

    // length > UINT_MAX/128 is rejected with AVERROR(EINVAL) before
    // touching the state.
    let big = vec![0u8; (u32::MAX / 128) as usize + 1];
    let mut c = AVLFG::default();
    av_lfg_init(&mut c, 7);
    let before = c.clone();
    assert_eq!(av_lfg_init_from_data(&mut c, &big), averror(22));
    assert_eq!(c, before);
}

#[test]
fn lfg_upstream_test_final_value() {
    // libavutil/tests/lfg.c: 10000 * 624 av_lfg_get() from 0xdeadbeef,
    // accumulated in a C int; printed "final value:C187450".
    let mut c = AVLFG::default();
    av_lfg_init(&mut c, 0xdeadbeef);
    let mut x = 0u32;
    for _ in 0..10000 {
        for _ in 0..624 {
            x = x.wrapping_add(av_lfg_get(&mut c));
        }
    }
    assert_eq!(x, 0xC187450);
}

#[test]
fn lfg_upstream_test_bmg_statistics() {
    // libavutil/tests/lfg.c BMG section, summary lines of the C run:
    // sample mean 1000.303825, sample stddev 53.233584, z-score 0.181279.
    let mut c = AVLFG::default();
    av_lfg_init(&mut c, 42);
    let mut prn = [0.0f64; 1000];
    let mut samp_mean = 0.0f64;
    let mut samp_stddev = 0.0f64;
    let mut i = 0;
    while i < 1000 {
        let mut out = [0.0f64; 2];
        av_bmg_get(&mut c, &mut out);
        prn[i] = out[0] * 53.0 + 1000.0;
        prn[i + 1] = out[1] * 53.0 + 1000.0;
        samp_mean += prn[i] + prn[i + 1];
        samp_stddev += prn[i] * prn[i] + prn[i + 1] * prn[i + 1];
        i += 2;
    }
    samp_mean /= 1000.0;
    samp_stddev /= 999.0;
    samp_stddev -= (1000.0 / 999.0) * samp_mean * samp_mean;
    samp_stddev = samp_stddev.sqrt();
    let z = (1000.0 - samp_mean) / (53.0 / 1000.0f64.sqrt());

    assert!((samp_mean - 1000.303825).abs() < 2e-6, "mean {samp_mean}");
    assert!((samp_stddev - 53.233584).abs() < 2e-6, "stddev {samp_stddev}");
    // The C test prints abs(Z) ("z-score : 0.181279").
    assert!((z.abs() - 0.181279).abs() < 2e-6, "z {z}");
}

// ---------------------------------------------------------------------------
// libavutil/tea.c
// ---------------------------------------------------------------------------

const TEA_KEY_A: [u8; 16] = [0; 16];
const TEA_KEY_B: [u8; 16] = [
    0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF,
];

#[test]
fn tea_upstream_vectors() {
    // libavutil/tests/tea.c (TeaCrypt reference vectors), 64 rounds.
    let keys: [[u8; 16]; 4] = [TEA_KEY_A, TEA_KEY_A, TEA_KEY_B, TEA_KEY_B];
    let pt: [[u8; 8]; 4] = [
        [0x00; 8],
        [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08],
        [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08],
        [0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF],
    ];
    let ct: [[u8; 8]; 4] = [
        [0x41, 0xEA, 0x3A, 0x0A, 0x94, 0xBA, 0xA9, 0x40],
        [0x6A, 0x2F, 0x9C, 0xF3, 0xFC, 0xCF, 0x3C, 0x55],
        [0xDE, 0xB1, 0xC0, 0xA2, 0x7E, 0x74, 0x5D, 0xB3],
        [0x12, 0x6C, 0x6B, 0x92, 0xC0, 0x65, 0x3A, 0x3E],
    ];

    let mut ctx = av_tea_alloc();
    for i in 0..4 {
        av_tea_init(&mut ctx, &keys[i], 64);
        let mut buf = [0u8; 8];
        av_tea_crypt(&ctx, &mut buf, &pt[i], 1, None, false);
        assert_eq!(buf, ct[i], "tea encrypt #{i}");
        let mut pl = [0u8; 8];
        av_tea_crypt(&ctx, &mut pl, &ct[i], 1, None, true);
        assert_eq!(pl, pt[i], "tea decrypt #{i}");
    }
}

fn tea_src() -> [u8; 32] {
    let mut src = [0u8; 32];
    src[..30].copy_from_slice(b"HelloWorldHelloWorldHelloWorld");
    src
}

fn tea_key() -> [u8; 16] {
    let mut k = [0u8; 16];
    for (i, b) in k.iter_mut().enumerate() {
        *b = i as u8;
    }
    k
}

#[test]
fn tea_cbc_matches_c() {
    // C harness: key 00..0f, iv "HALLO123", 4 blocks of tea_src().
    let src = tea_src();
    let key = tea_key();
    let mut ctx = av_tea_alloc();
    av_tea_init(&mut ctx, &key, 64);

    let mut iv = *b"HALLO123";
    let mut ct = [0u8; 32];
    av_tea_crypt(&ctx, &mut ct, &src, 4, Some(&mut iv), false);
    assert_eq!(
        ct.to_vec(),
        hex("7f46cf1e90b9a8ca6aa10b87655ccc2d916166856b8274c90b827f2aad1a5c86")
    );
    assert_eq!(iv.to_vec(), hex("0b827f2aad1a5c86"));

    let mut iv2 = *b"HALLO123";
    let mut pl = [0u8; 32];
    av_tea_crypt(&ctx, &mut pl, &ct, 4, Some(&mut iv2), true);
    assert_eq!(pl, src);

    // In-place decrypt (C allows dst == src).
    let mut buf = ct;
    let mut iv3 = *b"HALLO123";
    av_tea_crypt_inplace(&ctx, &mut buf, 4, Some(&mut iv3), true);
    assert_eq!(buf, src);
    assert_eq!(iv3, iv);
}

#[test]
fn tea_rounds_32_matches_c() {
    // C harness: same input with rounds=32 (sum starts at delta * 16).
    let src = tea_src();
    let key = tea_key();
    let mut ctx = av_tea_alloc();
    av_tea_init(&mut ctx, &key, 32);
    let mut iv = *b"HALLO123";
    let mut ct = [0u8; 32];
    av_tea_crypt(&ctx, &mut ct, &src, 4, Some(&mut iv), false);
    assert_eq!(
        ct.to_vec(),
        hex("6b247022f31e6d3c3f183456c1c5c80e11ca40b03f28b130d2639b766b9396cc")
    );
}

// ---------------------------------------------------------------------------
// libavutil/xtea.c
// ---------------------------------------------------------------------------

#[test]
fn xtea_upstream_vectors() {
    // libavutil/tests/xtea.c: six big-endian cases.
    let key = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
        0x0f,
    ];
    let zero_key = [0u8; 16];
    let keys: [[u8; 16]; 6] = [key, key, key, zero_key, zero_key, zero_key];
    let pt: [[u8; 8]; 6] = [
        [0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48],
        [0x41; 8],
        [0x5a, 0x5b, 0x6e, 0x27, 0x89, 0x48, 0xd7, 0x7f],
        [0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48],
        [0x41; 8],
        [0x70, 0xe1, 0x22, 0x5d, 0x6e, 0x4e, 0x76, 0x55],
    ];
    let ct: [[u8; 8]; 6] = [
        [0x49, 0x7d, 0xf3, 0xd0, 0x72, 0x61, 0x2c, 0xb5],
        [0xe7, 0x8f, 0x2d, 0x13, 0x74, 0x43, 0x41, 0xd8],
        [0x41; 8],
        [0xa0, 0x39, 0x05, 0x89, 0xf8, 0xb8, 0xef, 0xa5],
        [0xed, 0x23, 0x37, 0x5a, 0x82, 0x1a, 0x8c, 0x2d],
        [0x41; 8],
    ];

    let mut ctx = av_xtea_alloc();
    for i in 0..6 {
        av_xtea_init(&mut ctx, &keys[i]);
        let mut buf = [0u8; 8];
        av_xtea_crypt(&ctx, &mut buf, &pt[i], 1, None, false);
        assert_eq!(buf, ct[i], "xtea encrypt #{i}");
        let mut pl = [0u8; 8];
        av_xtea_crypt(&ctx, &mut pl, &ct[i], 1, None, true);
        assert_eq!(pl, pt[i], "xtea decrypt #{i}");
    }
}

#[test]
fn xtea_le_upstream_vectors() {
    // libavutil/tests/xtea.c little-endian cases: key and blocks are the
    // big-endian vectors with every 32-bit word byte-swapped.
    let key = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
        0x0f,
    ];
    let zero_key = [0u8; 16];
    let keys: [[u8; 16]; 6] = [key, key, key, zero_key, zero_key, zero_key];
    let pt: [[u8; 8]; 6] = [
        [0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48],
        [0x41; 8],
        [0x5a, 0x5b, 0x6e, 0x27, 0x89, 0x48, 0xd7, 0x7f],
        [0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48],
        [0x41; 8],
        [0x70, 0xe1, 0x22, 0x5d, 0x6e, 0x4e, 0x76, 0x55],
    ];
    let ct: [[u8; 8]; 6] = [
        [0x49, 0x7d, 0xf3, 0xd0, 0x72, 0x61, 0x2c, 0xb5],
        [0xe7, 0x8f, 0x2d, 0x13, 0x74, 0x43, 0x41, 0xd8],
        [0x41; 8],
        [0xa0, 0x39, 0x05, 0x89, 0xf8, 0xb8, 0xef, 0xa5],
        [0xed, 0x23, 0x37, 0x5a, 0x82, 0x1a, 0x8c, 0x2d],
        [0x41; 8],
    ];

    fn swap_words(b: &[u8]) -> Vec<u8> {
        let mut out = b.to_vec();
        for w in out.chunks_exact_mut(4) {
            w.reverse();
        }
        out
    }

    let mut ctx = av_xtea_alloc();
    for i in 0..6 {
        let k = swap_words(&keys[i]);
        av_xtea_le_init(&mut ctx, &k);
        let p = swap_words(&pt[i]);
        let c = swap_words(&ct[i]);
        let mut buf = [0u8; 8];
        av_xtea_le_crypt(&ctx, &mut buf, &p, 1, None, false);
        assert_eq!(buf, c[..], "xtea-le encrypt #{i}");
        let mut pl = [0u8; 8];
        av_xtea_le_crypt(&ctx, &mut pl, &c, 1, None, true);
        assert_eq!(pl, p[..], "xtea-le decrypt #{i}");
    }
}

#[test]
fn xtea_cbc_matches_c() {
    // C harness: key 00..0f (big-endian init), iv "HALLO123", 4 blocks.
    let src = tea_src();
    let key = tea_key();
    let mut ctx = av_xtea_alloc();
    av_xtea_init(&mut ctx, &key);

    let mut iv = *b"HALLO123";
    let mut ct = [0u8; 32];
    av_xtea_crypt(&ctx, &mut ct, &src, 4, Some(&mut iv), false);
    assert_eq!(
        ct.to_vec(),
        hex("1f890f9c2f9f4c611bcaecd840a62a931b8bc0ce8ec4f7b433000a7df0fad867")
    );
    assert_eq!(iv.to_vec(), hex("33000a7df0fad867"));

    let mut iv2 = *b"HALLO123";
    let mut pl = [0u8; 32];
    av_xtea_crypt(&ctx, &mut pl, &ct, 4, Some(&mut iv2), true);
    assert_eq!(pl, src);

    let mut buf = ct;
    let mut iv3 = *b"HALLO123";
    av_xtea_crypt_inplace(&ctx, &mut buf, 4, Some(&mut iv3), true);
    assert_eq!(buf, src);
    assert_eq!(iv3, iv);
}

#[test]
fn xtea_le_cbc_matches_c() {
    // C harness: key word-swapped and av_xtea_le_init, iv "HALLO123".
    let src = tea_src();
    let mut key = tea_key();
    for w in key.chunks_exact_mut(4) {
        w.reverse();
    }
    let mut ctx = av_xtea_alloc();
    av_xtea_le_init(&mut ctx, &key);

    let mut iv = *b"HALLO123";
    let mut ct = [0u8; 32];
    av_xtea_le_crypt(&ctx, &mut ct, &src, 4, Some(&mut iv), false);
    assert_eq!(
        ct.to_vec(),
        hex("7b8e79481368145db62bf1e42cccd6ead477eb12267815e20bd8e79df0880671")
    );

    let mut iv2 = *b"HALLO123";
    let mut pl = [0u8; 32];
    av_xtea_le_crypt(&ctx, &mut pl, &ct, 4, Some(&mut iv2), true);
    assert_eq!(pl, src);
}

// ---------------------------------------------------------------------------
// libavutil/twofish.c
// ---------------------------------------------------------------------------

const TF_KEY: [u8; 32] = [
    0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10,
    0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
];

const TF_RCT: [[u8; 16]; 6] = [
    [
        0x9f, 0x58, 0x9f, 0x5c, 0xf6, 0x12, 0x2c, 0x32, 0xb6, 0xbf, 0xec, 0x2f, 0x2a, 0xe8, 0xc3,
        0x5a,
    ],
    [
        0xcf, 0xd1, 0xd2, 0xe5, 0xa9, 0xbe, 0x9c, 0xdf, 0x50, 0x1f, 0x13, 0xb8, 0x92, 0xbd, 0x22,
        0x48,
    ],
    [
        0x37, 0x52, 0x7b, 0xe0, 0x05, 0x23, 0x34, 0xb8, 0x9f, 0x0c, 0xfc, 0xca, 0xe8, 0x7c, 0xfa,
        0x20,
    ],
    [
        0x5d, 0x9d, 0x4e, 0xef, 0xfa, 0x91, 0x51, 0x57, 0x55, 0x24, 0xf1, 0x15, 0x81, 0x5a, 0x12,
        0xe0,
    ],
    [
        0xe7, 0x54, 0x49, 0x21, 0x2b, 0xee, 0xf9, 0xf4, 0xa3, 0x90, 0xbd, 0x86, 0x0a, 0x64, 0x09,
        0x41,
    ],
    [
        0x37, 0xfe, 0x26, 0xff, 0x1c, 0xf6, 0x61, 0x75, 0xf5, 0xdd, 0xf4, 0xc3, 0x3b, 0x97, 0xa2,
        0x05,
    ],
];

#[test]
fn twofish_upstream_vectors() {
    // libavutil/tests/twofish.c: rct[1] and rct[2] for 192/256-bit keys.
    let kbits = [128, 192, 256];
    let mut cs = av_twofish_alloc();
    for j in 1..3 {
        assert_eq!(av_twofish_init(&mut cs, &TF_KEY, kbits[j]), 0);
        let mut temp = [0u8; 16];
        av_twofish_crypt(&cs, &mut temp, &[0u8; 16], 1, None, false);
        assert_eq!(temp, TF_RCT[j], "twofish encrypt {}", kbits[j]);
        let mut temp = [0u8; 16];
        av_twofish_crypt(&cs, &mut temp, &TF_RCT[j], 1, None, true);
        assert_eq!(temp, [0u8; 16], "twofish decrypt {}", kbits[j]);
    }
}

#[test]
fn twofish_upstream_monte_carlo() {
    // libavutil/tests/twofish.c: the 49-step encrypt/rekey/decrypt chain.
    let kbits = [128, 192, 256];
    let mut cs = av_twofish_alloc();
    for j in 0..3 {
        let mut key = [0u8; 32];
        let mut rpt = [0u8; 32];
        for _ in 1..50 {
            av_twofish_init(&mut cs, &key, kbits[j]);
            let mut temp = [0u8; 16];
            av_twofish_crypt(&cs, &mut temp, &rpt, 1, None, false);
            let n = ((kbits[j] - 128) >> 3) as usize;
            let old_key: [u8; 16] = key[..16].try_into().unwrap();
            key[16..16 + n].copy_from_slice(&old_key[..n]);
            key[..16].copy_from_slice(&rpt[..16]);
            rpt[..16].copy_from_slice(&temp);
            av_twofish_crypt_inplace(&mut cs, &mut temp, 1, None, true);
            assert_eq!(temp, key[..16], "twofish chain {}", kbits[j]);
        }
        assert_eq!(rpt[..16], TF_RCT[3 + j], "twofish chain result {}", kbits[j]);
    }
}

#[test]
fn twofish_cbc_matches_c() {
    // C harness: key32[i] = i*7+1, two zero blocks, iv "HALLO123HALLO123".
    let mut key32 = [0u8; 32];
    for (i, b) in key32.iter_mut().enumerate() {
        *b = (i * 7 + 1) as u8;
    }
    let zero = [0u8; 32];
    let mut cs = av_twofish_alloc();

    let cases: [(i32, &str); 3] = [
        (128, "c9c53b5715103af2ecd61bd325efcce5da8bcbc417c26563bab5ca3a8adc3067"),
        (192, "94a900df68c3115b0eabdd52c833fc6c88ffc1ccd357e63b4538be3a1be67ad6"),
        (256, "04b89bf821d84da5b0b91ae2e0d26feb6d9395adccd8c7bb3937ceff9d54cded"),
    ];
    for (bits, expected) in cases {
        assert_eq!(av_twofish_init(&mut cs, &key32, bits), 0);
        let mut iv = *b"HALLO123HALLO123";
        let mut ct = [0u8; 32];
        av_twofish_crypt(&cs, &mut ct, &zero, 2, Some(&mut iv), false);
        assert_eq!(ct.to_vec(), hex(expected), "twofish CBC {bits}");
        if bits == 256 {
            assert_eq!(iv.to_vec(), hex("6d9395adccd8c7bb3937ceff9d54cded"));
        }
        let mut iv2 = *b"HALLO123HALLO123";
        let mut pl = [0u8; 32];
        av_twofish_crypt(&cs, &mut pl, &ct, 2, Some(&mut iv2), true);
        assert_eq!(pl, zero, "twofish CBC round trip {bits}");

        let mut buf = ct;
        let mut iv3 = *b"HALLO123HALLO123";
        av_twofish_crypt_inplace(&mut cs, &mut buf, 2, Some(&mut iv3), true);
        assert_eq!(buf, zero, "twofish CBC in-place {bits}");
    }
}

#[test]
fn twofish_init_return_conventions() {
    // C: negative key_bits -> AVERROR(EINVAL); non 128/192/256 -> 1.
    let mut cs = av_twofish_alloc();
    assert_eq!(av_twofish_init(&mut cs, &TF_KEY, -1), averror(22));
    assert_eq!(av_twofish_init(&mut cs, &TF_KEY, 0), 1);
    assert_eq!(av_twofish_init(&mut cs, &TF_KEY, 129), 1);
    assert_eq!(av_twofish_init(&mut cs, &TF_KEY, 128), 0);
    assert_eq!(av_twofish_init(&mut cs, &TF_KEY, 192), 0);
    assert_eq!(av_twofish_init(&mut cs, &TF_KEY, 256), 0);
    assert_eq!(av_twofish_init(&mut cs, &TF_KEY, 512), 1);
}
