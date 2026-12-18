//! Oracle batch 4 for the `libavutil/buffer.c`, `blowfish.c`, `camellia.c`
//! and `des.c` ports (release/9.1).
//!
//! The ffmpeg CLI exposes none of these primitives directly (no muxer/demuxer
//! option routes DES/Blowfish/Camellia through the command line), so the
//! oracle here is the upstream test suite itself: every expected value below
//! is taken verbatim from `libavutil/tests/{buffer,des,blowfish,camellia}.c`
//! (release/9.1), which in turn checks the published Blowfish vectors and
//! RFC 3713 Camellia vectors. The DES Monte-Carlo chains and the Blowfish
//! CBC/in-place cases reproduce the C programs' exact aliasing (destination
//! written one/two blocks ahead of the source) through per-block calls.

use std::any::Any;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use rustmpeg_util::av_max_alloc;
use rustmpeg_util::blowfish::*;
use rustmpeg_util::buffer::*;
use rustmpeg_util::camellia::*;
use rustmpeg_util::des::*;

// `av_max_alloc` is process-global (like upstream), so the buffer tests that
// allocate through it are serialized.
static MEM_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    MEM_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// libavutil/buffer.c
// ---------------------------------------------------------------------------

static CUSTOM_FREE_CALLED: AtomicBool = AtomicBool::new(false);

fn custom_free(_opaque: Option<&mut (dyn Any + Send + Sync)>, data: Vec<u8>) {
    CUSTOM_FREE_CALLED.store(true, Ordering::SeqCst);
    drop(data);
}

#[test]
fn buffer_alloc_observables() {
    let _g = lock();
    // av_buffer_alloc(64): size=64, writable, refcount 1
    let mut buf = Some(av_buffer_alloc(64).expect("av_buffer_alloc(64)"));
    assert_eq!(buf.as_ref().unwrap().size(), 64);
    assert!(av_buffer_is_writable(buf.as_ref().unwrap()));
    assert_eq!(av_buffer_get_ref_count(buf.as_ref().unwrap()), 1);
    av_buffer_unref(&mut buf);
    assert!(buf.is_none(), "after unref the reference is null");

    // av_buffer_allocz(16) is zeroed
    let buf = av_buffer_allocz(16).expect("av_buffer_allocz(16)");
    assert_eq!(buf.size(), 16);
    assert!(buf.data().iter().all(|&b| b == 0));
}

#[test]
fn buffer_create_custom_free_and_readonly() {
    let _g = lock();
    CUSTOM_FREE_CALLED.store(false, Ordering::SeqCst);
    let mut buf = Some(
        av_buffer_create(vec![0u8; 32], Some(custom_free), None, 0).expect("av_buffer_create"),
    );
    assert_eq!(buf.as_ref().unwrap().size(), 32);
    assert!(av_buffer_get_opaque(buf.as_ref().unwrap()).is_none());
    av_buffer_unref(&mut buf);
    assert!(
        CUSTOM_FREE_CALLED.load(Ordering::SeqCst),
        "custom_free called"
    );

    // AV_BUFFER_FLAG_READONLY: never writable even with one reference
    let mut buf = Some(
        av_buffer_create(
            vec![0u8; 16],
            Some(custom_free),
            None,
            AV_BUFFER_FLAG_READONLY,
        )
        .expect("av_buffer_create readonly"),
    );
    assert!(!av_buffer_is_writable(buf.as_ref().unwrap()));
    assert_eq!(av_buffer_get_ref_count(buf.as_ref().unwrap()), 1);
    av_buffer_unref(&mut buf);
}

#[test]
fn buffer_ref_refcount() {
    let _g = lock();
    let mut buf = av_buffer_alloc(32).expect("alloc");
    buf.data_mut().expect("unique")[0] = 0xAB;

    let buf2 = av_buffer_ref(&buf).expect("av_buffer_ref");
    assert_eq!(av_buffer_get_ref_count(&buf), 2);
    assert_eq!(buf2.data()[0], 0xAB, "shared data");
    assert!(!av_buffer_is_writable(&buf));

    drop(buf2); // C: av_buffer_unref(&buf2)
    assert_eq!(av_buffer_get_ref_count(&buf), 1);
    assert!(av_buffer_is_writable(&buf));
}

#[test]
fn buffer_make_writable() {
    let _g = lock();
    let mut buf = av_buffer_alloc(16).expect("alloc");
    buf.data_mut().expect("unique")[0] = 0xCD;

    let mut buf2 = av_buffer_ref(&buf).expect("ref");
    assert_eq!(av_buffer_make_writable(&mut buf2), 0);
    assert_eq!(buf2.data()[0], 0xCD, "data preserved");
    assert!(av_buffer_is_writable(&buf2), "now writable");
    assert_eq!(buf.data()[0], 0xCD, "original still valid");
    assert_eq!(av_buffer_get_ref_count(&buf), 1);

    // A read-only sole reference is detached too.
    let mut ro = av_buffer_create(vec![7u8; 4], None, None, AV_BUFFER_FLAG_READONLY).expect("ro");
    assert_eq!(av_buffer_make_writable(&mut ro), 0);
    assert!(av_buffer_is_writable(&ro));
    assert_eq!(ro.data(), &[7u8; 4]);
}

#[test]
fn buffer_realloc() {
    let _g = lock();
    let mut buf = Some(av_buffer_alloc(16).expect("alloc"));
    for b in buf.as_mut().unwrap().data_mut().expect("unique") {
        *b = 0xEF;
    }
    assert_eq!(av_buffer_realloc(&mut buf, 32), 0);
    let buf_ref = buf.as_ref().unwrap();
    assert_eq!(buf_ref.size(), 32);
    assert_eq!(buf_ref.data()[0], 0xEF, "data preserved");
    assert!(buf_ref.data()[16..].iter().all(|&b| b == 0));
    av_buffer_unref(&mut buf);

    // realloc from NULL
    let mut buf: Option<AVBufferRef> = None;
    assert_eq!(av_buffer_realloc(&mut buf, 8), 0);
    assert_eq!(buf.as_ref().unwrap().size(), 8);
    // the new buffer is reallocatable and sole-owned: shrink reuses it
    let ptr = buf.as_ref().unwrap().data().as_ptr() as usize;
    assert_eq!(av_buffer_realloc(&mut buf, 4), 0);
    assert_eq!(buf.as_ref().unwrap().size(), 4);
    assert_eq!(buf.as_ref().unwrap().data().as_ptr() as usize, ptr);
    av_buffer_unref(&mut buf);
}

#[test]
fn buffer_replace() {
    let _g = lock();
    let mut buf = Some(av_buffer_alloc(8).expect("alloc"));
    let mut buf2 = Some(av_buffer_alloc(8).expect("alloc"));
    buf.as_mut().unwrap().data_mut().expect("unique")[0] = 0x11;
    buf2.as_mut().unwrap().data_mut().expect("unique")[0] = 0x22;

    assert_eq!(av_buffer_replace(&mut buf, buf2.as_ref()), 0);
    assert_eq!(buf.as_ref().unwrap().data()[0], 0x22);
    assert_eq!(av_buffer_get_ref_count(buf2.as_ref().unwrap()), 2);

    av_buffer_unref(&mut buf);
    av_buffer_unref(&mut buf2);

    // replace with NULL
    let mut buf = Some(av_buffer_alloc(8).expect("alloc"));
    assert_eq!(av_buffer_replace(&mut buf, None), 0);
    assert!(buf.is_none());
}

#[test]
fn buffer_pool() {
    let _g = lock();
    let mut pool = Some(av_buffer_pool_init(64, None).expect("av_buffer_pool_init"));
    let mut buf = Some(av_buffer_pool_get(pool.as_ref().unwrap()).expect("pool get"));
    assert_eq!(buf.as_ref().unwrap().size(), 64);
    let data_ptr = buf.as_ref().unwrap().data().as_ptr() as usize;
    av_buffer_unref(&mut buf);

    // get again: the released buffer is recycled (same allocation)
    let mut buf = Some(av_buffer_pool_get(pool.as_ref().unwrap()).expect("pool reuse"));
    assert_eq!(buf.as_ref().unwrap().size(), 64);
    assert_eq!(
        buf.as_ref().unwrap().data().as_ptr() as usize,
        data_ptr,
        "data buffer reused"
    );
    av_buffer_unref(&mut buf);

    av_buffer_pool_uninit(&mut pool);
    assert!(pool.is_none(), "pool uninit");
}

static POOL_ALLOC2_CALLED: AtomicBool = AtomicBool::new(false);
static POOL_FREE_CALLED: AtomicBool = AtomicBool::new(false);

fn pool_alloc2(_opaque: Option<&mut (dyn Any + Send + Sync)>, size: usize) -> Option<AVBufferRef> {
    POOL_ALLOC2_CALLED.store(true, Ordering::SeqCst);
    av_buffer_alloc(size)
}

fn pool_free_cb(_opaque: Option<&mut (dyn Any + Send + Sync)>) {
    POOL_FREE_CALLED.store(true, Ordering::SeqCst);
}

static POOL_OPAQUE_SEEN: AtomicI32 = AtomicI32::new(-1);
static POOL_FREE_OPAQUE_SEEN: AtomicI32 = AtomicI32::new(-1);

fn pool_alloc2_record(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    size: usize,
) -> Option<AVBufferRef> {
    let seen = opaque
        .and_then(|o| o.downcast_ref::<i32>())
        .copied()
        .unwrap_or(-1);
    POOL_OPAQUE_SEEN.store(seen, Ordering::SeqCst);
    // The buffer's own opaque is what av_buffer_pool_buffer_get_opaque sees.
    av_buffer_create(vec![0u8; size], None, Some(Box::new(7i32)), 0)
}

fn pool_free_record(opaque: Option<&mut (dyn Any + Send + Sync)>) {
    let seen = opaque
        .and_then(|o| o.downcast_ref::<i32>())
        .copied()
        .unwrap_or(-1);
    POOL_FREE_OPAQUE_SEEN.store(seen, Ordering::SeqCst);
}

#[test]
fn buffer_pool_init2() {
    let _g = lock();
    POOL_ALLOC2_CALLED.store(false, Ordering::SeqCst);
    POOL_FREE_CALLED.store(false, Ordering::SeqCst);
    let mut pool =
        Some(av_buffer_pool_init2(64, None, pool_alloc2, Some(pool_free_cb)).expect("pool init2"));
    let buf = av_buffer_pool_get(pool.as_ref().unwrap()).expect("pool2 get");
    assert_eq!(buf.size(), 64);
    assert!(POOL_ALLOC2_CALLED.load(Ordering::SeqCst), "alloc2 called");
    assert!(av_buffer_pool_buffer_get_opaque(&buf).is_none());

    // The pool stays alive while a buffer is outstanding: pool_free runs
    // only after the last buffer returns.
    av_buffer_pool_uninit(&mut pool);
    assert!(!POOL_FREE_CALLED.load(Ordering::SeqCst));
    drop(buf);
    assert!(POOL_FREE_CALLED.load(Ordering::SeqCst), "pool_free called");
}

#[test]
fn buffer_pool_opaque() {
    let _g = lock();
    POOL_OPAQUE_SEEN.store(-1, Ordering::SeqCst);
    POOL_FREE_OPAQUE_SEEN.store(-1, Ordering::SeqCst);
    let opaque: AVBufferOpaque = Box::new(42i32);
    let mut pool = Some(
        av_buffer_pool_init2(16, Some(opaque), pool_alloc2_record, Some(pool_free_record))
            .expect("pool init2"),
    );
    let mut buf = Some(av_buffer_pool_get(pool.as_ref().unwrap()).expect("get"));
    // The allocator and pool_free receive the pool opaque...
    assert_eq!(POOL_OPAQUE_SEEN.load(Ordering::SeqCst), 42);
    // ...while av_buffer_pool_buffer_get_opaque returns the opaque of the
    // buffer the allocator produced (C: BufferPoolEntry.opaque).
    let got = av_buffer_pool_buffer_get_opaque(buf.as_ref().unwrap()).expect("opaque");
    assert_eq!(got.downcast_ref::<i32>(), Some(&7));
    av_buffer_unref(&mut buf);
    av_buffer_pool_uninit(&mut pool);
    assert_eq!(POOL_FREE_OPAQUE_SEEN.load(Ordering::SeqCst), 42);
}

#[test]
fn buffer_oom_paths() {
    let _g = lock();
    let old = rustmpeg_util::mem::av_max_alloc_get();
    av_max_alloc(1);
    assert!(av_buffer_alloc(64).is_none(), "alloc OOM");
    assert!(av_buffer_allocz(64).is_none(), "allocz OOM");
    assert!(av_buffer_pool_init(64, None).is_none(), "pool init OOM");
    av_max_alloc(old);

    let mut buf = Some(av_buffer_alloc(16).expect("alloc"));
    av_max_alloc(1);
    assert!(av_buffer_ref(buf.as_ref().unwrap()).is_none(), "ref OOM");
    assert!(av_buffer_realloc(&mut buf, 1024) < 0, "realloc OOM");
    av_max_alloc(old);
    av_buffer_unref(&mut buf);
}

// ---------------------------------------------------------------------------
// libavutil/des.c
// ---------------------------------------------------------------------------

/// `run_test(cbc, decrypt)` of tests/des.c: the C program lets `dst` overlap
/// `src` (`dst = src + delay`), so the chain is reproduced one block at a
/// time with a copied source block.
fn des_run_test(cbc: bool, decrypt: bool) -> u64 {
    let delay = if cbc && !decrypt { 2 } else { 1 };
    let mut large = vec![0u8; 10002 * 8];
    large[0..8].copy_from_slice(&0x4e6f772069732074u64.to_be_bytes());
    large[8..16].copy_from_slice(&0x1234567890abcdefu64.to_be_bytes());

    let cbc_key: [u8; 24] = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
        0x01, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x01, 0x23,
    ];
    let mut d = av_des_alloc();
    assert_eq!(av_des_init(&mut d, &cbc_key, 192, decrypt as i32), 0);

    let mut iv = [0u8; 8];
    iv.copy_from_slice(&0x1234567890abcdefu64.to_be_bytes());
    for i in 0..10000 {
        let src_block: [u8; 8] = large[8 * i..8 * i + 8].try_into().unwrap();
        let dst = 8 * (i + delay);
        let iv_opt = if cbc { Some(&mut iv[..]) } else { None };
        av_des_crypt(
            &d,
            &mut large[dst..dst + 8],
            Some(&src_block),
            1,
            iv_opt,
            decrypt,
        );
    }
    let last = 8 * (9999 + delay);
    u64::from_be_bytes(large[last..last + 8].try_into().unwrap())
}

#[test]
fn des_known_answers() {
    // tests/des.c: test_key / plain / crypt_ref
    let key = [0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0];
    let plain = [0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10];
    let crypt_ref = [0x4a, 0xb6, 0x5b, 0x3d, 0x4b, 0x06, 0x15, 0x18];

    let mut d = av_des_alloc();
    assert_eq!(av_des_init(&mut d, &key, 64, 0), 0);
    let mut tmp = [0u8; 8];
    av_des_crypt(&d, &mut tmp, Some(&plain), 1, None, false);
    assert_eq!(tmp, crypt_ref);

    // in-place path matches out-of-place
    let mut inplace = plain;
    av_des_crypt_inplace(&d, &mut inplace, 1, None, false);
    assert_eq!(inplace, crypt_ref);

    // partial Monte-Carlo chains of tests/des.c
    assert_eq!(des_run_test(false, false), 0xdd17e8b8b437d232);
    assert_eq!(des_run_test(false, true), 0x8325397644091a0a);
    assert_eq!(des_run_test(true, false), 0xcb191f85d1ed8439);
    assert_eq!(des_run_test(true, true), 0xc5cecf63ecec514c);
}

#[test]
fn des_invalid_key_bits() {
    let mut d = av_des_alloc();
    assert!(av_des_init(&mut d, &[0u8; 24], 128, 0) < 0);
    assert_eq!(av_des_init(&mut d, &[0u8; 24], 192, 0), 0);
    assert!(d.triple_des);
}

#[test]
fn des_mac_matches_cbc_last_block() {
    let key = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef];
    let src: Vec<u8> = (0..32u8).map(|i| i.wrapping_mul(37)).collect();
    let mut d = av_des_alloc();
    assert_eq!(av_des_init(&mut d, &key, 64, 0), 0);

    let mut mac = [0u8; 8];
    av_des_mac(&d, &mut mac, Some(&src), 4);

    let mut cbc = vec![0u8; 32];
    let mut iv = [0u8; 8];
    av_des_crypt(&d, &mut cbc, Some(&src), 4, Some(&mut iv), false);
    assert_eq!(mac, cbc[24..32]);
}

// ---------------------------------------------------------------------------
// libavutil/blowfish.c
// ---------------------------------------------------------------------------

#[test]
fn blowfish_known_answers() {
    let mut ctx = av_blowfish_alloc();
    av_blowfish_init(&mut ctx, b"abcdefghijklmnopqrstuvwxyz", 26);

    let plaintext = b"BLOWFISH";
    let ciphertext = [0x32, 0x4E, 0xD0, 0xFE, 0xF4, 0x13, 0xA2, 0x03];
    let mut tmp = [0u8; 16];

    av_blowfish_crypt(&mut ctx, &mut tmp, plaintext, 1, None, false);
    assert_eq!(&tmp[..8], &ciphertext, "encryption");
    av_blowfish_crypt(&mut ctx, &mut tmp, &ciphertext, 1, None, true);
    assert_eq!(&tmp[..8], plaintext, "decryption");

    // in-place
    tmp[..8].copy_from_slice(plaintext);
    av_blowfish_crypt_inplace(&mut ctx, &mut tmp, 1, None, false);
    assert_eq!(&tmp[..8], &ciphertext, "in-place encryption");
    av_blowfish_crypt_inplace(&mut ctx, &mut tmp, 1, None, true);
    assert_eq!(&tmp[..8], plaintext, "in-place decryption");

    // CBC ("blowfish" IV) over "BLOWFISHBLOWFISH"
    let plaintext2 = b"BLOWFISHBLOWFISH";
    let ciphertext2 = [
        0x53, 0x00, 0x40, 0x06, 0x63, 0xf2, 0x1d, 0x99, 0x3b, 0x9b, 0x27, 0x64, 0x46, 0xfd, 0x20,
        0xc1,
    ];
    let mut iv = *b"blowfish";
    av_blowfish_crypt(&mut ctx, &mut tmp, plaintext2, 2, Some(&mut iv), false);
    assert_eq!(&tmp[..16], &ciphertext2, "CBC encryption");
    let mut iv = *b"blowfish";
    let mut dec = [0u8; 16];
    av_blowfish_crypt(&mut ctx, &mut dec, &ciphertext2, 2, Some(&mut iv), true);
    assert_eq!(&dec[..], &plaintext2[..], "CBC decryption");

    // in-place CBC both directions
    tmp[..16].copy_from_slice(plaintext2);
    let mut iv = *b"blowfish";
    av_blowfish_crypt_inplace(&mut ctx, &mut tmp, 2, Some(&mut iv), false);
    assert_eq!(&tmp[..16], &ciphertext2, "in-place CBC encryption");
    let mut iv = *b"blowfish";
    av_blowfish_crypt_inplace(&mut ctx, &mut tmp, 2, Some(&mut iv), true);
    assert_eq!(&tmp[..16], &plaintext2[..], "in-place CBC decryption");
}

#[test]
fn blowfish_variable_key_vectors() {
    let mut ctx = av_blowfish_alloc();
    for i in 0..BF_NUM_VARIABLE_KEY_TESTS {
        av_blowfish_init(&mut ctx, &BF_VARIABLE_KEY[i], 8);
        let mut l = BF_PLAINTEXT_L[i];
        let mut r = BF_PLAINTEXT_R[i];
        av_blowfish_crypt_ecb(&mut ctx, &mut l, &mut r, false);
        assert_eq!(
            (l, r),
            (BF_CIPHERTEXT_L[i], BF_CIPHERTEXT_R[i]),
            "vector {i} encrypt"
        );
        av_blowfish_crypt_ecb(&mut ctx, &mut l, &mut r, true);
        assert_eq!(
            (l, r),
            (BF_PLAINTEXT_L[i], BF_PLAINTEXT_R[i]),
            "vector {i} decrypt"
        );
    }
}

const BF_NUM_VARIABLE_KEY_TESTS: usize = 34;

/// Variable-key test vectors from libavutil/tests/blowfish.c.
static BF_PLAINTEXT_L: [u32; BF_NUM_VARIABLE_KEY_TESTS] = [
    0x00000000, 0xFFFFFFFF, 0x10000000, 0x11111111, 0x11111111, 0x01234567, 0x00000000, 0x01234567,
    0x01A1D6D0, 0x5CD54CA8, 0x0248D438, 0x51454B58, 0x42FD4430, 0x059B5E08, 0x0756D8E0, 0x762514B8,
    0x3BDD1190, 0x26955F68, 0x164D5E40, 0x6B056E18, 0x004BD6EF, 0x480D3900, 0x437540C8, 0x072D43A0,
    0x02FE5577, 0x1D9D5C50, 0x30553228, 0x01234567, 0x01234567, 0x01234567, 0xFFFFFFFF, 0x00000000,
    0x00000000, 0xFFFFFFFF,
];
static BF_PLAINTEXT_R: [u32; BF_NUM_VARIABLE_KEY_TESTS] = [
    0x00000000, 0xFFFFFFFF, 0x00000001, 0x11111111, 0x11111111, 0x89ABCDEF, 0x00000000, 0x89ABCDEF,
    0x39776742, 0x3DEF57DA, 0x06F67172, 0x2DDF440A, 0x59577FA2, 0x51CF143A, 0x774761D2, 0x29BF486A,
    0x49372802, 0x35AF609A, 0x4F275232, 0x759F5CCA, 0x09176062, 0x6EE762F2, 0x698F3CFA, 0x77075292,
    0x8117F12A, 0x18F728C2, 0x6D6F295A, 0x89ABCDEF, 0x89ABCDEF, 0x89ABCDEF, 0xFFFFFFFF, 0x00000000,
    0x00000000, 0xFFFFFFFF,
];
static BF_CIPHERTEXT_L: [u32; BF_NUM_VARIABLE_KEY_TESTS] = [
    0x4EF99745, 0x51866FD5, 0x7D856F9A, 0x2466DD87, 0x61F9C380, 0x7D0CC630, 0x4EF99745, 0x0ACEAB0F,
    0x59C68245, 0xB1B8CC0B, 0x1730E577, 0xA25E7856, 0x353882B1, 0x48F4D088, 0x432193B7, 0x13F04154,
    0x2EEDDA93, 0xD887E039, 0x5F99D04F, 0x4A057A3B, 0x452031C1, 0x7555AE39, 0x53C55F9C, 0x7A8E7BFA,
    0xCF9C5D7A, 0xD1ABB290, 0x55CB3774, 0xFA34EC48, 0xA7907951, 0xC39E072D, 0x014933E0, 0xF21E9A77,
    0x24594688, 0x6B5C5A9C,
];
static BF_CIPHERTEXT_R: [u32; BF_NUM_VARIABLE_KEY_TESTS] = [
    0x6198DD78, 0xB85ECB8A, 0x613063F2, 0x8B963C9D, 0x2281B096, 0xAFDA1EC7, 0x6198DD78, 0xC6A0A28D,
    0xEB05282B, 0x250F09A0, 0x8BEA1DA4, 0xCF2651EB, 0x09CE8F1A, 0x4C379918, 0x8951FC98, 0xD69D1AE5,
    0xFFD39C79, 0x3C2DA6E3, 0x5B163969, 0x24D3977B, 0xE4FADA8E, 0xF59B87BD, 0xB49FC019, 0x937E89A3,
    0x4986ADB5, 0x658BC778, 0xD13EF201, 0x47B268B2, 0x08EA3CAE, 0x9FAC631D, 0xCDAFF6E4, 0xB71C49BC,
    0x5754369A, 0x5D9E0A5A,
];
static BF_VARIABLE_KEY: [[u8; 8]; BF_NUM_VARIABLE_KEY_TESTS] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
    [0x30, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11],
    [0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF],
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11],
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    [0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32, 0x10],
    [0x7C, 0xA1, 0x10, 0x45, 0x4A, 0x1A, 0x6E, 0x57],
    [0x01, 0x31, 0xD9, 0x61, 0x9D, 0xC1, 0x37, 0x6E],
    [0x07, 0xA1, 0x13, 0x3E, 0x4A, 0x0B, 0x26, 0x86],
    [0x38, 0x49, 0x67, 0x4C, 0x26, 0x02, 0x31, 0x9E],
    [0x04, 0xB9, 0x15, 0xBA, 0x43, 0xFE, 0xB5, 0xB6],
    [0x01, 0x13, 0xB9, 0x70, 0xFD, 0x34, 0xF2, 0xCE],
    [0x01, 0x70, 0xF1, 0x75, 0x46, 0x8F, 0xB5, 0xE6],
    [0x43, 0x29, 0x7F, 0xAD, 0x38, 0xE3, 0x73, 0xFE],
    [0x07, 0xA7, 0x13, 0x70, 0x45, 0xDA, 0x2A, 0x16],
    [0x04, 0x68, 0x91, 0x04, 0xC2, 0xFD, 0x3B, 0x2F],
    [0x37, 0xD0, 0x6B, 0xB5, 0x16, 0xCB, 0x75, 0x46],
    [0x1F, 0x08, 0x26, 0x0D, 0x1A, 0xC2, 0x46, 0x5E],
    [0x58, 0x40, 0x23, 0x64, 0x1A, 0xBA, 0x61, 0x76],
    [0x02, 0x58, 0x16, 0x16, 0x46, 0x29, 0xB0, 0x07],
    [0x49, 0x79, 0x3E, 0xBC, 0x79, 0xB3, 0x25, 0x8F],
    [0x4F, 0xB0, 0x5E, 0x15, 0x15, 0xAB, 0x73, 0xA7],
    [0x49, 0xE9, 0x5D, 0x6D, 0x4C, 0xA2, 0x29, 0xBF],
    [0x01, 0x83, 0x10, 0xDC, 0x40, 0x9B, 0x26, 0xD6],
    [0x1C, 0x58, 0x7F, 0x1C, 0x13, 0x92, 0x4F, 0xEF],
    [0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01],
    [0x1F, 0x1F, 0x1F, 0x1F, 0x0E, 0x0E, 0x0E, 0x0E],
    [0xE0, 0xFE, 0xE0, 0xFE, 0xF1, 0xFE, 0xF1, 0xFE],
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
    [0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF],
    [0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32, 0x10],
];

// ---------------------------------------------------------------------------
// libavutil/camellia.c
// ---------------------------------------------------------------------------

#[test]
fn camellia_known_answers() {
    let keys: [[u8; 32]; 3] = [
        [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54,
            0x32, 0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
        [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54,
            0x32, 0x10, 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
        [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54,
            0x32, 0x10, 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb,
            0xcc, 0xdd, 0xee, 0xff,
        ],
    ];
    let rct: [[u8; 16]; 3] = [
        [
            0x67, 0x67, 0x31, 0x38, 0x54, 0x96, 0x69, 0x73, 0x08, 0x57, 0x06, 0x56, 0x48, 0xea,
            0xbe, 0x43,
        ],
        [
            0xb4, 0x99, 0x34, 0x01, 0xb3, 0xe9, 0x96, 0xf8, 0x4e, 0xe5, 0xce, 0xe7, 0xd7, 0x9b,
            0x09, 0xb9,
        ],
        [
            0x9a, 0xcc, 0x23, 0x7d, 0xff, 0x16, 0xd7, 0x6c, 0x20, 0xef, 0x7c, 0x91, 0x9e, 0x3a,
            0x75, 0x09,
        ],
    ];
    let rpt: [u8; 32] = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32,
        0x10, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54,
        0x32, 0x10,
    ];
    let kbits = [128, 192, 256];

    let mut cs = av_camellia_alloc();
    for j in 0..3 {
        assert_eq!(av_camellia_init(&mut cs, &keys[j], kbits[j]), 0);
        let mut temp = [0u8; 16];
        av_camellia_crypt(&mut cs, &mut temp, &rpt, 1, None, false);
        assert_eq!(temp, rct[j], "camellia {} encrypt", kbits[j]);
        av_camellia_crypt(&mut cs, &mut temp, &rct[j], 1, None, true);
        assert_eq!(&temp[..], &rpt[..16], "camellia {} decrypt", kbits[j]);
    }

    // In-place CBC round trip, key 128, IV "HALLO123HALLO123".
    assert_eq!(av_camellia_init(&mut cs, &keys[0], 128), 0);
    let mut temp = rpt;
    let mut iv = *b"HALLO123HALLO123";
    av_camellia_crypt_inplace(&mut cs, &mut temp, 2, Some(&mut iv), false);
    let mut iv = *b"HALLO123HALLO123";
    av_camellia_crypt_inplace(&mut cs, &mut temp, 2, Some(&mut iv), true);
    assert_eq!(temp, rpt);
}

#[test]
fn camellia_invalid_key_bits() {
    let mut cs = av_camellia_alloc();
    assert!(av_camellia_init(&mut cs, &[0u8; 32], 64) < 0);
    assert_eq!(av_camellia_init(&mut cs, &[0u8; 16], 128), 0);
}

// ---------------------------------------------------------------------------
// Independent differential oracle: OpenSSL (skipped when unavailable)
// ---------------------------------------------------------------------------

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
        .collect()
}

/// Run `openssl enc <args> -nopad` feeding `input`. `None` when openssl is
/// missing or the cipher cannot be set up (e.g. no legacy provider).
fn openssl_enc(args: &[&str], input: &[u8]) -> Option<Vec<u8>> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut child = Command::new("openssl")
        .arg("enc")
        .args(args)
        .arg("-nopad")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    child.stdin.take()?.write_all(input).ok()?;
    let out = child.wait_with_output().ok()?;
    out.status.success().then_some(out.stdout)
}

#[test]
fn openssl_differential() {
    // DES-ECB, key 123456789abcdef0, plaintext "BLOWFISH"
    let plain = b"BLOWFISH";
    if let Some(out) = openssl_enc(
        &[
            "-des-ecb",
            "-K",
            "123456789abcdef0",
            "-provider",
            "legacy",
            "-provider",
            "default",
        ],
        plain,
    ) {
        let mut d = av_des_alloc();
        assert_eq!(av_des_init(&mut d, &unhex("123456789abcdef0"), 64, 0), 0);
        let mut dst = [0u8; 8];
        av_des_crypt(&d, &mut dst, Some(plain), 1, None, false);
        assert_eq!(dst.to_vec(), out, "DES-ECB vs OpenSSL");
    }

    // 3DES-EDE3-ECB, key 0123456789abcdeffedcba987654321023456789abcdef01
    let key3 = "0123456789abcdeffedcba987654321023456789abcdef01";
    if let Some(out) = openssl_enc(&["-des-ede3", "-K", key3], plain) {
        let mut d = av_des_alloc();
        assert_eq!(av_des_init(&mut d, &unhex(key3), 192, 0), 0);
        let mut dst = [0u8; 8];
        av_des_crypt(&d, &mut dst, Some(plain), 1, None, false);
        assert_eq!(dst.to_vec(), out, "3DES vs OpenSSL");
    }

    // Blowfish-ECB, 16-byte key
    let bf_key = "0123456789abcdef0000000000000000";
    if let Some(out) = openssl_enc(
        &[
            "-bf-ecb",
            "-K",
            bf_key,
            "-provider",
            "legacy",
            "-provider",
            "default",
        ],
        plain,
    ) {
        let mut ctx = av_blowfish_alloc();
        av_blowfish_init(&mut ctx, &unhex(bf_key), 16);
        let mut dst = [0u8; 8];
        av_blowfish_crypt(&mut ctx, &mut dst, plain, 1, None, false);
        assert_eq!(dst.to_vec(), out, "Blowfish vs OpenSSL");
    }

    // Camellia-ECB for all three key sizes on a 16-byte block
    let block: Vec<u8> = (0..16u8).collect();
    let cam_keys = [
        ("-camellia-128-ecb", "0123456789abcdeffedcba9876543210", 128),
        (
            "-camellia-192-ecb",
            "0123456789abcdeffedcba98765432100011223344556677",
            192,
        ),
        (
            "-camellia-256-ecb",
            "0123456789abcdeffedcba987654321000112233445566778899aabbccddeeff",
            256,
        ),
    ];
    for (alg, key, bits) in cam_keys {
        if let Some(out) = openssl_enc(&[alg, "-K", key], &block) {
            let mut cs = av_camellia_alloc();
            assert_eq!(av_camellia_init(&mut cs, &unhex(key), bits), 0);
            let mut dst = [0u8; 16];
            av_camellia_crypt(&mut cs, &mut dst, &block, 1, None, false);
            assert_eq!(dst.to_vec(), out, "Camellia-{bits} vs OpenSSL");
        }
    }
}
