//! Oracle batch 7 for the `libavutil/intmath.c`, `tree.c`, `uuid.c` and
//! `display.c` ports (release/9.1).
//!
//! Oracle sources:
//! * `libavutil/tests/tree.c` (release/9.1): the AVL invariant stress loop,
//!   ported 1:1 (same LFG seed and 10000 insert/remove rounds; our `lfg` port
//!   was already oracle-verified).
//! * `libavutil/tests/uuid.c`: every assertion of the upstream test, plus the
//!   `av_uuid_unparse()` round trip (the C test does not cover it).
//! * `libavutil/tests/display.c`: the matrices printed by the upstream test
//!   compiled unmodified against `display.c` with gcc, plus the exact double
//!   values (`-90`, `45`, `135`, `-135`, NaN) that harness printed.
//! * `intmath.c` has no upstream test: KATs are the header identities
//!   (`FF_LOG2_TAB[i] == floor(log2(i))`, `ff_log2_c` == `av_log2` for every
//!   16-bit input and the 32-bit boundaries, `ff_clz`, `av_parity`).

use rustmpeg_util::char::*;
use rustmpeg_util::display::*;
use rustmpeg_util::lfg::{av_lfg_get, av_lfg_init, AVLFG};
use rustmpeg_util::tree::*;
use rustmpeg_util::uuid::*;

fn cmp_i64(a: &i64, b: &i64) -> i32 {
    (a - b) as i32
}

// ---------------------------------------------------------------------------
// libavutil/intmath.c
// ---------------------------------------------------------------------------

#[test]
fn intmath_log2_matches_table_reference() {
    // intmath.h: av_log2 == ff_log2 == 31 - clz(v|1); the table is
    // floor(log2(i)). Every 16-bit input, then the 32-bit boundaries.
    for v in 0..=0xFFFFu32 {
        assert_eq!(av_log2(v), ff_log2_c(v), "ff_log2_c({v})");
        assert_eq!(av_log2_16bit(v), av_log2(v), "av_log2_16bit({v})");
        assert_eq!(ff_log2_16bit_c(v), av_log2(v), "ff_log2_16bit_c({v})");
    }

    assert_eq!(FF_LOG2_TAB[0], 0);
    for i in 1..256usize {
        assert_eq!(FF_LOG2_TAB[i] as i32, av_log2(i as u32), "FF_LOG2_TAB[{i}]");
    }

    let mut v = 1u32;
    for _ in 0..32 {
        for x in [v.wrapping_sub(1), v, v.wrapping_add(1)] {
            assert_eq!(av_log2(x), ff_log2_c(x), "boundary {x}");
        }
        v = v.wrapping_shl(1);
    }
    for x in [0u32, 1, 2, 3, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff] {
        assert_eq!(av_log2(x), ff_log2_c(x), "u32 {x:#010x}");
    }
}

#[test]
fn intmath_clz_and_parity() {
    // ff_clz_c(0) == 32 (the loop never runs), otherwise clz.
    assert_eq!(ff_clz(0), 32);
    assert_eq!(ff_clz(1), 31);
    assert_eq!(ff_clz(0x8000_0000), 0);
    for x in [0u32, 1, 2, 3, 0xff, 0x100, 0xffff, 0x1_0000, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff] {
        assert_eq!(ff_clz(x), x.leading_zeros(), "ff_clz({x:#x})");
        assert_eq!(av_parity(x), (x.count_ones() & 1) as i32, "av_parity({x:#x})");
    }
}

// ---------------------------------------------------------------------------
// libavutil/tree.c
// ---------------------------------------------------------------------------

/// `check()` from libavutil/tests/tree.c: returns the subtree height, or
/// 1000 when an AVL invariant (state == right - left, |state| <= 1) breaks.
fn tree_check(t: &AVTree<i64>, node: usize) -> i32 {
    if node == AV_TREE_NULL {
        return 0;
    }
    let n = t.node(node).unwrap();
    let left = tree_check(t, n.child[0]);
    let right = tree_check(t, n.child[1]);
    if left > 999 || right > 999 {
        return 1000;
    }
    if right - left != n.state {
        return 1000;
    }
    if n.state > 1 || n.state < -1 {
        return 1000;
    }
    left.max(right) + 1
}

#[test]
fn tree_upstream_lfg_stress() {
    // libavutil/tests/tree.c main loop, ported 1:1.
    let mut tree = AVTree::<i64>::new();
    let mut root = AV_TREE_NULL;
    let mut node = AV_TREE_NULL;
    let mut prng = AVLFG::default();
    av_lfg_init(&mut prng, 1);

    for i in 0..10000 {
        let mut j = (av_lfg_get(&mut prng) % 86294) as i64;

        assert!(tree_check(&tree, root) <= 999, "FATAL error {i}");

        if node == AV_TREE_NULL {
            node = tree.node_alloc();
        }
        tree.insert(&mut root, j + 1, &mut cmp_i64, &mut node);

        j = (av_lfg_get(&mut prng) % 86294) as i64;
        let mut node2 = AV_TREE_NULL;
        tree.insert(&mut root, j + 1, &mut cmp_i64, &mut node2);
        let k = tree.find(root, &(j + 1), &mut cmp_i64).elem;
        assert!(k.is_none(), "removal failure {i}");
        tree.node_free(node2);
    }
    tree.node_free(node);
    tree.destroy(root);
    assert_eq!(tree.live_nodes(), 0);
}

#[test]
fn tree_find_insert_duplicate_and_enumerate() {
    let mut tree = AVTree::<i64>::new();
    let mut root = AV_TREE_NULL;

    for k in [50i64, 30, 70, 20, 40, 60, 80, 35] {
        let mut next = tree.node_alloc();
        // C docs: the return is key or NULL after an insertion, so only the
        // consumed `next` and the final contents are checked.
        tree.insert(&mut root, k, &mut cmp_i64, &mut next);
        assert_eq!(next, AV_TREE_NULL, "next consumed by insertion of {k}");
    }
    assert_eq!(tree.live_nodes(), 8);
    assert!(tree_check(&tree, root) <= 999);

    // find: exact match plus predecessor/successor bounds.
    let f = tree.find(root, &40, &mut cmp_i64);
    assert_eq!(f.elem, Some(&40));
    assert_eq!(f.prev, Some(&35));
    assert_eq!(f.next, Some(&50));

    let f = tree.find(root, &10, &mut cmp_i64);
    assert_eq!(f.elem, None);
    assert_eq!(f.prev, None);
    assert_eq!(f.next, Some(&20));

    let f = tree.find(root, &75, &mut cmp_i64);
    assert_eq!(f.elem, None);
    assert_eq!(f.prev, Some(&70));
    assert_eq!(f.next, Some(&80));

    // Duplicate insertion returns the stored element and leaves `next` set.
    let mut dup = tree.node_alloc();
    assert_eq!(tree.insert(&mut root, 40, &mut cmp_i64, &mut dup), Some(40));
    assert_ne!(dup, AV_TREE_NULL);
    tree.node_free(dup);
    assert_eq!(tree.live_nodes(), 8);

    // enumerate the [30, 60] range in order.
    let mut out = Vec::new();
    tree.enumerate(
        root,
        &mut out,
        Some(&mut |_v: &mut Vec<i64>, e: &i64| {
            if *e < 30 {
                -1
            } else if *e > 60 {
                1
            } else {
                0
            }
        }),
        &mut |v, e| v.push(*e),
    );
    assert_eq!(out, vec![30, 35, 40, 50, 60]);

    // Whole-tree enumeration (cmp == NULL).
    let mut all = Vec::new();
    tree.enumerate(root, &mut all, None, &mut |v, e| v.push(*e));
    assert_eq!(all, vec![20, 30, 35, 40, 50, 60, 70, 80]);

    // Removal: next receives the removed node; a later find misses.
    let mut rem = AV_TREE_NULL;
    tree.insert(&mut root, 40, &mut cmp_i64, &mut rem);
    assert_ne!(rem, AV_TREE_NULL);
    tree.node_free(rem);
    assert_eq!(tree.find(root, &40, &mut cmp_i64).elem, None);
    assert!(tree_check(&tree, root) <= 999);

    tree.destroy(root);
    assert_eq!(tree.live_nodes(), 0);
}

// ---------------------------------------------------------------------------
// libavutil/uuid.c
// ---------------------------------------------------------------------------

const UUID_1: &str = "6021b21e-894e-43ff-8317-1ca891c1c49b";
const UUID_1_UC: &str = "6021B21E-894E-43FF-8317-1CA891C1C49B";
const UUID_1_MIXED: &str = "6021b21e-894E-43fF-8317-1CA891C1c49b";
const UUID_1_URN: &str = "urn:uuid:6021b21e-894e-43ff-8317-1ca891c1c49b";
const UUID_1_BYTES: AVUUID = [
    0x60, 0x21, 0xb2, 0x1e, 0x89, 0x4e, 0x43, 0xff, 0x83, 0x17, 0x1c, 0xa8, 0x91, 0xc1, 0xc4, 0x9b,
];
const UUID_NIL: AVUUID = [0; 16];

const UUID_BAD_1: &str = "16a2c9f8-afbc-4767-8621-8cb2b27599";
const UUID_BAD_2: &str = "75df62c2999b4bd38c9d8058fcde9123";
const UUID_BAD_3: &str = "a1b9a05e-f1d1-464g-a951-1ba0a374f02";
const UUID_BAD_4: &str = "279c66d432-7b39-41d5-966f-5e8138265c20";

#[test]
fn uuid_upstream_test() {
    // libavutil/tests/uuid.c, assertion for assertion.
    let mut uuid: AVUUID = [0; 16];
    let mut uuid2: AVUUID = [
        0x32, 0xc7, 0x00, 0xc4, 0xd5, 0xd7, 0x42, 0x0, 0x93, 0xc0, 0x3b, 0x6d, 0xea, 0x1b, 0x20,
        0x5b,
    ];

    // test parsing
    assert_eq!(av_uuid_parse(UUID_1, &mut uuid), 0);
    assert!(av_uuid_equal(&uuid, &UUID_1_BYTES));

    // test nil
    av_uuid_nil(&mut uuid);
    assert!(av_uuid_equal(&uuid, &UUID_NIL));

    // test equality
    assert!(!av_uuid_equal(&UUID_1_BYTES, &uuid2));

    // test copy
    av_uuid_copy(&mut uuid2, &UUID_1_BYTES);
    assert!(av_uuid_equal(&uuid2, &UUID_1_BYTES));

    // test uppercase parsing
    assert_eq!(av_uuid_parse(UUID_1_UC, &mut uuid), 0);
    assert!(av_uuid_equal(&uuid, &UUID_1_BYTES));

    // test mixed-case parsing
    assert_eq!(av_uuid_parse(UUID_1_MIXED, &mut uuid), 0);
    assert!(av_uuid_equal(&uuid, &UUID_1_BYTES));

    // test URN uuid parse
    assert_eq!(av_uuid_urn_parse(UUID_1_URN, &mut uuid), 0);
    assert!(av_uuid_equal(&uuid, &UUID_1_BYTES));

    // test parse range
    assert_eq!(
        av_uuid_parse_range(&UUID_1_URN.as_bytes()[9..45], &mut uuid),
        0
    );
    assert!(av_uuid_equal(&uuid, &UUID_1_BYTES));

    // test bad parse range (35 bytes), then wrong starts (both 36 bytes)
    assert_ne!(
        av_uuid_parse_range(&UUID_1_URN.as_bytes()[9..44], &mut uuid),
        0
    );
    assert_ne!(
        av_uuid_parse_range(&UUID_1_URN.as_bytes()[8..44], &mut uuid),
        0
    );
    assert_ne!(
        av_uuid_parse_range(&UUID_1_URN.as_bytes()[8..45], &mut uuid),
        0
    );

    // test bad uuid 1..4
    for bad in [UUID_BAD_1, UUID_BAD_2, UUID_BAD_3, UUID_BAD_4] {
        assert_ne!(av_uuid_parse(bad, &mut uuid), 0, "{bad}");
    }
}

#[test]
fn uuid_unparse_roundtrip() {
    // The C test does not cover av_uuid_unparse; oracle is the RFC 4122
    // lowercase form (also the format of AV_PRI_UUID).
    assert_eq!(av_uuid_unparse(&UUID_1_BYTES), UUID_1);
    assert_eq!(
        av_uuid_unparse(&UUID_NIL),
        "00000000-0000-0000-0000-000000000000"
    );

    let mut parsed: AVUUID = [0; 16];
    assert_eq!(av_uuid_parse(&av_uuid_unparse(&UUID_1_BYTES), &mut parsed), 0);
    assert!(av_uuid_equal(&parsed, &UUID_1_BYTES));
}

#[test]
fn uuid_parse_uses_c_string_semantics() {
    // C: strlen(in) != 36 fails, so a NUL after the UUID is ignored...
    let with_tail = format!("{UUID_1}\0tail");
    let mut uuid: AVUUID = [0; 16];
    assert_eq!(av_uuid_parse(&with_tail, &mut uuid), 0);
    assert!(av_uuid_equal(&uuid, &UUID_1_BYTES));

    // ...but an embedded NUL shortens the string and must fail.
    let embedded = "6021b21e-894e\x0043ff-8317-1ca891c1c49b";
    assert_ne!(av_uuid_parse(embedded, &mut uuid), 0);

    // URN prefix is case-insensitive (av_stristr) and must be at the start.
    let upper_urn = "URN:UUID:6021b21e-894e-43ff-8317-1ca891c1c49b";
    assert_eq!(av_uuid_urn_parse(upper_urn, &mut uuid), 0);
    assert!(av_uuid_equal(&uuid, &UUID_1_BYTES));
    let prefixed = format!("x{UUID_1_URN}");
    assert_ne!(av_uuid_urn_parse(&prefixed, &mut uuid), 0);
}

// ---------------------------------------------------------------------------
// libavutil/display.c
// ---------------------------------------------------------------------------

#[test]
fn display_upstream_test() {
    // libavutil/tests/display.c, compiled unmodified with gcc against
    // release/9.1 display.c. Each block is one printed matrix plus the
    // printed rotation:
    //   av_display_rotation_set(matrix, 90)   -> degrees: -90.000000
    //   av_display_rotation_set(matrix, -45)  -> degrees: 45.000000
    //   av_display_matrix_flip(matrix, 1, 0)  -> degrees: 135.000000
    //   av_display_matrix_flip(matrix, 0, 1)  -> degrees: -135.000000
    let mut m = [0i32; 9];

    av_display_rotation_set(&mut m, 90.0);
    assert_eq!(m, [0, 65536, 0, -65536, 0, 0, 0, 0, 1 << 30]);
    assert_eq!(av_display_rotation_get(&m), -90.0);

    av_display_rotation_set(&mut m, -45.0);
    assert_eq!(m, [46340, -46340, 0, 46340, 46340, 0, 0, 0, 1 << 30]);
    assert_eq!(av_display_rotation_get(&m), 45.0);

    av_display_matrix_flip(&mut m, 1, 0);
    assert_eq!(m, [-46340, -46340, 0, -46340, 46340, 0, 0, 0, 1 << 30]);
    assert_eq!(av_display_rotation_get(&m), 135.0);

    av_display_matrix_flip(&mut m, 0, 1);
    assert_eq!(m, [-46340, 46340, 0, -46340, -46340, 0, 0, 0, 1 << 30]);
    assert_eq!(av_display_rotation_get(&m), -135.0);
}

#[test]
fn display_singular_and_identity() {
    // C harness bit patterns: singular -> 0x7ff8000000000000 (NaN).
    let zero = [0i32; 9];
    assert!(av_display_rotation_get(&zero).is_nan());

    let identity = [65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30];
    assert_eq!(av_display_rotation_get(&identity), 0.0);

    // No flip flags: the matrix is untouched.
    let mut m = [7i32, -3, 0, 5, 9, 0, 0, 0, 1 << 30];
    let before = m;
    av_display_matrix_flip(&mut m, 0, 0);
    assert_eq!(m, before);

    // Flip both: every row/column sign flips (flip factors -1,-1,1).
    let mut m = [1i32, 2, 3, 4, 5, 6, 7, 8, 9];
    av_display_matrix_flip(&mut m, 1, 1);
    assert_eq!(m, [-1, -2, 3, -4, -5, 6, -7, -8, 9]);
}
