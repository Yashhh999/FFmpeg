//! Oracle tests for the literal release/9.1 VLC API and the
//! `libavcodec/bitstream.c` helpers.
//!
//! VLC decoding is checked against an independent reference prefix-tree
//! walk over randomly generated (full, prefix-free) codebooks, for the
//! BE, OUTPUT_LE and full LE flag combinations, plus wrapped input tables
//! and the static table builders. The bitstream helpers are checked with
//! bit-level round trips and fixed golden bytes.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_bitstream::vlc::{
    VLC_INIT_LE, VLC_INIT_OUTPUT_LE, VlcData, VlcInitState, VlcTable, ff_vlc_free,
    ff_vlc_init_from_lengths_flags, ff_vlc_init_sparse_flags, ff_vlc_init_table_from_lengths,
    ff_vlc_init_table_sparse, get_vlc2,
};
use rustmpeg_bitstream::writer::{PutBitContext, ff_copy_bits, ff_put_string};

/// Deterministic xorshift64* PRNG (no external deps).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next_u32() % n
    }
}

/// One code of a prefix codebook in MSB-first form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Code {
    sym: i32,
    len: i32,
    code: u32,
}

/// Random full binary tree with `n` leaves; returns codes in DFS order
/// (the "left nodes first" order `ff_vlc_init_from_lengths` requires),
/// with symbol = index.
fn random_codebook(rng: &mut Rng, n: usize) -> Vec<Code> {
    loop {
        let mut child: Vec<[Option<usize>; 2]> = vec![[None, None]];
        let mut leaves = vec![0usize];
        while leaves.len() < n {
            let li = rng.below(leaves.len() as u32) as usize;
            let leaf = leaves.swap_remove(li);
            let a = child.len();
            child.push([None, None]);
            let b = child.len();
            child.push([None, None]);
            child[leaf] = [Some(a), Some(b)];
            leaves.push(a);
            leaves.push(b);
        }
        let mut out = Vec::new();
        fn walk(
            child: &[[Option<usize>; 2]],
            node: usize,
            code: u32,
            len: i32,
            out: &mut Vec<Code>,
        ) {
            match child[node] {
                [None, None] => out.push(Code {
                    sym: out.len() as i32,
                    len,
                    code,
                }),
                [Some(a), Some(b)] => {
                    walk(child, a, code << 1, len + 1, out);
                    walk(child, b, (code << 1) | 1, len + 1, out);
                }
                _ => unreachable!(),
            }
        }
        walk(&child, 0, 0, 0, &mut out);
        if out.iter().all(|c| c.len <= 32) {
            return out;
        }
    }
}

fn max_len(codes: &[Code]) -> i32 {
    codes.iter().map(|c| c.len).max().unwrap_or(0)
}

/// nb_bits that upstream accepts for this codebook (`len_max =
/// min(32, 3*nb_bits)`) and that exercises subtables.
fn pick_nb_bits(rng: &mut Rng, codes: &[Code]) -> i32 {
    let ml = max_len(codes);
    let lo = ((ml + 2) / 3).clamp(1, 16);
    let hi = ml.min(16).max(lo);
    lo + rng.below((hi - lo + 1) as u32) as i32
}

/// Reference decoder: walk a prefix tree one bit at a time.
struct RefTree {
    child: Vec<[Option<usize>; 2]>,
    sym: Vec<Option<i32>>,
    max_len: i32,
}

impl RefTree {
    fn new(codes: &[Code]) -> Self {
        let mut t = RefTree {
            child: vec![[None, None]],
            sym: vec![None],
            max_len: 0,
        };
        for c in codes {
            let mut node = 0usize;
            for k in (0..c.len).rev() {
                let bit = ((c.code >> k) & 1) as usize;
                if t.child[node][bit].is_none() {
                    t.child[node][bit] = Some(t.child.len());
                    t.child.push([None, None]);
                    t.sym.push(None);
                }
                node = t.child[node][bit].unwrap();
            }
            t.sym[node] = Some(c.sym);
            t.max_len = t.max_len.max(c.len);
        }
        t
    }

    /// Returns `(symbol, length)` or `None`; consumes bits even on
    /// failure (position is not compared in that case).
    fn decode(&self, gb: &mut GetBitContext) -> Option<(i32, i32)> {
        let mut node = 0usize;
        for depth in 1..=self.max_len {
            let bit = gb.get_bits(1) as usize;
            node = self.child[node][bit]?;
            if let Some(sym) = self.sym[node] {
                return Some((sym, depth));
            }
        }
        None
    }
}

fn pack_be(seq: &[(u32, i32)]) -> Vec<u8> {
    let mut pb = PutBitContext::new();
    for &(code, len) in seq {
        pb.put_bits(len, code as u64);
    }
    pb.flush_put_bits();
    pb.output().to_vec()
}

/// Pack the same bit sequence into an LSB-first byte stream (what a
/// little-endian bitstream reader expects).
fn pack_le(seq: &[(u32, i32)]) -> Vec<u8> {
    let mut pb = PutBitContext::new_le();
    for &(code, len) in seq {
        // The LE writer emits the value LSB-first; feed it the reversed
        // code so the stream carries the canonical MSB-first bit order.
        pb.put_bits(len, (u32::reverse_bits(code) >> (32 - len as u32)) as u64);
    }
    pb.flush_put_bits();
    pb.output().to_vec()
}

fn len_max(nb_bits: i32) -> i32 {
    32.min(3 * nb_bits)
}

#[test]
fn random_be_from_lengths_matches_reference_and_legacy() {
    let mut rng = Rng::new(0x1234_5678_9abc_def0);
    for trial in 0..150 {
        let n = 2 + rng.below(40) as usize;
        let codes = random_codebook(&mut rng, n);
        let nb_bits = pick_nb_bits(&mut rng, &codes);
        assert!(max_len(&codes) <= len_max(nb_bits));

        let lens: Vec<i8> = codes.iter().map(|c| c.len as i8).collect();
        let vlc = ff_vlc_init_from_lengths_flags(nb_bits, codes.len(), &lens, 1, None, 0, 0, 0)
            .unwrap_or_else(|e| panic!("trial {trial}: init failed {e}"));
        // The legacy constructor (a different level-sizing algorithm,
        // see its module docs) must decode the same stream identically.
        let legacy = VlcTable::init_from_lengths(nb_bits, &lens, None, 0).unwrap();

        // Random symbol sequence -> BE packed stream.
        let seq: Vec<Code> = (0..300)
            .map(|_| codes[rng.below(n as u32) as usize])
            .collect();
        let bits: Vec<(u32, i32)> = seq.iter().map(|c| (c.code, c.len)).collect();
        let bytes = pack_be(&bits);

        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut ref_gb = GetBitContext::init_get_bits(&bytes);
        let mut legacy_gb = GetBitContext::init_get_bits(&bytes);
        let tree = RefTree::new(&codes);
        let depth = (max_len(&codes) + nb_bits - 1) / nb_bits;
        for (i, c) in seq.iter().enumerate() {
            let expect = tree
                .decode(&mut ref_gb)
                .unwrap_or_else(|| panic!("trial {trial} sym {i} code {c:?}: reference failed; codes {codes:?} nb_bits {nb_bits}"));
            assert_eq!(expect.0, c.sym);
            assert_eq!(
                get_vlc2(&vlc, &mut gb, depth),
                c.sym,
                "trial {trial} sym {i}"
            );
            assert_eq!(gb.get_bits_count(), ref_gb.get_bits_count());
            let legacy_dec = legacy.decode(&mut legacy_gb, max_len(&codes));
            assert_eq!(
                legacy_dec,
                Some((c.sym, c.len)),
                "trial {trial} legacy sym {i}"
            );
        }
    }
}

#[test]
fn random_sparse_wrapped_matches_contiguous() {
    let mut rng = Rng::new(0xdead_beef_cafe_1234);
    for trial in 0..120 {
        let n = 2 + rng.below(30) as usize;
        let codes = random_codebook(&mut rng, n);
        let nb_bits = pick_nb_bits(&mut rng, &codes);
        assert!(max_len(&codes) <= len_max(nb_bits));

        let lens: Vec<u8> = codes.iter().map(|c| c.len as u8).collect();
        let raw: Vec<u32> = codes.iter().map(|c| c.code).collect();
        let syms: Vec<i16> = codes.iter().map(|c| c.sym as i16).collect();

        let contiguous = ff_vlc_init_sparse_flags(
            nb_bits,
            n,
            VlcData::U8(&lens),
            1,
            VlcData::U32(&raw),
            1,
            Some(VlcData::I16(&syms)),
            1,
            0,
        )
        .unwrap();

        // Interleave every input element with padding: bits U8 stride 3,
        // codes U32 stride 2, symbols U16 stride 2.
        let mut bits_wrapped = vec![0xAAu8; n * 3];
        for (i, &l) in lens.iter().enumerate() {
            bits_wrapped[i * 3] = l;
        }
        let mut codes_wrapped = vec![0xFFFF_FFFFu32; n * 2];
        for (i, &c) in raw.iter().enumerate() {
            codes_wrapped[i * 2] = c;
        }
        let mut syms_wrapped = vec![0x5555u16; n * 2];
        for (i, &s) in syms.iter().enumerate() {
            syms_wrapped[i * 2] = s as u16;
        }
        let wrapped = ff_vlc_init_sparse_flags(
            nb_bits,
            n,
            VlcData::U8(&bits_wrapped),
            3,
            VlcData::U32(&codes_wrapped),
            2,
            Some(VlcData::U16(&syms_wrapped)),
            2,
            0,
        )
        .unwrap();
        assert_eq!(wrapped, contiguous, "trial {trial}");

        // Same decode through both.
        let seq: Vec<Code> = (0..100)
            .map(|_| codes[rng.below(n as u32) as usize])
            .collect();
        let bits: Vec<(u32, i32)> = seq.iter().map(|c| (c.code, c.len)).collect();
        let bytes = pack_be(&bits);
        let mut a = GetBitContext::init_get_bits(&bytes);
        let mut b = GetBitContext::init_get_bits(&bytes);
        let depth = (max_len(&codes) + nb_bits - 1) / nb_bits;
        for &c in &seq {
            assert_eq!(get_vlc2(&contiguous, &mut a, depth), c.sym);
            assert_eq!(get_vlc2(&wrapped, &mut b, depth), c.sym);
        }
    }
}

#[test]
fn random_output_le_matches_reference() {
    let mut rng = Rng::new(0x0bad_5eed_1234_5678);
    for trial in 0..120 {
        let n = 2 + rng.below(30) as usize;
        let codes = random_codebook(&mut rng, n);
        let nb_bits = pick_nb_bits(&mut rng, &codes);
        let lens: Vec<i8> = codes.iter().map(|c| c.len as i8).collect();

        let vlc =
            ff_vlc_init_from_lengths_flags(nb_bits, n, &lens, 1, None, 0, 0, VLC_INIT_OUTPUT_LE)
                .unwrap();

        // Pack LSB-first for the LE reader; pack the same bit sequence
        // MSB-first for the reference tree walk.
        let seq: Vec<Code> = (0..100)
            .map(|_| codes[rng.below(n as u32) as usize])
            .collect();
        let bits: Vec<(u32, i32)> = seq.iter().map(|c| (c.code, c.len)).collect();
        let bytes = pack_le(&bits);
        let ref_bytes = pack_be(&bits);

        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut ref_gb = GetBitContext::init_get_bits(&ref_bytes);
        let tree = RefTree::new(&codes);
        for (si, &c) in seq.iter().enumerate() {
            assert_eq!(tree.decode(&mut ref_gb).unwrap().0, c.sym);
            assert_eq!(
                vlc.get_vlc2_le_depth(&mut gb, 4),
                c.sym,
                "trial {trial} seq {si} code {c:?} nb_bits {nb_bits} codes {codes:?}"
            );
            assert_eq!(gb.get_bits_count(), ref_gb.get_bits_count());
        }
    }
}

#[test]
fn random_full_le_sparse_matches_reference() {
    // VLC_INIT_LE: the input code is LSB-first (reverse of the MSB-first
    // canonical code) and the table is placed for an LE reader.
    let mut rng = Rng::new(0x5151_5151_9999_0001);
    for trial in 0..120 {
        let n = 2 + rng.below(30) as usize;
        let codes = random_codebook(&mut rng, n);
        let nb_bits = pick_nb_bits(&mut rng, &codes);

        let lens: Vec<u8> = codes.iter().map(|c| c.len as u8).collect();
        let raw: Vec<u32> = codes
            .iter()
            .map(|c| u32::reverse_bits(c.code) >> (32 - c.len as u32))
            .collect();

        let vlc = ff_vlc_init_sparse_flags(
            nb_bits,
            n,
            VlcData::U8(&lens),
            1,
            VlcData::U32(&raw),
            1,
            None,
            0,
            VLC_INIT_LE,
        )
        .unwrap();

        let seq: Vec<Code> = (0..100)
            .map(|_| codes[rng.below(n as u32) as usize])
            .collect();
        let bits: Vec<(u32, i32)> = seq.iter().map(|c| (c.code, c.len)).collect();
        let bytes = pack_le(&bits);
        let ref_bytes = pack_be(&bits);

        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut ref_gb = GetBitContext::init_get_bits(&ref_bytes);
        let tree = RefTree::new(&codes);
        for (si, &c) in seq.iter().enumerate() {
            assert_eq!(tree.decode(&mut ref_gb).unwrap().0, c.sym);
            assert_eq!(
                vlc.get_vlc2_le_depth(&mut gb, 4),
                c.sym,
                "trial {trial} seq {si} code {c:?} nb_bits {nb_bits} codes {codes:?}"
            );
            assert_eq!(gb.get_bits_count(), ref_gb.get_bits_count());
        }
    }
}

#[test]
fn static_table_builders_match_dynamic() {
    let mut rng = Rng::new(0xfeed_face_0000_0007);
    for _ in 0..40 {
        let n = 2 + rng.below(20) as usize;
        let codes = random_codebook(&mut rng, n);
        let nb_bits = pick_nb_bits(&mut rng, &codes);
        let lens: Vec<i8> = codes.iter().map(|c| c.len as i8).collect();
        let dynamic = ff_vlc_init_from_lengths_flags(nb_bits, n, &lens, 1, None, 0, 0, 0).unwrap();

        let mut table =
            vec![rustmpeg_bitstream::VlcElem { sym: 12345, len: 7 }; dynamic.table_size() as usize];
        ff_vlc_init_table_from_lengths(&mut table, nb_bits, n, &lens, 1, None, 0, 0, 0).unwrap();
        assert_eq!(table, dynamic.table());

        // Two tables in sequence through VLCInitState.
        let mut backing =
            vec![rustmpeg_bitstream::VlcElem { sym: 0, len: 0 }; 2 * dynamic.table_size() as usize];
        let mut state = VlcInitState::new(&mut backing);
        let off0 = state
            .init_from_lengths(nb_bits, n, &lens, 1, None, 0, 0, 0)
            .unwrap();
        let off1 = state
            .init_from_lengths(nb_bits, n, &lens, 1, None, 0, 0, 0)
            .unwrap();
        assert_eq!(off0, 0);
        assert_eq!(off1, dynamic.table_size() as usize);
        assert_eq!(state.remaining(), 0);
        let size = dynamic.table_size() as usize;
        assert_eq!(&state.initialized()[..size], dynamic.table());
        assert_eq!(&state.initialized()[size..], dynamic.table());

        // Sparse static form.
        let raw: Vec<u32> = codes.iter().map(|c| c.code).collect();
        let lens8: Vec<u8> = codes.iter().map(|c| c.len as u8).collect();
        let mut table2 =
            vec![rustmpeg_bitstream::VlcElem { sym: 0, len: 0 }; dynamic.table_size() as usize];
        ff_vlc_init_table_sparse(
            &mut table2,
            nb_bits,
            n,
            VlcData::U8(&lens8),
            1,
            VlcData::U32(&raw),
            1,
            None,
            0,
            0,
        )
        .unwrap();
        assert_eq!(table2, dynamic.table());
    }
}

#[test]
fn literal_from_lengths_offset_open_end_and_lens_wrap() {
    // lens [1, -2, 2] (stride 2 with padding) -> canonical codes
    // sym5 = "0", open subtree "10", sym6 = "11"; offset 10.
    let lens = [1i8, 77, -2, 77, 2];
    let vlc =
        ff_vlc_init_from_lengths_flags(4, 3, &lens, 2, Some(VlcData::U8(&[5, 99, 6])), 1, 10, 0)
            .unwrap();
    assert_eq!(vlc.code_of(15), Some((0b0, 1)));
    assert_eq!(vlc.code_of(16), Some((0b11, 2)));
    assert_eq!(vlc.code_of(99 + 10), None); // open end has no code

    let bytes = pack_be(&[(0b0, 1), (0b11, 2), (0b10, 2)]);
    let mut gb = GetBitContext::init_get_bits(&bytes);
    assert_eq!(vlc.decode(&mut gb, 8), Some((15, 1)));
    assert_eq!(vlc.decode(&mut gb, 8), Some((16, 2)));
    assert_eq!(vlc.decode(&mut gb, 8), None); // open end
}

#[test]
fn incomplete_and_invalid_behaviour() {
    // Incomplete codebook: single 2-bit code 00 under a 3-bit root.
    let vlc = ff_vlc_init_sparse_flags(
        3,
        1,
        VlcData::U8(&[2]),
        1,
        VlcData::U32(&[0b00]),
        1,
        None,
        0,
        0,
    )
    .unwrap();
    let bytes = pack_be(&[(0b111, 3)]);
    let mut gb = GetBitContext::init_get_bits(&bytes);
    assert_eq!(get_vlc2(&vlc, &mut gb, 2), -1);
    assert_eq!(gb.get_bits_count(), 0); // rewound by the safe port

    // Oversubscribed: 3 one-bit codes.
    assert!(
        ff_vlc_init_sparse_flags(
            4,
            3,
            VlcData::U8(&[1, 1, 1]),
            1,
            VlcData::U32(&[0, 1, 0]),
            1,
            None,
            0,
            0
        )
        .is_err()
    );

    // Too long for nb_bits (len > 3*nb_bits): upstream AVERROR(EINVAL).
    let e = ff_vlc_init_sparse_flags(
        1,
        1,
        VlcData::U8(&[4]),
        1,
        VlcData::U32(&[0b1010]),
        1,
        None,
        0,
        0,
    )
    .unwrap_err();
    assert_eq!(e, -22);

    // ff_vlc_free clears the table.
    let mut vlc = vlc;
    ff_vlc_free(&mut vlc);
    assert_eq!(vlc.bits(), 0);
    assert_eq!(vlc.table_size(), 0);
    let mut gb = GetBitContext::init_get_bits(&[0u8; 4]);
    assert_eq!(vlc.get_vlc2(&mut gb, 2), -1);
}

#[test]
fn bitstream_put_string_golden() {
    let mut pb = PutBitContext::new();
    ff_put_string(&mut pb, b"ABC", true);
    ff_put_string(&mut pb, b"DE\0ignored", false);
    ff_put_string(&mut pb, b"", true);
    pb.flush_put_bits();
    assert_eq!(pb.output(), b"ABC\0DE\0");

    let mut pb = PutBitContext::new();
    ff_put_string(&mut pb, b"ABC", false);
    pb.flush_put_bits();
    assert_eq!(pb.output(), b"ABC");
}

#[test]
fn bitstream_copy_bits_golden_and_roundtrip() {
    // Aligned long copy (fast path): 32 bytes copied verbatim.
    let src: Vec<u8> = (0u8..32).collect();
    let mut pb = PutBitContext::new();
    ff_copy_bits(&mut pb, &src, 256);
    pb.flush_put_bits();
    assert_eq!(pb.output(), src.as_slice());

    // Short copy (slow path): 20 bits = one 16-bit word + 4 bits.
    let src = [0xB1u8, 0xCC, 0xA0];
    let mut pb = PutBitContext::new();
    ff_copy_bits(&mut pb, &src, 20);
    pb.flush_put_bits();
    assert_eq!(pb.output(), &[0xB1, 0xCC, 0xA0]);

    // Exact multiple of 16 bits must not read past the source.
    let mut pb = PutBitContext::new();
    ff_copy_bits(&mut pb, &[0x12, 0x34], 16);
    pb.flush_put_bits();
    assert_eq!(pb.output(), &[0x12, 0x34]);

    // Unaligned start, long copy: read back the 1-bit prefix then the
    // copied bits and compare against the source bit string.
    let mut rng = Rng::new(42);
    let src: Vec<u8> = (0..40).map(|_| rng.next_u32() as u8).collect();
    let length = 261;
    let mut pb = PutBitContext::new();
    pb.put_bits(1, 1);
    ff_copy_bits(&mut pb, &src, length);
    pb.flush_put_bits();
    let out = pb.output().to_vec();
    let mut gb = GetBitContext::init_get_bits(&out);
    assert_eq!(gb.get_bits(1), 1);
    for i in 0..length {
        let bit = (src[(i / 8) as usize] >> (7 - i % 8)) & 1;
        assert_eq!(gb.get_bits(1), bit as u32, "bit {i}");
    }
}
