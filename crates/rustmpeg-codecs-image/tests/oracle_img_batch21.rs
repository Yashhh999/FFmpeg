//! Batch 21 oracle tests.
//!
//! Fixtures live under `tests/<codec>/`; the expected values were produced by
//! the upstream C files compiled on the dev host (gcc 15.2, `-O2`, plus
//! `-fwrapv` for the modules whose arithmetic relies on wrapping) and no
//! ffmpeg binary is needed at test time.
//!
//! Delivered:
//! * `vc2enc_dwt.c` - VC-2 synthesis wavelets (9/7, 5/3, Haar, shifted Haar).
//!   `tests/vc2enc_dwt/cases.bin` holds one record per fresh
//!   `ff_vc2enc_init_transforms()` context plus one `subband_dwt` call, with
//!   pseudo-random coefficients in both a realistic and a full 32-bit range.
//!   Every output coefficient must be bit-identical to the C reference.
//! * `pngdsp.c` - PNG `add_bytes_l2` and PAETH prediction. Fixtures in
//!   `tests/pngdsp/cases.bin` come from the upstream C file compiled verbatim;
//!   every output byte must match. (The scalar reference C of the PNG image
//!   codec - no SIMD/arch DSP is ported.)
//! * `flvenc.c` - `ff_flv_encode_picture_header` (FLV / Sorenson H.263).
//!   `tests/flvenc/cases.bin` covers 2400 parameter combinations (all 5
//!   picture-size formats, P/I pictures, quantizers 0..31, several picture
//!   numbers and time bases); the emitted bits must be identical.
//! * `dvbsubenc.c` - DVB subtitle encoder (2/4/8 bpp RLE, all segments).
//!   `tests/dvbsubenc/cases.bin` holds full encoder calls including short
//!   output buffers (error paths); the return value and every output byte
//!   must match the C encoder.
//!
//! Evaluated and skipped:
//! * `sanm.c` - the local Smush sample is rejected by FFmpeg 9.1 itself
//!   ("Extradata missing"), so there is no decodable oracle.
//! * `sheervideo.c`, `svq3.c`, `prores_raw.c` - no FATE sample available and
//!   FFmpeg has no encoder for them; no oracle can be produced here.
//! * `cinepakenc.c`, `cfhdenc.c`, `dnxhdenc.c`, `proresenc_kostya.c`,
//!   `vc2enc.c`, `svq1enc.c` - byte-identical encoder ports, too large for
//!   this batch.
//! * `mss34dsp.c`, `eaidct.c`, `hq_common.c`, `hqxdsp.c`, `hq_hqadsp.c`,
//!   `motionpixels_tablegen.c` - already delivered inline by the video crate
//!   (`mss4.rs`, `eamad.rs`/`eatgq.rs`/`eatqi.rs`, `hqx.rs`/`hq_hqa.rs`,
//!   `motionpixels_table.rs`), so excluded as delivered.
//! * `jfdctint_template.c`, `texturedsp_template.c` - templates whose scalar
//!   instantiations already exist here (`jfdctint.rs`, `texturedspenc.rs`).
//! * `jrevdct.c`, `xvididct.c` - large IDCT DSP files not attempted.
//!
//! Caveat for `dvbsubenc.c`: the C reference aborts (`av_assert0`) on
//! negative rectangle geometry or more than 256 palette entries; the port
//! returns `AVERROR(EINVAL)` instead, as it must never abort.

use rustmpeg_bitstream::PutBitContext;
use rustmpeg_codecs_image::dvbsubenc::{
    DvbSubtitle, DvbSubtitleContext, DvbSubtitleRect,
};
use rustmpeg_codecs_image::flvenc::{flv_encode_picture_header, FlvEncParams};
use rustmpeg_codecs_image::pngdsp;
use rustmpeg_util::rational::AVRational;
use rustmpeg_codecs_image::vc2enc_dwt::{
    Vc2DwtError, Vc2TransformContext, VC2_TRANSFORM_5_3, VC2_TRANSFORM_9_7,
    VC2_TRANSFORM_HAAR, VC2_TRANSFORM_HAAR_S, VC2_TRANSFORM_13_7,
};

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, p: 0 }
    }

    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes([
            self.b[self.p],
            self.b[self.p + 1],
            self.b[self.p + 2],
            self.b[self.p + 3],
        ]);
        self.p += 4;
        v
    }

    fn i32(&mut self) -> i32 {
        self.u32() as i32
    }

    fn i64(&mut self) -> i64 {
        let lo = self.u32() as u64;
        let hi = self.u32() as u64;
        (lo | (hi << 32)) as i64
    }

    fn u8(&mut self) -> u8 {
        let v = self.b[self.p];
        self.p += 1;
        v
    }

    fn bytes(&mut self, n: usize) -> &'a [u8] {
        let v = &self.b[self.p..self.p + n];
        self.p += n;
        v
    }
}

#[test]
fn vc2enc_dwt_matches_upstream_c() {
    let raw = include_bytes!("vc2enc_dwt/cases.bin");
    let mut r = Rd::new(raw);
    let mut cases = 0usize;
    let mut per_transform = [0usize; 7];
    while r.p < raw.len() {
        let transform = r.u32() as usize;
        let width = r.u32() as usize;
        let height = r.u32() as usize;
        let stride = r.u32() as usize;
        let p_stride = r.u32() as usize;
        let p_height = r.u32() as usize;
        let slice_w = r.u32() as usize;
        let slice_h = r.u32() as usize;
        let n = r.u32() as usize;
        let input: Vec<i32> = (0..n).map(|_| r.i32()).collect();
        let expected: Vec<i32> = (0..n).map(|_| r.i32()).collect();

        let mut t = Vc2TransformContext::init(p_stride, p_height, slice_w, slice_h);
        assert_eq!(t.padding(), (slice_h >> 1) * p_stride + (slice_w >> 1));
        assert_eq!(t.buffer_len(), (p_stride + slice_w) * (p_height + slice_h));

        let mut data = input;
        t.subband_dwt(transform, &mut data, stride, width, height)
            .expect("transform must succeed for an oracle case");
        for (i, (&got, &want)) in data.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                got, want,
                "transform {transform} {width}x{height} stride {stride} index {i}"
            );
        }
        cases += 1;
        per_transform[transform] += 1;
    }
    assert_eq!(r.p, raw.len());
    assert!(cases >= 100, "only {cases} cases");
    for tr in [
        VC2_TRANSFORM_9_7,
        VC2_TRANSFORM_5_3,
        VC2_TRANSFORM_HAAR,
        VC2_TRANSFORM_HAAR_S,
    ] {
        assert!(per_transform[tr] > 0, "no cases for transform {tr}");
    }
}

/// Any slice length, any dimensions: the transform may report an error but
/// must never panic or index out of bounds.
#[test]
fn vc2enc_dwt_truncation_and_bad_dims_never_panic() {
    let mut t = Vc2TransformContext::init(16, 8, 8, 8);
    for tr in [
        VC2_TRANSFORM_9_7,
        VC2_TRANSFORM_5_3,
        VC2_TRANSFORM_HAAR,
        VC2_TRANSFORM_HAAR_S,
        VC2_TRANSFORM_13_7,
    ] {
        for len in 0..300usize {
            let mut data = vec![0x5a5a_5a5ai32; len];
            let _ = t.subband_dwt(tr, &mut data, 7, 3, 2);
        }
        // Dimensions far beyond the slice the context was sized for: all
        // context accesses are bounds-checked, so this cannot panic.
        let mut data = vec![7i32; 4096];
        for h in 0..=8usize {
            for w in 0..=8usize {
                let _ = t.subband_dwt(tr, &mut data, 32, w, h);
            }
        }
        let mut huge = vec![1i32; 1 << 16];
        let _ = t.subband_dwt(tr, &mut huge, 256, 120, 120);
    }
    // Unsupported table entries are errors, not crashes.
    let mut data = vec![0i32; 64];
    assert_eq!(
        t.subband_dwt(VC2_TRANSFORM_13_7, &mut data, 8, 2, 2),
        Err(Vc2DwtError::UnsupportedTransform)
    );
}

// ------------------------------------------------------------------ pngdsp

#[test]
fn pngdsp_matches_upstream_c() {
    let raw = include_bytes!("pngdsp/cases.bin");
    let mut r = Rd::new(raw);
    let (mut n_l2, mut n_paeth) = (0usize, 0usize);
    while r.p < raw.len() {
        match r.u8() {
            0 => {
                let w = r.u32() as usize;
                let s1 = r.bytes(w).to_vec();
                let s2 = r.bytes(w).to_vec();
                let expected = r.bytes(w).to_vec();
                let mut dst = vec![0xAAu8; w];
                pngdsp::add_bytes_l2(&mut dst, &s1, &s2, w);
                assert_eq!(dst, expected, "add_bytes_l2 case {n_l2} w={w}");
                n_l2 += 1;
            }
            1 => {
                let bpp = r.u32() as usize;
                let w = r.u32() as usize;
                let dst_pos = r.u32() as usize;
                let top_pos = r.u32() as usize;
                let buf_len = r.u32() as usize;
                let top_len = r.u32() as usize;
                let mut buf = r.bytes(buf_len).to_vec();
                let top = r.bytes(top_len).to_vec();
                let src = r.bytes(w).to_vec();
                let expected = r.bytes(buf_len).to_vec();
                pngdsp::add_paeth_prediction(&mut buf, dst_pos, &src, &top, top_pos, w, bpp);
                assert_eq!(buf, expected, "paeth case {n_paeth} bpp={bpp} w={w}");
                n_paeth += 1;
            }
            k => panic!("bad case kind {k}"),
        }
    }
    assert_eq!(r.p, raw.len());
    assert!(n_l2 >= 100 && n_paeth >= 100, "l2={n_l2} paeth={n_paeth}");
}

/// Short buffers and oversized counts must not panic.
#[test]
fn pngdsp_degenerate_inputs_never_panic() {
    let mut dst = [0u8; 4];
    pngdsp::add_bytes_l2(&mut dst, &[1, 2], &[3], 100);
    let mut buf = [7u8; 8];
    for bpp in 0..=10usize {
        for w in [0usize, 1, 5, 100] {
            for pos in 0..=8usize {
                pngdsp::add_paeth_prediction(&mut buf, pos, &[1; 100], &[2; 8], pos, w, bpp);
            }
        }
    }
}
// ------------------------------------------------------------------ flvenc

#[test]
fn flvenc_matches_upstream_c() {
    let raw = include_bytes!("flvenc/cases.bin");
    let mut r = Rd::new(raw);
    let mut n = 0usize;
    while r.p < raw.len() {
        let width = r.i32();
        let height = r.i32();
        let pict_type = r.u32();
        let qscale = r.i32();
        let picture_number = r.i64();
        let tb_num = r.i32();
        let tb_den = r.i32();
        let bits = r.u32() as usize;
        let expected = r.bytes((bits + 7) / 8).to_vec();

        let mut pb = PutBitContext::new();
        flv_encode_picture_header(
            &mut pb,
            &FlvEncParams {
                picture_number,
                time_base: AVRational::new(tb_num, tb_den),
                width,
                height,
                pict_type_p: pict_type == 2,
                qscale,
            },
        );
        assert_eq!(
            pb.put_bits_count() as usize, bits,
            "case {n}: {width}x{height} q={qscale} pn={picture_number} tb={tb_num}/{tb_den}"
        );
        let out = pb.finish();
        assert_eq!(
            out, expected,
            "case {n}: {width}x{height} q={qscale} pn={picture_number} tb={tb_num}/{tb_den}"
        );
        n += 1;
    }
    assert_eq!(r.p, raw.len());
    assert!(n > 2000, "only {n} cases");
}

/// Degenerate parameters (zero time base denominator, negative sizes and a
/// picture number that overflows the int64 product) must not panic.
#[test]
fn flvenc_degenerate_params_never_panic() {
    for &(w, h, q, pn, num, den) in &[
        (0i32, 0i32, 0i32, 0i64, 0i32, 0i32),
        (-1, -1, 63, i64::MAX, 1, 0),
        (i32::MAX, i32::MIN, -5, i64::MIN, i32::MAX, -1),
        (256, 256, 32, 1, 1, 0),
    ] {
        let mut pb = PutBitContext::new();
        flv_encode_picture_header(
            &mut pb,
            &FlvEncParams {
                picture_number: pn,
                time_base: AVRational::new(num, den),
                width: w,
                height: h,
                pict_type_p: true,
                qscale: q,
            },
        );
        let _ = pb.finish();
    }
}
// ---------------------------------------------------------------- dvbsubenc

#[test]
fn dvbsubenc_matches_upstream_c() {
    let raw = include_bytes!("dvbsubenc/cases.bin");
    let mut r = Rd::new(raw);
    let mut n = 0usize;
    while r.p < raw.len() {
        let min_bpp = r.i32();
        let object_version = r.i32();
        let width = r.i32();
        let height = r.i32();
        let buf_size = r.u32() as usize;
        let num_rects = r.u32() as usize;
        let mut rects = Vec::with_capacity(num_rects);
        for _ in 0..num_rects {
            let x = r.i32();
            let y = r.i32();
            let w = r.i32();
            let h = r.i32();
            let nb_colors = r.i32();
            let nbytes = if w > 0 && h > 0 {
                w as usize * h as usize
            } else {
                0
            };
            let bitmap = r.bytes(nbytes).to_vec();
            let palette: Vec<u32> = (0..nb_colors).map(|_| r.u32()).collect();
            rects.push(DvbSubtitleRect {
                x,
                y,
                w,
                h,
                nb_colors,
                bitmap,
                palette,
            });
        }
        let expected_ret = r.i32();
        let expected = r.bytes(buf_size).to_vec();

        let mut out = vec![0xAAu8; buf_size];
        let mut ctx = DvbSubtitleContext {
            object_version,
            min_bpp,
        };
        let ret = ctx.encode(
            &DvbSubtitle { rects },
            &mut out,
            buf_size,
            width,
            height,
        );
        assert_eq!(ret, expected_ret, "case {n}: return value");
        assert_eq!(out, expected, "case {n}: output buffer");
        if ret >= 0 {
            assert_eq!(ctx.object_version, (object_version + 1) & 0xf);
        } else {
            assert_eq!(ctx.object_version, object_version);
        }
        n += 1;
    }
    assert_eq!(r.p, raw.len());
    assert!(n >= 10, "only {n} cases");
}

/// Random/truncated rectangles, tiny output buffers and invalid context
/// values must produce an error code, never a panic.
#[test]
fn dvbsubenc_malformed_inputs_never_panic() {
    let mut state = 0x1234_5678u32;
    let mut rnd = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state
    };
    for case in 0..300 {
        let nrects = (rnd() % 4) as usize;
        let mut rects = Vec::new();
        for _ in 0..nrects {
            let w = (rnd() % 40) as i32 - 2;
            let h = (rnd() % 40) as i32 - 2;
            let nb_colors = (rnd() % 300) as i32;
            let nbytes = if w > 0 && h > 0 { (w * h) as usize } else { 0 };
            rects.push(DvbSubtitleRect {
                x: rnd() as i32,
                y: rnd() as i32,
                w,
                h,
                nb_colors,
                bitmap: (0..nbytes).map(|_| rnd() as u8).collect(),
                palette: (0..nb_colors.max(0)).map(|_| rnd()).collect(),
            });
        }
        let buf_size = (rnd() % 200) as usize;
        let mut out = vec![0u8; buf_size];
        let mut ctx = DvbSubtitleContext {
            object_version: (rnd() % 20) as i32,
            min_bpp: [2, 3, 4, 8, 16][(rnd() % 5) as usize],
        };
        let _ = ctx.encode(
            &DvbSubtitle { rects },
            &mut out,
            buf_size,
            (rnd() % 4) as i32 - 1,
            (rnd() % 4) as i32 - 1,
        );
        let _ = case;
    }
}