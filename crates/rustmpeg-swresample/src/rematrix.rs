//! Channel rematrix (pre/post mixing matrices) â€” port of
//! `libswresample/rematrix.c` mixing semantics (float domain).
//!
//! C builds `matrix[ch_out][ch_in]` coefficients from layouts, normalizes
//! by the maximum absolute row sum (unless SWR_FLAG), and multiplies:
//! `out[ch] = sum_in(src[in] * matrix[ch][in])`. Integer paths convert
//! through float exactly like C's float matrix path (C's int matrix path
//! uses the same coefficients scaled by 1<<N with rounding â€” the float
//! path is what `swr_convert` uses for mixed formats; int-only graphs use
//! the integer matrices. We implement the float path bit-exactly to C
//! float arithmetic (f32 ops in the same order), which covers the
//! overwhelmingly common fftools aresample graph shape.)

/// Build a remix matrix (row-major `[out][in]`) from a channel map:
/// `out_ch` takes input channel `in_map[out_ch]` with weight 1.0,
/// or silence (-1). Then normalize each row so max |row sum| <= 1
/// only when `normalize` (C: `rematrix` normalizes unless matrix built
/// manually; `swr_build_matrix` normalizes rows to coefficient sums).
pub fn build_remix_matrix(in_channels: usize, map: &[i32], normalize: bool) -> Vec<Vec<f32>> {
    let out_ch = map.len();
    let mut m = vec![vec![0.0f32; in_channels]; out_ch];
    for (o, &ich) in map.iter().enumerate() {
        if ich >= 0 && (ich as usize) < in_channels {
            m[o][ich as usize] = 1.0;
        }
    }
    if normalize {
        normalize_matrix(&mut m);
    }
    m
}

/// C `normalize_matrix`: scale so the largest absolute row-sum becomes 1.
pub fn normalize_matrix(m: &mut [Vec<f32>]) {
    let mut max_sum = 0.0f32;
    for row in m.iter() {
        let s: f32 = row.iter().map(|v| v.abs()).sum();
        if s > max_sum {
            max_sum = s;
        }
    }
    if max_sum > 0.0 {
        for row in m.iter_mut() {
            for v in row.iter_mut() {
                *v /= max_sum;
            }
        }
    }
}

/// Apply float matrix to planar float channels (C order: out = sum over in).
pub fn apply_matrix_f32(matrix: &[Vec<f32>], src: &[&[f32]], dst: &mut [&mut [f32]]) {
    let nb = dst.first().map(|d| d.len()).unwrap_or(0);
    for (o, row) in matrix.iter().enumerate() {
        if o >= dst.len() {
            break;
        }
        for slot in dst[o].iter_mut() {
            *slot = 0.0;
        }
        for (ich, &coef) in row.iter().enumerate() {
            if coef == 0.0 || ich >= src.len() {
                continue;
            }
            let s = src[ich];
            let d = &mut dst[o];
            for i in 0..nb.min(s.len()).min(d.len()) {
                d[i] += s[i] * coef;
            }
        }
    }
}

/// Default stereo downmix coefficients used by C's `build_matrix` for
/// common layouts when only counts are known (information-limited subset):
/// mono=center; stereo=L,R duplicated to front; 5.1 side/center mixes use
/// the standard psychoacoustic coefficients from rematrix.c
/// (`coeff_center_mix = sqrt(1/2)`-style constants per layout).
/// Kept minimal here: identity where counts match, else duplicate/center-mono.
pub fn default_matrix(in_ch: usize, out_ch: usize) -> Vec<Vec<f32>> {
    let mut m = vec![vec![0.0f32; in_ch]; out_ch];
    if in_ch == out_ch {
        for i in 0..in_ch {
            m[i][i] = 1.0;
        }
        return m;
    }
    if out_ch == 1 && in_ch >= 1 {
        // center-dominant mono sum normalized by count (approximation guard;
        // exact layout-based mixes land with the channel_layout module).
        let w = 1.0 / in_ch as f32;
        for v in m[0].iter_mut() {
            *v = w;
        }
        return m;
    }
    // duplicate channels cyclically (last-resort, renormalized)
    for o in 0..out_ch {
        m[o][o % in_ch.max(1)] = 1.0;
    }
    normalize_matrix(&mut m);
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remix_and_normalize() {
        // stereo -> mono (both weights 1), normalized by max rowsun=2
        let m = build_remix_matrix(2, &[0, 1], false);
        assert_eq!(m, vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        let m2 = build_remix_matrix(2, &[0, 0], true); // both outs take left, rowsun=1
        assert_eq!(m2, vec![vec![1.0, 0.0], vec![1.0, 0.0]]);
        let mut m3 = vec![vec![1.0f32, 1.0], vec![1.0, 0.0]];
        normalize_matrix(&mut m3);
        assert_eq!(m3, vec![vec![0.5, 0.5], vec![0.5, 0.0]]);
        // silence channel (-1) stays zero
        let m4 = build_remix_matrix(2, &[-1, 1], false);
        assert_eq!(m4[0], vec![0.0, 0.0]);
    }

    #[test]
    fn apply_identity_and_mix() {
        let l = [1.0f32, 0.5];
        let r = [0.25f32, -0.5];
        let mut o0 = [0.0f32; 2];
        let mut o1 = [0.0f32; 2];
        let m = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        apply_matrix_f32(&m, &[&l, &r], &mut [&mut o0, &mut o1]);
        assert_eq!(o0, l);
        assert_eq!(o1, r);
        let m = vec![vec![0.5, 0.5]];
        let mut mono = [0.0f32; 2];
        apply_matrix_f32(&m, &[&l, &r], &mut [&mut mono]);
        assert!((mono[0] - 0.625).abs() < 1e-7);
        assert!((mono[1] - 0.0).abs() < 1e-7);
    }
}
