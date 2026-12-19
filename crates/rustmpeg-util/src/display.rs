//! `libavutil/display.c` (release/9.1) port: the 3x3 display transformation
//! matrix helpers from `display.h`.
//!
//! The matrix is a fixed-point `[i32; 9]`: elements `a b u / c d v / x y w`
//! are 16.16 except `u`, `v`, `w` which are 2.30. The C code converts with
//! `CONV_FP`/`CONV_DB` macros; both are ported literally (the cast in
//! `CONV_DB` truncates toward zero like the C `(int32_t)` conversion for the
//! in-range values this API produces).
//!
//! API mapping vs the C header: the `int32_t matrix[9]` parameter is a
//! `&[i32; 9]` (`&mut` for the setters).

/// `M_PI` (math.h).
const M_PI: f64 = std::f64::consts::PI;

/// `CONV_FP(x)`: 16.16 fixed point to double.
#[inline]
fn conv_fp(x: i32) -> f64 {
    x as f64 / (1 << 16) as f64
}

/// `CONV_DB(x)`: double to 16.16 fixed point (C cast truncates toward zero).
#[inline]
fn conv_db(x: f64) -> i32 {
    (x * (1 << 16) as f64) as i32
}

/// `av_display_rotation_get()`: extract the rotation component in degrees
/// (counterclockwise), or NaN for a singular matrix.
pub fn av_display_rotation_get(matrix: &[i32; 9]) -> f64 {
    let scale0 = conv_fp(matrix[0]).hypot(conv_fp(matrix[3]));
    let scale1 = conv_fp(matrix[1]).hypot(conv_fp(matrix[4]));

    if scale0 == 0.0 || scale1 == 0.0 {
        return f64::NAN;
    }

    let rotation = (conv_fp(matrix[1]) / scale1)
        .atan2(conv_fp(matrix[0]) / scale0)
        * 180.0
        / M_PI;

    -rotation
}

/// `av_display_rotation_set()`: initialize a pure clockwise rotation matrix.
pub fn av_display_rotation_set(matrix: &mut [i32; 9], angle: f64) {
    // C: double radians = -angle * M_PI / 180.0f; (180.0f promotes to 180.0)
    let radians = -angle * M_PI / 180.0;
    let c = radians.cos();
    let s = radians.sin();

    *matrix = [0; 9];

    matrix[0] = conv_db(c);
    matrix[1] = conv_db(-s);
    matrix[3] = conv_db(s);
    matrix[4] = conv_db(c);
    matrix[8] = 1 << 30;
}

/// `av_display_matrix_flip()`: flip the matrix horizontally and/or vertically.
pub fn av_display_matrix_flip(matrix: &mut [i32; 9], hflip: i32, vflip: i32) {
    let flip = [
        1 - 2 * (hflip != 0) as i32,
        1 - 2 * (vflip != 0) as i32,
        1,
    ];

    if hflip != 0 || vflip != 0 {
        for i in 0..9 {
            matrix[i] *= flip[i % 3];
        }
    }
}
