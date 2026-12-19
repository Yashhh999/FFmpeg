//! `libavutil/float2half.c` + `float2half.h` (release/9.1) port: the
//! float32 → float16 conversion tables.
//!
//! The C header has two implementations selected by `HAVE_FAST_FLOAT16`:
//! the compiler's `_Float16` conversion, or the reference table lookup. This
//! port implements the table path literally (the reference build of
//! release/9.1 has `HAVE_FAST_FLOAT16 0`); the hardware conversion path is a
//! platform optimisation with different NaN-payload behaviour and is not
//! modeled.
//!
//! [`Float2HalfTables`] is the C struct (512 × `uint16_t` + 512 × `uint8_t`,
//! 1536 bytes on the x86-64 oracle); [`ff_init_float2half_tables`] fills it
//! exactly like the C loop and [`float2half`] is the header's inline
//! conversion. Note that the table path truncates the mantissa (it is not
//! round-to-nearest), so small signalling-NaN payloads collapse to infinity
//! and denormals are not rounded up; that is the upstream behaviour.

/// `Float2HalfTables` (`float2half.h`), with the non-`HAVE_FAST_FLOAT16`
/// members.
#[derive(Clone)]
pub struct Float2HalfTables {
    /// `uint16_t basetable[512]`.
    pub basetable: [u16; 512],
    /// `uint8_t shifttable[512]`.
    pub shifttable: [u8; 512],
}

impl Default for Float2HalfTables {
    /// The C struct is uninitialized until
    /// [`ff_init_float2half_tables`] runs; the Rust value starts zeroed.
    fn default() -> Self {
        Self {
            basetable: [0; 512],
            shifttable: [0; 512],
        }
    }
}

/// `ff_init_float2half_tables()`: fill the 512-entry base/shift tables from
/// the biased float32 exponent `e = i - 127`.
pub fn ff_init_float2half_tables(t: &mut Float2HalfTables) {
    for i in 0..256usize {
        let e = i as i32 - 127;

        if e < -24 {
            // Very small numbers map to zero
            t.basetable[i | 0x000] = 0x0000;
            t.basetable[i | 0x100] = 0x8000;
            t.shifttable[i | 0x000] = 24;
            t.shifttable[i | 0x100] = 24;
        } else if e < -14 {
            // Small numbers map to denorms
            t.basetable[i | 0x000] = 0x0400 >> (-e - 14);
            t.basetable[i | 0x100] = (0x0400 >> (-e - 14)) | 0x8000;
            t.shifttable[i | 0x000] = (-e - 1) as u8;
            t.shifttable[i | 0x100] = (-e - 1) as u8;
        } else if e <= 15 {
            // Normal numbers just lose precision
            t.basetable[i | 0x000] = ((e + 15) << 10) as u16;
            t.basetable[i | 0x100] = (((e + 15) << 10) | 0x8000) as u16;
            t.shifttable[i | 0x000] = 13;
            t.shifttable[i | 0x100] = 13;
        } else if e < 128 {
            // Large numbers map to Infinity
            t.basetable[i | 0x000] = 0x7C00;
            t.basetable[i | 0x100] = 0xFC00;
            t.shifttable[i | 0x000] = 24;
            t.shifttable[i | 0x100] = 24;
        } else {
            // Infinity and NaN's stay Infinity and NaN's
            t.basetable[i | 0x000] = 0x7C00;
            t.basetable[i | 0x100] = 0xFC00;
            t.shifttable[i | 0x000] = 13;
            t.shifttable[i | 0x100] = 13;
        }
    }
}

/// `float2half()` (the `!HAVE_FAST_FLOAT16` branch): table lookup plus
/// truncated mantissa shift. `f` is the float32 bit pattern
/// (`av_float2int`).
#[inline]
#[must_use]
pub fn float2half(f: u32, t: &Float2HalfTables) -> u16 {
    let idx = ((f >> 23) & 0x1ff) as usize;
    t.basetable[idx].wrapping_add(((f & 0x007f_ffff) >> t.shifttable[idx]) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_size_and_boundaries() {
        // sizeof(Float2HalfTables) == 512*2 + 512 == 1536.
        assert_eq!(std::mem::size_of::<Float2HalfTables>(), 512 * 2 + 512);

        let mut t = Float2HalfTables::default();
        assert!(t.basetable.iter().all(|&v| v == 0));
        assert!(t.shifttable.iter().all(|&v| v == 0));

        ff_init_float2half_tables(&mut t);
        // exponent 0 (e = -127): maps to zero
        assert_eq!(t.basetable[0], 0x0000);
        assert_eq!(t.shifttable[0], 24);
        assert_eq!(t.basetable[0x100], 0x8000);
        // first denormal (e = -24)
        assert_eq!(t.basetable[103], 0x0001);
        assert_eq!(t.shifttable[103], 23);
        // smallest normal (e = -14)
        assert_eq!(t.basetable[113], 0x0400);
        assert_eq!(t.shifttable[113], 13);
        // largest normal (e = 15)
        assert_eq!(t.basetable[142], 0x7800);
        assert_eq!(t.shifttable[142], 13);
        // first "large" exponent (e = 16) maps to infinity
        assert_eq!(t.basetable[143], 0x7c00);
        assert_eq!(t.shifttable[143], 24);
        // infinity/NaN
        assert_eq!(t.basetable[255], 0x7c00);
        assert_eq!(t.shifttable[255], 13);
        assert_eq!(t.basetable[255 | 0x100], 0xfc00);
    }

    #[test]
    fn conversion_known_values() {
        let mut t = Float2HalfTables::default();
        ff_init_float2half_tables(&mut t);
        assert_eq!(float2half(0x0000_0000, &t), 0x0000);
        assert_eq!(float2half(0x8000_0000, &t), 0x8000);
        assert_eq!(float2half(0x3f80_0000, &t), 0x3c00); // 1.0
        assert_eq!(float2half(0xbf80_0000, &t), 0xbc00); // -1.0
        assert_eq!(float2half(0x3f00_0000, &t), 0x3800); // 0.5
        assert_eq!(float2half(0x7f80_0000, &t), 0x7c00); // +inf
        assert_eq!(float2half(0xff80_0000, &t), 0xfc00); // -inf
        assert_eq!(float2half(0x7fc0_0000, &t), 0x7e00); // qNaN keeps payload
                                                         // Truncation, not rounding: the largest float below 1.0 maps to
                                                         // 0x3bff (the next mantissa is dropped), and a tiny NaN payload
                                                         // collapses to infinity.
        assert_eq!(float2half(0x3f7f_ffff, &t), 0x3bff);
        assert_eq!(float2half(0x7f80_0001, &t), 0x7c00);
    }
}
