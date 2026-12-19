//! Chinese AVS video (AVS1-P16, Broadcasting profile) AEC decoder -
//! port of `libavcodec/cavs_aec.c` (`ff_cavs_aec_init`).
//!
//! Clause numbers refer to GY/T 257.1-2012. The renormalization loops end
//! with the buffer, so truncated input terminates.

use rustmpeg_bitstream::reader::GetBitContext;

/// `CAVS_AEC_NUM_CTX`.
pub const CAVS_AEC_NUM_CTX: usize = 323;
/// `CAVS_AEC_LGPMPS_INIT`.
pub const CAVS_AEC_LGPMPS_INIT: u16 = 1023;
/// `CAVS_AEC_RT1_INIT`.
pub const CAVS_AEC_RT1_INIT: i32 = 0xFF;

/// `CAVSAECModel` (cavs_aec.h).
#[derive(Clone, Copy, Default)]
pub struct CavsAecModel {
    /// more probable symbol, 1 bit, init 0
    pub mps: u8,
    /// adaptation counter, 2 bits, init 0
    pub cycno: u8,
    /// log domain P(MPS), 11 bits, init 1023
    pub lg_pmps: u16,
}

/// `CAVSAECContext` (cavs_aec.h). The `GetBitContext *gb` member is passed
/// to [`ff_cavs_aec_init`] instead of being stored.
pub struct CavsAecContext {
    /// range exponent, init 0 (rS1)
    pub rs1: i32,
    /// range mantissa, init 0xFF (rT1)
    pub rt1: i32,
    /// offset exponent (valueS)
    pub vs: i32,
    /// offset mantissa, 9 bits inside a call (valueT)
    pub vt: i32,
    /// context models, 8.4.2.1
    pub ctx: [CavsAecModel; CAVS_AEC_NUM_CTX],
}

impl Default for CavsAecContext {
    fn default() -> Self {
        Self {
            rs1: 0,
            rt1: 0,
            vs: 0,
            vt: 0,
            ctx: [CavsAecModel::default(); CAVS_AEC_NUM_CTX],
        }
    }
}

/// `ff_cavs_aec_init`.
pub fn ff_cavs_aec_init(aec: &mut CavsAecContext, gb: &mut GetBitContext) {
    for m in aec.ctx.iter_mut() {
        m.mps = 0;
        m.cycno = 0;
        m.lg_pmps = CAVS_AEC_LGPMPS_INIT;
    }

    aec.rs1 = 0;
    aec.rt1 = CAVS_AEC_RT1_INIT;
    aec.vs = 0;
    aec.vt = gb.get_bits(9) as i32;
    while ((aec.vt >> 8) & 0x01) == 0 && gb.bits_left() > 0 {
        aec.vt = aec.vt.wrapping_shl(1) | gb.get_bits1() as i32;
        aec.vs += 1;
    }
    aec.vt &= 0xFF;
}
