//! FLV (Sorenson H.263 / Sorenson Spark) picture header - port of the
//! `ff_flv_encode_picture_header` function in `libavcodec/flvenc.c`.
//!
//! The C function takes an `MPVMainEncContext`; this port takes only the
//! fields it reads. Bits go into a [`PutBitContext`] exactly like the C
//! `put_bits` calls.

use rustmpeg_bitstream::PutBitContext;
use rustmpeg_util::rational::AVRational;

/// The `MPVMainEncContext`/`MPVEncContext` fields read by
/// `ff_flv_encode_picture_header`.
#[derive(Debug, Clone, Copy)]
pub struct FlvEncParams {
    /// `s->picture_number`.
    pub picture_number: i64,
    /// `s->c.avctx->time_base`.
    pub time_base: AVRational,
    /// `s->c.width`.
    pub width: i32,
    /// `s->c.height`.
    pub height: i32,
    /// `s->c.pict_type == AV_PICTURE_TYPE_P`.
    pub pict_type_p: bool,
    /// `s->c.qscale`.
    pub qscale: i32,
}

/// `ff_flv_encode_picture_header(MPVMainEncContext *const m)`.
pub fn flv_encode_picture_header(pb: &mut PutBitContext, s: &FlvEncParams) {
    // put_bits_assume_flushed(&s->pb) is a debug assertion only.

    pb.put_bits(17, 1);
    /* 0: H.263 escape codes 1: 11-bit escape codes */
    pb.put_bits(5, 1);
    // (((int64_t) picture_number * 30 * time_base.num) / time_base.den) & 0xff
    // The C expression multiplies in int64 and divides (by zero would be UB);
    // wrapping keeps every input defined and a zero denominator yields 0.
    let num = s
        .picture_number
        .wrapping_mul(30)
        .wrapping_mul(i64::from(s.time_base.num));
    let temporal_ref = if s.time_base.den == 0 {
        0
    } else {
        num.wrapping_div(i64::from(s.time_base.den))
    } & 0xff;
    pb.put_bits(8, temporal_ref as u64);

    let format = if s.width == 352 && s.height == 288 {
        2
    } else if s.width == 176 && s.height == 144 {
        3
    } else if s.width == 128 && s.height == 96 {
        4
    } else if s.width == 320 && s.height == 240 {
        5
    } else if s.width == 160 && s.height == 120 {
        6
    } else if s.width <= 255 && s.height <= 255 {
        0
    } else {
        1
    };
    pb.put_bits(3, format);
    if format == 0 {
        pb.put_bits(8, s.width as u32 as u64);
        pb.put_bits(8, s.height as u32 as u64);
    } else if format == 1 {
        pb.put_bits(16, s.width as u32 as u64);
        pb.put_bits(16, s.height as u32 as u64);
    }
    pb.put_bits(2, u64::from(s.pict_type_p)); /* PictureType */
    pb.put_bits(1, 1); /* DeblockingFlag: on */
    pb.put_bits(5, s.qscale as u32 as u64); /* Quantizer */
    pb.put_bits(1, 0); /* ExtraInformation */
}
