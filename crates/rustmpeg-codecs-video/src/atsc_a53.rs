#![allow(clippy::unreadable_literal)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::doc_markdown)]
//! ATSC A/53 Part 4 closed captions: SEI packing and parsing.
//!
//! Literal port of `libavcodec/atsc_a53.c` (FFmpeg release/9.1).
//!
//! The C API passes `void **data` and `AVBufferRef **pbuf`; the Rust port uses
//! `&mut Option<Vec<u8>>` and `&mut Option<AVBufferRef>`. Allocation failure is
//! modelled with `Vec::try_reserve_exact`, returning `AVERROR(ENOMEM)` exactly
//! where C returns it. No input can make the port panic: every slice index is
//! guarded by the same checks as the C code.

use rustmpeg_util::buffer::{av_buffer_realloc, AVBufferRef};
use rustmpeg_util::error::{averror, AVERROR_INVALIDDATA};
use rustmpeg_util::frame::{av_frame_get_side_data, frame_side_data, AVFrame};

/// `ff_alloc_a53_sei()`: check the frame for A53 side data and allocate and
/// fill an SEI message with the A53 info.
///
/// `data` receives `None` when the frame carries no A53 side data; otherwise
/// it receives `prefix_len` zero bytes followed by the SEI message and
/// `sei_size` is set to the message length.
pub fn ff_alloc_a53_sei(
    frame: Option<&AVFrame>,
    prefix_len: usize,
    data: &mut Option<Vec<u8>>,
    sei_size: &mut usize,
) -> i32 {
    let side_data = frame.and_then(|f| av_frame_get_side_data(f, frame_side_data::A53_CC));

    let Some(side_data) = side_data else {
        *data = None;
        return 0;
    };

    let cc_data = side_data.data();
    *sei_size = cc_data.len() + 11;

    let total = *sei_size + prefix_len;
    let mut buf: Vec<u8> = Vec::new();
    if buf.try_reserve_exact(total).is_err() {
        *data = None;
        return averror(12); // AVERROR(ENOMEM)
    }
    buf.resize(total, 0);

    let sei_data = &mut buf[prefix_len..];
    // Country code.
    sei_data[0] = 181;
    sei_data[1] = 0;
    sei_data[2] = 49;

    // 'GA94' is standard in North America for ATSC; written as AV_WL32 of
    // MKTAG('G','A','9','4'), i.e. the four characters in order.
    sei_data[3..7].copy_from_slice(b"GA94");
    sei_data[7] = 3;
    sei_data[8] = ((cc_data.len() / 3) & 0x1f) as u8 | 0x40;
    sei_data[9] = 0;

    sei_data[10..10 + cc_data.len()].copy_from_slice(cc_data);
    sei_data[cc_data.len() + 10] = 255;

    *data = Some(buf);
    0
}

/// `ff_parse_a53_cc()`: parse a data array for ATSC A/53 Part 4 closed
/// captions and append them to `pbuf`.
///
/// Returns the number of closed captions parsed on success, a negative error
/// code on failure, or 0 if the payload carries no captions (`pbuf` is then
/// untouched).
pub fn ff_parse_a53_cc(pbuf: &mut Option<AVBufferRef>, data: &[u8]) -> i32 {
    if data.len() < 3 {
        return AVERROR_INVALIDDATA;
    }

    if data[0] != 0x3 {
        // user_data_type_code
        return 0;
    }

    if data[1] & 0x40 == 0 {
        // process_cc_data_flag
        return 0;
    }

    let cc_count = i32::from(data[1] & 0x1F);
    if cc_count == 0 {
        return 0;
    }

    // Content of data[2] is reserved.
    // 3 bytes per CC plus one byte marker_bits at the end.
    if (cc_count as usize) * 3 >= data.len() - 3 {
        return AVERROR_INVALIDDATA;
    }

    let old_size = pbuf.as_ref().map_or(0, AVBufferRef::size);
    let new_size = old_size + (cc_count as usize) * 3;

    if new_size > i32::MAX as usize {
        return AVERROR_INVALIDDATA;
    }

    // Allow merging of the cc data from two fields.
    let ret = av_buffer_realloc(pbuf, new_size);
    if ret < 0 {
        return ret;
    }

    let Some(buf) = pbuf.as_mut() else {
        return AVERROR_INVALIDDATA;
    };
    // Use of av_buffer_realloc assumes the buffer is writable; if it is not,
    // report an error instead of panicking (cannot happen after a successful
    // realloc).
    let Some(dst) = buf.data_mut() else {
        return averror(12);
    };
    dst[old_size..new_size].copy_from_slice(&data[3..3 + (cc_count as usize) * 3]);

    cc_count
}


