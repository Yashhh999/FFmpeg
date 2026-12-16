//! libavcodec/wmalosslessdec.c - WMA Lossless decoder.
//!
//! 1:1 port of FFmpeg release/9.1 `wmalosslessdec.c` (plus the
//! `lossless_audiodsp` scalar kernels it calls). The `wmalosslessdata.h`
//! tables no longer exist in 9.1 - every constant used by the decoder is
//! defined in the C file itself.
//!
//! Output formats match upstream `decode_init`:
//! - 16-bit streams -> `AV_SAMPLE_FMT_S16P` (one i16 plane per channel);
//! - 24-bit streams -> `AV_SAMPLE_FMT_S32P` (int32 planes carrying the
//!   24-bit value left-aligned, i.e. `sample << 8`).
//!
//! The decoder is packet based: ASF hands it `block_align`-sized packets
//! with a 4-bit sequence number and a bit reservoir so that frames may span
//! packet boundaries. Frame data is reassembled bit-exactly like the C
//! `PutBitContext`/`GetBitContext` pair and decoded with the CDLMS,
//! multi-channel LMS, inter-channel decorrelation and adaptive FIR stages.
//!
//! Supported: 1-8 channels (channel mask from extradata), 16/24-bit,
//! 6-14 bit frame sizes (44.1/48/96/192 kHz family), raw-PCM tiles,
//! seekable tiles, all decorrelation/LPC configurations the C parses.
//! Arithmetic coding is rejected exactly like upstream
//! (`AVERROR_PATCHWELCOME`).
//!
//! No `unsafe`, no panics on malformed input: every index the C trusts the
//! bitstream for is bounds-checked.

// Bit-exact C port: narrowing/wrapping casts, C-style index loops and the
// prev/pred style names are intentional and mirror wmalosslessdec.c.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::struct_excessive_bools,
    clippy::too_many_lines
)]

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_WMALOSSLESS;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA,
    AVERROR_PATCHWELCOME, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32P,
};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)` (no named constant in rustmpeg-util).
const AVERROR_EINVAL: i32 = -22;

// ---------------------------------------------------------------------------
// wmalosslessdec.c constants
// ---------------------------------------------------------------------------

const WMALL_MAX_CHANNELS: usize = 8;
const MAX_SUBFRAMES: usize = 32;
const MAX_ORDER: usize = 256;
const MAX_FRAMESIZE: usize = 32768;
const WMALL_BLOCK_MAX_BITS: i32 = 14;
const WMALL_BLOCK_MAX_SIZE: usize = 1 << WMALL_BLOCK_MAX_BITS;
const WMALL_COEFF_PAD_SIZE: usize = 16;

// ---------------------------------------------------------------------------
// small helpers (libavutil/common.h, intmath.h)
// ---------------------------------------------------------------------------

/// `av_log2(x)`: floor(log2(x)) for x > 0, 0 otherwise.
fn av_log2(x: i32) -> i32 {
    if x <= 0 {
        0
    } else {
        31 - (x as u32).leading_zeros() as i32
    }
}

/// `av_log2` for an unsigned value (`av_log2_c(unsigned)`).
fn av_log2_u(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros() as i32
    }
}

/// `av_ceil_log2(x) = av_log2((x - 1U) << 1)` - the `1U` makes the whole
/// expression unsigned, so it is well defined for every input.
fn av_ceil_log2(x: u32) -> i32 {
    av_log2_u(x.wrapping_sub(1).wrapping_shl(1))
}

/// `av_clip` (asserts amin <= amax upstream).
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `WMASIGN(x)`: 1 for positive, -1 for negative, 0 for zero.
fn wma_sign(x: i32) -> i32 {
    i32::from(x > 0) - i32::from(x < 0)
}

/// `scalarproduct_and_madd_int16_c` (lossless_audiodsp.c): `res` is
/// `unsigned`, `v1[i]` is used *before* its own `madd` update.
fn scalarproduct_and_madd_int16(
    v1: &mut [i16],
    v2: &[i16],
    v3: &[i16],
    order: usize,
    mul: i32,
) -> i32 {
    let mut res: u32 = 0;
    for i in 0..order {
        let a = v1.get(i).copied().unwrap_or(0) as i32;
        let b = v2.get(i).copied().unwrap_or(0) as i32;
        res = res.wrapping_add(a.wrapping_mul(b) as u32);
        let c = v3.get(i).copied().unwrap_or(0) as i32;
        if let Some(v) = v1.get_mut(i) {
            *v = a.wrapping_add(mul.wrapping_mul(c)) as i16;
        }
    }
    res as i32
}

/// `scalarproduct_and_madd_int32_c`: `res` is `int`, the product is done in
/// `uint32_t`, and `v1` is int16 storage updated like in the 16-bit twin.
fn scalarproduct_and_madd_int32(
    v1: &mut [i16],
    v2: &[i32],
    v3: &[i16],
    order: usize,
    mul: i32,
) -> i32 {
    let mut res: u32 = 0;
    for i in 0..order {
        let a = v1.get(i).copied().unwrap_or(0) as i32;
        let b = v2.get(i).copied().unwrap_or(0) as u32;
        res = res.wrapping_add((a as u32).wrapping_mul(b));
        let c = v3.get(i).copied().unwrap_or(0) as i32;
        if let Some(v) = v1.get_mut(i) {
            *v = a.wrapping_add(mul.wrapping_mul(c)) as i16;
        }
    }
    res as i32
}

/// `get_sbits_long` (get_bits.h): 0 for n == 0, else sign-extended read.
fn get_sbits_long(gb: &mut ReservoirBits, n: i32) -> i32 {
    if n == 0 { 0 } else { gb.get_sbits(n) }
}

/// `GetBitContext` in checked mode (`UNCHECKED_BITSTREAM_READER == 0`) with
/// an explicit bit size, exactly like the C frame-reservoir reader
/// `init_get_bits(&s->gb, s->frame_data, s->num_saved_bits)`.
///
/// The shared `rustmpeg_bitstream` reader derives `size_in_bits` from the
/// byte slice, which cannot express a non-byte-aligned bit count, and the C
/// deliberately reads (and clamps the index) up to 8 bits past
/// `size_in_bits`, so the reader must see the whole reservoir buffer,
/// including bytes left over from earlier packets. This type mirrors
/// `get_bits.h` literally (32/64-bit big-endian cache, `FFMIN(size_plus8,
/// index + n)` skip, direct-byte `get_bits1`).
struct ReservoirBits<'a> {
    buf: &'a [u8],
    index: i32,
    size_in_bits: i32,
    size_in_bits_plus8: i32,
}

impl<'a> ReservoirBits<'a> {
    fn new(buf: &'a [u8], size_in_bits: i32, index: i32) -> Self {
        let mut r = Self {
            buf,
            index: 0,
            size_in_bits,
            size_in_bits_plus8: size_in_bits + 8,
        };
        r.skip_bits_long(index);
        r
    }

    #[inline]
    fn buffer_at(&self, i: usize) -> u8 {
        self.buf.get(i).copied().unwrap_or(0)
    }

    /// `UPDATE_CACHE_BE_EXT(gb, 64, 32)`: `AV_RB64(buf + idx>>3) << (idx&7) >> 32`.
    #[inline]
    fn cache(&self) -> u32 {
        let byte_pos = (self.index >> 3) as usize;
        let shift = (self.index & 7) as u32;
        let mut v: u64 = 0;
        for k in 0..8 {
            v |= u64::from(self.buffer_at(byte_pos + k)) << (56 - 8 * k);
        }
        (v << shift >> 32) as u32
    }

    /// `SKIP_COUNTER`: `index = FFMIN(size_in_bits_plus8, index + n)`.
    #[inline]
    fn skip_counter(&mut self, n: i32) {
        self.index = (self.index + n).min(self.size_in_bits_plus8);
    }

    fn skip_bits_long(&mut self, n: i32) {
        let lo = -self.index;
        let hi = self.size_in_bits_plus8 - self.index;
        self.index += n.clamp(lo, hi);
    }

    fn get_bits_count(&self) -> i32 {
        self.index
    }

    fn bits_left(&self) -> i32 {
        self.size_in_bits - self.index
    }

    fn show_bits(&self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        let c = self.cache();
        if n >= 32 { c } else { c >> (32 - n) }
    }

    fn get_bits(&mut self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        let tmp = self.show_bits(n);
        self.skip_counter(n);
        tmp
    }

    /// Literal `get_bits1`: direct byte read, increment only below the clamp.
    fn get_bits1(&mut self) -> u32 {
        let index = self.index;
        let result = (self.buffer_at((index >> 3) as usize) << (index & 7)) >> 7;
        if index < self.size_in_bits_plus8 {
            self.index += 1;
        }
        u32::from(result)
    }

    fn get_bits_long(&mut self, n: i32) -> u32 {
        if n == 0 {
            0
        } else {
            // HAVE_FAST_64BIT: one 64-bit cache read + one clamped skip for
            // every n (the <= MIN_CACHE_BITS shortcut is value-identical).
            let tmp = self.show_bits(n);
            self.skip_counter(n);
            tmp
        }
    }

    fn get_bitsz(&mut self, n: i32) -> u32 {
        if n == 0 { 0 } else { self.get_bits(n) }
    }

    fn get_sbits(&mut self, n: i32) -> i32 {
        let tmp = self.show_bits(n);
        self.skip_counter(n);
        rustmpeg_bitstream::sign_extend32(tmp, n)
    }
}

// ---------------------------------------------------------------------------
// per-channel decode state
// ---------------------------------------------------------------------------

/// `WmallChannelCtx`.
#[derive(Clone)]
struct ChannelCtx {
    num_subframes: usize,
    subframe_len: [u16; MAX_SUBFRAMES],
    subframe_offsets: [u16; MAX_SUBFRAMES],
    cur_subframe: usize,
    decoded_samples: i32,
    transient_counter: i32,
}

impl ChannelCtx {
    fn new() -> Self {
        Self {
            num_subframes: 0,
            subframe_len: [0; MAX_SUBFRAMES],
            subframe_offsets: [0; MAX_SUBFRAMES],
            cur_subframe: 0,
            decoded_samples: 0,
            transient_counter: 0,
        }
    }
}

/// One `cdlms[ch][i]` cascade entry.
#[derive(Clone)]
struct Cdlms {
    order: i32,
    scaling: i32,
    coefsend: i32,
    bitsend: i32,
    coefs: Vec<i16>,
    /// Raw storage of the C `int32_t lms_prevvalues[]`. The 16-bit decoder
    /// aliases it through an `int16_t *` cast; [`Cdlms::prev16`] /
    /// [`Cdlms::set_prev16`] reproduce that little-endian aliasing safely.
    prevvalues: Vec<i32>,
    updates: Vec<i16>,
    recent: i32,
}

impl Cdlms {
    fn new() -> Self {
        Self {
            order: 0,
            scaling: 0,
            coefsend: 0,
            bitsend: 0,
            coefs: vec![0; MAX_ORDER + WMALL_COEFF_PAD_SIZE / 2],
            prevvalues: vec![0; MAX_ORDER * 2 + WMALL_COEFF_PAD_SIZE / 2],
            updates: vec![0; MAX_ORDER * 2 + WMALL_COEFF_PAD_SIZE / 2],
            recent: 0,
        }
    }

    /// `((int16_t *)lms_prevvalues)[k]` (x86 little-endian view).
    fn prev16(&self, k: usize) -> i16 {
        let w = self.prevvalues.get(k >> 1).copied().unwrap_or(0) as u32;
        if k & 1 == 0 {
            w as u16 as i16
        } else {
            (w >> 16) as u16 as i16
        }
    }

    /// `((int16_t *)lms_prevvalues)[k] = v`.
    fn set_prev16(&mut self, k: usize, v: i16) {
        let Some(dst) = self.prevvalues.get_mut(k >> 1) else {
            return;
        };
        let w = *dst as u32;
        *dst = if k & 1 == 0 {
            ((w & 0xffff_0000) | u32::from(v as u16)) as i32
        } else {
            ((w & 0xffff) | (u32::from(v as u16) << 16)) as i32
        };
    }

    /// `int32_t` view index of the C array.
    fn prev32(&self, k: usize) -> i32 {
        self.prevvalues.get(k).copied().unwrap_or(0)
    }

    fn set_prev32(&mut self, k: usize, v: i32) {
        if let Some(dst) = self.prevvalues.get_mut(k) {
            *dst = v;
        }
    }
}

// ---------------------------------------------------------------------------
// decoder state (WmallDecodeCtx)
// ---------------------------------------------------------------------------

struct WmallState {
    // ---- stream configuration (decode_init) ----
    len_prefix: bool,
    dynamic_range_compression: bool,
    bits_per_sample: i32,
    samples_per_frame: i32,
    log2_frame_size: i32,
    num_channels: usize,
    max_num_subframes: i32,
    subframe_len_bits: i32,
    min_samples_per_subframe: i32,
    b_v3rtm: bool,
    sample_rate: i32,
    sample_fmt: i32,
    channel_layout: u64,
    block_align: i32,
    max_frame_size: usize,

    // ---- packet decode state ----
    packet_offset: i32,
    packet_sequence_number: u32,
    num_saved_bits: i32,
    frame_offset: i32,
    /// Read position of the C `s->gb` inside the bit reservoir.
    gb_count: i32,
    /// Read position of the C `s->pgb` inside the current packet.
    pgb_count: i32,
    buf_bit_size: i32,
    next_packet_start: usize,
    packet_loss: bool,
    packet_done: bool,
    frame_data: Vec<u8>,
    /// Bit position of the C `PutBitContext s->pb` inside `frame_data`.
    pb_pos: i32,

    // ---- frame decode state ----
    frame_num: u32,
    drc_gain: u8,
    parsed_all_subframes: bool,
    cur_pts: i64,

    // ---- subframe / block state ----
    channels_for_cur_subframe: usize,
    channel_indexes_for_cur_subframe: [usize; WMALL_MAX_CHANNELS],

    channel: Vec<ChannelCtx>,

    // ---- WMA Lossless specific ----
    do_arith_coding: bool,
    do_ac_filter: bool,
    do_inter_ch_decorr: bool,
    do_mclms: bool,
    do_lpc: bool,

    acfilter_order: i32,
    acfilter_scaling: i32,
    acfilter_coeffs: [i16; 16],
    acfilter_prevvalues: Vec<[i32; 16]>,

    mclms_order: i32,
    mclms_scaling: i32,
    mclms_coeffs: Vec<i16>,
    mclms_coeffs_cur: Vec<i16>,
    mclms_prevvalues: Vec<i32>,
    mclms_updates: Vec<i32>,
    mclms_recent: i32,

    movave_scaling: i32,
    quant_stepsize: i32,

    cdlms: Vec<Vec<Cdlms>>,
    cdlms_ttl: [i32; WMALL_MAX_CHANNELS],

    is_channel_coded: [bool; WMALL_MAX_CHANNELS],
    update_speed: [i32; WMALL_MAX_CHANNELS],

    transient: [i32; WMALL_MAX_CHANNELS],
    transient_pos: [i32; WMALL_MAX_CHANNELS],
    seekable_tile: bool,

    ave_sum: [u32; WMALL_MAX_CHANNELS],

    channel_residues: Vec<Vec<i32>>,

    lpc_coefs: Vec<[i32; 40]>,
    lpc_order: i32,
    lpc_scaling: i32,
    lpc_intbits: i32,
}

impl WmallState {
    fn new(par: &AVCodecParameters) -> Result<Self, i32> {
        // decode_init: block_align sanity first.
        if par.block_align <= 0 || par.block_align > (1 << 21) {
            return Err(AVERROR_EINVAL);
        }
        let ed = &par.extradata;
        if ed.len() < 18 {
            // avpriv_request_sample("Unsupported extradata size")
            return Err(AVERROR_PATCHWELCOME);
        }
        let rich = |i: usize| -> u32 {
            ed.get(i).copied().unwrap_or(0) as u32
                | (ed.get(i + 1).copied().unwrap_or(0) as u32) << 8
                | (ed.get(i + 2).copied().unwrap_or(0) as u32) << 16
                | (ed.get(i + 3).copied().unwrap_or(0) as u32) << 24
        };
        let bits_per_sample = (ed[0] as i32) | (ed[1] as i32) << 8;
        let channel_mask = rich(2);
        let decode_flags = (ed[14] as u32) | (ed[15] as u32) << 8;
        let sample_fmt = match bits_per_sample {
            16 => AV_SAMPLE_FMT_S16P,
            24 => AV_SAMPLE_FMT_S32P,
            _ => return Err(AVERROR_INVALIDDATA),
        };

        let mut layout = par.ch_layout;
        if channel_mask != 0 {
            layout = ChannelLayout::from_mask(u64::from(channel_mask));
        }
        if layout.nb_channels > WMALL_MAX_CHANNELS as i32 {
            return Err(AVERROR_PATCHWELCOME);
        }
        let num_channels = layout.nb_channels.max(0) as usize;

        let sample_rate = par.sample_rate;
        let block_align = par.block_align;

        let mut st = Self {
            len_prefix: decode_flags & 0x40 != 0,
            dynamic_range_compression: decode_flags & 0x80 != 0,
            bits_per_sample,
            samples_per_frame: 0,
            log2_frame_size: av_log2(block_align) + 4,
            num_channels,
            max_num_subframes: 0,
            subframe_len_bits: 0,
            min_samples_per_subframe: 0,
            b_v3rtm: decode_flags & 0x100 != 0,
            sample_rate,
            sample_fmt,
            channel_layout: layout.mask,
            block_align,
            max_frame_size: MAX_FRAMESIZE * num_channels,
            packet_offset: 0,
            packet_sequence_number: 0,
            num_saved_bits: 0,
            frame_offset: 0,
            gb_count: 0,
            pgb_count: 0,
            buf_bit_size: 0,
            next_packet_start: 0,
            packet_loss: true,
            packet_done: false,
            frame_data: vec![0u8; MAX_FRAMESIZE * num_channels],
            pb_pos: 0,
            frame_num: 0,
            drc_gain: 0,
            parsed_all_subframes: false,
            cur_pts: i64::MIN,
            channels_for_cur_subframe: 0,
            channel_indexes_for_cur_subframe: [0; WMALL_MAX_CHANNELS],
            channel: (0..num_channels).map(|_| ChannelCtx::new()).collect(),
            do_arith_coding: false,
            do_ac_filter: false,
            do_inter_ch_decorr: false,
            do_mclms: false,
            do_lpc: false,
            acfilter_order: 0,
            acfilter_scaling: 0,
            acfilter_coeffs: [0; 16],
            acfilter_prevvalues: vec![[0i32; 16]; WMALL_MAX_CHANNELS],
            mclms_order: 0,
            mclms_scaling: 0,
            mclms_coeffs: vec![0; WMALL_MAX_CHANNELS * WMALL_MAX_CHANNELS * 32],
            mclms_coeffs_cur: vec![0; WMALL_MAX_CHANNELS * WMALL_MAX_CHANNELS],
            mclms_prevvalues: vec![0; WMALL_MAX_CHANNELS * 2 * 32],
            mclms_updates: vec![0; WMALL_MAX_CHANNELS * 2 * 32],
            mclms_recent: 0,
            movave_scaling: 0,
            quant_stepsize: 0,
            cdlms: (0..WMALL_MAX_CHANNELS)
                .map(|_| (0..9).map(|_| Cdlms::new()).collect())
                .collect(),
            cdlms_ttl: [0; WMALL_MAX_CHANNELS],
            is_channel_coded: [false; WMALL_MAX_CHANNELS],
            update_speed: [0; WMALL_MAX_CHANNELS],
            transient: [0; WMALL_MAX_CHANNELS],
            transient_pos: [0; WMALL_MAX_CHANNELS],
            seekable_tile: false,
            ave_sum: [0; WMALL_MAX_CHANNELS],
            channel_residues: (0..WMALL_MAX_CHANNELS)
                .map(|_| vec![0i32; WMALL_BLOCK_MAX_SIZE])
                .collect(),
            lpc_coefs: vec![[0i32; 40]; WMALL_MAX_CHANNELS],
            lpc_order: 0,
            lpc_scaling: 0,
            lpc_intbits: 0,
        };

        // samples_per_frame = 1 << ff_wma_get_frame_len_bits(rate, 3, flags)
        st.samples_per_frame = 1 << wma_get_frame_len_bits(sample_rate, 3, decode_flags);
        // C: av_assert0(samples_per_frame <= WMALL_BLOCK_MAX_SIZE)
        if st.samples_per_frame > WMALL_BLOCK_MAX_SIZE as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let log2_max_num_subframes = ((decode_flags & 0x38) >> 3) as i32;
        st.max_num_subframes = 1 << log2_max_num_subframes;
        st.subframe_len_bits = av_log2(log2_max_num_subframes) + 1;
        st.min_samples_per_subframe = st.samples_per_frame / st.max_num_subframes;
        if st.max_num_subframes > MAX_SUBFRAMES as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(st)
    }
}

/// `ff_wma_get_frame_len_bits` (wma_common.c) with `version == 3`.
fn wma_get_frame_len_bits(sample_rate: i32, version: i32, decode_flags: u32) -> i32 {
    let mut frame_len_bits = if sample_rate <= 16000 {
        9
    } else if sample_rate <= 22050 || (sample_rate <= 32000 && version == 1) {
        10
    } else if sample_rate <= 48000 || version < 3 {
        11
    } else if sample_rate <= 96000 {
        12
    } else {
        13
    };
    if version == 3 {
        let tmp = decode_flags & 0x6;
        if tmp == 0x2 {
            frame_len_bits += 1;
        } else if tmp == 0x4 {
            frame_len_bits -= 1;
        } else if tmp == 0x6 {
            frame_len_bits -= 2;
        }
    }
    frame_len_bits
}

impl WmallState {
    // -----------------------------------------------------------------
    // bit reservoir writer (PutBitContext subset)
    // -----------------------------------------------------------------

    fn put_bit(&mut self, bit: u32) {
        let p = self.pb_pos as usize;
        let idx = p >> 3;
        if idx < self.frame_data.len() {
            if bit != 0 {
                self.frame_data[idx] |= 0x80 >> (p & 7);
            } else {
                self.frame_data[idx] &= !(0x80u8 >> (p & 7));
            }
        }
        self.pb_pos += 1;
    }

    /// `put_bits`: MSB-first, only the low `n` bits of `value` are used.
    fn put_bits(&mut self, n: i32, value: u32) {
        for k in (0..n).rev() {
            self.put_bit((value >> k) & 1);
        }
    }

    /// `ff_copy_bits`: copy `length` bits MSB-first from `src`.
    fn copy_bits(&mut self, src: &[u8], length: i32) {
        for k in 0..length.max(0) {
            let k = k as usize;
            let bit = (src.get(k >> 3).copied().unwrap_or(0) >> (7 - (k & 7))) & 1;
            self.put_bit(u32::from(bit));
        }
    }

    /// `flush_put_bits` on the C copy: zero the padding bits of the final
    /// partial byte. The C `s->pb` itself is left untouched, so `pb_pos`
    /// does not advance.
    fn flush_pad(&mut self) {
        let mut p = self.pb_pos;
        while p & 7 != 0 {
            let idx = (p >> 3) as usize;
            if idx < self.frame_data.len() {
                self.frame_data[idx] &= !(0x80u8 >> (p & 7));
            }
            p += 1;
        }
    }

    // -----------------------------------------------------------------
    // save_bits: append packet bits to the reservoir
    // -----------------------------------------------------------------

    fn save_bits(&mut self, gb: &mut GetBitContext, len_in: i32, append: bool) {
        if !append {
            self.frame_offset = gb.get_bits_count() & 7;
            self.num_saved_bits = self.frame_offset;
            self.pb_pos = 0;
        }

        let mut len = len_in;
        let buflen = (self.num_saved_bits + len + 8) >> 3;
        if len <= 0 || buflen as usize > self.max_frame_size {
            // avpriv_request_sample("Too small input buffer")
            self.packet_loss = true;
            self.num_saved_bits = 0;
            return;
        }

        self.num_saved_bits += len;
        if append {
            let mut align = 8 - (gb.get_bits_count() & 7);
            align = align.min(len);
            let v = gb.get_bits(align);
            self.put_bits(align, v);
            len -= align;
            // the reader advanced by `align`; recompute the source offset
            let start = (gb.get_bits_count() >> 3) as usize;
            let buf = gb.buffer();
            let src = if start <= buf.len() { &buf[start..] } else { &[][..] };
            self.copy_bits(src, len);
        } else {
            let start = (gb.get_bits_count() >> 3) as usize;
            let buf = gb.buffer();
            let src = if start <= buf.len() { &buf[start..] } else { &[][..] };
            let n = self.num_saved_bits;
            self.copy_bits(src, n);
        }
        gb.skip_bits_long(len);
        self.flush_pad();

        // C: init_get_bits(&s->gb, s->frame_data, s->num_saved_bits);
        //    skip_bits(&s->gb, s->frame_offset);
        self.gb_count = self.frame_offset;
    }

    // -----------------------------------------------------------------
    // tile header / subframe length
    // -----------------------------------------------------------------

    /// `decode_subframe_length`.
    fn decode_subframe_length(&mut self, gb: &mut ReservoirBits, offset: i32) -> i32 {
        if offset == self.samples_per_frame - self.min_samples_per_subframe {
            return self.min_samples_per_subframe;
        }
        let len = av_log2(self.max_num_subframes - 1) + 1;
        let frame_len_ratio = gb.get_bits(len) as i32;
        let subframe_len = self.min_samples_per_subframe * (frame_len_ratio + 1);
        if !(self.min_samples_per_subframe..=self.samples_per_frame).contains(&subframe_len) {
            // "broken frame: subframe_len"
            return AVERROR_INVALIDDATA;
        }
        subframe_len
    }

    /// `decode_tilehdr`.
    fn decode_tilehdr(&mut self, gb: &mut ReservoirBits) -> i32 {
        let mut num_samples = [0u16; WMALL_MAX_CHANNELS];
        let mut contains_subframe = [false; WMALL_MAX_CHANNELS];
        let mut channels_for_cur_subframe = self.num_channels as i32;
        let mut fixed_channel_layout = false;
        let mut min_channel_len = 0i32;

        for c in 0..self.num_channels {
            self.channel[c].num_subframes = 0;
        }

        let tile_aligned = gb.get_bits1() != 0;
        if self.max_num_subframes == 1 || tile_aligned {
            fixed_channel_layout = true;
        }

        loop {
            let mut in_use = false;
            for c in 0..self.num_channels {
                if i32::from(num_samples[c]) == min_channel_len {
                    contains_subframe[c] = if fixed_channel_layout
                        || channels_for_cur_subframe == 1
                        || min_channel_len
                            == self.samples_per_frame - self.min_samples_per_subframe
                    {
                        true
                    } else {
                        gb.get_bits1() != 0
                    };
                    in_use |= contains_subframe[c];
                } else {
                    contains_subframe[c] = false;
                }
            }
            if !in_use {
                // "Found empty subframe"
                return AVERROR_INVALIDDATA;
            }

            let subframe_len = self.decode_subframe_length(gb, min_channel_len);
            if subframe_len <= 0 {
                return AVERROR_INVALIDDATA;
            }
            min_channel_len += subframe_len;
            for c in 0..self.num_channels {
                let chan = &mut self.channel[c];
                if contains_subframe[c] {
                    if chan.num_subframes >= MAX_SUBFRAMES {
                        return AVERROR_INVALIDDATA;
                    }
                    chan.subframe_len[chan.num_subframes] = subframe_len as u16;
                    num_samples[c] = num_samples[c].wrapping_add(subframe_len as u16);
                    chan.num_subframes += 1;
                    if i32::from(num_samples[c]) > self.samples_per_frame {
                        // "broken frame: channel len > samples_per_frame"
                        return AVERROR_INVALIDDATA;
                    }
                } else if i32::from(num_samples[c]) <= min_channel_len {
                    if i32::from(num_samples[c]) < min_channel_len {
                        channels_for_cur_subframe = 0;
                        min_channel_len = i32::from(num_samples[c]);
                    }
                    channels_for_cur_subframe += 1;
                }
            }
            if min_channel_len >= self.samples_per_frame {
                break;
            }
        }

        for c in 0..self.num_channels {
            let mut offset = 0u16;
            for i in 0..self.channel[c].num_subframes {
                self.channel[c].subframe_offsets[i] = offset;
                offset = offset.wrapping_add(self.channel[c].subframe_len[i]);
            }
        }
        0
    }

    // -----------------------------------------------------------------
    // filter configuration
    // -----------------------------------------------------------------

    /// `decode_ac_filter`.
    fn decode_ac_filter(&mut self, gb: &mut ReservoirBits) {
        self.acfilter_order = gb.get_bits(4) as i32 + 1;
        self.acfilter_scaling = gb.get_bits(4) as i32;
        for i in 0..self.acfilter_order as usize {
            let v = gb.get_bitsz(self.acfilter_scaling) as i32 + 1;
            if let Some(dst) = self.acfilter_coeffs.get_mut(i) {
                *dst = v as i16;
            }
        }
    }

    /// `decode_mclms`.
    fn decode_mclms(&mut self, gb: &mut ReservoirBits) {
        self.mclms_order = (gb.get_bits(4) as i32 + 1) * 2;
        self.mclms_scaling = gb.get_bits(4) as i32;
        if gb.get_bits1() != 0 {
            let mut cbits = av_log2(self.mclms_scaling + 1);
            if (1 << cbits) < self.mclms_scaling + 1 {
                cbits += 1;
            }
            let send_coef_bits = gb.get_bitsz(cbits) as i32 + 2;
            let n = self.mclms_order * self.num_channels as i32 * self.num_channels as i32;
            for i in 0..n.max(0) as usize {
                let v = gb.get_bits(send_coef_bits);
                if let Some(dst) = self.mclms_coeffs.get_mut(i) {
                    *dst = v as i16;
                }
            }
            for i in 0..self.num_channels {
                for c in 0..i {
                    let v = gb.get_bits(send_coef_bits);
                    let idx = i * self.num_channels + c;
                    if let Some(dst) = self.mclms_coeffs_cur.get_mut(idx) {
                        *dst = v as i16;
                    }
                }
            }
        }
    }

    /// `decode_cdlms`.
    fn decode_cdlms(&mut self, gb: &mut ReservoirBits) -> i32 {
        let cdlms_send_coef = gb.get_bits1() != 0;

        for c in 0..self.num_channels {
            self.cdlms_ttl[c] = gb.get_bits(3) as i32 + 1;
            let ttl = self.cdlms_ttl[c] as usize;
            for i in 0..ttl {
                let order = (gb.get_bits(7) as i32 + 1) * 8;
                if order > MAX_ORDER as i32 {
                    // "Order > max, not supported"
                    self.cdlms[0][0].order = 0;
                    return AVERROR_INVALIDDATA;
                }
                self.cdlms[c][i].order = order;
            }
            for i in 0..ttl {
                self.cdlms[c][i].scaling = gb.get_bits(4) as i32;
            }
            if cdlms_send_coef {
                for i in 0..ttl {
                    let order = self.cdlms[c][i].order;
                    let scaling = self.cdlms[c][i].scaling;
                    let mut cbits = av_log2(order);
                    if (1 << cbits) < order {
                        cbits += 1;
                    }
                    self.cdlms[c][i].coefsend = gb.get_bits(cbits) as i32 + 1;
                    let mut cbits = av_log2(scaling + 1);
                    if (1 << cbits) < scaling + 1 {
                        cbits += 1;
                    }
                    self.cdlms[c][i].bitsend = gb.get_bitsz(cbits) as i32 + 2;
                    let shift_l = 32 - self.cdlms[c][i].bitsend;
                    let shift_r = 32 - scaling - 2;
                    for j in 0..self.cdlms[c][i].coefsend.max(0) as usize {
                        let v = gb.get_bits(self.cdlms[c][i].bitsend);
                        let v = v.wrapping_shl(shift_l as u32) >> shift_r;
                        if let Some(dst) = self.cdlms[c][i].coefs.get_mut(j) {
                            *dst = v as u16 as i16;
                        }
                    }
                }
            }
            for i in 0..ttl {
                let order = self.cdlms[c][i].order.max(0) as usize;
                for j in order..(order + WMALL_COEFF_PAD_SIZE / 2).min(self.cdlms[c][i].coefs.len()) {
                    self.cdlms[c][i].coefs[j] = 0;
                }
            }
        }
        0
    }

    /// `decode_lpc`: parsed but never applied (the C only requests a sample
    /// and warns "Expect wrong output since inverse LPC filter").
    fn decode_lpc(&mut self, gb: &mut ReservoirBits) {
        self.lpc_order = gb.get_bits(5) as i32 + 1;
        self.lpc_scaling = gb.get_bits(4) as i32;
        self.lpc_intbits = gb.get_bits(3) as i32 + 1;
        let cbits = self.lpc_scaling + self.lpc_intbits;
        for ch in 0..self.num_channels {
            for i in 0..self.lpc_order.max(0) as usize {
                let v = get_sbits_long(gb, cbits);
                if let Some(dst) = self.lpc_coefs[ch].get_mut(i) {
                    *dst = v;
                }
            }
        }
    }

    /// `clear_codec_buffers`.
    fn clear_codec_buffers(&mut self) {
        self.acfilter_coeffs = [0; 16];
        self.acfilter_prevvalues.fill([0; 16]);
        self.lpc_coefs.fill([0; 40]);
        self.mclms_coeffs.fill(0);
        self.mclms_coeffs_cur.fill(0);
        self.mclms_prevvalues.fill(0);
        self.mclms_updates.fill(0);
        for ich in 0..self.num_channels {
            for ilms in 0..self.cdlms_ttl[ich].max(0) as usize {
                let l = &mut self.cdlms[ich][ilms];
                l.coefs.fill(0);
                l.prevvalues.fill(0);
                l.updates.fill(0);
            }
            self.ave_sum[ich] = 0;
        }
    }

    /// `reset_codec`.
    fn reset_codec(&mut self) {
        self.mclms_recent = self.mclms_order * self.num_channels as i32;
        for ich in 0..self.num_channels {
            for ilms in 0..self.cdlms_ttl[ich].max(0) as usize {
                self.cdlms[ich][ilms].recent = self.cdlms[ich][ilms].order;
            }
            self.channel[ich].transient_counter = self.samples_per_frame;
            self.transient[ich] = 1;
            self.transient_pos[ich] = 0;
        }
    }

    // -----------------------------------------------------------------
    // residue decoding
    // -----------------------------------------------------------------

    /// `decode_channel_residues`; returns -1 on bitstream exhaustion.
    fn decode_channel_residues(&mut self, gb: &mut ReservoirBits, ch: usize, tile_size: i32) -> i32 {
        self.transient[ch] = gb.get_bits1() as i32;
        if self.transient[ch] != 0 {
            self.transient_pos[ch] = gb.get_bits(av_log2(tile_size)) as i32;
            if self.transient_pos[ch] != 0 {
                self.transient[ch] = 0;
            }
            self.channel[ch].transient_counter =
                self.channel[ch].transient_counter.max(self.samples_per_frame / 2);
        } else if self.channel[ch].transient_counter != 0 {
            self.transient[ch] = 1;
        }

        if self.seekable_tile {
            let ave_mean = gb.get_bits(self.bits_per_sample);
            self.ave_sum[ch] = ave_mean.wrapping_shl((self.movave_scaling + 1) as u32);
        }

        let mut i = 0usize;
        if self.seekable_tile {
            let v = if self.do_inter_ch_decorr {
                get_sbits_long(gb, self.bits_per_sample + 1)
            } else {
                get_sbits_long(gb, self.bits_per_sample)
            };
            self.channel_residues[ch][0] = v;
            i += 1;
        }

        let tile_size = tile_size.max(0) as usize;
        while i < tile_size {
            let mut quo: u32 = 0;
            while gb.get_bits1() != 0 {
                quo = quo.wrapping_add(1);
                if gb.bits_left() <= 0 {
                    return -1;
                }
            }
            if quo >= 32 {
                let extra = gb.get_bits(5) + 1;
                quo = quo.wrapping_add(gb.get_bits_long(extra as i32));
            }

            let ave_mean = self.ave_sum[ch]
                .wrapping_add(1u32 << self.movave_scaling)
                .wrapping_shr((self.movave_scaling + 1) as u32);
            let residue: u32 = if ave_mean <= 1 {
                quo
            } else {
                let rem_bits = av_ceil_log2(ave_mean);
                let rem = gb.get_bits_long(rem_bits);
                quo.wrapping_shl(rem_bits as u32).wrapping_add(rem)
            };

            self.ave_sum[ch] = residue
                .wrapping_add(self.ave_sum[ch])
                .wrapping_sub(self.ave_sum[ch].wrapping_shr(self.movave_scaling as u32));

            let residue = (residue >> 1) ^ (0u32).wrapping_sub(residue & 1);
            if let Some(dst) = self.channel_residues[ch].get_mut(i) {
                *dst = residue as i32;
            }
            i += 1;
        }
        0
    }

    // -----------------------------------------------------------------
    // LMS stages
    // -----------------------------------------------------------------

    /// `mclms_predict`.
    fn mclms_predict(&mut self, icoef: usize, pred: &mut [i32; WMALL_MAX_CHANNELS]) {
        let order = self.mclms_order.max(0) as usize;
        let num_channels = self.num_channels;

        for ich in 0..num_channels {
            pred[ich] = 0;
            if !self.is_channel_coded[ich] {
                continue;
            }
            let mut p: u32 = 0;
            for i in 0..order * num_channels {
                let prev = self
                    .mclms_prevvalues
                    .get(i + self.mclms_recent.max(0) as usize)
                    .copied()
                    .unwrap_or(0) as u32;
                let coef = self
                    .mclms_coeffs
                    .get(i + order * num_channels * ich)
                    .copied()
                    .unwrap_or(0) as i32 as u32;
                p = p.wrapping_add(prev.wrapping_mul(coef));
            }
            for i in 0..ich {
                let res = self.channel_residues[i].get(icoef).copied().unwrap_or(0) as u32;
                let coef = self
                    .mclms_coeffs_cur
                    .get(i + num_channels * ich)
                    .copied()
                    .unwrap_or(0) as i32 as u32;
                p = p.wrapping_add(res.wrapping_mul(coef));
            }
            p = p.wrapping_add((1u32 << self.mclms_scaling) >> 1);
            let ps = (p as i32) >> self.mclms_scaling;
            if let Some(dst) = self.channel_residues[ich].get_mut(icoef) {
                *dst = (*dst as u32).wrapping_add(ps as u32) as i32;
            }
            pred[ich] = ps;
        }
    }

    /// `mclms_update`.
    fn mclms_update(&mut self, icoef: usize, pred: &[i32; WMALL_MAX_CHANNELS]) {
        let order = self.mclms_order.max(0) as usize;
        let num_channels = self.num_channels;
        let range = 1i32 << (self.bits_per_sample - 1);

        for ich in 0..num_channels {
            let res = self.channel_residues[ich].get(icoef).copied().unwrap_or(0);
            let pred_error = res.wrapping_sub(pred[ich]);
            if pred_error > 0 {
                for i in 0..order * num_channels {
                    let upd = self
                        .mclms_updates
                        .get(self.mclms_recent.max(0) as usize + i)
                        .copied()
                        .unwrap_or(0);
                    let idx = i + ich * order * num_channels;
                    if let Some(dst) = self.mclms_coeffs.get_mut(idx) {
                        *dst = (*dst as i32).wrapping_add(upd) as i16;
                    }
                }
                for j in 0..ich {
                    let sgn = wma_sign(self.channel_residues[j].get(icoef).copied().unwrap_or(0));
                    let idx = ich * num_channels + j;
                    if let Some(dst) = self.mclms_coeffs_cur.get_mut(idx) {
                        *dst = (*dst as i32).wrapping_add(sgn) as i16;
                    }
                }
            } else if pred_error < 0 {
                for i in 0..order * num_channels {
                    let upd = self
                        .mclms_updates
                        .get(self.mclms_recent.max(0) as usize + i)
                        .copied()
                        .unwrap_or(0);
                    let idx = i + ich * order * num_channels;
                    if let Some(dst) = self.mclms_coeffs.get_mut(idx) {
                        *dst = (*dst as i32).wrapping_sub(upd) as i16;
                    }
                }
                for j in 0..ich {
                    let sgn = wma_sign(self.channel_residues[j].get(icoef).copied().unwrap_or(0));
                    let idx = ich * num_channels + j;
                    if let Some(dst) = self.mclms_coeffs_cur.get_mut(idx) {
                        *dst = (*dst as i32).wrapping_sub(sgn) as i16;
                    }
                }
            }
        }

        for ich in (0..num_channels).rev() {
            self.mclms_recent -= 1;
            let r = self.mclms_recent.max(0) as usize;
            let res = self.channel_residues[ich].get(icoef).copied().unwrap_or(0);
            if let Some(dst) = self.mclms_prevvalues.get_mut(r) {
                *dst = av_clip(res, -range, range - 1);
            }
            if let Some(dst) = self.mclms_updates.get_mut(r) {
                *dst = wma_sign(res);
            }
        }

        if self.mclms_recent == 0 {
            let n = order * num_channels;
            for i in 0..n {
                let v = self.mclms_prevvalues.get(i).copied().unwrap_or(0);
                if let Some(dst) = self.mclms_prevvalues.get_mut(n + i) {
                    *dst = v;
                }
                let v = self.mclms_updates.get(i).copied().unwrap_or(0);
                if let Some(dst) = self.mclms_updates.get_mut(n + i) {
                    *dst = v;
                }
            }
            self.mclms_recent = num_channels as i32 * self.mclms_order;
        }
    }

    /// `revert_mclms`.
    fn revert_mclms(&mut self, tile_size: i32) {
        let mut pred = [0i32; WMALL_MAX_CHANNELS];
        for icoef in 0..tile_size.max(0) as usize {
            self.mclms_predict(icoef, &mut pred);
            self.mclms_update(icoef, &pred);
        }
    }

    /// `use_high_update_speed`.
    fn use_high_update_speed(&mut self, ich: usize) {
        for ilms in (0..self.cdlms_ttl[ich].max(0) as usize).rev() {
            let recent = self.cdlms[ich][ilms].recent.max(0) as usize;
            if self.update_speed[ich] == 16 {
                continue;
            }
            let order = self.cdlms[ich][ilms].order.max(0) as usize;
            if self.b_v3rtm {
                for icoef in 0..order {
                    if let Some(v) = self.cdlms[ich][ilms].updates.get_mut(icoef + recent) {
                        *v = v.wrapping_mul(2);
                    }
                }
            } else {
                for icoef in 0..order {
                    if let Some(v) = self.cdlms[ich][ilms].updates.get_mut(icoef) {
                        *v = v.wrapping_mul(2);
                    }
                }
            }
        }
        self.update_speed[ich] = 16;
    }

    /// `use_normal_update_speed`.
    fn use_normal_update_speed(&mut self, ich: usize) {
        for ilms in (0..self.cdlms_ttl[ich].max(0) as usize).rev() {
            let recent = self.cdlms[ich][ilms].recent.max(0) as usize;
            if self.update_speed[ich] == 8 {
                continue;
            }
            let order = self.cdlms[ich][ilms].order.max(0) as usize;
            if self.b_v3rtm {
                for icoef in 0..order {
                    if let Some(v) = self.cdlms[ich][ilms].updates.get_mut(icoef + recent) {
                        *v = (i32::from(*v) / 2) as i16;
                    }
                }
            } else {
                for icoef in 0..order {
                    if let Some(v) = self.cdlms[ich][ilms].updates.get_mut(icoef) {
                        *v = (i32::from(*v) / 2) as i16;
                    }
                }
            }
        }
        self.update_speed[ich] = 8;
    }

    /// `lms_update16`.
    fn lms_update16(&mut self, ich: usize, ilms: usize, input: i32) {
        let order = self.cdlms[ich][ilms].order.max(0) as usize;
        let range = 1i32 << (self.bits_per_sample - 1);
        let mut recent = self.cdlms[ich][ilms].recent.max(0) as usize;

        if recent != 0 {
            recent -= 1;
        } else {
            for k in 0..order {
                let v = self.cdlms[ich][ilms].prev16(k);
                self.cdlms[ich][ilms].set_prev16(k + order, v);
            }
            for k in 0..order {
                let v = self.cdlms[ich][ilms].updates.get(k).copied().unwrap_or(0);
                if let Some(dst) = self.cdlms[ich][ilms].updates.get_mut(k + order) {
                    *dst = v;
                }
            }
            recent = order - 1;
        }

        self.cdlms[ich][ilms].set_prev16(recent, av_clip(input, -range, range - 1) as i16);
        let speed = self.update_speed[ich];
        if let Some(dst) = self.cdlms[ich][ilms].updates.get_mut(recent) {
            *dst = (wma_sign(input).wrapping_mul(speed)) as i16;
        }
        let half_order4 = order >> 4;
        if let Some(dst) = self.cdlms[ich][ilms].updates.get_mut(recent + half_order4) {
            *dst >>= 2;
        }
        let half_order3 = order >> 3;
        if let Some(dst) = self.cdlms[ich][ilms].updates.get_mut(recent + half_order3) {
            *dst >>= 1;
        }
        self.cdlms[ich][ilms].recent = recent as i32;
        let start = recent + order;
        for k in start..self.cdlms[ich][ilms].updates.len() {
            self.cdlms[ich][ilms].updates[k] = 0;
        }
    }

    /// `lms_update32`.
    fn lms_update32(&mut self, ich: usize, ilms: usize, input: i32) {
        let order = self.cdlms[ich][ilms].order.max(0) as usize;
        let range = 1i32 << (self.bits_per_sample - 1);
        let mut recent = self.cdlms[ich][ilms].recent.max(0) as usize;

        if recent != 0 {
            recent -= 1;
        } else {
            for k in 0..order {
                let v = self.cdlms[ich][ilms].prev32(k);
                self.cdlms[ich][ilms].set_prev32(k + order, v);
            }
            for k in 0..order {
                let v = self.cdlms[ich][ilms].updates.get(k).copied().unwrap_or(0);
                if let Some(dst) = self.cdlms[ich][ilms].updates.get_mut(k + order) {
                    *dst = v;
                }
            }
            recent = order - 1;
        }

        self.cdlms[ich][ilms].set_prev32(recent, av_clip(input, -range, range - 1));
        let speed = self.update_speed[ich];
        if let Some(dst) = self.cdlms[ich][ilms].updates.get_mut(recent) {
            *dst = (wma_sign(input).wrapping_mul(speed)) as i16;
        }
        let half_order4 = order >> 4;
        if let Some(dst) = self.cdlms[ich][ilms].updates.get_mut(recent + half_order4) {
            *dst >>= 2;
        }
        let half_order3 = order >> 3;
        if let Some(dst) = self.cdlms[ich][ilms].updates.get_mut(recent + half_order3) {
            *dst >>= 1;
        }
        self.cdlms[ich][ilms].recent = recent as i32;
        let start = recent + order;
        for k in start..self.cdlms[ich][ilms].updates.len() {
            self.cdlms[ich][ilms].updates[k] = 0;
        }
    }

    /// `revert_cdlms16`.
    fn revert_cdlms16(&mut self, ch: usize, coef_begin: usize, coef_end: usize) {
        let num_lms = self.cdlms_ttl[ch].max(0) as usize;
        for ilms in (0..num_lms).rev() {
            for icoef in coef_begin..coef_end {
                let scaling = self.cdlms[ch][ilms].scaling;
                let recent = self.cdlms[ch][ilms].recent.max(0) as usize;
                let aligned = (self.cdlms[ch][ilms].order.max(0) as usize + 15) & !15;
                let mut pred: u32 = (1u32 << scaling) >> 1;
                let residue = self.channel_residues[ch].get(icoef).copied().unwrap_or(0);
                let prev: Vec<i16> = (0..aligned)
                    .map(|k| self.cdlms[ch][ilms].prev16(recent + k))
                    .collect();
                let lms = &mut self.cdlms[ch][ilms];
                let dsp = scalarproduct_and_madd_int16(
                    &mut lms.coefs,
                    &prev,
                    &lms.updates[recent..],
                    aligned,
                    wma_sign(residue),
                );
                pred = pred.wrapping_add(dsp as u32);
                let input = (residue as u32).wrapping_add(((pred as i32) >> scaling) as u32) as i32;
                self.lms_update16(ch, ilms, input);
                if let Some(dst) = self.channel_residues[ch].get_mut(icoef) {
                    *dst = input;
                }
            }
        }
    }

    /// `revert_cdlms32`.
    fn revert_cdlms32(&mut self, ch: usize, coef_begin: usize, coef_end: usize) {
        let num_lms = self.cdlms_ttl[ch].max(0) as usize;
        for ilms in (0..num_lms).rev() {
            for icoef in coef_begin..coef_end {
                let scaling = self.cdlms[ch][ilms].scaling;
                let recent = self.cdlms[ch][ilms].recent.max(0) as usize;
                let aligned = (self.cdlms[ch][ilms].order.max(0) as usize + 7) & !7;
                let mut pred: u32 = (1u32 << scaling) >> 1;
                let residue = self.channel_residues[ch].get(icoef).copied().unwrap_or(0);
                let prev: Vec<i32> = (0..aligned)
                    .map(|k| self.cdlms[ch][ilms].prev32(recent + k))
                    .collect();
                let lms = &mut self.cdlms[ch][ilms];
                let dsp = scalarproduct_and_madd_int32(
                    &mut lms.coefs,
                    &prev,
                    &lms.updates[recent..],
                    aligned,
                    wma_sign(residue),
                );
                pred = pred.wrapping_add(dsp as u32);
                let input = (residue as u32).wrapping_add(((pred as i32) >> scaling) as u32) as i32;
                self.lms_update32(ch, ilms, input);
                if let Some(dst) = self.channel_residues[ch].get_mut(icoef) {
                    *dst = input;
                }
            }
        }
    }

    /// `revert_inter_ch_decorr`.
    fn revert_inter_ch_decorr(&mut self, tile_size: i32) {
        if self.num_channels != 2 {
            return;
        }
        if self.is_channel_coded[0] || self.is_channel_coded[1] {
            for icoef in 0..tile_size.max(0) as usize {
                let r1 = self.channel_residues[1].get(icoef).copied().unwrap_or(0);
                if let Some(dst) = self.channel_residues[0].get_mut(icoef) {
                    *dst = (*dst as u32).wrapping_sub((r1 >> 1) as u32) as i32;
                }
                let r0 = self.channel_residues[0].get(icoef).copied().unwrap_or(0);
                if let Some(dst) = self.channel_residues[1].get_mut(icoef) {
                    *dst = (*dst as u32).wrapping_add(r0 as u32) as i32;
                }
            }
        }
    }

    /// `revert_acfilter`.
    fn revert_acfilter(&mut self, tile_size: i32) {
        let order = self.acfilter_order.max(0) as usize;
        let scaling = self.acfilter_scaling;
        let tile_size = tile_size.max(0) as usize;

        for ich in 0..self.num_channels {
            for i in 0..order {
                let mut pred: u32 = 0;
                for j in 0..order {
                    let fc = self.acfilter_coeffs.get(j).copied().unwrap_or(0) as i32 as u32;
                    let term = if i <= j {
                        let pv = self.acfilter_prevvalues[ich].get(j - i).copied().unwrap_or(0);
                        fc.wrapping_mul(pv as u32)
                    } else {
                        let r = self.channel_residues[ich].get(i - j - 1).copied().unwrap_or(0);
                        fc.wrapping_mul(r as u32)
                    };
                    pred = pred.wrapping_add(term);
                }
                let ps = (pred as i32) >> scaling;
                if let Some(dst) = self.channel_residues[ich].get_mut(i) {
                    *dst = (*dst as u32).wrapping_add(ps as u32) as i32;
                }
            }
            for i in order..tile_size {
                let mut pred: u32 = 0;
                for j in 0..order {
                    let fc = self.acfilter_coeffs.get(j).copied().unwrap_or(0) as i32 as u32;
                    let r = self.channel_residues[ich].get(i - j - 1).copied().unwrap_or(0);
                    pred = pred.wrapping_add(fc.wrapping_mul(r as u32));
                }
                let ps = (pred as i32) >> scaling;
                if let Some(dst) = self.channel_residues[ich].get_mut(i) {
                    *dst = (*dst as u32).wrapping_add(ps as u32) as i32;
                }
            }
            for j in (0..order).rev() {
                if tile_size <= j {
                    self.acfilter_prevvalues[ich][j] =
                        self.acfilter_prevvalues[ich][j - tile_size];
                } else {
                    self.acfilter_prevvalues[ich][j] =
                        self.channel_residues[ich][tile_size - j - 1];
                }
            }
        }
    }

    // -----------------------------------------------------------------
    // subframe decode
    // -----------------------------------------------------------------

    /// `decode_subframe`; returns 0 or a negative error code.
    fn decode_subframe(
        &mut self,
        gb: &mut ReservoirBits,
        out_buf: &mut [Vec<i32>],
        out_pos: &mut [usize],
    ) -> i32 {
        let mut offset = self.samples_per_frame;
        let mut subframe_len = self.samples_per_frame;
        let mut total_samples = self.samples_per_frame * self.num_channels as i32;

        // find the next block offset and size == the next block of the
        // channel with the smallest number of decoded samples
        for i in 0..self.num_channels {
            if offset > self.channel[i].decoded_samples {
                offset = self.channel[i].decoded_samples;
                subframe_len = self.channel[i]
                    .subframe_len
                    .get(self.channel[i].cur_subframe)
                    .copied()
                    .unwrap_or(0) as i32;
            }
        }

        self.channels_for_cur_subframe = 0;
        for i in 0..self.num_channels {
            let cur_subframe = self.channel[i].cur_subframe;
            total_samples -= self.channel[i].decoded_samples;
            let ch_sub_len = self.channel[i]
                .subframe_len
                .get(cur_subframe)
                .copied()
                .unwrap_or(0) as i32;
            if offset == self.channel[i].decoded_samples && subframe_len == ch_sub_len {
                total_samples -= ch_sub_len;
                self.channel[i].decoded_samples += ch_sub_len;
                if self.channels_for_cur_subframe < WMALL_MAX_CHANNELS {
                    self.channel_indexes_for_cur_subframe[self.channels_for_cur_subframe] = i;
                    self.channels_for_cur_subframe += 1;
                }
            }
        }

        if total_samples == 0 {
            self.parsed_all_subframes = true;
        }

        self.seekable_tile = gb.get_bits1() != 0;
        if self.seekable_tile {
            self.clear_codec_buffers();

            self.do_arith_coding = gb.get_bits1() != 0;
            if self.do_arith_coding {
                // avpriv_request_sample("Arithmetic coding")
                return AVERROR_PATCHWELCOME;
            }
            self.do_ac_filter = gb.get_bits1() != 0;
            self.do_inter_ch_decorr = gb.get_bits1() != 0;
            self.do_mclms = gb.get_bits1() != 0;

            if self.do_ac_filter {
                self.decode_ac_filter(gb);
            }
            if self.do_mclms {
                self.decode_mclms(gb);
            }
            let res = self.decode_cdlms(gb);
            if res < 0 {
                return res;
            }
            self.movave_scaling = gb.get_bits(3) as i32;
            self.quant_stepsize = gb.get_bits(8) as i32 + 1;

            self.reset_codec();
        }

        let rawpcm_tile = gb.get_bits1() != 0;

        if !rawpcm_tile && self.cdlms[0][0].order == 0 {
            // "Waiting for seekable tile"
            return -1;
        }

        for i in 0..self.num_channels {
            self.is_channel_coded[i] = true;
        }

        if !rawpcm_tile {
            for i in 0..self.num_channels {
                self.is_channel_coded[i] = gb.get_bits1() != 0;
            }
            if self.b_v3rtm {
                self.do_lpc = gb.get_bits1() != 0;
                if self.do_lpc {
                    self.decode_lpc(gb);
                    // upstream: avpriv_request_sample("... inverse LPC filter")
                }
            } else {
                self.do_lpc = false;
            }
        }

        if gb.bits_left() < 1 {
            return AVERROR_INVALIDDATA;
        }

        let padding_zeroes = if gb.get_bits1() != 0 {
            gb.get_bits(5) as i32
        } else {
            0
        };

        if rawpcm_tile {
            let bits = self.bits_per_sample - padding_zeroes;
            if bits <= 0 {
                // "Invalid number of padding bits in raw PCM tile"
                return AVERROR_INVALIDDATA;
            }
            for i in 0..self.num_channels {
                for j in 0..subframe_len.max(0) as usize {
                    let v = get_sbits_long(gb, bits);
                    if let Some(dst) = self.channel_residues[i].get_mut(j) {
                        *dst = v;
                    }
                }
            }
        } else {
            if self.bits_per_sample < padding_zeroes {
                return AVERROR_INVALIDDATA;
            }
            for i in 0..self.num_channels {
                if self.is_channel_coded[i] {
                    self.decode_channel_residues(gb, i, subframe_len);
                    if self.seekable_tile {
                        self.use_high_update_speed(i);
                    } else {
                        self.use_normal_update_speed(i);
                    }
                    if self.bits_per_sample > 16 {
                        self.revert_cdlms32(i, 0, subframe_len.max(0) as usize);
                    } else {
                        self.revert_cdlms16(i, 0, subframe_len.max(0) as usize);
                    }
                } else {
                    for j in 0..subframe_len.max(0) as usize {
                        if let Some(dst) = self.channel_residues[i].get_mut(j) {
                            *dst = 0;
                        }
                    }
                }
            }

            if self.do_mclms {
                self.revert_mclms(subframe_len);
            }
            if self.do_inter_ch_decorr {
                self.revert_inter_ch_decorr(subframe_len);
            }
            if self.do_ac_filter {
                self.revert_acfilter(subframe_len);
            }

            // Dequantize
            if self.quant_stepsize != 1 {
                for i in 0..self.num_channels {
                    for j in 0..subframe_len.max(0) as usize {
                        if let Some(dst) = self.channel_residues[i].get_mut(j) {
                            *dst = (*dst as u32)
                                .wrapping_mul(self.quant_stepsize as u32)
                                as i32;
                        }
                    }
                }
            }
        }

        // Write to the proper output buffer depending on bit-depth.
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes_for_cur_subframe[i];
            let len = self.channel[c]
                .subframe_len
                .get(self.channel[c].cur_subframe)
                .copied()
                .unwrap_or(0) as usize;
            for j in 0..len {
                let r = self.channel_residues[c].get(j).copied().unwrap_or(0);
                let v = if self.bits_per_sample == 16 {
                    ((r as i16 as i32).wrapping_mul(1i32.wrapping_shl(padding_zeroes as u32)))
                        as i16 as i32
                } else {
                    (r as u32)
                        .wrapping_mul(256u32.wrapping_shl(padding_zeroes as u32))
                        as i32
                };
                if let (Some(dst), Some(pos)) = (out_buf.get_mut(c), out_pos.get_mut(c)) {
                    if let Some(slot) = dst.get_mut(*pos) {
                        *slot = v;
                    }
                    *pos += 1;
                }
            }
        }

        // handled one subframe
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes_for_cur_subframe[i];
            if self.channel[c].cur_subframe >= self.channel[c].num_subframes {
                // "broken subframe"
                return AVERROR_INVALIDDATA;
            }
            self.channel[c].cur_subframe += 1;
        }
        0
    }

    // -----------------------------------------------------------------
    // frame decode
    // -----------------------------------------------------------------

    /// Build the output AVFrame from the per-channel buffers.
    fn build_frame(&self, nb_samples: i32, out_buf: &[Vec<i32>]) -> Option<AVFrame> {
        if nb_samples <= 0 {
            return None;
        }
        let n = self.num_channels;
        let ns = (nb_samples as usize).min(self.samples_per_frame.max(0) as usize);
        let mut frame = AVFrame::new();
        frame.nb_samples = nb_samples;
        frame.channels = n as i32;
        frame.sample_rate = self.sample_rate;
        frame.channel_layout = self.channel_layout;
        frame.format = self.sample_fmt;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        frame.pts = self.cur_pts;
        for ch in 0..n {
            let src = out_buf.get(ch).map_or(&[][..], |v| &v[..ns.min(v.len())]);
            let bytes: Vec<u8> = if self.bits_per_sample == 16 {
                src.iter().flat_map(|&v| (v as i16).to_le_bytes()).collect()
            } else {
                src.iter().flat_map(|&v| v.to_le_bytes()).collect()
            };
            frame.linesize[ch] = bytes.len() as i32;
            frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
        }
        Some(frame)
    }

    /// `decode_frame` wrapper: persist the reservoir read position.
    fn decode_frame(&mut self, out: &mut Option<AVFrame>) -> i32 {
        let frame_data = std::mem::take(&mut self.frame_data);
        let ret = {
            let mut gb = ReservoirBits::new(&frame_data, self.num_saved_bits, self.gb_count);
            let ret = self.decode_frame_inner(&mut gb, out);
            self.gb_count = gb.get_bits_count();
            ret
        };
        self.frame_data = frame_data;
        ret
    }

    /// `decode_frame` body.
    fn decode_frame_inner(&mut self, gb: &mut ReservoirBits, out: &mut Option<AVFrame>) -> i32 {
        let mut len = 0i32;
        let mut nb_samples = self.samples_per_frame;
        let n = self.num_channels;
        let mut out_buf: Vec<Vec<i32>> = (0..n)
            .map(|_| vec![0i32; self.samples_per_frame.max(0) as usize])
            .collect();
        let mut out_pos = vec![0usize; n];

        if self.len_prefix {
            len = gb.get_bits(self.log2_frame_size) as i32;
        }

        let ret = self.decode_tilehdr(gb);
        if ret != 0 {
            self.packet_loss = true;
            return ret;
        }

        if self.dynamic_range_compression {
            self.drc_gain = gb.get_bits(8) as u8;
        }

        // "no idea what these are for, might be the number of samples that
        // need to be skipped at the beginning or end of a stream"
        if gb.get_bits1() != 0 {
            if gb.get_bits1() != 0 {
                let _skip = gb.get_bits(av_log2(self.samples_per_frame * 2));
            }
            if gb.get_bits1() != 0 {
                let skip = gb.get_bits(av_log2(self.samples_per_frame * 2)) as i32;
                nb_samples -= skip;
                if nb_samples <= 0 {
                    return AVERROR_INVALIDDATA;
                }
            }
        }

        self.parsed_all_subframes = false;
        for i in 0..n {
            self.channel[i].decoded_samples = 0;
            self.channel[i].cur_subframe = 0;
        }

        while !self.parsed_all_subframes {
            let decoded_samples = self.channel.first().map_or(0, |c| c.decoded_samples);
            if self.decode_subframe(gb, &mut out_buf, &mut out_pos) < 0 {
                self.packet_loss = true;
                // if (s->frame->nb_samples) s->frame->nb_samples = decoded_samples;
                *out = self.build_frame(decoded_samples, &out_buf);
                return 0;
            }
        }

        if self.len_prefix {
            if len != (gb.get_bits_count() - self.frame_offset) + 2 {
                // FIXME: not sure if this is always an error
                self.packet_loss = true;
                *out = self.build_frame(nb_samples, &out_buf);
                return 0;
            }
            gb.skip_bits_long(len - (gb.get_bits_count() - self.frame_offset) - 1);
        }

        // trailer bit
        let more_frames = gb.get_bits1() as i32;
        self.frame_num = self.frame_num.wrapping_add(1);
        *out = self.build_frame(nb_samples, &out_buf);
        more_frames
    }

    // -----------------------------------------------------------------
    // packet decode (bit reservoir driver)
    // -----------------------------------------------------------------

    /// `decode_packet`: returns the (optional) frame and the C return value
    /// (bytes consumed, or a negative error).
    fn decode_packet(&mut self, data: &[u8]) -> (Option<AVFrame>, i32) {
        let mut frame_out: Option<AVFrame> = None;

        // C `gb` is `s->pgb`; in the empty-packet path it is stale. The
        // persisted `pgb_count`/`buf_bit_size` stand in for it.
        if data.is_empty() {
            self.packet_done = false;
            if self.num_saved_bits <= self.gb_count {
                return (None, 0);
            }
            let more = self.decode_frame(&mut frame_out);
            if more == 0 {
                self.num_saved_bits = 0;
            }
            if self.buf_bit_size - self.pgb_count < 0 {
                self.packet_loss = true;
            }
            let ret = if self.packet_loss {
                AVERROR_INVALIDDATA
            } else {
                self.pgb_count >> 3
            };
            return (frame_out, ret);
        }

        let mut gb;

        if self.packet_done || self.packet_loss {
            self.packet_done = false;
            self.next_packet_start =
                data.len() - (self.block_align as usize).min(data.len());
            let buf_size = (self.block_align as usize).min(data.len());
            self.buf_bit_size = (buf_size as i32) << 3;
            gb = GetBitContext::init_get_bits(&data[..buf_size]);

            let packet_sequence_number = gb.get_bits(4);
            gb.skip_bits(1); // seekable_frame_in_packet, unused
            let spliced_packet = gb.get_bits1();
            if spliced_packet != 0 {
                // avpriv_request_sample("Bitstream splicing") - continues
            }
            let mut num_bits_prev_frame = gb.get_bits(self.log2_frame_size) as i32;

            if !self.packet_loss
                && ((self.packet_sequence_number.wrapping_add(1)) & 0xF)
                    != packet_sequence_number
            {
                self.packet_loss = true;
            }
            self.packet_sequence_number = packet_sequence_number;

            if num_bits_prev_frame > 0 {
                let remaining_packet_bits = self.buf_bit_size - gb.get_bits_count();
                if num_bits_prev_frame >= remaining_packet_bits {
                    num_bits_prev_frame = remaining_packet_bits;
                    self.packet_done = true;
                }

                // Append the previous frame data to the remaining data from
                // the previous packet to create a full frame.
                self.save_bits(&mut gb, num_bits_prev_frame, true);

                // decode the cross packet frame if it is valid
                if num_bits_prev_frame < remaining_packet_bits && !self.packet_loss {
                    let _ = self.decode_frame(&mut frame_out);
                }
            } else if self.num_saved_bits - self.frame_offset != 0 {
                // "ignoring %x previously saved bits"
            }

            if self.packet_loss {
                // Reset so that the decoder does not start to decode
                // incomplete frames in the len_prefix == 0 case.
                self.num_saved_bits = 0;
                self.packet_loss = false;
                self.pb_pos = 0;
            }
        } else {
            self.buf_bit_size = ((data.len() - self.next_packet_start.min(data.len())) << 3) as i32;
            gb = GetBitContext::init_get_bits(data);
            gb.skip_bits(self.packet_offset);

            let mut handled = false;
            if self.len_prefix && self.buf_bit_size - gb.get_bits_count() > self.log2_frame_size {
                let frame_size = gb.show_bits(self.log2_frame_size) as i32;
                if frame_size != 0 && frame_size <= self.buf_bit_size - gb.get_bits_count() {
                    self.save_bits(&mut gb, frame_size, false);
                    if !self.packet_loss {
                        let more = self.decode_frame(&mut frame_out);
                        self.packet_done = more == 0;
                    }
                    handled = true;
                }
            }
            if !handled {
                if !self.len_prefix && self.num_saved_bits > self.gb_count {
                    // Frames have no length prefix: save the incoming
                    // packet first, then append the previous frame's tail
                    // from the next packet.
                    let more = self.decode_frame(&mut frame_out);
                    self.packet_done = more == 0;
                } else {
                    self.packet_done = true;
                }
            }
        }

        if self.buf_bit_size - gb.get_bits_count() < 0 {
            self.packet_loss = true;
        }

        if self.packet_done && !self.packet_loss && self.buf_bit_size - gb.get_bits_count() > 0 {
            // Save the rest of the data so it can be decoded with the next
            // packet.
            let remaining = self.buf_bit_size - gb.get_bits_count();
            self.save_bits(&mut gb, remaining, false);
        }

        self.pgb_count = gb.get_bits_count();
        self.packet_offset = gb.get_bits_count() & 7;

        let ret = if self.packet_loss {
            AVERROR_INVALIDDATA
        } else {
            gb.get_bits_count() >> 3
        };
        (frame_out, ret)
    }

    /// Feed one AVPacket (possibly holding several blocks) and collect
    /// every frame the C decode loop would deliver.
    fn feed_packet(&mut self, data: &[u8], frames: &mut Vec<AVFrame>) -> Result<(), i32> {
        let mut off = 0usize;
        let mut guard = 0u64;
        loop {
            guard += 1;
            if guard > 1_000_000 {
                break;
            }
            let (frame, ret) = self.decode_packet(&data[off..]);
            if ret < 0 {
                // decode.c drops the frame on error; the packet is consumed.
                return Err(ret);
            }
            if let Some(f) = frame {
                frames.push(f);
            }
            let consumed = ret as usize;
            if off + consumed >= data.len() {
                break;
            }
            off += consumed;
            // consumed == 0: the C wrapper keeps the packet pending and
            // retries it (each retry decodes another reservoir frame).
            // Stop if the reservoir no longer holds bits.
            if consumed == 0 && self.num_saved_bits <= self.gb_count {
                break;
            }
        }
        Ok(())
    }

    /// Drain the bit reservoir (C: repeated NULL-packet decode calls).
    /// Upstream marks draining done as soon as a call produces no frame and
    /// the CLI stops on the first error, which is what this loop mirrors.
    fn drain(&mut self, frames: &mut Vec<AVFrame>) -> Result<(), i32> {
        let mut guard = 0i64;
        while self.num_saved_bits > self.gb_count {
            guard += 1;
            if guard > i64::from(self.num_saved_bits) + 2 {
                break;
            }
            let (frame, ret) = self.decode_packet(&[]);
            if ret < 0 {
                return Err(ret);
            }
            match frame {
                Some(f) => frames.push(f),
                None => break,
            }
        }
        Ok(())
    }

    /// `flush` (avcodec_flush_buffers).
    fn flush_state(&mut self) {
        self.packet_loss = true;
        self.packet_done = false;
        self.num_saved_bits = 0;
        self.frame_offset = 0;
        self.next_packet_start = 0;
        self.cdlms[0][0].order = 0;
        self.gb_count = 0;
        self.pb_pos = 0;
    }
}

// ---------------------------------------------------------------------------
// public decoder
// ---------------------------------------------------------------------------

/// WMA Lossless decoder (see module docs).
pub struct WmaLosslessDecoder {
    par: Option<AVCodecParameters>,
    state: Option<WmallState>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl WmaLosslessDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            par: None,
            state: None,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    /// Output sample format (`AV_SAMPLE_FMT_S16P` / `AV_SAMPLE_FMT_S32P`),
    /// or -1 before `open`.
    #[must_use]
    pub fn sample_fmt(&self) -> i32 {
        self.state.as_ref().map_or(-1, |s| s.sample_fmt)
    }

    /// Samples per decoded frame, or 0 before `open`.
    #[must_use]
    pub fn samples_per_frame(&self) -> i32 {
        self.state.as_ref().map_or(0, |s| s.samples_per_frame)
    }
}

impl Default for WmaLosslessDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for WmaLosslessDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let state = WmallState::new(par)?;
        self.par = Some(par.clone());
        self.state = Some(state);
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        let st = self.state.as_mut().ok_or(AVERROR_EINVAL)?;
        let mut frames: Vec<AVFrame> = Vec::new();
        let res = match packet {
            None => {
                self.flushed = true;
                st.drain(&mut frames)
            }
            Some(pkt) => {
                let data = pkt.data();
                if data.is_empty() {
                    self.flushed = true;
                }
                st.cur_pts = pkt.pts;
                st.feed_packet(data, &mut frames)
            }
        };
        self.queue.extend(frames);
        res
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        if let Some(s) = self.state.as_mut() {
            s.flush_state();
        }
    }

    fn codec_id(&self) -> i32 {
        self.par
            .as_ref()
            .map_or(AV_CODEC_ID_WMALOSSLESS, |p| p.codec_id)
    }

    fn name(&self) -> &'static str {
        "wmalossless"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO;

    fn test_state() -> WmallState {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_WMALOSSLESS);
        // 16-bit, stereo mask, decode_flags 0x0021 (1 subframe, no DRC/V3/len).
        par.extradata = vec![
            16, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x21, 0, 0, 0,
        ];
        par.sample_rate = 44100;
        par.ch_layout = ChannelLayout::from_mask(3);
        par.block_align = 13375;
        WmallState::new(&par).unwrap()
    }

    #[test]
    fn av_log2_and_ceil_log2() {
        assert_eq!(av_log2(0), 0);
        assert_eq!(av_log2(1), 0);
        assert_eq!(av_log2(2), 1);
        assert_eq!(av_log2(12288), 13);
        for x in 1..=1000u32 {
            let mut r = 0i32;
            while (1u32 << r) < x {
                r += 1;
            }
            assert_eq!(av_ceil_log2(x), r, "x={x}");
        }
    }

    #[test]
    fn wma_sign_values() {
        assert_eq!(wma_sign(0), 0);
        assert_eq!(wma_sign(7), 1);
        assert_eq!(wma_sign(-7), -1);
    }

    /// int16 aliasing of the C `int32_t lms_prevvalues[]` cast.
    #[test]
    fn cdlms_prev16_aliasing() {
        let mut l = Cdlms::new();
        l.set_prev16(0, -2);
        l.set_prev16(1, 0x1234);
        assert_eq!(l.prevvalues[0] as u32, 0x1234_fffe);
        assert_eq!(l.prev16(0), -2);
        assert_eq!(l.prev16(1), 0x1234);
        l.set_prev32(0, 7);
        assert_eq!(l.prev16(0), 7);
        assert_eq!(l.prev16(1), 0);
    }

    /// Golden byte-vector round-trip for the reservoir writer/reader pair
    /// (put_bits MSB-first, ff_copy_bits, flush padding, exact bit size).
    #[test]
    fn reservoir_bit_roundtrip() {
        let mut st = test_state();
        st.put_bits(3, 0b101);
        st.copy_bits(&[0b1100_1000], 5);
        st.put_bits(4, 0b0110);
        st.flush_pad();
        // flush_put_bits pads in the buffer copy but does not advance s->pb
        assert_eq!(st.pb_pos, 12);
        assert_eq!(&st.frame_data[..2], &[0xB9, 0x60]);

        let mut r = ReservoirBits::new(&st.frame_data, 12, 0);
        assert_eq!(r.get_bits(3), 0b101);
        assert_eq!(r.get_bits(5), 0b11001);
        assert_eq!(r.get_bits(4), 0b0110);

        // index clamps at size_in_bits_plus8, like SKIP_COUNTER
        let mut r = ReservoirBits::new(&st.frame_data, 12, 0);
        r.skip_bits_long(100);
        assert_eq!(r.get_bits_count(), 20);
        assert_eq!(r.get_bits1(), 0); // zero padding past the buffer
        assert_eq!(r.get_bits_count(), 20); // get_bits1 does not advance at the clamp
    }
}
