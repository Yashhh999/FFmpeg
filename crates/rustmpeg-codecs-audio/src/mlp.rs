//! MLP (Meridian Lossless Packing) / TrueHD decoder - port of libavcodec
//! `mlpdec.c`, `mlpdsp.c`, `mlp.c` and `mlp_parse.c` (FFmpeg release/9.1).
//!
//! Both codecs are lossless. Output follows upstream exactly: the frame is
//! [`AV_SAMPLE_FMT_S16`] when the major sync declares 16-bit samples and
//! [`AV_SAMPLE_FMT_S32`] for >16 bits (20/24-bit TrueHD is always S32). The
//! S16/S32 data is packed/interleaved in the channel order of the stream's
//! channel layout, exactly as upstream `ff_mlp_pack_output` writes it.
//!
//! # Supported
//!
//! - MLP (`AV_CODEC_ID_MLP`, sync `F8726FBB`) and TrueHD
//!   (`AV_CODEC_ID_TRUEHD`, sync `F8726FBA`), 1-8 channels.
//! - Major sync headers (both variants, including TrueHD extension words),
//!   restart headers with their checksum, decoding parameters
//!   (blocksize / matrix / output shift / quant step / channel params),
//!   FIR + IIR prediction filters with per-channel state, the three Huffman
//!   residual codebooks, primitive-matrix rematrixing with both noise
//!   generators (0x31ea pseudo-random channels and the 0x31eb noise table),
//!   lossless-check accumulation, substream headers, end-of-stream
//!   `shorten_by` trimming, substream parity + checksum verification,
//!   16-bit and 24-bit output, and the `downmix` presentation option
//!   (`set_downmix_layout`).
//! - Sample rates 44.1/48/88.2/96/176.4/192 kHz (40/80/160-sample access
//!   units), as encoded by `mlp_samplerate`.
//!
//! # Not ported / documented limits
//!
//! - The 16-channel (Atmos) presentation is recognised (4th substream) but
//!   only the first 3 substreams are decoded - upstream does the same, the
//!   4th carries non-audio data.
// - x86/ARM SIMD DSP variants are irrelevant here: the scalar C code is
//   the reference and produces identical output.
// - `AVFrame` in this crate has no matrix-encoding side data, so the
//   Dolby Surround / EX / headphone flags decoded from TrueHD are tracked
//   internally only (`matrix_encoding()` accessor).
//! - Error concealment does not exist upstream for MLP; a bad access unit
//!   returns `AVERROR_INVALIDDATA` exactly like C.
//!
//! No `unsafe`, no panics on malformed input: every table index the C code
//! trusts the bitstream for is bounds-checked here, and integer operations
//! that overflow in C use explicit wrapping to reproduce x86 semantics.

use std::collections::VecDeque;
use std::sync::OnceLock;

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MLP, AV_CODEC_ID_TRUEHD};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    av_crc, av_crc_get_table, av_crc_init, AVBuffer, AVFrame, AVPacket, AVRational, AvCrcId,
    AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32,
};

// ---------------------------------------------------------------------------
// mlp.h constants
// ---------------------------------------------------------------------------

const SYNC_MLP: i32 = 0xbb;
const SYNC_TRUEHD: i32 = 0xba;

const MAX_MATRIX_CHANNEL_MLP: i32 = 5;
const MAX_MATRIX_CHANNEL_TRUEHD: i32 = 7;
const MAX_CHANNELS: usize = 8;
const MAX_MATRICES_MLP: usize = 6;
const MAX_MATRICES_TRUEHD: usize = 8;
const MAX_MATRICES: usize = 8;
const MAX_SUBSTREAMS: usize = 4;
const MAX_RATEFACTOR: usize = 4;
const MAX_SAMPLERATE: i32 = MAX_RATEFACTOR as i32 * 48000;
const MAX_BLOCKSIZE: usize = 40 * MAX_RATEFACTOR;
const MAX_BLOCKSIZE_POW2: usize = 64 * MAX_RATEFACTOR;
const NUM_FILTERS: usize = 2;
const MAX_FIR_ORDER: usize = 8;
const MAX_IIR_ORDER: usize = 4;
const PARAM_BLOCKSIZE: u8 = 1 << 7;
const PARAM_MATRIX: u8 = 1 << 6;
const PARAM_OUTSHIFT: u8 = 1 << 5;
const PARAM_QUANTSTEP: u8 = 1 << 4;
const PARAM_FIR: u8 = 1 << 3;
const PARAM_IIR: u8 = 1 << 2;
const PARAM_HUFFOFFSET: u8 = 1 << 1;
const PARAM_PRESENCE: u8 = 1 << 0;

const FIR: usize = 0;
const IIR: usize = 1;

/// `AV_PKT_DATA_SKIP_SAMPLES` (libavcodec/packet.h enum order).
const AV_PKT_DATA_SKIP_SAMPLES: i32 = 11;

/// `VLC_BITS` (mlpdec.c): longest MLP Huffman code is 9 bits.
const VLC_BITS: i32 = 9;

// `AVMatrixEncoding` values.
const AV_MATRIX_ENCODING_NONE: i32 = 0;
const AV_MATRIX_ENCODING_DOLBY: i32 = 1;
const AV_MATRIX_ENCODING_DOLBYEX: i32 = 2;
const AV_MATRIX_ENCODING_DOLBYHEADPHONE: i32 = 3;

// ---------------------------------------------------------------------------
// channel layout bits (libavutil/channel_layout.h, AVChannel enum order)
// ---------------------------------------------------------------------------

mod chan {
    pub const FRONT_LEFT: u64 = 1 << 0;
    pub const FRONT_RIGHT: u64 = 1 << 1;
    pub const FRONT_CENTER: u64 = 1 << 2;
    pub const LOW_FREQUENCY: u64 = 1 << 3;
    pub const BACK_LEFT: u64 = 1 << 4;
    pub const BACK_RIGHT: u64 = 1 << 5;
    pub const FRONT_LEFT_OF_CENTER: u64 = 1 << 6;
    pub const FRONT_RIGHT_OF_CENTER: u64 = 1 << 7;
    pub const BACK_CENTER: u64 = 1 << 8;
    pub const SIDE_LEFT: u64 = 1 << 9;
    pub const SIDE_RIGHT: u64 = 1 << 10;
    pub const TOP_CENTER: u64 = 1 << 11;
    pub const TOP_FRONT_LEFT: u64 = 1 << 12;
    pub const TOP_FRONT_CENTER: u64 = 1 << 13;
    pub const TOP_FRONT_RIGHT: u64 = 1 << 14;
    pub const STEREO_LEFT: u64 = 1 << 29;
    pub const STEREO_RIGHT: u64 = 1 << 30;
    pub const WIDE_LEFT: u64 = 1 << 31;
    pub const WIDE_RIGHT: u64 = 1 << 32;
    pub const SURROUND_DIRECT_LEFT: u64 = 1 << 33;
    pub const SURROUND_DIRECT_RIGHT: u64 = 1 << 34;
    pub const LOW_FREQUENCY_2: u64 = 1 << 35;
}

const LAYOUT_MONO: u64 = chan::FRONT_CENTER;
const LAYOUT_STEREO: u64 = chan::FRONT_LEFT | chan::FRONT_RIGHT;
const LAYOUT_2_1: u64 = LAYOUT_STEREO | chan::BACK_CENTER;
const LAYOUT_QUAD: u64 = LAYOUT_STEREO | chan::BACK_LEFT | chan::BACK_RIGHT;
const LAYOUT_SURROUND: u64 = LAYOUT_STEREO | chan::FRONT_CENTER;
const LAYOUT_4POINT0: u64 = LAYOUT_SURROUND | chan::BACK_CENTER;
const LAYOUT_5POINT0_BACK: u64 = LAYOUT_SURROUND | chan::BACK_LEFT | chan::BACK_RIGHT;
const LAYOUT_5POINT1_BACK: u64 = LAYOUT_5POINT0_BACK | chan::LOW_FREQUENCY;
const LAYOUT_STEREO_DOWNMIX: u64 = chan::STEREO_LEFT | chan::STEREO_RIGHT;
const LAYOUT_5POINT0: u64 = LAYOUT_SURROUND | chan::SIDE_LEFT | chan::SIDE_RIGHT;
const LAYOUT_5POINT1: u64 = LAYOUT_5POINT0 | chan::LOW_FREQUENCY;

// ---------------------------------------------------------------------------
// mlp.c / mlp_parse.c tables
// ---------------------------------------------------------------------------

/// `ff_mlp_huffman_tables[3][18][2]` (mlp.c): `(code, length)` per symbol.
const MLP_HUFFMAN_TABLES: [[(u8, u8); 18]; 3] = [
    [
        (0x01, 9), (0x01, 8), (0x01, 7), (0x01, 6), (0x01, 5), (0x01, 4), (0x01, 3),
        (0x04, 3), (0x05, 3), (0x06, 3), (0x07, 3), (0x03, 3), (0x05, 4), (0x09, 5),
        (0x11, 6), (0x21, 7), (0x41, 8), (0x81, 9),
    ],
    [
        (0x01, 9), (0x01, 8), (0x01, 7), (0x01, 6), (0x01, 5), (0x01, 4), (0x01, 3),
        (0x02, 2), (0x03, 2), (0x03, 3), (0x05, 4), (0x09, 5), (0x11, 6), (0x21, 7),
        (0x41, 8), (0x81, 9), (0x00, 0), (0x00, 0),
    ],
    [
        (0x01, 9), (0x01, 8), (0x01, 7), (0x01, 6), (0x01, 5), (0x01, 4), (0x01, 3),
        (0x01, 1), (0x03, 3), (0x05, 4), (0x09, 5), (0x11, 6), (0x21, 7), (0x41, 8),
        (0x81, 9), (0x00, 0), (0x00, 0), (0x00, 0),
    ],
];

/// `mlp_quants[16]` (mlp_parse.c).
const MLP_QUANTS: [u8; 16] = [16, 20, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `mlp_channels[32]` (mlp_parse.c).
const MLP_CHANNELS: [u8; 32] = [
    1, 2, 3, 4, 3, 4, 5, 3, 4, 5, 4, 5, 6, 4, 5, 4, 5, 6, 5, 5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// `mlp_layout[32]` (mlp_parse.c) as channel masks.
const MLP_LAYOUT: [u64; 32] = [
    LAYOUT_MONO,
    LAYOUT_STEREO,
    LAYOUT_2_1,
    LAYOUT_QUAD,
    LAYOUT_STEREO | chan::LOW_FREQUENCY,
    LAYOUT_2_1 | chan::LOW_FREQUENCY,
    LAYOUT_QUAD | chan::LOW_FREQUENCY,
    LAYOUT_SURROUND,
    LAYOUT_4POINT0,
    LAYOUT_5POINT0_BACK,
    LAYOUT_SURROUND | chan::LOW_FREQUENCY,
    LAYOUT_4POINT0 | chan::LOW_FREQUENCY,
    LAYOUT_5POINT1_BACK,
    LAYOUT_4POINT0,
    LAYOUT_5POINT0_BACK,
    LAYOUT_SURROUND | chan::LOW_FREQUENCY,
    LAYOUT_4POINT0 | chan::LOW_FREQUENCY,
    LAYOUT_5POINT1_BACK,
    LAYOUT_QUAD | chan::LOW_FREQUENCY,
    LAYOUT_5POINT0_BACK,
    LAYOUT_5POINT1_BACK,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// `thd_chancount[13]` (mlp_parse.h).
const THD_CHANCOUNT: [u8; 13] = [2, 1, 1, 2, 2, 2, 2, 1, 1, 2, 2, 1, 1];

/// `thd_layout[13]` (mlp_parse.h).
const THD_LAYOUT: [u64; 13] = [
    chan::FRONT_LEFT | chan::FRONT_RIGHT,
    chan::FRONT_CENTER,
    chan::LOW_FREQUENCY,
    chan::SIDE_LEFT | chan::SIDE_RIGHT,
    chan::TOP_FRONT_LEFT | chan::TOP_FRONT_RIGHT,
    chan::FRONT_LEFT_OF_CENTER | chan::FRONT_RIGHT_OF_CENTER,
    chan::BACK_LEFT | chan::BACK_RIGHT,
    chan::BACK_CENTER,
    chan::TOP_CENTER,
    chan::SURROUND_DIRECT_LEFT | chan::SURROUND_DIRECT_RIGHT,
    chan::WIDE_LEFT | chan::WIDE_RIGHT,
    chan::TOP_FRONT_CENTER,
    chan::LOW_FREQUENCY_2,
];

/// `thd_channel_order[]` (mlpdec.c) as AVChannel values.
const THD_CHANNEL_ORDER: [i32; 20] = [
    0, 1, 2, 3, 9, 10, 12, 14, 6, 7, 4, 5, 8, 11, 33, 34, 31, 32, 13, 35,
];

/// `mlp_samplerate` (mlp_parse.h).
fn mlp_samplerate(inp: i32) -> i32 {
    if inp == 0xF {
        return 0;
    }
    (if inp & 8 != 0 { 44100 } else { 48000 }) << (inp & 7)
}

/// `truehd_channels` (mlp_parse.h).
fn truehd_channels(chanmap: i32) -> i32 {
    let mut channels = 0;
    for i in 0..13 {
        channels += THD_CHANCOUNT[i] as i32 * ((chanmap >> i) & 1);
    }
    channels
}

/// `truehd_layout` (mlp_parse.h).
fn truehd_layout(chanmap: i32) -> u64 {
    let mut layout = 0u64;
    for i in 0..13 {
        layout |= THD_LAYOUT[i] * ((chanmap >> i) & 1) as u64;
    }
    layout
}

// ---------------------------------------------------------------------------
// MLPHeaderInfo / ff_mlp_read_major_sync (mlp_parse.c)
// ---------------------------------------------------------------------------

/// `MLPHeaderInfo` (mlp_parse.h) - mirrors upstream; only the fields the
/// decoder actually needs are read.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, Default)]
struct MlpHeaderInfo {
    stream_type: i32,
    header_size: i32,
    group1_bits: i32,
    group2_bits: i32,
    group1_samplerate: i32,
    group2_samplerate: i32,
    channel_arrangement: i32,
    channel_modifier_thd_stream0: i32,
    channel_modifier_thd_stream1: i32,
    channel_modifier_thd_stream2: i32,
    channels_mlp: i32,
    channels_thd_stream1: i32,
    channels_thd_stream2: i32,
    channel_layout_mlp: u64,
    channel_layout_thd_stream1: u64,
    channel_layout_thd_stream2: u64,
    access_unit_size: i32,
    access_unit_size_pow2: i32,
    is_vbr: i32,
    peak_bitrate: i32,
    num_substreams: i32,
    extended_substream_info: i32,
    substream_info: i32,
}

/// `mlp_get_major_sync_size` (mlp_parse.c).
fn mlp_get_major_sync_size(buf: &[u8]) -> i32 {
    if buf.len() < 28 {
        return -1;
    }
    let mut size = 28i32;
    if u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) == 0xf872_6fba {
        let has_extension = buf[25] & 1;
        if has_extension != 0 {
            let extensions = buf[26] >> 4;
            size += 2 + extensions as i32 * 2;
        }
    }
    size
}

/// `ff_mlp_read_major_sync` (mlp_parse.c). `gb` is freshly initialised.
fn ff_mlp_read_major_sync(gb: &mut GetBitContext) -> Result<MlpHeaderInfo, i32> {
    let mut mh = MlpHeaderInfo::default();

    let header_size = mlp_get_major_sync_size(gb.buffer());
    if header_size < 0 || gb.bits_left() < header_size * 8 {
        return Err(AVERROR_INVALIDDATA);
    }

    let checksum = mlp_checksum16(gb.buffer(), header_size as usize - 2);
    let stored = u16::from_le_bytes([
        gb.buffer()[header_size as usize - 2],
        gb.buffer()[header_size as usize - 1],
    ]);
    if checksum != stored {
        return Err(AVERROR_INVALIDDATA);
    }

    if gb.get_bits(24) != 0xf8_726f {
        return Err(AVERROR_INVALIDDATA);
    }

    mh.stream_type = gb.get_bits(8) as i32;
    mh.header_size = header_size;

    let ratebits;
    if mh.stream_type == SYNC_MLP {
        mh.group1_bits = MLP_QUANTS[gb.get_bits(4) as usize] as i32;
        mh.group2_bits = MLP_QUANTS[gb.get_bits(4) as usize] as i32;

        ratebits = gb.get_bits(4) as i32;
        mh.group1_samplerate = mlp_samplerate(ratebits);
        mh.group2_samplerate = mlp_samplerate(gb.get_bits(4) as i32);

        gb.skip_bits(11);

        mh.channel_arrangement = gb.get_bits(5) as i32;
        let ca = mh.channel_arrangement as usize;
        mh.channels_mlp = MLP_CHANNELS[ca] as i32;
        mh.channel_layout_mlp = MLP_LAYOUT[ca];
    } else if mh.stream_type == SYNC_TRUEHD {
        mh.group1_bits = 24; // TODO upstream: is this conveyed anywhere?
        mh.group2_bits = 0;

        ratebits = gb.get_bits(4) as i32;
        mh.group1_samplerate = mlp_samplerate(ratebits);
        mh.group2_samplerate = 0;

        gb.skip_bits(4);

        mh.channel_modifier_thd_stream0 = gb.get_bits(2) as i32;
        mh.channel_modifier_thd_stream1 = gb.get_bits(2) as i32;

        mh.channel_arrangement = gb.get_bits(5) as i32;
        mh.channels_thd_stream1 = truehd_channels(mh.channel_arrangement);
        mh.channel_layout_thd_stream1 = truehd_layout(mh.channel_arrangement);

        mh.channel_modifier_thd_stream2 = gb.get_bits(2) as i32;

        let ca = gb.get_bits(13) as i32;
        mh.channels_thd_stream2 = truehd_channels(ca);
        mh.channel_layout_thd_stream2 = truehd_layout(ca);
    } else {
        return Err(AVERROR_INVALIDDATA);
    }

    mh.access_unit_size = 40 << (ratebits & 7);
    mh.access_unit_size_pow2 = 64 << (ratebits & 7);

    gb.skip_bits_long(48);

    mh.is_vbr = gb.get_bits1() as i32;

    // C multiplies in `int` (can overflow at 192 kHz); x86 wraps.
    mh.peak_bitrate = (gb.get_bits(15) as i32)
        .wrapping_mul(mh.group1_samplerate)
        .wrapping_add(8)
        >> 4;

    mh.num_substreams = gb.get_bits(4) as i32;

    gb.skip_bits(2);
    mh.extended_substream_info = gb.get_bits(2) as i32;
    mh.substream_info = gb.get_bits(8) as i32;

    gb.skip_bits_long((header_size - 18) * 8);

    Ok(mh)
}

// ---------------------------------------------------------------------------
// mlp.c checksums / parity
// ---------------------------------------------------------------------------

fn crc_table_63() -> &'static [u32; 257] {
    static TABLE: OnceLock<[u32; 257]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u32; 257];
        let _ = av_crc_init(&mut t, false, 8, 0x63, 257 * 4);
        t
    })
}

fn crc_table_2d() -> &'static [u32; 257] {
    static TABLE: OnceLock<[u32; 257]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u32; 257];
        let _ = av_crc_init(&mut t, false, 16, 0x002D, 257 * 4);
        t
    })
}

fn crc8_ebu(crc: u32, buf: &[u8]) -> u32 {
    match av_crc_get_table(AvCrcId::Crc8Ebu) {
        Some(t) => av_crc(t, crc, buf),
        None => crc,
    }
}

/// `ff_mlp_checksum16` (mlp.c).
fn mlp_checksum16(buf: &[u8], buf_size: usize) -> u16 {
    if buf_size < 2 || buf_size > buf.len() {
        return 0;
    }
    let crc = av_crc(crc_table_2d(), 0, &buf[..buf_size - 2]);
    let last = u16::from_le_bytes([buf[buf_size - 2], buf[buf_size - 1]]);
    (crc as u16) ^ last
}

/// `ff_mlp_checksum8` (mlp.c).
fn mlp_checksum8(buf: &[u8], buf_size: usize) -> u8 {
    if buf_size < 1 || buf_size > buf.len() {
        return 0;
    }
    let mut checksum = av_crc(crc_table_63(), 0x3c, &buf[..buf_size - 1]) as u8;
    checksum ^= buf[buf_size - 1];
    checksum
}

/// `ff_mlp_restart_checksum` (mlp.c): CRC over a non-byte-aligned span
/// starting two bits into `buf[0]`.
fn mlp_restart_checksum(buf: &[u8], bit_size: u32) -> u8 {
    let num_bytes = ((bit_size + 2) / 8) as usize;
    if buf.is_empty() {
        return 0;
    }
    let n = num_bytes.min(buf.len());
    let mut crc = crc8_ebu(buf[0] as u32 & 0xC0, &buf[..n.saturating_sub(1)]);
    if n > 0 {
        crc ^= buf[n - 1] as u32;
    }
    let mut i = 0;
    while i < ((bit_size + 2) & 7) {
        crc <<= 1;
        if crc & 0x100 != 0 {
            crc ^= 0x11D;
        }
        // C reads buf[num_bytes]: the byte after the checksummed span.
        crc ^= ((buf.get(num_bytes).copied().unwrap_or(0) as u32) >> (7 - i)) & 1;
        i += 1;
    }
    crc as u8
}

/// `xor_32_to_8` (mlp.h).
fn xor_32_to_8(mut value: u32) -> u8 {
    value ^= value >> 16;
    value ^= value >> 8;
    value as u8
}

/// `ff_mlp_calculate_parity` (mlp.c): XOR of every byte, folded to 8 bits.
fn mlp_calculate_parity(buf: &[u8]) -> u8 {
    let mut scratch = 0u32;
    for &b in buf {
        scratch ^= b as u32;
    }
    xor_32_to_8(scratch)
}

// ---------------------------------------------------------------------------
// decoder state (MLPDecodeContext / SubStream / ChannelParams)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct FilterParams {
    order: u8,
    shift: u8,
    state: [i32; MAX_FIR_ORDER],
}

#[derive(Clone, Copy)]
struct ChannelParams {
    filter_params: [FilterParams; NUM_FILTERS],
    coeff: [[i32; MAX_FIR_ORDER]; NUM_FILTERS],
    huff_offset: i16,
    sign_huff_offset: i32,
    codebook: u8,
    huff_lsbs: u8,
}

impl Default for ChannelParams {
    fn default() -> Self {
        Self {
            filter_params: std::array::from_fn(|_| FilterParams::default()),
            coeff: [[0; MAX_FIR_ORDER]; NUM_FILTERS],
            huff_offset: 0,
            sign_huff_offset: 0,
            codebook: 0,
            huff_lsbs: 0,
        }
    }
}

struct SubStream {
    restart_seen: bool,
    end_of_stream: bool,

    noise_type: u16,
    min_channel: u8,
    max_channel: u8,
    coded_channels: u64,
    max_matrix_channel: u8,
    ch_assign: [u8; MAX_CHANNELS],
    mask: u64,
    matrix_encoding: i32,
    prev_matrix_encoding: i32,

    channel_params: [ChannelParams; MAX_CHANNELS],

    noise_shift: u8,
    noisegen_seed: u32,

    data_check_present: bool,
    param_presence_flags: u8,

    num_primitive_matrices: u8,
    matrix_out_ch: [u8; MAX_MATRICES],
    lsb_bypass: [u8; MAX_MATRICES],
    matrix_coeff: [[i32; MAX_CHANNELS]; MAX_MATRICES],
    matrix_noise_shift: [u8; MAX_MATRICES],

    quant_step_size: [u8; MAX_CHANNELS],

    blocksize: u16,
    blockpos: u16,

    output_shift: [i8; MAX_CHANNELS],

    lossless_check_data: i32,
}

impl Default for SubStream {
    fn default() -> Self {
        Self {
            restart_seen: false,
            end_of_stream: false,
            noise_type: 0,
            min_channel: 0,
            max_channel: 0,
            coded_channels: 0,
            max_matrix_channel: 0,
            ch_assign: [0; MAX_CHANNELS],
            mask: 0,
            matrix_encoding: AV_MATRIX_ENCODING_NONE,
            prev_matrix_encoding: AV_MATRIX_ENCODING_NONE,
            channel_params: std::array::from_fn(|_| ChannelParams::default()),
            noise_shift: 0,
            noisegen_seed: 0,
            data_check_present: false,
            param_presence_flags: 0,
            num_primitive_matrices: 0,
            matrix_out_ch: [0; MAX_MATRICES],
            lsb_bypass: [0; MAX_MATRICES],
            matrix_coeff: [[0; MAX_CHANNELS]; MAX_MATRICES],
            matrix_noise_shift: [0; MAX_MATRICES],
            quant_step_size: [0; MAX_CHANNELS],
            blocksize: 0,
            blockpos: 0,
            output_shift: [0; MAX_CHANNELS],
            lossless_check_data: 0,
        }
    }
}

/// MLP / TrueHD decoder implementing the [`Decoder`] trait.
pub struct MlpDecoder {
    par: Option<AVCodecParameters>,
    codec_id: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,

    /// `AVCodecContext.ch_layout` as a mask view (0 = unset).
    avctx_ch_layout: u64,
    /// `downmix` AVOption as a mask (0 = none).
    downmix_layout: u64,

    is_major_sync_unit: bool,
    major_sync_header_size: i32,
    params_valid: bool,
    num_substreams: u8,
    extended_substream_info: u8,
    substream_info: u8,
    max_decoded_substream: usize,
    needs_reordering: bool,
    access_unit_size: usize,
    access_unit_size_pow2: usize,

    substream: [SubStream; MAX_SUBSTREAMS],

    matrix_changed: i32,
    filter_changed: [[i32; NUM_FILTERS]; MAX_CHANNELS],

    noise_buffer: [i8; MAX_BLOCKSIZE_POW2],
    bypassed_lsbs: [[u8; MAX_CHANNELS]; MAX_BLOCKSIZE],
    sample_buffer: [[i32; MAX_CHANNELS]; MAX_BLOCKSIZE],

    huff_vlc: [VlcTable; 3],

    sample_fmt: i32,
    sample_rate: i32,
    bits_per_raw_sample: i32,
}

fn build_huff_vlc() -> [VlcTable; 3] {
    std::array::from_fn(|i| {
        let bits: Vec<u8> = MLP_HUFFMAN_TABLES[i].iter().map(|e| e.1).collect();
        let codes: Vec<u32> = MLP_HUFFMAN_TABLES[i].iter().map(|e| e.0 as u32).collect();
        VlcTable::init_sparse(VLC_BITS, &bits, &codes, None)
            .expect("static MLP Huffman tables are valid")
    })
}

impl MlpDecoder {
    /// New decoder for MLP or TrueHD: [`Decoder::open`] selects the codec
    /// from `AVCodecParameters::codec_id`.
    #[must_use]
    pub fn new() -> Self {
        let mut substream: [SubStream; MAX_SUBSTREAMS] = std::array::from_fn(|_| SubStream::default());
        for s in &mut substream {
            s.lossless_check_data = -1; // 0xffffffff
        }
        Self {
            par: None,
            codec_id: AV_CODEC_ID_MLP,
            queue: VecDeque::new(),
            flushed: false,
            avctx_ch_layout: 0,
            downmix_layout: 0,
            is_major_sync_unit: false,
            major_sync_header_size: 0,
            params_valid: false,
            num_substreams: 0,
            extended_substream_info: 0,
            substream_info: 0,
            max_decoded_substream: 0,
            needs_reordering: false,
            access_unit_size: 0,
            access_unit_size_pow2: 0,
            substream,
            matrix_changed: 0,
            filter_changed: [[0; NUM_FILTERS]; MAX_CHANNELS],
            noise_buffer: [0; MAX_BLOCKSIZE_POW2],
            bypassed_lsbs: [[0; MAX_CHANNELS]; MAX_BLOCKSIZE],
            sample_buffer: [[0; MAX_CHANNELS]; MAX_BLOCKSIZE],
            huff_vlc: build_huff_vlc(),
            sample_fmt: AV_SAMPLE_FMT_S16,
            sample_rate: 0,
            bits_per_raw_sample: 0,
        }
    }

    /// Request a specific channel layout from the decoder (upstream
    /// `downmix` AVOption). Only stereo, stereo downmix, 5.0 and 5.1 are
    /// accepted, exactly like `mlp_decode_init`; anything else is ignored.
    pub fn set_downmix_layout(&mut self, mask: u64) {
        self.downmix_layout = if mask == LAYOUT_STEREO
            || mask == LAYOUT_STEREO_DOWNMIX
            || mask == LAYOUT_5POINT0
            || mask == LAYOUT_5POINT1
        {
            mask
        } else {
            0
        };
    }

    /// Matrix encoding of the last decoded frame (`AVMatrixEncoding`): 0 none,
    /// 1 Dolby Surround, 2 Dolby EX, 3 Dolby Headphone. This crate's AVFrame
    /// has no side-data slot for it, so it is exposed here instead.
    #[must_use]
    pub fn matrix_encoding(&self) -> i32 {
        self.substream[self.max_decoded_substream].matrix_encoding
    }

    /// `AVCodecContext::bits_per_raw_sample` from the last major sync
    /// (16 for MLP 16-bit, 24 for TrueHD / 24-bit MLP).
    #[must_use]
    pub fn bits_per_raw_sample(&self) -> i32 {
        self.bits_per_raw_sample
    }

    /// `extended_substream_info` from the last major sync (16-channel
    /// presentation hint; the 4th substream is not decoded).
    #[must_use]
    pub fn extended_substream_info(&self) -> u8 {
        self.extended_substream_info
    }

    // -- read_major_sync ---------------------------------------------------

    fn read_major_sync(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let mh = ff_mlp_read_major_sync(gb)?;

        if mh.group1_bits == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if mh.group2_bits > mh.group1_bits {
            return Err(AVERROR_INVALIDDATA);
        }
        if mh.group2_samplerate != 0 && mh.group2_samplerate != mh.group1_samplerate {
            return Err(AVERROR_INVALIDDATA);
        }
        if mh.group1_samplerate == 0 || mh.group1_samplerate > MAX_SAMPLERATE {
            return Err(AVERROR_INVALIDDATA);
        }
        if mh.access_unit_size > MAX_BLOCKSIZE as i32 || mh.access_unit_size_pow2 > MAX_BLOCKSIZE_POW2 as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if mh.num_substreams == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.codec_id == AV_CODEC_ID_MLP && mh.num_substreams > 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if mh.num_substreams > MAX_SUBSTREAMS as i32 {
            return Err(AVERROR_PATCHWELCOME);
        }

        self.major_sync_header_size = mh.header_size;
        self.access_unit_size = mh.access_unit_size as usize;
        self.access_unit_size_pow2 = mh.access_unit_size_pow2 as usize;
        self.num_substreams = mh.num_substreams as u8;
        self.extended_substream_info = mh.extended_substream_info as u8;
        self.substream_info = mh.substream_info as u8;

        // 4th substream + MSB of substream_info = 16-channel presentation
        // (Atmos). Profile only; the 4th substream is not decoded.

        // Limit to 3 substreams: the 4th is Atmos non-audio data.
        self.max_decoded_substream = (self.num_substreams as usize - 1).min(2);

        self.sample_rate = mh.group1_samplerate;
        self.bits_per_raw_sample = mh.group1_bits;
        self.sample_fmt = if mh.group1_bits > 16 {
            AV_SAMPLE_FMT_S32
        } else {
            AV_SAMPLE_FMT_S16
        };

        self.params_valid = true;
        for s in &mut self.substream {
            s.restart_seen = false;
        }

        if self.codec_id == AV_CODEC_ID_MLP {
            if mh.stream_type != SYNC_MLP {
                return Err(AVERROR_PATCHWELCOME);
            }
            if mh.num_substreams > 1 {
                self.substream[0].mask = LAYOUT_STEREO;
                self.substream[1].mask = mh.channel_layout_mlp;
            } else {
                self.substream[0].mask = mh.channel_layout_mlp;
            }
        } else {
            if mh.stream_type != SYNC_TRUEHD {
                return Err(AVERROR_PATCHWELCOME);
            }
            self.substream[1].mask = mh.channel_layout_thd_stream1;
            if mh.channels_thd_stream1 == 2 && mh.channels_thd_stream2 == 2 {
                self.substream[0].mask = LAYOUT_STEREO;
            }
            if mh.num_substreams > 1 {
                self.substream[0].mask = LAYOUT_STEREO;
            }
            if mh.num_substreams == 1 && mh.channels_thd_stream1 == 1 && mh.channels_thd_stream2 == 1 {
                self.substream[0].mask = LAYOUT_MONO;
            }
            if mh.num_substreams > 2 {
                self.substream[2].mask = if mh.channel_layout_thd_stream2 != 0 {
                    mh.channel_layout_thd_stream2
                } else {
                    mh.channel_layout_thd_stream1
                };
            }
            if mh.num_substreams == 2
                && (self.downmix_layout == 0 || self.downmix_layout.count_ones() > 2)
            {
                self.substream[1].mask = mh.channel_layout_thd_stream2;
            }
        }

        self.needs_reordering =
            (18..=20).contains(&mh.channel_arrangement);

        for s in &mut self.substream {
            s.matrix_encoding = AV_MATRIX_ENCODING_NONE;
        }
        if self.codec_id == AV_CODEC_ID_TRUEHD {
            if mh.num_substreams > 2
                && mh.channel_layout_thd_stream2 & chan::SIDE_LEFT != 0
                && mh.channel_layout_thd_stream2 & chan::SIDE_RIGHT != 0
                && mh.channel_modifier_thd_stream2 == 2 // SURROUNDEX
            {
                self.substream[2].matrix_encoding = AV_MATRIX_ENCODING_DOLBYEX;
            }
            if mh.num_substreams > 1
                && mh.channel_layout_thd_stream1 & chan::SIDE_LEFT != 0
                && mh.channel_layout_thd_stream1 & chan::SIDE_RIGHT != 0
                && mh.channel_modifier_thd_stream1 == 2
            {
                self.substream[1].matrix_encoding = AV_MATRIX_ENCODING_DOLBYEX;
            }
            if mh.num_substreams > 0 {
                match mh.channel_modifier_thd_stream0 {
                    1 => self.substream[0].matrix_encoding = AV_MATRIX_ENCODING_DOLBY,
                    2 => self.substream[0].matrix_encoding = AV_MATRIX_ENCODING_DOLBYHEADPHONE,
                    _ => {}
                }
            }
        }

        Ok(())
    }

    // -- read_restart_header ----------------------------------------------

    fn read_restart_header(
        &mut self,
        gb: &mut GetBitContext,
        buf: &[u8],
        substr: usize,
    ) -> Result<(), i32> {
        let codec_id = self.codec_id;
        let downmix_layout = self.downmix_layout;
        let needs_reordering = self.needs_reordering;
        let mut max_decoded = self.max_decoded_substream;
        let mut avctx_ch_layout = self.avctx_ch_layout;

        let start_count = gb.get_bits_count();
        let sync_word = gb.get_bits(13);
        if sync_word != 0x31ea >> 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        let noise_type = gb.get_bits1() as u16;
        if codec_id == AV_CODEC_ID_MLP && noise_type != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        gb.skip_bits(16); // output timestamp

        let min_channel = gb.get_bits(4) as i32;
        let max_channel = gb.get_bits(4) as i32;
        let max_matrix_channel = gb.get_bits(4) as i32;

        let std_max_matrix_channel = if codec_id == AV_CODEC_ID_MLP {
            MAX_MATRIX_CHANNEL_MLP
        } else {
            MAX_MATRIX_CHANNEL_TRUEHD
        };

        if max_matrix_channel > std_max_matrix_channel {
            return Err(AVERROR_INVALIDDATA);
        }
        if max_matrix_channel > MAX_MATRIX_CHANNEL_MLP && noise_type == 0 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if max_channel + 1 > MAX_CHANNELS as i32 || max_channel + 1 < min_channel {
            return Err(AVERROR_INVALIDDATA);
        }

        let s = &mut self.substream[substr];
        s.min_channel = min_channel as u8;
        s.max_channel = max_channel as u8;
        let nch = (max_channel - min_channel + 1) as u32;
        s.coded_channels = (((1u64 << nch) - 1) << min_channel) as u64;
        s.max_matrix_channel = max_matrix_channel as u8;
        s.noise_type = noise_type;

        if downmix_layout != 0
            && s.mask != 0
            && (downmix_layout & s.mask) == downmix_layout
            && max_decoded > substr
        {
            max_decoded = substr;
            // Assign immediately: a later error keeps the reduction in C.
            self.max_decoded_substream = max_decoded;
        }

        s.noise_shift = gb.get_bits(4) as u8;
        s.noisegen_seed = gb.get_bits(23);

        gb.skip_bits(19);

        s.data_check_present = gb.get_bits1() != 0;
        let lossless_check = gb.get_bits(8);
        let _ = lossless_check; // upstream only logs a mismatch

        gb.skip_bits(16);

        s.ch_assign = [0; MAX_CHANNELS];

        for ch in 0..=s.max_matrix_channel as usize {
            let mut ch_assign = gb.get_bits(6) as i32;
            if codec_id == AV_CODEC_ID_TRUEHD {
                let channel = thd_channel_layout_extract_channel(s.mask, ch_assign);
                ch_assign = channel_layout_index_from_channel(s.mask, channel);
            }
            if ch_assign < 0 || ch_assign > s.max_matrix_channel as i32 {
                return Err(AVERROR_PATCHWELCOME);
            }
            s.ch_assign[ch_assign as usize] = ch as u8;
        }

        let checksum = mlp_restart_checksum(buf, (gb.get_bits_count() - start_count) as u32);
        let stream_checksum = gb.get_bits(8);
        let _ = (checksum, stream_checksum); // upstream only logs a mismatch

        s.param_presence_flags = 0xff;
        s.num_primitive_matrices = 0;
        s.blocksize = 8;
        s.lossless_check_data = 0;

        s.output_shift = [0; MAX_CHANNELS];
        s.quant_step_size = [0; MAX_CHANNELS];

        for ch in s.min_channel as usize..=s.max_channel as usize {
            let cp = &mut s.channel_params[ch];
            cp.filter_params[FIR].order = 0;
            cp.filter_params[IIR].order = 0;
            cp.filter_params[FIR].shift = 0;
            cp.filter_params[IIR].shift = 0;

            // Default audio coding is 24-bit raw PCM.
            cp.huff_offset = 0;
            cp.sign_huff_offset = -(1 << 23);
            cp.codebook = 0;
            cp.huff_lsbs = 24;
        }

        if substr == max_decoded {
            avctx_ch_layout = s.mask;

            if codec_id == AV_CODEC_ID_MLP && needs_reordering {
                if s.mask == (LAYOUT_QUAD | chan::LOW_FREQUENCY) || s.mask == LAYOUT_5POINT0_BACK {
                    let i = s.ch_assign[4];
                    s.ch_assign[4] = s.ch_assign[3];
                    s.ch_assign[3] = s.ch_assign[2];
                    s.ch_assign[2] = i;
                } else if s.mask == LAYOUT_5POINT1_BACK {
                    s.ch_assign.swap(2, 4);
                    s.ch_assign.swap(3, 5);
                }
            }
        }

        self.max_decoded_substream = max_decoded;
        self.avctx_ch_layout = avctx_ch_layout;
        Ok(())
    }

    // -- filter / matrix / channel parameters -----------------------------

    // -- read_decoding_params ---------------------------------------------

    fn read_decoding_params(
        &mut self,
        gb: &mut GetBitContext,
        substr: usize,
    ) -> Result<(), i32> {
        let mut ret: Result<(), i32> = Ok(());
        let mut recompute_sho: u32 = 0;

        if self.substream[substr].param_presence_flags & PARAM_PRESENCE != 0
            && gb.get_bits1() != 0
        {
            self.substream[substr].param_presence_flags = gb.get_bits(8) as u8;
        }

        if self.substream[substr].param_presence_flags & PARAM_BLOCKSIZE != 0
            && gb.get_bits1() != 0
        {
            let blocksize = gb.get_bits(9);
            if blocksize < 8 || blocksize as usize > self.access_unit_size {
                self.substream[substr].blocksize = 0;
                return Err(AVERROR_INVALIDDATA);
            }
            self.substream[substr].blocksize = blocksize as u16;
        }

        if self.substream[substr].param_presence_flags & PARAM_MATRIX != 0
            && gb.get_bits1() != 0
        {
            self.read_matrix_params(gb, substr)?;
        }

        if self.substream[substr].param_presence_flags & PARAM_OUTSHIFT != 0
            && gb.get_bits1() != 0
        {
            let max = self.substream[substr].max_matrix_channel as usize;
            for ch in 0..=max {
                let v = gb.get_sbits(4);
                let v = if v < 0 {
                    // upstream requests a sample and resets to 0
                    0
                } else {
                    v as i8
                };
                self.substream[substr].output_shift[ch] = v;
            }
        }

        if self.substream[substr].param_presence_flags & PARAM_QUANTSTEP != 0
            && gb.get_bits1() != 0
        {
            let max = self.substream[substr].max_channel as usize;
            for ch in 0..=max {
                self.substream[substr].quant_step_size[ch] = gb.get_bits(4) as u8;
                recompute_sho |= 1 << ch;
            }
        }

        let min = self.substream[substr].min_channel as usize;
        let max = self.substream[substr].max_channel as usize;
        for ch in min..=max {
            if gb.get_bits1() != 0 {
                recompute_sho |= 1 << ch;
                if let Err(e) = self.read_channel_params(gb, substr, ch) {
                    ret = Err(e);
                    break;
                }
            }
        }

        let max_ch = self.substream[substr].max_channel as usize;
        for ch in 0..=max_ch {
            if recompute_sho & (1 << ch) != 0 {
                let mut cp = self.substream[substr].channel_params[ch];
                let quant = self.substream[substr].quant_step_size[ch];
                if cp.codebook > 0 && (cp.huff_lsbs as i32) < quant as i32 {
                    if ret.is_ok() {
                        ret = Err(AVERROR_INVALIDDATA);
                    }
                    self.substream[substr].quant_step_size[ch] = 0;
                }
                let quant = self.substream[substr].quant_step_size[ch];
                cp.sign_huff_offset = calculate_sign_huff(&cp, quant);
                self.substream[substr].channel_params[ch] = cp;
            }
        }

        ret
    }

    fn read_matrix_params(
        &mut self,
        gb: &mut GetBitContext,
        substr: usize,
    ) -> Result<(), i32> {
        let codec_id = self.codec_id;
        let max_primitive_matrices = if codec_id == AV_CODEC_ID_MLP {
            MAX_MATRICES_MLP
        } else {
            MAX_MATRICES_TRUEHD
        };

        if self.matrix_changed > 1 {
            self.matrix_changed += 1;
            return Err(AVERROR_INVALIDDATA);
        }
        self.matrix_changed += 1;

        let s = &mut self.substream[substr];
        s.num_primitive_matrices = gb.get_bits(4) as u8;

        if s.num_primitive_matrices as usize > max_primitive_matrices {
            s.num_primitive_matrices = 0;
            s.matrix_out_ch = [0; MAX_MATRICES];
            return Err(AVERROR_INVALIDDATA);
        }

        for mat in 0..s.num_primitive_matrices as usize {
            s.matrix_out_ch[mat] = gb.get_bits(4) as u8;
            let frac_bits = gb.get_bits(4) as i32;
            s.lsb_bypass[mat] = gb.get_bits1() as u8;

            if s.matrix_out_ch[mat] as i32 > s.max_matrix_channel as i32 || frac_bits > 14 {
                s.num_primitive_matrices = 0;
                s.matrix_out_ch = [0; MAX_MATRICES];
                return Err(AVERROR_INVALIDDATA);
            }

            let mut max_chan = s.max_matrix_channel as i32;
            if s.noise_type == 0 {
                max_chan += 2;
            }

            for ch in 0..=max_chan as usize {
                let mut coeff_val = 0i32;
                if gb.get_bits1() != 0 {
                    coeff_val = gb.get_sbits(frac_bits + 2);
                }
                if ch < MAX_CHANNELS {
                    s.matrix_coeff[mat][ch] = coeff_val.wrapping_mul(1 << (14 - frac_bits));
                }
            }

            s.matrix_noise_shift[mat] = if s.noise_type != 0 {
                gb.get_bits(4) as u8
            } else {
                0
            };
        }

        Ok(())
    }

    fn read_channel_params(
        &mut self,
        gb: &mut GetBitContext,
        substr: usize,
        ch: usize,
    ) -> Result<(), i32> {
        let flags = self.substream[substr].param_presence_flags;
        let mut cp = self.substream[substr].channel_params[ch];

        if flags & PARAM_FIR != 0 && gb.get_bits1() != 0 {
            if let Err(e) = read_filter_params(gb, &mut self.filter_changed[ch], &mut cp, FIR) {
                self.substream[substr].channel_params[ch] = cp;
                return Err(e);
            }
        }
        if flags & PARAM_IIR != 0 && gb.get_bits1() != 0 {
            if let Err(e) = read_filter_params(gb, &mut self.filter_changed[ch], &mut cp, IIR) {
                self.substream[substr].channel_params[ch] = cp;
                return Err(e);
            }
        }

        let fir = cp.filter_params[FIR];
        let iir = cp.filter_params[IIR];

        if fir.order as i32 + iir.order as i32 > 8 {
            self.substream[substr].channel_params[ch] = cp;
            return Err(AVERROR_INVALIDDATA);
        }
        if fir.order != 0 && iir.order != 0 && fir.shift != iir.shift {
            self.substream[substr].channel_params[ch] = cp;
            return Err(AVERROR_INVALIDDATA);
        }
        if fir.order == 0 && iir.order != 0 {
            cp.filter_params[FIR].shift = iir.shift;
        }

        if flags & PARAM_HUFFOFFSET != 0 && gb.get_bits1() != 0 {
            cp.huff_offset = gb.get_sbits(15) as i16;
        }

        cp.codebook = gb.get_bits(2) as u8;
        cp.huff_lsbs = gb.get_bits(5) as u8;

        if cp.codebook > 0 && cp.huff_lsbs > 24 {
            cp.huff_lsbs = 0;
            self.substream[substr].channel_params[ch] = cp;
            return Err(AVERROR_INVALIDDATA);
        }

        self.substream[substr].channel_params[ch] = cp;
        Ok(())
    }

    // -- block data --------------------------------------------------------

    fn read_huff_channels(
        &mut self,
        gb: &mut GetBitContext,
        substr: usize,
        pos: usize,
    ) -> Result<(), i32> {
        let num_mat = self.substream[substr].num_primitive_matrices as usize;
        let blockpos = self.substream[substr].blockpos as usize;

        for mat in 0..num_mat {
            if self.substream[substr].lsb_bypass[mat] != 0 {
                self.bypassed_lsbs[blockpos + pos][mat] = gb.get_bits1() as u8;
            }
        }

        let min = self.substream[substr].min_channel as usize;
        let max = self.substream[substr].max_channel as usize;
        for channel in min..=max {
            let cp = self.substream[substr].channel_params[channel];
            let quant = self.substream[substr].quant_step_size[channel] as i32;
            let codebook = cp.codebook as i32;
            let lsb_bits = cp.huff_lsbs as i32 - quant;
            let mut result = 0i32;

            if codebook > 0 {
                result = self.huff_vlc[(codebook - 1) as usize].get_vlc2(gb, 1);
            }
            if result < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if lsb_bits > 0 {
                result = (result << lsb_bits) + gb.get_bits_long(lsb_bits) as i32;
            }
            result = result.wrapping_add(cp.sign_huff_offset);
            result = result.wrapping_mul(1i32.wrapping_shl(quant as u32));

            self.sample_buffer[blockpos + pos][channel] = result;
        }
        Ok(())
    }

    fn filter_channel(&mut self, substr: usize, channel: usize) {
        let cp = self.substream[substr].channel_params[channel];
        let fir = cp.filter_params[FIR];
        let iir = cp.filter_params[IIR];
        let blocksize = self.substream[substr].blocksize as usize;
        let blockpos = self.substream[substr].blockpos as usize;
        let quant = self.substream[substr].quant_step_size[channel];
        let mask = msb_mask(quant);

        let mut fir_state = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
        let mut iir_state = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
        fir_state[MAX_BLOCKSIZE..].copy_from_slice(&fir.state);
        iir_state[MAX_BLOCKSIZE..MAX_BLOCKSIZE + MAX_IIR_ORDER]
            .copy_from_slice(&iir.state[..MAX_IIR_ORDER]);

        mlp_filter_channel(
            &mut fir_state,
            &mut iir_state,
            &cp.coeff[FIR],
            &cp.coeff[IIR],
            fir.order as usize,
            iir.order as usize,
            fir.shift as u32,
            mask,
            blocksize,
            &mut self.sample_buffer[blockpos..blockpos + blocksize],
            channel,
        );

        let base = MAX_BLOCKSIZE - blocksize;
        self.substream[substr].channel_params[channel].filter_params[FIR]
            .state
            .copy_from_slice(&fir_state[base..base + MAX_FIR_ORDER]);
        self.substream[substr].channel_params[channel].filter_params[IIR]
            .state[..MAX_IIR_ORDER]
            .copy_from_slice(&iir_state[base..base + MAX_IIR_ORDER]);
    }

    fn read_block_data(&mut self, gb: &mut GetBitContext, substr: usize) -> Result<(), i32> {
        let data_check_present = self.substream[substr].data_check_present;
        let mut expected_stream_pos = 0i32;

        if data_check_present {
            expected_stream_pos = gb.get_bits_count();
            expected_stream_pos += gb.get_bits(16) as i32;
        }

        let blocksize = self.substream[substr].blocksize as usize;
        let blockpos = self.substream[substr].blockpos as usize;
        if blockpos + blocksize > self.access_unit_size {
            return Err(AVERROR_INVALIDDATA);
        }

        for row in blockpos..blockpos + blocksize {
            self.bypassed_lsbs[row] = [0; MAX_CHANNELS];
        }

        for i in 0..blocksize {
            self.read_huff_channels(gb, substr, i)?;
        }

        let min = self.substream[substr].min_channel as usize;
        let max = self.substream[substr].max_channel as usize;
        for ch in min..=max {
            self.filter_channel(substr, ch);
        }

        self.substream[substr].blockpos += blocksize as u16;

        if data_check_present {
            // upstream only logs when the block length differs
            let _ = gb.get_bits_count() != expected_stream_pos;
            gb.skip_bits(8);
        }

        Ok(())
    }

    // -- output ------------------------------------------------------------

    fn generate_2_noise_channels(&mut self, substr: usize) {
        let s = &mut self.substream[substr];
        let mut seed = s.noisegen_seed;
        let maxchan = s.max_matrix_channel as usize;
        let noise_shift = s.noise_shift as u32;
        let blockpos = s.blockpos as usize;

        for i in 0..blockpos {
            // C: `uint16_t seed_shr7 = seed >> 7;` (truncated to 16 bits)
            let seed_shr7 = (seed >> 7) & 0xFFFF;
            self.sample_buffer[i][maxchan + 1] = ((seed >> 15) as u8 as i8 as i32)
                .wrapping_mul(1i32.wrapping_shl(noise_shift));
            self.sample_buffer[i][maxchan + 2] = (seed_shr7 as u8 as i8 as i32)
                .wrapping_mul(1i32.wrapping_shl(noise_shift));

            seed = (seed << 16) ^ seed_shr7 ^ (seed_shr7 << 5);
        }

        s.noisegen_seed = seed;
    }

    fn fill_noise_buffer(&mut self, substr: usize) {
        let s = &mut self.substream[substr];
        let mut seed = s.noisegen_seed;

        for i in 0..self.access_unit_size_pow2 {
            let seed_shr15 = (seed >> 15) & 0xff;
            self.noise_buffer[i] = NOISE_TABLE[seed_shr15 as usize];
            seed = (seed << 8) ^ seed_shr15 ^ (seed_shr15 << 5);
        }

        s.noisegen_seed = seed;
    }

    fn output_data(&mut self, substr: usize, pts: i64) -> Result<AVFrame, i32> {
        let s_max_matrix = self.substream[substr].max_matrix_channel as i32;
        let nb_channels = self.avctx_ch_layout.count_ones() as i32;
        if nb_channels != s_max_matrix + 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        let blockpos = self.substream[substr].blockpos as usize;
        if blockpos == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut maxchan = self.substream[substr].max_matrix_channel as usize;
        if self.substream[substr].noise_type == 0 {
            self.generate_2_noise_channels(substr);
            maxchan += 2;
        } else {
            self.fill_noise_buffer(substr);
        }

        // Apply the channel matrices in turn.
        let num_mat = self.substream[substr].num_primitive_matrices as usize;
        for mat in 0..num_mat {
            let coeffs = self.substream[substr].matrix_coeff[mat];
            let dest_ch = self.substream[substr].matrix_out_ch[mat] as usize;
            let noise_shift = self.substream[substr].matrix_noise_shift[mat] as i32;
            let mask = msb_mask(self.substream[substr].quant_step_size[dest_ch]);
            rematrix_channel(
                &mut self.sample_buffer,
                &coeffs,
                &self.bypassed_lsbs,
                &self.noise_buffer,
                (num_mat - mat) as i32,
                dest_ch,
                mat,
                blockpos,
                maxchan,
                noise_shift,
                self.access_unit_size_pow2,
                mask,
            );
        }

        let is32 = self.sample_fmt == AV_SAMPLE_FMT_S32;
        let mut bytes: Vec<u8> = Vec::with_capacity(blockpos * (s_max_matrix as usize + 1) * if is32 { 4 } else { 2 });
        let lossless = pack_output(
            self.substream[substr].lossless_check_data,
            blockpos,
            &self.sample_buffer,
            &mut bytes,
            &self.substream[substr].ch_assign,
            &self.substream[substr].output_shift,
            self.substream[substr].max_matrix_channel as usize,
            is32,
        );
        self.substream[substr].lossless_check_data = lossless;

        let mut frame = AVFrame::new();
        frame.format = self.sample_fmt;
        frame.nb_samples = blockpos as i32;
        frame.channels = nb_channels;
        frame.channel_layout = self.substream[substr].mask;
        frame.sample_rate = self.sample_rate;
        frame.pts = pts;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        frame.linesize[0] = bytes.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        if self.is_major_sync_unit {
            // AV_FRAME_FLAG_KEY (libavutil/frame.h)
            frame.flags |= 1 << 0;
        }
        Ok(frame)
    }

    // -- access unit -------------------------------------------------------

    fn decode_access_unit(
        &mut self,
        data: &[u8],
        pts: i64,
        side_data: &[(i32, Vec<u8>)],
    ) -> Result<usize, i32> {
        if data.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let length = ((u16::from_be_bytes([data[0], data[1]]) & 0xfff) as usize) * 2;
        if length < 4 || length > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let au = &data[..length];

        let mut gb = GetBitContext::init_get_bits(&au[4..]);

        let mut header_size = 4usize;
        self.is_major_sync_unit = false;
        if gb.show_bits_long(31) == (0xf872_6fba_u32 >> 1) {
            // C normalises every read_major_sync failure to INVALIDDATA
            // (the `error:` label) and invalidates the stream parameters.
            if self.read_major_sync(&mut gb).is_err() {
                self.params_valid = false;
                return Err(AVERROR_INVALIDDATA);
            }
            self.is_major_sync_unit = true;
            header_size += self.major_sync_header_size as usize;
        }

        if !self.params_valid {
            return Ok(length);
        }

        let mut substr_header_size = 0usize;
        let mut substream_parity_present = [false; MAX_SUBSTREAMS];
        let mut substream_data_len = [0u16; MAX_SUBSTREAMS];
        let mut substream_start = 0usize;

        for substr in 0..self.num_substreams as usize {
            let extraword_present = gb.get_bits1() != 0;
            let nonrestart_substr = gb.get_bits1() != 0;
            let checkdata_present = gb.get_bits1() != 0;
            gb.skip_bits1();

            let mut end = (gb.get_bits(12) as usize) * 2;
            substr_header_size += 2;

            if extraword_present {
                if self.codec_id == AV_CODEC_ID_MLP {
                    return Err(AVERROR_INVALIDDATA);
                }
                gb.skip_bits(16);
                substr_header_size += 2;
            }

            if length < header_size + substr_header_size {
                return Err(AVERROR_INVALIDDATA);
            }

            if nonrestart_substr == self.is_major_sync_unit {
                return Err(AVERROR_INVALIDDATA);
            }

            if end + header_size + substr_header_size > length {
                end = length - header_size - substr_header_size;
            }

            if end < substream_start {
                return Err(AVERROR_INVALIDDATA);
            }

            if substr > self.max_decoded_substream {
                continue;
            }

            substream_parity_present[substr] = checkdata_present;
            substream_data_len[substr] = (end - substream_start) as u16;
            substream_start = end;
        }

        let mut parity_bits = mlp_calculate_parity(&au[..4]);
        parity_bits ^=
            mlp_calculate_parity(&au[header_size..header_size + substr_header_size]);

        if ((parity_bits >> 4) ^ parity_bits) & 0xF != 0xF {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut buf = &au[header_size + substr_header_size..];

        // C re-evaluates `substr <= m->max_decoded_substream` each pass: the
        // downmix option can shrink max_decoded while substream 0 decodes.
        let mut substr = 0usize;
        while substr <= self.max_decoded_substream {
            let slen = substream_data_len[substr] as usize;
            if buf.len() < slen {
                return Err(AVERROR_INVALIDDATA);
            }
            let sbuf = &buf[..slen];
            let mut sgb = GetBitContext::init_get_bits(sbuf);

            self.matrix_changed = 0;
            self.filter_changed = [[0; NUM_FILTERS]; MAX_CHANNELS];

            self.substream[substr].blockpos = 0;

            let mut skip_substr = false;
            loop {
                if sgb.get_bits1() != 0 {
                    if sgb.get_bits1() != 0 {
                        // A restart header should be present.
                        if self.read_restart_header(&mut sgb, sbuf, substr).is_err() {
                            skip_substr = true;
                            break;
                        }
                        self.substream[substr].restart_seen = true;
                    }

                    if !self.substream[substr].restart_seen {
                        skip_substr = true;
                        break;
                    }
                    if self.read_decoding_params(&mut sgb, substr).is_err() {
                        skip_substr = true;
                        break;
                    }
                }

                if !self.substream[substr].restart_seen {
                    skip_substr = true;
                    break;
                }

                let nb = self.avctx_ch_layout.count_ones() as i32;
                let info = self.substream_info as i32;
                if ((nb == 6 && ((info >> 2) & 0x3) != 0x3)
                    || (nb == 8
                        && ((info >> 4) & 0x7) != 0x7
                        && ((info >> 4) & 0x7) != 0x6
                        && ((info >> 4) & 0x7) != 0x3))
                    && substr > 0
                    && substr < self.max_decoded_substream
                    && self.substream[substr].min_channel <= self.substream[substr - 1].max_channel
                {
                    skip_substr = true;
                    break;
                }

                if substr != self.max_decoded_substream
                    && (self.substream[substr].coded_channels
                        & self.substream[self.max_decoded_substream].coded_channels)
                        != 0
                {
                    skip_substr = true;
                    break;
                }

                self.read_block_data(&mut sgb, substr)?;

                if sgb.get_bits_count() >= (slen as i32) * 8 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if sgb.get_bits1() != 0 {
                    break;
                }
            }

            if !skip_substr {
                sgb.skip_bits((-sgb.get_bits_count()) & 15);

                if (slen as i32) * 8 - sgb.get_bits_count() >= 32 {
                    if sgb.get_bits(16) != 0xD234 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let shorten_by = sgb.get_bits(16) as i32;
                    if self.codec_id == AV_CODEC_ID_TRUEHD && shorten_by & 0x2000 != 0 {
                        let mut padding =
                            (shorten_by & 0x1FFF).min(self.substream[substr].blockpos as i32);
                        if let Some((_, sd)) = side_data
                            .iter()
                            .find(|(t, b)| *t == AV_PKT_DATA_SKIP_SAMPLES && b.len() >= 10)
                        {
                            let discard =
                                u32::from_le_bytes([sd[4], sd[5], sd[6], sd[7]]) as i32;
                            if discard <= self.substream[substr].blockpos as i32 {
                                padding -= padding.min(discard);
                            }
                        }
                        self.substream[substr].blockpos -= padding as u16;
                    } else if self.codec_id == AV_CODEC_ID_MLP && shorten_by != 0xD234 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.substream[substr].end_of_stream = true;
                }

                if substream_parity_present[substr] {
                    if (slen as i32) * 8 - sgb.get_bits_count() != 16 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let parity = mlp_calculate_parity(&sbuf[..slen - 2]);
                    let checksum = mlp_checksum8(sbuf, slen - 2);
                    // upstream only logs mismatches
                    let _ = (sgb.get_bits(8) as u8) ^ parity != 0xa9;
                    let _ = sgb.get_bits(8) as u8 != checksum;
                }

                if (slen as i32) * 8 != sgb.get_bits_count() {
                    return Err(AVERROR_INVALIDDATA);
                }
            }

            // next_substr: upstream logs when no restart header was seen.
            buf = &buf[slen..];
            substr += 1;
        }

        let frame = self.output_data(self.max_decoded_substream, pts)?;

        for substr in 0..=self.max_decoded_substream {
            if self.substream[substr].end_of_stream {
                self.substream[substr].lossless_check_data = -1;
                self.substream[substr].end_of_stream = false;
                self.params_valid = false;
            }
        }

        self.queue.push_back(frame);
        Ok(length)
    }
}

impl Default for MlpDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for MlpDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.codec_id = par.codec_id;
        self.avctx_ch_layout = par.ch_layout.mask;
        // mlp_decode_init: a requested downmix layout replaces the
        // container-provided channel layout outright.
        if self.downmix_layout != 0 {
            self.avctx_ch_layout = self.downmix_layout;
        }
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let data = pkt.data();
                let mut pos = 0usize;
                while pos < data.len() {
                    let remaining = &data[pos..];
                    if remaining.len() < 4 {
                        break;
                    }
                    let consumed = self.decode_access_unit(remaining, pkt.pts, &pkt.side_data)?;
                    if consumed == 0 {
                        break;
                    }
                    pos += consumed;
                }
                Ok(())
            }
        }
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
        // mlp_decode_flush
        self.params_valid = false;
        for substr in 0..=self.max_decoded_substream {
            self.substream[substr].lossless_check_data = -1;
            self.substream[substr].prev_matrix_encoding = AV_MATRIX_ENCODING_NONE;
        }
    }

    fn codec_id(&self) -> i32 {
        self.par.as_ref().map_or(self.codec_id, |p| p.codec_id)
    }

    fn name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_TRUEHD {
            "truehd"
        } else {
            "mlp"
        }
    }
}

// ---------------------------------------------------------------------------
// scalar DSP (mlpdsp.c)
// ---------------------------------------------------------------------------

/// `MSB_MASK(bits)` = `-(1 << bits)`.
fn msb_mask(bits: u8) -> i32 {
    1i32.wrapping_shl(bits as u32).wrapping_neg()
}

/// `mlp_filter_channel` (mlpdsp.c): FIR + IIR prediction on one channel.
#[allow(clippy::too_many_arguments)]
fn mlp_filter_channel(
    fir: &mut [i32; MAX_BLOCKSIZE + MAX_FIR_ORDER],
    iir: &mut [i32; MAX_BLOCKSIZE + MAX_FIR_ORDER],
    fircoeff: &[i32; MAX_FIR_ORDER],
    iircoeff: &[i32; MAX_FIR_ORDER],
    firorder: usize,
    iirorder: usize,
    filter_shift: u32,
    mask: i32,
    blocksize: usize,
    samples: &mut [[i32; MAX_CHANNELS]],
    channel: usize,
) {
    let mut firpos = MAX_BLOCKSIZE;
    let mut iirpos = MAX_BLOCKSIZE;

    for i in 0..blocksize {
        let residual = samples[i][channel] as i64;
        let mut accum: i64 = 0;

        for order in 0..firorder {
            accum += i64::from(fir[firpos + order]) * i64::from(fircoeff[order]);
        }
        for order in 0..iirorder {
            accum += i64::from(iir[iirpos + order]) * i64::from(iircoeff[order]);
        }

        accum >>= filter_shift;
        let result = ((accum + residual) & i64::from(mask)) as i32;

        firpos -= 1;
        fir[firpos] = result;
        iirpos -= 1;
        iir[iirpos] = (i64::from(result) - accum) as i32;

        samples[i][channel] = result;
    }
}

/// `ff_mlp_rematrix_channel` (mlpdsp.c). `bypass_mat` is the matrix index
/// whose LSB-bypass column is added to the output (C passes
/// `&bypassed_lsbs[0][mat]`).
#[allow(clippy::too_many_arguments)]
fn rematrix_channel(
    samples: &mut [[i32; MAX_CHANNELS]],
    coeffs: &[i32; MAX_CHANNELS],
    bypassed_lsbs: &[[u8; MAX_CHANNELS]],
    noise_buffer: &[i8; MAX_BLOCKSIZE_POW2],
    index: i32,
    dest_ch: usize,
    bypass_mat: usize,
    blockpos: usize,
    maxchan: usize,
    matrix_noise_shift: i32,
    access_unit_size_pow2: usize,
    mask: i32,
) {
    let mut index = index;
    let index2 = 2 * index + 1;

    for i in 0..blockpos {
        let mut accum: i64 = 0;
        for src_ch in 0..=maxchan {
            accum += i64::from(samples[i][src_ch]) * i64::from(coeffs[src_ch]);
        }

        if matrix_noise_shift != 0 {
            index &= access_unit_size_pow2 as i32 - 1;
            accum += i64::from(noise_buffer[index as usize]) * (1i64 << (matrix_noise_shift + 7));
            index += index2;
        }

        let v = ((accum >> 14) & i64::from(mask)) as i32;
        samples[i][dest_ch] = v.wrapping_add(i32::from(bypassed_lsbs[i][bypass_mat]));
    }
}

/// `ff_mlp_pack_output` (mlpdsp.c): interleave and convert to s16/s32.
#[allow(clippy::too_many_arguments)]
fn pack_output(
    mut lossless_check_data: i32,
    blockpos: usize,
    sample_buffer: &[[i32; MAX_CHANNELS]],
    data: &mut Vec<u8>,
    ch_assign: &[u8; MAX_CHANNELS],
    output_shift: &[i8; MAX_CHANNELS],
    max_matrix_channel: usize,
    is32: bool,
) -> i32 {
    for i in 0..blockpos {
        for out_ch in 0..=max_matrix_channel {
            let mat_ch = ch_assign[out_ch] as usize;
            let sample = sample_buffer[i][mat_ch]
                .wrapping_mul(1i32.wrapping_shl(output_shift[mat_ch] as u32));
            lossless_check_data ^=
                (sample & 0x00ff_ffff).wrapping_shl(mat_ch as u32);
            if is32 {
                data.extend_from_slice(&sample.wrapping_mul(256).to_le_bytes());
            } else {
                data.extend_from_slice(&((sample >> 8) as i16).to_le_bytes());
            }
        }
    }
    lossless_check_data
}

/// `calculate_sign_huff` (mlpdec.c). `wrapping_shl` reproduces the x86
/// shift-masking the C code relies on when `lsb_bits` is negative.
fn calculate_sign_huff(cp: &ChannelParams, quant_step_size: u8) -> i32 {
    let lsb_bits = cp.huff_lsbs as i32 - quant_step_size as i32;
    let sign_shift = lsb_bits
        + if cp.codebook != 0 {
            2 - cp.codebook as i32
        } else {
            -1
        };
    let mut sign_huff_offset = cp.huff_offset as i32;

    if cp.codebook > 0 {
        sign_huff_offset =
            sign_huff_offset.wrapping_sub(7i32.wrapping_shl(lsb_bits as u32));
    }
    if sign_shift >= 0 {
        sign_huff_offset =
            sign_huff_offset.wrapping_sub(1i32.wrapping_shl(sign_shift as u32));
    }

    sign_huff_offset
}

/// `read_filter_params` (mlpdec.c) as a free function so the caller keeps
/// ownership of the substream's `ChannelParams`.
fn read_filter_params(
    gb: &mut GetBitContext,
    filter_changed: &mut [i32; NUM_FILTERS],
    cp: &mut ChannelParams,
    filter: usize,
) -> Result<(), i32> {
    let fp = &mut cp.filter_params[filter];
    let max_order = if filter != 0 { MAX_IIR_ORDER } else { MAX_FIR_ORDER };

    if filter_changed[filter] > 1 {
        filter_changed[filter] += 1;
        return Err(AVERROR_INVALIDDATA);
    }
    filter_changed[filter] += 1;

    let order = gb.get_bits(4) as usize;
    if order > max_order {
        return Err(AVERROR_INVALIDDATA);
    }
    fp.order = order as u8;

    if order > 0 {
        fp.shift = gb.get_bits(4) as u8;

        let coeff_bits = gb.get_bits(5) as i32;
        let coeff_shift = gb.get_bits(3) as i32;
        if coeff_bits < 1 || coeff_bits > 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        if coeff_bits + coeff_shift > 16 {
            return Err(AVERROR_INVALIDDATA);
        }

        for i in 0..order {
            cp.coeff[filter][i] = gb.get_sbits(coeff_bits) * (1 << coeff_shift);
        }

        if gb.get_bits1() != 0 {
            if filter == FIR {
                return Err(AVERROR_INVALIDDATA);
            }
            let state_bits = gb.get_bits(4) as i32;
            let state_shift = gb.get_bits(4) as i32;
            for i in 0..order {
                fp.state[i] = if state_bits != 0 {
                    gb.get_sbits(state_bits) * (1 << state_shift)
                } else {
                    0
                };
            }
        }
    }

    Ok(())
}

/// `ff_mlp_restart_checksum` support: `num_bytes` may touch one byte past
/// the checksummed span; C reads it from the substream buffer.
/// `thd_channel_layout_extract_channel` (mlpdec.c).
fn thd_channel_layout_extract_channel(channel_layout: u64, index: i32) -> i32 {
    if channel_layout.count_ones() as i32 <= index {
        return -1; // AV_CHAN_NONE
    }
    let mut index = index;
    for &ch in &THD_CHANNEL_ORDER {
        if channel_layout & (1u64 << ch) != 0 && index == 0 {
            return ch;
        }
        if channel_layout & (1u64 << ch) != 0 {
            index -= 1;
        }
    }
    -1
}

/// `av_channel_layout_index_from_channel` for a native mask layout.
fn channel_layout_index_from_channel(mask: u64, channel: i32) -> i32 {
    if channel < 0 || channel > 63 || mask & (1u64 << channel) == 0 {
        return -22; // AVERROR(EINVAL)
    }
    (mask & ((1u64 << channel) - 1)).count_ones() as i32
}

/// `noise_table[256]` (mlpdec.c).
const NOISE_TABLE: [i8; 256] = [
    30, 51, 22, 54, 3, 7, -4, 38, 14, 55, 46, 81, 22, 58, -3, 2, 52, 31, -7, 51, 15, 44, 74, 30, 85,
    -17, 10, 33, 18, 80, 28, 62, 10, 32, 23, 69, 72, 26, 35, 17, 73, 60, 8, 56, 2, 6, -2, -5, 51, 4,
    11, 50, 66, 76, 21, 44, 33, 47, 1, 26, 64, 48, 57, 40, 38, 16, -10, -28, 92, 22, -18, 29, -10, 5,
    -13, 49, 19, 24, 70, 34, 61, 48, 30, 14, -6, 25, 58, 33, 42, 60, 67, 17, 54, 17, 22, 30, 67, 44,
    -9, 50, -11, 43, 40, 32, 59, 82, 13, 49, -14, 55, 60, 36, 48, 49, 31, 47, 15, 12, 4, 65, 1, 23,
    29, 39, 45, -2, 84, 69, 0, 72, 37, 57, 27, 41, -15, -16, 35, 31, 14, 61, 24, 0, 27, 24, 16, 41,
    55, 34, 53, 9, 56, 12, 25, 29, 53, 5, 20, -20, -8, 20, 13, 28, -3, 78, 38, 16, 11, 62, 46, 29,
    21, 24, 46, 65, 43, -23, 89, 18, 74, 21, 38, -12, 19, 12, -19, 8, 15, 33, 4, 57, 9, -8, 36, 35,
    26, 28, 7, 83, 63, 79, 75, 11, 3, 87, 37, 47, 34, 40, 39, 19, 20, 42, 27, 34, 39, 77, 13, 42,
    59, 64, 45, -1, 32, 37, 45, -5, 53, -6, 7, 36, 50, 23, 6, 32, 9, -21, 18, 71, 27, 52, -25, 31,
    35, 42, -1, 68, 63, 52, 26, 43, 66, 37, 41, 25, 40, 70,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samplerates() {
        assert_eq!(mlp_samplerate(0), 48000);
        assert_eq!(mlp_samplerate(1), 96000);
        assert_eq!(mlp_samplerate(2), 192000);
        assert_eq!(mlp_samplerate(8), 44100);
        assert_eq!(mlp_samplerate(9), 88200);
        assert_eq!(mlp_samplerate(0xA), 176400);
        assert_eq!(mlp_samplerate(0xF), 0);
    }

    #[test]
    fn truehd_layout_roundtrip() {
        // LR + C + LFE + LRs (side pair)
        let chanmap = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3);
        let layout = truehd_layout(chanmap);
        assert_eq!(
            layout,
            chan::FRONT_LEFT
                | chan::FRONT_RIGHT
                | chan::FRONT_CENTER
                | chan::LOW_FREQUENCY
                | chan::SIDE_LEFT
                | chan::SIDE_RIGHT
        );
        assert_eq!(truehd_channels(chanmap), 6);
        assert_eq!(
            truehd_layout((1 << 6) | (1 << 3)),
            chan::BACK_LEFT | chan::BACK_RIGHT | chan::SIDE_LEFT | chan::SIDE_RIGHT
        );
    }

    #[test]
    fn parity_and_xor() {
        assert_eq!(xor_32_to_8(0x1234_5678), 0x12 ^ 0x34 ^ 0x56 ^ 0x78);
        assert_eq!(mlp_calculate_parity(&[0xFF, 0x0F]), 0xF0);
        assert_eq!(mlp_calculate_parity(&[]), 0);
    }

    #[test]
    fn channel_index_from_mask() {
        let mask = chan::FRONT_LEFT | chan::FRONT_RIGHT | chan::FRONT_CENTER;
        assert_eq!(channel_layout_index_from_channel(mask, 0), 0);
        assert_eq!(channel_layout_index_from_channel(mask, 1), 1);
        assert_eq!(channel_layout_index_from_channel(mask, 2), 2);
        assert_eq!(channel_layout_index_from_channel(mask, 3), -22);
        assert_eq!(channel_layout_index_from_channel(mask, -1), -22);
    }

    #[test]
    fn huffman_tables_decode() {
        // Table 0 covers all 18 symbols; write every code and read it back
        // through the same VLC table the decoder uses.
        let vlc = build_huff_vlc();
        let mut bits = Vec::new();
        for (code, len) in MLP_HUFFMAN_TABLES[0] {
            for i in (0..len).rev() {
                bits.push(((code as u32) >> i) & 1);
            }
        }
        let mut bytes = vec![0u8; bits.len().div_ceil(8)];
        for (i, b) in bits.iter().enumerate() {
            bytes[i / 8] |= (*b as u8) << (7 - i % 8);
        }
        let mut gb = GetBitContext::init_get_bits(&bytes);
        for sym in 0..18 {
            assert_eq!(vlc[0].get_vlc2(&mut gb, 1), sym);
        }
    }
}
