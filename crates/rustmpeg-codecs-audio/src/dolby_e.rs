//! Dolby E decoder - literal port of `libavcodec/dolby_e.c` +
//! `libavcodec/dolby_e_parse.c` (release/9.1).
//!
//! Bit-exactness notes:
//! * The inverse MDCTs are the literal `av_tx` path ([`crate::tx`]) with the
//!   upstream `scale = 2.0`, in both the plain and `AV_TX_FULL_IMDCT`
//!   flavours, so references must be decoded with `ffmpeg -cpuflags 0`.
//! * Unsigned 16-bit tables keep C's wraparound (`-1` stored as 65535) and
//!   are promoted to `int` before use, exactly like the C code.
//! * `vector_fmul_add` / `vector_fmul_scalar` are the shared `float_dsp`
//!   ports; `kbdwin` is the shared `ff_kbd_window_init` port.
//!
//! Limits: 20-bit words are read through a byte-rounded bit reader (up to 4
//! extra padding bits at the end); the FATE `dolby_e/16-11` fixture is
//! 16-bit, so the 20/24-bit input conversion and the other program
//! configurations are literal ports without an available FATE oracle.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_memcpy,
    clippy::unreadable_literal,
    clippy::excessive_precision
)]

#[path = "dolby_e_tables.rs"]
mod tables;

use crate::kbdwin::ff_kbd_window_init;
use crate::tx::{FullImdct, Imdct};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DOLBY_E;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::float_dsp::{vector_fmul_add, vector_fmul_scalar};
use rustmpeg_util::{
    AV_SAMPLE_FMT_FLTP, AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket,
};

const FRAME_SAMPLES: usize = 1792;
const MAX_PROG_CONF: usize = 23;
const MAX_CHANNELS: usize = 8;

const MAX_SEGMENTS: usize = 2;
const MAX_GROUPS: usize = 8;
const MAX_EXPONENTS: usize = 304;
const MAX_MANTISSAS: usize = 1024;
const MAX_MSTR_EXP: usize = 2;
const MAX_BIAS_EXP: usize = 50;

const CHANNEL_ORDER_DEFAULT: i32 = 0;

/// `DBEGroup`.
#[derive(Clone, Copy)]
struct DbeGroup {
    nb_exponent: u8,
    nb_bias_exp: [u8; MAX_MSTR_EXP],
    exp_ofs: u16,
    mnt_ofs: u16,
    nb_mantissa: &'static [u8],
    imdct_idx: u8,
    imdct_phs: u8,
    win_len: u16,
    dst_ofs: u16,
    win_ofs: u16,
    src_ofs: u16,
}

const fn grp(
    nb_exponent: u8,
    nb_bias_exp: [u8; MAX_MSTR_EXP],
    exp_ofs: u16,
    mnt_ofs: u16,
    nb_mantissa: &'static [u8],
    imdct_idx: u8,
    imdct_phs: u8,
    win_len: u16,
    dst_ofs: u16,
    win_ofs: u16,
    src_ofs: u16,
) -> DbeGroup {
    DbeGroup {
        nb_exponent,
        nb_bias_exp,
        exp_ofs,
        mnt_ofs,
        nb_mantissa,
        imdct_idx,
        imdct_phs,
        win_len,
        dst_ofs,
        win_ofs,
        src_ofs,
    }
}

const GRP_TAB_0: [DbeGroup; 1] = [grp(
    50,
    [27, 23],
    0,
    0,
    &tables::NB_MANTISSA_50,
    2,
    0,
    1152,
    0,
    1408,
    0,
)];

const GRP_TAB_1: [DbeGroup; 8] = [
    grp(
        38,
        [12, 26],
        0,
        0,
        &tables::NB_MANTISSA_38,
        0,
        0,
        192,
        0,
        256,
        0,
    ),
    grp(
        38,
        [12, 26],
        38,
        128,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        64,
        448,
        0,
    ),
    grp(
        38,
        [12, 26],
        76,
        256,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        192,
        704,
        0,
    ),
    grp(
        38,
        [12, 26],
        114,
        384,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        320,
        0,
        0,
    ),
    grp(
        38,
        [12, 26],
        152,
        512,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        448,
        0,
        0,
    ),
    grp(
        38,
        [12, 26],
        190,
        640,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        576,
        0,
        0,
    ),
    grp(
        38,
        [12, 26],
        228,
        768,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        704,
        0,
        0,
    ),
    grp(
        38,
        [12, 26],
        266,
        896,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        832,
        0,
        0,
    ),
];

const GRP_TAB_2: [DbeGroup; 7] = [
    grp(
        38,
        [12, 26],
        0,
        0,
        &tables::NB_MANTISSA_38,
        0,
        0,
        192,
        0,
        256,
        0,
    ),
    grp(
        38,
        [12, 26],
        38,
        128,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        64,
        448,
        0,
    ),
    grp(
        38,
        [12, 26],
        76,
        256,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        192,
        704,
        0,
    ),
    grp(
        38,
        [12, 26],
        114,
        384,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        320,
        0,
        0,
    ),
    grp(
        38,
        [12, 26],
        152,
        512,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        448,
        0,
        0,
    ),
    grp(
        38,
        [12, 26],
        190,
        640,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        576,
        0,
        0,
    ),
    grp(
        44,
        [19, 25],
        228,
        768,
        &tables::NB_MANTISSA_44,
        1,
        1,
        448,
        704,
        960,
        64,
    ),
];

const GRP_TAB_3: [DbeGroup; 1] = [grp(
    21,
    [21, 0],
    0,
    0,
    &tables::NB_MANTISSA_50,
    2,
    0,
    1152,
    0,
    1408,
    0,
)];

const GRP_TAB_4: [DbeGroup; 1] = [grp(
    50,
    [27, 23],
    0,
    0,
    &tables::NB_MANTISSA_50,
    2,
    2,
    1152,
    0,
    1408,
    896,
)];

const GRP_TAB_5: [DbeGroup; 8] = [
    grp(
        38,
        [12, 26],
        0,
        0,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        64,
        0,
        0,
    ),
    grp(
        38,
        [12, 26],
        38,
        128,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        192,
        0,
        0,
    ),
    grp(
        38,
        [12, 26],
        76,
        256,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        320,
        0,
        0,
    ),
    grp(
        38,
        [12, 26],
        114,
        384,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        448,
        0,
        0,
    ),
    grp(
        38,
        [12, 26],
        152,
        512,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        576,
        0,
        0,
    ),
    grp(
        38,
        [12, 26],
        190,
        640,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        704,
        3008,
        0,
    ),
    grp(
        38,
        [12, 26],
        228,
        768,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        832,
        2752,
        0,
    ),
    grp(
        38,
        [12, 26],
        266,
        896,
        &tables::NB_MANTISSA_38,
        0,
        2,
        192,
        960,
        2560,
        64,
    ),
];

const GRP_TAB_6: [DbeGroup; 7] = [
    grp(
        44,
        [19, 25],
        0,
        0,
        &tables::NB_MANTISSA_44,
        1,
        1,
        448,
        0,
        3264,
        0,
    ),
    grp(
        38,
        [12, 26],
        44,
        256,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        320,
        0,
        0,
    ),
    grp(
        38,
        [12, 26],
        82,
        384,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        448,
        0,
        0,
    ),
    grp(
        38,
        [12, 26],
        120,
        512,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        576,
        0,
        0,
    ),
    grp(
        38,
        [12, 26],
        158,
        640,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        704,
        3008,
        0,
    ),
    grp(
        38,
        [12, 26],
        196,
        768,
        &tables::NB_MANTISSA_38,
        0,
        1,
        256,
        832,
        2752,
        0,
    ),
    grp(
        38,
        [12, 26],
        234,
        896,
        &tables::NB_MANTISSA_38,
        0,
        2,
        192,
        960,
        2560,
        64,
    ),
];

const GRP_TAB_7: [DbeGroup; 1] = [grp(
    21,
    [21, 0],
    0,
    0,
    &tables::NB_MANTISSA_50,
    2,
    2,
    1152,
    0,
    1408,
    896,
)];

/// `frm_ofs_tab[seg_id][gr_code][i]`.
fn frm_group(seg_id: usize, gr_code: usize, i: usize) -> DbeGroup {
    let t: &[DbeGroup] = match (seg_id, gr_code) {
        (0, 0) => &GRP_TAB_0,
        (0, 1) => &GRP_TAB_1,
        (0, 2) => &GRP_TAB_2,
        (0, _) => &GRP_TAB_3,
        (1, 0) => &GRP_TAB_4,
        (1, 1) => &GRP_TAB_5,
        (1, 2) => &GRP_TAB_6,
        _ => &GRP_TAB_7,
    };
    t[i]
}

/// `DolbyEHeaderInfo`.
#[derive(Clone, Default)]
struct DolbyEHeaderInfo {
    prog_conf: usize,
    nb_channels: usize,
    nb_programs: usize,
    fr_code: usize,
    fr_code_orig: usize,
    ch_size: [usize; MAX_CHANNELS],
    mtd_ext_size: usize,
    meter_size: usize,
    rev_id: [i32; MAX_CHANNELS],
    begin_gain: [i32; MAX_CHANNELS],
    end_gain: [i32; MAX_CHANNELS],
    output_channel_order: i32,
    sample_rate: i32,
}

/// `DBEChannel`.
#[derive(Clone)]
struct DbeChannel {
    gr_code: usize,
    bw_code: usize,
    nb_groups: usize,
    nb_mstr_exp: usize,
    groups: [DbeGroup; MAX_GROUPS],
    exp_strategy: [i32; MAX_GROUPS],
    exponents: [i32; MAX_EXPONENTS],
    bap: [i32; MAX_EXPONENTS],
    idx: [i32; MAX_EXPONENTS],
    mantissas: [f32; MAX_MANTISSAS],
}

impl Default for DbeChannel {
    fn default() -> Self {
        Self {
            gr_code: 0,
            bw_code: 0,
            nb_groups: 0,
            nb_mstr_exp: 0,
            groups: [GRP_TAB_0[0]; MAX_GROUPS],
            exp_strategy: [0; MAX_GROUPS],
            exponents: [0; MAX_EXPONENTS],
            bap: [0; MAX_EXPONENTS],
            idx: [0; MAX_EXPONENTS],
            mantissas: [0.0; MAX_MANTISSAS],
        }
    }
}

/// The two `av_tx` MDCT flavours stored in `s->imdct[phs == 1][idx]`.
enum Tx {
    Normal(Imdct),
    Full(FullImdct),
}

impl Tx {
    fn imdct(&mut self, dst: &mut [f32], src: &[f32]) {
        match self {
            Tx::Normal(t) => t.imdct(dst, src),
            Tx::Full(t) => t.imdct(dst, src),
        }
    }
}

/// Dolby E decoder (`ff_dolby_e_decoder`).
pub struct DolbyEDecoder {
    word_bits: i32,
    word_bytes: usize,
    key_present: bool,
    input: Vec<u8>,
    input_pos: usize,
    input_size: usize,
    metadata: DolbyEHeaderInfo,

    channels: [[DbeChannel; MAX_CHANNELS]; MAX_SEGMENTS],
    history: [[f32; 256]; MAX_CHANNELS],
    imdct: [[Tx; 3]; 2],

    mantissa_tab1: [[f32; 4]; 17],
    mantissa_tab2: [[f32; 4]; 17],
    mantissa_tab3: [[f32; 4]; 17],
    exponent_tab: [f32; 50],
    gain_tab: [f32; 1024],
    window: [f32; 3712],

    opened: bool,
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
}

impl DolbyEDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            word_bits: 0,
            word_bytes: 0,
            key_present: false,
            input: Vec::new(),
            input_pos: 0,
            input_size: 0,
            metadata: DolbyEHeaderInfo::default(),
            channels: std::array::from_fn(|_| std::array::from_fn(|_| DbeChannel::default())),
            history: [[0.0; 256]; MAX_CHANNELS],
            imdct: std::array::from_fn(|phs| {
                std::array::from_fn(|idx| {
                    let len = 128usize << (usize::from(tables::IMDCT_BITS_TAB[idx]) - 8);
                    if phs == 1 {
                        Tx::Full(FullImdct::new(len, 2.0))
                    } else {
                        Tx::Normal(Imdct::new(len, 2.0))
                    }
                })
            }),
            mantissa_tab1: [[0.0; 4]; 17],
            mantissa_tab2: [[0.0; 4]; 17],
            mantissa_tab3: [[0.0; 4]; 17],
            exponent_tab: [0.0; 50],
            gain_tab: [0.0; 1024],
            window: [0.0; 3712],
            opened: false,
            queue: std::collections::VecDeque::new(),
            flushed: false,
        }
    }

    /// `init_tables()`.
    fn init_tables(&mut self) {
        for i in 1..17 {
            self.mantissa_tab1[i][0] = 1.0f32 / (1 << i - 1) as f32;
        }

        let mut i = 2usize;
        while i < 16 {
            self.mantissa_tab1[i][1] = 1.0f32 / ((1 << i) - 1) as f32;
            self.mantissa_tab1[i][2] = 0.5f32 / ((1 << i) - 1) as f32;
            self.mantissa_tab1[i][3] = 0.25f32 / ((1 << i) - 1) as f32;
            i += 1;
        }

        self.mantissa_tab1[i][1] = 0.5f32 / (1 << 15) as f32;
        self.mantissa_tab1[i][2] = 0.75f32 / (1 << 15) as f32;
        self.mantissa_tab1[i][3] = 0.875f32 / (1 << 15) as f32;

        for i in 1..17 {
            self.mantissa_tab2[i][1] = self.mantissa_tab1[i][0] * 0.5f32;
            self.mantissa_tab2[i][2] = self.mantissa_tab1[i][0] * 0.75f32;
            self.mantissa_tab2[i][3] = self.mantissa_tab1[i][0] * 0.875f32;
            for j in 1..4 {
                self.mantissa_tab3[i][j] = 1.0f32 / (1 << i) as f32 + 1.0f32 / (1 << j) as f32
                    - 1.0f32 / (1 << i + j) as f32;
            }
        }

        self.mantissa_tab3[1][3] = 0.6875f32;

        for i in 0..25 {
            self.exponent_tab[i * 2] = 1.0f32 / (1 << i) as f32;
            self.exponent_tab[i * 2 + 1] =
                (std::f64::consts::FRAC_1_SQRT_2 / f64::from(1i32 << i)) as f32;
        }

        for i in 1..1024 {
            self.gain_tab[i] = ((i as f32 - 960.0f32) / 64.0f32).exp2();
        }

        // short 1
        ff_kbd_window_init(&mut self.window[0..], 3.0, 128);
        for i in 0..128 {
            self.window[128 + i] = self.window[127 - i];
        }

        // start
        for i in 0..192 {
            self.window[256 + i] = tables::START_WINDOW[i];
        }

        // short 2
        for i in 0..192 {
            self.window[448 + i] = tables::SHORT_WINDOW2[i];
        }
        for i in 0..64 {
            self.window[640 + i] = self.window[63 - i];
        }

        // short 3
        for i in 0..64 {
            self.window[704 + i] = tables::SHORT_WINDOW3[i];
        }
        for i in 0..192 {
            self.window[768 + i] = self.window[64 + i];
        }

        // bridge
        for i in 0..128 {
            self.window[960 + i] = self.window[i];
        }
        for i in 0..64 {
            self.window[1088 + i] = 1.0f32;
        }

        // long
        {
            let mut kb = [0f32; 256];
            ff_kbd_window_init(&mut kb, 3.0, 256);
            self.window[1408..1408 + 256].copy_from_slice(&kb);
        }
        for i in 0..640 {
            self.window[1664 + i] = 1.0f32;
        }
        for i in 0..256 {
            let v = self.window[1663 - i];
            self.window[2304 + i] = v;
            self.window[1152 + i] = v;
        }

        // reverse start
        for i in 0..192 {
            self.window[2560 + i] = self.window[447 - i];
        }

        // reverse short 2
        for i in 0..256 {
            self.window[2752 + i] = self.window[703 - i];
        }

        // reverse short 3
        for i in 0..256 {
            self.window[3008 + i] = self.window[959 - i];
        }

        // reverse bridge
        for i in 0..448 {
            self.window[3264 + i] = self.window[1407 - i];
        }
    }

    /* ------------------------------- input ------------------------------- */

    /// `skip_input()`.
    fn skip_input(&mut self, nb_words: usize) -> Result<(), i32> {
        if nb_words > self.input_size {
            return Err(AVERROR_INVALIDDATA);
        }
        self.input_pos += nb_words * self.word_bytes;
        self.input_size -= nb_words;
        Ok(())
    }

    /// `parse_key()`.
    fn parse_key(&mut self) -> Result<i32, i32> {
        if self.key_present {
            let key = [
                *self.input.get(self.input_pos).unwrap_or(&0),
                *self.input.get(self.input_pos + 1).unwrap_or(&0),
                *self.input.get(self.input_pos + 2).unwrap_or(&0),
            ];
            self.skip_input(1)?;
            let v = i32::from(key[0]) << 16 | i32::from(key[1]) << 8 | i32::from(key[2]);
            return Ok(v >> (24 - self.word_bits));
        }
        Ok(0)
    }

    /// `ff_dolby_e_convert_input()`: returns the converted word buffer
    /// without advancing the input pointer (callers `skip_input`).
    fn convert_input(&self, nb_words: usize, key: i32) -> Result<Vec<u8>, i32> {
        if nb_words > self.input_size {
            return Err(AVERROR_INVALIDDATA);
        }
        let src = &self.input[self.input_pos.min(self.input.len())..];
        let nbytes = nb_words * self.word_bytes;
        let mut dst = vec![0u8; nbytes.max(1)];
        match self.word_bits {
            16 => {
                for i in 0..nb_words {
                    let s = ((src.get(2 * i).copied().unwrap_or(0) as u16) << 8)
                        | src.get(2 * i + 1).copied().unwrap_or(0) as u16;
                    let v = s ^ (key as u16);
                    dst[2 * i] = (v >> 8) as u8;
                    dst[2 * i + 1] = v as u8;
                }
            }
            20 => {
                // put_bits(&pb, 20, AV_RB24(src) >> 4 ^ key)
                let mut bitpos = 0usize;
                for i in 0..nb_words {
                    let s = (u32::from(src.get(3 * i).copied().unwrap_or(0)) << 16)
                        | (u32::from(src.get(3 * i + 1).copied().unwrap_or(0)) << 8)
                        | u32::from(src.get(3 * i + 2).copied().unwrap_or(0));
                    let v = (s >> 4) ^ (key as u32);
                    for k in (0..20).rev() {
                        let bit = (v >> k) & 1;
                        if bit != 0 {
                            dst[bitpos >> 3] |= 0x80 >> (bitpos & 7);
                        }
                        bitpos += 1;
                    }
                }
            }
            24 => {
                for i in 0..nb_words {
                    let s = (i32::from(src.get(3 * i).copied().unwrap_or(0)) << 16)
                        | (i32::from(src.get(3 * i + 1).copied().unwrap_or(0)) << 8)
                        | i32::from(src.get(3 * i + 2).copied().unwrap_or(0));
                    let v = s ^ key;
                    dst[3 * i] = (v >> 16) as u8;
                    dst[3 * i + 1] = (v >> 8) as u8;
                    dst[3 * i + 2] = v as u8;
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        Ok(dst)
    }

    /* ------------------------------ header ------------------------------- */

    /// `ff_dolby_e_parse_header()`.
    fn parse_header(&mut self, buf: &[u8]) -> Result<(), i32> {
        if buf.len() < 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        let hdr = (i32::from(buf[0]) << 16) | (i32::from(buf[1]) << 8) | i32::from(buf[2]);
        if hdr & 0xfffffe == 0x7888e {
            self.word_bits = 24;
        } else if hdr & 0xffffe0 == 0x788e0 {
            self.word_bits = 20;
        } else if hdr & 0xfffe00 == 0x78e00 {
            self.word_bits = 16;
        } else {
            return Err(AVERROR_INVALIDDATA);
        }

        self.word_bytes = ((self.word_bits + 7) >> 3) as usize;
        self.input = buf.to_vec();
        self.input_pos = self.word_bytes;
        self.input_size = buf.len() / self.word_bytes - 1;
        self.key_present = (hdr >> (24 - self.word_bits)) & 1 != 0;

        let key = self.parse_key()?;

        let mtd_size;
        {
            let b = self.convert_input(1, key)?;
            let mut gb = GetBitContext::init_get_bits(&b);
            gb.skip_bits(4);
            mtd_size = gb.get_bits(10) as usize;
        }
        if mtd_size == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let b = self.convert_input(mtd_size, key)?;
        {
            let nbits = mtd_size * self.word_bits as usize;
            let mut gb = GetBitContext::init_get_bits(&b[..nbits.div_ceil(8)]);
            gb.skip_bits(14);
            self.metadata.prog_conf = gb.get_bits(6) as usize;
            if self.metadata.prog_conf > MAX_PROG_CONF {
                return Err(AVERROR_INVALIDDATA);
            }

            self.metadata.nb_channels = tables::NB_CHANNELS_TAB[self.metadata.prog_conf] as usize;
            self.metadata.nb_programs = tables::NB_PROGRAMS_TAB[self.metadata.prog_conf] as usize;

            self.metadata.fr_code = gb.get_bits(4) as usize;
            self.metadata.fr_code_orig = gb.get_bits(4) as usize;
            self.metadata.sample_rate = tables::SAMPLE_RATE_TAB[self.metadata.fr_code] as i32;
            if self.metadata.sample_rate == 0
                || tables::SAMPLE_RATE_TAB[self.metadata.fr_code_orig] == 0
            {
                return Err(AVERROR_INVALIDDATA);
            }

            gb.skip_bits_long(88);
            for i in 0..self.metadata.nb_channels {
                self.metadata.ch_size[i] = gb.get_bits(10) as usize;
            }
            self.metadata.mtd_ext_size = gb.get_bits(8) as usize;
            self.metadata.meter_size = gb.get_bits(8) as usize;

            gb.skip_bits_long(10 * self.metadata.nb_programs as i32);
            for i in 0..self.metadata.nb_channels {
                self.metadata.rev_id[i] = gb.get_bits(4) as i32;
                gb.skip_bits1();
                self.metadata.begin_gain[i] = gb.get_bits(10) as i32;
                self.metadata.end_gain[i] = gb.get_bits(10) as i32;
            }

            if gb.bits_left() < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        self.skip_input(mtd_size + 1)
    }

    /* ------------------------------ decoding ----------------------------- */

    /// `unbias_exponents()`.
    fn unbias_exponents(&self, gb: &mut GetBitContext, c: &mut DbeChannel, g: &DbeGroup) {
        let mut mstr_exp = [0i32; MAX_MSTR_EXP];
        let mut bias_exp = [0i32; MAX_BIAS_EXP];

        for i in 0..c.nb_mstr_exp {
            mstr_exp[i] = gb.get_bits(2) as i32 * 6;
        }

        for i in 0..g.nb_exponent as usize {
            bias_exp[i] = gb.get_bits(5) as i32;
        }

        let mut k = 0usize;
        for i in 0..c.nb_mstr_exp {
            for _j in 0..g.nb_bias_exp[i] as usize {
                c.exponents[g.exp_ofs as usize + k] = mstr_exp[i] + bias_exp[k];
                k += 1;
            }
        }
    }

    /// `parse_exponents()`.
    fn parse_exponents(&self, gb: &mut GetBitContext, c: &mut DbeChannel) -> Result<(), i32> {
        for i in 0..c.nb_groups {
            let p = if i > 0 { Some(c.groups[i - 1]) } else { None };
            let g = c.groups[i];
            let strat = if i == 0 {
                true
            } else {
                let p = p.unwrap();
                g.nb_exponent != p.nb_exponent || gb.get_bits1() != 0
            };
            c.exp_strategy[i] = i32::from(strat);
            if strat {
                self.unbias_exponents(gb, c, &g);
            } else {
                let p = p.unwrap();
                let src = c.exponents
                    [p.exp_ofs as usize..p.exp_ofs as usize + g.nb_exponent as usize]
                    .to_vec();
                c.exponents[g.exp_ofs as usize..g.exp_ofs as usize + g.nb_exponent as usize]
                    .copy_from_slice(&src);
            }
        }
        Ok(())
    }

    /// `log_add()`.
    fn log_add(a: i32, b: i32) -> i32 {
        let c = ((a - b).abs()) >> 1;
        a.max(b) + i32::from(tables::LOG_ADD_TAB[c.min(211) as usize])
    }

    /// `calc_lowcomp()`.
    fn calc_lowcomp(msk_val: &mut [i32; MAX_BIAS_EXP]) {
        let mut lwc_val = [0i32; 17];
        for i in 0..11usize {
            let mut max_j = 0usize;
            let mut max_v = i32::MIN;
            let mut thr = 0i32;

            let j0 = i.saturating_sub(3);
            let mut k = 0usize;
            for j in j0..=i + 3 {
                let v = msk_val[j] + i32::from(tables::LWC_GAIN_TAB[i * 7 + k]);
                if v > max_v {
                    max_j = j;
                    max_v = v;
                }
                thr = Self::log_add(thr, v);
                k += 1;
            }

            if msk_val[i] < thr {
                let mut k = 3usize.saturating_sub(max_j);
                for j in max_j.saturating_sub(3)..=max_j + 3 {
                    lwc_val[j] += i32::from(tables::LWC_ADJ_TAB[k]);
                    k += 1;
                }
            }
        }

        for i in 0..16 {
            let v = lwc_val[i].max(-512);
            msk_val[i] = (msk_val[i] + v).max(0);
        }
    }

    /// `bit_allocate()`.
    fn bit_allocate(
        nb_exponent: usize,
        nb_code: usize,
        fr_code: usize,
        exp: &[i32],
        bap: &mut [i32],
        fg_spc: usize,
        fg_ofs: usize,
        msk_mod: usize,
        snr_ofs: i32,
    ) {
        let mut msk_val = [0i32; MAX_BIAS_EXP];
        let mut psd_val = [0i32; MAX_BIAS_EXP];
        let mut fast_leak = 0i32;
        let mut slow_leak = 0i32;

        let dc_code = tables::DC_CODE_TAB[fr_code - 1] as usize;
        let ht_code = tables::HT_CODE_TAB[fr_code - 1] as usize;
        let fast_gain = i32::from(tables::FAST_GAIN_TAB[fg_ofs]);
        let slow_decay = i32::from(tables::SLOW_DECAY_TAB[dc_code * 2 + msk_mod]);
        let misc_decay = i32::from(tables::MISC_DECAY_TAB[nb_code * 4 + dc_code * 2 + msk_mod]);
        let slow_gain = &tables::SLOW_GAIN_TAB[nb_code * 100 + msk_mod * 50..];
        let fast_decay = &tables::FAST_DECAY_TAB[nb_code * 200 + dc_code * 100 + msk_mod * 50..];
        let fast_gain_adj = &tables::FAST_GAIN_ADJ_TAB[nb_code * 124 + dc_code * 62..];
        let hearing_thresh = &tables::HEARING_THRESH_TAB[nb_code * 150 + ht_code * 50..];

        for i in 0..nb_exponent {
            psd_val[i] = (48 - exp[i]) * 64;
        }

        let fast_gain_adj = &fast_gain_adj[tables::BAND_OFS_TAB[nb_code * 4 + fg_spc] as usize..];
        for i in 0..nb_exponent {
            fast_leak = Self::log_add(
                fast_leak - i32::from(fast_decay[i]),
                psd_val[i] - fast_gain + i32::from(fast_gain_adj[i]),
            );
            slow_leak = Self::log_add(slow_leak - slow_decay, psd_val[i] - i32::from(slow_gain[i]));
            msk_val[i] = fast_leak.max(slow_leak);
        }

        fast_leak = 0;
        let mut i = nb_exponent as i32 - 1;
        while i > tables::BAND_LOW_TAB[nb_code] as i32 {
            fast_leak = Self::log_add(fast_leak - misc_decay, psd_val[i as usize] - fast_gain);
            msk_val[i as usize] = msk_val[i as usize].max(fast_leak);
            i -= 1;
        }

        for i in 0..nb_exponent {
            msk_val[i] = msk_val[i].max(i32::from(hearing_thresh[i]));
        }

        if nb_code == 0 {
            Self::calc_lowcomp(&mut msk_val);
        }

        for i in 0..nb_exponent {
            let v = (16 * (snr_ofs - 64) + psd_val[i] - msk_val[i]) >> 5;
            bap[i] = i32::from(tables::BAP_TAB[av_clip_uintp2(v, 6) as usize]);
        }
    }

    /// `parse_bit_alloc()`.
    fn parse_bit_alloc(&self, gb: &mut GetBitContext, c: &mut DbeChannel) -> Result<(), i32> {
        let mut bap_strategy = [0i32; MAX_GROUPS];
        let mut fg_spc = [0usize; MAX_GROUPS];
        let mut fg_ofs = [0usize; MAX_GROUPS];
        let mut msk_mod = [0usize; MAX_GROUPS];

        for i in 0..c.nb_groups {
            bap_strategy[i] = if i == 0 { 1 } else { gb.get_bits1() as i32 };
            if bap_strategy[i] != 0 {
                fg_spc[i] = gb.get_bits(2) as usize;
                fg_ofs[i] = gb.get_bits(3) as usize;
                msk_mod[i] = gb.get_bits1() as usize;
            } else {
                fg_spc[i] = fg_spc[i - 1];
                fg_ofs[i] = fg_ofs[i - 1];
                msk_mod[i] = msk_mod[i - 1];
            }
        }

        if gb.get_bits1() != 0 {
            // Delta bit allocation is unsupported upstream.
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }

        let snr_ofs = gb.get_bits(8) as i32;
        if snr_ofs == 0 {
            c.bap = [0; MAX_EXPONENTS];
            return Ok(());
        }

        for i in 0..c.nb_groups {
            let g = c.groups[i];
            if c.exp_strategy[i] != 0 || bap_strategy[i] != 0 {
                let exp = c.exponents
                    [g.exp_ofs as usize..g.exp_ofs as usize + g.nb_exponent as usize]
                    .to_vec();
                let mut bap =
                    c.bap[g.exp_ofs as usize..g.exp_ofs as usize + g.nb_exponent as usize].to_vec();
                Self::bit_allocate(
                    g.nb_exponent as usize,
                    g.imdct_idx as usize,
                    self.metadata.fr_code,
                    &exp,
                    &mut bap,
                    fg_spc[i],
                    fg_ofs[i],
                    msk_mod[i],
                    snr_ofs,
                );
                c.bap[g.exp_ofs as usize..g.exp_ofs as usize + g.nb_exponent as usize]
                    .copy_from_slice(&bap);
            } else {
                let p = c.groups[i - 1];
                let src =
                    c.bap[p.exp_ofs as usize..p.exp_ofs as usize + g.nb_exponent as usize].to_vec();
                c.bap[g.exp_ofs as usize..g.exp_ofs as usize + g.nb_exponent as usize]
                    .copy_from_slice(&src);
            }
        }
        Ok(())
    }

    /// `parse_indices()`.
    fn parse_indices(&self, gb: &mut GetBitContext, c: &mut DbeChannel) -> Result<(), i32> {
        for i in 0..c.nb_groups {
            let g = c.groups[i];
            if gb.get_bits1() != 0 {
                let start = gb.get_bits(6) as usize;
                if start > g.nb_exponent as usize {
                    return Err(AVERROR_INVALIDDATA);
                }
                for j in 0..start {
                    c.idx[g.exp_ofs as usize + j] = 0;
                }
                for j in start..g.nb_exponent as usize {
                    c.idx[g.exp_ofs as usize + j] = gb.get_bits(2) as i32;
                }
            } else if i > 0 && g.nb_exponent == c.groups[i - 1].nb_exponent {
                let p = c.groups[i - 1];
                let src =
                    c.idx[p.exp_ofs as usize..p.exp_ofs as usize + g.nb_exponent as usize].to_vec();
                c.idx[g.exp_ofs as usize..g.exp_ofs as usize + g.nb_exponent as usize]
                    .copy_from_slice(&src);
            } else {
                for j in 0..g.nb_exponent as usize {
                    c.idx[g.exp_ofs as usize + j] = 0;
                }
            }
        }
        Ok(())
    }

    /// `parse_mantissas()`.
    fn parse_mantissas(&self, gb: &mut GetBitContext, c: &mut DbeChannel) {
        for i in 0..c.nb_groups {
            let g = c.groups[i];
            let mut mnt_ofs = g.mnt_ofs as usize;

            let mut j = 0usize;
            while j < g.nb_exponent as usize {
                let bap = c.bap[g.exp_ofs as usize + j] as usize;
                let idx = c.idx[g.exp_ofs as usize + j] as usize;
                let size1 = tables::MANTISSA_SIZE1[bap * 4 + idx] as usize;
                let count = g.nb_mantissa[j] as usize;
                let exp = self.exponent_tab[c.exponents[g.exp_ofs as usize + j] as usize];
                let scale = self.mantissa_tab1[size1][idx] * exp;

                if size1 == 0 {
                    for k in 0..count {
                        mset(&mut c.mantissas, mnt_ofs + k, 0.0);
                    }
                } else if idx != 0 {
                    let mut values = [0i32; 100];
                    let escape = -(1i32 << (size1 as i32 - 1));

                    for k in 0..count {
                        values[k] = gb.get_sbits(size1 as i32);
                    }

                    for k in 0..count {
                        if values[k] != escape {
                            mset(&mut c.mantissas, mnt_ofs + k, values[k] as f32 * scale);
                        } else {
                            let size2 = tables::MANTISSA_SIZE2[bap * 4 + idx] as usize;
                            let value = gb.get_sbits(size2 as i32);
                            let a = self.mantissa_tab2[size2][idx];
                            let b = self.mantissa_tab3[size2][idx];
                            if value < 0 {
                                mset(
                                    &mut c.mantissas,
                                    mnt_ofs + k,
                                    ((value + 1) as f32 * a - b) * exp,
                                );
                            } else {
                                mset(&mut c.mantissas, mnt_ofs + k, (value as f32 * a + b) * exp);
                            }
                        }
                    }
                } else {
                    if i == c.nb_groups - 1
                        && (count * size1) as i32 > gb.bits_left()
                        && gb.bits_left() >= 0
                        && mnt_ofs >= 800
                    {
                        // Truncated mantissas: highest frequencies not
                        // recoverable (same warning as upstream).
                        break;
                    }
                    for k in 0..count {
                        mset(
                            &mut c.mantissas,
                            mnt_ofs + k,
                            gb.get_sbits(size1 as i32) as f32 * scale,
                        );
                    }
                }

                mnt_ofs += count;
                j += 1;
            }

            while j < g.nb_exponent as usize + c.bw_code {
                let count = g.nb_mantissa[j] as usize;
                for k in 0..count {
                    mset(&mut c.mantissas, mnt_ofs + k, 0.0);
                }
                mnt_ofs += count;
                j += 1;
            }
        }
    }

    /// `parse_channel()`.
    fn parse_channel(
        &self,
        gb: &mut GetBitContext,
        c: &mut DbeChannel,
        seg_id: usize,
        ch: usize,
    ) -> Result<(), i32> {
        if self.metadata.rev_id[ch] > 1 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }

        if ch == tables::LFE_CHANNEL_TAB[self.metadata.prog_conf] as usize {
            c.gr_code = 3;
            c.bw_code = 29;
        } else {
            c.gr_code = gb.get_bits(2) as usize;
            c.bw_code = gb.get_bits(3) as usize;
            if c.gr_code == 3 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        c.nb_groups = tables::NB_GROUPS_TAB[c.gr_code] as usize;
        c.nb_mstr_exp = tables::NB_MSTR_EXP_TAB[c.gr_code] as usize;

        for i in 0..c.nb_groups {
            let mut g = frm_group(seg_id, c.gr_code, i);
            if c.nb_mstr_exp == 2 {
                g.nb_exponent = g.nb_exponent.wrapping_sub(c.bw_code as u8);
                g.nb_bias_exp[1] = g.nb_bias_exp[1].wrapping_sub(c.bw_code as u8);
            }
            c.groups[i] = g;
        }

        self.parse_exponents(gb, c)?;
        self.parse_bit_alloc(gb, c)?;
        self.parse_indices(gb, c)?;
        self.parse_mantissas(gb, c);

        if gb.bits_left() < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    /// `parse_audio()`.
    fn parse_audio(&mut self, start: usize, end: usize, seg_id: usize) -> Result<(), i32> {
        let key = self.parse_key()?;

        for ch in start..end {
            if self.metadata.ch_size[ch] == 0 {
                self.channels[seg_id][ch].nb_groups = 0;
                continue;
            }
            let n = self.metadata.ch_size[ch];
            let buf = self.convert_input(n, key)?;
            let mut c = std::mem::take(&mut self.channels[seg_id][ch]);
            let ret = {
                let nbits = n * self.word_bits as usize;
                let mut gb = GetBitContext::init_get_bits(&buf[..nbits.div_ceil(8)]);
                self.parse_channel(&mut gb, &mut c, seg_id, ch)
            };
            self.channels[seg_id][ch] = c;
            if ret.is_err() {
                self.channels[seg_id][ch].nb_groups = 0;
            }
            self.skip_input(n)?;
        }

        self.skip_input(1)
    }

    /// `imdct_calc()`.
    fn imdct_calc(&mut self, g: &DbeGroup, result: &mut [f32], values: &[f32]) {
        let phs = g.imdct_phs as usize;
        let idx = g.imdct_idx as usize;
        let n = 1usize << tables::IMDCT_BITS_TAB[idx];
        let n2 = n >> 1;

        match phs {
            0 => {
                self.imdct[0][idx].imdct(result, values);
                for i in 0..n2 {
                    result[n2 + i] = result[n2 - i - 1];
                }
            }
            1 => {
                self.imdct[1][idx].imdct(result, values);
            }
            2 => {
                self.imdct[0][idx].imdct(&mut result[n2..], values);
                for i in 0..n2 {
                    result[i] = -result[n - i - 1];
                }
            }
            _ => {}
        }
    }

    /// `transform()`.
    fn transform(&mut self, c: &DbeChannel, history: &mut [f32; 256], output: &mut [f32]) {
        let mut buffer = [0f32; 2048];
        // C declares result as 1152 floats; index 2 buffers by n there is a
        // latent overflow upstream for imdct_idx 2 / phs 0, so keep room here.
        let mut result = [0f32; 2048];

        for i in 0..c.nb_groups {
            let g = c.groups[i];
            let src_ofs = g.src_ofs as usize;
            let dst_ofs = g.dst_ofs as usize;
            let win_ofs = g.win_ofs as usize;
            let win_len = g.win_len as usize;
            let mnt_ofs = g.mnt_ofs as usize;

            let mut values = [0f32; MAX_MANTISSAS];
            let avail = MAX_MANTISSAS.min(c.mantissas.len() - mnt_ofs);
            values[..avail].copy_from_slice(&c.mantissas[mnt_ofs..mnt_ofs + avail]);
            self.imdct_calc(&g, &mut buffer, &values);

            let src_v = buffer[src_ofs..src_ofs + win_len].to_vec();
            let win_v = self.window[win_ofs..win_ofs + win_len].to_vec();
            let dst_old = result[dst_ofs..dst_ofs + win_len].to_vec();
            vector_fmul_add(&mut result[dst_ofs..], &src_v, &win_v, &dst_old, win_len);
        }

        for i in 0..256 {
            output[i] = history[i] + result[i];
        }
        output[256..896].copy_from_slice(&result[256..896]);
        history.copy_from_slice(&result[896..1152]);
    }

    /// `apply_gain()`.
    fn apply_gain(&self, begin: i32, end: i32, output: &mut [f32]) {
        if begin == 960 && end == 960 {
            return;
        }

        if begin == end {
            vector_fmul_scalar(
                output,
                &output.to_vec(),
                self.gain_tab[end as usize],
                FRAME_SAMPLES,
            );
        } else {
            let a = self.gain_tab[begin as usize] * (1.0f32 / (FRAME_SAMPLES - 1) as f32);
            let b = self.gain_tab[end as usize] * (1.0f32 / (FRAME_SAMPLES - 1) as f32);
            for i in 0..FRAME_SAMPLES {
                output[i] *= a * (FRAME_SAMPLES - i - 1) as f32 + b * i as f32;
            }
        }
    }

    /// `filter_frame()`.
    fn filter_frame(&mut self) -> AVFrame {
        let metadata = self.metadata.clone();
        let reorder: &[u8] = if metadata.nb_channels == 4 {
            &tables::CH_REORDER_4
        } else if metadata.nb_channels == 6 {
            &tables::CH_REORDER_6
        } else if metadata.nb_programs == 1
            && metadata.output_channel_order == CHANNEL_ORDER_DEFAULT
        {
            &tables::CH_REORDER_8
        } else {
            &tables::CH_REORDER_N
        };

        let nb_channels = metadata.nb_channels;
        let mut planes: Vec<Vec<f32>> = vec![vec![0.0; FRAME_SAMPLES]; nb_channels];

        for ch in 0..nb_channels {
            let mut output = vec![0f32; FRAME_SAMPLES];
            let c0 = std::mem::take(&mut self.channels[0][ch]);
            let mut hist = self.history[ch];
            self.transform(&c0, &mut hist, &mut output);
            self.channels[0][ch] = c0;
            {
                let (_head, tail) = output.split_at_mut(FRAME_SAMPLES / 2);
                let c1 = std::mem::take(&mut self.channels[1][ch]);
                self.transform(&c1, &mut hist, tail);
                self.channels[1][ch] = c1;
            }
            self.history[ch] = hist;
            self.apply_gain(metadata.begin_gain[ch], metadata.end_gain[ch], &mut output);
            planes[reorder[ch] as usize] = output;
        }

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.sample_rate = metadata.sample_rate;
        frame.nb_samples = FRAME_SAMPLES as i32;
        frame.channels = nb_channels as i32;
        frame.time_base = rustmpeg_util::AVRational::new(1, metadata.sample_rate.max(1));
        frame.channel_layout = match nb_channels {
            4 => 0x33,
            6 => 0x3F,
            8 => 0xFF,
            _ => 0,
        };
        for (i, plane) in planes.iter().enumerate() {
            let bytes: Vec<u8> = plane.iter().flat_map(|x| x.to_le_bytes()).collect();
            frame.linesize[i] = bytes.len() as i32;
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
        }
        frame
    }

    /// `dolby_e_decode_frame()`.
    fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        self.parse_header(data)?;

        let nb_channels = self.metadata.nb_channels;
        let half = nb_channels / 2;

        self.parse_audio(0, half, 0)?;
        self.parse_audio(half, nb_channels, 0)?;

        if self.metadata.mtd_ext_size != 0 {
            self.skip_input((self.key_present as usize) + self.metadata.mtd_ext_size + 1)?;
        }

        self.parse_audio(0, half, 1)?;
        self.parse_audio(half, nb_channels, 1)?;

        if self.metadata.meter_size != 0 {
            self.skip_input((self.key_present as usize) + self.metadata.meter_size + 1)?;
        }

        Ok(self.filter_frame())
    }

    fn flush_state(&mut self) {
        for h in self.history.iter_mut() {
            *h = [0.0; 256];
        }
    }
}

/// Bounds-checked store used where upstream indexes a fixed array from
/// bitstream-derived offsets (the C code would go out of bounds on corrupt
/// input; this port drops the excess write instead of panicking).
fn mset(m: &mut [f32; MAX_MANTISSAS], i: usize, v: f32) {
    if let Some(s) = m.get_mut(i) {
        *s = v;
    }
}

/// `av_clip_uintp2_c`.
#[inline]
fn av_clip_uintp2(a: i32, p: i32) -> u32 {
    if a & !((1i32 << p) - 1) != 0 {
        ((!a) >> 31) as u32 & ((1u32 << p) - 1)
    } else {
        a as u32
    }
}

impl Default for DolbyEDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for DolbyEDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        self.init_tables();
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let frame = self.decode_frame(pkt.data())?;
                self.queue.push_back(frame);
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
        self.flush_state();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DOLBY_E
    }

    fn name(&self) -> &'static str {
        "dolby_e"
    }
}
