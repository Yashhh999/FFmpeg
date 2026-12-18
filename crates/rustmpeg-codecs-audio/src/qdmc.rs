//! QDesign Music Codec 1 decoder - literal port of `libavcodec/qdmc.c`.
//!
//! QDMC is a subband codec: each 556-byte packet carries noise-band gains and
//! a list of tonal "waves" that are painted into a complex spectrum, warped
//! by an inverse FFT, overlap-added and emitted as packed `s16`.
//!
//! The VLC tables are little-endian (bitstream bits are consumed LSB-first),
//! so this module carries its own small LE bit reader and a canonical
//! prefix-code decoder that reproduces `ff_vlc_init_from_lengths` with
//! `VLC_INIT_LE`. The inverse FFT reuses the exact split-radix port already
//! present in [`crate::qdm2`].

use crate::aacenc_mdct::Cf;
use crate::qdm2::fft_permuted;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_QDMC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AVBuffer, AVChannelLayout, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame,
    AVPacket,
};
use std::collections::VecDeque;
use std::sync::OnceLock;

/// `code_prefix[]`.
const CODE_PREFIX: [u32; 65] = [
    0x0, 0x1, 0x2, 0x3, 0x4, 0x6, 0x8, 0xA, 0xC, 0x10, 0x14, 0x18, 0x1C, 0x24, 0x2C, 0x34, 0x3C,
    0x4C, 0x5C, 0x6C, 0x7C, 0x9C, 0xBC, 0xDC, 0xFC, 0x13C, 0x17C, 0x1BC, 0x1FC, 0x27C, 0x2FC,
    0x37C, 0x3FC, 0x4FC, 0x5FC, 0x6FC, 0x7FC, 0x9FC, 0xBFC, 0xDFC, 0xFFC, 0x13FC, 0x17FC, 0x1BFC,
    0x1FFC, 0x27FC, 0x2FFC, 0x37FC, 0x3FFC, 0x4FFC, 0x5FFC, 0x6FFC, 0x7FFC, 0x9FFC, 0xBFFC, 0xDFFC,
    0xFFFC, 0x13FFC, 0x17FFC, 0x1BFFC, 0x1FFFC, 0x27FFC, 0x2FFFC, 0x37FFC, 0x3FFFC,
];

/// `amplitude_tab[]`.
const AMPLITUDE_TAB: [f32; 64] = [
    1.18750000, 1.68359380, 2.37500000, 3.36718750, 4.75000000, 6.73437500, 9.50000000, 13.4687500,
    19.0000000, 26.9375000, 38.0000000, 53.8750000, 76.0000000, 107.750000, 152.000000, 215.500000,
    304.000000, 431.000000, 608.000000, 862.000000, 1216.00000, 1724.00000, 2432.00000, 3448.00000,
    4864.00000, 6896.00000, 9728.00000, 13792.0000, 19456.0000, 27584.0000, 38912.0000, 55168.0000,
    77824.0000, 110336.000, 155648.000, 220672.000, 311296.000, 441344.000, 622592.000, 882688.000,
    1245184.00, 1765376.00, 2490368.00, 3530752.00, 4980736.00, 7061504.00, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// `qdmc_nodes[]`.
const QDMC_NODES: [u16; 112] = [
    0, 1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 56, 64, 80, 96, 120, 144, 176, 208, 240, 256, 0, 2, 4, 8,
    16, 24, 32, 48, 56, 64, 80, 104, 128, 160, 208, 256, 0, 0, 0, 0, 0, 0, 2, 4, 8, 16, 32, 48, 64,
    80, 112, 160, 208, 256, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 8, 16, 32, 48, 64, 96, 144, 208, 256, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 16, 32, 64, 256, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0,
];

/// `noise_bands_size[]`.
const NOISE_BANDS_SIZE: [u8; 7] = [19, 14, 11, 9, 4, 2, 0];

/// `noise_bands_selector[]`.
const NOISE_BANDS_SELECTOR: [u8; 7] = [4, 3, 2, 1, 0, 0, 0];

/// `qdmc_hufftab[][2]` as `(symbol, length)`.
const QDMC_HUFFTAB: [(u8, u8); 132] = [
    (1, 2),
    (10, 7),
    (26, 9),
    (22, 9),
    (24, 9),
    (14, 9),
    (8, 6),
    (6, 5),
    (7, 5),
    (9, 7),
    (30, 9),
    (32, 10),
    (13, 10),
    (20, 9),
    (28, 9),
    (12, 7),
    (15, 11),
    (36, 12),
    (0, 12),
    (34, 10),
    (18, 9),
    (11, 9),
    (16, 9),
    (5, 3),
    (2, 3),
    (4, 3),
    (3, 2),
    (1, 1),
    (2, 2),
    (3, 4),
    (8, 9),
    (9, 10),
    (0, 10),
    (13, 8),
    (7, 7),
    (6, 6),
    (17, 5),
    (4, 4),
    (5, 4),
    (18, 3),
    (16, 3),
    (22, 7),
    (8, 10),
    (4, 10),
    (3, 9),
    (2, 8),
    (23, 8),
    (10, 8),
    (11, 7),
    (21, 5),
    (20, 4),
    (1, 7),
    (7, 10),
    (5, 10),
    (9, 9),
    (6, 10),
    (25, 11),
    (26, 12),
    (27, 13),
    (0, 13),
    (24, 9),
    (12, 6),
    (13, 5),
    (14, 4),
    (19, 3),
    (15, 3),
    (17, 2),
    (2, 4),
    (14, 6),
    (26, 7),
    (31, 8),
    (32, 9),
    (35, 9),
    (7, 5),
    (10, 5),
    (22, 7),
    (27, 7),
    (19, 7),
    (20, 7),
    (4, 5),
    (13, 5),
    (17, 6),
    (15, 6),
    (8, 5),
    (5, 4),
    (28, 7),
    (33, 9),
    (36, 11),
    (38, 12),
    (42, 14),
    (45, 16),
    (44, 18),
    (0, 18),
    (46, 17),
    (43, 15),
    (40, 13),
    (37, 11),
    (39, 12),
    (41, 12),
    (34, 8),
    (16, 6),
    (11, 5),
    (9, 4),
    (1, 2),
    (3, 4),
    (30, 7),
    (29, 7),
    (23, 6),
    (24, 6),
    (18, 6),
    (6, 4),
    (12, 5),
    (21, 6),
    (25, 6),
    (1, 2),
    (3, 3),
    (4, 4),
    (5, 5),
    (6, 6),
    (7, 7),
    (8, 8),
    (0, 8),
    (2, 1),
    (2, 2),
    (1, 2),
    (3, 4),
    (7, 4),
    (6, 5),
    (5, 6),
    (0, 6),
    (4, 4),
    (8, 2),
];

/// `huff_sizes[]`.
const HUFF_SIZES: [usize; 6] = [27, 12, 28, 47, 9, 9];

/// `huff_bits[]`: first-level table width in C. The prefix-tree decoder
/// here does not need it, but it documents the upstream table layout.
#[allow(dead_code)]
const HUFF_BITS: [u8; 6] = [12, 10, 12, 12, 8, 6];

/// `sin_table[512]`, computed once.
fn sin_table() -> &'static [f32; 512] {
    static TABLE: OnceLock<[f32; 512]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0f32; 512];
        for (i, v) in t.iter_mut().enumerate() {
            // C: sin(2.0f * i * M_PI * 0.001953125f) with double promotion.
            let x = ((2.0f32 * i as f32) as f64) * std::f64::consts::PI * 0.001953125f64;
            *v = x.sin() as f32;
        }
        t
    })
}

/// One entry of a canonical little-endian VLC table.
struct VlcEntry {
    len: u8,
    /// MSB-first code value (low `len` bits).
    code: u32,
    symbol: i32,
}

/// Canonical prefix code built exactly like `ff_vlc_init_from_lengths` with
/// `VLC_INIT_LE`. The transmitted bit order equals the MSB-first code order,
/// so decoding is a plain prefix-tree walk over stream bits.
struct VlcLe {
    entries: Vec<VlcEntry>,
    max_len: u8,
}

impl VlcLe {
    fn from_lengths(sizes: usize, huff: &[(u8, u8)]) -> Self {
        let mut entries = Vec::with_capacity(sizes);
        let mut code: u64 = 0;
        let mut max_len = 0u8;
        for &(sym, len) in huff.iter().take(sizes) {
            if len > 0 {
                entries.push(VlcEntry {
                    len,
                    code: (code >> (32 - len)) as u32,
                    symbol: i32::from(sym) - 1,
                });
                max_len = max_len.max(len);
            }
            code += 1u64 << (32 - len);
        }
        Self { entries, max_len }
    }

    /// `get_vlc2()` semantics: on success consume the code length; on an
    /// invalid code consume nothing and return -1.
    fn decode(&self, gb: &mut LeBits<'_>) -> i32 {
        let mut acc: u32 = 0;
        for n in 1..=u32::from(self.max_len) {
            acc = (acc << 1) | gb.bit(gb.index + n as i32 - 1);
            for e in &self.entries {
                if u32::from(e.len) == n && e.code == acc {
                    gb.skip(n as i32);
                    return e.symbol;
                }
            }
        }
        -1
    }
}

/// `GetBitContext` in `BITSTREAM_READER_LE` mode (checked reader): bits are
/// consumed LSB-first from each byte and reads past the end return zero
/// while the index clamps at `size_in_bits + 8`.
struct LeBits<'a> {
    buf: &'a [u8],
    index: i32,
    size_in_bits: i32,
    size_plus8: i32,
}

impl<'a> LeBits<'a> {
    fn new(buf: &'a [u8]) -> Self {
        let n = (buf.len() * 8) as i32;
        Self {
            buf,
            index: 0,
            size_in_bits: n,
            size_plus8: n + 8,
        }
    }

    fn bit(&self, i: i32) -> u32 {
        if i < 0 || i >= self.size_in_bits {
            0
        } else {
            u32::from((self.buf[(i >> 3) as usize] >> (i & 7)) & 1)
        }
    }

    /// `show_bits()`: up to 32 bits, first stream bit in the LSB.
    fn show(&self, n: i32) -> u32 {
        let mut v = 0u32;
        for k in 0..n {
            v |= self.bit(self.index + k) << k;
        }
        v
    }

    fn skip(&mut self, n: i32) {
        self.index = self.size_plus8.min(self.index + n);
    }

    fn get(&mut self, n: i32) -> u32 {
        let v = self.show(n);
        self.skip(n);
        v
    }

    fn get_bitsz(&mut self, n: i32) -> u32 {
        if n == 0 { 0 } else { self.get(n) }
    }
}

/// `QDMCTone`.
#[derive(Clone, Copy, Default)]
struct QdmcTone {
    mode: u8,
    phase: u8,
    offset: u8,
    freq: i16,
    amplitude: i16,
}

/// QDesign Music Codec 1 decoder (`ff_qdmc_decoder`).
pub struct QdmcDecoder {
    frame_bits: i32,
    band_index: i32,
    frame_size: i32,
    subframe_size: i32,
    nb_channels: i32,
    checksum_size: i32,
    fft_order: i32,

    fft_offset: i32,
    buffer_offset: i32,

    noise: [[[u8; 17]; 19]; 2],
    tones: Vec<QdmcTone>,
    nb_tones: [i32; 5],
    cur_tone: [i32; 5],
    alt_sin: [[f32; 31]; 5],
    fft_buffer: Vec<f32>,
    noise2_buffer: Vec<f32>,
    noise_buffer: Vec<f32>,
    buffer: Vec<f32>,
    rndval: i32,
    cmplx_in: [[Cf; 512]; 2],
    cmplx_out: [[Cf; 512]; 2],
    vlc: [VlcLe; 6],

    sample_rate: i32,
    ch_layout: AVChannelLayout,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for QdmcDecoder {
    fn default() -> Self {
        Self {
            frame_bits: 0,
            band_index: 0,
            frame_size: 0,
            subframe_size: 0,
            nb_channels: 0,
            checksum_size: 0,
            fft_order: 0,
            fft_offset: 0,
            buffer_offset: 0,
            noise: [[[0; 17]; 19]; 2],
            tones: Vec::new(),
            nb_tones: [0; 5],
            cur_tone: [0; 5],
            alt_sin: [[0.0; 31]; 5],
            fft_buffer: Vec::new(),
            noise2_buffer: Vec::new(),
            noise_buffer: Vec::new(),
            buffer: Vec::new(),
            rndval: 0,
            cmplx_in: [[Cf::default(); 512]; 2],
            cmplx_out: [[Cf::default(); 512]; 2],
            vlc: std::array::from_fn(|_| VlcLe {
                entries: Vec::new(),
                max_len: 0,
            }),
            sample_rate: 0,
            ch_layout: AVChannelLayout::default(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl QdmcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `qdmc_init_static_data()` plus the instance-sized allocations.
    fn init(&mut self) {
        let mut off = 0usize;
        for i in 0..6 {
            self.vlc[i] = VlcLe::from_lengths(HUFF_SIZES[i], &QDMC_HUFFTAB[off..]);
            off += HUFF_SIZES[i];
        }

        let st = sin_table();
        for g in (1..=5).rev() {
            for j in 0..(1usize << g) - 1 {
                self.alt_sin[5 - g][j] = st[(((j + 1) << (8 - g)) & 0x1FF) as usize];
            }
        }

        self.tones = vec![QdmcTone::default(); 5 * 8192];
        self.fft_buffer = vec![0.0; 4 * 8192 * 2];
        self.noise2_buffer = vec![0.0; 4096 * 2];
        self.noise_buffer = vec![0.0; 4096 * 2];
        self.buffer = vec![0.0; 2 * 32768];

        self.make_noises();
    }

    /// `make_noises()`.
    fn make_noises(&mut self) {
        let bi = self.band_index as usize;
        for j in 0..NOISE_BANDS_SIZE[bi] as usize {
            let n0 = QDMC_NODES[j + 21 * bi] as i32;
            let n1 = QDMC_NODES[j + 21 * bi + 1] as i32;
            let n2 = QDMC_NODES[j + 21 * bi + 2] as i32;

            let mut i = 0i32;
            while i + n0 < n1 {
                self.noise_buffer[256 * j + i as usize] = i as f32 / (n1 - n0) as f32;
                i += 1;
            }

            let mut diff = n2 - n1;
            let mut i = n1;
            while i < n2 {
                self.noise_buffer[(j << 8) + (n1 - n0) as usize + (i - n1) as usize] =
                    diff as f32 / (n2 - n1) as f32;
                i += 1;
                diff -= 1;
            }
        }
    }

    /// `qdmc_get_vlc()`.
    fn get_vlc(&mut self, gb: &mut LeBits<'_>, table: usize, flag: bool) -> i32 {
        if gb.size_in_bits - gb.index < 1 {
            return AVERROR_INVALIDDATA;
        }
        let mut v = self.vlc[table].decode(gb);
        if v < 0 {
            let n = gb.get(3);
            v = gb.get(n as i32 + 1) as i32;
        }

        if flag {
            if v as usize >= CODE_PREFIX.len() {
                return AVERROR_INVALIDDATA;
            }
            v = (CODE_PREFIX[v as usize] + gb.get_bitsz(v as i32 >> 2)) as i32;
        }

        v
    }

    /// `skip_label()`.
    fn skip_label(&self, gb: &mut LeBits<'_>) -> i32 {
        let label = gb.get(32);
        let mut sum: u16 = 226;
        let checksum = gb.get(16) as u16;
        // gb.buffer + 6 in C; the byte stream starts at the packet start.
        let mut byte_pos = 6usize;
        for _ in 0..self.checksum_size - 6 {
            if byte_pos < gb.buf.len() {
                sum = sum.wrapping_add(u16::from(gb.buf[byte_pos]));
            }
            byte_pos += 1;
        }

        if label != u32::from_le_bytes([b'Q', b'M', b'C', 1]) {
            return AVERROR_INVALIDDATA;
        }

        i32::from(sum != checksum)
    }

    /// `read_noise_data()`.
    fn read_noise_data(&mut self, gb: &mut LeBits<'_>) -> i32 {
        for ch in 0..self.nb_channels as usize {
            for band in 0..NOISE_BANDS_SIZE[self.band_index as usize] as usize {
                let mut v = self.get_vlc(gb, 0, false);
                if v < 0 {
                    return AVERROR_INVALIDDATA;
                }

                if v & 1 != 0 {
                    v += 1;
                } else {
                    v = -v;
                }

                let mut lastval = v / 2;
                self.noise[ch][band][0] = (lastval - 1) as u8;
                let mut j = 0i32;
                while j < 15 {
                    let mut len = self.get_vlc(gb, 1, true);
                    if len < 0 {
                        return AVERROR_INVALIDDATA;
                    }
                    len += 1;

                    let v = self.get_vlc(gb, 0, false);
                    if v < 0 {
                        return AVERROR_INVALIDDATA;
                    }

                    let newval = if v & 1 != 0 {
                        lastval + (v + 1) / 2
                    } else {
                        lastval - v / 2
                    };

                    let mut idx = j + 1;
                    if len + idx > 16 {
                        return AVERROR_INVALIDDATA;
                    }

                    let mut k = 1;
                    while idx <= j + len {
                        self.noise[ch][band][idx as usize] =
                            (lastval + k * (newval - lastval) / len - 1) as u8;
                        k += 1;
                        idx += 1;
                    }

                    lastval = newval;
                    j += len;
                }
            }
        }

        0
    }

    /// `add_tone()`.
    fn add_tone(
        &mut self,
        group: usize,
        offset: i32,
        freq: i32,
        stereo_mode: i32,
        amplitude: i32,
        phase: i32,
    ) {
        let index = self.nb_tones[group];
        if index >= 8192 {
            return;
        }
        let t = &mut self.tones[group * 8192 + index as usize];
        t.offset = offset as u8;
        t.freq = freq as i16;
        t.mode = stereo_mode as u8;
        t.amplitude = amplitude as i16;
        t.phase = phase as u8;
        self.nb_tones[group] += 1;
    }

    /// `read_wave_data()`.
    fn read_wave_data(&mut self, gb: &mut LeBits<'_>) -> i32 {
        let mut stereo_mode = 0i32;

        for group in 0..5usize {
            let group_size = 1i32 << (self.frame_bits - group as i32 - 1);
            let group_bits = 4 - group as i32;
            let mut pos2 = 0i32;
            let mut off = 0i32;

            let mut i = 1i32;
            loop {
                let v = self.get_vlc(gb, 3, true);
                if v < 0 {
                    return AVERROR_INVALIDDATA;
                }

                let mut freq = i + v;
                while freq >= group_size - 1 {
                    freq += 2 - group_size;
                    pos2 += group_size;
                    off += 1 << group_bits;
                }

                if pos2 >= self.frame_size {
                    break;
                }

                if self.nb_channels > 1 {
                    stereo_mode = gb.get(2) as i32;
                }

                let amp = self.get_vlc(gb, 2, false);
                if amp < 0 {
                    return AVERROR_INVALIDDATA;
                }
                let phase = gb.get(3) as i32;

                let mut amp2 = 0i32;
                let mut phase2 = 0i32;
                if stereo_mode > 1 {
                    amp2 = self.get_vlc(gb, 4, false);
                    if amp2 < 0 {
                        return AVERROR_INVALIDDATA;
                    }
                    amp2 = amp - amp2;

                    phase2 = self.get_vlc(gb, 5, false);
                    if phase2 < 0 {
                        return AVERROR_INVALIDDATA;
                    }
                    phase2 = phase - phase2;

                    if phase2 < 0 {
                        phase2 += 8;
                    }
                }

                if (freq >> group_bits) + 1 < self.subframe_size {
                    self.add_tone(group, off, freq, stereo_mode & 1, amp, phase);
                    if stereo_mode > 1 {
                        self.add_tone(group, off, freq, !stereo_mode & 1, amp2, phase2);
                    }
                }

                i = freq + 1;
            }
        }

        0
    }

    /// `lin_calc()`.
    fn lin_calc(&mut self, amplitude: f32, node1: i32, node2: i32, index: usize) {
        let scale = 0.5 * amplitude;
        let mut subframe_size = self.subframe_size;
        if subframe_size >= node2 {
            subframe_size = node2;
        }
        let length = (subframe_size - node1) & 0xFFFC;
        if length <= 0 {
            return;
        }
        let mut j = node1;
        let base = 256 * index;
        let mut i = 0i32;
        while i < length {
            self.noise2_buffer[j as usize] += scale * self.noise_buffer[base + i as usize];
            self.noise2_buffer[j as usize + 1] += scale * self.noise_buffer[base + i as usize + 1];
            self.noise2_buffer[j as usize + 2] += scale * self.noise_buffer[base + i as usize + 2];
            self.noise2_buffer[j as usize + 3] += scale * self.noise_buffer[base + i as usize + 3];
            i += 4;
            j += 4;
        }

        let mut k = length + node1;
        let mut np = length as usize + (index << 8);
        let mut i = length;
        while i < subframe_size - node1 {
            self.noise2_buffer[k as usize] += scale * self.noise_buffer[np];
            i += 1;
            k += 1;
            np += 1;
        }
    }

    /// `add_noise()`.
    fn add_noise(&mut self, ch: usize, current_subframe: usize) {
        let sub = self.subframe_size as usize;
        let base = self.fft_offset as usize + self.subframe_size as usize * current_subframe;
        self.noise2_buffer[..sub].fill(0.0);

        let bi = self.band_index as usize;
        for i in 0..NOISE_BANDS_SIZE[bi] as usize {
            if QDMC_NODES[i + 21 * bi] as i32 > self.subframe_size - 1 {
                break;
            }

            let aindex = self.noise[ch][i][current_subframe / 2];
            let amplitude = if aindex > 0 {
                AMPLITUDE_TAB[(aindex & 0x3F) as usize]
            } else {
                0.0
            };

            self.lin_calc(
                amplitude,
                QDMC_NODES[21 * bi + i] as i32,
                QDMC_NODES[21 * bi + i + 2] as i32,
                i,
            );
        }

        for j in 2..sub - 1 {
            self.rndval = (214013u32
                .wrapping_mul(self.rndval as u32)
                .wrapping_add(2531011)) as i32;
            let rnd_im = (((self.rndval & 0x7FFF) as f32) - 16384.0)
                * 0.000030517578
                * self.noise2_buffer[j];
            self.rndval = (214013u32
                .wrapping_mul(self.rndval as u32)
                .wrapping_add(2531011)) as i32;
            let rnd_re = (((self.rndval & 0x7FFF) as f32) - 16384.0)
                * 0.000030517578
                * self.noise2_buffer[j];

            let plane_len = (2 * self.frame_size) as usize;
            let im_idx = ch * plane_len + base + j;
            let re_idx = (2 + ch) * plane_len + base + j;
            if im_idx + 1 < self.fft_buffer.len() {
                self.fft_buffer[im_idx] += rnd_im;
                self.fft_buffer[im_idx + 1] -= rnd_im;
            }
            if re_idx + 1 < self.fft_buffer.len() {
                self.fft_buffer[re_idx] += rnd_re;
                self.fft_buffer[re_idx + 1] -= rnd_re;
            }
        }
    }

    /// `add_wave()`.
    fn add_wave(
        &mut self,
        offset: i32,
        freqs: i32,
        group: usize,
        stereo_mode: i32,
        amp: i32,
        phase: i32,
    ) {
        let mut stereo_mode = stereo_mode;
        if self.nb_channels == 1 {
            stereo_mode = 0;
        }

        let group_bits = 4 - group as i32;
        let pos = freqs >> (4 - group as i32);
        let amplitude = AMPLITUDE_TAB[(amp & 0x3F) as usize];
        let plane_im = stereo_mode as usize;
        let plane_re = 2 + stereo_mode as usize;
        let plane_len = (2 * self.frame_size) as usize;
        let mut im_idx = (self.fft_offset + self.subframe_size * offset + pos) as usize;
        let mut re_idx = im_idx;
        let mut pindex = (phase << 6) - ((2 * (freqs >> (4 - group as i32)) + 1) << 7);

        let st = sin_table();
        for j in 0..(1usize << (group_bits + 1)) - 1 {
            pindex += (2 * freqs + 1) << (7 - group_bits);
            let level = amplitude * self.alt_sin[group][j];
            let im = level * st[(pindex & 0x1FF) as usize];
            let re = level * st[((pindex + 128) & 0x1FF) as usize];

            let im_off = plane_im * plane_len + im_idx;
            let re_off = plane_re * plane_len + re_idx;
            if im_off + 1 < self.fft_buffer.len() {
                self.fft_buffer[im_off] += im;
                self.fft_buffer[im_off + 1] -= im;
            }
            if re_off + 1 < self.fft_buffer.len() {
                self.fft_buffer[re_off] += re;
                self.fft_buffer[re_off + 1] -= re;
            }

            im_idx += self.subframe_size as usize;
            re_idx += self.subframe_size as usize;
            if im_idx >= plane_len {
                im_idx = pos as usize;
                re_idx = pos as usize;
            }
        }
    }

    /// `add_wave0()`.
    fn add_wave0(&mut self, offset: i32, freqs: i32, stereo_mode: i32, amp: i32, phase: i32) {
        let mut stereo_mode = stereo_mode;
        if self.nb_channels == 1 {
            stereo_mode = 0;
        }

        let st = sin_table();
        let level = AMPLITUDE_TAB[(amp & 0x3F) as usize];
        let im = level * st[((phase << 6) & 0x1FF) as usize];
        let re = level * st[(((phase << 6) + 128) & 0x1FF) as usize];
        let pos = (self.fft_offset + freqs + self.subframe_size * offset) as usize;

        let plane_len = (2 * self.frame_size) as usize;
        let im_off = stereo_mode as usize * plane_len + pos;
        let re_off = (2 + stereo_mode as usize) * plane_len + pos;
        if im_off + 1 < self.fft_buffer.len() && re_off + 1 < self.fft_buffer.len() {
            self.fft_buffer[im_off] += im;
            self.fft_buffer[re_off] += re;
            self.fft_buffer[im_off + 1] -= im;
            self.fft_buffer[re_off + 1] -= re;
        }
    }

    /// `add_waves()`.
    fn add_waves(&mut self, current_subframe: usize) {
        for g in 0..4usize {
            let mut w = self.cur_tone[g];
            while w < self.nb_tones[g] {
                let t = self.tones[g * 8192 + w as usize];
                if current_subframe < t.offset as usize {
                    break;
                }
                self.add_wave(
                    t.offset as i32,
                    t.freq as i32,
                    g,
                    t.mode as i32,
                    t.amplitude as i32,
                    t.phase as i32,
                );
                w += 1;
            }
            self.cur_tone[g] = w;
        }
        let mut w = self.cur_tone[4];
        while w < self.nb_tones[4] {
            let t = self.tones[4 * 8192 + w as usize];
            if current_subframe < t.offset as usize {
                break;
            }
            self.add_wave0(
                t.offset as i32,
                t.freq as i32,
                t.mode as i32,
                t.amplitude as i32,
                t.phase as i32,
            );
            w += 1;
        }
        self.cur_tone[4] = w;
    }

    /// `decode_frame()`.
    fn decode_frame(&mut self, gb: &mut LeBits<'_>, out: &mut Vec<i16>) -> i32 {
        if self.skip_label(gb) != 0 {
            return AVERROR_INVALIDDATA;
        }

        self.fft_offset = self.frame_size - self.fft_offset;
        let buffer_ptr = self.nb_channels as usize * self.buffer_offset as usize;

        let ret = self.read_noise_data(gb);
        if ret < 0 {
            return ret;
        }

        let ret = self.read_wave_data(gb);
        if ret < 0 {
            return ret;
        }

        let sub = self.subframe_size as usize;
        let nch = self.nb_channels as usize;

        for n in 0..32usize {
            for ch in 0..nch {
                self.add_noise(ch, n);
            }

            self.add_waves(n);

            for ch in 0..nch {
                for i in 0..sub {
                    let src = self.fft_offset as usize + n * sub + i;
                    let plane_len = (2 * self.frame_size) as usize;
                    self.cmplx_in[ch][i] = Cf {
                        re: self.fft_buffer[(2 + ch) * plane_len + src],
                        im: self.fft_buffer[ch * plane_len + src],
                    };
                }
                for i in sub..2 * sub {
                    self.cmplx_in[ch][i] = Cf { re: 0.0, im: 0.0 };
                }
            }

            for ch in 0..nch {
                fft_permuted(&self.cmplx_in[ch], &mut self.cmplx_out[ch], 512, 1);
            }

            let mut r = buffer_ptr + nch * n * sub;
            for _i in 0..2 * sub {
                for ch in 0..nch {
                    self.buffer[r] += self.cmplx_out[ch][_i].re;
                    r += 1;
                }
            }

            let mut r = buffer_ptr + n * sub * nch;
            for _i in 0..nch * sub {
                let v = self.buffer[r].clamp(i16::MIN as f32, i16::MAX as f32);
                out.push(v as i16);
                r += 1;
            }

            for ch in 0..nch {
                let idx = self.fft_offset as usize + n * sub;
                for i in 0..sub {
                    self.fft_buffer[ch * 8192 * 2 + idx + i] = 0.0;
                    self.fft_buffer[(ch + 2) * 8192 * 2 + idx + i] = 0.0;
                }
            }
            let idx = nch * (n * sub + self.frame_size as usize + self.buffer_offset as usize);
            for i in 0..sub * nch {
                self.buffer[idx + i] = 0.0;
            }
        }

        self.buffer_offset += self.frame_size;
        if self.buffer_offset >= 32768 - self.frame_size {
            let src = self.nb_channels as usize * self.buffer_offset as usize;
            let len = self.frame_size as usize * self.nb_channels as usize;
            self.buffer.copy_within(src..src + len, 0);
            self.buffer_offset = 0;
        }

        0
    }

    /// `qdmc_decode_frame()`.
    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < self.checksum_size as usize {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gb = LeBits::new(&data[..self.checksum_size as usize]);
        self.nb_tones = [0; 5];
        self.cur_tone = [0; 5];

        let mut out: Vec<i16> =
            Vec::with_capacity(self.frame_size as usize * self.nb_channels as usize);
        let ret = self.decode_frame(&mut gb, &mut out);
        if ret < 0 {
            self.flush_state();
            return Err(ret);
        }

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_S16;
        frame.nb_samples = self.frame_size;
        frame.sample_rate = self.sample_rate;
        frame.channels = self.nb_channels;
        frame.ch_layout = self.ch_layout.clone();
        let mut bytes = Vec::with_capacity(out.len() * 2);
        for v in &out {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        frame.linesize[0] = bytes.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        Ok(Some(frame))
    }

    /// `qdmc_flush()`.
    fn flush_state(&mut self) {
        self.buffer.fill(0.0);
        self.fft_buffer.fill(0.0);
        self.fft_offset = 0;
        self.buffer_offset = 0;
    }
}

impl Decoder for QdmcDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = &par.extradata;
        if ed.len() < 48 {
            return Err(AVERROR_INVALIDDATA);
        }

        // Find "frmaQDMC" (big-endian 64-bit tag) and skip it.
        let mut i = 0usize;
        while ed.len() - i > 8 {
            let tag = u64::from_be_bytes([
                ed[i],
                ed[i + 1],
                ed[i + 2],
                ed[i + 3],
                ed[i + 4],
                ed[i + 5],
                ed[i + 6],
                ed[i + 7],
            ]);
            if tag
                == ((u64::from(u32::from_be_bytes(*b"frma")) << 32)
                    | u64::from(u32::from_be_bytes(*b"QDMC")))
            {
                break;
            }
            i += 1;
        }
        i += 8;

        if ed.len() < i + 36 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut p = i;
        let be32 = |p: &mut usize| -> u32 {
            let v = u32::from_be_bytes([ed[*p], ed[*p + 1], ed[*p + 2], ed[*p + 3]]);
            *p += 4;
            v
        };

        let size = be32(&mut p);
        if size as usize > ed.len() - p {
            return Err(AVERROR_INVALIDDATA);
        }

        if be32(&mut p) != u32::from_be_bytes(*b"QDCA") {
            return Err(AVERROR_INVALIDDATA);
        }
        p += 4; // skip

        self.nb_channels = be32(&mut p) as i32;
        if !(1..=2).contains(&self.nb_channels) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.ch_layout = AVChannelLayout {
            order: 1,
            nb_channels: self.nb_channels,
            mask: if self.nb_channels == 2 { 0x3 } else { 0x4 },
            map: Vec::new(),
        };

        self.sample_rate = be32(&mut p) as i32;
        let _bit_rate = be32(&mut p);
        p += 4; // skip
        let fft_size = be32(&mut p) as i32;
        let fft_order = av_log2(fft_size as u32) as i32 + 1;
        self.checksum_size = be32(&mut p) as i32;
        if self.checksum_size >= 1 << 28 || self.checksum_size <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut x;
        if self.sample_rate >= 32000 {
            x = 28000;
            self.frame_bits = 13;
        } else if self.sample_rate >= 16000 {
            x = 20000;
            self.frame_bits = 12;
        } else {
            x = 16000;
            self.frame_bits = 11;
        }
        self.frame_size = 1 << self.frame_bits;
        self.subframe_size = self.frame_size >> 5;

        if self.nb_channels == 2 {
            x = 3 * x / 2;
        }
        let sel = ((_bit_rate as f64 * 3.0 / x as f64 + 0.5).floor()) as i32;
        self.band_index = i32::from(NOISE_BANDS_SELECTOR[sel.clamp(0, 6) as usize]);

        if !(7..=9).contains(&fft_order) {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if fft_size != 1 << (fft_order - 1) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.fft_order = fft_order;

        self.init();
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
                if let Some(f) = self.decode(pkt.data())? {
                    self.queue.push_back(f);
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_QDMC
    }

    fn name(&self) -> &'static str {
        "qdmc"
    }
}

/// `av_log2()` for a u32.
fn av_log2(v: u32) -> u32 {
    31 - v.leading_zeros()
}
