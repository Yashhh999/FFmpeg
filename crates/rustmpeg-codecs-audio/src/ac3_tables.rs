//! AC-3 static tables — verbatim ports of `libavcodec/ac3tab.c`,
//! `ac3dec_data.c` (generated tables via the same const formulas),
//! `ac3.c` band tables, and `ac3_parser.c` level tables.

pub const FRAME_SIZE_TAB: [[u16; 3]; 38] = [
    [64, 69, 96], [64, 70, 96], [80, 87, 120], [80, 88, 120],
    [96, 104, 144], [96, 105, 144], [112, 121, 168], [112, 122, 168],
    [128, 139, 192], [128, 140, 192], [160, 174, 240], [160, 175, 240],
    [192, 208, 288], [192, 209, 288], [224, 243, 336], [224, 244, 336],
    [256, 278, 384], [256, 279, 384], [320, 348, 480], [320, 349, 480],
    [384, 417, 576], [384, 418, 576], [448, 487, 672], [448, 488, 672],
    [512, 557, 768], [512, 558, 768], [640, 696, 960], [640, 697, 960],
    [768, 835, 1152], [768, 836, 1152], [896, 975, 1344], [896, 976, 1344],
    [1024, 1114, 1536], [1024, 1115, 1536], [1152, 1253, 1728], [1152, 1254, 1728],
    [1280, 1393, 1920], [1280, 1394, 1920],
];

pub const CHANNELS_TAB: [u8; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

/// ff_ac3_dec_channel_map[acmod][lfe] — decode-order -> output plane.
pub const DEC_CHANNEL_MAP: [[[i32; 6]; 2]; 8] = [
    [[0, 1, -1, -1, -1, -1], [0, 1, 2, -1, -1, -1]],
    [[0, -1, -1, -1, -1, -1], [0, 1, -1, -1, -1, -1]],
    [[0, 1, -1, -1, -1, -1], [0, 1, 2, -1, -1, -1]],
    [[0, 2, 1, -1, -1, -1], [0, 2, 1, 3, -1, -1]],
    [[0, 1, 2, -1, -1, -1], [0, 1, 3, 2, -1, -1]],
    [[0, 2, 1, 3, -1, -1], [0, 2, 1, 4, 3, -1]],
    [[0, 1, 2, 3, -1, -1], [0, 1, 4, 2, 3, -1]],
    [[0, 2, 1, 3, 4, -1], [0, 2, 1, 5, 3, 4]],
];

pub const SAMPLE_RATE_TAB: [i32; 4] = [48000, 44100, 32000, 0];

pub const BITRATE_TAB: [i32; 19] = [
    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,
];

pub const REMATRIX_BAND_TAB: [u8; 5] = [13, 25, 37, 61, 253];

pub const BAP_TAB: [u8; 64] = [
    0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6,
    6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10,
    10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14,
    14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
];

pub const SLOW_DECAY_TAB: [u8; 4] = [0x0F, 0x11, 0x13, 0x15];
pub const FAST_DECAY_TAB: [u8; 4] = [0x3F, 0x53, 0x67, 0x7B];
pub const SLOW_GAIN_TAB: [u16; 4] = [0x540, 0x4D8, 0x478, 0x410];
pub const DB_PER_BIT_TAB: [u16; 4] = [0x000, 0x700, 0x900, 0xB00];
pub const FLOOR_TAB: [i16; 8] = [0x2F0, 0x2B0, 0x270, 0x230, 0x1F0, 0x170, 0x0F0, -2048];
pub const FAST_GAIN_TAB: [u16; 8] = [0x080, 0x100, 0x180, 0x200, 0x280, 0x300, 0x380, 0x400];

pub const GAIN_LEVELS: [f32; 9] = [
    core::f32::consts::SQRT_2,
    1.1892071150027209,
    1.0,
    0.8408964152537145,
    core::f32::consts::FRAC_1_SQRT_2,
    0.5946035575013605,
    0.5,
    0.0,
    0.3535533905932738,
];

pub const CENTER_LEVELS: [u8; 4] = [4, 5, 6, 5];
pub const SURROUND_LEVELS: [u8; 4] = [4, 6, 7, 6];

/// acmod -> channel layout mask (ff_ac3_channel_layout_tab).
pub const CHANNEL_LAYOUT_TAB: [u64; 8] = [
    0x3,    // dual mono -> FL|FR
    0x4,    // mono -> FC
    0x3,    // stereo
    0x7,    // 3/0: FL|FR|FC
    0x103,  // 2/1: FL|FR|BC
    0x107,  // 3/1: FL|FR|FC|BC
    0x33,   // 2/2: FL|FR|BL|BR
    0x37,   // 3/2: FL|FR|FC|BL|BR
];

pub const BAND_START_TAB: [u8; 51] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 31, 34, 37, 40, 43, 46, 49, 55, 61, 67, 73, 79, 85, 97, 109, 121, 133, 157, 181,
    205, 229, 253,
];

pub const BIN_TO_BAND_TAB: [u8; 253] = build_bin_to_band();

const fn build_bin_to_band() -> [u8; 253] {
    construct_band()
}

const fn construct_band() -> [u8; 253] {
    let mut t = [0u8; 253];
    let starts = BAND_START_TAB;
    let mut band = 0usize;
    let mut bin = 0usize;
    while bin < 253 {
        while band + 1 < 51 && (starts[band + 1] as usize) <= bin {
            band += 1;
        }
        t[bin] = band as u8;
        bin += 1;
    }
    t
}

pub const LOG_ADD_TAB: [u8; 260] = [
    0x40, 0x3F, 0x3E, 0x3D, 0x3C, 0x3B, 0x3A, 0x39, 0x38, 0x37, 0x36, 0x35, 0x34, 0x34, 0x33,
    0x32, 0x31, 0x30, 0x2F, 0x2F, 0x2E, 0x2D, 0x2C, 0x2C, 0x2B, 0x2A, 0x29, 0x29, 0x28, 0x27,
    0x26, 0x26, 0x25, 0x24, 0x24, 0x23, 0x23, 0x22, 0x21, 0x21, 0x20, 0x20, 0x1F, 0x1E, 0x1E,
    0x1D, 0x1D, 0x1C, 0x1C, 0x1B, 0x1B, 0x1A, 0x1A, 0x19, 0x19, 0x18, 0x18, 0x17, 0x17, 0x16,
    0x16, 0x15, 0x15, 0x15, 0x14, 0x14, 0x13, 0x13, 0x13, 0x12, 0x12, 0x12, 0x11, 0x11, 0x11,
    0x10, 0x10, 0x10, 0x0F, 0x0F, 0x0F, 0x0E, 0x0E, 0x0E, 0x0D, 0x0D, 0x0D, 0x0D, 0x0C, 0x0C,
    0x0C, 0x0C, 0x0B, 0x0B, 0x0B, 0x0B, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x09, 0x09, 0x09, 0x09,
    0x09, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x06, 0x06,
    0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x05, 0x05, 0x05, 0x05, 0x05, 0x05, 0x05, 0x05, 0x04,
    0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x03, 0x03, 0x03, 0x03, 0x03,
    0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
    0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00,
];

pub const QUANTIZATION_TAB: [u8; 16] = [
    0, 3, 5, 7, 11, 15, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16,
];

pub const UNGROUP_3_IN_5_TAB: [[u8; 3]; 32] = [
    [0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 1, 0], [0, 1, 1], [0, 1, 2], [0, 2, 0], [0, 2, 1],
    [0, 2, 2], [1, 0, 0], [1, 0, 1], [1, 0, 2], [1, 1, 0], [1, 1, 1], [1, 1, 2], [1, 2, 0],
    [1, 2, 1], [1, 2, 2], [2, 0, 0], [2, 0, 1], [2, 0, 2], [2, 1, 0], [2, 1, 1], [2, 1, 2],
    [2, 2, 0], [2, 2, 1], [2, 2, 2], [3, 0, 0], [3, 0, 1], [3, 0, 2], [3, 1, 0], [3, 1, 1],
];

/// SYMMETRIC_DEQUANT(code, levels) = ((code - (levels>>1)) * (1<<24)) / levels (C int division)
pub const fn sym_dequant(code: i32, levels: i32) -> i32 {
    ((code - (levels >> 1)) * (1 << 24)) / levels
}

const fn ungroup7(i: usize) -> [i32; 3] {
    [(i / 25) as i32, ((i % 25) / 5) as i32, ((i % 25) % 5) as i32]
}

pub const UNGROUP_3_IN_7_TAB: [[u8; 3]; 128] = build_ungroup7();

const fn build_ungroup7() -> [[u8; 3]; 128] {
    let mut t = [[0u8; 3]; 128];
    let mut i = 0;
    while i < 128 {
        t[i] = [(i / 25) as u8, ((i % 25) / 5) as u8, ((i % 25) % 5) as u8];
        i += 1;
    }
    t
}

pub const BAP1_MANTISSAS: [[i32; 3]; 32] = build_bap1();
pub const BAP2_MANTISSAS: [[i32; 3]; 128] = build_bap2();
pub const BAP4_MANTISSAS: [[i32; 2]; 128] = build_bap4();
pub const BAP3_MANTISSAS: [i32; 8] = build_bap3();
pub const BAP5_MANTISSAS: [i32; 16] = build_bap5();

const fn build_bap1() -> [[i32; 3]; 32] {
    let mut t = [[0i32; 3]; 32];
    let mut i = 0;
    while i < 32 {
        let u = UNGROUP_3_IN_5_TAB[i];
        t[i] = [sym_dequant(u[0] as i32, 3), sym_dequant(u[1] as i32, 3), sym_dequant(u[2] as i32, 3)];
        i += 1;
    }
    t
}

const fn build_bap2() -> [[i32; 3]; 128] {
    let mut t = [[0i32; 3]; 128];
    let mut i = 0;
    while i < 128 {
        let u = ungroup7(i);
        t[i] = [sym_dequant(u[0], 5), sym_dequant(u[1], 5), sym_dequant(u[2], 5)];
        i += 1;
    }
    t
}

const fn build_bap4() -> [[i32; 2]; 128] {
    let mut t = [[0i32; 2]; 128];
    let mut i = 0;
    while i < 128 {
        t[i] = [sym_dequant((i / 11) as i32, 11), sym_dequant((i % 11) as i32, 11)];
        i += 1;
    }
    t
}

const fn build_bap3() -> [i32; 8] {
    let mut t = [0i32; 8];
    let mut i = 0;
    while i < 7 {
        t[i] = sym_dequant(i as i32, 7);
        i += 1;
    }
    t
}

const fn build_bap5() -> [i32; 16] {
    let mut t = [0i32; 16];
    let mut i = 0;
    while i < 15 {
        t[i] = sym_dequant(i as i32, 15);
        i += 1;
    }
    t
}

pub const HEARING_THRESHOLD_TAB: [[u16; 3]; 50] = [
    [0x04D0, 0x04F0, 0x0580], [0x04D0, 0x04F0, 0x0580], [0x0440, 0x0460, 0x04B0],
    [0x0400, 0x0410, 0x0450], [0x03E0, 0x03E0, 0x0420], [0x03C0, 0x03D0, 0x03F0],
    [0x03B0, 0x03C0, 0x03E0], [0x03B0, 0x03B0, 0x03D0], [0x03A0, 0x03B0, 0x03C0],
    [0x03A0, 0x03A0, 0x03B0], [0x03A0, 0x03A0, 0x03B0], [0x03A0, 0x03A0, 0x03B0],
    [0x03A0, 0x03A0, 0x03B0], [0x0390, 0x03A0, 0x03A0], [0x0390, 0x0390, 0x03A0],
    [0x0390, 0x0390, 0x03A0], [0x0380, 0x0390, 0x03A0], [0x0380, 0x0380, 0x03A0],
    [0x0370, 0x0380, 0x03A0], [0x0370, 0x0380, 0x03A0], [0x0360, 0x0370, 0x0390],
    [0x0360, 0x0370, 0x0390], [0x0350, 0x0360, 0x0390], [0x0350, 0x0360, 0x0390],
    [0x0340, 0x0350, 0x0380], [0x0340, 0x0350, 0x0380], [0x0330, 0x0340, 0x0380],
    [0x0320, 0x0340, 0x0370], [0x0310, 0x0320, 0x0360], [0x0300, 0x0310, 0x0350],
    [0x02F0, 0x0300, 0x0340], [0x02F0, 0x02F0, 0x0330], [0x02F0, 0x02F0, 0x0320],
    [0x02F0, 0x02F0, 0x0310], [0x0300, 0x02F0, 0x0300], [0x0310, 0x0300, 0x02F0],
    [0x0340, 0x0320, 0x02F0], [0x0390, 0x0350, 0x02F0], [0x03E0, 0x0390, 0x0300],
    [0x0420, 0x03E0, 0x0310], [0x0460, 0x0420, 0x0330], [0x0490, 0x0450, 0x0350],
    [0x04A0, 0x04A0, 0x03C0], [0x0460, 0x0490, 0x0410], [0x0440, 0x0460, 0x0470],
    [0x0440, 0x0440, 0x04A0], [0x0520, 0x0480, 0x0460], [0x0800, 0x0630, 0x0440],
    [0x0840, 0x0840, 0x0450], [0x0840, 0x0840, 0x04E0],
];

/// ff_ac3_default_coeffs[acmod][ch][l|r] (downmix coefficient indices).
pub const DEFAULT_COEFFS: [[[u8; 2]; 5]; 8] = [
    [[2, 7], [7, 2], [0, 0], [0, 0], [0, 0]],
    [[4, 4], [0, 0], [0, 0], [0, 0], [0, 0]],
    [[2, 7], [7, 2], [0, 0], [0, 0], [0, 0]],
    [[2, 7], [5, 5], [7, 2], [0, 0], [0, 0]],
    [[2, 7], [7, 2], [6, 6], [0, 0], [0, 0]],
    [[2, 7], [5, 5], [7, 2], [8, 8], [0, 0]],
    [[2, 7], [5, 5], [7, 2], [6, 7], [7, 6]],
    [[2, 7], [5, 5], [7, 2], [6, 7], [7, 6]],
];

pub const DEFAULT_CPL_BAND_STRUCT: [u8; 18] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1,
];

/// Dynamic range table (generated): AC3_RANGE(x) for float path.
pub fn dynamic_range_tab() -> [f32; 256] {
    let mut t = [0f32; 256];
    for (i, v) in t.iter_mut().enumerate() {
        let v_i = (i >> 5) as i32 - (((i >> 7) as i32) << 3) - 5;
        *v = (2.0f32).powf(v_i as f32) * (((i & 0x1F) | 0x20) as f32);
    }
    t
}

/// Heavy compression table (generated).
pub fn heavy_dynamic_range_tab() -> [f32; 256] {
    let mut t = [0f32; 256];
    for (i, v) in t.iter_mut().enumerate() {
        let v_i = (i >> 4) as i32 - (((i >> 7) as i32) << 4) - 4;
        *v = (2.0f32).powf(v_i as f32) * (((i & 0xF) | 0x10) as f32);
    }
    t
}
