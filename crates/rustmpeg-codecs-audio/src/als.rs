//! MPEG-4 ALS (Audio Lossless Coding) decoder.
//!
//! Literal port of `libavcodec/alsdec.c` (FFmpeg release/9.1), including the
//! helper modules it depends on:
//!
//! * `libavcodec/bgmc.c` + `bgmc.h` - Block Gilbert-Moore arithmetic coder and
//!   its cumulative-frequency lookup tables (ALS BGMC mode),
//! * `libavcodec/mlz.c` + `mlz.h` - masked-LZ dictionary used by the floating
//!   point extension,
//! * `libavutil/softfloat_ieee754.h` - soft IEEE-754 single helpers for the
//!   floating point path,
//! * `libavcodec/unary.h` (`get_unary`),
//! * the ALS branch of `libavcodec/mpeg4audio.c`
//!   (`avpriv_mpeg4audio_get_config2` / `parse_config_ALS`).
//!
//! ## Bitstream shape
//!
//! Extradata is an MPEG-4 `AudioSpecificConfig` carrying an `ALSSpecificConfig`
//! (object type 36). After the MPEG-4 header the ALS fields are: `ALS\0` id,
//! sample rate, sample count, channel count, resolution/floating/msb flags,
//! frame length, RA distance/flag, adaptive order, coefficient table, LTP,
//! max order, block switching, BGMC, sub-block partition, joint stereo,
//! multi-channel coding, channel config/sort, CRC, RLS-LMS, then the
//! header/trailer sizes (and CRC) that `read_specific_config` skips.
//!
//! Each packet is one or more ALS frames; a frame is a sequence of blocks
//! (optionally block-switched) per channel: constant blocks (DC or silence)
//! or variable blocks (Rice-coded or BGMC-coded residuals plus PARCOR -> LPC
//! synthesis, optional long-term prediction, optional joint stereo and
//! multi-channel correlation).
//!
//! ## Supported
//!
//! * Integer 8/16/24/32-bit output (`s16` / `s32`, upstream interleaved
//!   formats) and the 32-bit floating point path (`flt`), all 1..=512
//!   channels.
//! * Block switching, sub-block partitioning, BGMC, joint stereo, MCC,
//!   channel sorting, long-term prediction, RA units.
//!
//! ## Limits
//!
//! * RLS-LMS prediction is rejected with `AVERROR_PATCHWELCOME`, exactly like
//!   upstream (`check_specific_config`).
//! * CRC verification is not wired: `AVCodecParameters` has no
//!   `err_recognition`, so the decoder behaves like upstream with the default
//!   `err_recognition == 0` (the CRC bits are skipped, never checked).
//! * Corrupt streams: every place where the C code would index outside a
//!   buffer (undefined behavior) is guarded here and yields a defined value
//!   (0 / an early error return) instead. Valid streams are unaffected.
//! * `max_order` is capped at 1023 (`user_max_order` like the upstream
//!   private option, default 1023).
//!
//! ## Harness notes
//!
//! `send_packet` decodes every frame contained in the packet (upstream's
//! decode loop re-feeds the unconsumed remainder of a packet until it is
//! exhausted) and queues the frames; `receive_frame` hands them out one at a
//! time.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::*;
use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// `FF_SANE_NB_CHANNELS` (libavcodec/internal.h).
const FF_SANE_NB_CHANNELS: usize = 512;

/// `RA_Flag` (alsdec.c). Only `RA_FLAG_FRAMES` is read by the decoder.
#[allow(dead_code)]
const RA_FLAG_NONE: i32 = 0;
const RA_FLAG_FRAMES: i32 = 1;
#[allow(dead_code)]
const RA_FLAG_HEADER: i32 = 2;

/// `AVERROR(EINVAL)` - what `ff_get_buffer` returns for an empty frame.
const AVERROR_EINVAL: i32 = -22;

// AudioObjectType values (libavcodec/mpeg4audio.h).
const AOT_NULL: i32 = 0;
const AOT_AAC_MAIN: i32 = 1;
const AOT_AAC_LC: i32 = 2;
const AOT_AAC_SSR: i32 = 3;
const AOT_AAC_LTP: i32 = 4;
const AOT_SBR: i32 = 5;
const AOT_ER_AAC_LC: i32 = 17;
const AOT_ER_BSAC: i32 = 22;
const AOT_ER_AAC_LD: i32 = 23;
const AOT_PS: i32 = 29;
const AOT_ESCAPE: i32 = 31;
const AOT_ALS: i32 = 36;
const AOT_ER_AAC_ELD: i32 = 39;
const AOT_USAC: i32 = 42;

/// `ff_mpeg4audio_sample_rates` (mpeg4audio.c).
const MPEG4AUDIO_SAMPLE_RATES: [i32; 16] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350, 0, 0,
    0,
];

/// `ff_mpeg4audio_channels` (mpeg4audio.c).
const MPEG4AUDIO_CHANNELS: [i32; 15] = [0, 1, 2, 3, 4, 5, 6, 8, 0, 0, 0, 7, 8, 24, 8];

// ---------------------------------------------------------------------------
// Tables (generated from the C sources; see tests at the bottom)
// ---------------------------------------------------------------------------

// PARCOR_RICE_TABLE
const PARCOR_RICE_TABLE: [[(i8, i32); 20]; 3] = [
    [(-52, 4), (-29, 5), (-31, 4), (19, 4), (-16, 4), (12, 3), (-7, 3), (9, 3), (-5, 3), (6, 3), (-4, 3), (3, 3), (-3, 2), (3, 2), (-2, 2), (3, 2), (-1, 2), (2, 2), (-1, 2), (2, 2)],
    [(-58, 3), (-42, 4), (-46, 4), (37, 5), (-36, 4), (29, 4), (-29, 4), (25, 4), (-23, 4), (20, 4), (-17, 4), (16, 4), (-12, 4), (12, 3), (-10, 4), (7, 3), (-4, 4), (3, 3), (-1, 3), (1, 3)],
    [(-59, 3), (-45, 5), (-50, 4), (38, 4), (-39, 4), (32, 4), (-30, 4), (25, 3), (-23, 3), (20, 3), (-20, 3), (16, 3), (-13, 3), (10, 3), (-7, 3), (3, 3), (0, 3), (-1, 3), (2, 3), (-1, 2)],
];
// parcor_scaled_values: 128 entries
const PARCOR_SCALED_VALUES: [i16; 128] = [
    -32767, -32759, -32743, -32719, -32687, -32647, -32599, -32543,
    -32479, -32407, -32327, -32239, -32143, -32039, -31927, -31807,
    -31679, -31543, -31399, -31247, -31087, -30919, -30743, -30559,
    -30367, -30167, -29959, -29743, -29519, -29287, -29047, -28799,
    -28543, -28279, -28007, -27727, -27439, -27143, -26839, -26527,
    -26207, -25879, -25543, -25199, -24847, -24487, -24119, -23743,
    -23359, -22967, -22567, -22159, -21743, -21319, -20887, -20447,
    -19999, -19543, -19079, -18607, -18127, -17639, -17143, -16639,
    -16127, -15607, -15079, -14543, -13999, -13447, -12887, -12319,
    -11743, -11159, -10567, -9967, -9359, -8743, -8119, -7487,
    -6847, -6199, -5543, -4879, -4207, -3527, -2839, -2143,
    -1439, -727, -7, 721, 1457, 2201, 2953, 3713,
    4481, 5257, 6041, 6833, 7633, 8441, 9257, 10081,
    10913, 11753, 12601, 13457, 14321, 15193, 16073, 16961,
    17857, 18761, 19673, 20593, 21521, 22457, 23401, 24353,
    25313, 26281, 27257, 28241, 29233, 30233, 31241, 32257,
];
const LTP_GAIN_VALUES: [[u8; 4]; 4] = [
    [0, 8, 16, 24],
    [32, 40, 48, 56],
    [64, 70, 76, 82],
    [88, 92, 96, 100],
];
const MCC_WEIGHTINGS: [i16; 32] = [
    204, 192, 179, 166, 153, 140, 128, 115,
    102, 89, 76, 64, 51, 38, 25, 12,
    0, -12, -25, -38, -51, -64, -76, -89,
    -102, -115, -128, -140, -153, -166, -179, -192,
];
const TAIL_CODE: [[u8; 6]; 16] = [
    [74, 44, 25, 13, 7, 3],
    [68, 42, 24, 13, 7, 3],
    [58, 39, 23, 13, 7, 3],
    [126, 70, 37, 19, 10, 5],
    [132, 70, 37, 20, 10, 5],
    [124, 70, 38, 20, 10, 5],
    [120, 69, 37, 20, 11, 5],
    [116, 67, 37, 20, 11, 5],
    [108, 66, 36, 20, 10, 5],
    [102, 62, 36, 20, 10, 5],
    [88, 58, 34, 19, 10, 5],
    [162, 89, 49, 25, 13, 7],
    [156, 87, 49, 26, 14, 7],
    [150, 86, 47, 26, 14, 7],
    [142, 84, 47, 26, 14, 7],
    [131, 79, 46, 26, 14, 7],
];
const CF_TABLES_1: [[u16; 129]; 3] = [
    [
        16384, 16066, 15748, 15431, 15114, 14799, 14485, 14173, 13861, 13552, 13243, 12939,
        12635, 12336, 12038, 11745, 11452, 11161, 10870, 10586, 10303, 10027, 9751, 9483,
        9215, 8953, 8692, 8440, 8189, 7946, 7704, 7472, 7240, 7008, 6776, 6554,
        6333, 6122, 5912, 5711, 5512, 5320, 5128, 4947, 4766, 4595, 4425, 4264,
        4104, 3946, 3788, 3640, 3493, 3355, 3218, 3090, 2963, 2842, 2721, 2609,
        2498, 2395, 2292, 2196, 2100, 2004, 1908, 1820, 1732, 1651, 1570, 1497,
        1424, 1355, 1287, 1223, 1161, 1100, 1044, 988, 938, 888, 839, 790,
        746, 702, 662, 623, 588, 553, 520, 488, 459, 431, 405, 380,
        357, 334, 311, 288, 268, 248, 230, 213, 197, 182, 168, 154,
        142, 130, 119, 108, 99, 90, 81, 72, 64, 56, 49, 42,
        36, 30, 25, 20, 15, 11, 7, 3, 0,
    ],
    [
        16384, 16080, 15776, 15473, 15170, 14868, 14567, 14268, 13970, 13674, 13378, 13086,
        12794, 12505, 12218, 11936, 11654, 11373, 11092, 10818, 10544, 10276, 10008, 9749,
        9490, 9236, 8982, 8737, 8492, 8256, 8020, 7792, 7564, 7336, 7108, 6888,
        6669, 6459, 6249, 6050, 5852, 5660, 5468, 5286, 5104, 4931, 4760, 4598,
        4436, 4275, 4115, 3965, 3816, 3674, 3534, 3403, 3272, 3147, 3023, 2907,
        2792, 2684, 2577, 2476, 2375, 2274, 2173, 2079, 1986, 1897, 1810, 1724,
        1645, 1567, 1493, 1419, 1351, 1284, 1222, 1161, 1105, 1050, 995, 941,
        891, 842, 797, 753, 713, 673, 636, 599, 566, 533, 503, 473,
        446, 419, 392, 365, 340, 316, 294, 272, 253, 234, 216, 199,
        184, 169, 155, 142, 130, 118, 106, 95, 85, 75, 66, 57,
        49, 41, 34, 27, 21, 15, 10, 5, 0,
    ],
    [
        16384, 16092, 15801, 15510, 15219, 14930, 14641, 14355, 14069, 13785, 13501, 13219,
        12938, 12661, 12384, 12112, 11841, 11571, 11301, 11037, 10773, 10514, 10256, 10005,
        9754, 9508, 9263, 9025, 8787, 8557, 8327, 8103, 7879, 7655, 7431, 7215,
        7000, 6792, 6585, 6387, 6190, 5998, 5807, 5625, 5445, 5272, 5100, 4937,
        4774, 4613, 4452, 4301, 4150, 4007, 3865, 3731, 3597, 3469, 3341, 3218,
        3099, 2981, 2869, 2758, 2652, 2546, 2440, 2334, 2234, 2134, 2041, 1949,
        1864, 1779, 1699, 1620, 1547, 1474, 1407, 1340, 1278, 1217, 1157, 1097,
        1043, 989, 940, 891, 846, 801, 759, 718, 680, 643, 609, 575,
        543, 511, 479, 447, 418, 389, 363, 337, 314, 291, 270, 249,
        230, 212, 195, 179, 164, 149, 135, 121, 108, 96, 85, 74,
        64, 54, 45, 36, 28, 20, 13, 6, 0,
    ],
];
const CF_TABLES_2: [[u16; 193]; 8] = [
    [
        16384, 16104, 15825, 15546, 15268, 14991, 14714, 14439, 14164, 13891, 13620, 13350,
        13081, 12815, 12549, 12287, 12025, 11765, 11505, 11250, 10996, 10746, 10497, 10254,
        10011, 9772, 9534, 9303, 9072, 8848, 8624, 8406, 8188, 7970, 7752, 7539,
        7327, 7123, 6919, 6724, 6529, 6339, 6150, 5970, 5790, 5618, 5446, 5282,
        5119, 4957, 4795, 4642, 4490, 4345, 4201, 4065, 3929, 3798, 3669, 3547,
        3425, 3310, 3196, 3086, 2976, 2866, 2756, 2650, 2545, 2447, 2350, 2260,
        2170, 2085, 2000, 1921, 1843, 1770, 1698, 1632, 1566, 1501, 1436, 1376,
        1316, 1261, 1207, 1157, 1108, 1061, 1015, 973, 931, 893, 855, 819,
        783, 747, 711, 677, 644, 614, 584, 557, 530, 505, 480, 458,
        436, 416, 396, 378, 360, 343, 326, 310, 295, 281, 267, 255,
        243, 232, 221, 211, 201, 192, 183, 174, 166, 158, 150, 142,
        134, 126, 119, 112, 106, 100, 95, 90, 85, 80, 76, 72,
        69, 66, 63, 60, 57, 54, 51, 48, 46, 44, 42, 40,
        38, 36, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25,
        24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13,
        12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
        0,
    ],
    [
        16384, 16116, 15849, 15582, 15316, 15050, 14785, 14521, 14257, 13995, 13734, 13476,
        13218, 12963, 12708, 12457, 12206, 11956, 11706, 11460, 11215, 10975, 10735, 10500,
        10265, 10034, 9803, 9579, 9355, 9136, 8917, 8703, 8489, 8275, 8061, 7853,
        7645, 7444, 7244, 7051, 6858, 6671, 6484, 6305, 6127, 5956, 5785, 5622,
        5459, 5298, 5137, 4983, 4830, 4684, 4539, 4401, 4263, 4131, 3999, 3874,
        3750, 3632, 3515, 3401, 3287, 3173, 3059, 2949, 2840, 2737, 2635, 2539,
        2444, 2354, 2264, 2181, 2098, 2020, 1943, 1872, 1801, 1731, 1661, 1596,
        1532, 1472, 1412, 1357, 1303, 1251, 1200, 1153, 1106, 1063, 1020, 979,
        938, 897, 856, 818, 780, 746, 712, 681, 650, 621, 592, 566,
        540, 517, 494, 473, 452, 431, 410, 391, 373, 356, 340, 325,
        310, 296, 282, 270, 258, 247, 236, 225, 214, 203, 192, 182,
        172, 162, 153, 144, 136, 128, 121, 114, 108, 102, 97, 92,
        87, 82, 77, 73, 69, 65, 62, 59, 56, 53, 50, 47,
        45, 43, 41, 39, 37, 35, 33, 31, 29, 27, 26, 25,
        24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13,
        12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
        0,
    ],
    [
        16384, 16128, 15872, 15617, 15362, 15107, 14853, 14600, 14347, 14096, 13846, 13597,
        13350, 13105, 12860, 12618, 12376, 12135, 11894, 11657, 11421, 11189, 10957, 10730,
        10503, 10279, 10056, 9838, 9620, 9407, 9195, 8987, 8779, 8571, 8363, 8159,
        7955, 7758, 7561, 7371, 7182, 6997, 6812, 6635, 6459, 6289, 6120, 5957,
        5795, 5634, 5473, 5319, 5165, 5018, 4871, 4732, 4593, 4458, 4324, 4197,
        4071, 3951, 3831, 3714, 3597, 3480, 3363, 3250, 3138, 3032, 2927, 2828,
        2729, 2635, 2541, 2453, 2366, 2284, 2202, 2126, 2050, 1975, 1900, 1830,
        1761, 1697, 1633, 1574, 1515, 1459, 1403, 1351, 1300, 1252, 1205, 1160,
        1115, 1070, 1025, 982, 939, 899, 860, 824, 789, 756, 723, 693,
        663, 636, 609, 584, 559, 535, 511, 489, 467, 447, 427, 409,
        391, 374, 358, 343, 328, 313, 300, 287, 274, 261, 248, 235,
        223, 211, 200, 189, 179, 169, 160, 151, 143, 135, 128, 121,
        115, 109, 103, 97, 92, 87, 82, 77, 73, 69, 65, 61,
        58, 55, 52, 49, 46, 43, 40, 37, 35, 33, 31, 29,
        27, 25, 23, 21, 20, 19, 18, 17, 16, 15, 14, 13,
        12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
        0,
    ],
    [
        16384, 16139, 15894, 15649, 15405, 15162, 14919, 14677, 14435, 14195, 13955, 13717,
        13479, 13243, 13008, 12775, 12542, 12310, 12079, 11851, 11623, 11399, 11176, 10956,
        10737, 10521, 10305, 10094, 9883, 9677, 9471, 9268, 9065, 8862, 8659, 8459,
        8260, 8067, 7874, 7688, 7502, 7321, 7140, 6965, 6790, 6621, 6452, 6290,
        6128, 5968, 5808, 5655, 5503, 5356, 5209, 5069, 4929, 4794, 4660, 4532,
        4404, 4282, 4160, 4041, 3922, 3803, 3684, 3568, 3452, 3343, 3234, 3131,
        3029, 2931, 2833, 2741, 2649, 2563, 2477, 2396, 2316, 2236, 2157, 2083,
        2009, 1940, 1871, 1807, 1743, 1683, 1623, 1567, 1511, 1459, 1407, 1357,
        1307, 1257, 1207, 1159, 1111, 1067, 1023, 983, 943, 905, 868, 834,
        800, 769, 738, 709, 681, 653, 625, 600, 575, 552, 529, 508,
        487, 466, 447, 428, 410, 392, 376, 360, 344, 328, 313, 298,
        283, 268, 255, 242, 230, 218, 207, 196, 186, 176, 167, 158,
        150, 142, 135, 128, 121, 114, 108, 102, 97, 92, 87, 82,
        78, 74, 70, 66, 62, 58, 54, 50, 47, 44, 41, 38,
        35, 32, 30, 28, 26, 24, 22, 20, 18, 16, 14, 13,
        12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
        0,
    ],
    [
        16384, 16149, 15915, 15681, 15447, 15214, 14981, 14749, 14517, 14286, 14055, 13827,
        13599, 13373, 13147, 12923, 12699, 12476, 12253, 12034, 11815, 11599, 11383, 11171,
        10959, 10750, 10541, 10337, 10133, 9933, 9733, 9536, 9339, 9142, 8945, 8751,
        8557, 8369, 8181, 7998, 7816, 7638, 7460, 7288, 7116, 6950, 6785, 6625,
        6465, 6306, 6147, 5995, 5843, 5697, 5551, 5411, 5271, 5135, 5000, 4871,
        4742, 4618, 4495, 4374, 4253, 4132, 4011, 3893, 3775, 3663, 3552, 3446,
        3340, 3239, 3138, 3043, 2948, 2858, 2768, 2684, 2600, 2516, 2433, 2355,
        2278, 2205, 2133, 2065, 1997, 1932, 1867, 1807, 1747, 1690, 1634, 1580,
        1526, 1472, 1418, 1366, 1314, 1266, 1218, 1174, 1130, 1088, 1047, 1009,
        971, 936, 901, 868, 836, 804, 772, 743, 714, 685, 658, 631,
        606, 582, 559, 536, 515, 494, 475, 456, 437, 418, 399, 380,
        362, 344, 328, 312, 297, 283, 270, 257, 245, 233, 222, 211,
        201, 191, 181, 172, 163, 155, 147, 139, 132, 125, 119, 113,
        107, 101, 96, 91, 86, 81, 76, 71, 66, 62, 58, 54,
        50, 46, 43, 40, 37, 34, 31, 28, 26, 24, 22, 20,
        18, 16, 14, 12, 10, 8, 6, 5, 4, 3, 2, 1,
        0,
    ],
    [
        16384, 16159, 15934, 15709, 15485, 15261, 15038, 14816, 14594, 14373, 14152, 13933,
        13714, 13497, 13280, 13065, 12850, 12636, 12422, 12211, 12000, 11791, 11583, 11378,
        11173, 10971, 10769, 10571, 10373, 10179, 9985, 9793, 9601, 9409, 9217, 9029,
        8842, 8658, 8475, 8297, 8120, 7946, 7773, 7604, 7435, 7271, 7108, 6950,
        6792, 6634, 6477, 6326, 6175, 6029, 5883, 5742, 5602, 5466, 5330, 5199,
        5068, 4943, 4818, 4696, 4574, 4452, 4330, 4211, 4093, 3979, 3866, 3759,
        3652, 3549, 3446, 3348, 3250, 3157, 3065, 2977, 2889, 2802, 2716, 2634,
        2553, 2476, 2399, 2326, 2254, 2185, 2117, 2052, 1987, 1926, 1866, 1808,
        1750, 1692, 1634, 1578, 1522, 1470, 1418, 1369, 1321, 1275, 1229, 1187,
        1145, 1105, 1066, 1027, 991, 955, 919, 883, 850, 817, 786, 756,
        728, 700, 674, 648, 624, 600, 578, 556, 534, 512, 490, 468,
        447, 426, 407, 388, 371, 354, 338, 322, 307, 293, 280, 267,
        255, 243, 231, 219, 209, 199, 189, 179, 170, 161, 153, 145,
        138, 131, 124, 117, 111, 105, 99, 93, 87, 81, 76, 71,
        66, 61, 57, 53, 49, 45, 42, 39, 36, 33, 30, 27,
        24, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1,
        0,
    ],
    [
        16384, 16169, 15954, 15739, 15524, 15310, 15096, 14883, 14670, 14458, 14246, 14035,
        13824, 13614, 13405, 13198, 12991, 12785, 12579, 12376, 12173, 11972, 11772, 11574,
        11377, 11182, 10987, 10795, 10603, 10414, 10226, 10040, 9854, 9668, 9482, 9299,
        9116, 8937, 8759, 8585, 8411, 8241, 8071, 7906, 7741, 7580, 7419, 7263,
        7107, 6952, 6797, 6647, 6497, 6353, 6209, 6070, 5931, 5796, 5661, 5531,
        5401, 5275, 5150, 5027, 4904, 4781, 4658, 4538, 4419, 4304, 4190, 4081,
        3972, 3867, 3762, 3662, 3562, 3467, 3372, 3281, 3191, 3101, 3012, 2928,
        2844, 2764, 2684, 2608, 2533, 2460, 2387, 2318, 2250, 2185, 2121, 2059,
        1997, 1935, 1873, 1813, 1754, 1698, 1642, 1588, 1535, 1483, 1433, 1384,
        1338, 1292, 1249, 1206, 1165, 1125, 1085, 1045, 1008, 971, 937, 903,
        871, 840, 810, 780, 752, 724, 698, 672, 647, 622, 597, 572,
        548, 524, 502, 480, 460, 440, 421, 403, 386, 369, 353, 337,
        323, 309, 295, 281, 268, 255, 243, 231, 220, 209, 199, 189,
        180, 171, 163, 155, 147, 139, 131, 123, 116, 109, 102, 95,
        89, 83, 77, 72, 67, 62, 57, 52, 48, 44, 40, 36,
        32, 28, 25, 22, 19, 16, 13, 10, 8, 6, 4, 2,
        0,
    ],
    [
        16384, 16177, 15970, 15764, 15558, 15353, 15148, 14944, 14740, 14537, 14334, 14132,
        13930, 13729, 13529, 13330, 13131, 12933, 12735, 12539, 12343, 12150, 11957, 11766,
        11576, 11388, 11200, 11015, 10830, 10647, 10465, 10285, 10105, 9925, 9745, 9568,
        9391, 9218, 9045, 8876, 8707, 8541, 8375, 8213, 8051, 7894, 7737, 7583,
        7429, 7277, 7125, 6977, 6830, 6687, 6544, 6406, 6268, 6133, 5998, 5868,
        5738, 5612, 5487, 5364, 5241, 5118, 4995, 4875, 4755, 4640, 4525, 4414,
        4304, 4198, 4092, 3990, 3888, 3790, 3693, 3600, 3507, 3415, 3323, 3235,
        3147, 3064, 2981, 2902, 2823, 2746, 2670, 2594, 2522, 2450, 2382, 2314,
        2248, 2182, 2116, 2050, 1987, 1924, 1864, 1804, 1748, 1692, 1638, 1585,
        1534, 1484, 1437, 1390, 1346, 1302, 1258, 1215, 1174, 1133, 1095, 1057,
        1021, 986, 952, 918, 887, 856, 827, 798, 770, 742, 714, 686,
        659, 632, 607, 582, 559, 536, 514, 492, 472, 452, 433, 415,
        398, 381, 364, 348, 333, 318, 304, 290, 277, 264, 252, 240,
        229, 218, 208, 198, 188, 178, 168, 158, 149, 140, 132, 124,
        116, 108, 101, 94, 87, 81, 75, 69, 64, 59, 54, 49,
        44, 39, 35, 31, 27, 23, 19, 15, 12, 9, 6, 3,
        0,
    ],
];
const CF_TABLES_3: [[u16; 257]; 5] = [
    [
        16384, 16187, 15990, 15793, 15597, 15401, 15205, 15009, 14813, 14618, 14423, 14230,
        14037, 13845, 13653, 13463, 13273, 13083, 12894, 12706, 12518, 12332, 12146, 11962,
        11778, 11597, 11416, 11237, 11059, 10882, 10706, 10532, 10358, 10184, 10010, 9838,
        9666, 9497, 9328, 9163, 8999, 8837, 8675, 8517, 8359, 8205, 8051, 7901,
        7751, 7602, 7453, 7308, 7163, 7022, 6882, 6745, 6609, 6476, 6343, 6214,
        6085, 5960, 5835, 5712, 5589, 5466, 5343, 5223, 5103, 4987, 4872, 4761,
        4650, 4542, 4435, 4332, 4229, 4130, 4031, 3936, 3841, 3747, 3653, 3563,
        3473, 3387, 3302, 3220, 3138, 3059, 2980, 2905, 2830, 2759, 2688, 2619,
        2550, 2481, 2412, 2345, 2278, 2215, 2152, 2092, 2032, 1974, 1917, 1863,
        1809, 1758, 1707, 1659, 1611, 1564, 1517, 1473, 1429, 1387, 1346, 1307,
        1268, 1230, 1193, 1158, 1123, 1090, 1058, 1026, 994, 962, 930, 899,
        869, 841, 813, 786, 760, 735, 710, 687, 664, 643, 622, 602,
        582, 562, 543, 525, 507, 490, 473, 457, 442, 427, 412, 398,
        385, 373, 361, 349, 337, 325, 313, 301, 290, 279, 269, 259,
        249, 240, 231, 222, 214, 206, 199, 192, 185, 178, 171, 165,
        159, 153, 148, 143, 138, 133, 128, 123, 119, 115, 111, 107,
        103, 99, 95, 91, 87, 83, 80, 77, 74, 71, 68, 65,
        63, 61, 59, 57, 55, 53, 51, 49, 47, 45, 43, 41,
        40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29,
        28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
        16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5,
        4, 3, 2, 1, 0,
    ],
    [
        16384, 16195, 16006, 15817, 15629, 15441, 15253, 15065, 14878, 14692, 14506, 14321,
        14136, 13952, 13768, 13585, 13402, 13219, 13037, 12857, 12677, 12499, 12321, 12144,
        11967, 11792, 11617, 11444, 11271, 11100, 10930, 10762, 10594, 10426, 10258, 10091,
        9925, 9761, 9598, 9438, 9278, 9120, 8963, 8809, 8655, 8504, 8354, 8207,
        8060, 7914, 7769, 7627, 7485, 7347, 7209, 7074, 6939, 6807, 6676, 6548,
        6420, 6296, 6172, 6050, 5928, 5806, 5684, 5564, 5444, 5328, 5212, 5100,
        4988, 4879, 4771, 4667, 4563, 4462, 4362, 4265, 4169, 4073, 3978, 3886,
        3795, 3707, 3619, 3535, 3451, 3369, 3288, 3210, 3133, 3059, 2985, 2913,
        2841, 2769, 2697, 2627, 2557, 2490, 2424, 2360, 2297, 2237, 2177, 2119,
        2062, 2007, 1953, 1901, 1849, 1798, 1748, 1700, 1652, 1607, 1562, 1519,
        1476, 1435, 1394, 1355, 1317, 1281, 1245, 1210, 1175, 1140, 1105, 1071,
        1037, 1005, 973, 943, 913, 885, 857, 830, 804, 779, 754, 731,
        708, 685, 663, 642, 621, 601, 581, 563, 545, 528, 511, 495,
        479, 463, 448, 433, 419, 405, 391, 377, 364, 351, 338, 326,
        314, 302, 291, 280, 270, 260, 251, 242, 234, 226, 218, 210,
        202, 195, 188, 181, 174, 168, 162, 156, 150, 144, 139, 134,
        129, 124, 119, 114, 109, 104, 100, 96, 92, 88, 84, 80,
        77, 74, 71, 68, 65, 62, 59, 56, 54, 52, 50, 48,
        46, 44, 42, 40, 38, 36, 34, 33, 32, 31, 30, 29,
        28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
        16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5,
        4, 3, 2, 1, 0,
    ],
    [
        16384, 16203, 16022, 15842, 15662, 15482, 15302, 15122, 14942, 14763, 14584, 14406,
        14228, 14051, 13874, 13698, 13522, 13347, 13172, 12998, 12824, 12652, 12480, 12310,
        12140, 11971, 11803, 11637, 11471, 11307, 11143, 10980, 10817, 10654, 10491, 10330,
        10169, 10011, 9853, 9697, 9542, 9389, 9236, 9086, 8936, 8789, 8642, 8498,
        8355, 8212, 8070, 7931, 7792, 7656, 7520, 7388, 7256, 7126, 6996, 6870,
        6744, 6621, 6498, 6377, 6256, 6135, 6014, 5895, 5776, 5660, 5545, 5433,
        5321, 5212, 5104, 4999, 4895, 4793, 4692, 4594, 4496, 4400, 4304, 4211,
        4118, 4028, 3939, 3853, 3767, 3684, 3601, 3521, 3441, 3364, 3287, 3212,
        3137, 3062, 2987, 2915, 2843, 2773, 2704, 2638, 2572, 2508, 2445, 2384,
        2324, 2266, 2208, 2153, 2098, 2044, 1990, 1939, 1888, 1839, 1791, 1745,
        1699, 1655, 1611, 1569, 1527, 1487, 1448, 1409, 1370, 1331, 1292, 1255,
        1218, 1183, 1148, 1115, 1082, 1051, 1020, 990, 960, 932, 904, 878,
        852, 826, 801, 777, 753, 731, 709, 687, 666, 645, 625, 605,
        586, 567, 550, 533, 516, 499, 482, 465, 449, 433, 418, 403,
        389, 375, 362, 349, 337, 325, 314, 303, 293, 283, 273, 263,
        254, 245, 236, 227, 219, 211, 204, 197, 190, 183, 177, 171,
        165, 159, 153, 147, 141, 135, 130, 125, 120, 115, 110, 105,
        101, 97, 93, 89, 85, 81, 77, 74, 71, 68, 65, 62,
        59, 56, 53, 51, 49, 47, 45, 43, 41, 39, 37, 35,
        33, 31, 29, 27, 25, 23, 22, 21, 20, 19, 18, 17,
        16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5,
        4, 3, 2, 1, 0,
    ],
    [
        16384, 16210, 16036, 15863, 15690, 15517, 15344, 15172, 15000, 14828, 14656, 14485,
        14314, 14145, 13976, 13808, 13640, 13472, 13304, 13137, 12970, 12804, 12639, 12475,
        12312, 12149, 11987, 11827, 11667, 11508, 11349, 11192, 11035, 10878, 10721, 10565,
        10410, 10257, 10104, 9953, 9802, 9654, 9506, 9359, 9213, 9070, 8927, 8787,
        8647, 8508, 8369, 8233, 8097, 7964, 7831, 7700, 7570, 7442, 7315, 7190,
        7065, 6943, 6821, 6701, 6581, 6461, 6341, 6223, 6105, 5990, 5876, 5764,
        5653, 5545, 5437, 5331, 5226, 5124, 5022, 4924, 4826, 4729, 4632, 4538,
        4444, 4353, 4262, 4174, 4087, 4002, 3917, 3835, 3753, 3674, 3595, 3518,
        3441, 3364, 3287, 3212, 3138, 3066, 2995, 2926, 2858, 2792, 2726, 2662,
        2599, 2538, 2478, 2420, 2362, 2305, 2249, 2195, 2141, 2089, 2037, 1988,
        1939, 1891, 1844, 1799, 1754, 1711, 1668, 1626, 1584, 1542, 1500, 1459,
        1418, 1380, 1342, 1305, 1269, 1234, 1199, 1166, 1133, 1102, 1071, 1041,
        1012, 983, 954, 926, 899, 872, 847, 822, 798, 774, 751, 728,
        707, 686, 666, 646, 627, 608, 589, 570, 552, 534, 517, 500,
        484, 468, 453, 438, 424, 410, 397, 384, 372, 360, 348, 336,
        325, 314, 303, 293, 283, 273, 264, 255, 246, 237, 229, 221,
        213, 205, 197, 189, 181, 174, 167, 160, 154, 148, 142, 136,
        131, 126, 121, 116, 111, 106, 101, 97, 93, 89, 85, 81,
        77, 73, 70, 67, 64, 61, 58, 55, 52, 49, 46, 43,
        40, 37, 35, 33, 31, 29, 27, 25, 23, 21, 19, 17,
        16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5,
        4, 3, 2, 1, 0,
    ],
    [
        16384, 16218, 16052, 15886, 15720, 15554, 15389, 15224, 15059, 14895, 14731, 14567,
        14403, 14240, 14077, 13915, 13753, 13591, 13429, 13269, 13109, 12950, 12791, 12633,
        12476, 12320, 12164, 12009, 11854, 11701, 11548, 11396, 11244, 11092, 10940, 10790,
        10640, 10492, 10344, 10198, 10052, 9908, 9764, 9622, 9481, 9342, 9203, 9066,
        8929, 8793, 8657, 8524, 8391, 8261, 8131, 8003, 7875, 7749, 7624, 7502,
        7380, 7260, 7140, 7022, 6904, 6786, 6668, 6551, 6435, 6322, 6209, 6099,
        5989, 5881, 5773, 5668, 5563, 5461, 5359, 5260, 5161, 5063, 4965, 4871,
        4777, 4686, 4595, 4506, 4417, 4331, 4245, 4162, 4079, 3999, 3919, 3841,
        3763, 3685, 3607, 3530, 3454, 3380, 3307, 3236, 3166, 3097, 3029, 2963,
        2897, 2834, 2771, 2710, 2650, 2591, 2532, 2475, 2418, 2363, 2309, 2257,
        2205, 2155, 2105, 2057, 2009, 1963, 1918, 1873, 1828, 1783, 1738, 1694,
        1650, 1607, 1565, 1524, 1484, 1445, 1407, 1369, 1333, 1297, 1263, 1229,
        1197, 1165, 1134, 1103, 1073, 1043, 1015, 987, 960, 933, 907, 882,
        858, 834, 811, 788, 766, 744, 722, 700, 679, 658, 638, 618,
        599, 581, 563, 545, 528, 511, 495, 480, 465, 451, 437, 423,
        410, 397, 384, 372, 360, 348, 337, 326, 315, 305, 295, 285,
        275, 265, 255, 245, 236, 227, 219, 211, 203, 195, 188, 181,
        174, 167, 161, 155, 149, 143, 137, 131, 126, 121, 116, 111,
        106, 101, 97, 93, 89, 85, 81, 77, 73, 69, 65, 61,
        58, 55, 52, 49, 46, 43, 40, 37, 34, 32, 30, 28,
        26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 5,
        4, 3, 2, 1, 0,
    ],
];
// ---------------------------------------------------------------------------
// MPEG-4 AudioSpecificConfig (libavcodec/mpeg4audio.c)
// ---------------------------------------------------------------------------

/// `MPEG4AudioConfig` (libavcodec/mpeg4audio.h).
#[derive(Debug, Clone, Copy, Default)]
struct Mpeg4AudioConfig {
    object_type: i32,
    sampling_index: i32,
    sample_rate: i32,
    chan_config: i32,
    sbr: i32,
    ext_object_type: i32,
    ext_sampling_index: i32,
    ext_sample_rate: i32,
    ext_chan_config: i32,
    channels: i32,
    ps: i32,
    frame_length_short: i32,
    frame_length: i32,
}

fn get_object_type(gb: &mut GetBitContext) -> i32 {
    let object_type = gb.get_bits(5) as i32;
    if object_type == AOT_ESCAPE {
        32 + gb.get_bits(6) as i32
    } else {
        object_type
    }
}

fn get_sample_rate(gb: &mut GetBitContext, index: &mut i32) -> i32 {
    *index = gb.get_bits(4) as i32;
    if *index == 0x0f {
        gb.get_bits(24) as i32
    } else {
        MPEG4AUDIO_SAMPLE_RATES[*index as usize]
    }
}

/// `parse_config_ALS`.
fn parse_config_als(gb: &mut GetBitContext, c: &mut Mpeg4AudioConfig) -> Result<(), i32> {
    if gb.bits_left() < 112 {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.get_bits_long(32) != 0x414C_5300 {
        // MKBETAG('A','L','S','\0')
        return Err(AVERROR_INVALIDDATA);
    }
    // override AudioSpecificConfig channel configuration and sample rate
    // which are buggy in old ALS conformance files
    c.sample_rate = gb.get_bits_long(32) as i32;
    if c.sample_rate <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    gb.skip_bits_long(32); // skip number of samples
    c.chan_config = 0;
    c.channels = gb.get_bits(16) as i32 + 1;
    Ok(())
}

/// `ff_mpeg4audio_get_config_gb`: parse an AudioSpecificConfig from `gb`.
/// Returns the config and the specific-config bit index offset.
fn mpeg4audio_get_config_gb(
    gb: &mut GetBitContext,
    sync_extension: bool,
) -> Result<(Mpeg4AudioConfig, i32), i32> {
    let start_bit_index = gb.get_bits_count();
    let mut c = Mpeg4AudioConfig::default();
    c.object_type = get_object_type(gb);
    c.sample_rate = get_sample_rate(gb, &mut c.sampling_index);
    c.chan_config = gb.get_bits(4) as i32;
    if (c.chan_config as usize) < MPEG4AUDIO_CHANNELS.len() {
        c.channels = MPEG4AUDIO_CHANNELS[c.chan_config as usize];
    } else {
        return Err(AVERROR_INVALIDDATA);
    }
    c.sbr = -1;
    c.ps = -1;
    if c.object_type == AOT_SBR
        || (c.object_type == AOT_PS
            && !((gb.show_bits(3) & 0x03) != 0 && !((gb.show_bits(9) & 0x3F) != 0)))
    {
        // check for W6132 Annex YYYY draft MP3onMP4
        if c.object_type == AOT_PS {
            c.ps = 1;
        }
        c.ext_object_type = AOT_SBR;
        c.sbr = 1;
        c.ext_sample_rate = get_sample_rate(gb, &mut c.ext_sampling_index);
        c.object_type = get_object_type(gb);
        if c.object_type == AOT_ER_BSAC {
            c.ext_chan_config = gb.get_bits(4) as i32;
        }
    } else {
        c.ext_object_type = AOT_NULL;
        c.ext_sample_rate = 0;
    }
    let mut specific_config_bitindex = gb.get_bits_count();

    if c.object_type == AOT_ALS {
        gb.skip_bits(5);
        if gb.show_bits(24) != 0x0041_4C53 {
            // MKBETAG('\0','A','L','S')
            gb.skip_bits(24);
        }
        specific_config_bitindex = gb.get_bits_count();
        parse_config_als(gb, &mut c)?;
    }
    match c.object_type {
        AOT_AAC_MAIN | AOT_AAC_LC | AOT_AAC_SSR | AOT_AAC_LTP | AOT_ER_AAC_LC => {
            c.frame_length_short = gb.get_bits1() as i32;
            c.frame_length = if c.frame_length_short != 0 { 960 } else { 1024 };
        }
        AOT_ER_AAC_LD | AOT_ER_AAC_ELD => {
            c.frame_length_short = gb.get_bits1() as i32;
            c.frame_length = if c.frame_length_short != 0 { 480 } else { 512 };
        }
        AOT_USAC => {
            if gb.get_bits(5) == 0x1f {
                gb.skip_bits(24); // usacSamplingFrequency
            }
            let core_sbr_frame_len_idx = gb.get_bits(3);
            c.frame_length_short =
                i32::from(core_sbr_frame_len_idx == 0 || core_sbr_frame_len_idx == 2);
            let sbr_ratio = match core_sbr_frame_len_idx {
                2 => 2,
                3 => 3,
                4 => 1,
                _ => 0,
            };
            let (ratio_mult, ratio_dec) = match sbr_ratio {
                2 => (8, 3),
                3 => (2, 1),
                4 => (4, 1),
                _ => (1, 1),
            };
            let frame_length = if c.frame_length_short != 0 { 768 } else { 1024 };
            c.frame_length = (frame_length * ratio_mult) / ratio_dec;
        }
        _ => {}
    }

    if c.ext_object_type != AOT_SBR && sync_extension {
        while gb.bits_left() > 15 {
            if gb.show_bits(11) == 0x2b7 {
                // sync extension
                gb.get_bits(11);
                c.ext_object_type = get_object_type(gb);
                if c.ext_object_type == AOT_SBR {
                    c.sbr = gb.get_bits1() as i32;
                    if c.sbr == 1 {
                        c.ext_sample_rate = get_sample_rate(gb, &mut c.ext_sampling_index);
                        if c.ext_sample_rate == c.sample_rate {
                            c.sbr = -1;
                        }
                    }
                }
                if gb.bits_left() > 11 && gb.get_bits(11) == 0x548 {
                    c.ps = gb.get_bits1() as i32;
                }
                break;
            } else {
                gb.get_bits1(); // skip 1 bit
            }
        }
    }

    // PS requires SBR
    if c.sbr == 0 {
        c.ps = 0;
    }
    // Limit implicit PS to the HE-AACv2 Profile
    if (c.ps == -1 && c.object_type != AOT_AAC_LC) || (c.channels & !0x01) != 0 {
        c.ps = 0;
    }

    Ok((c, specific_config_bitindex - start_bit_index))
}

/// `avpriv_mpeg4audio_get_config2`.
fn mpeg4audio_get_config(
    buf: &[u8],
    sync_extension: bool,
) -> Result<(Mpeg4AudioConfig, i32), i32> {
    if buf.is_empty() {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut gb = GetBitContext::init_get_bits(buf);
    mpeg4audio_get_config_gb(&mut gb, sync_extension)
}

// ---------------------------------------------------------------------------
// Soft IEEE-754 single (libavutil/softfloat_ieee754.h)
// ---------------------------------------------------------------------------

const EXP_BIAS: i32 = 127;
const MANT_BITS: u32 = 23;

/// `SoftFloat_IEEE754`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SoftFloat {
    sign: i32,
    mant: u64,
    exp: i32,
}

/// `FLOAT_0`.
const FLOAT_0: SoftFloat = SoftFloat { sign: 0, mant: 0, exp: -126 };
/// `FLOAT_1`.
const FLOAT_1: SoftFloat = SoftFloat { sign: 0, mant: 0, exp: 0 };

/// `av_normalize_sf_ieee754`.
fn sf_normalize(mut sf: SoftFloat) -> SoftFloat {
    while sf.mant >= 0x100_0000 {
        sf.exp = sf.exp.wrapping_add(1);
        sf.mant >>= 1;
    }
    sf.mant &= 0x007f_ffff;
    sf
}

/// `av_int2sf_ieee754`.
fn sf_int2(n: i64, e: i32) -> SoftFloat {
    let mut n = n;
    let mut sign = 0;
    if n < 0 {
        sign = 1;
        n = n.wrapping_neg();
    }
    sf_normalize(SoftFloat { sign, mant: (n as u64) << MANT_BITS, exp: e })
}

/// `av_bits2sf_ieee754`.
fn sf_bits(n: u32) -> SoftFloat {
    SoftFloat {
        sign: ((n & 0x8000_0000) >> 31) as i32,
        mant: u64::from(n & 0x007f_ffff),
        exp: ((n & 0x7f80_0000) >> 23) as u8 as i8 as i32,
    }
}

/// `av_div_sf_ieee754`.
fn sf_div(a: SoftFloat, b: SoftFloat) -> SoftFloat {
    let a = sf_normalize(a);
    let b = sf_normalize(b);
    let sign = a.sign ^ b.sign;
    let mant = ((((a.mant | 0x0080_0000) << MANT_BITS) / (b.mant | 0x0080_0000)) as i32) as u64;
    let exp = a.exp.wrapping_sub(b.exp);
    sf_normalize(SoftFloat { sign, mant, exp })
}

/// `av_cmp_sf_ieee754`: 1 if equal, 0 otherwise.
fn sf_cmp(a: SoftFloat, b: SoftFloat) -> bool {
    let a = sf_normalize(a);
    let b = sf_normalize(b);
    a.sign == b.sign && a.mant == b.mant && a.exp == b.exp
}

/// `multiply` (alsdec.c): soft-float multiply with the decoder's rounding.
fn sf_multiply(a: SoftFloat, b: SoftFloat) -> SoftFloat {
    let sign = a.sign ^ b.sign;
    let mut mantissa_temp = a.mant.wrapping_mul(b.mant);
    let mut mask_64: u64 = 1 << 47;
    let mut bit_count = 48i32;

    if mantissa_temp == 0 {
        return FLOAT_0;
    }

    // count the valid bit count
    while (mantissa_temp & mask_64) == 0 && mask_64 != 0 {
        bit_count -= 1;
        mask_64 >>= 1;
    }

    // round off
    let cutoff_bit_count = bit_count - 24;
    if cutoff_bit_count > 0 {
        let last_2_bits = ((mantissa_temp as u32) >> (cutoff_bit_count - 1)) & 0x3;
        if last_2_bits == 0x3
            || (last_2_bits == 0x1
                && ((mantissa_temp as u32) & ((1u32 << (cutoff_bit_count - 1)) - 1)) != 0)
        {
            mantissa_temp = mantissa_temp.wrapping_add(1u64 << cutoff_bit_count);
        }
    }

    let mut mantissa: u32 = if cutoff_bit_count >= 0 {
        (mantissa_temp >> cutoff_bit_count) as u32
    } else {
        (mantissa_temp << (-cutoff_bit_count) as u32) as u32
    };

    // need one more shift?
    if mantissa & 0x0100_0000 != 0 {
        bit_count += 1;
        mantissa >>= 1;
    }

    let mut return_val: u32 = if sign == 0 { 0x8000_0000 } else { 0 };
    return_val |= ((av_clip(
        a.exp.wrapping_add(b.exp)
            .wrapping_add(bit_count)
            .wrapping_sub(47),
        -126,
        127,
    ) as u32)
        << 23)
        & 0x7F80_0000;
    return_val |= mantissa;
    sf_bits(return_val)
}

// ---------------------------------------------------------------------------
// Masked LZ (libavcodec/mlz.c)
// ---------------------------------------------------------------------------

const CODE_UNSET: i32 = -1;
const CODE_BIT_INIT: i32 = 9;
const DIC_INDEX_INIT: i32 = 512;
const DIC_INDEX_MAX: i32 = 32768;
const FLUSH_CODE: i32 = 256;
const FREEZE_CODE: i32 = 257;
const FIRST_CODE: i32 = 258;
const MAX_CODE: i32 = 32767;
const TABLE_SIZE: usize = 35023;

/// `MLZDict`.
#[derive(Debug, Clone, Copy, Default)]
struct MlzDict {
    string_code: i32,
    parent_code: i32,
    char_code: i32,
    match_len: i32,
}

/// `MLZ`.
#[derive(Debug)]
struct Mlz {
    dic_code_bit: i32,
    current_dic_index_max: i32,
    bump_code: u32,
    /// Set by `ff_mlz_init_dict`, never read (same as upstream).
    #[allow(dead_code)]
    flush_code: u32,
    next_code: i32,
    freeze_flag: i32,
    dict: Vec<MlzDict>,
}

impl Mlz {
    /// `ff_mlz_init_dict` (the dictionary is zero-initialized like
    /// `av_mallocz`; `ff_mlz_flush_dict` follows in `decode_init`).
    fn new() -> Self {
        Self {
            dic_code_bit: 0,
            current_dic_index_max: 0,
            bump_code: 0,
            flush_code: 0,
            next_code: 0,
            freeze_flag: 0,
            dict: vec![MlzDict::default(); TABLE_SIZE],
        }
    }

    /// `ff_mlz_flush_dict`.
    fn flush_dict(&mut self) {
        for d in &mut self.dict {
            d.string_code = CODE_UNSET;
            d.parent_code = CODE_UNSET;
            d.match_len = 0;
        }
        self.current_dic_index_max = DIC_INDEX_INIT;
        self.dic_code_bit = CODE_BIT_INIT;
        self.bump_code = (self.current_dic_index_max - 1) as u32;
        self.next_code = FIRST_CODE;
        self.freeze_flag = 0;
    }
}

/// `set_new_entry_dict`. Returns false where C would write out of bounds
/// (corrupt stream, undefined behavior upstream).
fn set_new_entry_dict(dict: &mut [MlzDict], string_code: i32, parent_code: i32, char_code: i32) -> bool {
    if string_code < 0 || string_code as usize >= dict.len() {
        return false;
    }
    let match_len = if parent_code < FIRST_CODE {
        2
    } else {
        match dict.get(parent_code as usize) {
            Some(parent) => parent.match_len.wrapping_add(1),
            None => return false,
        }
    };
    let entry = &mut dict[string_code as usize];
    entry.parent_code = parent_code;
    entry.string_code = string_code;
    entry.char_code = char_code;
    entry.match_len = match_len;
    true
}

/// `decode_string`; `buf` is `&buff[output_chars]`, `bufsize` its length.
fn decode_string(
    dict: &[MlzDict],
    buf: &mut [u8],
    string_code: i32,
    first_char_code: &mut i32,
    bufsize: usize,
) -> i32 {
    let mut count = 0usize;
    let mut current_code = string_code;
    *first_char_code = CODE_UNSET;

    while count < bufsize {
        if current_code == CODE_UNSET {
            return count as i32;
        }
        if current_code < FIRST_CODE {
            *first_char_code = current_code;
            buf[0] = current_code as u8;
            count += 1;
            return count as i32;
        }
        let Some(d) = dict.get(current_code as usize) else {
            return count as i32;
        };
        let offset = d.match_len.wrapping_sub(1);
        let tmp_code = d.char_code;
        if offset < 0 || offset as usize >= bufsize {
            return count as i32;
        }
        buf[offset as usize] = tmp_code as u8;
        count += 1;

        current_code = match dict.get(current_code as usize) {
            Some(d) => d.parent_code,
            None => return count as i32,
        };
        if !(0..=DIC_INDEX_MAX - 1).contains(&current_code) {
            return count as i32;
        }
        if current_code > FIRST_CODE {
            let Some(d) = dict.get(current_code as usize) else {
                return count as i32;
            };
            let parent_code = d.parent_code;
            let offset = d.match_len.wrapping_sub(1);
            if parent_code < 0 || parent_code > DIC_INDEX_MAX - 1 {
                return count as i32;
            }
            if offset > DIC_INDEX_MAX - 1 {
                return count as i32;
            }
        }
    }
    count as i32
}

/// `input_code`: LSB-first `len`-bit code.
fn input_code(gb: &mut GetBitContext, len: i32) -> i32 {
    let mut tmp_code = 0i32;
    for i in 0..len {
        tmp_code |= (gb.get_bits1() as i32) << i;
    }
    tmp_code
}

/// `ff_mlz_decompression`: decompress `size` chars into `buff`, returns the
/// number of chars produced.
fn mlz_decompression(mlz: &mut Mlz, gb: &mut GetBitContext, size: i32, buff: &mut [u8]) -> i32 {
    let size = size.max(0) as usize;
    let mut output_chars = 0usize;
    let mut char_code: i32 = -1;
    let mut last_string_code: i32 = -1;

    while output_chars < size {
        let string_code = input_code(gb, mlz.dic_code_bit);
        match string_code {
            FLUSH_CODE | MAX_CODE => {
                mlz.flush_dict();
                char_code = -1;
                last_string_code = -1;
            }
            FREEZE_CODE => mlz.freeze_flag = 1,
            _ => {
                if string_code > mlz.current_dic_index_max {
                    return output_chars as i32;
                }
                if string_code == mlz.bump_code as i32 {
                    mlz.dic_code_bit = mlz.dic_code_bit.wrapping_add(1);
                    mlz.current_dic_index_max = mlz.current_dic_index_max.wrapping_mul(2);
                    mlz.bump_code = (mlz.current_dic_index_max - 1) as u32;
                } else {
                    if string_code >= mlz.next_code {
                        if string_code > mlz.next_code || last_string_code == CODE_UNSET {
                            return output_chars as i32;
                        }
                        let mut ret = decode_string(
                            &mlz.dict,
                            &mut buff[output_chars..],
                            last_string_code,
                            &mut char_code,
                            size - output_chars,
                        );
                        if ret < 0 || ret as usize > size - output_chars {
                            return output_chars as i32;
                        }
                        output_chars += ret as usize;
                        ret = decode_string(
                            &mlz.dict,
                            &mut buff[output_chars..],
                            char_code,
                            &mut char_code,
                            size - output_chars,
                        );
                        if ret < 0 || ret as usize > size - output_chars {
                            return output_chars as i32;
                        }
                        output_chars += ret as usize;
                        if !set_new_entry_dict(
                            &mut mlz.dict,
                            mlz.next_code,
                            last_string_code,
                            char_code,
                        ) {
                            return output_chars as i32;
                        }
                        if mlz.next_code >= TABLE_SIZE as i32 - 1 {
                            return output_chars as i32;
                        }
                        mlz.next_code += 1;
                    } else {
                        let ret = decode_string(
                            &mlz.dict,
                            &mut buff[output_chars..],
                            string_code,
                            &mut char_code,
                            size - output_chars,
                        );
                        if ret < 0 || ret as usize > size - output_chars {
                            return output_chars as i32;
                        }
                        output_chars += ret as usize;
                        if output_chars <= size && mlz.freeze_flag == 0 {
                            if last_string_code != -1 {
                                if !set_new_entry_dict(
                                    &mut mlz.dict,
                                    mlz.next_code,
                                    last_string_code,
                                    char_code,
                                ) {
                                    return output_chars as i32;
                                }
                                if mlz.next_code >= TABLE_SIZE as i32 - 1 {
                                    return output_chars as i32;
                                }
                                mlz.next_code += 1;
                            }
                        } else {
                            break;
                        }
                    }
                    last_string_code = string_code;
                }
            }
        }
    }
    output_chars as i32
}

// ---------------------------------------------------------------------------
// Block Gilbert-Moore coder (libavcodec/bgmc.c)
// ---------------------------------------------------------------------------

const FREQ_BITS: u32 = 14;
const VALUE_BITS: i32 = 18;
const TOP_VALUE: u32 = (1 << VALUE_BITS) - 1;
const FIRST_QTR: u32 = TOP_VALUE / 4 + 1;
const HALF: u32 = 2 * FIRST_QTR;
const THIRD_QTR: u32 = 3 * FIRST_QTR;
const LUT_BITS: u32 = FREQ_BITS - 8;
const LUT_SIZE: usize = 1 << LUT_BITS;
const LUT_BUFF: usize = 4;

/// `cf_table[sx][symbol]` with the three C tables. Out-of-range indices
/// (only reachable on corrupt streams, where C reads adjacent memory) return
/// 0 instead of reading out of bounds.
fn cf_table(sx: usize, symbol: usize) -> u16 {
    match sx {
        0..=2 => CF_TABLES_1.get(sx).and_then(|t| t.get(symbol)).copied().unwrap_or(0),
        3..=10 => CF_TABLES_2
            .get(sx - 3)
            .and_then(|t| t.get(symbol))
            .copied()
            .unwrap_or(0),
        _ => CF_TABLES_3
            .get(sx.saturating_sub(11))
            .and_then(|t| t.get(symbol))
            .copied()
            .unwrap_or(0),
    }
}

/// BGMC lookup-table cache (`ff_bgmc_init` storage).
struct BgmcLut {
    lut: Vec<u8>,
    status: [i32; LUT_BUFF],
}

impl BgmcLut {
    /// `ff_bgmc_init`.
    fn new() -> Self {
        Self { lut: vec![0; LUT_BUFF * 16 * LUT_SIZE], status: [-1; LUT_BUFF] }
    }

    /// `bgmc_lut_fillp`.
    fn fill(lut: &mut [u8], status: &mut i32, delta: u32) {
        let mut i = 0usize;
        for sx in 0..16usize {
            for idx in 0..LUT_SIZE {
                let target = ((idx + 1) as u32) << (FREQ_BITS - LUT_BITS);
                let mut symbol: u32 = 1 << delta;
                while u32::from(cf_table(sx, symbol as usize)) > target {
                    symbol = symbol.wrapping_add(1 << delta);
                    if symbol > (1 << 24) {
                        // corrupt delta: C would run off the table; stop.
                        break;
                    }
                }
                lut[i] = (symbol >> delta) as u8;
                i += 1;
            }
        }
        *status = delta as i32;
    }

    /// `bgmc_lut_getp`: returns the 16*LUT_SIZE table region for `delta`.
    fn get(&mut self, delta: u32) -> &mut [u8] {
        let i = av_clip(delta as i32, 0, LUT_BUFF as i32 - 1) as usize;
        let base = (i * LUT_SIZE) << 4;
        if self.status[i] != delta as i32 {
            let (lut, status) = (&mut self.lut[base..base + 16 * LUT_SIZE], &mut self.status[i]);
            Self::fill(lut, status, delta);
        }
        &mut self.lut[base..base + 16 * LUT_SIZE]
    }
}

/// `ff_bgmc_decode_init`.
fn bgmc_decode_init(gb: &mut GetBitContext, h: &mut u32, l: &mut u32, v: &mut u32) -> Result<(), i32> {
    if gb.bits_left() < VALUE_BITS {
        return Err(AVERROR_INVALIDDATA);
    }
    *h = TOP_VALUE;
    *l = 0;
    *v = gb.get_bits(VALUE_BITS);
    Ok(())
}

/// `ff_bgmc_decode_end`.
fn bgmc_decode_end(gb: &mut GetBitContext) {
    gb.skip_bits_long(-(VALUE_BITS - 2));
}

/// `ff_bgmc_decode` for `num` symbols, writing `dst[0..num]`.
#[allow(clippy::too_many_arguments)]
fn bgmc_decode(
    gb: &mut GetBitContext,
    num: u32,
    dst: &mut [i32],
    delta: u32,
    sx: usize,
    h: &mut u32,
    l: &mut u32,
    v: &mut u32,
    lut_store: &mut BgmcLut,
) {
    let lut = lut_store.get(delta);

    let mut high = *h;
    let mut low = *l;
    let mut value = *v;
    let lut = &lut[sx * LUT_SIZE..(sx + 1) * LUT_SIZE];

    for i in 0..num as usize {
        let range = high.wrapping_sub(low).wrapping_add(1);
        let target = (((value.wrapping_sub(low).wrapping_add(1)) << FREQ_BITS).wrapping_sub(1))
            .checked_div(range)
            .unwrap_or(0);
        let lut_idx = (target >> (FREQ_BITS - LUT_BITS)) as usize;
        if lut_idx >= LUT_SIZE {
            // corrupt stream: C reads past the lookup table
            if i < dst.len() {
                dst[i] = 0;
            }
            continue;
        }
        let mut symbol = u32::from(lut[lut_idx]) << delta;

        while u32::from(cf_table(sx, symbol as usize)) > target {
            symbol = symbol.wrapping_add(1 << delta);
            if symbol > (1 << 24) {
                break; // corrupt stream: table exhausted
            }
        }

        let symbol = (symbol >> delta).wrapping_sub(1);

        high = low.wrapping_add(
            (range
                .wrapping_mul(u32::from(cf_table(sx, (symbol << delta) as usize)))
                .wrapping_sub(1 << FREQ_BITS))
                >> FREQ_BITS,
        );
        low = low.wrapping_add(
            range.wrapping_mul(u32::from(cf_table(
                sx,
                (symbol.wrapping_add(1) << delta) as usize,
            ))) >> FREQ_BITS,
        );

        let mut guard = 0;
        loop {
            guard += 1;
            if high >= HALF {
                if low >= HALF {
                    value = value.wrapping_sub(HALF);
                    low = low.wrapping_sub(HALF);
                    high = high.wrapping_sub(HALF);
                } else if low >= FIRST_QTR && high < THIRD_QTR {
                    value = value.wrapping_sub(FIRST_QTR);
                    low = low.wrapping_sub(FIRST_QTR);
                    high = high.wrapping_sub(FIRST_QTR);
                } else {
                    break;
                }
            }
            if guard > 64 {
                // corrupt stream: C's arithmetic guarantees convergence for
                // valid data; stop instead of risking an endless loop.
                break;
            }
            low = low.wrapping_mul(2);
            high = high.wrapping_mul(2).wrapping_add(1);
            value = value.wrapping_mul(2).wrapping_add(gb.get_bits1());
        }

        if i < dst.len() {
            dst[i] = symbol as i32;
        }
    }

    *h = high;
    *l = low;
    *v = value;
}

// ---------------------------------------------------------------------------
// ALS specific config (ALSSpecificConfig)
// ---------------------------------------------------------------------------

/// `ALSSpecificConfig`.
#[derive(Debug, Clone, Default)]
struct AlsSpecificConfig {
    samples: u32,
    resolution: i32,
    floating: i32,
    msb_first: i32,
    frame_length: i32,
    ra_distance: i32,
    ra_flag: i32,
    adapt_order: i32,
    coef_table: i32,
    long_term_prediction: i32,
    max_order: i32,
    block_switching: i32,
    bgmc: i32,
    sb_part: i32,
    joint_stereo: i32,
    mc_coding: i32,
    chan_config: i32,
    chan_sort: i32,
    rlslms: i32,
    chan_config_info: i32,
    chan_pos: Vec<i32>,
    crc_enabled: i32,
}

/// `ALSChannelData`.
#[derive(Debug, Clone, Copy, Default)]
struct AlsChannelData {
    stop_flag: i32,
    master_channel: i32,
    time_diff_flag: i32,
    time_diff_sign: i32,
    time_diff_index: i32,
    weighting: [i32; 6],
}

// ---------------------------------------------------------------------------
// Bit-level helpers
// ---------------------------------------------------------------------------

/// `get_unary(gb, stop, len)` (libavcodec/unary.h).
fn get_unary(gb: &mut GetBitContext, stop: i32, len: i32) -> i32 {
    let mut i = 0i32;
    while i < len && gb.get_bits1() as i32 != stop {
        i += 1;
    }
    i
}

/// `decode_rice` (alsdec.c).
fn decode_rice(gb: &mut GetBitContext, k: u32) -> i32 {
    let max = gb.bits_left().wrapping_sub(k as i32);
    let mut q = get_unary(gb, 0, max) as u32;
    let r = if k != 0 { gb.get_bits1() } else { u32::from(q & 1 == 0) };

    if k > 1 {
        q <<= k - 1;
        q = q.wrapping_add(gb.get_bits_long((k - 1) as i32));
    } else if k == 0 {
        q >>= 1;
    }
    if r != 0 { q as i32 } else { !q as i32 }
}

/// `parcor_to_lpc`.
fn parcor_to_lpc(k: usize, par: &[i32], cof: &mut [i32]) {
    let mut i = 0i32;
    let mut j = k as i32 - 1;
    while i < j {
        let tmp1 = (((par[k] as i64) * (cof[j as usize] as i64) + (1 << 19)) >> 20) as u32;
        cof[j as usize] = cof[j as usize].wrapping_add(
            (((par[k] as i64) * (cof[i as usize] as i64) + (1 << 19)) >> 20) as i32,
        );
        cof[i as usize] = cof[i as usize].wrapping_add(tmp1 as i32);
        i += 1;
        j -= 1;
    }
    if i == j {
        cof[i as usize] = cof[i as usize]
            .wrapping_add((((par[k] as i64) * (cof[j as usize] as i64) + (1 << 19)) >> 20) as i32);
    }
    cof[k] = par[k];
}

/// `parse_bs_info`: recursive block-partition parse.
fn parse_bs_info(
    bs_info: u32,
    n: u32,
    div: u32,
    div_blocks: &mut [u32; 32],
    ptr: &mut usize,
    num_blocks: &mut u32,
) {
    if n < 31 && ((bs_info << n) & 0x4000_0000) != 0 {
        let n = n * 2;
        parse_bs_info(bs_info, n + 1, div.wrapping_add(1), div_blocks, ptr, num_blocks);
        parse_bs_info(bs_info, n + 2, div.wrapping_add(1), div_blocks, ptr, num_blocks);
    } else {
        if *ptr < div_blocks.len() {
            div_blocks[*ptr] = div;
        }
        *ptr += 1;
        *num_blocks = num_blocks.wrapping_add(1);
    }
}

/// `als_weighting`.
fn als_weighting(gb: &mut GetBitContext, k: u32, off: i32) -> i32 {
    let idx = av_clip(
        decode_rice(gb, k).wrapping_add(off),
        0,
        MCC_WEIGHTINGS.len() as i32 - 1,
    );
    i32::from(MCC_WEIGHTINGS[idx as usize])
}

#[inline]
fn rget(raw: &[i32], idx: i64) -> i32 {
    if idx < 0 {
        return 0;
    }
    raw.get(idx as usize).copied().unwrap_or(0)
}

#[inline]
fn rset(raw: &mut [i32], idx: i64, v: i32) {
    if idx < 0 {
        return;
    }
    if let Some(slot) = raw.get_mut(idx as usize) {
        *slot = v;
    }
}

// ---------------------------------------------------------------------------
// Block description
// ---------------------------------------------------------------------------

/// `ALSBlockData` with pointers replaced by indices.
struct BlockData {
    block_length: u32,
    ra_block: bool,
    /// Index into the per-channel control arrays (`bd->const_block` etc.).
    slot: usize,
    js_blocks: i32,
    /// Absolute index of `bd->raw_samples` in the raw sample buffer.
    raw: i64,
    /// Absolute index of `bd->raw_other` (only for channel pairs).
    raw_other: Option<i64>,
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

/// MPEG-4 ALS decoder (`AV_CODEC_ID_MP4ALS`).
pub struct AlsDecoder {
    par: Option<AVCodecParameters>,
    sconf: AlsSpecificConfig,
    channels: usize,
    sample_rate: i32,
    bits_per_raw_sample: i32,
    sample_fmt: i32,
    out_channel_layout: u64,
    cur_frame_length: u32,
    frame_id: u32,
    js_switch: bool,
    cs_switch: bool,
    num_blocks: u32,
    s_max: u32,
    ltp_lag_length: i32,
    user_max_order: i32,
    channel_size: usize,

    // per-buffer state (`num_buffers = mc_coding ? channels : 1`)
    const_block: Vec<i32>,
    shift_lsbs: Vec<u32>,
    opt_order: Vec<u32>,
    store_prev_samples: Vec<i32>,
    use_ltp: Vec<i32>,
    ltp_lag: Vec<i32>,
    ltp_gain: Vec<[i32; 5]>,
    quant_cof: Vec<Vec<i32>>,
    lpc_cof: Vec<Vec<i32>>,
    lpc_cof_reversed: Vec<i32>,
    chan_data: Vec<Vec<AlsChannelData>>,
    reverted_channels: Vec<i32>,

    prev_raw_samples: Vec<i32>,
    raw: Vec<i32>,

    // floating point path
    acf: Vec<SoftFloat>,
    last_acf_mantissa: Vec<i32>,
    shift_value: Vec<i32>,
    last_shift_value: Vec<i32>,
    raw_mantissa: Vec<Vec<i32>>,
    larray: Vec<u8>,
    nbits: Vec<i32>,
    mlz: Mlz,

    // BGMC lookup tables
    bgmc: BgmcLut,

    highest_decoded_channel: i32,

    // send/receive harness
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for AlsDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AlsDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            par: None,
            sconf: AlsSpecificConfig::default(),
            channels: 0,
            sample_rate: 0,
            bits_per_raw_sample: 0,
            sample_fmt: -1,
            out_channel_layout: 0,
            cur_frame_length: 0,
            frame_id: 0,
            js_switch: false,
            cs_switch: false,
            num_blocks: 0,
            s_max: 0,
            ltp_lag_length: 0,
            user_max_order: 1023,
            channel_size: 0,
            const_block: Vec::new(),
            shift_lsbs: Vec::new(),
            opt_order: Vec::new(),
            store_prev_samples: Vec::new(),
            use_ltp: Vec::new(),
            ltp_lag: Vec::new(),
            ltp_gain: Vec::new(),
            quant_cof: Vec::new(),
            lpc_cof: Vec::new(),
            lpc_cof_reversed: Vec::new(),
            chan_data: Vec::new(),
            reverted_channels: Vec::new(),
            prev_raw_samples: Vec::new(),
            raw: Vec::new(),
            acf: Vec::new(),
            last_acf_mantissa: Vec::new(),
            shift_value: Vec::new(),
            last_shift_value: Vec::new(),
            raw_mantissa: Vec::new(),
            larray: Vec::new(),
            nbits: Vec::new(),
            mlz: Mlz::new(),
            bgmc: BgmcLut::new(),
            highest_decoded_channel: -1,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    /// Upstream private option `max_order` (0..=1023, default 1023).
    pub fn set_max_order(&mut self, max_order: i32) {
        self.user_max_order = av_clip(max_order, 0, 1023);
    }

    /// Output sample rate (from the ALS specific config).
    #[must_use]
    pub fn sample_rate(&self) -> i32 {
        self.sample_rate
    }

    /// Number of channels (from the ALS specific config).
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Output sample format (`AV_SAMPLE_FMT_*`).
    #[must_use]
    pub fn sample_fmt(&self) -> i32 {
        self.sample_fmt
    }

    /// Base index of channel `c`'s first frame sample in `raw`.
    #[inline]
    fn raw_samples(&self, c: usize) -> usize {
        c * self.channel_size + self.sconf.max_order as usize
    }

    /// `memmove` of the frame tail into the per-channel history area.
    fn store_carryover(&mut self, c: usize) {
        let max_order = self.sconf.max_order as usize;
        if max_order == 0 {
            return;
        }
        let frame_length = self.sconf.frame_length as usize;
        let start = c * self.channel_size;
        let src = start + frame_length;
        let dst = start;
        if src + max_order <= self.raw.len() && dst + max_order <= self.raw.len() {
            self.raw.copy_within(src..src + max_order, dst);
        }
    }

    /// `read_specific_config`.
    fn read_specific_config(&mut self, extradata: &[u8]) -> Result<(), i32> {
        let mut gb = GetBitContext::init_get_bits(extradata);

        let (m4ac, config_offset) = mpeg4audio_get_config(extradata, true)?;
        gb.skip_bits_long(config_offset);

        if gb.bits_left() < (30 << 3) {
            return Err(AVERROR_INVALIDDATA);
        }

        // read the fixed items
        let als_id = gb.get_bits_long(32);
        self.sample_rate = m4ac.sample_rate;
        gb.skip_bits_long(32); // sample rate already known
        self.sconf.samples = gb.get_bits_long(32);

        self.channels = m4ac.channels.max(0) as usize;

        gb.skip_bits(16); // number of channels already known
        gb.skip_bits(3); // skip file_type
        self.sconf.resolution = gb.get_bits(3) as i32;
        self.sconf.floating = gb.get_bits1() as i32;
        self.sconf.msb_first = gb.get_bits1() as i32;
        self.sconf.frame_length = gb.get_bits(16) as i32 + 1;
        self.sconf.ra_distance = gb.get_bits(8) as i32;
        self.sconf.ra_flag = gb.get_bits(2) as i32;
        self.sconf.adapt_order = gb.get_bits1() as i32;
        self.sconf.coef_table = gb.get_bits(2) as i32;
        self.sconf.long_term_prediction = gb.get_bits1() as i32;
        self.sconf.max_order = gb.get_bits(10) as i32;
        self.sconf.block_switching = gb.get_bits(2) as i32;
        self.sconf.bgmc = gb.get_bits1() as i32;
        self.sconf.sb_part = gb.get_bits1() as i32;
        self.sconf.joint_stereo = gb.get_bits1() as i32;
        self.sconf.mc_coding = gb.get_bits1() as i32;
        self.sconf.chan_config = gb.get_bits1() as i32;
        self.sconf.chan_sort = gb.get_bits1() as i32;
        self.sconf.crc_enabled = gb.get_bits1() as i32;
        self.sconf.rlslms = gb.get_bits1() as i32;
        gb.skip_bits(5); // skip 5 reserved bits
        gb.skip_bits1(); // skip aux_data_enabled

        if self.sconf.max_order > self.user_max_order {
            return Err(AVERROR_INVALIDDATA);
        }

        // check for ALSSpecificConfig struct
        if als_id != 0x414C_5300 {
            // MKBETAG('A','L','S','\0')
            return Err(AVERROR_INVALIDDATA);
        }

        if self.channels > FF_SANE_NB_CHANNELS {
            return Err(AVERROR_PATCHWELCOME);
        }
        if self.channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.cur_frame_length = self.sconf.frame_length as u32;

        // read channel config
        if self.sconf.chan_config != 0 {
            self.sconf.chan_config_info = gb.get_bits(16) as i32;
        }

        // read channel sorting
        if self.sconf.chan_sort != 0 && self.channels > 1 {
            let chan_pos_bits = ceil_log2(self.channels as u32);
            let bits_needed = self.channels as i32 * chan_pos_bits + 7;
            if gb.bits_left() < bits_needed {
                return Err(AVERROR_INVALIDDATA);
            }
            self.sconf.chan_pos = vec![-1; self.channels];
            self.cs_switch = true;
            for i in 0..self.channels {
                let idx = gb.get_bits(chan_pos_bits) as i32;
                if idx >= self.channels as i32 || self.sconf.chan_pos[idx as usize] != -1 {
                    // invalid channel reordering
                    self.cs_switch = false;
                    break;
                }
                self.sconf.chan_pos[idx as usize] = i as i32;
            }
            gb.align_get_bits();
        }

        // read fixed header and trailer sizes,
        // if size = 0xFFFFFFFF then there is no data field!
        if gb.bits_left() < 64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut header_size = gb.get_bits_long(32);
        let mut trailer_size = gb.get_bits_long(32);
        if header_size == 0xFFFF_FFFF {
            header_size = 0;
        }
        if trailer_size == 0xFFFF_FFFF {
            trailer_size = 0;
        }
        let ht_size: i64 = (i64::from(header_size) + i64::from(trailer_size)) << 3;

        // skip the header and trailer data
        if (gb.bits_left() as i64) < ht_size {
            return Err(AVERROR_INVALIDDATA);
        }
        if ht_size > i32::MAX as i64 {
            return Err(AVERROR_PATCHWELCOME);
        }
        gb.skip_bits_long(ht_size as i32);

        // initialize CRC calculation: without err_recognition (the default)
        // upstream just skips the CRC word.
        if self.sconf.crc_enabled != 0 {
            if gb.bits_left() < 32 {
                return Err(AVERROR_INVALIDDATA);
            }
            gb.skip_bits_long(32);
        }

        // no need to read the rest of ALSSpecificConfig (ra_unit_size & aux data)
        Ok(())
    }

    /// `check_specific_config`: report unsupported features.
    fn check_specific_config(&self) -> Result<(), i32> {
        if self.sconf.rlslms != 0 {
            // Adaptive RLS-LMS prediction is not implemented upstream either.
            return Err(AVERROR_PATCHWELCOME);
        }
        Ok(())
    }

    /// `decode_init`: parse extradata and allocate all buffers.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        self.read_specific_config(&par.extradata)?;
        let channels = self.channels;
        self.check_specific_config()?;

        if self.sconf.floating != 0 {
            self.sample_fmt = AV_SAMPLE_FMT_FLT;
            self.bits_per_raw_sample = 32;
        } else {
            self.sample_fmt = if self.sconf.resolution > 1 {
                AV_SAMPLE_FMT_S32
            } else {
                AV_SAMPLE_FMT_S16
            };
            self.bits_per_raw_sample = (self.sconf.resolution + 1) * 8;
            if self.bits_per_raw_sample > 32 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        // channel layout: keep the caller's layout only when the channel
        // count agrees, otherwise upstream resets it to UNSPEC.
        if par.ch_layout.nb_channels == channels as i32 {
            self.out_channel_layout = par.ch_layout.mask;
        } else {
            self.out_channel_layout = 0;
        }

        // maximum Rice parameter for progressive decoding, based on
        // resolution (reference codec RM22 behaviour, not in 14496-3)
        self.s_max = if self.sconf.resolution > 1 { 31 } else { 15 };

        // lag value length for long-term prediction
        self.ltp_lag_length = 8
            + i32::from(self.sample_rate >= 96000)
            + i32::from(self.sample_rate >= 192000);

        let num_buffers = if self.sconf.mc_coding != 0 { channels } else { 1 };
        if (num_buffers as u64) * (num_buffers as u64) > i32::MAX as u64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let max_order = self.sconf.max_order.max(0) as usize;

        self.quant_cof = vec![vec![0i32; max_order]; num_buffers];
        self.lpc_cof = vec![vec![0i32; max_order]; num_buffers];
        self.lpc_cof_reversed = vec![0i32; max_order];

        self.const_block = vec![0i32; num_buffers];
        self.shift_lsbs = vec![0u32; num_buffers];
        self.opt_order = vec![0u32; num_buffers];
        self.store_prev_samples = vec![0i32; num_buffers];
        self.use_ltp = vec![0i32; num_buffers];
        self.ltp_lag = vec![0i32; num_buffers];
        self.ltp_gain = vec![[0i32; 5]; num_buffers];

        if self.sconf.mc_coding != 0 {
            self.chan_data = vec![vec![AlsChannelData::default(); num_buffers]; num_buffers];
            self.reverted_channels = vec![0i32; num_buffers];
        } else {
            self.chan_data = Vec::new();
            self.reverted_channels = Vec::new();
        }

        let frame_length = self.sconf.frame_length as usize;

        // fresh BGMC lookup cache (upstream ff_bgmc_init per decoder instance)
        self.bgmc = BgmcLut::new();

        if self.sconf.floating != 0 {
            self.acf = vec![SoftFloat::default(); channels];
            self.shift_value = vec![0i32; channels];
            self.last_shift_value = vec![0i32; channels];
            self.last_acf_mantissa = vec![0i32; channels];
            self.raw_mantissa = vec![vec![0i32; frame_length]; channels];
            self.larray = vec![0u8; frame_length.saturating_mul(4)];
            self.nbits = vec![0i32; frame_length];
            self.mlz = Mlz::new();
            self.mlz.flush_dict();
        }

        self.channel_size = frame_length + max_order;
        self.prev_raw_samples = vec![0i32; max_order];
        let raw_len = channels
            .checked_mul(self.channel_size)
            .ok_or(AVERROR_INVALIDDATA)?;
        self.raw = vec![0i32; raw_len];

        self.highest_decoded_channel = -1;
        Ok(())
    }

    // -- blocks ------------------------------------------------------------

    /// `get_block_sizes`: read the switching info and set actual block sizes.
    fn get_block_sizes(
        &mut self,
        gb: &mut GetBitContext,
        div_blocks: &mut [u32; 32],
        bs_info: &mut u32,
    ) {
        if self.sconf.block_switching != 0 {
            let bs_info_len = 1usize << (self.sconf.block_switching + 2);
            *bs_info = gb.get_bits_long(bs_info_len as i32);
            *bs_info <<= 32 - bs_info_len;
        }

        self.num_blocks = 0;
        let mut ptr = 0usize;
        parse_bs_info(*bs_info, 0, 0, div_blocks, &mut ptr, &mut self.num_blocks);

        for b in 0..self.num_blocks as usize {
            div_blocks[b] = (self.sconf.frame_length as u32) >> (div_blocks[b] & 31);
        }

        if self.cur_frame_length != self.sconf.frame_length as u32 {
            let mut remaining = self.cur_frame_length;
            for b in 0..self.num_blocks as usize {
                if remaining <= div_blocks[b] {
                    div_blocks[b] = remaining;
                    self.num_blocks = b as u32 + 1;
                    break;
                }
                remaining -= div_blocks[b];
            }
        }
    }

    /// `read_const_block_data`.
    fn read_const_block_data(
        &mut self,
        gb: &mut GetBitContext,
        bd: &mut BlockData,
    ) -> Result<(), i32> {
        if bd.block_length == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        rset(&mut self.raw, bd.raw, 0);
        let cb = gb.get_bits1() as i32;
        self.const_block[bd.slot] = cb;
        bd.js_blocks = gb.get_bits1() as i32;

        gb.skip_bits(5); // skip 5 reserved bits

        if cb != 0 {
            let const_val_bits = if self.sconf.floating != 0 {
                24
            } else {
                self.bits_per_raw_sample
            };
            let v = gb.get_sbits(const_val_bits);
            rset(&mut self.raw, bd.raw, v);
        }

        // ensure constant block decoding by reusing this field
        self.const_block[bd.slot] = 1;
        Ok(())
    }

    /// `read_var_block_data`.
    fn read_var_block_data(
        &mut self,
        gb: &mut GetBitContext,
        bd: &mut BlockData,
    ) -> Result<(), i32> {
        let mut s = [0u32; 8];
        let mut sx = [0u32; 8];
        let slot = bd.slot;

        // ensure variable block decoding by reusing this field
        self.const_block[slot] = 0;

        self.opt_order[slot] = 1;
        bd.js_blocks = gb.get_bits1() as i32;

        let mut opt_order = self.opt_order[slot];

        // determine the number of subblocks for entropy decoding
        let log2_sub_blocks = if self.sconf.bgmc == 0 && self.sconf.sb_part == 0 {
            0
        } else if self.sconf.bgmc != 0 && self.sconf.sb_part != 0 {
            gb.get_bits(2)
        } else {
            2 * gb.get_bits1()
        };

        let sub_blocks = 1usize << log2_sub_blocks;

        // do not continue in case of a damaged stream since
        // block_length must be evenly divisible by sub_blocks
        if bd.block_length & (sub_blocks as u32 - 1) != 0 || bd.block_length == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let sb_length = bd.block_length >> log2_sub_blocks;

        if self.sconf.bgmc != 0 {
            s[0] = gb.get_bits(8 + i32::from(self.sconf.resolution > 1));
            for k in 1..sub_blocks {
                s[k] = s[k - 1].wrapping_add(decode_rice(gb, 2) as u32);
            }
            for k in 0..sub_blocks {
                sx[k] = s[k] & 0x0F;
                s[k] >>= 4;
            }
        } else {
            s[0] = gb.get_bits(4 + i32::from(self.sconf.resolution > 1));
            for k in 1..sub_blocks {
                s[k] = s[k - 1].wrapping_add(decode_rice(gb, 0) as u32);
            }
        }
        for k in 1..sub_blocks {
            if s[k] > 32 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        if gb.get_bits1() != 0 {
            self.shift_lsbs[slot] = gb.get_bits(4) + 1;
        }

        self.store_prev_samples[slot] = if bd.js_blocks != 0 && bd.raw_other.is_some() {
            1
        } else {
            self.shift_lsbs[slot] as i32
        };

        if self.sconf.rlslms == 0 {
            if self.sconf.adapt_order != 0 && self.sconf.max_order != 0 {
                let v = av_clip(
                    (bd.block_length as i32 >> 3).wrapping_sub(1),
                    2,
                    self.sconf.max_order + 1,
                );
                let opt_order_length = ceil_log2(v as u32);
                self.opt_order[slot] = gb.get_bits(opt_order_length);
                if self.opt_order[slot] > self.sconf.max_order as u32 {
                    self.opt_order[slot] = self.sconf.max_order as u32;
                    return Err(AVERROR_INVALIDDATA);
                }
            } else {
                self.opt_order[slot] = self.sconf.max_order as u32;
            }
            opt_order = self.opt_order[slot];

            if opt_order != 0 {
                let add_base: i32;

                let q = &mut self.quant_cof[slot];
                if self.sconf.coef_table == 3 {
                    add_base = 0x7F;

                    // read coefficient 0
                    q[0] = 32 * i32::from(PARCOR_SCALED_VALUES[gb.get_bits(7) as usize]);
                    // read coefficient 1
                    if opt_order > 1 {
                        q[1] = -32 * i32::from(PARCOR_SCALED_VALUES[gb.get_bits(7) as usize]);
                    }
                    // read coefficients 2 to opt_order
                    for k in 2..opt_order as usize {
                        q[k] = gb.get_bits(7) as i32;
                    }
                } else {
                    add_base = 1;
                    let table = &PARCOR_RICE_TABLE[self.sconf.coef_table as usize];

                    // read coefficients 0 to 19
                    let mut k_max = opt_order.min(20) as usize;
                    for k in 0..k_max {
                        let rice_param = table[k].1 as u32;
                        let offset = table[k].0;
                        q[k] = decode_rice(gb, rice_param).wrapping_add(i32::from(offset));
                        if q[k] < -64 || q[k] > 63 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                    }

                    // read coefficients 20 to 126
                    k_max = opt_order.min(127) as usize;
                    let mut k = opt_order.min(20) as usize;
                    while k < k_max {
                        q[k] = decode_rice(gb, 2).wrapping_add((k & 1) as i32);
                        k += 1;
                    }

                    // read coefficients 127 to opt_order
                    while k < opt_order as usize {
                        q[k] = decode_rice(gb, 1);
                        k += 1;
                    }

                    q[0] = 32 * i32::from(PARCOR_SCALED_VALUES[(q[0] + 64) as usize]);
                    if opt_order > 1 {
                        q[1] = -32 * i32::from(PARCOR_SCALED_VALUES[(q[1] + 64) as usize]);
                    }
                }

                for k in 2..opt_order as usize {
                    q[k] = q[k].wrapping_mul(1 << 14).wrapping_add(add_base << 13);
                }
            }
        }

        // read LTP gain and lag values
        if self.sconf.long_term_prediction != 0 {
            self.use_ltp[slot] = gb.get_bits1() as i32;
            if self.use_ltp[slot] != 0 {
                let gain = &mut self.ltp_gain[slot];
                gain[0] = decode_rice(gb, 1).wrapping_mul(8);
                gain[1] = decode_rice(gb, 2).wrapping_mul(8);

                let r = get_unary(gb, 0, 4);
                let c = gb.get_bits(2) as usize;
                if r >= 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                gain[2] = i32::from(LTP_GAIN_VALUES[r as usize][c]);

                gain[3] = decode_rice(gb, 2).wrapping_mul(8);
                gain[4] = decode_rice(gb, 1).wrapping_mul(8);

                self.ltp_lag[slot] = gb.get_bits(self.ltp_lag_length) as i32;
                self.ltp_lag[slot] = self.ltp_lag[slot].wrapping_add(4.max(opt_order as i32 + 1));
            }
        }

        // read first value and residuals in case of a random access block
        let mut start = 0u32;
        if bd.ra_block {
            start = opt_order.min(3);
            if sb_length <= start {
                // opt_order or sb_length may be corrupted, either way this
                // is unsupported and not well defined in the specification
                return Err(AVERROR_PATCHWELCOME);
            }
            if opt_order != 0 {
                let v = decode_rice(gb, (self.bits_per_raw_sample - 4) as u32);
                rset(&mut self.raw, bd.raw, v);
            }
            if opt_order > 1 {
                let k = s[0].wrapping_add(3).min(self.s_max);
                let v = decode_rice(gb, k);
                rset(&mut self.raw, bd.raw + 1, v);
            }
            if opt_order > 2 {
                let k = s[0].wrapping_add(1).min(self.s_max);
                let v = decode_rice(gb, k);
                rset(&mut self.raw, bd.raw + 2, v);
            }
        }

        // read all residuals
        if self.sconf.bgmc != 0 {
            let mut delta = [0u32; 8];
            let mut k = [0u32; 8];
            let b = av_clip((ceil_log2(bd.block_length) - 3) >> 1, 0, 5) as u32;

            let mut high = 0u32;
            let mut low = 0u32;
            let mut value = 0u32;
            bgmc_decode_init(gb, &mut high, &mut low, &mut value)?;

            let mut cur = bd.raw + i64::from(start);
            for sb in 0..sub_blocks {
                let sb_len = sb_length - if sb != 0 { 0 } else { start };
                k[sb] = if s[sb] > b { s[sb] - b } else { 0 };
                delta[sb] = 5u32.wrapping_sub(s[sb]).wrapping_add(k[sb]);
                if k[sb] >= 32 {
                    return Err(AVERROR_INVALIDDATA);
                }

                let cur_usize = cur.max(0) as usize;
                let dst: &mut [i32] = if cur_usize < self.raw.len() {
                    let end = (cur_usize + sb_len as usize).min(self.raw.len());
                    &mut self.raw[cur_usize..end]
                } else {
                    &mut []
                };
                bgmc_decode(
                    gb,
                    sb_len,
                    dst,
                    delta[sb],
                    sx[sb] as usize,
                    &mut high,
                    &mut low,
                    &mut value,
                    &mut self.bgmc,
                );

                cur += i64::from(sb_len);
            }

            bgmc_decode_end(gb);

            // read least significant bits and tails
            cur = bd.raw + i64::from(start);
            for sb in 0..sub_blocks {
                let cur_tail_code = u32::from(TAIL_CODE[sx[sb] as usize][delta[sb] as usize]);
                let cur_k = k[sb];
                let cur_s = s[sb];

                let mut pos = start;
                while pos < sb_length {
                    let mut res = rget(&self.raw, cur);

                    if res as u32 == cur_tail_code {
                        let max_msb = (2
                            + u32::from(sx[sb] > 2)
                            + u32::from(sx[sb] > 10))
                            << (5 - delta[sb]);

                        res = decode_rice(gb, cur_s);

                        if res >= 0 {
                            res = (res as u32).wrapping_add(max_msb << cur_k) as i32;
                        } else {
                            res = (res as u32).wrapping_sub((max_msb - 1) << cur_k) as i32;
                        }
                    } else {
                        if res as u32 > cur_tail_code {
                            res = res.wrapping_sub(1);
                        }

                        if res & 1 != 0 {
                            res = res.wrapping_neg();
                        }

                        res >>= 1;

                        if cur_k != 0 {
                            res = (res as u32).wrapping_mul(1u32 << cur_k) as i32;
                            res |= gb.get_bits_long(cur_k as i32) as i32;
                        }
                    }

                    rset(&mut self.raw, cur, res);
                    cur += 1;
                    pos += 1;
                }
                start = 0;
            }
        } else {
            let mut cur = bd.raw + i64::from(start);
            for sb in 0..sub_blocks {
                let mut pos = start;
                while pos < sb_length {
                    let v = decode_rice(gb, s[sb]);
                    rset(&mut self.raw, cur, v);
                    cur += 1;
                    pos += 1;
                }
                start = 0;
            }
        }

        Ok(())
    }

    /// `decode_var_block_data`: LTP reversal, PARCOR -> LPC, synthesis.
    fn decode_var_block_data(&mut self, bd: &mut BlockData) -> Result<(), i32> {
        let block_length = bd.block_length;
        let slot = bd.slot;
        let base = bd.raw;
        let max_order = self.sconf.max_order as usize;
        let opt_order = self.opt_order[slot] as i32;
        let mut smp = 0u32;

        // reverse long-term prediction
        if self.use_ltp[slot] != 0 {
            let lag = i64::from(self.ltp_lag[slot]);
            let gain = self.ltp_gain[slot];
            let mut ltp_smp = 2.max(lag) - 2; // FFMAX(lag - 2, 0)
            while ltp_smp < i64::from(block_length) {
                let center = ltp_smp - lag;
                let begin = 0.max(center - 2);
                let end = center + 3;
                let mut tab = 5 - (end - begin);
                let mut y: i64 = 1 << 6;

                let mut b = begin;
                while b < end {
                    let prod = (gain[tab as usize] as i64).wrapping_mul(rget(&self.raw, base + b) as i64);
                    y = (y as u64).wrapping_add(prod as u64) as i64;
                    b += 1;
                    tab += 1;
                }

                let cur = rget(&self.raw, base + ltp_smp);
                rset(&mut self.raw, base + ltp_smp, cur.wrapping_add((y >> 7) as i32));
                ltp_smp += 1;
            }
        }

        // reconstruct all samples from residuals
        if bd.ra_block {
            while smp < (opt_order as u32).min(block_length) {
                let mut y: i64 = 1 << 19;

                // C advances raw_samples each iteration, so raw_samples[-(sb+1)]
                // addresses already reconstructed in-block samples.
                for sb in 0..smp as i64 {
                    let prod = (self.lpc_cof[slot][sb as usize] as i64)
                        .wrapping_mul(rget(&self.raw, base + i64::from(smp) - (sb + 1)) as i64);
                    y = (y as u64).wrapping_add(prod as u64) as i64;
                }

                let cur = rget(&self.raw, base + i64::from(smp));
                rset(&mut self.raw, base + i64::from(smp), cur.wrapping_sub((y >> 20) as i32));
                parcor_to_lpc(smp as usize, &self.quant_cof[slot], &mut self.lpc_cof[slot]);
                smp += 1;
            }
        } else {
            for k in 0..opt_order as usize {
                parcor_to_lpc(k, &self.quant_cof[slot], &mut self.lpc_cof[slot]);
            }

            // store previous samples in case that they have to be altered
            if self.store_prev_samples[slot] != 0 {
                for i in 0..max_order {
                    self.prev_raw_samples[i] = rget(&self.raw, base - max_order as i64 + i as i64);
                }
            }

            // reconstruct difference signal for prediction (joint-stereo)
            if bd.js_blocks != 0 && bd.raw_other.is_some() {
                let other = bd.raw_other.unwrap_or(0);
                let (left, right) = if other > base { (base, other) } else { (other, base) };
                for sb in 1..=max_order as i64 {
                    let v = rget(&self.raw, right - sb).wrapping_sub(rget(&self.raw, left - sb));
                    rset(&mut self.raw, base - sb, v);
                }
            }

            // reconstruct shifted signal
            if self.shift_lsbs[slot] != 0 {
                let sh = self.shift_lsbs[slot];
                for sb in 1..=max_order as i64 {
                    let v = rget(&self.raw, base - sb);
                    rset(&mut self.raw, base - sb, v >> sh);
                }
            }
        }

        // reverse linear prediction coefficients for efficiency
        for sb in 0..opt_order as usize {
            self.lpc_cof_reversed[sb] = self.lpc_cof[slot][opt_order as usize - sb - 1];
        }

        // reconstruct raw samples
        let mut cur = base + i64::from(smp);
        let end = base + i64::from(block_length);
        while cur < end {
            let mut y: i64 = 1 << 19;

            for sb in 1..=opt_order as i64 {
                let cof = self.lpc_cof_reversed[opt_order as usize - sb as usize];
                let prod = (cof as i64).wrapping_mul(rget(&self.raw, cur - sb) as i64);
                y = (y as u64).wrapping_add(prod as u64) as i64;
            }

            let v = rget(&self.raw, cur);
            rset(&mut self.raw, cur, v.wrapping_sub((y >> 20) as i32));
            cur += 1;
        }

        // restore previous samples in case that they have been altered
        if self.store_prev_samples[slot] != 0 {
            for i in 0..max_order {
                rset(&mut self.raw, base - max_order as i64 + i as i64, self.prev_raw_samples[i]);
            }
        }

        Ok(())
    }

    /// `read_block`.
    fn read_block(&mut self, gb: &mut GetBitContext, bd: &mut BlockData) -> Result<(), i32> {
        self.shift_lsbs[bd.slot] = 0;

        if gb.bits_left() < 7 {
            return Err(AVERROR_INVALIDDATA);
        }

        let ret = if gb.get_bits1() != 0 {
            self.read_var_block_data(gb, bd)
        } else {
            self.read_const_block_data(gb, bd)
        };

        if self.sconf.mc_coding == 0 || self.js_switch {
            gb.align_get_bits();
        }
        ret
    }

    /// `decode_const_block_data`.
    fn decode_const_block_data(&mut self, bd: &mut BlockData) {
        let val = rget(&self.raw, bd.raw);
        for i in 1..bd.block_length {
            rset(&mut self.raw, bd.raw + i64::from(i), val);
        }
    }

    /// `decode_block`.
    fn decode_block(&mut self, gb: &mut GetBitContext, bd: &mut BlockData) -> Result<(), i32> {
        if self.const_block[bd.slot] != 0 {
            self.decode_const_block_data(bd);
        } else {
            self.decode_var_block_data(bd)?;
        }

        // TODO: read RLSLMS extension data (rejected at open, like upstream)

        if self.shift_lsbs[bd.slot] != 0 {
            let sh = self.shift_lsbs[bd.slot];
            for smp in 0..bd.block_length {
                let idx = bd.raw + i64::from(smp);
                let v = rget(&self.raw, idx);
                rset(&mut self.raw, idx, ((v as u32) << sh) as i32);
            }
        }
        let _ = gb;
        Ok(())
    }

    /// `read_decode_block`.
    fn read_decode_block(&mut self, gb: &mut GetBitContext, bd: &mut BlockData) -> Result<(), i32> {
        self.read_block(gb, bd)?;
        self.decode_block(gb, bd)
    }

    /// `zero_remaining`.
    fn zero_remaining(&mut self, b: usize, b_max: usize, div_blocks: &[u32], buf: i64) {
        let mut count = 0u32;
        for b in b..b_max {
            count = count.wrapping_add(div_blocks[b]);
        }
        for i in 0..count {
            rset(&mut self.raw, buf + i64::from(i), 0);
        }
    }

    /// `decode_blocks_ind`.
    fn decode_blocks_ind(
        &mut self,
        gb: &mut GetBitContext,
        ra_frame: bool,
        c: usize,
        div_blocks: &[u32],
    ) -> Result<(), i32> {
        let mut bd = BlockData {
            block_length: 0,
            ra_block: ra_frame,
            slot: 0,
            js_blocks: 0,
            raw: self.raw_samples(c) as i64,
            raw_other: None,
        };

        for b in 0..self.num_blocks as usize {
            bd.block_length = div_blocks[b];

            if let Err(e) = self.read_decode_block(gb, &mut bd) {
                // damaged block, write zero for the rest of the frame
                self.zero_remaining(b, self.num_blocks as usize, div_blocks, bd.raw);
                return Err(e);
            }
            bd.raw += i64::from(div_blocks[b]);
            bd.ra_block = false;
        }
        Ok(())
    }

    /// `decode_blocks`: decode a channel pair with joint-stereo support.
    fn decode_blocks(
        &mut self,
        gb: &mut GetBitContext,
        ra_frame: bool,
        c: usize,
        div_blocks: &[u32],
    ) -> Result<(), i32> {
        let mut offset = 0u32;
        let mut bd = [
            BlockData { block_length: 0, ra_block: ra_frame, slot: 0, js_blocks: 0, raw: 0, raw_other: None },
            BlockData { block_length: 0, ra_block: ra_frame, slot: 0, js_blocks: 0, raw: 0, raw_other: None },
        ];

        for b in 0..self.num_blocks as usize {
            bd[0].block_length = div_blocks[b];
            bd[1].block_length = div_blocks[b];

            bd[0].raw = self.raw_samples(c) as i64 + i64::from(offset);
            bd[1].raw = self.raw_samples(c + 1) as i64 + i64::from(offset);

            bd[0].raw_other = Some(bd[1].raw);
            bd[1].raw_other = Some(bd[0].raw);

            let ret = self
                .read_decode_block(gb, &mut bd[0])
                .and_then(|()| self.read_decode_block(gb, &mut bd[1]));

            if let Err(e) = ret {
                // damaged block, write zero for the rest of the frame
                self.zero_remaining(b, self.num_blocks as usize, div_blocks, bd[0].raw);
                self.zero_remaining(b, self.num_blocks as usize, div_blocks, bd[1].raw);
                return Err(e);
            }

            // reconstruct joint-stereo blocks
            if bd[0].js_blocks != 0 {
                for s in 0..div_blocks[b] as usize {
                    let idx0 = bd[0].raw + s as i64;
                    let idx1 = bd[1].raw + s as i64;
                    let v = (rget(&self.raw, idx1) as u32).wrapping_sub(rget(&self.raw, idx0) as u32);
                    rset(&mut self.raw, idx0, v as i32);
                }
            } else if bd[1].js_blocks != 0 {
                for s in 0..div_blocks[b] as usize {
                    let idx0 = bd[0].raw + s as i64;
                    let idx1 = bd[1].raw + s as i64;
                    let v = (rget(&self.raw, idx1) as u32).wrapping_add(rget(&self.raw, idx0) as u32);
                    rset(&mut self.raw, idx1, v as i32);
                }
            }

            offset = offset.wrapping_add(div_blocks[b]);
            bd[0].ra_block = false;
            bd[1].ra_block = false;
        }

        // store carryover raw samples for the first channel; the second
        // channel is handled by the caller.
        self.store_carryover(c);
        Ok(())
    }

    /// `read_channel_data`.
    fn read_channel_data(&mut self, gb: &mut GetBitContext, c: usize) -> Result<(), i32> {
        let channels = self.channels;
        let mut entries = 0usize;
        let mut cur = 0usize;
        let chan_pos_bits = ceil_log2(channels as u32);

        loop {
            if entries >= channels {
                break;
            }
            let stop = gb.get_bits1() as i32;
            self.chan_data[c][cur].stop_flag = stop;
            if stop != 0 {
                break;
            }

            let master = gb.get_bits_long(chan_pos_bits) as i32;
            self.chan_data[c][cur].master_channel = master;
            if master < 0 || master >= channels as i32 {
                return Err(AVERROR_INVALIDDATA);
            }

            if master != c as i32 {
                let cd = &mut self.chan_data[c][cur];
                cd.time_diff_flag = gb.get_bits1() as i32;
                cd.weighting[0] = als_weighting(gb, 1, 16);
                cd.weighting[1] = als_weighting(gb, 2, 14);
                cd.weighting[2] = als_weighting(gb, 1, 16);
                if cd.time_diff_flag != 0 {
                    cd.weighting[3] = als_weighting(gb, 1, 16);
                    cd.weighting[4] = als_weighting(gb, 1, 16);
                    cd.weighting[5] = als_weighting(gb, 1, 16);
                    cd.time_diff_sign = gb.get_bits1() as i32;
                    cd.time_diff_index = gb.get_bits(self.ltp_lag_length - 3) as i32 + 3;
                }
            }

            cur += 1;
            entries += 1;
        }

        if entries == channels {
            return Err(AVERROR_INVALIDDATA);
        }

        gb.align_get_bits();
        Ok(())
    }

    /// `revert_channel_correlation`.
    fn revert_channel_correlation(
        &mut self,
        bd: &mut BlockData,
        offset: i64,
        c: usize,
    ) -> Result<(), i32> {
        let channels = self.channels;
        let channel_size = self.channel_size;

        if self.reverted_channels[c] != 0 {
            return Ok(());
        }
        self.reverted_channels[c] = 1;

        let mut dep = 0usize;
        while dep < channels && self.chan_data[c][dep].stop_flag == 0 {
            let master = self.chan_data[c][dep].master_channel as usize;
            if master >= channels {
                return Err(AVERROR_INVALIDDATA);
            }
            self.revert_channel_correlation(bd, offset, master)?;
            dep += 1;
        }

        if dep == channels {
            return Err(AVERROR_INVALIDDATA);
        }

        bd.slot = c;
        bd.raw = self.raw_samples(c) as i64 + offset;

        let block_length = i64::from(bd.block_length);
        let mut dep = 0usize;
        while self.chan_data[c][dep].stop_flag == 0 {
            let cd = self.chan_data[c][dep];
            let mut begin: i64 = 1;
            let mut end: i64 = block_length - 1;
            let master_idx: i64 =
                self.raw_samples(cd.master_channel as usize) as i64 + offset;

            if cd.master_channel as usize == c {
                dep += 1;
                continue;
            }

            if cd.time_diff_flag != 0 {
                let mut t = i64::from(cd.time_diff_index);
                if cd.time_diff_sign != 0 {
                    t = -t;
                    if begin < t {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    begin -= t;
                } else {
                    if end < t {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    end -= t;
                }

                let mn = (begin - 1).min(begin - 1 + t);
                let mx = (end + 1).max(end + 1 + t);
                if master_idx + mn < 0
                    || master_idx + mx > (channels * channel_size) as i64
                {
                    return Err(AVERROR_INVALIDDATA);
                }

                let mut smp = begin;
                while smp < end {
                    let mut y: i64 = 1 << 6;
                    y = y.wrapping_add(
                        (cd.weighting[0] as i64).wrapping_mul(rget(&self.raw, master_idx + smp - 1) as i64),
                    );
                    y = y.wrapping_add(
                        (cd.weighting[1] as i64).wrapping_mul(rget(&self.raw, master_idx + smp) as i64),
                    );
                    y = y.wrapping_add(
                        (cd.weighting[2] as i64).wrapping_mul(rget(&self.raw, master_idx + smp + 1) as i64),
                    );
                    y = y.wrapping_add(
                        (cd.weighting[3] as i64).wrapping_mul(rget(&self.raw, master_idx + smp - 1 + t) as i64),
                    );
                    y = y.wrapping_add(
                        (cd.weighting[4] as i64).wrapping_mul(rget(&self.raw, master_idx + smp + t) as i64),
                    );
                    y = y.wrapping_add(
                        (cd.weighting[5] as i64)
                            .wrapping_mul(rget(&self.raw, master_idx + smp + 1 + t) as i64),
                    );

                    let idx = bd.raw + smp;
                    let v = rget(&self.raw, idx);
                    rset(&mut self.raw, idx, v.wrapping_add((y >> 7) as i32));
                    smp += 1;
                }
            } else {
                if begin - 1 < -(master_idx) || end + 1 > (channels * channel_size) as i64 - master_idx
                {
                    return Err(AVERROR_INVALIDDATA);
                }

                let mut smp = begin;
                while smp < end {
                    let mut y: i64 = 1 << 6;
                    y = y.wrapping_add(
                        (cd.weighting[0] as i64).wrapping_mul(rget(&self.raw, master_idx + smp - 1) as i64),
                    );
                    y = y.wrapping_add(
                        (cd.weighting[1] as i64).wrapping_mul(rget(&self.raw, master_idx + smp) as i64),
                    );
                    y = y.wrapping_add(
                        (cd.weighting[2] as i64).wrapping_mul(rget(&self.raw, master_idx + smp + 1) as i64),
                    );

                    let idx = bd.raw + smp;
                    let v = rget(&self.raw, idx);
                    rset(&mut self.raw, idx, v.wrapping_add((y >> 7) as i32));
                    smp += 1;
                }
            }

            dep += 1;
        }

        Ok(())
    }

    /// `read_diff_float_data`: floating point mantissa/exponent path.
    fn read_diff_float_data(
        &mut self,
        gb: &mut GetBitContext,
        ra_frame: bool,
    ) -> Result<(), i32> {
        let channels = self.channels;
        let frame_length = self.cur_frame_length as usize;
        let scale = sf_int2(0x1, 23);

        gb.skip_bits_long(32); // num_bytes_diff_float
        let use_acf = gb.get_bits1() != 0;

        if ra_frame {
            self.last_acf_mantissa.fill(0);
            self.last_shift_value.fill(0);
            self.mlz.flush_dict();
        }

        if channels as i32 * 8 > gb.bits_left() {
            return Err(AVERROR_INVALIDDATA);
        }

        for c in 0..channels {
            let base = self.raw_samples(c) as i64;

            if use_acf {
                // acf_flag
                if gb.get_bits1() != 0 {
                    let tmp = gb.get_bits(23) as i32;
                    self.last_acf_mantissa[c] = tmp;
                    self.acf[c] = sf_bits(tmp as u32);
                } else {
                    self.acf[c] = sf_bits(self.last_acf_mantissa[c] as u32);
                }
            } else {
                self.acf[c] = FLOAT_1;
            }

            let highest_byte = gb.get_bits(2) as i32;
            let part_a_flag = gb.get_bits1() != 0;
            let shift_amp = gb.get_bits1() != 0;

            if shift_amp {
                self.shift_value[c] = gb.get_bits(8) as i32;
                self.last_shift_value[c] = self.shift_value[c];
            } else {
                self.shift_value[c] = self.last_shift_value[c];
            }

            if part_a_flag {
                if gb.get_bits1() == 0 {
                    // uncompressed
                    for i in 0..frame_length {
                        if rget(&self.raw, base + i as i64) == 0 {
                            self.raw_mantissa[c][i] = gb.get_bits_long(32) as i32;
                        }
                    }
                } else {
                    // compressed
                    let mut nchars = 0i32;
                    for i in 0..frame_length {
                        if rget(&self.raw, base + i as i64) == 0 {
                            nchars += 4;
                        }
                    }
                    let got = mlz_decompression(&mut self.mlz, gb, nchars, &mut self.larray);
                    if got != nchars {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut j = 0usize;
                    for i in 0..frame_length {
                        if rget(&self.raw, base + i as i64) == 0 {
                            let b = self
                                .larray
                                .get(j..j + 4)
                                .ok_or(AVERROR_INVALIDDATA)?;
                            self.raw_mantissa[c][i] =
                                i32::from_be_bytes([b[0], b[1], b[2], b[3]]);
                            j += 4;
                        }
                    }
                }
            }

            // decode part B
            if highest_byte != 0 {
                for i in 0..frame_length {
                    let rv = rget(&self.raw, base + i as i64);
                    if rv != 0 {
                        // The following logic is taken from Table 14.45 and
                        // 14.46 from the ISO spec
                        if sf_cmp(self.acf[c], FLOAT_1) {
                            let nbit = av_log2(ffabsu(rv) as u32);
                            if nbit > 23 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            self.nbits[i] = 23 - nbit;
                        } else {
                            self.nbits[i] = 23;
                        }
                        self.nbits[i] = self.nbits[i].min(highest_byte * 8);
                    }
                }

                if gb.get_bits1() == 0 {
                    // uncompressed
                    for i in 0..frame_length {
                        if rget(&self.raw, base + i as i64) != 0 {
                            self.raw_mantissa[c][i] = gb.get_bitsz(self.nbits[i]) as i32;
                        }
                    }
                } else {
                    // compressed
                    let mut nchars = 0i32;
                    for i in 0..frame_length {
                        if rget(&self.raw, base + i as i64) != 0 {
                            nchars += self.nbits[i] / 8;
                            if self.nbits[i] & 7 != 0 {
                                nchars += 1;
                            }
                        }
                    }
                    let got = mlz_decompression(&mut self.mlz, gb, nchars, &mut self.larray);
                    if got != nchars {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut j = 0usize;
                    for i in 0..frame_length {
                        if rget(&self.raw, base + i as i64) != 0 {
                            let nbits = self.nbits[i];
                            let nbits_aligned = if nbits & 7 != 0 {
                                8 * (nbits / 8 + 1)
                            } else {
                                nbits
                            };
                            let mut acc: u64 = 0;
                            for _ in 0..nbits_aligned / 8 {
                                let v = self.larray.get(j).copied().ok_or(AVERROR_INVALIDDATA)?;
                                acc = (acc << 8) + u64::from(v);
                                j += 1;
                            }
                            acc >>= nbits_aligned - nbits;
                            self.raw_mantissa[c][i] = acc as i32;
                        }
                    }
                }
            }

            for i in 0..frame_length {
                let rv = rget(&self.raw, base + i as i64);
                let mut pcm_sf = sf_int2(i64::from(rv), 0);
                pcm_sf = sf_div(pcm_sf, scale);

                if rv != 0 {
                    if !sf_cmp(self.acf[c], FLOAT_1) {
                        pcm_sf = sf_multiply(self.acf[c], pcm_sf);
                    }

                    let sign = pcm_sf.sign as u32;
                    let mut e = pcm_sf.exp as u32;
                    let mut mantissa = ((pcm_sf.mant as u32) | 0x0080_0000)
                        .wrapping_add(self.raw_mantissa[c][i] as u32);

                    while mantissa >= 0x0100_0000 {
                        e = e.wrapping_add(1);
                        mantissa >>= 1;
                    }

                    if mantissa != 0 {
                        e = e.wrapping_add((self.shift_value[c] - 127) as u32);
                    }
                    mantissa &= 0x007F_FFFF;

                    let tmp_32 = (sign << 31) | (e.wrapping_add(EXP_BIAS as u32) << 23) | mantissa;
                    rset(&mut self.raw, base + i as i64, tmp_32 as i32);
                } else {
                    rset(&mut self.raw, base + i as i64, self.raw_mantissa[c][i]);
                }
            }
            gb.align_get_bits();
        }
        Ok(())
    }

    /// `read_frame_data`.
    fn read_frame_data(&mut self, gb: &mut GetBitContext, ra_frame: bool) -> Result<(), i32> {
        let channels = self.channels;
        let mut div_blocks = [0u32; 32];
        let mut js_blocks = [0u32; 2];
        let mut bs_info: u32 = 0;

        // skip the size of the ra unit if present in the frame
        if self.sconf.ra_flag == RA_FLAG_FRAMES && ra_frame {
            gb.skip_bits_long(32);
        }

        if self.sconf.mc_coding != 0 && self.sconf.joint_stereo != 0 {
            self.js_switch = gb.get_bits1() != 0;
            gb.align_get_bits();
        }

        if self.sconf.mc_coding == 0 || self.js_switch {
            let mut independent_bs: i32 = i32::from(self.sconf.joint_stereo == 0);
            if gb.bits_left() < 7 * channels as i32 * self.num_blocks as i32 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut c = 0usize;
            while c < channels {
                js_blocks[0] = 0;
                js_blocks[1] = 0;

                self.get_block_sizes(gb, &mut div_blocks, &mut bs_info);

                // if joint_stereo and block_switching is set, independent
                // decoding is signaled via the first bit of bs_info
                if self.sconf.joint_stereo != 0
                    && self.sconf.block_switching != 0
                    && (bs_info >> 31) != 0
                {
                    independent_bs = 2;
                }

                // if this is the last channel, it has to be decoded
                // independently
                if c == channels - 1 || (c & 1) != 0 {
                    independent_bs = 1;
                }

                if independent_bs != 0 {
                    self.decode_blocks_ind(gb, ra_frame, c, &div_blocks)?;
                    independent_bs -= 1;
                } else {
                    self.decode_blocks(gb, ra_frame, c, &div_blocks)?;
                    c += 1;
                }

                // store carryover raw samples
                self.store_carryover(c);
                self.highest_decoded_channel = c as i32;
                c += 1;
            }
        } else {
            // multi-channel coding
            let mut bd = BlockData {
                block_length: 0,
                ra_block: ra_frame,
                slot: 0,
                js_blocks: 0,
                raw: 0,
                raw_other: None,
            };
            let mut offset = 0u32;

            self.reverted_channels[..channels].fill(0);

            self.get_block_sizes(gb, &mut div_blocks, &mut bs_info);

            for b in 0..self.num_blocks as usize {
                bd.block_length = div_blocks[b];
                if bd.block_length == 0 {
                    continue;
                }

                for c in 0..channels {
                    bd.slot = c;
                    bd.raw = self.raw_samples(c) as i64 + i64::from(offset);
                    bd.raw_other = None;

                    self.read_block(gb, &mut bd)?;
                    self.read_channel_data(gb, c)?;
                }

                for c in 0..channels {
                    self.revert_channel_correlation(&mut bd, i64::from(offset), c)?;
                }

                for c in 0..channels {
                    bd.slot = c;
                    bd.raw = self.raw_samples(c) as i64 + i64::from(offset);

                    self.decode_block(gb, &mut bd)?;
                    self.highest_decoded_channel = self.highest_decoded_channel.max(c as i32);
                }

                self.reverted_channels[..channels].fill(0);
                offset = offset.wrapping_add(div_blocks[b]);
                bd.ra_block = false;
            }

            // store carryover raw samples
            for c in 0..channels {
                self.store_carryover(c);
            }
        }

        if self.sconf.floating != 0 {
            self.read_diff_float_data(gb, ra_frame)?;
        }

        if gb.bits_left() < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        Ok(())
    }

    /// `decode_frame`: decode one ALS frame from `data`.
    /// Returns the frame and the number of bytes consumed.
    fn decode_frame(&mut self, data: &[u8]) -> Result<(AVFrame, usize), i32> {
        let mut gb = GetBitContext::init_get_bits(data);

        // In the case that the distance between random access frames is set
        // to zero (ra_distance == 0) no frame is treated as a random access
        // frame. For the first frame, if prediction is used, all samples used
        // from the previous frame are assumed to be zero.
        let ra_frame = self.sconf.ra_distance != 0
            && (self.frame_id % self.sconf.ra_distance as u32) == 0;

        // the last frame to decode might have a different length
        if self.sconf.samples != 0xFFFF_FFFF {
            let rem = (self.sconf.samples as u64)
                .wrapping_sub(self.frame_id as u64 * self.sconf.frame_length as u64);
            self.cur_frame_length = rem.min(self.sconf.frame_length as u64) as u32;
        } else {
            self.cur_frame_length = self.sconf.frame_length as u32;
        }

        self.highest_decoded_channel = -1;

        // decode the frame data
        let invalid_frame = self.read_frame_data(&mut gb, ra_frame).is_err();

        if self.highest_decoded_channel == -1 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.frame_id = self.frame_id.wrapping_add(1);

        // transform decoded frame into output format
        let frame = self.build_output_frame()?;

        // bytes_read: on an invalid frame upstream consumes the whole packet
        let bytes_read = if invalid_frame {
            data.len()
        } else {
            ((gb.get_bits_count() + 7) >> 3) as usize
        };

        Ok((frame, bytes_read))
    }

    /// `INTERLEAVE_OUTPUT`: build the packed output frame.
    fn build_output_frame(&mut self) -> Result<AVFrame, i32> {
        let channels = self.channels;
        let nb = self.cur_frame_length as usize;
        let bps = if self.bits_per_raw_sample <= 16 { 2 } else { 4 };
        let shift = (bps as i32 * 8) - self.bits_per_raw_sample;
        if nb == 0 {
            // ff_get_buffer() rejects empty frames
            return Err(AVERROR_EINVAL);
        }

        let size = nb
            .checked_mul(channels)
            .and_then(|v| v.checked_mul(bps))
            .ok_or(AVERROR_INVALIDDATA)?;
        let mut out = vec![0u8; size];

        for sample in 0..nb {
            for c in 0..channels {
                let ch = if self.cs_switch {
                    *self.sconf.chan_pos.get(c).unwrap_or(&0) as usize
                } else {
                    c
                };
                let v = rget(&self.raw, (self.raw_samples(ch) + sample) as i64);
                let v = (v as u32).wrapping_mul(1u32 << shift);
                let pos = (sample * channels + c) * bps;
                if bps == 2 {
                    out[pos..pos + 2].copy_from_slice(&(v as i16).to_le_bytes());
                } else {
                    out[pos..pos + 4].copy_from_slice(&(v as i32).to_le_bytes());
                }
            }
        }

        let mut frame = AVFrame::new();
        frame.format = self.sample_fmt;
        frame.nb_samples = self.cur_frame_length as i32;
        frame.channels = channels as i32;
        frame.sample_rate = self.sample_rate;
        frame.channel_layout = self.out_channel_layout;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.linesize[0] = size as i32;
        Ok(frame)
    }
}

/// `ffabsu` (libavutil/common.h): absolute value as unsigned.
fn ffabsu(x: i32) -> u32 {
    if x < 0 { (x as u32).wrapping_neg() } else { x as u32 }
}

impl Decoder for AlsDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.queue.clear();
        self.flushed = false;
        self.frame_id = 0;
        self.num_blocks = 0;
        self.js_switch = false;
        self.cs_switch = false;
        self.highest_decoded_channel = -1;
        self.init(par)?;
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        if self.par.is_none() {
            return Err(AVERROR_EINVAL);
        }
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let data = pkt.data();
                if data.is_empty() {
                    return Ok(());
                }
                let mut pos = 0usize;
                while pos < data.len() {
                    let (mut frame, consumed) = self.decode_frame(&data[pos..])?;
                    frame.pts = pkt.pts;
                    self.queue.push_back(frame);
                    if consumed == 0 || consumed >= data.len() - pos {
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
        // upstream `flush`: reset the frame id after seeking
        self.frame_id = 0;
    }

    fn codec_id(&self) -> i32 {
        self.par
            .as_ref()
            .map_or(AV_CODEC_ID_MP4ALS, |p| p.codec_id)
    }

    fn name(&self) -> &'static str {
        "als"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rice codeword bit patterns against the C `decode_rice` formula.
    #[test]
    fn rice_roundtrip_against_reference() {
        // Build a bit writer for the exact fields decode_rice reads:
        // unary(q) = q one-bits terminated by a zero (get_unary stop=0),
        // then the r bit and k-1 extra bits.
        fn pack(q: u32, extra: u32, r: u32, k: u32) -> Vec<u8> {
            let mut bits: Vec<u8> = Vec::new();
            for _ in 0..q {
                bits.push(1);
            }
            bits.push(0);
            if k != 0 {
                bits.push((r & 1) as u8);
            }
            for i in (0..k.saturating_sub(1)).rev() {
                bits.push(((extra >> i) & 1) as u8);
            }
            while bits.len() % 8 != 0 {
                bits.push(0);
            }
            bits.chunks(8)
                .map(|c| c.iter().fold(0u8, |a, &b| (a << 1) | b))
                .collect()
        }

        for k in 0..8u32 {
            for q in 0..5u32 {
                for extra in 0..(1u32 << k.saturating_sub(1)) {
                    for r in 0..2u32 {
                        let data = pack(q, extra, r, k);
                        let mut gb = GetBitContext::init_get_bits(&data);
                        let got = decode_rice(&mut gb, k);
                        // expected per the C algorithm
                        let mut qq = q;
                        if k > 1 {
                            qq = (qq << (k - 1)) | extra;
                        } else if k == 0 {
                            qq >>= 1;
                        }
                        let rr = if k != 0 { r } else { u32::from(q & 1 == 0) };
                        let want = if rr != 0 { qq as i32 } else { !qq as i32 };
                        assert_eq!(got, want, "k={k} q={q} extra={extra} r={r}");
                    }
                }
            }
        }
    }

    #[test]
    fn parcor_to_lpc_small() {
        // k=0: cof[0] = par[0]
        let par = [1234i32, 0, 0];
        let mut cof = [0i32; 3];
        parcor_to_lpc(0, &par, &mut cof);
        assert_eq!(cof[0], 1234);
        // k=1: j=0 == i -> cof[0] += (par[1]*cof[0] + (1<<19)) >> 20
        let mut cof = [1000i32, 0, 0];
        parcor_to_lpc(1, &par, &mut cof);
        assert_eq!(cof[1], par[1]);
        assert_eq!(
            cof[0],
            1000 + (((par[1] as i64) * 1000 + (1 << 19)) >> 20) as i32
        );
    }

    #[test]
    fn softfloat_multiply_matches_c_algorithm() {
        // Golden value computed with the exact C `multiply()` algorithm:
        // a = bits2sf(1.5f) = {0, 0x400000, 127}, b = bits2sf(1.25f) =
        // {0, 0x200000, 127} -> mantissa_temp = 2^43, bit_count = 44,
        // cutoff = 20, mantissa = 0x800000, biased exp = clip(251) = 127
        // -> return_val = 0xBF800000 -> sf_bits = {1, 0, 127}.
        let a = sf_bits(1.5f32.to_bits());
        let b = sf_bits(1.25f32.to_bits());
        let p = sf_multiply(a, b);
        assert_eq!(p, SoftFloat { sign: 1, mant: 0, exp: 127 });
        // a zero mantissa product returns FLOAT_0
        assert_eq!(sf_multiply(a, sf_bits(2.0f32.to_bits())), FLOAT_0);
    }

    #[test]
    fn mpeg4audio_als_extradata_parses() {
        // object type 36, sr index 15 + 48000, chan_config 0, then ALS header
        // matching the FATE conformance extradata prefix.
        let extra = [
            0xF8, 0x9E, 0x01, 0x77, 0x00, 0x00, 0x41, 0x4C, 0x53, 0x00, 0x00, 0x00, 0xBB, 0x80,
            0x00, 0x0A, 0xD8, 0xFD, 0x00, 0x01, 0x24, 0x07, 0xFF, 0x01, 0x20, 0x7F, 0x10, 0x80,
        ];
        let (c, off) = mpeg4audio_get_config(&extra, true).unwrap();
        assert_eq!(c.object_type, AOT_ALS);
        assert_eq!(c.sample_rate, 48000);
        assert_eq!(c.channels, 2);
        assert_eq!(off, 48);
    }

    #[test]
    fn garbage_extradata_never_panics() {
        let mut seed = 0x1234_5678u64;
        for len in 0..64usize {
            let extra: Vec<u8> = (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 33) as u8
                })
                .collect();
            let mut d = AlsDecoder::new();
            let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP4ALS);
            par.extradata = extra;
            let _ = d.open(&par);
        }
    }

    #[test]
    fn lifecycle_without_open_is_einval() {
        let mut d = AlsDecoder::new();
        assert_eq!(d.send_packet(Some(&AVPacket::new(&[0u8; 8]))), Err(AVERROR_EINVAL));
        assert_eq!(d.send_packet(None), Err(AVERROR_EINVAL));
        assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    }

    #[test]
    fn interleave_shift_paths() {
        // 24-bit output: 32-bit samples left-shifted by 8 (S32 container).
        let mut d = AlsDecoder::new();
        d.channels = 2;
        d.cur_frame_length = 2;
        d.bits_per_raw_sample = 24;
        d.sample_fmt = AV_SAMPLE_FMT_S32;
        d.channel_size = 2;
        d.sconf.max_order = 0;
        d.raw = vec![0x0012_3456, -2, 7, 0x1234];
        let f = d.build_output_frame().unwrap();
        assert_eq!(f.format, AV_SAMPLE_FMT_S32);
        assert_eq!(f.nb_samples, 2);
        let vals: Vec<i32> = f
            .plane(0)
            .chunks(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(
            vals,
            vec![
                0x1234_5600,
                (7u32 << 8) as i32,
                ((-2i32) as u32).wrapping_mul(256) as i32,
                0x1234 << 8
            ]
        );

        // 16-bit output truncates to i16 (sample format S16).
        let mut d = AlsDecoder::new();
        d.channels = 1;
        d.cur_frame_length = 3;
        d.bits_per_raw_sample = 16;
        d.sample_fmt = AV_SAMPLE_FMT_S16;
        d.channel_size = 3;
        d.sconf.max_order = 0;
        d.raw = vec![0x1_2345, -1, 0x7FFF];
        let f = d.build_output_frame().unwrap();
        let vals: Vec<i16> = f
            .plane(0)
            .chunks(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(vals, vec![0x2345, -1, 0x7FFF]);

        // floating point: 32-bit words copied verbatim (FLT).
        let mut d = AlsDecoder::new();
        d.channels = 1;
        d.cur_frame_length = 1;
        d.bits_per_raw_sample = 32;
        d.sample_fmt = AV_SAMPLE_FMT_FLT;
        d.channel_size = 1;
        d.sconf.max_order = 0;
        d.raw = vec![0x3FC0_0000];
        let f = d.build_output_frame().unwrap();
        assert_eq!(f.format, AV_SAMPLE_FMT_FLT);
        assert_eq!(f.plane(0), &0x3FC0_0000i32.to_le_bytes());

        // channel sorting (`cs_switch` + `chan_pos`) permutes the output.
        let mut d = AlsDecoder::new();
        d.channels = 2;
        d.cur_frame_length = 1;
        d.bits_per_raw_sample = 16;
        d.sample_fmt = AV_SAMPLE_FMT_S16;
        d.channel_size = 1;
        d.sconf.max_order = 0;
        d.cs_switch = true;
        d.sconf.chan_pos = vec![1, 0];
        d.raw = vec![10, 20];
        let f = d.build_output_frame().unwrap();
        let vals: Vec<i16> = f
            .plane(0)
            .chunks(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(vals, vec![20, 10]);
    }

    #[test]
    fn tables_have_expected_shape() {
        assert_eq!(PARCOR_SCALED_VALUES.len(), 128);
        assert_eq!(MCC_WEIGHTINGS.len(), 32);
        assert_eq!(TAIL_CODE.len(), 16);
        assert_eq!(CF_TABLES_1[0][0], 16384);
        assert_eq!(CF_TABLES_1[0][128], 0);
        assert_eq!(CF_TABLES_2[7][192], 0);
        assert_eq!(CF_TABLES_3[4][256], 0);
        // cumulative frequencies are monotonically decreasing
        for sx in 0..16 {
            let len = match sx {
                0..=2 => 129,
                3..=10 => 193,
                _ => 257,
            };
            for i in 1..len {
                assert!(cf_table(sx, i) <= cf_table(sx, i - 1), "sx={sx} i={i}");
            }
        }
    }
}
