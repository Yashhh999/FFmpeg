//! SBC encoder - literal port of `libavcodec/sbcenc.c` plus its DSP
//! building bricks from `libavcodec/sbcdsp.c` and the shared bit
//! allocation / CRC helpers of `libavcodec/sbc.c` (release/9.1).
//!
//! Pairs with the SBC decoder in [`crate::sbc`]. The analysis filterbank
//! constants are the `sbcdsp_analysis_consts_fixed{4,8}_simd_{even,odd}`
//! tables of `sbcdsp_data.h`, computed from the same double literals with
//! the same `F_PROTO`/`F_COS` fixed-point macros the C compiler evaluates.
//!
//! AVOptions covered (from [`SbcEncoderOptions`]): `sbc_delay`
//! (`max_delay`, AV_OPT_TYPE_DURATION, default 13000 us, range
//! 1000..13000), `msbc` (bool) and the `msbc` profile
//! (`AV_PROFILE_SBC_MSBC` via [`AVCodecParameters::profile`]); plus
//! `global_quality` which overrides the derived bitpool when positive.
//! `bit_rate`, `sample_rate` and the channel layout come from
//! [`AVCodecParameters`].
//!
//! Input is `AV_SAMPLE_FMT_S16` interleaved PCM. Like the generic
//! `encode.c` audio FIFO used by the ffmpeg CLI, [`SbcEncoder::send_frame`]
//! splits incoming frames into `frame_size` units; a trailing partial frame
//! is dropped on flush, exactly like `sbc_encode_frame()` returning 0 for an
//! undersized frame (the encoder advertises `AV_CODEC_CAP_SMALL_LAST_FRAME`).

#![allow(clippy::unreadable_literal, clippy::approx_constant)] // sbcdsp_data.h literals verbatim

use crate::sbc::sbc_crc8;
use crate::sbc_tables::{SBC_OFFSET4, SBC_OFFSET8};
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SBC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket,
    AVRational,
};
use std::collections::VecDeque;

/// `AV_PROFILE_SBC_MSBC` (`libavcodec/defs.h`).
pub const AV_PROFILE_SBC_MSBC: i32 = 1;

const SBC_X_BUFFER_SIZE: usize = 328;
const SCALE_OUT_BITS: i32 = 15;
const SBC_PROTO_FIXED_SCALE: i32 = 16;
const SBC_COS_TABLE_FIXED_SCALE: i32 = 15;
const MSBC_BLOCKS: u8 = 15;

const SBC_SYNCWORD: u8 = 0x9C;
const MSBC_SYNCWORD: u8 = 0xAD;

const MONO: u8 = 0;
const DUAL_CHANNEL: u8 = 1;
const STEREO: u8 = 2;
const JOINT_STEREO: u8 = 3;

const LOUDNESS: u8 = 0;
const SNR: u8 = 1;

/// `FF_QP2LAMBDA`.
const FF_QP2LAMBDA: i32 = 118;

/// `sbc_samplerates[]` (trailing 0 terminator dropped).
pub const SBC_SAMPLE_RATES: [i32; 4] = [16000, 32000, 44100, 48000];

/// `AVERROR(EIO)` (only reachable for an invalid internal subband count).
const AVERROR_EIO: i32 = -5;

/// `F_PROTO(x)`: `(int32_t)(((x) * 2) * (1 << 15) + 0.5)` narrowed to int16.
#[inline]
fn fp(x: f64) -> i16 {
    (((x * 2.0) * f64::from(1i32 << 15)) + 0.5) as i32 as i16
}

/// `F_COS(x)`: `(int32_t)((x) * (1 << 15) + 0.5)` narrowed to int16.
#[inline]
fn fc(x: f64) -> i16 {
    ((x * f64::from(1i32 << 15)) + 0.5) as i32 as i16
}

// ---------------------------------------------------------------------------
// `sbcdsp_data.h` analysis constants. Generated mechanically from the C
// source so the double literals and their grouping are untouched.
// ---------------------------------------------------------------------------

fn consts_4_simd_even() -> [i16; 56] {
    let c0 = 1.0932568993;
    let c1 = 1.3056875580;
    let c2 = 1.3056875580;
    let c3 = 1.6772280856;
    [
        fp(0.00000000E+00 * c0),
        fp(3.83720193E-03 * c0),
        fp(5.36548976E-04 * c1),
        fp(2.73370904E-03 * c1),
        fp(3.06012286E-03 * c2),
        fp(3.89205149E-03 * c2),
        fp(0.00000000E+00 * c3),
        -fp(1.49188357E-03 * c3),
        fp(1.09137620E-02 * c0),
        fp(2.58767811E-02 * c0),
        fp(2.04385087E-02 * c1),
        fp(3.21939290E-02 * c1),
        fp(7.76463494E-02 * c2),
        fp(6.13245186E-03 * c2),
        fp(0.00000000E+00 * c3),
        -fp(2.88757392E-02 * c3),
        fp(1.35593274E-01 * c0),
        fp(2.94315332E-01 * c0),
        fp(1.94987841E-01 * c1),
        fp(2.81828203E-01 * c1),
        -fp(1.94987841E-01 * c2),
        fp(2.81828203E-01 * c2),
        fp(0.00000000E+00 * c3),
        -fp(2.46636662E-01 * c3),
        -fp(1.35593274E-01 * c0),
        fp(2.58767811E-02 * c0),
        -fp(7.76463494E-02 * c1),
        fp(6.13245186E-03 * c1),
        -fp(2.04385087E-02 * c2),
        fp(3.21939290E-02 * c2),
        fp(0.00000000E+00 * c3),
        fp(2.88217274E-02 * c3),
        -fp(1.09137620E-02 * c0),
        fp(3.83720193E-03 * c0),
        -fp(3.06012286E-03 * c1),
        fp(3.89205149E-03 * c1),
        -fp(5.36548976E-04 * c2),
        fp(2.73370904E-03 * c2),
        fp(0.00000000E+00 * c3),
        -fp(1.86581691E-03 * c3),
        fc(0.7071067812 / c0),
        fc(0.9238795325 / c1),
        -fc(0.7071067812 / c0),
        fc(0.3826834324 / c1),
        -fc(0.7071067812 / c0),
        -fc(0.3826834324 / c1),
        fc(0.7071067812 / c0),
        -fc(0.9238795325 / c1),
        fc(0.3826834324 / c2),
        -fc(1.0000000000 / c3),
        -fc(0.9238795325 / c2),
        -fc(1.0000000000 / c3),
        fc(0.9238795325 / c2),
        -fc(1.0000000000 / c3),
        -fc(0.3826834324 / c2),
        -fc(1.0000000000 / c3),
    ]
}

fn consts_4_simd_odd() -> [i16; 56] {
    let c0 = 1.3056875580;
    let c1 = 1.6772280856;
    let c2 = 1.0932568993;
    let c3 = 1.3056875580;
    [
        fp(2.73370904E-03 * c0),
        fp(5.36548976E-04 * c0),
        -fp(1.49188357E-03 * c1),
        fp(0.00000000E+00 * c1),
        fp(3.83720193E-03 * c2),
        fp(1.09137620E-02 * c2),
        fp(3.89205149E-03 * c3),
        fp(3.06012286E-03 * c3),
        fp(3.21939290E-02 * c0),
        fp(2.04385087E-02 * c0),
        -fp(2.88757392E-02 * c1),
        fp(0.00000000E+00 * c1),
        fp(2.58767811E-02 * c2),
        fp(1.35593274E-01 * c2),
        fp(6.13245186E-03 * c3),
        fp(7.76463494E-02 * c3),
        fp(2.81828203E-01 * c0),
        fp(1.94987841E-01 * c0),
        -fp(2.46636662E-01 * c1),
        fp(0.00000000E+00 * c1),
        fp(2.94315332E-01 * c2),
        -fp(1.35593274E-01 * c2),
        fp(2.81828203E-01 * c3),
        -fp(1.94987841E-01 * c3),
        fp(6.13245186E-03 * c0),
        -fp(7.76463494E-02 * c0),
        fp(2.88217274E-02 * c1),
        fp(0.00000000E+00 * c1),
        fp(2.58767811E-02 * c2),
        -fp(1.09137620E-02 * c2),
        fp(3.21939290E-02 * c3),
        -fp(2.04385087E-02 * c3),
        fp(3.89205149E-03 * c0),
        -fp(3.06012286E-03 * c0),
        -fp(1.86581691E-03 * c1),
        fp(0.00000000E+00 * c1),
        fp(3.83720193E-03 * c2),
        fp(0.00000000E+00 * c2),
        fp(2.73370904E-03 * c3),
        -fp(5.36548976E-04 * c3),
        fc(0.9238795325 / c0),
        -fc(1.0000000000 / c1),
        fc(0.3826834324 / c0),
        -fc(1.0000000000 / c1),
        -fc(0.3826834324 / c0),
        -fc(1.0000000000 / c1),
        -fc(0.9238795325 / c0),
        -fc(1.0000000000 / c1),
        fc(0.7071067812 / c2),
        fc(0.3826834324 / c3),
        -fc(0.7071067812 / c2),
        -fc(0.9238795325 / c3),
        -fc(0.7071067812 / c2),
        fc(0.9238795325 / c3),
        fc(0.7071067812 / c2),
        -fc(0.3826834324 / c3),
    ]
}

fn consts_8_simd_even() -> [i16; 144] {
    let c0 = 2.7906148894;
    let c1 = 2.4270044280;
    let c2 = 2.8015616024;
    let c3 = 3.1710363741;
    let c4 = 2.5377944043;
    let c5 = 2.4270044280;
    let c6 = 2.8015616024;
    let c7 = 3.1710363741;
    [
        fp(0.00000000E+00 * c0),
        fp(2.01182542E-03 * c0),
        fp(1.56575398E-04 * c1),
        fp(1.78371725E-03 * c1),
        fp(3.43256425E-04 * c2),
        fp(1.47640169E-03 * c2),
        fp(5.54620202E-04 * c3),
        fp(1.13992507E-03 * c3),
        -fp(8.23919506E-04 * c4),
        fp(0.00000000E+00 * c4),
        fp(2.10371989E-03 * c5),
        fp(3.49717454E-03 * c5),
        fp(1.99454554E-03 * c6),
        fp(1.64973098E-03 * c6),
        fp(1.61656283E-03 * c7),
        fp(1.78805361E-04 * c7),
        fp(5.65949473E-03 * c0),
        fp(1.29371806E-02 * c0),
        fp(8.02941163E-03 * c1),
        fp(1.53184106E-02 * c1),
        fp(1.04584443E-02 * c2),
        fp(1.62208471E-02 * c2),
        fp(1.27472335E-02 * c3),
        fp(1.59045603E-02 * c3),
        -fp(1.46525263E-02 * c4),
        fp(0.00000000E+00 * c4),
        fp(8.85757540E-03 * c5),
        fp(5.31873032E-02 * c5),
        fp(2.92408442E-03 * c6),
        fp(3.90751381E-02 * c6),
        -fp(4.91578024E-03 * c7),
        fp(2.61098752E-02 * c7),
        fp(6.79989431E-02 * c0),
        fp(1.46955068E-01 * c0),
        fp(8.29847578E-02 * c1),
        fp(1.45389847E-01 * c1),
        fp(9.75753918E-02 * c2),
        fp(1.40753505E-01 * c2),
        fp(1.11196689E-01 * c3),
        fp(1.33264415E-01 * c3),
        -fp(1.23264548E-01 * c4),
        fp(0.00000000E+00 * c4),
        fp(1.45389847E-01 * c5),
        -fp(8.29847578E-02 * c5),
        fp(1.40753505E-01 * c6),
        -fp(9.75753918E-02 * c6),
        fp(1.33264415E-01 * c7),
        -fp(1.11196689E-01 * c7),
        -fp(6.79989431E-02 * c0),
        fp(1.29371806E-02 * c0),
        -fp(5.31873032E-02 * c1),
        fp(8.85757540E-03 * c1),
        -fp(3.90751381E-02 * c2),
        fp(2.92408442E-03 * c2),
        -fp(2.61098752E-02 * c3),
        -fp(4.91578024E-03 * c3),
        fp(1.46404076E-02 * c4),
        fp(0.00000000E+00 * c4),
        fp(1.53184106E-02 * c5),
        -fp(8.02941163E-03 * c5),
        fp(1.62208471E-02 * c6),
        -fp(1.04584443E-02 * c6),
        fp(1.59045603E-02 * c7),
        -fp(1.27472335E-02 * c7),
        -fp(5.65949473E-03 * c0),
        fp(2.01182542E-03 * c0),
        -fp(3.49717454E-03 * c1),
        fp(2.10371989E-03 * c1),
        -fp(1.64973098E-03 * c2),
        fp(1.99454554E-03 * c2),
        -fp(1.78805361E-04 * c3),
        fp(1.61656283E-03 * c3),
        -fp(9.02154502E-04 * c4),
        fp(0.00000000E+00 * c4),
        fp(1.78371725E-03 * c5),
        -fp(1.56575398E-04 * c5),
        fp(1.47640169E-03 * c6),
        -fp(3.43256425E-04 * c6),
        fp(1.13992507E-03 * c7),
        -fp(5.54620202E-04 * c7),
        fc(0.7071067812 / c0),
        fc(0.8314696123 / c1),
        -fc(0.7071067812 / c0),
        -fc(0.1950903220 / c1),
        -fc(0.7071067812 / c0),
        -fc(0.9807852804 / c1),
        fc(0.7071067812 / c0),
        -fc(0.5555702330 / c1),
        fc(0.7071067812 / c0),
        fc(0.5555702330 / c1),
        -fc(0.7071067812 / c0),
        fc(0.9807852804 / c1),
        -fc(0.7071067812 / c0),
        fc(0.1950903220 / c1),
        fc(0.7071067812 / c0),
        -fc(0.8314696123 / c1),
        fc(0.9238795325 / c2),
        fc(0.9807852804 / c3),
        fc(0.3826834324 / c2),
        fc(0.8314696123 / c3),
        -fc(0.3826834324 / c2),
        fc(0.5555702330 / c3),
        -fc(0.9238795325 / c2),
        fc(0.1950903220 / c3),
        -fc(0.9238795325 / c2),
        -fc(0.1950903220 / c3),
        -fc(0.3826834324 / c2),
        -fc(0.5555702330 / c3),
        fc(0.3826834324 / c2),
        -fc(0.8314696123 / c3),
        fc(0.9238795325 / c2),
        -fc(0.9807852804 / c3),
        -fc(1.0000000000 / c4),
        fc(0.5555702330 / c5),
        -fc(1.0000000000 / c4),
        -fc(0.9807852804 / c5),
        -fc(1.0000000000 / c4),
        fc(0.1950903220 / c5),
        -fc(1.0000000000 / c4),
        fc(0.8314696123 / c5),
        -fc(1.0000000000 / c4),
        -fc(0.8314696123 / c5),
        -fc(1.0000000000 / c4),
        -fc(0.1950903220 / c5),
        -fc(1.0000000000 / c4),
        fc(0.9807852804 / c5),
        -fc(1.0000000000 / c4),
        -fc(0.5555702330 / c5),
        fc(0.3826834324 / c6),
        fc(0.1950903220 / c7),
        -fc(0.9238795325 / c6),
        -fc(0.5555702330 / c7),
        fc(0.9238795325 / c6),
        fc(0.8314696123 / c7),
        -fc(0.3826834324 / c6),
        -fc(0.9807852804 / c7),
        -fc(0.3826834324 / c6),
        fc(0.9807852804 / c7),
        fc(0.9238795325 / c6),
        -fc(0.8314696123 / c7),
        -fc(0.9238795325 / c6),
        fc(0.5555702330 / c7),
        fc(0.3826834324 / c6),
        -fc(0.1950903220 / c7),
    ]
}

fn consts_8_simd_odd() -> [i16; 144] {
    let c0 = 2.5377944043;
    let c1 = 2.4270044280;
    let c2 = 2.8015616024;
    let c3 = 3.1710363741;
    let c4 = 2.7906148894;
    let c5 = 2.4270044280;
    let c6 = 2.8015616024;
    let c7 = 3.1710363741;
    [
        fp(0.00000000E+00 * c0),
        -fp(8.23919506E-04 * c0),
        fp(1.56575398E-04 * c1),
        fp(1.78371725E-03 * c1),
        fp(3.43256425E-04 * c2),
        fp(1.47640169E-03 * c2),
        fp(5.54620202E-04 * c3),
        fp(1.13992507E-03 * c3),
        fp(2.01182542E-03 * c4),
        fp(5.65949473E-03 * c4),
        fp(2.10371989E-03 * c5),
        fp(3.49717454E-03 * c5),
        fp(1.99454554E-03 * c6),
        fp(1.64973098E-03 * c6),
        fp(1.61656283E-03 * c7),
        fp(1.78805361E-04 * c7),
        fp(0.00000000E+00 * c0),
        -fp(1.46525263E-02 * c0),
        fp(8.02941163E-03 * c1),
        fp(1.53184106E-02 * c1),
        fp(1.04584443E-02 * c2),
        fp(1.62208471E-02 * c2),
        fp(1.27472335E-02 * c3),
        fp(1.59045603E-02 * c3),
        fp(1.29371806E-02 * c4),
        fp(6.79989431E-02 * c4),
        fp(8.85757540E-03 * c5),
        fp(5.31873032E-02 * c5),
        fp(2.92408442E-03 * c6),
        fp(3.90751381E-02 * c6),
        -fp(4.91578024E-03 * c7),
        fp(2.61098752E-02 * c7),
        fp(0.00000000E+00 * c0),
        -fp(1.23264548E-01 * c0),
        fp(8.29847578E-02 * c1),
        fp(1.45389847E-01 * c1),
        fp(9.75753918E-02 * c2),
        fp(1.40753505E-01 * c2),
        fp(1.11196689E-01 * c3),
        fp(1.33264415E-01 * c3),
        fp(1.46955068E-01 * c4),
        -fp(6.79989431E-02 * c4),
        fp(1.45389847E-01 * c5),
        -fp(8.29847578E-02 * c5),
        fp(1.40753505E-01 * c6),
        -fp(9.75753918E-02 * c6),
        fp(1.33264415E-01 * c7),
        -fp(1.11196689E-01 * c7),
        fp(0.00000000E+00 * c0),
        fp(1.46404076E-02 * c0),
        -fp(5.31873032E-02 * c1),
        fp(8.85757540E-03 * c1),
        -fp(3.90751381E-02 * c2),
        fp(2.92408442E-03 * c2),
        -fp(2.61098752E-02 * c3),
        -fp(4.91578024E-03 * c3),
        fp(1.29371806E-02 * c4),
        -fp(5.65949473E-03 * c4),
        fp(1.53184106E-02 * c5),
        -fp(8.02941163E-03 * c5),
        fp(1.62208471E-02 * c6),
        -fp(1.04584443E-02 * c6),
        fp(1.59045603E-02 * c7),
        -fp(1.27472335E-02 * c7),
        fp(0.00000000E+00 * c0),
        -fp(9.02154502E-04 * c0),
        -fp(3.49717454E-03 * c1),
        fp(2.10371989E-03 * c1),
        -fp(1.64973098E-03 * c2),
        fp(1.99454554E-03 * c2),
        -fp(1.78805361E-04 * c3),
        fp(1.61656283E-03 * c3),
        fp(2.01182542E-03 * c4),
        fp(0.00000000E+00 * c4),
        fp(1.78371725E-03 * c5),
        -fp(1.56575398E-04 * c5),
        fp(1.47640169E-03 * c6),
        -fp(3.43256425E-04 * c6),
        fp(1.13992507E-03 * c7),
        -fp(5.54620202E-04 * c7),
        -fc(1.0000000000 / c0),
        fc(0.8314696123 / c1),
        -fc(1.0000000000 / c0),
        -fc(0.1950903220 / c1),
        -fc(1.0000000000 / c0),
        -fc(0.9807852804 / c1),
        -fc(1.0000000000 / c0),
        -fc(0.5555702330 / c1),
        -fc(1.0000000000 / c0),
        fc(0.5555702330 / c1),
        -fc(1.0000000000 / c0),
        fc(0.9807852804 / c1),
        -fc(1.0000000000 / c0),
        fc(0.1950903220 / c1),
        -fc(1.0000000000 / c0),
        -fc(0.8314696123 / c1),
        fc(0.9238795325 / c2),
        fc(0.9807852804 / c3),
        fc(0.3826834324 / c2),
        fc(0.8314696123 / c3),
        -fc(0.3826834324 / c2),
        fc(0.5555702330 / c3),
        -fc(0.9238795325 / c2),
        fc(0.1950903220 / c3),
        -fc(0.9238795325 / c2),
        -fc(0.1950903220 / c3),
        -fc(0.3826834324 / c2),
        -fc(0.5555702330 / c3),
        fc(0.3826834324 / c2),
        -fc(0.8314696123 / c3),
        fc(0.9238795325 / c2),
        -fc(0.9807852804 / c3),
        fc(0.7071067812 / c4),
        fc(0.5555702330 / c5),
        -fc(0.7071067812 / c4),
        -fc(0.9807852804 / c5),
        -fc(0.7071067812 / c4),
        fc(0.1950903220 / c5),
        fc(0.7071067812 / c4),
        fc(0.8314696123 / c5),
        fc(0.7071067812 / c4),
        -fc(0.8314696123 / c5),
        -fc(0.7071067812 / c4),
        -fc(0.1950903220 / c5),
        -fc(0.7071067812 / c4),
        fc(0.9807852804 / c5),
        fc(0.7071067812 / c4),
        -fc(0.5555702330 / c5),
        fc(0.3826834324 / c6),
        fc(0.1950903220 / c7),
        -fc(0.9238795325 / c6),
        -fc(0.5555702330 / c7),
        fc(0.9238795325 / c6),
        fc(0.8314696123 / c7),
        -fc(0.3826834324 / c6),
        -fc(0.9807852804 / c7),
        -fc(0.3826834324 / c6),
        fc(0.9807852804 / c7),
        fc(0.9238795325 / c6),
        -fc(0.8314696123 / c7),
        -fc(0.9238795325 / c6),
        fc(0.5555702330 / c7),
        fc(0.3826834324 / c6),
        -fc(0.1950903220 / c7),
    ]
}

// ---------------------------------------------------------------------------
// Frame / DSP state (`struct sbc_frame`, `SBCDSPContext`).
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SbcFrame {
    frequency: u8,
    blocks: u8,
    mode: u8,
    channels: u8,
    allocation: u8,
    subbands: u8,
    bitpool: u8,
    codesize: u16,
    scale_factor: [[u32; 8]; 2],
    sb_sample_f: [[[i32; 8]; 2]; 16],
}

impl Default for SbcFrame {
    fn default() -> Self {
        Self {
            frequency: 0,
            blocks: 0,
            mode: 0,
            channels: 0,
            allocation: 0,
            subbands: 0,
            bitpool: 0,
            codesize: 0,
            scale_factor: [[0; 8]; 2],
            sb_sample_f: [[[0; 8]; 2]; 16],
        }
    }
}

struct SbcDsp {
    position: i32,
    increment: i32,
    x: [[i16; SBC_X_BUFFER_SIZE]; 2],
    /// Mirrors the `sbc_analyze_8s` function-pointer alternation of the C
    /// mSBC path (odd table first, then even, toggling every block).
    analyze_8s_odd: bool,
    consts_4_even: [i16; 56],
    consts_4_odd: [i16; 56],
    consts_8_even: [i16; 144],
    consts_8_odd: [i16; 144],
}

impl SbcDsp {
    fn new() -> Self {
        Self {
            position: 0,
            increment: 4,
            x: [[0; SBC_X_BUFFER_SIZE]; 2],
            analyze_8s_odd: true,
            consts_4_even: consts_4_simd_even(),
            consts_4_odd: consts_4_simd_odd(),
            consts_8_even: consts_8_simd_even(),
            consts_8_odd: consts_8_simd_odd(),
        }
    }
}

/// `AV_RN16` of S16LE PCM (native read on the little-endian platforms this
/// port runs on).
#[inline]
fn rn16(pcm: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([pcm[off], pcm[off + 1]])
}

impl SbcDsp {
    /// `sbc_enc_process_input_4s`.
    fn process_input_4s(
        &mut self,
        position: i32,
        pcm: &[u8],
        mut nsamples: usize,
        nchannels: usize,
    ) -> i32 {
        let mut position = position;
        if position < nsamples as i32 {
            for c in 0..nchannels {
                self.x[c].copy_within(
                    position as usize..position as usize + 36,
                    SBC_X_BUFFER_SIZE - 40,
                );
            }
            position = (SBC_X_BUFFER_SIZE - 40) as i32;
        }

        let mut pcm_off = 0usize;
        while nsamples >= 8 {
            position -= 8;
            for c in 0..nchannels {
                let x = position as usize;
                let p = pcm_off + 2 * c;
                self.x[c][x] = rn16(pcm, p + 14 * nchannels);
                self.x[c][x + 1] = rn16(pcm, p + 6 * nchannels);
                self.x[c][x + 2] = rn16(pcm, p + 12 * nchannels);
                self.x[c][x + 3] = rn16(pcm, p + 8 * nchannels);
                self.x[c][x + 4] = rn16(pcm, p + 0 * nchannels);
                self.x[c][x + 5] = rn16(pcm, p + 4 * nchannels);
                self.x[c][x + 6] = rn16(pcm, p + 2 * nchannels);
                self.x[c][x + 7] = rn16(pcm, p + 10 * nchannels);
            }
            nsamples -= 8;
            pcm_off += 16 * nchannels;
        }
        position
    }

    /// `sbc_enc_process_input_8s` (including the upstream `x[-7]` quirk in
    /// the trailing 8-sample path).
    fn process_input_8s(
        &mut self,
        position: i32,
        pcm: &[u8],
        mut nsamples: usize,
        nchannels: usize,
    ) -> i32 {
        let mut position = position;
        if position < nsamples as i32 {
            for c in 0..nchannels {
                self.x[c].copy_within(
                    position as usize..position as usize + 72,
                    SBC_X_BUFFER_SIZE - 72,
                );
            }
            position = (SBC_X_BUFFER_SIZE - 72) as i32;
        }

        let mut pcm_off = 0usize;
        if position % 16 == 8 {
            position -= 8;
            nsamples -= 8;
            for c in 0..nchannels {
                let x = position as usize;
                let p = pcm_off + 2 * c;
                self.x[c][x] = rn16(pcm, p + 14 * nchannels);
                self.x[c][x + 2] = rn16(pcm, p + 12 * nchannels);
                self.x[c][x + 3] = rn16(pcm, p + 0 * nchannels);
                self.x[c][x + 4] = rn16(pcm, p + 10 * nchannels);
                self.x[c][x + 5] = rn16(pcm, p + 2 * nchannels);
                self.x[c][x + 6] = rn16(pcm, p + 8 * nchannels);
                self.x[c][x + 7] = rn16(pcm, p + 4 * nchannels);
                self.x[c][x + 8] = rn16(pcm, p + 6 * nchannels);
            }
            pcm_off += 16 * nchannels;
        }

        while nsamples >= 16 {
            position -= 16;
            for c in 0..nchannels {
                let x = position as usize;
                let p = pcm_off + 2 * c;
                self.x[c][x] = rn16(pcm, p + 30 * nchannels);
                self.x[c][x + 1] = rn16(pcm, p + 14 * nchannels);
                self.x[c][x + 2] = rn16(pcm, p + 28 * nchannels);
                self.x[c][x + 3] = rn16(pcm, p + 16 * nchannels);
                self.x[c][x + 4] = rn16(pcm, p + 26 * nchannels);
                self.x[c][x + 5] = rn16(pcm, p + 18 * nchannels);
                self.x[c][x + 6] = rn16(pcm, p + 24 * nchannels);
                self.x[c][x + 7] = rn16(pcm, p + 20 * nchannels);
                self.x[c][x + 8] = rn16(pcm, p + 22 * nchannels);
                self.x[c][x + 9] = rn16(pcm, p + 6 * nchannels);
                self.x[c][x + 10] = rn16(pcm, p + 12 * nchannels);
                self.x[c][x + 11] = rn16(pcm, p + 0 * nchannels);
                self.x[c][x + 12] = rn16(pcm, p + 10 * nchannels);
                self.x[c][x + 13] = rn16(pcm, p + 2 * nchannels);
                self.x[c][x + 14] = rn16(pcm, p + 8 * nchannels);
                self.x[c][x + 15] = rn16(pcm, p + 4 * nchannels);
            }
            nsamples -= 16;
            pcm_off += 32 * nchannels;
        }

        if nsamples == 8 {
            position -= 8;
            for c in 0..nchannels {
                let x = position as usize;
                let p = pcm_off + 2 * c;
                // Upstream writes `x[-7]` here, not `x[0]`.
                self.x[c][x - 7] = rn16(pcm, p + 14 * nchannels);
                self.x[c][x + 1] = rn16(pcm, p + 6 * nchannels);
                self.x[c][x + 2] = rn16(pcm, p + 12 * nchannels);
                self.x[c][x + 3] = rn16(pcm, p + 0 * nchannels);
                self.x[c][x + 4] = rn16(pcm, p + 10 * nchannels);
                self.x[c][x + 5] = rn16(pcm, p + 2 * nchannels);
                self.x[c][x + 6] = rn16(pcm, p + 8 * nchannels);
                self.x[c][x + 7] = rn16(pcm, p + 4 * nchannels);
            }
        }
        position
    }
}

/// `sbc_analyze_simd` with `subbands == 4`.
#[inline]
fn analyze_4(input: &[i16], out: &mut [i32; 8], consts: &[i16; 56]) {
    let mut t1 = [0i32; 8];
    for i in 0..4 {
        t1[i] = 1 << (SBC_PROTO_FIXED_SCALE - 1);
    }

    // low pass polyphase filter
    let mut hop = 0usize;
    while hop < 40 {
        for i in 0..8 {
            t1[i >> 1] = t1[i >> 1]
                .wrapping_add((input[hop + i] as i32).wrapping_mul(consts[hop + i] as i32));
        }
        hop += 8;
    }

    // scaling
    let mut t2 = [0i16; 8];
    for i in 0..4 {
        t2[i] = (t1[i] >> SBC_PROTO_FIXED_SCALE) as i16;
    }

    t1 = [0; 8];

    // cos transform
    for i in 0..2 {
        for j in 0..8 {
            t1[j >> 1] = t1[j >> 1].wrapping_add(
                (t2[i * 2 + (j & 1)] as i32).wrapping_mul(consts[40 + i * 8 + j] as i32),
            );
        }
    }

    for i in 0..4 {
        out[i] = t1[i] >> (SBC_COS_TABLE_FIXED_SCALE - SCALE_OUT_BITS);
    }
}

/// `sbc_analyze_simd` with `subbands == 8`.
#[inline]
fn analyze_8(input: &[i16], out: &mut [i32; 8], consts: &[i16; 144]) {
    let mut t1 = [0i32; 8];
    for i in 0..8 {
        t1[i] = 1 << (SBC_PROTO_FIXED_SCALE - 1);
    }

    let mut hop = 0usize;
    while hop < 80 {
        for i in 0..16 {
            t1[i >> 1] = t1[i >> 1]
                .wrapping_add((input[hop + i] as i32).wrapping_mul(consts[hop + i] as i32));
        }
        hop += 16;
    }

    let mut t2 = [0i16; 8];
    for i in 0..8 {
        t2[i] = (t1[i] >> SBC_PROTO_FIXED_SCALE) as i16;
    }

    t1 = [0; 8];

    for i in 0..4 {
        for j in 0..16 {
            t1[j >> 1] = t1[j >> 1].wrapping_add(
                (t2[i * 2 + (j & 1)] as i32).wrapping_mul(consts[80 + i * 16 + j] as i32),
            );
        }
    }

    for i in 0..8 {
        out[i] = t1[i] >> (SBC_COS_TABLE_FIXED_SCALE - SCALE_OUT_BITS);
    }
}

/// `sbc_analyze_audio`.
fn analyze_audio(dsp: &mut SbcDsp, frame: &mut SbcFrame) -> i32 {
    match frame.subbands {
        4 => {
            for ch in 0..frame.channels as usize {
                let mut x = dsp.position - 4 * dsp.increment + frame.blocks as i32 * 4;
                let mut blk = 0usize;
                while blk < frame.blocks as usize {
                    analyze_4(
                        &dsp.x[ch][(x + 12) as usize..],
                        &mut frame.sb_sample_f[blk][ch],
                        &dsp.consts_4_odd,
                    );
                    analyze_4(
                        &dsp.x[ch][(x + 8) as usize..],
                        &mut frame.sb_sample_f[blk + 1][ch],
                        &dsp.consts_4_even,
                    );
                    analyze_4(
                        &dsp.x[ch][(x + 4) as usize..],
                        &mut frame.sb_sample_f[blk + 2][ch],
                        &dsp.consts_4_odd,
                    );
                    analyze_4(
                        &dsp.x[ch][x as usize..],
                        &mut frame.sb_sample_f[blk + 3][ch],
                        &dsp.consts_4_even,
                    );
                    x -= 4 * dsp.increment;
                    blk += dsp.increment as usize;
                }
            }
            frame.blocks as i32 * 4
        }
        8 => {
            if dsp.increment == 1 {
                for ch in 0..frame.channels as usize {
                    let mut x = dsp.position - 8 * dsp.increment + frame.blocks as i32 * 8;
                    for blk in 0..frame.blocks as usize {
                        if dsp.analyze_8s_odd {
                            analyze_8(
                                &dsp.x[ch][x as usize..],
                                &mut frame.sb_sample_f[blk][ch],
                                &dsp.consts_8_odd,
                            );
                        } else {
                            analyze_8(
                                &dsp.x[ch][x as usize..],
                                &mut frame.sb_sample_f[blk][ch],
                                &dsp.consts_8_even,
                            );
                        }
                        dsp.analyze_8s_odd = !dsp.analyze_8s_odd;
                        x -= 8;
                    }
                }
            } else {
                for ch in 0..frame.channels as usize {
                    let mut x = dsp.position - 8 * dsp.increment + frame.blocks as i32 * 8;
                    let mut blk = 0usize;
                    while blk < frame.blocks as usize {
                        analyze_8(
                            &dsp.x[ch][(x + 24) as usize..],
                            &mut frame.sb_sample_f[blk][ch],
                            &dsp.consts_8_odd,
                        );
                        analyze_8(
                            &dsp.x[ch][(x + 16) as usize..],
                            &mut frame.sb_sample_f[blk + 1][ch],
                            &dsp.consts_8_even,
                        );
                        analyze_8(
                            &dsp.x[ch][(x + 8) as usize..],
                            &mut frame.sb_sample_f[blk + 2][ch],
                            &dsp.consts_8_odd,
                        );
                        analyze_8(
                            &dsp.x[ch][x as usize..],
                            &mut frame.sb_sample_f[blk + 3][ch],
                            &dsp.consts_8_even,
                        );
                        x -= 8 * dsp.increment;
                        blk += dsp.increment as usize;
                    }
                }
            }
            frame.blocks as i32 * 8
        }
        _ => AVERROR_EIO,
    }
}

/// `sbc_calc_scalefactors`.
fn calc_scalefactors(
    sb_sample_f: &[[[i32; 8]; 2]; 16],
    scale_factor: &mut [[u32; 8]; 2],
    blocks: usize,
    channels: usize,
    subbands: usize,
) {
    for ch in 0..channels {
        for sb in 0..subbands {
            let mut x: u32 = 1 << SCALE_OUT_BITS;
            for blk in 0..blocks {
                let tmp = sb_sample_f[blk][ch][sb].unsigned_abs();
                if tmp != 0 {
                    x |= tmp - 1;
                }
            }
            scale_factor[ch][sb] = ((31 - SCALE_OUT_BITS) - x.leading_zeros() as i32) as u32;
        }
    }
}

/// `sbc_calc_scalefactors_j`.
fn calc_scalefactors_j(
    sb_sample_f: &mut [[[i32; 8]; 2]; 16],
    scale_factor: &mut [[u32; 8]; 2],
    blocks: usize,
    subbands: usize,
) -> u8 {
    let mut joint = 0u8;

    // last subband does not use joint stereo
    let mut sb = subbands - 1;
    let mut x: u32 = 1 << SCALE_OUT_BITS;
    let mut y: u32 = 1 << SCALE_OUT_BITS;
    for blk in 0..blocks {
        let tmp0 = sb_sample_f[blk][0][sb].unsigned_abs();
        let tmp1 = sb_sample_f[blk][1][sb].unsigned_abs();
        if tmp0 != 0 {
            x |= tmp0 - 1;
        }
        if tmp1 != 0 {
            y |= tmp1 - 1;
        }
    }
    scale_factor[0][sb] = ((31 - SCALE_OUT_BITS) - x.leading_zeros() as i32) as u32;
    scale_factor[1][sb] = ((31 - SCALE_OUT_BITS) - y.leading_zeros() as i32) as u32;

    // the rest of subbands can use joint stereo
    while sb > 0 {
        sb -= 1;
        let mut sb_sample_j = [[0i32; 2]; 16];
        x = 1 << SCALE_OUT_BITS;
        y = 1 << SCALE_OUT_BITS;
        for blk in 0..blocks {
            let tmp0 = sb_sample_f[blk][0][sb];
            let tmp1 = sb_sample_f[blk][1][sb];
            sb_sample_j[blk][0] = (tmp0 >> 1).wrapping_add(tmp1 >> 1);
            sb_sample_j[blk][1] = (tmp0 >> 1).wrapping_sub(tmp1 >> 1);
            let tmp0 = tmp0.unsigned_abs();
            let tmp1 = tmp1.unsigned_abs();
            if tmp0 != 0 {
                x |= tmp0 - 1;
            }
            if tmp1 != 0 {
                y |= tmp1 - 1;
            }
        }
        scale_factor[0][sb] = ((31 - SCALE_OUT_BITS) - x.leading_zeros() as i32) as u32;
        scale_factor[1][sb] = ((31 - SCALE_OUT_BITS) - y.leading_zeros() as i32) as u32;
        x = 1 << SCALE_OUT_BITS;
        y = 1 << SCALE_OUT_BITS;
        for blk in 0..blocks {
            let tmp0 = sb_sample_j[blk][0].unsigned_abs();
            let tmp1 = sb_sample_j[blk][1].unsigned_abs();
            if tmp0 != 0 {
                x |= tmp0 - 1;
            }
            if tmp1 != 0 {
                y |= tmp1 - 1;
            }
        }
        let xx = ((31 - SCALE_OUT_BITS) - x.leading_zeros() as i32) as u32;
        let yy = ((31 - SCALE_OUT_BITS) - y.leading_zeros() as i32) as u32;

        // decide whether to use joint stereo for this subband
        if scale_factor[0][sb] + scale_factor[1][sb] > xx + yy {
            joint |= 1 << (subbands - 1 - sb);
            scale_factor[0][sb] = xx;
            scale_factor[1][sb] = yy;
            for blk in 0..blocks {
                sb_sample_f[blk][0][sb] = sb_sample_j[blk][0];
                sb_sample_f[blk][1][sb] = sb_sample_j[blk][1];
            }
        }
    }

    joint
}

/// `ff_sbc_calculate_bits`.
fn calculate_bits(frame: &SbcFrame) -> [[i32; 8]; 2] {
    let subbands = frame.subbands as usize;
    let sf = frame.frequency as usize;
    let mut bits = [[0i32; 8]; 2];

    if frame.mode == MONO || frame.mode == DUAL_CHANNEL {
        let mut bitneed = [[0i32; 8]; 2];
        for ch in 0..frame.channels as usize {
            let mut max_bitneed = 0i32;
            if frame.allocation == SNR {
                for sb in 0..subbands {
                    bitneed[ch][sb] = frame.scale_factor[ch][sb] as i32;
                    if bitneed[ch][sb] > max_bitneed {
                        max_bitneed = bitneed[ch][sb];
                    }
                }
            } else {
                for sb in 0..subbands {
                    if frame.scale_factor[ch][sb] == 0 {
                        bitneed[ch][sb] = -5;
                    } else {
                        let loudness = if subbands == 4 {
                            frame.scale_factor[ch][sb] as i32 - SBC_OFFSET4[sf][sb]
                        } else {
                            frame.scale_factor[ch][sb] as i32 - SBC_OFFSET8[sf][sb]
                        };
                        bitneed[ch][sb] = if loudness > 0 { loudness / 2 } else { loudness };
                    }
                    if bitneed[ch][sb] > max_bitneed {
                        max_bitneed = bitneed[ch][sb];
                    }
                }
            }

            let mut bitcount = 0i32;
            let mut slicecount = 0i32;
            let mut bitslice = max_bitneed + 1;
            loop {
                bitslice -= 1;
                bitcount += slicecount;
                slicecount = 0;
                for sb in 0..subbands {
                    if bitneed[ch][sb] > bitslice + 1 && bitneed[ch][sb] < bitslice + 16 {
                        slicecount += 1;
                    } else if bitneed[ch][sb] == bitslice + 1 {
                        slicecount += 2;
                    }
                }
                if bitcount + slicecount >= frame.bitpool as i32 {
                    break;
                }
            }

            if bitcount + slicecount == frame.bitpool as i32 {
                bitcount += slicecount;
                bitslice -= 1;
            }

            for sb in 0..subbands {
                if bitneed[ch][sb] < bitslice + 2 {
                    bits[ch][sb] = 0;
                } else {
                    bits[ch][sb] = (bitneed[ch][sb] - bitslice).min(16);
                }
            }

            let mut sb = 0usize;
            while bitcount < frame.bitpool as i32 && sb < subbands {
                if bits[ch][sb] >= 2 && bits[ch][sb] < 16 {
                    bits[ch][sb] += 1;
                    bitcount += 1;
                } else if bitneed[ch][sb] == bitslice + 1 && frame.bitpool as i32 > bitcount + 1 {
                    bits[ch][sb] = 2;
                    bitcount += 2;
                }
                sb += 1;
            }

            let mut sb = 0usize;
            while bitcount < frame.bitpool as i32 && sb < subbands {
                if bits[ch][sb] < 16 {
                    bits[ch][sb] += 1;
                    bitcount += 1;
                }
                sb += 1;
            }
        }
    } else if frame.mode == STEREO || frame.mode == JOINT_STEREO {
        let mut bitneed = [[0i32; 8]; 2];
        let mut max_bitneed = 0i32;
        if frame.allocation == SNR {
            for ch in 0..2 {
                for sb in 0..subbands {
                    bitneed[ch][sb] = frame.scale_factor[ch][sb] as i32;
                    if bitneed[ch][sb] > max_bitneed {
                        max_bitneed = bitneed[ch][sb];
                    }
                }
            }
        } else {
            for ch in 0..2 {
                for sb in 0..subbands {
                    if frame.scale_factor[ch][sb] == 0 {
                        bitneed[ch][sb] = -5;
                    } else {
                        let loudness = if subbands == 4 {
                            frame.scale_factor[ch][sb] as i32 - SBC_OFFSET4[sf][sb]
                        } else {
                            frame.scale_factor[ch][sb] as i32 - SBC_OFFSET8[sf][sb]
                        };
                        bitneed[ch][sb] = if loudness > 0 { loudness / 2 } else { loudness };
                    }
                    if bitneed[ch][sb] > max_bitneed {
                        max_bitneed = bitneed[ch][sb];
                    }
                }
            }
        }

        let mut bitcount = 0i32;
        let mut slicecount = 0i32;
        let mut bitslice = max_bitneed + 1;
        loop {
            bitslice -= 1;
            bitcount += slicecount;
            slicecount = 0;
            for ch in 0..2 {
                for sb in 0..subbands {
                    if bitneed[ch][sb] > bitslice + 1 && bitneed[ch][sb] < bitslice + 16 {
                        slicecount += 1;
                    } else if bitneed[ch][sb] == bitslice + 1 {
                        slicecount += 2;
                    }
                }
            }
            if bitcount + slicecount >= frame.bitpool as i32 {
                break;
            }
        }

        if bitcount + slicecount == frame.bitpool as i32 {
            bitcount += slicecount;
            bitslice -= 1;
        }

        for ch in 0..2 {
            for sb in 0..subbands {
                if bitneed[ch][sb] < bitslice + 2 {
                    bits[ch][sb] = 0;
                } else {
                    bits[ch][sb] = (bitneed[ch][sb] - bitslice).min(16);
                }
            }
        }

        let mut ch = 0usize;
        let mut sb = 0usize;
        while bitcount < frame.bitpool as i32 {
            if bits[ch][sb] >= 2 && bits[ch][sb] < 16 {
                bits[ch][sb] += 1;
                bitcount += 1;
            } else if bitneed[ch][sb] == bitslice + 1 && frame.bitpool as i32 > bitcount + 1 {
                bits[ch][sb] = 2;
                bitcount += 2;
            }
            if ch == 1 {
                ch = 0;
                sb += 1;
                if sb >= subbands {
                    break;
                }
            } else {
                ch = 1;
            }
        }

        ch = 0;
        sb = 0;
        while bitcount < frame.bitpool as i32 {
            if bits[ch][sb] < 16 {
                bits[ch][sb] += 1;
                bitcount += 1;
            }
            if ch == 1 {
                ch = 0;
                sb += 1;
                if sb >= subbands {
                    break;
                }
            } else {
                ch = 1;
            }
        }
    }

    bits
}

/// `sbc_pack_frame` (header + bit allocation + quantized subband samples).
fn pack_frame(frame: &mut SbcFrame, joint: u8, msbc: bool) -> Vec<u8> {
    let dual = frame.mode == DUAL_CHANNEL;
    let joint_mode = frame.mode == JOINT_STEREO;
    let frame_length = 4
        + (4 * frame.subbands as usize * frame.channels as usize) / 8
        + ((frame.blocks as usize * frame.bitpool as usize * (1 + dual as usize)
            + (joint_mode as usize) * frame.subbands as usize)
            + 7)
            / 8;

    let mut out = vec![0u8; frame_length];
    let mut crc_header = [0u8; 11];

    if msbc {
        out[0] = MSBC_SYNCWORD;
        out[1] = 0;
        out[2] = 0;
    } else {
        out[0] = SBC_SYNCWORD;
        out[1] = (frame.frequency & 0x03) << 6;
        out[1] |= (((frame.blocks >> 2) - 1) & 0x03) << 4;
        out[1] |= (frame.mode & 0x03) << 2;
        out[1] |= (frame.allocation & 0x01) << 1;
        out[1] |= ((frame.subbands == 8) as u8) & 0x01;
        out[2] = frame.bitpool;
    }

    crc_header[0] = out[1];
    crc_header[1] = out[2];
    let mut crc_pos: usize = 16;

    let mut pb = PutBitContext::with_capacity(frame_length - 4);

    if frame.mode == JOINT_STEREO {
        pb.put_bits(frame.subbands as i32, u64::from(joint));
        crc_header[crc_pos >> 3] = joint;
        crc_pos += frame.subbands as usize;
    }

    for ch in 0..frame.channels as usize {
        for sb in 0..frame.subbands as usize {
            let sf = frame.scale_factor[ch][sb] & 0x0F;
            pb.put_bits(4, u64::from(sf));
            crc_header[crc_pos >> 3] <<= 4;
            crc_header[crc_pos >> 3] |= sf as u8;
            crc_pos += 4;
        }
    }

    // align the last crc byte
    if crc_pos % 8 != 0 {
        crc_header[crc_pos >> 3] <<= 8 - (crc_pos % 8);
    }

    out[3] = sbc_crc8(&crc_header, crc_pos);

    let bits = calculate_bits(frame);

    let mut levels = [[0u32; 8]; 2];
    let mut sb_sample_delta = [[0u32; 8]; 2];
    for ch in 0..frame.channels as usize {
        for sb in 0..frame.subbands as usize {
            // x86 C shift counts are masked to 5 bits; upstream's shift can be
            // negative only for a scale factor of 16 (adversarial input).
            let lshift =
                32u32.wrapping_sub(frame.scale_factor[ch][sb] + SCALE_OUT_BITS as u32 + 2) & 31;
            let dshift = (frame.scale_factor[ch][sb] + SCALE_OUT_BITS as u32 + 1) & 31;
            levels[ch][sb] = ((1u32 << bits[ch][sb]) - 1) << lshift;
            sb_sample_delta[ch][sb] = 1u32 << dshift;
        }
    }

    for blk in 0..frame.blocks as usize {
        for ch in 0..frame.channels as usize {
            for sb in 0..frame.subbands as usize {
                if bits[ch][sb] == 0 {
                    continue;
                }
                let audio_sample = (u64::from(levels[ch][sb])
                    * u64::from(
                        sb_sample_delta[ch][sb].wrapping_add(frame.sb_sample_f[blk][ch][sb] as u32),
                    ))
                    >> 32;
                pb.put_bits(bits[ch][sb], audio_sample);
            }
        }
    }

    pb.flush_put_bits();
    let written = pb.output();
    let n = written.len().min(frame_length - 4);
    out[4..4 + n].copy_from_slice(&written[..n]);
    out
}

// ---------------------------------------------------------------------------
// Public encoder API.
// ---------------------------------------------------------------------------

/// AVOptions / `AVCodecContext` fields consumed by `sbc_encode_init`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SbcEncoderOptions {
    /// `sbc_delay` AVOption: maximum algorithmic latency in microseconds
    /// (AV_OPT_TYPE_DURATION). Default 13000, allowed 1000..=13000.
    pub max_delay: i64,
    /// `msbc` AVOption: mSBC mode (wideband speech mono SBC).
    pub msbc: bool,
    /// `AVCodecContext.global_quality` (qscale * `FF_QP2LAMBDA`). When
    /// positive it overrides the bitpool derived from `bit_rate`.
    pub global_quality: i32,
}

impl Default for SbcEncoderOptions {
    fn default() -> Self {
        Self {
            max_delay: 13000,
            msbc: false,
            global_quality: 0,
        }
    }
}

impl SbcEncoderOptions {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// SBC encoder (`ff_sbc_encoder`).
pub struct SbcEncoder {
    options: SbcEncoderOptions,
    frame: SbcFrame,
    dsp: SbcDsp,
    msbc: bool,
    channels: usize,
    sample_rate: i32,
    frame_size: i32,
    fifo: Vec<i16>,
    emitted_samples: u64,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for SbcEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SbcEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::with_options(SbcEncoderOptions::default())
    }

    #[must_use]
    pub fn with_options(options: SbcEncoderOptions) -> Self {
        Self {
            options,
            frame: SbcFrame::default(),
            dsp: SbcDsp::new(),
            msbc: false,
            channels: 0,
            sample_rate: 0,
            frame_size: 0,
            fifo: Vec::new(),
            emitted_samples: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// Samples per channel per encoded frame (`avctx->frame_size`).
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.frame_size
    }

    /// Number of subbands (4 or 8) selected by `sbc_encode_init`.
    #[must_use]
    pub fn subbands(&self) -> u8 {
        self.frame.subbands
    }

    /// Number of blocks per frame selected by `sbc_encode_init`.
    #[must_use]
    pub fn blocks(&self) -> u8 {
        self.frame.blocks
    }

    /// Bitpool selected by `sbc_encode_init`.
    #[must_use]
    pub fn bitpool(&self) -> u8 {
        self.frame.bitpool
    }

    /// Encode one full input frame (`sbc_encode_frame`).
    fn encode_frame(&mut self, samples: &[i16]) {
        let subbands = self.frame.subbands as usize;
        let blocks = self.frame.blocks as usize;
        let channels = self.channels;
        let nsamples = subbands * blocks;

        // input must be large enough to encode a complete frame
        if samples.len() * 2 < self.frame.codesize as usize {
            return;
        }

        let pcm: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        if self.frame.subbands == 8 {
            self.dsp.position =
                self.dsp
                    .process_input_8s(self.dsp.position, &pcm, nsamples, channels);
        } else {
            self.dsp.position =
                self.dsp
                    .process_input_4s(self.dsp.position, &pcm, nsamples, channels);
        }

        analyze_audio(&mut self.dsp, &mut self.frame);

        let joint = if self.frame.mode == JOINT_STEREO {
            calc_scalefactors_j(
                &mut self.frame.sb_sample_f,
                &mut self.frame.scale_factor,
                blocks,
                subbands,
            )
        } else {
            calc_scalefactors(
                &self.frame.sb_sample_f,
                &mut self.frame.scale_factor,
                blocks,
                channels,
                subbands,
            );
            0
        };

        let data = pack_frame(&mut self.frame, joint, self.msbc);
        let mut pkt = AVPacket::new(&data);
        pkt.pts = self.emitted_samples as i64;
        pkt.dts = pkt.pts;
        pkt.duration = i64::from(self.frame_size);
        pkt.time_base = AVRational::new(1, self.sample_rate.max(1));
        self.emitted_samples += self.frame_size.max(0) as u64;
        self.queue.push_back(pkt);
    }

    fn drain_frames(&mut self) {
        let need = self.frame_size as usize * self.channels;
        if need == 0 {
            return;
        }
        while self.fifo.len() >= need {
            let frame: Vec<i16> = self.fifo.drain(..need).collect();
            self.encode_frame(&frame);
        }
    }
}

impl Encoder for SbcEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if !(1..=2).contains(&channels) {
            return Err(-22);
        }
        if !SBC_SAMPLE_RATES.contains(&par.sample_rate) {
            return Err(-22);
        }
        if par.format >= 0 && par.format != AV_SAMPLE_FMT_S16 {
            return Err(-22);
        }
        // AV_OPT_TYPE_DURATION range of the `sbc_delay` option (microseconds).
        if !(1000..=13000).contains(&self.options.max_delay) {
            return Err(-22);
        }

        let mut frame = SbcFrame::default();
        let msbc = self.options.msbc || par.profile == AV_PROFILE_SBC_MSBC;

        if msbc {
            if channels != 1 {
                return Err(-22);
            }
            if par.sample_rate != 16000 {
                return Err(-22);
            }
            frame.mode = MONO;
            frame.subbands = 8;
            frame.blocks = MSBC_BLOCKS;
            frame.allocation = LOUDNESS;
            frame.bitpool = 26;
            self.frame_size = 8 * i32::from(MSBC_BLOCKS);
        } else {
            if self.options.global_quality > 255 * FF_QP2LAMBDA {
                return Err(-22);
            }

            if channels == 1 {
                frame.mode = MONO;
                if self.options.max_delay <= 3000 || par.bit_rate > 270000 {
                    frame.subbands = 4;
                } else {
                    frame.subbands = 8;
                }
            } else {
                if par.bit_rate < 180000 || par.bit_rate > 420000 {
                    frame.mode = JOINT_STEREO;
                } else {
                    frame.mode = STEREO;
                }
                if self.options.max_delay <= 4000 || par.bit_rate > 420000 {
                    frame.subbands = 4;
                } else {
                    frame.subbands = 8;
                }
            }

            // sbc algorithmic delay is ((blocks + 10) * subbands - 2) / sample_rate
            let blocks = ((self.options.max_delay * i64::from(par.sample_rate) + 2)
                / (1_000_000 * i64::from(frame.subbands)))
                - 10;
            let blocks = (blocks as i32).clamp(4, 16) & !3;
            frame.blocks = blocks as u8;
            frame.allocation = LOUDNESS;

            let d = i64::from(frame.blocks) * ((frame.mode == DUAL_CHANNEL) as i64 + 1);
            let bp = (par.bit_rate * i64::from(frame.subbands) * i64::from(frame.blocks)
                / i64::from(par.sample_rate)
                - 4 * i64::from(frame.subbands) * i64::from(channels)
                - (frame.mode == JOINT_STEREO) as i64 * i64::from(frame.subbands)
                - 32
                + d / 2)
                / d;
            let mut bitpool = bp as u8;
            if self.options.global_quality > 0 {
                bitpool = (self.options.global_quality / FF_QP2LAMBDA) as u8;
            }

            let stereo = frame.mode == STEREO || frame.mode == JOINT_STEREO;
            if i32::from(bitpool) > i32::from(frame.subbands) << (4 + stereo as i32) {
                return Err(AVERROR_PATCHWELCOME);
            }
            frame.bitpool = bitpool;

            self.frame_size =
                4 * (i32::from(frame.subbands >> 3) + 1) * 4 * i32::from(frame.blocks >> 2);
        }

        frame.frequency = SBC_SAMPLE_RATES
            .iter()
            .position(|&r| r == par.sample_rate)
            .unwrap_or(0) as u8;
        frame.channels = channels as u8;
        frame.codesize = u16::from(frame.subbands) * u16::from(frame.blocks) * channels as u16 * 2;

        self.msbc = msbc;
        self.channels = channels as usize;
        self.sample_rate = par.sample_rate;
        self.dsp.position = ((SBC_X_BUFFER_SIZE - frame.subbands as usize * 9) & !7) as i32;
        self.dsp.increment = if msbc { 1 } else { 4 };
        self.dsp.analyze_8s_odd = true;
        self.dsp.x = [[0; SBC_X_BUFFER_SIZE]; 2];
        self.frame = frame;
        self.fifo.clear();
        self.queue.clear();
        self.emitted_samples = 0;
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                // The encoder advertises AV_CODEC_CAP_SMALL_LAST_FRAME: the
                // trailing partial frame is passed through and dropped by
                // sbc_encode_frame(). Nothing is padded.
                self.fifo.clear();
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if f.format != AV_SAMPLE_FMT_S16 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let plane = f.plane(0);
                self.fifo.extend(
                    plane
                        .chunks_exact(2)
                        .map(|c| i16::from_le_bytes([c[0], c[1]])),
                );
                self.drain_frames();
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SBC
    }

    fn name(&self) -> &'static str {
        "sbc"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_par::ChannelLayout;

    fn par(channels: i32, sample_rate: i32) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(1, AV_CODEC_ID_SBC);
        p.sample_rate = sample_rate;
        p.bit_rate = 128000;
        p.format = AV_SAMPLE_FMT_S16;
        p.ch_layout = ChannelLayout {
            mask: if channels == 2 { 0x3 } else { 0x4 },
            nb_channels: channels,
        };
        p
    }

    #[test]
    fn msbc_requires_mono_16k() {
        let mut e = SbcEncoder::with_options(SbcEncoderOptions {
            msbc: true,
            ..SbcEncoderOptions::default()
        });
        assert_eq!(e.open(&par(2, 16000)).unwrap_err(), -22);
        assert_eq!(e.open(&par(1, 44100)).unwrap_err(), -22);
        e.open(&par(1, 16000)).unwrap();
        assert_eq!(e.frame_size(), 120);
    }

    #[test]
    fn unsupported_sample_rate_rejected() {
        let mut e = SbcEncoder::new();
        assert_eq!(e.open(&par(1, 22050)).unwrap_err(), -22);
    }

    #[test]
    fn flush_without_input_emits_nothing() {
        let mut e = SbcEncoder::new();
        e.open(&par(1, 44100)).unwrap();
        e.send_frame(None).unwrap();
        assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EOF);
    }
}
