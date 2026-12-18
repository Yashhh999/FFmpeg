//! `AVCodecContext` and the generic codec framework - literal port of
//! `libavcodec/avcodec.c`, `libavcodec/options.c`, the send/receive wrappers of
//! `libavcodec/decode.c`/`libavcodec/encode.c` and the `AVCodecContext`
//! `AVOption` table of `libavcodec/options_table.h` (`FFmpeg` release/9.1).
//!
//! # Mapping onto the local codec model
//!
//! The C function-pointer codec model is mapped onto the `Decoder`/`Encoder`
//! traits of [`crate::traits`]: `avcodec_open2` calls `open()` with the
//! parameters derived from the context, and dropping the trait object is the
//! codec close (the traits have no close callback). `avcodec_find_decoder` &
//! co. return an [`AVCodecHandle`] - a descriptor plus a fresh instance from
//! the local [`crate::traits::CodecRegistry`] factory - instead of C's static
//! `AVCodec *`.
//!
//! # Verification
//!
//! `tests/oracle_avcodec.rs` renders the option table with `av_opt_show2` and
//! compares it byte for byte with the `AVCodecContext AVOptions:` block of
//! `ffmpeg -h full` (ffmpeg 9.1 gyan build): 398 table entries, 463 rendered
//! lines. The send/receive state machine (EAGAIN, EOF, drain, flush) is
//! unit-tested against the C semantics in the test module below.
//!
//! # Documented limits
//!
//! * `AVOption` offsets are symbolic [`crate::options::CtxField`] slots, not C
//!   byte offsets: the Rust `AVCodecContext` layout differs from the C one.
//!   Field identity and aliasing are preserved (one slot per C field).
//! * `priv_data` / codec private options and `FFCodecDefault` tables are not
//!   modeled (the local `AVCodec` has no `priv_class`); `avcodec_get_subtitle_rect_class`,
//!   `avcodec_string`, `avcodec_default_execute*` and the packet side-data
//!   conversion helpers of `avcodec.c` are not ported.
//! * Threading, hardware acceleration, bitstream filters and subtitle decode
//!   paths of `avcodec_open2` are not modeled.
//! * `AVCodecParameters` has no `alpha_mode`/`coded_side_data`, so
//!   `avcodec_parameters_to_context`/`_from_context` skip those C fields.
//! * Context `extradata` is zero-padded to `AV_INPUT_BUFFER_PADDING_SIZE`
//!   like C; `extradata_size` is kept separate (use `AVCodecContext::extradata()`).
//! * `avcodec_send_packet`/`avcodec_send_frame` keep C's buffer checks, but the
//!   trait codec has its own queues: a drain forwards the flush signal exactly
//!   once (`flush_sent`) instead of C's retry-with-empty-packet loop.
//! * `av_get_bits_per_sample`/`av_get_exact_bits_per_sample` (utils.c) are
//!   ported because `get_bit_rate` needs them; `av_image_check_size2`,
//!   `av_image_check_sar` and `av_channel_layout_check` are local ports of the
//!   libavutil helpers used by `avcodec_open2` (the channel-layout check covers
//!   the mask/custom map model of `rustmpeg-util`).
//! * `AVCodec` descriptors compare by field values (C compares pointers) and
//!   `AVCodecHandle` carries the live instance: `avcodec_open2` requires the
//!   handle (opening a descriptor-only context returns `AVERROR(EINVAL)`).
//! * `avcodec_receive_packet` unrefs the output via `AVPacket::new(&[])`
//!   (there is no `av_packet_unref` in `rustmpeg-util`).
//! * `AV_CEIL_RSHIFT` with `lowres >= 31` returns 0 instead of C undefined
//!   behavior; `frame_validate`'s `av_assert0(0)` for non audio/video becomes
//!   `AVERROR_BUG`.
//!
//! # Traps
//!
//! * `b` and `ab` alias `bit_rate`; defaults are applied in table order, so a
//!   NULL-codec (or audio) context ends with 128000, a video context with 200000.
//! * `rustmpeg_util::opt::av_opt_get` renders an unset string as `""`, while the
//!   C field is NULL: `codec_whitelist` distinguishes the two via
//!   `av_opt_is_set_to_default_by_name`.

// Casts mirror the C implicit conversions of the original code
// (int <-> int64_t <-> unsigned); values are in range by construction.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

// ---------------------------------------------------------------------------
// ABI constant values (libavcodec/avcodec.h, defs.h, codec.h and
// libavutil/pixfmt.h, release/9.1). Types: i64 so they can feed AVOption
// integer defaults directly; the C declarations are `int`/`unsigned`.
// ---------------------------------------------------------------------------

// libavutil/pixfmt.h
pub const AVCOL_PRI_UNSPECIFIED: i64 = 2;
pub const AVCOL_PRI_BT709: i64 = 1;
pub const AVCOL_PRI_BT470M: i64 = 4;
pub const AVCOL_PRI_BT470BG: i64 = 5;
pub const AVCOL_PRI_SMPTE170M: i64 = 6;
pub const AVCOL_PRI_SMPTE240M: i64 = 7;
pub const AVCOL_PRI_FILM: i64 = 8;
pub const AVCOL_PRI_BT2020: i64 = 9;
pub const AVCOL_PRI_SMPTE428: i64 = 10;
pub const AVCOL_PRI_SMPTE431: i64 = 11;
pub const AVCOL_PRI_SMPTE432: i64 = 12;
pub const AVCOL_PRI_JEDEC_P22: i64 = 22;
pub const AVCOL_PRI_EBU3213: i64 = 22;
pub const AVCOL_TRC_UNSPECIFIED: i64 = 2;
pub const AVCOL_TRC_BT709: i64 = 1;
pub const AVCOL_TRC_GAMMA22: i64 = 4;
pub const AVCOL_TRC_GAMMA28: i64 = 5;
pub const AVCOL_TRC_SMPTE170M: i64 = 6;
pub const AVCOL_TRC_SMPTE240M: i64 = 7;
pub const AVCOL_TRC_LINEAR: i64 = 8;
pub const AVCOL_TRC_LOG: i64 = 9;
pub const AVCOL_TRC_LOG_SQRT: i64 = 10;
pub const AVCOL_TRC_IEC61966_2_4: i64 = 11;
pub const AVCOL_TRC_BT1361_ECG: i64 = 12;
pub const AVCOL_TRC_IEC61966_2_1: i64 = 13;
pub const AVCOL_TRC_BT2020_10: i64 = 14;
pub const AVCOL_TRC_BT2020_12: i64 = 15;
pub const AVCOL_TRC_SMPTE2084: i64 = 16;
pub const AVCOL_TRC_SMPTE428: i64 = 17;
pub const AVCOL_TRC_ARIB_STD_B67: i64 = 18;
pub const AVCOL_SPC_RGB: i64 = 0;
pub const AVCOL_SPC_BT709: i64 = 1;
pub const AVCOL_SPC_UNSPECIFIED: i64 = 2;
pub const AVCOL_SPC_FCC: i64 = 4;
pub const AVCOL_SPC_BT470BG: i64 = 5;
pub const AVCOL_SPC_SMPTE170M: i64 = 6;
pub const AVCOL_SPC_SMPTE240M: i64 = 7;
pub const AVCOL_SPC_YCGCO: i64 = 8;
pub const AVCOL_SPC_BT2020_NCL: i64 = 9;
pub const AVCOL_SPC_BT2020_CL: i64 = 10;
pub const AVCOL_SPC_SMPTE2085: i64 = 11;
pub const AVCOL_SPC_CHROMA_DERIVED_NCL: i64 = 12;
pub const AVCOL_SPC_CHROMA_DERIVED_CL: i64 = 13;
pub const AVCOL_SPC_ICTCP: i64 = 14;
pub const AVCOL_SPC_IPT_C2: i64 = 15;
pub const AVCOL_SPC_YCGCO_RE: i64 = 16;
pub const AVCOL_SPC_YCGCO_RO: i64 = 17;
pub const AVCOL_RANGE_UNSPECIFIED: i64 = 0;
pub const AVCOL_RANGE_MPEG: i64 = 1;
pub const AVCOL_RANGE_JPEG: i64 = 2;
pub const AVCHROMA_LOC_UNSPECIFIED: i64 = 0;
pub const AVCHROMA_LOC_LEFT: i64 = 1;
pub const AVCHROMA_LOC_CENTER: i64 = 2;
pub const AVCHROMA_LOC_TOPLEFT: i64 = 3;
pub const AVCHROMA_LOC_TOP: i64 = 4;
pub const AVCHROMA_LOC_BOTTOMLEFT: i64 = 5;
pub const AVCHROMA_LOC_BOTTOM: i64 = 6;
pub const AVALPHA_MODE_UNSPECIFIED: i64 = 0;
pub const AVALPHA_MODE_PREMULTIPLIED: i64 = 1;
pub const AVALPHA_MODE_STRAIGHT: i64 = 2;

// libavcodec/defs.h
pub const AVDISCARD_NONE: i64 = -16;
pub const AVDISCARD_DEFAULT: i64 = 0;
pub const AVDISCARD_NONREF: i64 = 8;
pub const AVDISCARD_BIDIR: i64 = 16;
pub const AVDISCARD_NONINTRA: i64 = 24;
pub const AVDISCARD_NONKEY: i64 = 32;
pub const AVDISCARD_ALL: i64 = 48;
pub const AV_AUDIO_SERVICE_TYPE_MAIN: i64 = 0;
pub const AV_AUDIO_SERVICE_TYPE_EFFECTS: i64 = 1;
pub const AV_AUDIO_SERVICE_TYPE_VISUALLY_IMPAIRED: i64 = 2;
pub const AV_AUDIO_SERVICE_TYPE_HEARING_IMPAIRED: i64 = 3;
pub const AV_AUDIO_SERVICE_TYPE_DIALOGUE: i64 = 4;
pub const AV_AUDIO_SERVICE_TYPE_COMMENTARY: i64 = 5;
pub const AV_AUDIO_SERVICE_TYPE_EMERGENCY: i64 = 6;
pub const AV_AUDIO_SERVICE_TYPE_VOICE_OVER: i64 = 7;
pub const AV_AUDIO_SERVICE_TYPE_KARAOKE: i64 = 8;
pub const AV_AUDIO_SERVICE_TYPE_NB: i64 = 9;
pub const AV_FIELD_UNKNOWN: i64 = 0;
pub const AV_FIELD_PROGRESSIVE: i64 = 1;
pub const AV_FIELD_TT: i64 = 2;
pub const AV_FIELD_BB: i64 = 3;
pub const AV_FIELD_TB: i64 = 4;
pub const AV_FIELD_BT: i64 = 5;
pub const AV_LEVEL_UNKNOWN: i64 = -99;
pub const FF_COMPLIANCE_VERY_STRICT: i64 = 2;
pub const FF_COMPLIANCE_STRICT: i64 = 1;
pub const FF_COMPLIANCE_NORMAL: i64 = 0;
pub const FF_COMPLIANCE_UNOFFICIAL: i64 = -1;
pub const FF_COMPLIANCE_EXPERIMENTAL: i64 = -2;
pub const AV_EF_CRCCHECK: i64 = 1 << 0;
pub const AV_EF_BITSTREAM: i64 = 1 << 1;
pub const AV_EF_BUFFER: i64 = 1 << 2;
pub const AV_EF_EXPLODE: i64 = 1 << 3;
pub const AV_EF_IGNORE_ERR: i64 = 1 << 15;
pub const AV_EF_CAREFUL: i64 = 1 << 16;
pub const AV_EF_COMPLIANT: i64 = 1 << 17;
pub const AV_EF_AGGRESSIVE: i64 = 1 << 18;

// libavcodec/avcodec.h
pub const AV_CODEC_FLAG_UNALIGNED: i64 = 1 << 0;
pub const AV_CODEC_FLAG_QSCALE: i64 = 1 << 1;
pub const AV_CODEC_FLAG_4MV: i64 = 1 << 2;
pub const AV_CODEC_FLAG_OUTPUT_CORRUPT: i64 = 1 << 3;
pub const AV_CODEC_FLAG_QPEL: i64 = 1 << 4;
pub const AV_CODEC_FLAG_RECON_FRAME: i64 = 1 << 6;
pub const AV_CODEC_FLAG_COPY_OPAQUE: i64 = 1 << 7;
pub const AV_CODEC_FLAG_FRAME_DURATION: i64 = 1 << 8;
pub const AV_CODEC_FLAG_PASS1: i64 = 1 << 9;
pub const AV_CODEC_FLAG_PASS2: i64 = 1 << 10;
pub const AV_CODEC_FLAG_LOOP_FILTER: i64 = 1 << 11;
pub const AV_CODEC_FLAG_GRAY: i64 = 1 << 13;
pub const AV_CODEC_FLAG_PSNR: i64 = 1 << 15;
pub const AV_CODEC_FLAG_INTERLACED_DCT: i64 = 1 << 18;
pub const AV_CODEC_FLAG_LOW_DELAY: i64 = 1 << 19;
pub const AV_CODEC_FLAG_GLOBAL_HEADER: i64 = 1 << 22;
pub const AV_CODEC_FLAG_BITEXACT: i64 = 1 << 23;
pub const AV_CODEC_FLAG_AC_PRED: i64 = 1 << 24;
pub const AV_CODEC_FLAG_INTERLACED_ME: i64 = 1 << 29;
pub const AV_CODEC_FLAG_CLOSED_GOP: i64 = 1 << 31;
pub const AV_CODEC_FLAG2_FAST: i64 = 1 << 0;
pub const AV_CODEC_FLAG2_NO_OUTPUT: i64 = 1 << 2;
pub const AV_CODEC_FLAG2_LOCAL_HEADER: i64 = 1 << 3;
pub const AV_CODEC_FLAG2_CHUNKS: i64 = 1 << 15;
pub const AV_CODEC_FLAG2_IGNORE_CROP: i64 = 1 << 16;
pub const AV_CODEC_FLAG2_FIXED_FRAME_SIZE: i64 = 1 << 17;
pub const AV_CODEC_FLAG2_SHOW_ALL: i64 = 1 << 22;
pub const AV_CODEC_FLAG2_EXPORT_MVS: i64 = 1 << 28;
pub const AV_CODEC_FLAG2_SKIP_MANUAL: i64 = 1 << 29;
pub const AV_CODEC_FLAG2_RO_FLUSH_NOOP: i64 = 1 << 30;
pub const AV_CODEC_FLAG2_ICC_PROFILES: i64 = 1 << 31;
pub const AV_CODEC_EXPORT_DATA_MVS: i64 = 1 << 0;
pub const AV_CODEC_EXPORT_DATA_PRFT: i64 = 1 << 1;
pub const AV_CODEC_EXPORT_DATA_VIDEO_ENC_PARAMS: i64 = 1 << 2;
pub const AV_CODEC_EXPORT_DATA_FILM_GRAIN: i64 = 1 << 3;
pub const AV_CODEC_EXPORT_DATA_ENHANCEMENTS: i64 = 1 << 4;
pub const AV_HWACCEL_FLAG_IGNORE_LEVEL: i64 = 1 << 0;
pub const AV_HWACCEL_FLAG_ALLOW_HIGH_DEPTH: i64 = 1 << 1;
pub const AV_HWACCEL_FLAG_ALLOW_PROFILE_MISMATCH: i64 = 1 << 2;
pub const AV_HWACCEL_FLAG_UNSAFE_OUTPUT: i64 = 1 << 3;
pub const FF_BUG_AUTODETECT: i64 = 1;
pub const FF_BUG_XVID_ILACE: i64 = 4;
pub const FF_BUG_UMP4: i64 = 8;
pub const FF_BUG_NO_PADDING: i64 = 16;
pub const FF_BUG_AMV: i64 = 32;
pub const FF_BUG_QPEL_CHROMA: i64 = 64;
pub const FF_BUG_STD_QPEL: i64 = 128;
pub const FF_BUG_QPEL_CHROMA2: i64 = 256;
pub const FF_BUG_DIRECT_BLOCKSIZE: i64 = 512;
pub const FF_BUG_EDGE: i64 = 1024;
pub const FF_BUG_HPEL_CHROMA: i64 = 2048;
pub const FF_BUG_DC_CLIP: i64 = 4096;
pub const FF_BUG_MS: i64 = 8192;
pub const FF_BUG_TRUNCATED: i64 = 16384;
pub const FF_BUG_IEDGE: i64 = 32768;
pub const FF_BUG_H264_DP_NNZ: i64 = 65536;
pub const FF_DCT_AUTO: i64 = 0;
pub const FF_DCT_FASTINT: i64 = 1;
pub const FF_DCT_INT: i64 = 2;
pub const FF_DCT_MMX: i64 = 3;
pub const FF_DCT_ALTIVEC: i64 = 5;
pub const FF_DCT_FAAN: i64 = 6;
pub const FF_DCT_NEON: i64 = 7;
pub const FF_DCT_RVV: i64 = 8;
pub const FF_IDCT_AUTO: i64 = 0;
pub const FF_IDCT_INT: i64 = 1;
pub const FF_IDCT_SIMPLE: i64 = 2;
pub const FF_IDCT_SIMPLEMMX: i64 = 3;
pub const FF_IDCT_ARM: i64 = 7;
pub const FF_IDCT_ALTIVEC: i64 = 8;
pub const FF_IDCT_SIMPLEARM: i64 = 10;
pub const FF_IDCT_XVID: i64 = 14;
pub const FF_IDCT_SIMPLEARMV5TE: i64 = 16;
pub const FF_IDCT_SIMPLEARMV6: i64 = 17;
pub const FF_IDCT_FAAN: i64 = 20;
pub const FF_IDCT_SIMPLENEON: i64 = 22;
pub const FF_IDCT_SIMPLEAUTO: i64 = 128;
pub const FF_EC_GUESS_MVS: i64 = 1;
pub const FF_EC_DEBLOCK: i64 = 2;
pub const FF_EC_FAVOR_INTER: i64 = 256;
pub const FF_DEBUG_PICT_INFO: i64 = 1;
pub const FF_DEBUG_RC: i64 = 2;
pub const FF_DEBUG_BITSTREAM: i64 = 4;
pub const FF_DEBUG_MB_TYPE: i64 = 8;
pub const FF_DEBUG_QP: i64 = 16;
pub const FF_DEBUG_DCT_COEFF: i64 = 0x40;
pub const FF_DEBUG_SKIP: i64 = 0x80;
pub const FF_DEBUG_STARTCODE: i64 = 0x100;
pub const FF_DEBUG_ER: i64 = 0x400;
pub const FF_DEBUG_MMCO: i64 = 0x800;
pub const FF_DEBUG_BUGS: i64 = 0x1000;
pub const FF_DEBUG_BUFFERS: i64 = 0x8000;
pub const FF_DEBUG_THREADS: i64 = 0x1_0000;
pub const FF_DEBUG_GREEN_MD: i64 = 0x80_0000;
pub const FF_DEBUG_NOMC: i64 = 0x100_0000;
pub const FF_MB_DECISION_SIMPLE: i64 = 0;
pub const FF_MB_DECISION_BITS: i64 = 1;
pub const FF_MB_DECISION_RD: i64 = 2;
pub const FF_CMP_SAD: i64 = 0;
pub const FF_CMP_SSE: i64 = 1;
pub const FF_CMP_SATD: i64 = 2;
pub const FF_CMP_DCT: i64 = 3;
pub const FF_CMP_PSNR: i64 = 4;
pub const FF_CMP_BIT: i64 = 5;
pub const FF_CMP_RD: i64 = 6;
pub const FF_CMP_ZERO: i64 = 7;
pub const FF_CMP_VSAD: i64 = 8;
pub const FF_CMP_VSSE: i64 = 9;
pub const FF_CMP_NSSE: i64 = 10;
pub const FF_CMP_W53: i64 = 11;
pub const FF_CMP_W97: i64 = 12;
pub const FF_CMP_DCTMAX: i64 = 13;
pub const FF_CMP_MEDIAN_SAD: i64 = 15;
pub const FF_CMP_CHROMA: i64 = 256;
pub const FF_COMPRESSION_DEFAULT: i64 = -1;
pub const FF_SUB_CHARENC_MODE_DO_NOTHING: i64 = -1;
pub const FF_SUB_CHARENC_MODE_AUTOMATIC: i64 = 0;
pub const FF_SUB_CHARENC_MODE_PRE_DECODER: i64 = 1;
pub const FF_SUB_CHARENC_MODE_IGNORE: i64 = 2;
pub const FF_THREAD_FRAME: i64 = 1;
pub const FF_THREAD_SLICE: i64 = 2;

// libavcodec/packet.h
pub const AV_PKT_DATA_PALETTE: i64 = 0;
pub const AV_PKT_DATA_NEW_EXTRADATA: i64 = 1;
pub const AV_PKT_DATA_PARAM_CHANGE: i64 = 2;
pub const AV_PKT_DATA_H263_MB_INFO: i64 = 3;
pub const AV_PKT_DATA_REPLAYGAIN: i64 = 4;
pub const AV_PKT_DATA_DISPLAYMATRIX: i64 = 5;
pub const AV_PKT_DATA_STEREO3D: i64 = 6;
pub const AV_PKT_DATA_AUDIO_SERVICE_TYPE: i64 = 7;
pub const AV_PKT_DATA_QUALITY_STATS: i64 = 8;
pub const AV_PKT_DATA_FALLBACK_TRACK: i64 = 9;
pub const AV_PKT_DATA_CPB_PROPERTIES: i64 = 10;
pub const AV_PKT_DATA_SKIP_SAMPLES: i64 = 11;
pub const AV_PKT_DATA_JP_DUALMONO: i64 = 12;
pub const AV_PKT_DATA_STRINGS_METADATA: i64 = 13;
pub const AV_PKT_DATA_SUBTITLE_POSITION: i64 = 14;
pub const AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL: i64 = 15;
pub const AV_PKT_DATA_WEBVTT_IDENTIFIER: i64 = 16;
pub const AV_PKT_DATA_WEBVTT_SETTINGS: i64 = 17;
pub const AV_PKT_DATA_METADATA_UPDATE: i64 = 18;
pub const AV_PKT_DATA_MPEGTS_STREAM_ID: i64 = 19;
pub const AV_PKT_DATA_MASTERING_DISPLAY_METADATA: i64 = 20;
pub const AV_PKT_DATA_SPHERICAL: i64 = 21;
pub const AV_PKT_DATA_CONTENT_LIGHT_LEVEL: i64 = 22;
pub const AV_PKT_DATA_A53_CC: i64 = 23;
pub const AV_PKT_DATA_ENCRYPTION_INIT_INFO: i64 = 24;
pub const AV_PKT_DATA_ENCRYPTION_INFO: i64 = 25;
pub const AV_PKT_DATA_AFD: i64 = 26;
pub const AV_PKT_DATA_PRFT: i64 = 27;
pub const AV_PKT_DATA_ICC_PROFILE: i64 = 28;
pub const AV_PKT_DATA_DOVI_CONF: i64 = 29;
pub const AV_PKT_DATA_S12M_TIMECODE: i64 = 30;
pub const AV_PKT_DATA_DYNAMIC_HDR10_PLUS: i64 = 31;
pub const AV_PKT_DATA_IAMF_MIX_GAIN_PARAM: i64 = 32;
pub const AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM: i64 = 33;
pub const AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM: i64 = 34;
pub const AV_PKT_DATA_AMBIENT_VIEWING_ENVIRONMENT: i64 = 35;
pub const AV_PKT_DATA_FRAME_CROPPING: i64 = 36;
pub const AV_PKT_DATA_LCEVC: i64 = 37;
pub const AV_PKT_DATA_3D_REFERENCE_DISPLAYS: i64 = 38;
pub const AV_PKT_DATA_RTCP_SR: i64 = 39;
pub const AV_PKT_DATA_EXIF: i64 = 40;
pub const AV_PKT_DATA_DYNAMIC_HDR_SMPTE_2094_APP5: i64 = 41;
pub const AV_PKT_DATA_HEVC_CONF: i64 = 42;
pub const AV_PKT_DATA_GAIN_MAP_PARAMS: i64 = 43;

// libavcodec/codec.h
pub const AV_CODEC_CAP_DELAY: i64 = 1 << 5;
pub const AV_CODEC_CAP_EXPERIMENTAL: i64 = 1 << 9;
pub const AV_CODEC_CAP_CHANNEL_CONF: i64 = 1 << 10;
pub const AV_CODEC_CAP_ENCODER_FLUSH: i64 = 1 << 21;

// ---------------------------------------------------------------------------
// AVCodec / AVCodecContext framework
// ---------------------------------------------------------------------------
//
// Literal port of (FFmpeg release/9.1):
//   * `libavcodec/avcodec.c`  - `avcodec_open2`, `ff_codec_close`,
//     `avcodec_flush_buffers`, `avcodec_is_open`, `avcodec_receive_frame(_flags)`,
//     `get_bit_rate`;
//   * `libavcodec/options.c`  - `init_context_defaults`, `avcodec_alloc_context3`,
//     `avcodec_free_context`, `avcodec_get_class`;
//   * `libavcodec/decode.c`   - `avcodec_send_packet`, `ff_decode_receive_frame`,
//     `fill_frame_props`, `apply_cropping`, `frame_validate`;
//   * `libavcodec/encode.c`   - `avcodec_send_frame`, `avcodec_receive_packet`,
//     `ff_encode_receive_frame`;
//   * `libavcodec/codec_par.c`- `avcodec_parameters_to_context`,
//     `avcodec_parameters_from_context`.
//
// The C function-pointer codec model is mapped onto the local `Decoder` /
// `Encoder` traits ([`crate::traits`]): `avcodec_open2()` calls
// `Decoder::open` / `Encoder::open` with the parameters derived from the
// context, and dropping the trait object is the codec close (the traits have
// no close callback). The send/receive wrappers keep C's `AVCodecInternal`
// buffers and draining state on top of the trait's own packet/frame queues.

use std::fmt;
use std::sync::Arc;

use rustmpeg_util::opt::{
    av_opt_get, av_opt_get_chlayout, av_opt_get_image_size, av_opt_get_int, av_opt_get_pixel_fmt,
    av_opt_get_q, av_opt_set, av_opt_set_chlayout, av_opt_set_defaults2, av_opt_set_dict2,
    av_opt_set_image_size, av_opt_set_int, av_opt_set_pixel_fmt, av_opt_set_q, AVDictionary,
    OptObject,
};
use rustmpeg_util::{
    av_match_list, averror, AVERROR_BUG, AVERROR_EOF, AVChannelLayout, AVFrame, AVPacket,
    AVRational, AV_CHANNEL_ORDER_AMBISONIC, AV_CHANNEL_ORDER_CUSTOM, AV_CHANNEL_ORDER_NATIVE,
    AV_CHANNEL_ORDER_UNSPEC, AV_PIX_FMT_NONE, AV_SAMPLE_FMT_NONE,
};

use crate::codec_desc::{avcodec_descriptor_get, AVCodecDescriptor};
use crate::codec_id::{
    AVMEDIA_TYPE_ATTACHMENT, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_SUBTITLE,
    AVMEDIA_TYPE_UNKNOWN, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_NONE,
};
use crate::codec_par::{AVCodecParameters, ChannelLayout, AV_INPUT_BUFFER_PADDING_SIZE};
use crate::traits::{CodecRegistry, Decoder, Encoder, AVERROR_EAGAIN};

pub use crate::codec_desc::avcodec_get_name;
pub use crate::options::avcodec_get_class;

/// `AVERROR_EXPERIMENTAL` (libavutil/error.h).
pub const AVERROR_EXPERIMENTAL: i32 = -0x2bb2_afa8;

/// `FF_MAX_EXTRADATA_SIZE` (avcodec.c): `(1 << 28) - AV_INPUT_BUFFER_PADDING_SIZE`.
pub const FF_MAX_EXTRADATA_SIZE: usize = (1 << 28) - AV_INPUT_BUFFER_PADDING_SIZE;

/// `FF_SANE_NB_CHANNELS` (internal.h): upper bound on channel counts.
pub const FF_SANE_NB_CHANNELS: i64 = 512;

// ===========================================================================
// AVCodec descriptor and instance
// ===========================================================================

/// Whether a codec is used for decoding or encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AVCodecKind {
    Decoder,
    Encoder,
}

/// Static `AVCodec` descriptor fields (libavcodec/codec.h).
///
/// The C struct also carries the codec's function pointers; in this port the
/// live instance is held by [`AVCodecHandle`] / [`AVCodecInternal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AVCodec {
    pub name: &'static str,
    pub long_name: &'static str,
    pub media_type: i32,
    pub id: i32,
    pub capabilities: i32,
    pub kind: AVCodecKind,
}

/// One live codec object: the Rust replacement for `AVCodec`'s callback
/// table (`decode` / `receive_frame` / `encode` / `receive_packet`).
pub enum AVCodecInstance {
    Decoder(Box<dyn Decoder + Send>),
    Encoder(Box<dyn Encoder + Send>),
}

/// A codec found by [`avcodec_find_decoder`] & co: descriptor plus a fresh
/// instance created by the registry factory.
pub struct AVCodecHandle {
    pub codec: AVCodec,
    pub instance: AVCodecInstance,
}

impl AVCodecHandle {
    /// Wrap a decoder instance (descriptor fields taken from the local
    /// `codec_desc` table, like C's static `AVCodec`).
    #[must_use]
    pub fn from_decoder(decoder: Box<dyn Decoder + Send>) -> Self {
        let desc: Option<&AVCodecDescriptor> = avcodec_descriptor_get(decoder.codec_id());
        let codec = AVCodec {
            name: decoder.name(),
            long_name: desc.and_then(|d| d.long_name).unwrap_or(""),
            media_type: desc.map_or(AVMEDIA_TYPE_UNKNOWN, |d| d.media_type),
            id: decoder.codec_id(),
            capabilities: 0,
            kind: AVCodecKind::Decoder,
        };
        Self {
            codec,
            instance: AVCodecInstance::Decoder(decoder),
        }
    }

    /// Wrap an encoder instance.
    #[must_use]
    pub fn from_encoder(encoder: Box<dyn Encoder + Send>) -> Self {
        let desc: Option<&AVCodecDescriptor> = avcodec_descriptor_get(encoder.codec_id());
        let codec = AVCodec {
            name: encoder.name(),
            long_name: desc.and_then(|d| d.long_name).unwrap_or(""),
            media_type: desc.map_or(AVMEDIA_TYPE_UNKNOWN, |d| d.media_type),
            id: encoder.codec_id(),
            capabilities: 0,
            kind: AVCodecKind::Encoder,
        };
        Self {
            codec,
            instance: AVCodecInstance::Encoder(encoder),
        }
    }
}

// ===========================================================================
// AVCodecInternal
// ===========================================================================

/// C `AVCodecInternal` plus the `DecodeContext`/`EncodeContext` fields the
/// send/receive wrappers touch.
#[allow(clippy::struct_excessive_bools)]
pub struct AVCodecInternal {
    instance: AVCodecInstance,
    /// `avci->buffer_frame`.
    buffer_frame: Option<AVFrame>,
    /// `avci->buffer_pkt`.
    buffer_pkt: Option<AVPacket>,
    /// `avci->draining` (encoder drain requested by `avcodec_send_frame(NULL)`).
    draining: bool,
    /// `avci->draining_done`.
    draining_done: bool,
    /// `decode_ctx(avci)->draining_started`.
    draining_started: bool,
    /// Rust adaptation: the trait flush (`send_packet(None)` / `send_frame(None)`)
    /// is forwarded exactly once per drain.
    flush_sent: bool,
    /// `avci->skip_samples` (`= avctx->delay` at open).
    skip_samples: i32,
    /// `avci->recon_frame` (encoder reconstructed-frame output).
    recon_frame: Option<AVFrame>,
    /// `avci->needs_close`.
    needs_close: bool,
}

impl AVCodecInternal {
    fn new(instance: AVCodecInstance) -> Self {
        Self {
            instance,
            buffer_frame: None,
            buffer_pkt: None,
            draining: false,
            draining_done: false,
            draining_started: false,
            flush_sent: false,
            skip_samples: 0,
            recon_frame: None,
            needs_close: false,
        }
    }
}

// ===========================================================================
// AVCodecContext
// ===========================================================================

/// `AVCodecContext`.
///
/// The C struct's option-addressable fields live in [`AVCodecContext::opts`]
/// (an [`OptObject`] over the `AVCodecContext` `AVClass`), exactly like the C
/// struct is the storage behind `avcodec_options[]`. Fields without an
/// `AVOption` entry are kept typed below.
pub struct AVCodecContext {
    pub codec_type: i32,
    pub codec_id: i32,
    /// C: `const AVCodec *codec`.
    pub codec: Option<AVCodec>,
    /// C: `AVCodecInternal *internal` (non-`None` == `avcodec_is_open`).
    pub internal: Option<AVCodecInternal>,
    /// Storage for every field addressed by `avcodec_options[]`.
    pub opts: OptObject,
    /// C: `uint8_t *extradata` (zero-padded to `AV_INPUT_BUFFER_PADDING_SIZE`).
    pub extradata: Vec<u8>,
    /// C: `int extradata_size` (may be smaller than `extradata.len()`).
    pub extradata_size: i32,
    pub coded_width: i32,
    pub coded_height: i32,
    /// `avctx->framerate` (no `AVOption` entry in `options_table.h`).
    pub framerate: AVRational,
    /// Software pixel format (not an `AVOption`; set by decoders).
    pub sw_pix_fmt: i32,
    /// Sample format (not an `AVOption`; set by decoders/encoders).
    pub sample_fmt: i32,
    pub initial_padding: i32,
    pub trailing_padding: i32,
    pub seek_preroll: i32,
    /// C: `void *priv_data` for codec private options (no private class in the
    /// local codec model; kept for structure).
    pub priv_data: Option<OptObject>,
}

impl fmt::Debug for AVCodecContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AVCodecContext")
            .field("codec_type", &self.codec_type)
            .field("codec_id", &self.codec_id)
            .field("codec", &self.codec)
            .field("is_open", &self.is_open())
            .field("opts", &self.opts)
            .finish_non_exhaustive()
    }
}

impl AVCodecContext {
    /// The open codec state (`avctx->internal`); callers check
    /// [`AVCodecContext::is_open`] first, like C dereferences the pointer.
    fn internal(&mut self) -> &mut AVCodecInternal {
        self.internal.as_mut().expect("codec is open")
    }

    fn internal_ref(&self) -> &AVCodecInternal {
        self.internal.as_ref().expect("codec is open")
    }

    fn empty() -> Self {
        Self {
            codec_type: AVMEDIA_TYPE_UNKNOWN,
            codec_id: AV_CODEC_ID_NONE,
            codec: None,
            internal: None,
            opts: OptObject::new(Arc::clone(avcodec_get_class())),
            extradata: Vec::new(),
            extradata_size: 0,
            coded_width: 0,
            coded_height: 0,
            framerate: AVRational::new(0, 1),
            sw_pix_fmt: AV_PIX_FMT_NONE,
            sample_fmt: AV_SAMPLE_FMT_NONE,
            initial_padding: 0,
            trailing_padding: 0,
            seek_preroll: 0,
            priv_data: None,
        }
    }

    /// `avcodec_is_open()`.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.internal.is_some()
    }

    /// True when opened (or allocated) for a decoder.
    #[must_use]
    pub fn is_decoder(&self) -> bool {
        self.codec.is_some_and(|c| c.kind == AVCodecKind::Decoder)
    }

    /// True when opened (or allocated) for an encoder.
    #[must_use]
    pub fn is_encoder(&self) -> bool {
        self.codec.is_some_and(|c| c.kind == AVCodecKind::Encoder)
    }

    /// The `extradata` bytes (`codec->extradata[0 .. extradata_size]`).
    #[must_use]
    pub fn extradata(&self) -> &[u8] {
        let n = usize::try_from(self.extradata_size.max(0))
            .unwrap_or(0)
            .min(self.extradata.len());
        &self.extradata[..n]
    }

    // ---- generic option access (av_opt_get / av_opt_set) ----

    /// `av_opt_get()` as text (`None` when unset / not representable).
    #[must_use]
    pub fn option_value(&self, name: &str) -> Option<String> {
        let mut out = None;
        let ret = av_opt_get(&self.opts, name, 0, &mut out);
        if ret < 0 { None } else { out }
    }

    /// `av_opt_set()` (`None` clears a string option like C's NULL).
    ///
    /// # Errors
    ///
    /// Returns the `av_opt_set()` error: `AVERROR_OPTION_NOT_FOUND` for an
    /// unknown option, `AVERROR(EINVAL)` for an invalid value.
    pub fn set_option(&mut self, name: &str, value: Option<&str>) -> Result<(), i32> {
        let ret = av_opt_set(&mut self.opts, name, value, 0);
        if ret < 0 { Err(ret) } else { Ok(()) }
    }

    /// Integer option read (`av_opt_get_int`), 0 if absent.
    #[must_use]
    pub fn option_int(&self, name: &str) -> i64 {
        av_opt_get_int(&self.opts, name, 0).unwrap_or(0)
    }

    /// Integer option write (`av_opt_set_int`).
    pub fn set_option_int(&mut self, name: &str, value: i64) {
        let ret = av_opt_set_int(&mut self.opts, name, value, 0);
        debug_assert!(ret >= 0, "av_opt_set_int({name}) failed: {ret}");
    }

    fn option_q(&self, name: &str) -> AVRational {
        av_opt_get_q(&self.opts, name, 0).unwrap_or(AVRational::new(0, 1))
    }

    fn set_option_q(&mut self, name: &str, value: AVRational) {
        let ret = av_opt_set_q(&mut self.opts, name, value, 0);
        debug_assert!(ret >= 0, "av_opt_set_q({name}) failed: {ret}");
    }

    fn option_layout(&self, name: &str) -> AVChannelLayout {
        av_opt_get_chlayout(&self.opts, name, 0).unwrap_or_default()
    }

    fn set_option_layout(&mut self, name: &str, value: &AVChannelLayout) {
        let ret = av_opt_set_chlayout(&mut self.opts, name, value, 0);
        debug_assert!(ret >= 0, "av_opt_set_chlayout({name}) failed: {ret}");
    }

    fn option_pix_fmt(&self, name: &str) -> i32 {
        av_opt_get_pixel_fmt(&self.opts, name, 0).unwrap_or(AV_PIX_FMT_NONE)
    }

    fn set_option_pix_fmt(&mut self, name: &str, value: i32) {
        let ret = av_opt_set_pixel_fmt(&mut self.opts, name, value, 0);
        debug_assert!(ret >= 0, "av_opt_set_pixel_fmt({name}) failed: {ret}");
    }

    fn option_image_size(&self, name: &str) -> (i32, i32) {
        av_opt_get_image_size(&self.opts, name, 0).unwrap_or((0, 0))
    }

    fn set_option_image_size(&mut self, name: &str, w: i32, h: i32) {
        let ret = av_opt_set_image_size(&mut self.opts, name, w, h, 0);
        debug_assert!(ret >= 0, "av_opt_set_image_size({name}) failed: {ret}");
    }

    // ---- typed field access used by the generic framework ----

    /// `avctx->width` (stored in the `video_size` image-size option).
    #[must_use]
    pub fn width(&self) -> i32 {
        self.option_image_size("video_size").0
    }

    /// `avctx->height`.
    #[must_use]
    pub fn height(&self) -> i32 {
        self.option_image_size("video_size").1
    }

    /// Set `avctx->width`/`avctx->height`.
    pub fn set_width_height(&mut self, width: i32, height: i32) {
        self.set_option_image_size("video_size", width, height);
    }

    #[must_use]
    pub fn sample_rate(&self) -> i32 {
        self.option_int("ar") as i32
    }

    pub fn set_sample_rate(&mut self, value: i32) {
        self.set_option_int("ar", i64::from(value));
    }

    #[must_use]
    pub fn ch_layout(&self) -> AVChannelLayout {
        self.option_layout("ch_layout")
    }

    pub fn set_ch_layout(&mut self, layout: &AVChannelLayout) {
        self.set_option_layout("ch_layout", layout);
    }

    #[must_use]
    pub fn pix_fmt(&self) -> i32 {
        self.option_pix_fmt("pixel_format")
    }

    pub fn set_pix_fmt(&mut self, value: i32) {
        self.set_option_pix_fmt("pixel_format", value);
    }

    #[must_use]
    pub fn time_base(&self) -> AVRational {
        self.option_q("time_base")
    }

    pub fn set_time_base(&mut self, value: AVRational) {
        self.set_option_q("time_base", value);
    }

    #[must_use]
    pub fn pkt_timebase(&self) -> AVRational {
        self.option_q("pkt_timebase")
    }

    pub fn set_pkt_timebase(&mut self, value: AVRational) {
        self.set_option_q("pkt_timebase", value);
    }

    #[must_use]
    pub fn framerate(&self) -> AVRational {
        self.framerate
    }

    pub fn set_framerate(&mut self, value: AVRational) {
        self.framerate = value;
    }

    #[must_use]
    pub fn sample_aspect_ratio(&self) -> AVRational {
        self.option_q("aspect")
    }

    pub fn set_sample_aspect_ratio(&mut self, value: AVRational) {
        self.set_option_q("aspect", value);
    }

    #[must_use]
    pub fn bit_rate(&self) -> i64 {
        self.option_int("b")
    }

    pub fn set_bit_rate(&mut self, value: i64) {
        self.set_option_int("b", value);
    }

    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.option_int("frame_size") as i32
    }

    pub fn set_frame_size(&mut self, value: i32) {
        self.set_option_int("frame_size", i64::from(value));
    }

    #[must_use]
    pub fn block_align(&self) -> i32 {
        self.option_int("block_align") as i32
    }

    pub fn set_block_align(&mut self, value: i32) {
        self.set_option_int("block_align", i64::from(value));
    }

    #[must_use]
    pub fn flags(&self) -> i64 {
        self.option_int("flags")
    }

    #[must_use]
    pub fn flags2(&self) -> i64 {
        self.option_int("flags2")
    }

    #[must_use]
    pub fn profile(&self) -> i32 {
        self.option_int("profile") as i32
    }

    #[must_use]
    pub fn level(&self) -> i32 {
        self.option_int("level") as i32
    }

    #[must_use]
    pub fn delay(&self) -> i32 {
        self.option_int("delay") as i32
    }

    #[must_use]
    pub fn has_b_frames(&self) -> i32 {
        self.option_int("has_b_frames") as i32
    }

    #[must_use]
    pub fn codec_tag(&self) -> u32 {
        self.option_int("codec_tag") as u32
    }

    #[must_use]
    pub fn strict_std_compliance(&self) -> i32 {
        self.option_int("strict") as i32
    }

    #[must_use]
    pub fn max_pixels(&self) -> i64 {
        self.option_int("max_pixels")
    }

    #[must_use]
    pub fn lowres(&self) -> i32 {
        self.option_int("lowres") as i32
    }

    #[must_use]
    pub fn codec_whitelist(&self) -> Option<String> {
        // av_opt_get() renders an unset string as ""; the C field is NULL.
        // Distinguish via the default state instead.
        if rustmpeg_util::opt::av_opt_is_set_to_default_by_name(&self.opts, "codec_whitelist", 0) == 1
        {
            return None;
        }
        self.option_value("codec_whitelist")
    }

    #[must_use]
    pub fn bits_per_coded_sample(&self) -> i32 {
        self.option_int("bits_per_coded_sample") as i32
    }

    // ---- internal helpers ----

    fn is_open_and(&self, kind: AVCodecKind) -> bool {
        self.is_open() && self.codec.is_some_and(|c| c.kind == kind)
    }

    /// `av_opt_get_int("frame_number")` used as `avctx->frame_num`.
    fn frame_num(&self) -> i64 {
        self.option_int("frame_number")
    }

    fn set_frame_num(&mut self, value: i64) {
        self.set_option_int("frame_number", value);
    }

    /// `avcodec_parameters_from_context` into a fresh `AVCodecParameters`.
    fn parameters_for_open(&self) -> Result<AVCodecParameters, i32> {
        let mut par = AVCodecParameters::default();
        avcodec_parameters_from_context(&mut par, self)?;
        Ok(par)
    }

    // ---- decoder receive path (decode.c) ----

    /// `ff_decode_receive_frame_internal()` adapted to the trait model:
    /// pull frames from the decoder, feeding it buffered packets and the
    /// final flush signal as needed.
    fn decode_receive_frame_internal(&mut self) -> Result<AVFrame, i32> {
        if self.internal.as_ref().is_some_and(|i| i.draining_done) {
            return Err(AVERROR_EOF);
        }
        loop {
            let res = match &mut self.internal().instance {
                AVCodecInstance::Decoder(d) => d.receive_frame(),
                AVCodecInstance::Encoder(_) => return Err(averror(22)),
            };
            match res {
                Ok(mut frame) => {
                    if self.codec_type == AVMEDIA_TYPE_VIDEO {
                        if frame.width == 0 {
                            frame.width = self.width();
                        }
                        if frame.height == 0 {
                            frame.height = self.height();
                        }
                    }
                    self.fill_frame_props(&mut frame);
                    return Ok(frame);
                }
                Err(AVERROR_EAGAIN) => {
                    if let Some(pkt) = self.internal().buffer_pkt.take() {
                        let res = match &mut self.internal().instance {
                            AVCodecInstance::Decoder(d) => d.send_packet(Some(&pkt)),
                            AVCodecInstance::Encoder(_) => unreachable!(),
                        };
                        res?;
                        continue;
                    }
                    let internal = self.internal();
                    if internal.draining_started && !internal.flush_sent {
                        internal.flush_sent = true;
                        let res = match &mut internal.instance {
                            AVCodecInstance::Decoder(d) => d.send_packet(None),
                            AVCodecInstance::Encoder(_) => unreachable!(),
                        };
                        res?;
                        continue;
                    }
                    return Err(AVERROR_EAGAIN);
                }
                Err(AVERROR_EOF) => {
                    self.internal().draining_done = true;
                    return Err(AVERROR_EOF);
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// `fill_frame_props()` (decode.c).
    fn fill_frame_props(&self, frame: &mut AVFrame) {
        if frame.color_primaries == AVCOL_PRI_UNSPECIFIED as i32 {
            frame.color_primaries = self.option_int("color_primaries") as i32;
        }
        if frame.color_trc == AVCOL_TRC_UNSPECIFIED as i32 {
            frame.color_trc = self.option_int("color_trc") as i32;
        }
        if frame.colorspace == AVCOL_SPC_UNSPECIFIED as i32 {
            frame.colorspace = self.option_int("colorspace") as i32;
        }
        if frame.color_range == AVCOL_RANGE_UNSPECIFIED as i32 {
            frame.color_range = self.option_int("color_range") as i32;
        }
        if frame.chroma_location == AVCHROMA_LOC_UNSPECIFIED as i32 {
            frame.chroma_location = self.option_int("chroma_sample_location") as i32;
        }
        if frame.alpha_mode == AVALPHA_MODE_UNSPECIFIED as i32 {
            frame.alpha_mode = self.option_int("alpha_mode") as i32;
        }

        if self.codec_type == AVMEDIA_TYPE_VIDEO {
            if frame.sample_aspect_ratio.num == 0 {
                frame.sample_aspect_ratio = self.sample_aspect_ratio();
            }
            if frame.format == AV_PIX_FMT_NONE {
                frame.format = self.pix_fmt();
            }
        } else if self.codec_type == AVMEDIA_TYPE_AUDIO {
            if frame.format == AV_SAMPLE_FMT_NONE {
                frame.format = self.sample_fmt;
            }
            if frame.ch_layout.nb_channels == 0 {
                frame.ch_layout = self.ch_layout();
            }
            if frame.sample_rate == 0 {
                frame.sample_rate = self.sample_rate();
            }
        }
    }

    /// `frame_validate()` (decode.c). C `av_assert0(0)` for other media
    /// types is modeled as `AVERROR_BUG`.
    fn frame_validate(&self, frame: &AVFrame) -> Result<(), i32> {
        if frame.buf[0].is_none() || frame.format < 0 {
            return Err(AVERROR_BUG);
        }
        match self.codec_type {
            AVMEDIA_TYPE_VIDEO => {
                if frame.width <= 0 || frame.height <= 0 {
                    return Err(AVERROR_BUG);
                }
            }
            AVMEDIA_TYPE_AUDIO => {
                if !av_channel_layout_check(&frame.ch_layout) || frame.sample_rate <= 0 {
                    return Err(AVERROR_BUG);
                }
            }
            _ => return Err(AVERROR_BUG),
        }
        Ok(())
    }

    /// `apply_cropping()` (decode.c).
    fn apply_cropping(&self, frame: &mut AVFrame) -> Result<(), i32> {
        let width = usize::try_from(frame.width).unwrap_or(0);
        let height = usize::try_from(frame.height).unwrap_or(0);
        if frame.crop_right >= width
            || frame.crop_left >= width - frame.crop_right
            || frame.crop_bottom >= height
            || frame.crop_top >= height - frame.crop_bottom
        {
            frame.crop_left = 0;
            frame.crop_right = 0;
            frame.crop_top = 0;
            frame.crop_bottom = 0;
            return Ok(());
        }
        if self.option_int("apply_cropping") == 0 {
            return Ok(());
        }
        let flags = if self.flags() & AV_CODEC_FLAG_UNALIGNED != 0 {
            rustmpeg_util::frame_crop::UNALIGNED
        } else {
            0
        };
        let ret = rustmpeg_util::av_frame_apply_cropping(frame, flags);
        if ret < 0 { Err(ret) } else { Ok(()) }
    }

    /// `ff_decode_receive_frame()` (decode.c).
    fn ff_decode_receive_frame(&mut self, frame: &mut AVFrame) -> Result<(), i32> {
        if let Some(buffered) = self.internal().buffer_frame.take() {
            *frame = buffered;
        } else {
            *frame = self.decode_receive_frame_internal()?;
        }

        self.frame_validate(frame)?;
        if self.codec_type == AVMEDIA_TYPE_VIDEO {
            self.apply_cropping(frame)?;
        }
        let n = self.frame_num();
        self.set_frame_num(n + 1);
        Ok(())
    }

    /// `ff_encode_receive_frame()` (encode.c): reconstructed frame output.
    fn ff_encode_receive_frame(&mut self, frame: &mut AVFrame) -> Result<(), i32> {
        let internal = self.internal();
        let Some(recon) = internal.recon_frame.as_ref() else {
            return Err(averror(22));
        };
        if recon.buf[0].is_none() {
            return Err(if internal.draining_done {
                AVERROR_EOF
            } else {
                AVERROR_EAGAIN
            });
        }
        *frame = internal.recon_frame.take().expect("checked");
        Ok(())
    }

    // ---- encoder receive path (encode.c) ----

    /// `encode_receive_packet_internal()` adapted to the trait model.
    fn encode_receive_packet_internal(&mut self) -> Result<AVPacket, i32> {
        if self.internal.as_ref().is_some_and(|i| i.draining_done) {
            return Err(AVERROR_EOF);
        }
        loop {
            let res = match &mut self.internal().instance {
                AVCodecInstance::Encoder(e) => e.receive_packet(),
                AVCodecInstance::Decoder(_) => return Err(averror(22)),
            };
            match res {
                Ok(pkt) => return Ok(pkt),
                Err(AVERROR_EAGAIN) => {
                    if let Some(frame) = self.internal().buffer_frame.take() {
                        let res = match &mut self.internal().instance {
                            AVCodecInstance::Encoder(e) => e.send_frame(Some(&frame)),
                            AVCodecInstance::Decoder(_) => unreachable!(),
                        };
                        res?;
                        continue;
                    }
                    let internal = self.internal();
                    if internal.draining && !internal.flush_sent {
                        internal.flush_sent = true;
                        let res = match &mut internal.instance {
                            AVCodecInstance::Encoder(e) => e.send_frame(None),
                            AVCodecInstance::Decoder(_) => unreachable!(),
                        };
                        res?;
                        continue;
                    }
                    return Err(AVERROR_EAGAIN);
                }
                Err(AVERROR_EOF) => {
                    self.internal().draining_done = true;
                    return Err(AVERROR_EOF);
                }
                Err(e) => return Err(e),
            }
        }
    }
}

// ===========================================================================
// options.c: init_context_defaults / alloc / free / class
// ===========================================================================

/// `avcodec_alloc_context3()` (options.c `init_context_defaults`).
#[must_use]
pub fn avcodec_alloc_context3(codec: Option<&AVCodec>) -> AVCodecContext {
    let mut ctx = AVCodecContext::empty();

    ctx.codec_type = codec.map_or(AVMEDIA_TYPE_UNKNOWN, |c| c.media_type);
    if let Some(codec) = codec {
        ctx.codec = Some(*codec);
        ctx.codec_id = codec.id;
    }

    let mask = match ctx.codec_type {
        AVMEDIA_TYPE_AUDIO => rustmpeg_util::opt::AV_OPT_FLAG_AUDIO_PARAM,
        AVMEDIA_TYPE_VIDEO => rustmpeg_util::opt::AV_OPT_FLAG_VIDEO_PARAM,
        AVMEDIA_TYPE_SUBTITLE => rustmpeg_util::opt::AV_OPT_FLAG_SUBTITLE_PARAM,
        _ => 0,
    };
    av_opt_set_defaults2(&mut ctx.opts, mask, mask);

    // av_channel_layout_uninit(&s->ch_layout); s->ch_layout.order = UNSPEC;
    let _ = av_opt_set_chlayout(&mut ctx.opts, "ch_layout", &AVChannelLayout::default(), 0);

    let _ = av_opt_set_q(&mut ctx.opts, "time_base", AVRational::new(0, 1), 0);
    ctx.framerate = AVRational::new(0, 1);
    let _ = av_opt_set_q(&mut ctx.opts, "pkt_timebase", AVRational::new(0, 1), 0);
    let _ = av_opt_set_q(&mut ctx.opts, "aspect", AVRational::new(0, 1), 0);
    let _ = av_opt_set_pixel_fmt(&mut ctx.opts, "pixel_format", AV_PIX_FMT_NONE, 0);
    ctx.sw_pix_fmt = AV_PIX_FMT_NONE;
    ctx.sample_fmt = AV_SAMPLE_FMT_NONE;

    // codec2->priv_data_size / priv_class: the local codec model has no
    // private class, so priv_data stays None.
    ctx
}

/// `avcodec_free_context()`.
pub fn avcodec_free_context(pavctx: &mut Option<AVCodecContext>) {
    if let Some(mut avctx) = pavctx.take() {
        ff_codec_close(&mut avctx);
    }
}

/// `ff_codec_close()` (avcodec.c).
pub fn ff_codec_close(avctx: &mut AVCodecContext) {
    if avctx.is_open() {
        if let Some(internal) = avctx.internal.take() {
            // codec->close: the local Decoder/Encoder traits have no close
            // callback, so dropping the instance is the close.
            drop(internal);
        }
    }
    avctx.codec = None;
}

/// Legacy public name for [`ff_codec_close`] (`avcodec_close` was removed
/// upstream in 7.0; kept here because the task surface names it).
pub fn avcodec_close(avctx: &mut AVCodecContext) {
    ff_codec_close(avctx);
}

// ===========================================================================
// avcodec.c: open / flush / is_open
// ===========================================================================

/// `avcodec_open2()`.
///
/// Errors are the C `int` return values (`AVERROR(EINVAL)` etc.).
///
/// # Errors
///
/// Propagates every C failure: `AVERROR(EINVAL)` for a missing/mismatched
/// codec or invalid parameters, `AVERROR_EXPERIMENTAL`, option-dictionary
/// errors from `av_opt_set_dict2`, and the codec's own `open()` error.
#[allow(clippy::too_many_lines)]
pub fn avcodec_open2(
    ctx: &mut AVCodecContext,
    codec: Option<AVCodecHandle>,
    options: Option<&AVDictionary>,
) -> Result<(), i32> {
    if ctx.is_open() {
        return Ok(());
    }
    if codec.is_none() && ctx.codec.is_none() {
        return Err(averror(22));
    }
    if let (Some(handle), Some(avctx_codec)) = (&codec, &ctx.codec) {
        if handle.codec != *avctx_codec {
            return Err(averror(22));
        }
    }
    let Some(handle) = codec else {
        // A codec descriptor without an instance cannot be opened in the
        // Rust model: avcodec_find_* returns the instance-carrying handle.
        return Err(averror(22));
    };
    let desc = handle.codec;

    if (ctx.codec_type != AVMEDIA_TYPE_UNKNOWN && ctx.codec_type != desc.media_type)
        || (ctx.codec_id != AV_CODEC_ID_NONE && ctx.codec_id != desc.id)
    {
        return Err(averror(22));
    }

    ctx.codec_type = desc.media_type;
    ctx.codec_id = desc.id;
    ctx.codec = Some(desc);

    if ctx.extradata_size < 0 || ctx.extradata_size as usize >= FF_MAX_EXTRADATA_SIZE {
        // C returns directly here: the codec stays set (no ff_codec_close).
        return Err(averror(22));
    }

    // C first extracts codec_whitelist from the dict; applying the whole dict
    // up front is equivalent (av_opt_set_dict2 leaves unknown entries).
    if let Some(dict) = options {
        let mut dict = Some(dict.clone());
        let ret = av_opt_set_dict2(
            &mut ctx.opts,
            &mut dict,
            rustmpeg_util::opt::AV_OPT_SEARCH_CHILDREN,
        );
        if ret < 0 {
            ff_codec_close(ctx);
            return Err(ret);
        }
    }

    if let Some(whitelist) = ctx.codec_whitelist() {
        if !av_match_list(desc.name, &whitelist, b',') {
            // C returns directly here: the codec stays set (no ff_codec_close).
            return Err(averror(22));
        }
    }

    ctx.internal = Some(AVCodecInternal::new(handle.instance));

    // ---- dimensions ----
    let codec_id = ctx.codec_id;
    let special_dims = ctx.coded_width != 0
        && ctx.coded_height != 0
        && ctx.width() != 0
        && ctx.height() != 0
        && matches!(
            codec_id,
            crate::codec_id::AV_CODEC_ID_H264
                | crate::codec_id::AV_CODEC_ID_VP6F
                | crate::codec_id::AV_CODEC_ID_DXV
        );
    if !special_dims {
        let ret = if ctx.coded_width != 0 && ctx.coded_height != 0 {
            ff_set_dimensions(ctx, ctx.coded_width, ctx.coded_height)
        } else if ctx.width() != 0 && ctx.height() != 0 {
            let (w, h) = (ctx.width(), ctx.height());
            ff_set_dimensions(ctx, w, h)
        } else {
            0
        };
        if ret < 0 {
            ff_codec_close(ctx);
            return Err(ret);
        }
    }

    if (ctx.coded_width != 0 || ctx.coded_height != 0 || ctx.width() != 0 || ctx.height() != 0)
        && (av_image_check_size2(
            ctx.coded_width as u32,
            ctx.coded_height as u32,
            ctx.max_pixels(),
            AV_PIX_FMT_NONE,
        ) < 0
            || av_image_check_size2(
                ctx.width() as u32,
                ctx.height() as u32,
                ctx.max_pixels(),
                AV_PIX_FMT_NONE,
            ) < 0)
    {
        ff_set_dimensions(ctx, 0, 0);
    }

    if ctx.width() > 0 && ctx.height() > 0 {
        let sar = ctx.sample_aspect_ratio();
        if av_image_check_sar(ctx.width() as u32, ctx.height() as u32, sar) < 0 {
            ctx.set_sample_aspect_ratio(AVRational::new(0, 1));
        }
    }

    // ---- parameter sanity ----
    let capabilities = desc.capabilities;
    let sample_rate = ctx.sample_rate();
    if sample_rate < 0
        || (sample_rate == 0
            && ctx.codec_type == AVMEDIA_TYPE_AUDIO
            && capabilities & AV_CODEC_CAP_CHANNEL_CONF as i32 == 0)
    {
        ff_codec_close(ctx);
        return Err(averror(22));
    }
    if ctx.block_align() < 0 {
        ff_codec_close(ctx);
        return Err(averror(22));
    }

    let layout = ctx.ch_layout();
    if ctx.codec_type == AVMEDIA_TYPE_AUDIO
        && layout.nb_channels == 0
        && capabilities & AV_CODEC_CAP_CHANNEL_CONF as i32 == 0
    {
        ff_codec_close(ctx);
        return Err(averror(22));
    }
    if layout.nb_channels != 0 && !av_channel_layout_check(&layout) {
        ff_codec_close(ctx);
        return Err(averror(22));
    }
    if i64::from(layout.nb_channels) > FF_SANE_NB_CHANNELS {
        ff_codec_close(ctx);
        return Err(averror(22));
    }

    ctx.set_frame_num(0);

    if capabilities & AV_CODEC_CAP_EXPERIMENTAL as i32 != 0
        && ctx.strict_std_compliance() > FF_COMPLIANCE_EXPERIMENTAL as i32
    {
        ff_codec_close(ctx);
        return Err(AVERROR_EXPERIMENTAL);
    }

    if ctx.codec_type == AVMEDIA_TYPE_AUDIO {
        let tb = ctx.time_base();
        if tb.num == 0 || tb.den == 0 {
            let sr = ctx.sample_rate();
            ctx.set_time_base(AVRational::new(1, sr));
        }
    }

    // ff_decode_preinit / ff_encode_preinit and threading are not modeled;
    // the codec init is the trait's open().
    let par = match ctx.parameters_for_open() {
        Ok(par) => par,
        Err(e) => {
            ff_codec_close(ctx);
            return Err(e);
        }
    };
    let opened = match &mut ctx.internal().instance {
        AVCodecInstance::Decoder(d) => d.open(&par),
        AVCodecInstance::Encoder(e) => e.open(&par),
    };
    if let Err(e) = opened {
        ff_codec_close(ctx);
        return Err(e);
    }

    if ctx.is_decoder() {
        if ctx.bit_rate() == 0 {
            let br = get_bit_rate(ctx);
            ctx.set_bit_rate(br);
        }
        if ctx.codec_type == AVMEDIA_TYPE_AUDIO
            && ctx.frame_size() == 0
            && ctx.flags2() & AV_CODEC_FLAG2_FIXED_FRAME_SIZE != 0
        {
            ff_codec_close(ctx);
            return Err(averror(22));
        }
        let delay = ctx.delay();
        ctx.internal().skip_samples = delay;

        let layout = ctx.ch_layout();
        if (layout.nb_channels != 0 && !av_channel_layout_check(&layout))
            || i64::from(layout.nb_channels) > FF_SANE_NB_CHANNELS
        {
            ff_codec_close(ctx);
            return Err(averror(22));
        }
        if ctx.bits_per_coded_sample() < 0 {
            ff_codec_close(ctx);
            return Err(averror(22));
        }
    }

    ctx.internal().needs_close = true;
    Ok(())
}

/// `avcodec_flush_buffers()` (avcodec.c).
pub fn avcodec_flush_buffers(avctx: &mut AVCodecContext) {
    let is_encoder = avctx.is_encoder();
    let caps = avctx.codec.map_or(0, |c| c.capabilities);
    let Some(internal) = avctx.internal.as_mut() else {
        return;
    };

    if is_encoder {
        if caps & AV_CODEC_CAP_ENCODER_FLUSH as i32 == 0 {
            // Encoders that do not declare flush support are a no-op.
            return;
        }
        // ff_encode_flush_buffers()
        internal.buffer_frame = None;
        internal.recon_frame = None;
    } else {
        // ff_decode_flush_buffers()
        internal.draining_started = false;
    }

    internal.draining = false;
    internal.draining_done = false;
    internal.flush_sent = false;
    internal.buffer_frame = None;
    internal.buffer_pkt = None;

    match &mut internal.instance {
        AVCodecInstance::Decoder(d) => d.flush(),
        AVCodecInstance::Encoder(e) => e.flush(),
    }
}

/// `avcodec_is_open()`.
#[must_use]
pub fn avcodec_is_open(s: &AVCodecContext) -> bool {
    s.is_open()
}

// ===========================================================================
// avcodec.c: receive_frame (both directions)
// ===========================================================================

/// `avcodec_receive_frame()`.
///
/// `frame` is unref'ed first, like C.
///
/// # Errors
///
/// `AVERROR(EAGAIN)` when more input is needed, `AVERROR_EOF` once the
/// decoder is drained, `AVERROR(EINVAL)` when the context is not open, and
/// `AVERROR_BUG` when a decoder produced an invalid frame.
pub fn avcodec_receive_frame(
    avctx: &mut AVCodecContext,
    frame: &mut AVFrame,
) -> Result<(), i32> {
    *frame = AVFrame::new();
    if !avctx.is_open() || avctx.codec.is_none() {
        return Err(averror(22));
    }
    if avctx.is_decoder() {
        avctx.ff_decode_receive_frame(frame)
    } else {
        avctx.ff_encode_receive_frame(frame)
    }
}

// ===========================================================================
// decode.c: avcodec_send_packet
// ===========================================================================

/// `avcodec_send_packet()`.
///
/// # Errors
///
/// `AVERROR(EINVAL)` when not open as a decoder or for a zero-size packet
/// with data, `AVERROR_EOF` after draining started, `AVERROR(EAGAIN)` when a
/// packet is already buffered, or a decoder error.
pub fn avcodec_send_packet(
    avctx: &mut AVCodecContext,
    avpkt: Option<&AVPacket>,
) -> Result<(), i32> {
    if !avctx.is_open_and(AVCodecKind::Decoder) {
        return Err(averror(22));
    }
    if avctx.internal_ref().draining_started {
        return Err(AVERROR_EOF);
    }
    if let Some(pkt) = avpkt {
        // C: `avpkt && !avpkt->size && avpkt->data` (an empty packet with a
        // data pointer is invalid; flush is the NULL packet).
        if pkt.size() == 0 {
            return Err(averror(22));
        }
        if avctx.internal_ref().buffer_pkt.is_some() {
            return Err(AVERROR_EAGAIN);
        }
        avctx.internal().buffer_pkt = Some(pkt.clone());
    } else {
        avctx.internal().draining_started = true;
    }

    if avctx.internal_ref().buffer_frame.is_none()
        && !avctx.internal_ref().draining_started
    {
        match avctx.decode_receive_frame_internal() {
            Ok(frame) => avctx.internal().buffer_frame = Some(frame),
            Err(e) if e == AVERROR_EAGAIN || e == AVERROR_EOF => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

// ===========================================================================
// encode.c: avcodec_send_frame / avcodec_receive_packet
// ===========================================================================

/// `avcodec_send_frame()`.
///
/// # Errors
///
/// `AVERROR(EINVAL)` when not open as an encoder, `AVERROR_EOF` after
/// draining started, `AVERROR(EAGAIN)` when a frame is already buffered, or
/// an encoder error.
pub fn avcodec_send_frame(
    avctx: &mut AVCodecContext,
    frame: Option<&AVFrame>,
) -> Result<(), i32> {
    if !avctx.is_open_and(AVCodecKind::Encoder) {
        return Err(averror(22));
    }
    if avctx.internal_ref().draining {
        return Err(AVERROR_EOF);
    }
    if avctx.internal_ref().buffer_frame.is_some() {
        return Err(AVERROR_EAGAIN);
    }
    match frame {
        None => avctx.internal().draining = true,
        Some(frame) => {
            // encode_send_frame_internal(): the frame is buffered for the encoder.
            avctx.internal().buffer_frame = Some(frame.clone());
        }
    }

    if avctx.internal_ref().buffer_pkt.is_none() {
        match avctx.encode_receive_packet_internal() {
            Ok(pkt) => avctx.internal().buffer_pkt = Some(pkt),
            Err(e) if e == AVERROR_EAGAIN || e == AVERROR_EOF => {}
            Err(e) => return Err(e),
        }
    }

    let n = avctx.frame_num();
    avctx.set_frame_num(n + 1);
    Ok(())
}

/// `avcodec_receive_packet()`.
///
/// # Errors
///
/// `AVERROR(EAGAIN)` when more frames are needed, `AVERROR_EOF` once the
/// encoder is drained, `AVERROR(EINVAL)` when not open, or an encoder error.
pub fn avcodec_receive_packet(
    avctx: &mut AVCodecContext,
    avpkt: &mut AVPacket,
) -> Result<(), i32> {
    *avpkt = AVPacket::new(&[]); // av_packet_unref(avpkt)
    if !avctx.is_open_and(AVCodecKind::Encoder) {
        return Err(averror(22));
    }
    if let Some(pkt) = avctx.internal().buffer_pkt.take() {
        *avpkt = pkt;
    } else {
        *avpkt = avctx.encode_receive_packet_internal()?;
    }
    Ok(())
}

// ===========================================================================
// allcodecs.c: find (mapped onto the local CodecRegistry)
// ===========================================================================

/// `avcodec_find_decoder()` (first registry match).
#[must_use]
pub fn avcodec_find_decoder(registry: &CodecRegistry, id: i32) -> Option<AVCodecHandle> {
    registry.find_decoder(id).map(AVCodecHandle::from_decoder)
}

/// `avcodec_find_decoder_by_name()` (first registry match on the codec name).
#[must_use]
pub fn avcodec_find_decoder_by_name(registry: &CodecRegistry, name: &str) -> Option<AVCodecHandle> {
    registry.find_decoder_by_name(name).map(AVCodecHandle::from_decoder)
}

/// `avcodec_find_encoder()` (first registry match).
#[must_use]
pub fn avcodec_find_encoder(registry: &CodecRegistry, id: i32) -> Option<AVCodecHandle> {
    registry.find_encoder(id).map(AVCodecHandle::from_encoder)
}

/// `avcodec_find_encoder_by_name()` (first registry match on the codec name).
#[must_use]
pub fn avcodec_find_encoder_by_name(registry: &CodecRegistry, name: &str) -> Option<AVCodecHandle> {
    registry.find_encoder_by_name(name).map(AVCodecHandle::from_encoder)
}

// ===========================================================================
// codec_par.c: avcodec_parameters_to_context / from_context
// ===========================================================================

/// `codec_parameters_reset()` (`codec_par.c`): zeroed struct with the C
/// post-memset fixups.
fn codec_parameters_reset() -> AVCodecParameters {
    AVCodecParameters {
        codec_type: AVMEDIA_TYPE_UNKNOWN,
        codec_id: AV_CODEC_ID_NONE,
        format: -1,
        field_order: AV_FIELD_UNKNOWN as i32,
        color_range: AVCOL_RANGE_UNSPECIFIED as i32,
        ..AVCodecParameters::default()
    }
}

/// `avcodec_parameters_to_context()`.
///
/// `coded_side_data` and `alpha_mode` are not part of the local
/// `AVCodecParameters`; they are documented limits (see module docs).
///
/// # Errors
///
/// Always `Ok` in this port; the C `AVERROR(ENOMEM)` paths return on
/// allocation failure, which `Vec` handles by panicking on OOM.
pub fn avcodec_parameters_to_context(
    codec: &mut AVCodecContext,
    par: &AVCodecParameters,
) -> Result<(), i32> {
    codec.codec_type = par.codec_type;
    codec.codec_id = par.codec_id;
    codec.set_option_int("codec_tag", i64::from(par.codec_tag));

    codec.set_bit_rate(par.bit_rate);
    codec.set_option_int("bits_per_coded_sample", i64::from(par.bits_per_coded_sample));
    codec.set_option_int("bits_per_raw_sample", i64::from(par.bits_per_raw_sample));
    codec.set_option_int("profile", i64::from(par.profile));
    codec.set_option_int("level", i64::from(par.level));

    match par.codec_type {
        AVMEDIA_TYPE_VIDEO => {
            codec.set_pix_fmt(par.format);
            codec.set_width_height(par.width, par.height);
            codec.set_option_int("field_order", i64::from(par.field_order));
            codec.set_option_int("color_range", i64::from(par.color_range));
            codec.set_option_int("color_primaries", i64::from(par.color_primaries));
            codec.set_option_int("color_trc", i64::from(par.color_trc));
            codec.set_option_int("colorspace", i64::from(par.color_space));
            codec.set_option_int(
                "chroma_sample_location",
                i64::from(par.chroma_location),
            );
            codec.set_sample_aspect_ratio(par.sample_aspect_ratio);
            codec.set_option_int("has_b_frames", i64::from(par.video_delay));
            codec.set_framerate(par.framerate);
        }
        AVMEDIA_TYPE_AUDIO => {
            codec.sample_fmt = par.format;
            codec.set_ch_layout(&channel_layout_from_par(&par.ch_layout));
            codec.set_sample_rate(par.sample_rate);
            codec.set_block_align(par.block_align);
            codec.set_frame_size(par.frame_size);
            codec.initial_padding = par.initial_padding;
            codec.trailing_padding = par.trailing_padding;
            codec.seek_preroll = par.seek_preroll;
        }
        AVMEDIA_TYPE_SUBTITLE => {
            codec.set_width_height(par.width, par.height);
        }
        _ => {}
    }

    codec.extradata_size = 0;
    codec.extradata = Vec::new();
    if !par.extradata.is_empty() {
        // C: av_mallocz(size + AV_INPUT_BUFFER_PADDING_SIZE) + memcpy.
        let mut buf = vec![0u8; par.extradata.len() + AV_INPUT_BUFFER_PADDING_SIZE];
        buf[..par.extradata.len()].copy_from_slice(&par.extradata);
        codec.extradata = buf;
        codec.extradata_size = par.extradata.len() as i32;
    }
    Ok(())
}

/// `avcodec_parameters_from_context()`.
///
/// # Errors
///
/// Always `Ok` in this port (C returns `AVERROR(ENOMEM)` on allocation
/// failure and `av_channel_layout_copy` errors).
pub fn avcodec_parameters_from_context(
    par: &mut AVCodecParameters,
    codec: &AVCodecContext,
) -> Result<(), i32> {
    *par = codec_parameters_reset();

    par.codec_type = codec.codec_type;
    par.codec_id = codec.codec_id;
    par.codec_tag = codec.codec_tag();

    par.bit_rate = codec.bit_rate();
    par.bits_per_coded_sample = codec.bits_per_coded_sample();
    par.bits_per_raw_sample = codec.option_int("bits_per_raw_sample") as i32;
    par.profile = codec.profile();
    par.level = codec.level();

    match par.codec_type {
        AVMEDIA_TYPE_VIDEO => {
            par.format = if codec.sw_pix_fmt == AV_PIX_FMT_NONE {
                codec.pix_fmt()
            } else {
                codec.sw_pix_fmt
            };
            par.width = codec.width();
            par.height = codec.height();
            par.field_order = codec.option_int("field_order") as i32;
            par.color_range = codec.option_int("color_range") as i32;
            par.color_primaries = codec.option_int("color_primaries") as i32;
            par.color_trc = codec.option_int("color_trc") as i32;
            par.color_space = codec.option_int("colorspace") as i32;
            par.chroma_location = codec.option_int("chroma_sample_location") as i32;
            par.sample_aspect_ratio = codec.sample_aspect_ratio();
            par.video_delay = codec.has_b_frames();
            par.framerate = codec.framerate();
        }
        AVMEDIA_TYPE_AUDIO => {
            par.format = codec.sample_fmt;
            let layout = codec.ch_layout();
            par.ch_layout = ChannelLayout {
                mask: layout.mask,
                nb_channels: layout.nb_channels,
            };
            par.sample_rate = codec.sample_rate();
            par.block_align = codec.block_align();
            par.frame_size = codec.frame_size();
            par.initial_padding = codec.initial_padding;
            par.trailing_padding = codec.trailing_padding;
            par.seek_preroll = codec.seek_preroll;
        }
        AVMEDIA_TYPE_SUBTITLE => {
            par.width = codec.width();
            par.height = codec.height();
        }
        _ => {}
    }

    par.extradata = codec.extradata().to_vec();
    Ok(())
}

// ===========================================================================
// Helpers ported from libavcodec/utils.c / libavutil
// ===========================================================================

/// `get_bit_rate()` (avcodec.c).
fn get_bit_rate(ctx: &AVCodecContext) -> i64 {
    match ctx.codec_type {
        AVMEDIA_TYPE_VIDEO | AVMEDIA_TYPE_DATA | AVMEDIA_TYPE_SUBTITLE | AVMEDIA_TYPE_ATTACHMENT => {
            ctx.bit_rate()
        }
        AVMEDIA_TYPE_AUDIO => {
            let bits_per_sample = i64::from(av_get_bits_per_sample(ctx.codec_id));
            if bits_per_sample != 0 {
                let mut bit_rate = i64::from(ctx.sample_rate()) * i64::from(ctx.ch_layout().nb_channels);
                if bit_rate > i64::MAX / bits_per_sample {
                    bit_rate = 0;
                } else {
                    bit_rate *= bits_per_sample;
                }
                bit_rate
            } else {
                ctx.bit_rate()
            }
        }
        _ => 0,
    }
}

/// `ff_set_dimensions()` (libavcodec/utils.c).
fn ff_set_dimensions(ctx: &mut AVCodecContext, width: i32, height: i32) -> i32 {
    let mut width = width;
    let mut height = height;
    let ret = av_image_check_size2(
        width as u32,
        height as u32,
        ctx.max_pixels(),
        AV_PIX_FMT_NONE,
    );
    if ret < 0 {
        width = 0;
        height = 0;
    }
    ctx.coded_width = width;
    ctx.coded_height = height;
    let lowres = ctx.lowres();
    let w = av_ceil_rshift(width, lowres);
    let h = av_ceil_rshift(height, lowres);
    ctx.set_width_height(w, h);
    ret
}

/// `AV_CEIL_RSHIFT(a, b)` for the non-negative dimensions used here.
fn av_ceil_rshift(a: i32, b: i32) -> i32 {
    if b <= 0 {
        return a;
    }
    if b >= 31 {
        return 0;
    }
    ((a as u32).wrapping_add((1u32 << b) - 1) >> b) as i32
}

/// `av_image_check_size2()` (libavutil/imgutils.c); the log context is not
/// modeled.
#[must_use]
pub fn av_image_check_size2(w: u32, h: u32, max_pixels: i64, pix_fmt: i32) -> i32 {
    let mut stride = match rustmpeg_util::av_image_get_linesize(pix_fmt, w as i32, 0) {
        Ok(v) => i64::from(v),
        Err(_) => -1,
    };
    if stride <= 0 {
        stride = 8 * i64::from(w);
    }
    stride += 128 * 8;

    if w == 0
        || h == 0
        || w > i32::MAX as u32
        || h > i32::MAX as u32
        || stride >= i64::from(i32::MAX)
        || stride.saturating_mul(i64::from(h) + 128) >= i64::from(i32::MAX)
    {
        return averror(22);
    }

    if max_pixels < i64::MAX && i64::from(w) * i64::from(h) > max_pixels {
        return averror(22);
    }

    0
}

/// `av_image_check_sar()` (libavutil/imgutils.c).
#[must_use]
pub fn av_image_check_sar(w: u32, h: u32, sar: AVRational) -> i32 {
    if sar.den <= 0 || sar.num < 0 {
        return averror(22);
    }
    if sar.num == 0 || sar.num == sar.den {
        return 0;
    }
    let scaled_dim = if sar.num < sar.den {
        rustmpeg_util::av_rescale_rnd(
            i64::from(w),
            i64::from(sar.num),
            i64::from(sar.den),
            rustmpeg_util::AvRounding::Zero,
        )
    } else {
        rustmpeg_util::av_rescale_rnd(
            i64::from(h),
            i64::from(sar.den),
            i64::from(sar.num),
            rustmpeg_util::AvRounding::Zero,
        )
    };
    if scaled_dim > 0 { 0 } else { averror(22) }
}

/// `av_channel_layout_check()` (`libavutil/channel_layout.c`), for the layout
/// model of `rustmpeg-util` (mask view + custom map).
#[must_use]
pub fn av_channel_layout_check(layout: &AVChannelLayout) -> bool {
    if layout.order == AV_CHANNEL_ORDER_CUSTOM {
        if layout.nb_channels <= 0 {
            return false;
        }
        let n = layout.nb_channels as usize;
        return layout.map.len() >= n && layout.map[..n].iter().all(|c| c.id >= 0);
    }
    if layout.order > AV_CHANNEL_ORDER_AMBISONIC {
        return false;
    }
    if layout.nb_channels < 0 {
        return false;
    }
    if layout.nb_channels != 0
        && layout.order == AV_CHANNEL_ORDER_NATIVE
        && layout.mask.count_ones() as i32 != layout.nb_channels
    {
        return false;
    }
    true
}

/// Rebuild an `AVChannelLayout` from the mask view stored in
/// `AVCodecParameters.ch_layout` (`av_channel_layout_from_mask()` result).
fn channel_layout_from_par(layout: &ChannelLayout) -> AVChannelLayout {
    let order = if layout.mask != 0 && layout.mask.count_ones() as i32 == layout.nb_channels {
        AV_CHANNEL_ORDER_NATIVE
    } else {
        AV_CHANNEL_ORDER_UNSPEC
    };
    AVChannelLayout {
        order,
        nb_channels: layout.nb_channels,
        mask: layout.mask,
        map: Vec::new(),
    }
}

/// `av_get_exact_bits_per_sample()` (libavcodec/utils.c), full upstream switch.
#[must_use]
pub fn av_get_exact_bits_per_sample(codec_id: i32) -> i32 {
    #[allow(clippy::wildcard_imports)]
    use crate::codec_id::*;
    match codec_id {
        AV_CODEC_ID_DFPWM => 1,
        AV_CODEC_ID_8SVX_EXP
        | AV_CODEC_ID_8SVX_FIB
        | AV_CODEC_ID_ADPCM_ARGO
        | AV_CODEC_ID_ADPCM_CT
        | AV_CODEC_ID_ADPCM_IMA_ALP
        | AV_CODEC_ID_ADPCM_IMA_AMV
        | AV_CODEC_ID_ADPCM_IMA_APC
        | AV_CODEC_ID_ADPCM_IMA_APM
        | AV_CODEC_ID_ADPCM_IMA_EA_SEAD
        | AV_CODEC_ID_ADPCM_IMA_MAGIX
        | AV_CODEC_ID_ADPCM_IMA_OKI
        | AV_CODEC_ID_ADPCM_IMA_WS
        | AV_CODEC_ID_ADPCM_IMA_SSI
        | AV_CODEC_ID_ADPCM_G722
        | AV_CODEC_ID_ADPCM_YAMAHA
        | AV_CODEC_ID_ADPCM_AICA
        | AV_CODEC_ID_ADPCM_RHETOREX => 4,
        AV_CODEC_ID_DSD_LSBF
        | AV_CODEC_ID_DSD_MSBF
        | AV_CODEC_ID_DSD_LSBF_PLANAR
        | AV_CODEC_ID_DSD_MSBF_PLANAR
        | AV_CODEC_ID_PCM_ALAW
        | AV_CODEC_ID_PCM_MULAW
        | AV_CODEC_ID_PCM_VIDC
        | AV_CODEC_ID_PCM_S8
        | AV_CODEC_ID_PCM_S8_PLANAR
        | AV_CODEC_ID_PCM_SGA
        | AV_CODEC_ID_PCM_U8
        | AV_CODEC_ID_SDX2_DPCM
        | AV_CODEC_ID_CBD2_DPCM
        | AV_CODEC_ID_DERF_DPCM
        | AV_CODEC_ID_WADY_DPCM
        | AV_CODEC_ID_ADPCM_CIRCUS => 8,
        AV_CODEC_ID_PCM_S16BE
        | AV_CODEC_ID_PCM_S16BE_PLANAR
        | AV_CODEC_ID_PCM_S16LE
        | AV_CODEC_ID_PCM_S16LE_PLANAR
        | AV_CODEC_ID_PCM_U16BE
        | AV_CODEC_ID_PCM_U16LE => 16,
        AV_CODEC_ID_PCM_S24DAUD
        | AV_CODEC_ID_PCM_S24BE
        | AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S24LE_PLANAR
        | AV_CODEC_ID_PCM_U24BE
        | AV_CODEC_ID_PCM_U24LE => 24,
        AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_S32LE_PLANAR
        | AV_CODEC_ID_PCM_U32BE
        | AV_CODEC_ID_PCM_U32LE
        | AV_CODEC_ID_PCM_F32BE
        | AV_CODEC_ID_PCM_F32LE
        | AV_CODEC_ID_PCM_F24LE
        | AV_CODEC_ID_PCM_F16LE => 32,
        AV_CODEC_ID_PCM_F64BE
        | AV_CODEC_ID_PCM_F64LE
        | AV_CODEC_ID_PCM_S64BE
        | AV_CODEC_ID_PCM_S64LE => 64,
        _ => 0,
    }
}

/// `av_get_bits_per_sample()` (libavcodec/utils.c).
#[must_use]
pub fn av_get_bits_per_sample(codec_id: i32) -> i32 {
    #[allow(clippy::wildcard_imports)]
    use crate::codec_id::*;
    match codec_id {
        AV_CODEC_ID_DFPWM => 1,
        AV_CODEC_ID_ADPCM_IMA_CITRIX | AV_CODEC_ID_ADPCM_SBPRO_2 | AV_CODEC_ID_G728 => 2,
        AV_CODEC_ID_ADPCM_SBPRO_3 => 3,
        AV_CODEC_ID_ADPCM_SBPRO_4
        | AV_CODEC_ID_ADPCM_IMA_WAV
        | AV_CODEC_ID_ADPCM_IMA_XBOX
        | AV_CODEC_ID_ADPCM_IMA_QT
        | AV_CODEC_ID_ADPCM_SWF
        | AV_CODEC_ID_ADPCM_MS => 4,
        _ => av_get_exact_bits_per_sample(codec_id),
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(clippy::wildcard_imports)]
    use crate::codec_id::*;
    use crate::traits::{IdentityPcmDecoder, IdentityPcmEncoder};
    use rustmpeg_util::{av_opt_get_int, AV_SAMPLE_FMT_S16};

    fn audio_par() -> AVCodecParameters {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.format = AV_SAMPLE_FMT_S16;
        par.sample_rate = 48000;
        par.ch_layout = ChannelLayout::from_mask(0x1);
        par
    }

    fn decoder_registry() -> CodecRegistry {
        let mut registry = CodecRegistry::new();
        registry.register_decoder(AV_CODEC_ID_PCM_S16LE, || {
            Box::new(IdentityPcmDecoder::new(AV_CODEC_ID_PCM_S16LE)) as Box<dyn Decoder + Send>
        });
        registry
    }

    fn encoder_registry() -> CodecRegistry {
        let mut registry = CodecRegistry::new();
        registry.register_encoder(AV_CODEC_ID_PCM_S16LE, || {
            Box::new(IdentityPcmEncoder::new(AV_CODEC_ID_PCM_S16LE)) as Box<dyn Encoder + Send>
        });
        registry
    }

    fn open_decoder() -> AVCodecContext {
        let registry = decoder_registry();
        let handle = avcodec_find_decoder(&registry, AV_CODEC_ID_PCM_S16LE).unwrap();
        let mut ctx = avcodec_alloc_context3(Some(&handle.codec));
        avcodec_parameters_to_context(&mut ctx, &audio_par()).unwrap();
        avcodec_open2(&mut ctx, Some(handle), None).unwrap();
        ctx
    }

    fn open_encoder() -> AVCodecContext {
        let registry = encoder_registry();
        let handle = avcodec_find_encoder(&registry, AV_CODEC_ID_PCM_S16LE).unwrap();
        let mut ctx = avcodec_alloc_context3(Some(&handle.codec));
        let mut par = audio_par();
        par.sample_rate = 44100;
        avcodec_parameters_to_context(&mut ctx, &par).unwrap();
        avcodec_open2(&mut ctx, Some(handle), None).unwrap();
        ctx
    }

    #[test]
    fn alloc_context3_defaults() {
        let ctx = avcodec_alloc_context3(None);
        assert_eq!(ctx.codec_type, AVMEDIA_TYPE_UNKNOWN);
        assert_eq!(ctx.codec_id, AV_CODEC_ID_NONE);
        assert!(!ctx.is_open());
        assert_eq!(ctx.time_base(), AVRational::new(0, 1));
        assert_eq!(ctx.sample_aspect_ratio(), AVRational::new(0, 1));
        assert_eq!(ctx.pix_fmt(), AV_PIX_FMT_NONE);
        assert_eq!(ctx.sample_fmt, AV_SAMPLE_FMT_NONE);
        // mask = 0 in init_context_defaults -> every option default applies.
        // "b" (200000) and "ab" (128000) alias bit_rate; the later table
        // entry wins, so the C default is 128000 for a NULL codec.
        assert_eq!(ctx.bit_rate(), 128_000);
        assert_eq!(ctx.option_int("g"), 12);
        assert_eq!(ctx.option_int("threads"), 1);
        assert_eq!(ctx.option_int("qmin"), 2);
    }

    #[test]
    fn alloc_context3_with_codec_filters_defaults_by_media_type() {
        let codec = AVCodec {
            name: "x",
            long_name: "",
            media_type: AVMEDIA_TYPE_VIDEO,
            id: AV_CODEC_ID_H264,
            capabilities: 0,
            kind: AVCodecKind::Decoder,
        };
        let ctx = avcodec_alloc_context3(Some(&codec));
        assert_eq!(ctx.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(ctx.codec_id, AV_CODEC_ID_H264);
        // VIDEO_PARAM options get defaults; audio-only ones do not.
        assert_eq!(ctx.option_int("qmin"), 2);
        assert_eq!(ctx.option_int("cutoff"), 0); // A|E only: untouched -> 0 anyway
        assert_eq!(ctx.option_int("frame_size"), 0);
        assert_eq!(ctx.time_base(), AVRational::new(0, 1));
    }

    #[test]
    fn open_requires_codec_and_matching_type() {
        let mut ctx = avcodec_alloc_context3(None);
        assert_eq!(avcodec_open2(&mut ctx, None, None), Err(-22));

        let registry = decoder_registry();
        let handle = avcodec_find_decoder(&registry, AV_CODEC_ID_PCM_S16LE).unwrap();
        // descriptor allocated for H.264 video, decoder is PCM audio.
        let h264 = AVCodec {
            name: "h264",
            long_name: "",
            media_type: AVMEDIA_TYPE_VIDEO,
            id: AV_CODEC_ID_H264,
            capabilities: 0,
            kind: AVCodecKind::Decoder,
        };
        let mut ctx = avcodec_alloc_context3(Some(&h264));
        assert_eq!(avcodec_open2(&mut ctx, Some(handle), None), Err(-22));
        assert!(!ctx.is_open());
        // The early type/id mismatch returns before ff_codec_close: the
        // allocated codec descriptor stays, like C avctx->codec.
        assert_eq!(ctx.codec.map(|c| c.id), Some(AV_CODEC_ID_H264));
    }

    #[test]
    fn open_audio_requires_sample_rate_and_layout() {
        let registry = decoder_registry();
        let handle = avcodec_find_decoder(&registry, AV_CODEC_ID_PCM_S16LE).unwrap();
        let mut ctx = avcodec_alloc_context3(Some(&handle.codec));
        // no sample_rate / layout -> EINVAL
        assert_eq!(avcodec_open2(&mut ctx, Some(handle), None), Err(-22));
    }

    #[test]
    fn open_sets_type_id_and_name_lookup() {
        let registry = decoder_registry();
        let by_name = avcodec_find_decoder_by_name(&registry, "pcm_identity_test_double").unwrap();
        assert_eq!(by_name.codec.id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(by_name.codec.media_type, AVMEDIA_TYPE_AUDIO);
        assert!(avcodec_find_decoder_by_name(&registry, "nope").is_none());
        let mut ctx = avcodec_alloc_context3(None);
        avcodec_parameters_to_context(&mut ctx, &audio_par()).unwrap();
        avcodec_open2(&mut ctx, Some(by_name), None).unwrap();
        assert!(ctx.is_open());
        assert_eq!(ctx.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(ctx.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(avcodec_get_name(ctx.codec_id), "pcm_s16le");
    }

    #[test]
    fn decoder_send_receive_eagain_eof_flush() {
        let mut ctx = open_decoder();
        let mut frame = AVFrame::new();

        // nothing sent yet -> EAGAIN
        assert_eq!(avcodec_receive_frame(&mut ctx, &mut frame), Err(AVERROR_EAGAIN));

        let mut pkt = AVPacket::new(&[1u8, 2, 3, 4]);
        pkt.pts = 1024;
        avcodec_send_packet(&mut ctx, Some(&pkt)).unwrap();

        // eager decode on send fills buffer_frame
        avcodec_receive_frame(&mut ctx, &mut frame).unwrap();
        assert_eq!(frame.pts, 1024);
        assert_eq!(frame.nb_samples, 2);
        assert_eq!(frame.ch_layout.nb_channels, 1);
        assert_eq!(frame.sample_rate, 48000);

        // queue drained -> EAGAIN again
        assert_eq!(avcodec_receive_frame(&mut ctx, &mut frame), Err(AVERROR_EAGAIN));

        // zero-size packet with data pointer -> EINVAL
        assert_eq!(avcodec_send_packet(&mut ctx, Some(&AVPacket::new(&[]))), Err(-22));

        // drain
        avcodec_send_packet(&mut ctx, None).unwrap();
        assert_eq!(avcodec_receive_frame(&mut ctx, &mut frame), Err(AVERROR_EOF));
        // sending after drain -> EOF
        assert_eq!(avcodec_send_packet(&mut ctx, Some(&pkt)), Err(AVERROR_EOF));

        // flush resets the state machine
        avcodec_flush_buffers(&mut ctx);
        assert_eq!(avcodec_receive_frame(&mut ctx, &mut frame), Err(AVERROR_EAGAIN));
        avcodec_send_packet(&mut ctx, Some(&pkt)).unwrap();
        avcodec_receive_frame(&mut ctx, &mut frame).unwrap();
    }

    #[test]
    fn decoder_buffered_frame_survives_send() {
        let mut ctx = open_decoder();
        let mut frame = AVFrame::new();
        let pkt = AVPacket::new(&[1u8, 2]);
        avcodec_send_packet(&mut ctx, Some(&pkt)).unwrap();
        // buffer_frame occupied: a second send is accepted (C only checks buffer_pkt)
        let pkt2 = AVPacket::new(&[3u8, 4]);
        avcodec_send_packet(&mut ctx, Some(&pkt2)).unwrap();
        avcodec_receive_frame(&mut ctx, &mut frame).unwrap();
        assert_eq!(frame.plane(0), &[1u8, 2]);
        avcodec_receive_frame(&mut ctx, &mut frame).unwrap();
        assert_eq!(frame.plane(0), &[3u8, 4]);
    }

    #[test]
    fn encoder_send_receive_eagain_eof() {
        let mut ctx = open_encoder();
        let mut pkt = AVPacket::new(&[]);

        assert_eq!(avcodec_receive_packet(&mut ctx, &mut pkt), Err(AVERROR_EAGAIN));

        let mut frame = AVFrame::new();
        frame.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(b"abcd"));
        frame.pts = 7;
        avcodec_send_frame(&mut ctx, Some(&frame)).unwrap();
        avcodec_receive_packet(&mut ctx, &mut pkt).unwrap();
        assert_eq!(pkt.data(), b"abcd");
        assert_eq!(pkt.pts, 7);

        assert_eq!(avcodec_receive_packet(&mut ctx, &mut pkt), Err(AVERROR_EAGAIN));

        avcodec_send_frame(&mut ctx, None).unwrap();
        assert_eq!(avcodec_receive_packet(&mut ctx, &mut pkt), Err(AVERROR_EOF));
        assert_eq!(avcodec_send_frame(&mut ctx, None), Err(AVERROR_EOF));

        avcodec_flush_buffers(&mut ctx);
        // No AV_CODEC_CAP_ENCODER_FLUSH: flush is a no-op, the EOF state stays.
        assert_eq!(avcodec_receive_packet(&mut ctx, &mut pkt), Err(AVERROR_EOF));

        // With the capability declared, flush resets the state machine.
        ctx.codec.as_mut().unwrap().capabilities |= AV_CODEC_CAP_ENCODER_FLUSH as i32;
        avcodec_flush_buffers(&mut ctx);
        assert_eq!(avcodec_receive_packet(&mut ctx, &mut pkt), Err(AVERROR_EAGAIN));
    }

    #[test]
    fn encoder_flush_is_noop_without_cap() {
        let mut ctx = open_encoder();
        let mut pkt = AVPacket::new(&[]);
        let frame = AVFrame::new();
        avcodec_send_frame(&mut ctx, Some(&frame)).unwrap();
        avcodec_receive_packet(&mut ctx, &mut pkt).unwrap();
        avcodec_flush_buffers(&mut ctx); // no AV_CODEC_CAP_ENCODER_FLUSH -> no-op
        assert_eq!(avcodec_receive_packet(&mut ctx, &mut pkt), Err(AVERROR_EAGAIN));
    }

    #[test]
    fn receive_frame_requires_open_context() {
        let mut ctx = avcodec_alloc_context3(None);
        let mut frame = AVFrame::new();
        assert_eq!(avcodec_receive_frame(&mut ctx, &mut frame), Err(-22));
        let mut pkt = AVPacket::new(&[]);
        assert_eq!(avcodec_receive_packet(&mut ctx, &mut pkt), Err(-22));
        assert_eq!(avcodec_send_packet(&mut ctx, None), Err(-22));
        assert_eq!(avcodec_send_frame(&mut ctx, None), Err(-22));
    }

    #[test]
    fn parameters_roundtrip() {
        let mut par = audio_par();
        par.bit_rate = 128_000;
        par.profile = 1;
        par.level = 2;
        par.extradata = vec![0xAA, 0xBB];
        par.block_align = 2;
        par.frame_size = 1024;
        par.initial_padding = 3;
        par.trailing_padding = 4;
        par.seek_preroll = 5;

        let mut ctx = avcodec_alloc_context3(None);
        avcodec_parameters_to_context(&mut ctx, &par).unwrap();
        assert_eq!(ctx.extradata(), &[0xAA, 0xBB]);
        assert_eq!(ctx.extradata_size, 2);
        assert_eq!(ctx.extradata.len(), 2 + AV_INPUT_BUFFER_PADDING_SIZE);

        let mut back = AVCodecParameters::default();
        avcodec_parameters_from_context(&mut back, &ctx).unwrap();
        assert_eq!(back.codec_type, par.codec_type);
        assert_eq!(back.codec_id, par.codec_id);
        assert_eq!(back.bit_rate, 128_000);
        assert_eq!(back.profile, 1);
        assert_eq!(back.level, 2);
        assert_eq!(back.sample_rate, 48000);
        assert_eq!(back.ch_layout, par.ch_layout);
        assert_eq!(back.format, AV_SAMPLE_FMT_S16);
        assert_eq!(back.block_align, 2);
        assert_eq!(back.frame_size, 1024);
        assert_eq!(back.initial_padding, 3);
        assert_eq!(back.trailing_padding, 4);
        assert_eq!(back.seek_preroll, 5);
        assert_eq!(back.extradata, vec![0xAA, 0xBB]);
    }

    #[test]
    fn parameters_video_roundtrip() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
        par.format = rustmpeg_util::AV_PIX_FMT_YUV420P;
        par.width = 320;
        par.height = 240;
        par.sample_aspect_ratio = AVRational::new(4, 3);
        par.framerate = AVRational::new(25, 1);
        par.video_delay = 2;
        par.color_space = AVCOL_SPC_BT709 as i32;

        let mut ctx = avcodec_alloc_context3(None);
        avcodec_parameters_to_context(&mut ctx, &par).unwrap();
        assert_eq!(ctx.width(), 320);
        assert_eq!(ctx.height(), 240);
        assert_eq!(ctx.pix_fmt(), rustmpeg_util::AV_PIX_FMT_YUV420P);
        assert_eq!(ctx.sample_aspect_ratio(), AVRational::new(4, 3));
        assert_eq!(ctx.has_b_frames(), 2);

        let mut back = AVCodecParameters::default();
        avcodec_parameters_from_context(&mut back, &ctx).unwrap();
        assert_eq!(back.width, 320);
        assert_eq!(back.height, 240);
        assert_eq!(back.format, rustmpeg_util::AV_PIX_FMT_YUV420P);
        assert_eq!(back.sample_aspect_ratio, AVRational::new(4, 3));
        assert_eq!(back.framerate, AVRational::new(25, 1));
        assert_eq!(back.video_delay, 2);
        assert_eq!(back.color_space, AVCOL_SPC_BT709 as i32);
    }

    #[test]
    fn option_dict_applied_at_open() {
        let registry = decoder_registry();
        let handle = avcodec_find_decoder(&registry, AV_CODEC_ID_PCM_S16LE).unwrap();
        let mut ctx = avcodec_alloc_context3(Some(&handle.codec));
        avcodec_parameters_to_context(&mut ctx, &audio_par()).unwrap();
        let mut dict = Some(AVDictionary::default());
        rustmpeg_util::opt::av_dict_set(&mut dict, Some("flags"), Some("gray"), 0);
        rustmpeg_util::opt::av_dict_set(&mut dict, Some("qmin"), Some("7"), 0);
        avcodec_open2(&mut ctx, Some(handle), dict.as_ref()).unwrap();
        assert_eq!(ctx.flags() & AV_CODEC_FLAG_GRAY, AV_CODEC_FLAG_GRAY);
        assert_eq!(ctx.option_int("qmin"), 7);
    }

    #[test]
    fn exact_bits_per_sample_table() {
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_S16LE), 16);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_S24LE), 24);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_F32LE), 32);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_F64LE), 64);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_ALAW), 8);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_ADPCM_MS), 4);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_DFPWM), 1);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_MP3), 0);
    }

    #[test]
    fn image_checks() {
        assert_eq!(av_image_check_size2(320, 240, i64::MAX, AV_PIX_FMT_NONE), 0);
        assert!(av_image_check_size2(0, 240, i64::MAX, AV_PIX_FMT_NONE) < 0);
        assert!(av_image_check_size2(320, 240, 100, AV_PIX_FMT_NONE) < 0);
        assert_eq!(av_image_check_sar(320, 240, AVRational::new(1, 1)), 0);
        assert_eq!(av_image_check_sar(320, 240, AVRational::new(0, 1)), 0);
        assert!(av_image_check_sar(320, 240, AVRational::new(-1, 1)) < 0);
        assert!(av_image_check_sar(320, 240, AVRational::new(1, 0)) < 0);
    }

    #[test]
    fn close_resets_context() {
        let mut ctx = open_decoder();
        assert!(avcodec_is_open(&ctx));
        avcodec_close(&mut ctx);
        assert!(!avcodec_is_open(&ctx));
        assert!(ctx.codec.is_none());
        let mut frame = AVFrame::new();
        assert_eq!(avcodec_receive_frame(&mut ctx, &mut frame), Err(-22));
    }

    #[test]
    fn free_context_takes_and_closes() {
        let mut ctx = Some(open_decoder());
        avcodec_free_context(&mut ctx);
        assert!(ctx.is_none());
    }

    #[test]
    fn find_encoder_by_name() {
        let registry = encoder_registry();
        let handle = avcodec_find_encoder_by_name(&registry, "pcm_identity_test_double").unwrap();
        assert_eq!(handle.codec.kind, AVCodecKind::Encoder);
        assert_eq!(handle.codec.id, AV_CODEC_ID_PCM_S16LE);
        assert!(avcodec_find_encoder_by_name(&registry, "nope").is_none());
        // decoder and encoder registries are separate
        assert!(avcodec_find_decoder_by_name(&registry, "pcm_identity_test_double").is_none());
        assert!(avcodec_find_encoder(&registry, AV_CODEC_ID_H264).is_none());
    }

    #[test]
    fn codec_whitelist_checked_at_open() {
        let registry = decoder_registry();
        let handle = avcodec_find_decoder(&registry, AV_CODEC_ID_PCM_S16LE).unwrap();
        let mut ctx = avcodec_alloc_context3(Some(&handle.codec));
        avcodec_parameters_to_context(&mut ctx, &audio_par()).unwrap();
        let mut dict = Some(AVDictionary::default());
        rustmpeg_util::opt::av_dict_set(&mut dict, Some("codec_whitelist"), Some("h264,hevc"), 0);
        assert_eq!(avcodec_open2(&mut ctx, Some(handle), dict.as_ref()), Err(-22));
        assert!(!ctx.is_open());
        // C returns without closing on a whitelist mismatch: codec stays set.
        assert!(ctx.codec.is_some());

        let handle =
            avcodec_find_decoder_by_name(&registry, "pcm_identity_test_double").unwrap();
        let mut dict = Some(AVDictionary::default());
        rustmpeg_util::opt::av_dict_set(
            &mut dict,
            Some("codec_whitelist"),
            Some("pcm_identity_test_double"),
            0,
        );
        avcodec_open2(&mut ctx, Some(handle), dict.as_ref()).unwrap();
        assert!(ctx.is_open());
    }

    #[test]
    fn option_helpers_roundtrip() {
        let mut ctx = avcodec_alloc_context3(None);
        assert_eq!(av_opt_get_int(&ctx.opts, "g", 0), Ok(12));
        ctx.set_option_int("g", 250);
        assert_eq!(ctx.option_int("g"), 250);
        ctx.set_ch_layout(&AVChannelLayout::default());
        assert_eq!(ctx.ch_layout().nb_channels, 0);
        assert_eq!(ctx.option_value("g").as_deref(), Some("250"));
        ctx.set_option("g", Some("100")).unwrap();
        assert_eq!(ctx.option_int("g"), 100);
        assert!(ctx.set_option("g", Some("notanumber")).is_err());
    }
}


