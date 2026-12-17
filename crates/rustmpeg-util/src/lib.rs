//! `rustmpeg-util` — libavutil core: error codes, rationals, rescaling,
//! CRC, CPU flags, unaligned IO, and the `AVFrame`/`AVPacket` ownership
//! model. Every function is a bit-exact port of its upstream C counterpart;
//! see module docs for the exact source file each one tracks.

#![forbid(unsafe_code)]

pub mod char;
pub mod cpu;
pub mod crc;
pub mod error;
pub mod eval;
pub mod frame;
pub mod imgutils;
pub mod pixdesc_data;
pub mod pixscore;
pub mod intreadwrite;
pub mod mathematics;
pub mod pixfmt;
pub mod rational;
pub mod samplefmt;

// Convenience re-exports (flat, C-header-style access).
pub use char::{
    av_clip, av_clip64, av_clip_int8, av_clip_int16, av_clip_uint8, av_clip_uint16, av_log2,
    av_log2_u64, av_sat_add64, av_sat_sub64, ceil_log2, ff_abs, ff_abs64u, ff_ctz, ff_ctzll,
    ff_max, ff_max_i32, ff_min, ff_min_i32,
};
pub use cpu::{
    av_cpu_count, av_cpu_force_count, av_cpu_max_align, av_force_cpu_flags, av_get_cpu_flags,
    av_get_cpu_flags_mask, av_parse_cpu_caps, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX,
    AV_CPU_FLAG_AVX2, AV_CPU_FLAG_AVX512, AV_CPU_FLAG_FMA3, AV_CPU_FLAG_MMX, AV_CPU_FLAG_NEON,
    AV_CPU_FLAG_SSE, AV_CPU_FLAG_SSE2, AV_CPU_FLAG_SSSE3,
};
pub use crc::{av_crc, av_crc_get_table, av_crc_init, av_crc_with, AvCrc, AvCrcId};
pub use error::{
    averror, avunerror, av_err2str, fferrtag, mktag, AvError, AvResult, AVERROR_BUG, AVERROR_EOF,
    AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AV_NOPTS_VALUE, AV_ERROR_MAX_STRING_SIZE,
    VERSION_FOR_PROBE,
};
pub use eval::{
    av_expr_count_func, av_expr_count_vars, av_expr_eval, av_expr_free, av_expr_parse,
    av_expr_parse_and_eval, av_strtod, AVExpr, ExprFunc1, ExprFunc2,
};
pub use frame::{plane_stride, pkt_flag, AVBuffer, AVFrame, AVPacket};
pub use mathematics::{
    av_add_stable, av_bessel_i0, av_compare_mod, av_compare_ts, av_gcd, av_rescale,
    av_rescale_delta, av_rescale_q, av_rescale_q_rnd, av_rescale_rnd, av_rescale_rnd_raw,
    AvRounding,
};
pub use rational::{
    av_add_q, av_cmp_q, av_d2q, av_div_q, av_find_nearest_q_idx, av_gcd_q, av_mul_q, av_nearer_q,
    av_q2intfloat, av_reduce, av_sub_q, AVRational,
};

pub use pixfmt::{
    av_pix_fmt_flags, av_pix_fmt_from_name, av_pix_fmt_is_planar, av_pix_fmt_name,
    AV_PIX_FMT_FLAG_ALPHA, AV_PIX_FMT_FLAG_BE, AV_PIX_FMT_FLAG_BITSTREAM, AV_PIX_FMT_FLAG_FLOAT,
    AV_PIX_FMT_FLAG_HWACCEL, AV_PIX_FMT_FLAG_PALETTE, AV_PIX_FMT_FLAG_PLANAR, AV_PIX_FMT_FLAG_RGB,
    AV_PIX_FMT_BGR24, AV_PIX_FMT_GRAY8, AV_PIX_FMT_NB as AV_PIX_FMT_COUNT, AV_PIX_FMT_NONE,
    AV_PIX_FMT_NV12, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P,
    AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P10LE,
    AV_PIX_FMT_GBRP, AV_PIX_FMT_GBRP10, AV_PIX_FMT_GBRP10LE, AV_PIX_FMT_GBRAP, AV_PIX_FMT_GBRAP10LE,
    AV_PIX_FMT_GRAY16LE, AV_PIX_FMT_GBRP16LE, AV_PIX_FMT_GBRAP16LE, AV_PIX_FMT_RGB555, AV_PIX_FMT_YUVJ444P,
    AV_PIX_FMT_RGB565, AV_PIX_FMT_BGR555LE, AV_PIX_FMT_RGB48LE, AV_PIX_FMT_RGB555LE,
    AV_PIX_FMT_YUV440P, AV_PIX_FMT_YUVA420P, AV_PIX_FMT_YUVA422P, AV_PIX_FMT_YUVA444P,
};
pub use samplefmt::{
    av_get_alt_sample_fmt, av_get_bytes_per_sample, av_get_packed_sample_fmt,
    av_get_planar_sample_fmt, av_get_sample_fmt, av_get_sample_fmt_name,
    av_get_sample_fmt_string, av_sample_fmt_is_planar, av_samples_get_buffer_size,
    AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_DSD, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP,
    AV_SAMPLE_FMT_NB, AV_SAMPLE_FMT_NONE, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32,
    AV_SAMPLE_FMT_S32P, AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_S64P, AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_U8P,
};

pub use imgutils::{
    av_image_fill_linesizes, av_image_fill_plane_sizes, av_image_get_buffer_size,
    av_image_get_linesize, av_image_get_linesize2, av_pix_fmt_count_planes,
};
pub use pixdesc_data::{av_pix_fmt_desc_get, PixDesc};

pub use pixscore::{av_find_best_pix_fmt_of_2, av_get_pix_fmt_loss, av_get_padded_bits_per_pixel, find_best_sample_fmt_of_2, get_pix_fmt_score, get_sample_fmt_score};

pub mod hashes;
pub use hashes::{
    av_adler32_update, av_base64_decode, av_base64_decode_size, av_base64_decode_to_vec,
    av_base64_encode, av_base64_encode_to_vec, av_base64_size, av_md5_alloc, av_md5_digest,
    av_md5_final, av_md5_init, av_md5_sum, av_md5_update, av_sha1_digest, av_sha256_digest,
    av_sha_alloc, av_sha_final, av_sha_init, av_sha_update, AvAdler, AvMd5, AvSha, AV_MD5_SIZE,
    AV_SHA_SIZE, AVMD5, AVSHA,
};
