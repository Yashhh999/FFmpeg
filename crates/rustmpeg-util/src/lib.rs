//! `rustmpeg-util` — libavutil core: error codes, rationals, rescaling,
//! CRC, CPU flags, unaligned IO, the `AVFrame`/`AVPacket` ownership model and
//! the `AVOption`/`AVClass` option system. Every function is a bit-exact port
//! of its upstream C counterpart; see module docs for the exact source file
//! each one tracks.

#![forbid(unsafe_code)]

pub mod bprint;
pub mod char;
pub mod cpu;
pub mod crc;
pub mod error;
pub mod eval;
pub mod frame;
pub mod imgutils;
pub mod log;
pub mod pixdesc_data;
pub mod pixscore;
pub mod intreadwrite;
pub mod mathematics;
pub mod opt;
pub mod pixfmt;
pub mod rational;
pub mod samplefmt;

pub mod avstring;
pub mod display;
pub mod downmix_info;
pub mod film_grain_params;
pub mod mastering_display_metadata;
pub mod mem;
pub mod parseutils;
pub mod spherical;
pub mod timecode;
pub mod tree;
pub mod uuid;
pub mod ambient_viewing_environment;
pub mod hdr_dynamic_metadata;
pub mod hdr_dynamic_vivid_metadata;

pub mod audio_fifo;
pub mod avsscanf;
pub mod container_fifo;
pub mod csp;
pub mod detection_bbox;
pub mod dovi_meta;
pub mod encryption_info;
pub mod executor;
pub mod float2half;
pub mod framepool;
pub mod gain_map;

pub use ambient_viewing_environment::{
    av_ambient_viewing_environment_alloc, av_ambient_viewing_environment_create_side_data,
    AVAmbientViewingEnvironment,
};
pub use hdr_dynamic_metadata::{
    av_dynamic_hdr_plus_alloc, av_dynamic_hdr_plus_create_side_data, av_dynamic_hdr_plus_from_t35,
    av_dynamic_hdr_plus_to_t35, av_dynamic_hdr_smpte2094_app5_alloc,
    av_dynamic_hdr_smpte2094_app5_create_side_data, av_dynamic_hdr_smpte2094_app5_from_t35,
    av_dynamic_hdr_smpte2094_app5_to_t35, AVHDRPlusColorTransformParams, AVHDRPlusPercentile,
    AVDynamicHDRPlus, AVDynamicHDRSmpte2094App5, AV_HDR_PLUS_MAX_PAYLOAD_SIZE,
};
pub use hdr_dynamic_vivid_metadata::{
    av_dynamic_hdr_vivid_alloc, av_dynamic_hdr_vivid_create_side_data, AVDynamicHDRVivid,
    AVHDRVivid3SplineParams, AVHDRVividColorToneMappingParams, AVHDRVividColorTransformParams,
};

pub use display::{av_display_matrix_flip, av_display_rotation_get, av_display_rotation_set};
pub use downmix_info::{
    av_downmix_info_update_side_data, av_downmix_matrix_alloc, AVDownmixCoeff, AVDownmixInfo,
    AVDownmixMatrix,
};
pub use film_grain_params::{
    av_film_grain_params_alloc, av_film_grain_params_create_side_data, av_film_grain_params_select,
    AVFilmGrainAOMParams, AVFilmGrainCodecParams, AVFilmGrainH274Params, AVFilmGrainParams,
};
pub use mastering_display_metadata::{
    av_content_light_metadata_alloc, av_content_light_metadata_create_side_data,
    av_mastering_display_metadata_alloc, av_mastering_display_metadata_alloc_size,
    av_mastering_display_metadata_create_side_data, AVContentLightMetadata,
    AVMasteringDisplayMetadata,
};
pub use spherical::{
    av_spherical_alloc, av_spherical_from_name, av_spherical_projection_name,
    av_spherical_tile_bounds, AVSphericalMapping,
};
pub use tree::{AVTree, AVTreeFind, AVTreeNode, AV_TREE_NULL};
pub use uuid::{
    av_uuid_copy, av_uuid_equal, av_uuid_nil, av_uuid_parse, av_uuid_parse_range, av_uuid_unparse,
    av_uuid_urn_parse, AVUUID, AV_UUID_LEN,
};

// Convenience re-exports (flat, C-header-style access).
pub use char::{
    av_clip, av_clip64, av_clip_int8, av_clip_int16, av_clip_uint8, av_clip_uint16, av_log2,
    av_log2_u64, av_parity, av_sat_add64, av_sat_sub64, ceil_log2, ff_abs, ff_abs64u, ff_clz,
    ff_ctz, ff_ctzll, ff_log2_16bit_c, ff_log2_c, ff_max, ff_max_i32, ff_min, ff_min_i32,
    FF_LOG2_TAB,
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
pub use bprint::{
    strftime, AVBPrint, AV_BPRINT_AUTOMATIC_SIZE, AV_BPRINT_SIZE_AUTOMATIC,
    AV_BPRINT_SIZE_COUNT_ONLY, AV_BPRINT_SIZE_UNLIMITED,
};
pub use frame::{
    av_channel_description, av_channel_description_bprint, av_channel_from_string,
    av_channel_layout_ambisonic_order, av_channel_name, av_channel_name_bprint, av_frame_alloc,
    av_frame_apply_cropping, av_frame_clone, av_frame_copy, av_frame_copy_props, av_frame_free,
    av_frame_get_buffer, av_frame_get_plane_buffer, av_frame_get_side_data, av_frame_is_writable,
    av_frame_make_writable, av_frame_move_ref, av_frame_new_side_data,
    av_frame_new_side_data_from_buf, av_frame_ref, av_frame_remove_side_data, av_frame_replace,
    av_frame_unref, frame_crop, frame_flag, frame_side_data, plane_stride, pkt_flag, AVBuffer,
    AVChannelCustom, AVChannelLayout, AVFrame, AVFrameSideData, AVPacket, AV_CHANNEL_LAYOUT_RETYPE_FLAG_CANONICAL,
    AV_CHANNEL_LAYOUT_RETYPE_FLAG_LOSSLESS, AV_CHAN_AMBISONIC_BASE, AV_CHAN_AMBISONIC_END,
    AV_CHAN_NONE, AV_CHAN_UNKNOWN, AV_CHAN_UNUSED, AV_CHANNEL_ORDER_AMBISONIC,
    AV_CHANNEL_ORDER_CUSTOM, AV_CHANNEL_ORDER_NATIVE, AV_CHANNEL_ORDER_UNSPEC,
    AV_NUM_DATA_POINTERS,
};
pub use log::{
    av_default_get_category, av_default_item_name, av_log, av_log_c, av_log_default_callback,
    av_log_format_line, av_log_format_line2, av_log_get_flags, av_log_get_level, av_log_once,
    av_log_set_callback, av_log_set_flags, av_log_set_level, av_vlog, format_line, get_category,
    get_level_str, item_name, sanitize, AVLogCallback, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_FATAL,
    AV_LOG_INFO, AV_LOG_MAX_OFFSET, AV_LOG_PANIC, AV_LOG_PRINT_DATETIME, AV_LOG_PRINT_LEVEL,
    AV_LOG_PRINT_TIME, AV_LOG_QUIET, AV_LOG_SKIP_REPEATED, AV_LOG_TRACE, AV_LOG_VERBOSE,
    AV_LOG_WARNING,
};
pub use opt::{
    av_dict_copy, av_dict_count, av_dict_free, av_dict_get, av_dict_get_string, av_dict_iterate,
    av_dict_parse_string, av_dict_set, av_dict_set_int, av_opt_child_class_iterate,
    av_opt_child_next, av_opt_copy, av_opt_eval_double, av_opt_eval_flags, av_opt_eval_float,
    av_opt_eval_int, av_opt_eval_int64, av_opt_eval_q, av_opt_eval_uint, av_opt_find, av_opt_find2,
    av_opt_flag_is_set, av_opt_free, av_opt_get, av_opt_get_array, av_opt_get_array_size,
    av_opt_get_chlayout, av_opt_get_dict_val, av_opt_get_double, av_opt_get_image_size,
    av_opt_get_int, av_opt_get_key_value, av_opt_get_pixel_fmt, av_opt_get_q, av_opt_get_sample_fmt,
    av_opt_get_video_rate, av_opt_is_set_to_default, av_opt_is_set_to_default_by_name,
    av_opt_next, av_opt_query_ranges, av_opt_query_ranges_default, av_opt_serialize, av_opt_set,
    av_opt_set_array, av_opt_set_bin, av_opt_set_chlayout, av_opt_set_defaults,
    av_opt_set_defaults2, av_opt_set_dict, av_opt_set_dict2, av_opt_set_dict_val,
    av_opt_set_double, av_opt_set_from_string, av_opt_set_image_size, av_opt_set_int,
    av_opt_set_pixel_fmt, av_opt_set_q, av_opt_set_sample_fmt, av_opt_set_video_rate, av_opt_show2,
    av_set_options_string, ArrayIn, ArrayOut, AVClass, AVOption, AVOptionArrayDef,
    AVOptionRange, AVOptionRanges, AVOptionType, AVDictionary, AVDictionaryEntry, OptDefaultValue,
    OptElem, OptObject,
};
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
    av_md5_final, av_md5_init, av_md5_sum, av_md5_update, av_murmur3_alloc, av_murmur3_final,
    av_murmur3_init, av_murmur3_init_seeded, av_murmur3_update, av_ripemd_alloc, av_ripemd_final,
    av_ripemd_init, av_ripemd_update, av_sha1_digest, av_sha256_digest, av_sha512_alloc,
    av_sha512_final, av_sha512_init, av_sha512_update, av_sha_alloc, av_sha_final, av_sha_init,
    av_sha_update, AvAdler, AvMd5, AvMurMur3, AvRipemd, AvSha, AvSha512, AV_MD5_SIZE,
    AV_RIPEMD_SIZE, AV_SHA512_SIZE, AV_SHA_SIZE, AVMurMur3, AVMD5, AVRIPEMD, AVSHA, AVSHA512,
};

pub mod hash;
pub use hash::{
    av_hash_alloc, av_hash_final, av_hash_final_b64, av_hash_final_bin, av_hash_final_hex,
    av_hash_freep, av_hash_get_name, av_hash_get_size, av_hash_init, av_hash_names,
    av_hash_update, AvHashContext, AvHashType, AV_HASH_MAX_SIZE, AV_NUM_HASHES,
};

pub mod buffer;
pub use buffer::{
    av_buffer_alloc, av_buffer_allocz, av_buffer_create, av_buffer_default_free,
    av_buffer_get_opaque, av_buffer_get_ref_count, av_buffer_is_writable, av_buffer_make_writable,
    av_buffer_pool_buffer_get_opaque, av_buffer_pool_get, av_buffer_pool_init,
    av_buffer_pool_init2, av_buffer_pool_uninit, av_buffer_realloc, av_buffer_ref,
    av_buffer_replace, av_buffer_unref, AVBufferFree, AVBufferOpaque, AVBufferPool,
    AVBufferPoolAlloc, AVBufferPoolAlloc2, AVBufferPoolFree, AVBufferRef, AV_BUFFER_FLAG_READONLY,
};

pub mod aes;
pub use aes::{av_aes_alloc, av_aes_crypt, av_aes_crypt_inplace, av_aes_init, AesBlock, AVAES, AV_AES_SIZE};

pub mod aes_ctr;
pub use aes_ctr::{
    av_aes_ctr_alloc, av_aes_ctr_crypt, av_aes_ctr_crypt_inplace, av_aes_ctr_get_iv,
    av_aes_ctr_increment_iv, av_aes_ctr_init, av_aes_ctr_set_full_iv, av_aes_ctr_set_iv,
    av_aes_ctr_set_random_iv, AVAESCTR, AES_CTR_IV_SIZE, AES_CTR_KEY_SIZE,
};

pub mod cast5;
pub use cast5::{
    av_cast5_alloc, av_cast5_crypt, av_cast5_crypt2, av_cast5_crypt2_inplace,
    av_cast5_crypt_inplace, av_cast5_init, AVCAST5, AV_CAST5_SIZE,
};

pub mod rc4;
pub use rc4::{av_rc4_alloc, av_rc4_crypt, av_rc4_crypt_inplace, av_rc4_init, AVRC4};

pub mod float_dsp;
pub use float_dsp::{
    avpriv_float_dsp_alloc, butterflies_float, ff_scalarproduct_double_c,
    ff_scalarproduct_float_c, vector_dmac_scalar, vector_dmul, vector_dmul_scalar,
    vector_fmac_scalar, vector_fmul, vector_fmul_add, vector_fmul_reverse,
    vector_fmul_scalar, vector_fmul_window, AVFloatDSPContext,
};

pub mod blowfish;
pub use blowfish::{
    av_blowfish_alloc, av_blowfish_crypt, av_blowfish_crypt_ecb, av_blowfish_crypt_inplace,
    av_blowfish_init, AVBlowfish, AV_BF_ROUNDS,
};

pub mod camellia;
pub use camellia::{
    av_camellia_alloc, av_camellia_crypt, av_camellia_crypt_inplace, av_camellia_init, AVCAMELLIA,
    AV_CAMELLIA_SIZE,
};

pub mod des;
pub use des::{
    av_des_alloc, av_des_crypt, av_des_crypt_inplace, av_des_init, av_des_mac, AVDES,
};

pub mod lfg;
pub use lfg::{av_bmg_get, av_lfg_get, av_lfg_init, av_lfg_init_from_data, av_mlfg_get, AVLFG};

pub mod tea;
pub use tea::{av_tea_alloc, av_tea_crypt, av_tea_crypt_inplace, av_tea_init, AVTEA, TEA_DELTA};

pub mod xtea;
pub use xtea::{
    av_xtea_alloc, av_xtea_crypt, av_xtea_crypt_inplace, av_xtea_init, av_xtea_le_crypt,
    av_xtea_le_crypt_inplace, av_xtea_le_init, AVXTEA, XTEA_DELTA,
};

pub mod twofish;
pub use twofish::{
    av_twofish_alloc, av_twofish_crypt, av_twofish_crypt_inplace, av_twofish_init, AVTWOFISH,
};

pub use avstring::{
    av_append_path_component, av_asprintf, av_basename, av_dirname, av_escape,
    av_get_token, av_match_list, av_match_name, av_strcasecmp, av_stristart, av_stristr,
    av_strlcat, av_strlcatf, av_strlcpy, av_strncasecmp, av_strnstr, av_strstart, av_strireplace,
    av_strtok, av_utf8_decode, AVEscapeMode, AV_ESCAPE_FLAG_STRICT, AV_ESCAPE_FLAG_WHITESPACE,
    AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES, AV_ESCAPE_FLAG_XML_SINGLE_QUOTES,
    AV_UTF8_FLAG_ACCEPT_ALL, AV_UTF8_FLAG_ACCEPT_INVALID_BIG_CODES,
    AV_UTF8_FLAG_ACCEPT_NON_CHARACTERS, AV_UTF8_FLAG_ACCEPT_SURROGATES,
    AV_UTF8_FLAG_EXCLUDE_XML_INVALID_CONTROL_CODES,
};
pub use mem::{
    av_calloc, av_dynarray2_add, av_dynarray_add, av_dynarray_add_nofree, av_fast_malloc,
    av_fast_mallocz, av_fast_realloc, av_free, av_freep, av_malloc, av_malloc_array, av_mallocz,
    av_max_alloc, av_max_alloc_get, av_memcpy_backptr, av_memdup, av_realloc, av_realloc_array,
    av_realloc_f, av_reallocp, av_reallocp_array, av_size_mult, av_strdup, av_strndup,
};
pub use parseutils::{
    av_find_info_tag, av_get_known_color_name, av_parse_color, av_parse_ratio,
    av_parse_time, av_parse_video_rate, av_parse_video_size, av_small_strptime, av_timegm, Tm,
};
pub use timecode::{
    av_timecode_adjust_ntsc_framenum2, av_timecode_check_frame_rate, av_timecode_get_smpte,
    av_timecode_get_smpte_from_framenum, av_timecode_init, av_timecode_init_from_components,
    av_timecode_init_from_string, av_timecode_make_mpeg_tc_string, av_timecode_make_smpte_tc_string,
    av_timecode_make_smpte_tc_string2, av_timecode_make_string, ff_timecode_set_smpte,
    AVTimecode, AV_TIMECODE_FLAG_24HOURSMAX, AV_TIMECODE_FLAG_ALLOWNEGATIVE,
    AV_TIMECODE_FLAG_DROPFRAME, AV_TIMECODE_STR_SIZE,
};

pub use audio_fifo::{
    av_audio_fifo_alloc, av_audio_fifo_drain, av_audio_fifo_free, av_audio_fifo_peek,
    av_audio_fifo_peek_at, av_audio_fifo_read, av_audio_fifo_realloc, av_audio_fifo_reset,
    av_audio_fifo_size, av_audio_fifo_space, av_audio_fifo_write, AVAudioFifo,
};
pub use avsscanf::{av_sscanf, IntoSscanfDst, SscanfDst};
pub use container_fifo::{
    av_container_fifo_alloc_avframe, av_container_fifo_free, AVContainerFifo,
    AV_CONTAINER_FIFO_FLAG_REF, AV_CONTAINER_FIFO_FLAG_USER,
};
pub use csp::{
    av_csp_approximate_eotf_gamma, av_csp_approximate_trc_gamma, av_csp_itu_eotf,
    av_csp_itu_eotf_inv, av_csp_luma_coeffs_from_avcsp, av_csp_primaries_desc_from_id,
    av_csp_primaries_id_from_desc, av_csp_trc_func_from_id, av_csp_trc_func_inv_from_id,
    AVCIExy, AVColorPrimariesDesc, AVLumaCoefficients, AVPrimaryCoefficients,
    AVWhitepointCoefficients, CspEotfFn, CspTrcFn,
};
pub use detection_bbox::{
    av_detection_bbox_alloc, av_detection_bbox_create_side_data, av_detection_bbox_header,
    av_get_detection_bbox, av_set_detection_bbox, av_set_detection_bbox_header,
    AVDetectionBBox, AVDetectionBBoxHeader, AV_DETECTION_BBOX_LABEL_NAME_MAX_SIZE,
    AV_NUM_DETECTION_BBOX_CLASSIFY,
};
pub use dovi_meta::{
    av_dovi_alloc, av_dovi_find_level, av_dovi_get_color, av_dovi_get_color_mut, av_dovi_get_ext,
    av_dovi_get_ext_mut, av_dovi_get_header, av_dovi_get_header_mut, av_dovi_get_mapping,
    av_dovi_get_mapping_mut, av_dovi_metadata_alloc, AVDOVIDataMapping,
    AVDOVIDecoderConfigurationRecord, AVDOVIDmData, AVDOVIColorMetadata, AVDOVIMetadata,
    AVDOVINLQParams, AVDOVIReshapingCurve, AVDOVIRpuDataHeader, AV_DOVI_MAX_EXT_BLOCKS,
    AV_DOVI_MAX_PIECES,
};
pub use encryption_info::{
    av_encryption_info_add_side_data, av_encryption_info_alloc, av_encryption_info_clone,
    av_encryption_info_free, av_encryption_info_get_side_data,
    av_encryption_init_info_add_side_data, av_encryption_init_info_alloc,
    av_encryption_init_info_append_side_data, av_encryption_init_info_free,
    av_encryption_init_info_get_side_data, AVEncryptionInfo, AVEncryptionInitInfo,
    AVSubsampleEncryptionInfo,
};
pub use executor::{
    av_executor_alloc, av_executor_execute, av_executor_free, AVExecutor, AVTaskCallbacks,
};
pub use float2half::{ff_init_float2half_tables, float2half, Float2HalfTables};
pub use framepool::{
    ff_frame_pool_audio_reinit, ff_frame_pool_get, ff_frame_pool_uninit,
    ff_frame_pool_video_reinit, FFFrameBufferPool, FFFramePool, AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_VIDEO,
};
pub use gain_map::{
    av_gain_map_channels_identical, av_gain_map_params_alloc,
    av_gain_map_params_create_side_data, av_gain_map_params_from_iso21496,
    av_gain_map_params_to_iso21496, av_gain_map_params_validate, AVGainMapChannel,
    AVGainMapParams, AV_GAIN_MAP_MAX_PAYLOAD_SIZE, AV_ISO21496_IDENTIFIER,
    AV_ISO21496_VERSION,
};

pub mod fifo;
pub mod file;
pub mod file_open;
pub mod fixed_dsp;

pub use fifo::{
    av_fifo_alloc2, av_fifo_auto_grow_limit, av_fifo_can_read, av_fifo_can_write, av_fifo_drain2,
    av_fifo_elem_size, av_fifo_freep2, av_fifo_grow2, av_fifo_peek, av_fifo_peek_to_cb,
    av_fifo_read, av_fifo_read_to_cb, av_fifo_reset2, av_fifo_write, av_fifo_write_from_cb, AVFifo,
    AV_FIFO_FLAG_AUTO_GROW,
};
pub use file::{av_file_map, av_file_map_shared, av_file_unmap, av_file_unmap_shared};
pub use file_open::{
    avpriv_fopen_utf8, avpriv_open, avpriv_tempfile, file_log_ctx, from_io_error,
    LIBAVUTIL_VERSION_INT, O_APPEND, O_BINARY, O_CLOEXEC, O_CREAT, O_EXCL, O_NOINHERIT, O_RDONLY,
    O_RDWR, O_TRUNC, O_WRONLY,
};
pub use fixed_dsp::{
    avpriv_alloc_fixed_dsp, butterflies_fixed, fixed_sqrt, scalarproduct_fixed,
    vector_fmul_window_scaled, AVFixedDSPContext,
};
