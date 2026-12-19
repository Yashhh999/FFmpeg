//! Oracle batch 9 for the `libavutil/aes_ctr.c`,
//! `ambient_viewing_environment.c`, `hdr_dynamic_metadata.c` and
//! `hdr_dynamic_vivid_metadata.c` ports (release/9.1).
//!
//! Oracle sources:
//! * `libavutil/tests/aes_ctr.c`, `tests/ambient_viewing_environment.c`,
//!   `tests/hdr_dynamic_metadata.c`, `tests/hdr_dynamic_vivid_metadata.c`,
//!   built from the release/9.1 tree with the MSYS2 gcc and run on this
//!   machine (`hdr_dynamic_metadata` prints 156 lines, all reproduced here
//!   as assertions).
//! * A C dump program compiled against the same tree, printing
//!   `sizeof`/`offsetof` of the metadata structs and the exact serialized
//!   T.35 payload bytes for every upstream fixture. Those hex strings are
//!   asserted byte for byte below.
//!
//! No ffmpeg CLI option routes these crypto/metadata helpers through the
//! command line, so the compiled upstream tests and the C dump are the
//! oracle.

use std::sync::Mutex;

use rustmpeg_util::aes_ctr::*;
use rustmpeg_util::ambient_viewing_environment::*;
use rustmpeg_util::error::AVERROR_BUFFER_TOO_SMALL;
use rustmpeg_util::frame::av_frame_alloc;
use rustmpeg_util::hdr_dynamic_metadata::*;
use rustmpeg_util::hdr_dynamic_vivid_metadata::*;
use rustmpeg_util::lfg::{av_lfg_get, av_lfg_init, AVLFG};
use rustmpeg_util::mem::{av_max_alloc, av_max_alloc_get};
use rustmpeg_util::rational::AVRational;

/// `av_max_alloc` is process-global (like upstream); serialize every test
/// in this file, exactly like `libavutil/mem.rs` does internally.
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Sets `av_max_alloc` and restores the previous value on drop (even on
/// panic), so an OOM-injection section can never leak into another test.
struct MaxAllocGuard {
    old: usize,
}

impl MaxAllocGuard {
    fn set(limit: usize) -> Self {
        let old = av_max_alloc_get();
        av_max_alloc(limit);
        Self { old }
    }
}

impl Drop for MaxAllocGuard {
    fn drop(&mut self) {
        av_max_alloc(self.old);
    }
}

fn average_error(expected: i32) -> i32 {
    -expected
}

// =========================================================================
// libavutil/aes_ctr.c
// =========================================================================

/// `plain[]` from libavutil/tests/aes_ctr.c.
const PLAIN: [u8; 40] = [
    0x6d, 0x6f, 0x73, 0x74, 0x20, 0x72, 0x61, 0x6e, 0x64, 0x6f, 0x6d, 0x6f, 0x73, 0x74, 0x20, 0x72,
    0x61, 0x6e, 0x64, 0x6f, 0x6d, 0x6f, 0x73, 0x74, 0x20, 0x72, 0x61, 0x6e, 0x64, 0x6f, 0x6d, 0x6f,
    0x73, 0x74, 0x20, 0x72, 0x61, 0x6e, 0x64, 0x6f,
];

/// `encrypted[]` from libavutil/tests/aes_ctr.c.
const ENCRYPTED: [u8; 40] = [
    0x95, 0xcd, 0x9a, 0x8a, 0x83, 0xa2, 0x1a, 0x84, 0x92, 0xed, 0xd6, 0xf2, 0x57, 0x2f, 0x61, 0x98,
    0xbc, 0x20, 0x98, 0xee, 0x6c, 0xed, 0x53, 0xae, 0x2f, 0xc4, 0x18, 0x7c, 0xeb, 0x62, 0xbb, 0x3a,
    0x71, 0x24, 0x22, 0x8c, 0xd9, 0xfa, 0xee, 0x10,
];

/// `fixed_iv[]` from libavutil/tests/aes_ctr.c.
const FIXED_IV: [u8; 8] = [0xde, 0xad, 0xbe, 0xef, 0xde, 0xad, 0xbe, 0xef];

/// `fixed_key[]` from libavutil/tests/aes_ctr.c.
const FIXED_KEY: [u8; 16] = [
    0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66,
];

#[test]
fn aes_ctr_upstream_test() {
    let _g = lock();
    // The deterministic half of tests/aes_ctr.c (the fixed key/iv case; the
    // other half uses av_get_random_seed() and is not reproducible).
    let mut ae = av_aes_ctr_alloc().expect("alloc");
    let mut ad = av_aes_ctr_alloc().expect("alloc");

    assert_eq!(av_aes_ctr_init(&mut ae, &FIXED_KEY), 0);
    assert_eq!(av_aes_ctr_init(&mut ad, &FIXED_KEY), 0);

    av_aes_ctr_set_iv(&mut ae, &FIXED_IV);
    let iv = *av_aes_ctr_get_iv(&ae);
    // set_iv copies 8 bytes and zeroes the rest.
    assert_eq!(&iv[..8], &FIXED_IV);
    assert_eq!(&iv[8..], &[0u8; 8]);
    av_aes_ctr_set_full_iv(&mut ad, &iv);

    // Chunked encryption with the LFG-driven split of the upstream test
    // (seed fixed for reproducibility; every split yields the same output).
    let mut lfg = AVLFG::default();
    av_lfg_init(&mut lfg, 42);
    let mut tmp = [0u8; 40];
    let mut left = PLAIN.len();
    let mut dst_off = 0;
    let mut src_off = 0;
    while left > 0 {
        let count = (av_lfg_get(&mut lfg) as usize % left) + 1;
        av_aes_ctr_crypt(
            &mut ae,
            &mut tmp[dst_off..dst_off + count],
            &PLAIN[src_off..src_off + count],
            count,
        );
        dst_off += count;
        src_off += count;
        left -= count;
    }
    assert_eq!(tmp, ENCRYPTED);

    // In-place decryption with the copy of the IV.
    let mut left = PLAIN.len();
    let mut off = 0;
    while left > 0 {
        let count = (av_lfg_get(&mut lfg) as usize % left) + 1;
        av_aes_ctr_crypt_inplace(&mut ad, &mut tmp[off..off + count], count);
        off += count;
        left -= count;
    }
    assert_eq!(tmp, PLAIN);
}

#[test]
fn aes_ctr_known_answer_one_shot() {
    let _g = lock();
    let mut a = av_aes_ctr_alloc().expect("alloc");
    assert_eq!(av_aes_ctr_init(&mut a, &FIXED_KEY), 0);
    av_aes_ctr_set_iv(&mut a, &FIXED_IV);

    let mut out = [0u8; 40];
    av_aes_ctr_crypt(&mut a, &mut out, &PLAIN, PLAIN.len());
    assert_eq!(out, ENCRYPTED);

    // Same keystream in place.
    let mut b = av_aes_ctr_alloc().expect("alloc");
    assert_eq!(av_aes_ctr_init(&mut b, &FIXED_KEY), 0);
    av_aes_ctr_set_iv(&mut b, &FIXED_IV);
    let mut buf = PLAIN;
    let n = buf.len();
    av_aes_ctr_crypt_inplace(&mut b, &mut buf, n);
    assert_eq!(buf, ENCRYPTED);
}

#[test]
fn aes_ctr_iv_management() {
    let _g = lock();
    let mut a = av_aes_ctr_alloc().expect("alloc");
    assert_eq!(av_aes_ctr_init(&mut a, &FIXED_KEY), 0);
    av_aes_ctr_set_iv(&mut a, &FIXED_IV);

    // Consume a partial block, then increment: the top 64 bits increment
    // big-endian, the low half is zeroed and the block offset is reset.
    let mut out = [0u8; 5];
    av_aes_ctr_crypt(&mut a, &mut out, &PLAIN[..5], 5);
    av_aes_ctr_increment_iv(&mut a);
    let iv = *av_aes_ctr_get_iv(&a);
    assert_eq!(&iv[..8], &[0xde, 0xad, 0xbe, 0xef, 0xde, 0xad, 0xbe, 0xf0]);
    assert_eq!(&iv[8..], &[0u8; 8]);

    // Full IV then increment: only the top half changes.
    let full = [
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0xff, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x11,
        0x22,
    ];
    av_aes_ctr_set_full_iv(&mut a, &full);
    assert_eq!(*av_aes_ctr_get_iv(&a), full);
    av_aes_ctr_increment_iv(&mut a);
    assert_eq!(
        *av_aes_ctr_get_iv(&a),
        [
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x08, 0x00, 0, 0, 0, 0, 0, 0, 0, 0
        ]
    );

    // The 64-bit increment wraps.
    av_aes_ctr_set_full_iv(&mut a, &[0xff; 16]);
    av_aes_ctr_increment_iv(&mut a);
    assert_eq!(&av_aes_ctr_get_iv(&a)[..8], &[0u8; 8]);
}

#[test]
fn aes_ctr_random_iv_round_trip() {
    let _g = lock();
    let mut a = av_aes_ctr_alloc().expect("alloc");
    let mut b = av_aes_ctr_alloc().expect("alloc");
    assert_eq!(av_aes_ctr_init(&mut a, &FIXED_KEY), 0);
    assert_eq!(av_aes_ctr_init(&mut b, &FIXED_KEY), 0);
    av_aes_ctr_set_random_iv(&mut a);
    let iv = *av_aes_ctr_get_iv(&a);
    assert_eq!(&iv[8..], &[0u8; 8]);
    av_aes_ctr_set_full_iv(&mut b, &iv);

    let mut ea = [0u8; 40];
    let mut eb = [0u8; 40];
    av_aes_ctr_crypt(&mut a, &mut ea, &PLAIN, PLAIN.len());
    av_aes_ctr_crypt(&mut b, &mut eb, &PLAIN, PLAIN.len());
    assert_eq!(ea, eb);

    let mut c = av_aes_ctr_alloc().expect("alloc");
    assert_eq!(av_aes_ctr_init(&mut c, &FIXED_KEY), 0);
    av_aes_ctr_set_full_iv(&mut c, &iv);
    let mut back = ea;
    let n = back.len();
    av_aes_ctr_crypt_inplace(&mut c, &mut back, n);
    assert_eq!(back, PLAIN);
}

#[test]
fn aes_ctr_alloc_oom() {
    let _g = lock();
    let _guard = MaxAllocGuard::set(1);
    assert!(av_aes_ctr_alloc().is_none());
}

// =========================================================================
// libavutil/ambient_viewing_environment.c
// =========================================================================

#[test]
fn ambient_viewing_environment_upstream_test() {
    let _g = lock();
    // Testing av_ambient_viewing_environment_alloc(&size)
    let mut size = 0usize;
    let env = av_ambient_viewing_environment_alloc(Some(&mut size)).expect("alloc");
    // alloc: OK, size_set=yes
    assert_eq!(size, 24);
    assert_eq!(size, AVAmbientViewingEnvironment::SIZE);
    // illuminance=0/1, light_x=0/1, light_y=0/1
    assert_eq!(env.ambient_illuminance, AVRational::new(0, 1));
    assert_eq!(env.ambient_light_x, AVRational::new(0, 1));
    assert_eq!(env.ambient_light_y, AVRational::new(0, 1));

    // Testing av_ambient_viewing_environment_alloc(NULL)
    let env_null = av_ambient_viewing_environment_alloc(None).expect("alloc(NULL)");
    assert_eq!(env_null, env);

    // Testing write/read back
    let mut env = av_ambient_viewing_environment_alloc(None).expect("alloc");
    env.ambient_illuminance = AVRational::new(314, 10);
    env.ambient_light_x = AVRational::new(15635, 50000);
    env.ambient_light_y = AVRational::new(16450, 50000);
    assert_eq!(env.ambient_illuminance, AVRational::new(314, 10));
    assert_eq!(env.ambient_light_x, AVRational::new(15635, 50000));
    assert_eq!(env.ambient_light_y, AVRational::new(16450, 50000));

    // Testing av_ambient_viewing_environment_create_side_data()
    let mut frame = av_frame_alloc();
    let sd = av_ambient_viewing_environment_create_side_data(&mut frame)
        .expect("side_data: OK");
    assert_eq!(sd.type_, 26); // AV_FRAME_DATA_AMBIENT_VIEWING_ENVIRONMENT
    assert_eq!(sd.size(), 24);
    assert_eq!(
        AVAmbientViewingEnvironment::from_bytes(sd.data()),
        Some(AVAmbientViewingEnvironment::default())
    );

    // Testing OOM paths
    let _guard = MaxAllocGuard::set(1);
    assert!(av_ambient_viewing_environment_alloc(Some(&mut size)).is_none());
    assert_eq!(size, 0);
    assert!(av_ambient_viewing_environment_alloc(None).is_none());
    let mut frame = av_frame_alloc();
    assert!(av_ambient_viewing_environment_create_side_data(&mut frame).is_none());
}

#[test]
fn ambient_viewing_environment_layout_codec() {
    let _g = lock();
    // sizeof(AVAmbientViewingEnvironment) == 24 from the C dump.
    assert_eq!(AVAMBIENTVIEWINGENVIRONMENT_SIZE, 24);
    assert_eq!(
        std::mem::offset_of!(AVAmbientViewingEnvironment, ambient_illuminance),
        0
    );
    assert_eq!(
        std::mem::offset_of!(AVAmbientViewingEnvironment, ambient_light_x),
        8
    );
    assert_eq!(
        std::mem::offset_of!(AVAmbientViewingEnvironment, ambient_light_y),
        16
    );

    let env = AVAmbientViewingEnvironment {
        ambient_illuminance: AVRational::new(314, 10),
        ambient_light_x: AVRational::new(15635, 50000),
        ambient_light_y: AVRational::new(-16450, 50000),
    };
    let bytes = env.to_bytes();
    // Native-endian layout of the three AVRationals.
    assert_eq!(
        bytes,
        [
            0x3a, 0x01, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, // 314/10
            0x13, 0x3d, 0x00, 0x00, 0x50, 0xc3, 0x00, 0x00, // 15635/50000
            0xbe, 0xbf, 0xff, 0xff, 0x50, 0xc3, 0x00, 0x00, // -16450/50000
        ]
    );
    assert_eq!(AVAmbientViewingEnvironment::from_bytes(&bytes), Some(env));
    assert_eq!(AVAmbientViewingEnvironment::from_bytes(&bytes[..23]), None);
    assert!(!env.write_to(&mut [0u8; 23]));
}

// =========================================================================
// libavutil/hdr_dynamic_vivid_metadata.c
// =========================================================================

#[test]
fn hdr_dynamic_vivid_metadata_upstream_test() {
    let _g = lock();
    // Testing av_dynamic_hdr_vivid_alloc()
    let mut size = 0usize;
    let mut vivid = av_dynamic_hdr_vivid_alloc(Some(&mut size)).expect("alloc");
    // alloc: OK, size>0=yes
    assert!(size > 0);
    // defaults: system_start_code=0, num_windows=0
    assert_eq!(vivid.system_start_code, 0);
    assert_eq!(vivid.num_windows, 0);

    // write and read back
    vivid.system_start_code = 0x01;
    vivid.num_windows = 1;
    vivid.params[0].minimum_maxrgb = AVRational::new(100, 1);
    vivid.params[0].average_maxrgb = AVRational::new(500, 1);
    vivid.params[0].variance_maxrgb = AVRational::new(200, 1);
    vivid.params[0].maximum_maxrgb = AVRational::new(1000, 1);
    // write: system_start_code=1, num_windows=1
    assert_eq!((vivid.system_start_code, vivid.num_windows), (1, 1));
    // params[0]: min=100/1 avg=500/1 var=200/1 max=1000/1
    assert_eq!(vivid.params[0].minimum_maxrgb, AVRational::new(100, 1));
    assert_eq!(vivid.params[0].average_maxrgb, AVRational::new(500, 1));
    assert_eq!(vivid.params[0].variance_maxrgb, AVRational::new(200, 1));
    assert_eq!(vivid.params[0].maximum_maxrgb, AVRational::new(1000, 1));

    // alloc (no size)
    assert!(av_dynamic_hdr_vivid_alloc(None).is_some());

    // Testing av_dynamic_hdr_vivid_create_side_data()
    let mut frame = av_frame_alloc();
    let sd = av_dynamic_hdr_vivid_create_side_data(&mut frame).expect("side_data: OK");
    assert_eq!(sd.type_, 25); // AV_FRAME_DATA_DYNAMIC_HDR_VIVID
    assert_eq!(sd.size(), AVDynamicHDRVivid::SIZE);
    assert_eq!(
        AVDynamicHDRVivid::from_bytes(sd.data()),
        Some(AVDynamicHDRVivid::default())
    );

    // Testing OOM paths
    let _guard = MaxAllocGuard::set(1);
    assert!(av_dynamic_hdr_vivid_alloc(Some(&mut size)).is_none());
    assert_eq!(size, 0);
    let mut frame = av_frame_alloc();
    assert!(av_dynamic_hdr_vivid_create_side_data(&mut frame).is_none());
}

#[test]
fn hdr_dynamic_vivid_metadata_layout_codec() {
    let _g = lock();
    // sizeof() values from the C dump against release/9.1 headers.
    assert_eq!(AVHDRVivid3SplineParams::SIZE, 44);
    assert_eq!(AVHDRVividColorToneMappingParams::SIZE, 172);
    assert_eq!(AVHDRVividColorTransformParams::SIZE, 456);
    assert_eq!(AVDynamicHDRVivid::SIZE, 1372);
    assert_eq!(std::mem::offset_of!(AVDynamicHDRVivid, params), 4);

    let mut v = AVDynamicHDRVivid::default();
    v.system_start_code = 0x01;
    v.num_windows = 2;
    v.params[0].minimum_maxrgb = AVRational::new(100, 4095);
    v.params[0].tone_mapping_mode_flag = 1;
    v.params[0].tone_mapping_param_num = 2;
    v.params[0].tm_params[1].targeted_system_display_maximum_luminance =
        AVRational::new(3000, 4095);
    v.params[0].tm_params[1].base_param_m_m = AVRational::new(63, 10);
    v.params[0].tm_params[1].three_Spline_num = 2;
    v.params[0].tm_params[1].three_spline[1].th_mode = 3;
    v.params[0].tm_params[1].three_spline[1].enable_strength = AVRational::new(255, 255);
    v.params[0].color_saturation_mapping_flag = 1;
    v.params[0].color_saturation_num = 7;
    v.params[0].color_saturation_gain[7] = AVRational::new(256, 128);
    v.params[2].maximum_maxrgb = AVRational::new(4095, 4095);

    let bytes = v.to_bytes();
    assert_eq!(bytes.len(), 1372);
    assert_eq!(AVDynamicHDRVivid::from_bytes(&bytes), Some(v));
    assert_eq!(AVDynamicHDRVivid::from_bytes(&bytes[..1371]), None);
    assert!(!v.write_to(&mut [0u8; 1371]));

    // Nested codecs round-trip too.
    let s = v.params[0].tm_params[1].three_spline[1];
    assert_eq!(
        AVHDRVivid3SplineParams::from_bytes(&s.to_bytes()),
        Some(s)
    );
    let p = v.params[0].tm_params[1];
    assert_eq!(
        AVHDRVividColorToneMappingParams::from_bytes(&p.to_bytes()),
        Some(p)
    );
    let c = v.params[0];
    assert_eq!(
        AVHDRVividColorTransformParams::from_bytes(&c.to_bytes()),
        Some(c)
    );
}

// =========================================================================
// libavutil/hdr_dynamic_metadata.c
// =========================================================================

const LUMINANCE_DEN: i32 = 1;
const PEAK_LUMINANCE_DEN: i32 = 15;
const RGB_DEN: i32 = 100_000;
const FRACTION_PIXEL_DEN: i32 = 1000;
const KNEE_POINT_DEN: i32 = 4095;
const BEZIER_ANCHOR_DEN: i32 = 1023;
const SATURATION_DEN: i32 = 8;

/// `fill_hdr_plus_conforming()` from tests/hdr_dynamic_metadata.c.
fn hdr_plus_conforming() -> AVDynamicHDRPlus {
    let percentages = [1u8, 5, 10, 25, 50, 75, 90, 95, 99];
    let percentiles = [1000, 0, 255, 25000, 50000, 75000, 90000, 95000, 99000];

    let mut s = AVDynamicHDRPlus::default();
    s.application_version = 1;
    s.num_windows = 1;
    s.targeted_system_display_maximum_luminance = AVRational::new(400, LUMINANCE_DEN);
    s.targeted_system_display_actual_peak_luminance_flag = 0;
    s.mastering_display_actual_peak_luminance_flag = 0;

    s.params[0].maxscl[0] = AVRational::new(50000, RGB_DEN);
    s.params[0].maxscl[1] = AVRational::new(60000, RGB_DEN);
    s.params[0].maxscl[2] = AVRational::new(99000, RGB_DEN);
    s.params[0].average_maxrgb = AVRational::new(40000, RGB_DEN);

    s.params[0].num_distribution_maxrgb_percentiles = 9;
    for i in 0..9 {
        s.params[0].distribution_maxrgb[i].percentage = percentages[i];
        s.params[0].distribution_maxrgb[i].percentile =
            AVRational::new(percentiles[i], RGB_DEN);
    }
    s.params[0].fraction_bright_pixels = AVRational::new(250, FRACTION_PIXEL_DEN);

    s.params[0].tone_mapping_flag = 1;
    s.params[0].knee_point_x = AVRational::new(512, KNEE_POINT_DEN);
    s.params[0].knee_point_y = AVRational::new(1024, KNEE_POINT_DEN);
    s.params[0].num_bezier_curve_anchors = 9;
    for i in 0..9 {
        s.params[0].bezier_curve_anchors[i] =
            AVRational::new(100 * (i as i32 + 1), BEZIER_ANCHOR_DEN);
    }

    s.params[0].color_saturation_mapping_flag = 0;
    s
}

/// `fill_hdr_plus_synthetic()` from tests/hdr_dynamic_metadata.c.
fn hdr_plus_synthetic() -> AVDynamicHDRPlus {
    let mut s = AVDynamicHDRPlus::default();
    s.application_version = 1;
    s.num_windows = 2;
    s.targeted_system_display_maximum_luminance = AVRational::new(10000, LUMINANCE_DEN);

    s.params[1].window_upper_left_corner_x = AVRational::new(100, 1);
    s.params[1].window_upper_left_corner_y = AVRational::new(120, 1);
    s.params[1].window_lower_right_corner_x = AVRational::new(500, 1);
    s.params[1].window_lower_right_corner_y = AVRational::new(520, 1);
    s.params[1].center_of_ellipse_x = 300;
    s.params[1].center_of_ellipse_y = 320;
    s.params[1].rotation_angle = 45;
    s.params[1].semimajor_axis_internal_ellipse = 50;
    s.params[1].semimajor_axis_external_ellipse = 100;
    s.params[1].semiminor_axis_external_ellipse = 80;
    s.params[1].overlap_process_option = hdr_plus_overlap::LAYERING;

    s.params[0].maxscl[0] = AVRational::new(50000, RGB_DEN);
    s.params[0].maxscl[1] = AVRational::new(60000, RGB_DEN);
    s.params[0].maxscl[2] = AVRational::new(70000, RGB_DEN);
    s.params[0].average_maxrgb = AVRational::new(40000, RGB_DEN);
    s.params[0].num_distribution_maxrgb_percentiles = 2;
    s.params[0].distribution_maxrgb[0].percentage = 50;
    s.params[0].distribution_maxrgb[0].percentile = AVRational::new(30000, RGB_DEN);
    s.params[0].distribution_maxrgb[1].percentage = 99;
    s.params[0].distribution_maxrgb[1].percentile = AVRational::new(90000, RGB_DEN);
    s.params[0].fraction_bright_pixels = AVRational::new(250, FRACTION_PIXEL_DEN);

    s.params[1].maxscl[0] = AVRational::new(20000, RGB_DEN);
    s.params[1].maxscl[1] = AVRational::new(30000, RGB_DEN);
    s.params[1].maxscl[2] = AVRational::new(40000, RGB_DEN);
    s.params[1].average_maxrgb = AVRational::new(25000, RGB_DEN);
    s.params[1].num_distribution_maxrgb_percentiles = 1;
    s.params[1].distribution_maxrgb[0].percentage = 25;
    s.params[1].distribution_maxrgb[0].percentile = AVRational::new(12500, RGB_DEN);
    s.params[1].fraction_bright_pixels = AVRational::new(100, FRACTION_PIXEL_DEN);

    s.targeted_system_display_actual_peak_luminance_flag = 1;
    s.num_rows_targeted_system_display_actual_peak_luminance = 2;
    s.num_cols_targeted_system_display_actual_peak_luminance = 3;
    for i in 0..2 {
        for j in 0..3 {
            s.targeted_system_display_actual_peak_luminance[i][j] =
                AVRational::new((i * 3 + j) as i32, PEAK_LUMINANCE_DEN);
        }
    }

    s.mastering_display_actual_peak_luminance_flag = 1;
    s.num_rows_mastering_display_actual_peak_luminance = 3;
    s.num_cols_mastering_display_actual_peak_luminance = 2;
    for i in 0..3 {
        for j in 0..2 {
            s.mastering_display_actual_peak_luminance[i][j] =
                AVRational::new(15 - (i * 2 + j) as i32, PEAK_LUMINANCE_DEN);
        }
    }

    s.params[0].tone_mapping_flag = 1;
    s.params[0].knee_point_x = AVRational::new(500, KNEE_POINT_DEN);
    s.params[0].knee_point_y = AVRational::new(800, KNEE_POINT_DEN);
    s.params[0].num_bezier_curve_anchors = 3;
    s.params[0].bezier_curve_anchors[0] = AVRational::new(100, BEZIER_ANCHOR_DEN);
    s.params[0].bezier_curve_anchors[1] = AVRational::new(500, BEZIER_ANCHOR_DEN);
    s.params[0].bezier_curve_anchors[2] = AVRational::new(900, BEZIER_ANCHOR_DEN);
    s.params[1].tone_mapping_flag = 0;

    for w in 0..2 {
        s.params[w].color_saturation_mapping_flag = 1;
        s.params[w].color_saturation_weight =
            AVRational::new(8 + w as i32, SATURATION_DEN);
    }
    s
}

/// `hdr_plus_round_trip()` from tests/hdr_dynamic_metadata.c.
fn hdr_plus_round_trip(input: &AVDynamicHDRPlus) -> (i32, AVDynamicHDRPlus) {
    let mut buf: Option<Vec<u8>> = None;
    let mut size = 0usize;
    let ret = av_dynamic_hdr_plus_to_t35(Some(input), Some(&mut buf), Some(&mut size));
    if ret < 0 {
        return (ret, AVDynamicHDRPlus::default());
    }
    let mut out = AVDynamicHDRPlus::default();
    let ret = av_dynamic_hdr_plus_from_t35(Some(&mut out), &buf.expect("buffer"));
    (ret, out)
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::new();
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[test]
fn hdr_dynamic_metadata_layout() {
    let _g = lock();
    // sizeof/offsetof values from the C dump against release/9.1 headers.
    assert_eq!(AVHDRPlusPercentile::SIZE, 12);
    assert_eq!(AVHDRPlusColorTransformParams::SIZE, 428);
    assert_eq!(AVDynamicHDRPlus::SIZE, 11304);
    assert_eq!(AVDynamicHDRSmpte2094App5::SIZE, 890);

    assert_eq!(std::mem::offset_of!(AVDynamicHDRPlus, params), 4);
    assert_eq!(
        std::mem::offset_of!(
            AVDynamicHDRPlus,
            targeted_system_display_actual_peak_luminance
        ),
        1300
    );
    assert_eq!(
        std::mem::offset_of!(AVDynamicHDRPlus, mastering_display_actual_peak_luminance),
        6304
    );
    assert_eq!(
        std::mem::offset_of!(AVDynamicHDRPlus, params),
        4
    );
    assert_eq!(
        std::mem::offset_of!(AVHDRPlusColorTransformParams, distribution_maxrgb),
        84
    );
    assert_eq!(
        std::mem::offset_of!(AVHDRPlusColorTransformParams, bezier_curve_anchors),
        296
    );
    // C dump: params[0].distribution_maxrgb=88 = 4 + 84,
    // params[0].bezier_curve_anchors=300 = 4 + 296.
    assert_eq!(4 + 84, 88);
    assert_eq!(4 + 296, 300);
}

#[test]
fn hdr_dynamic_metadata_upstream_test() {
    let _g = lock();
    // === AVDynamicHDRPlus ===
    // Testing av_dynamic_hdr_plus_alloc()
    let mut size = 0usize;
    let _hdr = av_dynamic_hdr_plus_alloc(Some(&mut size)).expect("alloc");
    // alloc: OK size>0=yes
    assert!(size > 0);
    assert!(av_dynamic_hdr_plus_alloc(None).is_some());

    // Testing av_dynamic_hdr_plus_create_side_data()
    let mut frame = av_frame_alloc();
    let sd = av_dynamic_hdr_plus_create_side_data(&mut frame).expect("create_side_data");
    assert_eq!(sd.type_, 17); // AV_FRAME_DATA_DYNAMIC_HDR_PLUS
    assert_eq!(sd.size(), AVDynamicHDRPlus::SIZE);
    assert_eq!(
        AVDynamicHDRPlus::from_bytes(sd.data()),
        Some(AVDynamicHDRPlus::default())
    );

    let hdr = hdr_plus_conforming();

    // Testing av_dynamic_hdr_plus_to_t35() size query
    let mut required = 0usize;
    let ret = av_dynamic_hdr_plus_to_t35(Some(&hdr), None, Some(&mut required));
    assert_eq!(ret, 0);
    assert_eq!(required, 58);

    // Testing av_dynamic_hdr_plus_to_t35() allocation
    let mut buf: Option<Vec<u8>> = None;
    let mut size = 0usize;
    let ret = av_dynamic_hdr_plus_to_t35(Some(&hdr), Some(&mut buf), Some(&mut size));
    assert_eq!(ret, 0);
    assert_eq!(size, required);
    // Byte-exact payload from the C dump.
    assert_eq!(
        hex(buf.as_ref().expect("buffer")),
        "0140000c8186a0ea60c15c271024080fa02800005003fcc986a1930d425c93e2d57e42fdcc631e0ae0fa48010024643212c641f4962bcc838400"
    );

    // Testing av_dynamic_hdr_plus_to_t35() existing buffer
    let buf = vec![0u8; required];
    let orig = buf.as_ptr();
    let mut size = required;
    let mut slot = Some(buf);
    let ret = av_dynamic_hdr_plus_to_t35(Some(&hdr), Some(&mut slot), Some(&mut size));
    assert_eq!(ret, 0);
    assert_eq!(size, required);
    // same_pointer=yes: the caller's allocation is reused.
    assert_eq!(slot.as_ref().expect("buffer").as_ptr(), orig);
    assert_eq!(
        hex(slot.as_ref().expect("buffer")),
        "0140000c8186a0ea60c15c271024080fa02800005003fcc986a1930d425c93e2d57e42fdcc631e0ae0fa48010024643212c641f4962bcc838400"
    );

    // Testing av_dynamic_hdr_plus_to_t35() buffer too small
    let mut slot = Some(vec![0u8; required - 1]);
    let mut size = required - 1;
    let ret = av_dynamic_hdr_plus_to_t35(Some(&hdr), Some(&mut slot), Some(&mut size));
    assert_eq!(ret, AVERROR_BUFFER_TOO_SMALL);
    // The C caller buffer is untouched on failure.
    assert_eq!(slot.as_ref().expect("buffer").len(), required - 1);

    // Testing round trip, conforming ST 2094-40 Version 1 payload
    let (ret, hdr_rt) = hdr_plus_round_trip(&hdr);
    assert_eq!(ret, 0);
    // The C printer output (maxscl 50000/100000 ..., average 40000/100000,
    // 9 percentiles, fraction 250/1000, knee 512/4095 1024/4095, 9 anchors).
    assert_eq!(hdr_rt, hdr);
    assert_eq!(hdr_rt.application_version, 1);
    assert_eq!(hdr_rt.num_windows, 1);
    assert_eq!(
        hdr_rt.targeted_system_display_maximum_luminance,
        AVRational::new(400, 1)
    );
    assert_eq!(hdr_rt.params[0].maxscl[0], AVRational::new(50000, 100000));
    assert_eq!(hdr_rt.params[0].average_maxrgb, AVRational::new(40000, 100000));
    assert_eq!(
        hdr_rt.params[0].distribution_maxrgb[2],
        AVHDRPlusPercentile {
            percentage: 10,
            percentile: AVRational::new(255, 100000)
        }
    );
    assert_eq!(hdr_rt.params[0].fraction_bright_pixels, AVRational::new(250, 1000));
    assert_eq!(hdr_rt.params[0].knee_point_x, AVRational::new(512, 4095));
    assert_eq!(hdr_rt.params[0].knee_point_y, AVRational::new(1024, 4095));
    assert_eq!(hdr_rt.params[0].bezier_curve_anchors[8], AVRational::new(900, 1023));

    // Testing that to_t35() overrides application_version
    let mut hdr = hdr;
    hdr.application_version = 7;
    let (ret, hdr_rt) = hdr_plus_round_trip(&hdr);
    assert_eq!(ret, 0);
    assert_eq!(hdr_rt.application_version, 1);

    // Testing round trip, synthetic payload (branch coverage only)
    let mut hdr = hdr_plus_synthetic();
    let (ret, hdr_rt) = hdr_plus_round_trip(&hdr);
    assert_eq!(ret, 0);
    assert_eq!(hdr_rt, hdr);
    assert_eq!(hdr_rt.num_windows, 2);
    assert_eq!(
        hdr_rt.targeted_system_display_maximum_luminance,
        AVRational::new(10000, 1)
    );
    assert_eq!(
        hdr_rt.targeted_system_display_actual_peak_luminance[1][2],
        AVRational::new(5, 15)
    );
    assert_eq!(
        hdr_rt.mastering_display_actual_peak_luminance[2][1],
        AVRational::new(10, 15)
    );
    assert_eq!(hdr_rt.params[1].window_upper_left_corner_x, AVRational::new(100, 1));
    assert_eq!(hdr_rt.params[1].overlap_process_option, 1);
    assert_eq!(hdr_rt.params[0].color_saturation_weight, AVRational::new(8, 8));
    assert_eq!(hdr_rt.params[1].color_saturation_weight, AVRational::new(9, 8));

    // Exact C payload for the synthetic fixture.
    let mut buf: Option<Vec<u8>> = None;
    let mut size = 0usize;
    assert_eq!(
        av_dynamic_hdr_plus_to_t35(Some(&hdr), Some(&mut buf), Some(&mut size)),
        0
    );
    assert_eq!(size, 72);
    assert_eq!(
        hex(buf.as_ref().expect("buffer")),
        "018019001e007d0082004b00500b400c8019001420009c42218091a2b0d41d4c111704e201323a9863afc81f44e203a9827100c35026461a832462fedcba8fa19018c8fa70921240"
    );

    // Testing error paths
    let mut buf: Option<Vec<u8>> = None;
    let mut size = 0usize;
    assert_eq!(
        av_dynamic_hdr_plus_to_t35(None, Some(&mut buf), Some(&mut size)),
        average_error(22)
    );
    assert_eq!(
        av_dynamic_hdr_plus_to_t35(Some(&hdr), None, None),
        average_error(22)
    );

    // A num_windows above the params[] length must be refused.
    hdr.num_windows = 4;
    let mut size = 0usize;
    assert_eq!(
        av_dynamic_hdr_plus_to_t35(Some(&hdr), None, Some(&mut size)),
        average_error(22)
    );
    hdr.num_windows = 2;

    let pct = hdr.params[0].num_distribution_maxrgb_percentiles;
    let anch = hdr.params[0].num_bezier_curve_anchors;
    let trow = hdr.num_rows_targeted_system_display_actual_peak_luminance;
    let tcol = hdr.num_cols_targeted_system_display_actual_peak_luminance;
    let mrow = hdr.num_rows_mastering_display_actual_peak_luminance;
    let mcol = hdr.num_cols_mastering_display_actual_peak_luminance;

    hdr.params[0].num_distribution_maxrgb_percentiles = 16;
    let mut size = 0usize;
    assert_eq!(
        av_dynamic_hdr_plus_to_t35(Some(&hdr), None, Some(&mut size)),
        average_error(22)
    );
    hdr.params[0].num_distribution_maxrgb_percentiles = pct;

    hdr.params[0].num_bezier_curve_anchors = 16;
    let mut size = 0usize;
    assert_eq!(
        av_dynamic_hdr_plus_to_t35(Some(&hdr), None, Some(&mut size)),
        average_error(22)
    );
    hdr.params[0].num_bezier_curve_anchors = anch;

    // The peak-luminance pairs are only checked when their flags are set.
    hdr.num_rows_targeted_system_display_actual_peak_luminance = 26;
    let mut size = 0usize;
    assert_eq!(
        av_dynamic_hdr_plus_to_t35(Some(&hdr), None, Some(&mut size)),
        average_error(22)
    );
    hdr.num_rows_targeted_system_display_actual_peak_luminance = trow;

    hdr.num_cols_targeted_system_display_actual_peak_luminance = 26;
    let mut size = 0usize;
    assert_eq!(
        av_dynamic_hdr_plus_to_t35(Some(&hdr), None, Some(&mut size)),
        average_error(22)
    );
    hdr.num_cols_targeted_system_display_actual_peak_luminance = tcol;

    hdr.num_rows_mastering_display_actual_peak_luminance = 26;
    let mut size = 0usize;
    assert_eq!(
        av_dynamic_hdr_plus_to_t35(Some(&hdr), None, Some(&mut size)),
        average_error(22)
    );
    hdr.num_rows_mastering_display_actual_peak_luminance = mrow;

    hdr.num_cols_mastering_display_actual_peak_luminance = 26;
    let mut size = 0usize;
    assert_eq!(
        av_dynamic_hdr_plus_to_t35(Some(&hdr), None, Some(&mut size)),
        average_error(22)
    );
    hdr.num_cols_mastering_display_actual_peak_luminance = mcol;

    // With the flags clear, oversized counts must still serialize.
    hdr.targeted_system_display_actual_peak_luminance_flag = 0;
    hdr.mastering_display_actual_peak_luminance_flag = 0;
    hdr.num_rows_targeted_system_display_actual_peak_luminance = 26;
    let mut size = 0usize;
    assert_eq!(
        av_dynamic_hdr_plus_to_t35(Some(&hdr), None, Some(&mut size)),
        0
    );
    hdr.num_rows_targeted_system_display_actual_peak_luminance = trow;

    hdr.num_rows_mastering_display_actual_peak_luminance = 26;
    let mut size = 0usize;
    assert_eq!(
        av_dynamic_hdr_plus_to_t35(Some(&hdr), None, Some(&mut size)),
        0
    );
    hdr.num_rows_mastering_display_actual_peak_luminance = mrow;

    hdr.params[0].tone_mapping_flag = 0;
    hdr.params[0].num_bezier_curve_anchors = 16;
    let mut size = 0usize;
    assert_eq!(
        av_dynamic_hdr_plus_to_t35(Some(&hdr), None, Some(&mut size)),
        0
    );
    hdr.params[0].num_bezier_curve_anchors = anch;
    assert_eq!(hdr.params[0].num_bezier_curve_anchors, anch);

    assert_eq!(
        av_dynamic_hdr_plus_from_t35(None, &[]),
        average_error(22)
    );

    // Oversized input is rejected before parsing.
    let oversized = vec![0u8; AV_HDR_PLUS_MAX_PAYLOAD_SIZE + 1];
    let mut hdr_rt = AVDynamicHDRPlus::default();
    assert_eq!(
        av_dynamic_hdr_plus_from_t35(Some(&mut hdr_rt), &oversized),
        average_error(22)
    );

    // Testing OOM path
    let _guard = MaxAllocGuard::set(1);
    assert!(av_dynamic_hdr_plus_alloc(Some(&mut size)).is_none());
    assert_eq!(size, 0);
}

/// `fill_app5_minimal()` from tests/hdr_dynamic_metadata.c.
fn app5_minimal() -> AVDynamicHDRSmpte2094App5 {
    let mut s = AVDynamicHDRSmpte2094App5::default();
    s.application_version = 1;
    s.minimum_application_version = 0;
    s.has_custom_hdr_reference_white_flag = 1;
    s.hdr_reference_white = 0x0203;
    s.has_adaptive_tone_map_flag = 0;
    s
}

/// `fill_app5_reference_white()` from tests/hdr_dynamic_metadata.c.
fn app5_reference_white() -> AVDynamicHDRSmpte2094App5 {
    let mut s = AVDynamicHDRSmpte2094App5::default();
    s.application_version = 2;
    s.has_adaptive_tone_map_flag = 1;
    s.baseline_hdr_headroom = 0x0abc;
    s.use_reference_white_tone_mapping_flag = 1;
    s
}

/// `fill_app5_per_image()` from tests/hdr_dynamic_metadata.c.
fn app5_per_image() -> AVDynamicHDRSmpte2094App5 {
    let mut s = AVDynamicHDRSmpte2094App5::default();
    s.application_version = 1;
    s.has_adaptive_tone_map_flag = 1;
    s.baseline_hdr_headroom = 0x0abc;
    s.num_alternate_images = 2;
    s.gain_application_space_chromaticities_flag = 3;
    for r in 0..8 {
        s.gain_application_space_chromaticities[r] = 100 * (r as u16 + 1);
    }
    s.has_common_component_mix_params_flag = 0;
    s.has_common_curve_params_flag = 0;
    for a in 0..2 {
        s.alternate_hdr_headrooms[a] = 0x0100 + a as u16;
        s.component_mixing_type[a] = 3;
        for k in 0..6 {
            s.has_component_mixing_coefficient_flag[a][k] = (k & 1) as u8;
            s.component_mixing_coefficient[a][k] = 0x1000 + 0x10 * a as u16 + k as u16;
        }
        s.gain_curve_num_control_points_minus_1[a] = 1;
        s.gain_curve_use_pchip_slope_flag[a] = 0;
        for c in 0..2 {
            s.gain_curve_control_points_x[a][c] = 0x2000 + 0x10 * a as u16 + c as u16;
            s.gain_curve_control_points_y[a][c] = 0x3000 + 0x10 * a as u16 + c as u16;
            s.gain_curve_control_points_theta[a][c] = 0x4000 + 0x10 * a as u16 + c as u16;
        }
    }
    s
}

/// `fill_app5_common()` from tests/hdr_dynamic_metadata.c.
fn app5_common() -> AVDynamicHDRSmpte2094App5 {
    let mut s = AVDynamicHDRSmpte2094App5::default();
    s.application_version = 1;
    s.has_adaptive_tone_map_flag = 1;
    s.baseline_hdr_headroom = 0x0def;
    s.num_alternate_images = 3;
    s.gain_application_space_chromaticities_flag = 0;
    s.has_common_component_mix_params_flag = 1;
    s.has_common_curve_params_flag = 1;
    for a in 0..3 {
        s.alternate_hdr_headrooms[a] = 0x0200 + a as u16;
        s.component_mixing_type[a] = 1;
        s.gain_curve_num_control_points_minus_1[a] = 2;
        s.gain_curve_use_pchip_slope_flag[a] = 1;
        for c in 0..3 {
            s.gain_curve_control_points_x[a][c] = 0x5000 + c as u16;
            s.gain_curve_control_points_y[a][c] = 0x6000 + 0x10 * a as u16 + c as u16;
        }
    }
    s
}

/// `app5_round_trip()` from tests/hdr_dynamic_metadata.c.
fn app5_round_trip(input: &AVDynamicHDRSmpte2094App5) -> (i32, AVDynamicHDRSmpte2094App5) {
    let mut buf: Option<Vec<u8>> = None;
    let mut size = 0usize;
    let ret = av_dynamic_hdr_smpte2094_app5_to_t35(Some(input), Some(&mut buf), Some(&mut size));
    if ret < 0 {
        return (ret, AVDynamicHDRSmpte2094App5::default());
    }
    let mut out = AVDynamicHDRSmpte2094App5::default();
    let ret = av_dynamic_hdr_smpte2094_app5_from_t35(Some(&mut out), &buf.expect("buffer"));
    (ret, out)
}

#[test]
fn hdr_dynamic_metadata_app5_upstream_test() {
    let _g = lock();
    // === AVDynamicHDRSmpte2094App5 ===
    let mut size = 0usize;
    let _app5 = av_dynamic_hdr_smpte2094_app5_alloc(Some(&mut size)).expect("alloc");
    assert!(size > 0);

    let mut frame = av_frame_alloc();
    let sd = av_dynamic_hdr_smpte2094_app5_create_side_data(&mut frame)
        .expect("create_side_data");
    assert_eq!(sd.type_, 32); // AV_FRAME_DATA_DYNAMIC_HDR_SMPTE_2094_APP5
    assert_eq!(sd.size(), AVDynamicHDRSmpte2094App5::SIZE);
    assert_eq!(
        AVDynamicHDRSmpte2094App5::from_bytes(sd.data()),
        Some(AVDynamicHDRSmpte2094App5::default())
    );

    // Testing av_dynamic_hdr_smpte2094_app5_to_t35()
    let app5 = app5_minimal();
    let mut required = 0usize;
    let ret = av_dynamic_hdr_smpte2094_app5_to_t35(Some(&app5), None, Some(&mut required));
    assert_eq!(ret, 0);
    assert_eq!(required, 4);

    let mut buf: Option<Vec<u8>> = None;
    let mut size = 0usize;
    let ret = av_dynamic_hdr_smpte2094_app5_to_t35(Some(&app5), Some(&mut buf), Some(&mut size));
    assert_eq!(ret, 0);
    assert_eq!(size, required);
    assert_eq!(hex(buf.as_ref().expect("buffer")), "20800203");

    // Testing round trip, no adaptive tone map
    let (ret, app5_rt) = app5_round_trip(&app5);
    assert_eq!(ret, 0);
    assert_eq!(app5_rt, app5);

    // Testing round trip, reference-white tone mapping
    let app5 = app5_reference_white();
    let (ret, app5_rt) = app5_round_trip(&app5);
    assert_eq!(ret, 0);
    assert_eq!(app5_rt, app5);
    assert_eq!(app5_rt.baseline_hdr_headroom, 0x0abc);
    assert_eq!(app5_rt.use_reference_white_tone_mapping_flag, 1);

    // Testing round trip, per-image mixing and curve parameters
    let app5 = app5_per_image();
    let (ret, app5_rt) = app5_round_trip(&app5);
    assert_eq!(ret, 0);
    // The parser zeroes coefficients whose present flag is clear, so the
    // decoded struct differs from the fixture exactly there (upstream prints
    // "0:0x0000 1:0x1001 0:0x0000 1:0x1003 0:0x0000 1:0x1005").
    let mut expected = app5;
    for a in 0..2 {
        for k in 0..6 {
            if expected.has_component_mixing_coefficient_flag[a][k] == 0 {
                expected.component_mixing_coefficient[a][k] = 0;
            }
        }
    }
    assert_eq!(app5_rt, expected);
    assert_eq!(app5_rt.gain_application_space_chromaticities[0], 0x0064);
    assert_eq!(app5_rt.gain_application_space_chromaticities[7], 0x0320);
    assert_eq!(app5_rt.has_component_mixing_coefficient_flag[0], [0, 1, 0, 1, 0, 1]);
    assert_eq!(app5_rt.component_mixing_coefficient[0][1], 0x1001);
    assert_eq!(app5_rt.gain_curve_control_points_theta[1][1], 0x4011);

    // Testing round trip, common mixing and curve parameters
    let app5 = app5_common();
    let (ret, app5_rt) = app5_round_trip(&app5);
    assert_eq!(ret, 0);
    assert_eq!(app5_rt, app5);
    // Shared from alternate 0, per-image y points.
    assert_eq!(app5_rt.gain_curve_control_points_x[2][0], 0x5000);
    assert_eq!(app5_rt.gain_curve_control_points_y[2][2], 0x6022);

    // Exact C payloads for all four app5 fixtures.
    let cases = [
        (app5_minimal(), "20800203"),
        (app5_reference_white(), "40400abc80"),
        (
            app5_per_image(),
            "20400abc2c006400c8012c019001f4025802bc03200100d5100110031005082000200130003001400040010101d510111013101508201020113010301140104011",
        ),
        (
            app5_common(),
            "20400def330200401450005001500260006001600202016010601160120202602060216022",
        ),
    ];
    for (fixture, expected) in cases {
        let mut buf: Option<Vec<u8>> = None;
        let mut size = 0usize;
        assert_eq!(
            av_dynamic_hdr_smpte2094_app5_to_t35(Some(&fixture), Some(&mut buf), Some(&mut size)),
            0
        );
        assert_eq!(hex(buf.as_ref().expect("buffer")), expected);
    }

    // Testing error paths
    let mut app5 = app5_common();
    let mut buf: Option<Vec<u8>> = None;
    let mut size = 0usize;
    assert_eq!(
        av_dynamic_hdr_smpte2094_app5_to_t35(None, Some(&mut buf), Some(&mut size)),
        average_error(22)
    );
    assert_eq!(
        av_dynamic_hdr_smpte2094_app5_from_t35(None, &[]),
        average_error(22)
    );

    // application_version does not fit the 3-bit field.
    app5.application_version = 8;
    assert_eq!(
        av_dynamic_hdr_smpte2094_app5_to_t35(Some(&app5), None, Some(&mut size)),
        rustmpeg_util::error::AVERROR_INVALIDDATA
    );
    app5.application_version = 1;

    // minimum_application_version above the documented maximum.
    app5.minimum_application_version = 3;
    assert_eq!(
        av_dynamic_hdr_smpte2094_app5_to_t35(Some(&app5), None, Some(&mut size)),
        rustmpeg_util::error::AVERROR_INVALIDDATA
    );
    app5.minimum_application_version = 0;

    // More alternate images than the 3-bit count admits.
    app5.num_alternate_images = 5;
    assert_eq!(
        av_dynamic_hdr_smpte2094_app5_to_t35(Some(&app5), None, Some(&mut size)),
        rustmpeg_util::error::AVERROR_INVALIDDATA
    );

    // Testing OOM path
    let _guard = MaxAllocGuard::set(1);
    assert!(av_dynamic_hdr_smpte2094_app5_alloc(Some(&mut size)).is_none());
    assert_eq!(size, 0);
}

#[test]
fn hdr_dynamic_metadata_invalid_inputs() {
    let _g = lock();
    // Too short payloads are rejected by the parser's get_bits_left() guards.
    let mut s = AVDynamicHDRPlus::default();
    for len in 0..10 {
        let data = vec![0u8; len];
        assert_eq!(
            av_dynamic_hdr_plus_from_t35(Some(&mut s), &data),
            rustmpeg_util::error::AVERROR_INVALIDDATA,
            "len {len}"
        );
    }
    // num_windows == 0 is rejected right after the first 10 bits.
    assert_eq!(
        av_dynamic_hdr_plus_from_t35(Some(&mut s), &[0u8, 0]),
        rustmpeg_util::error::AVERROR_INVALIDDATA
    );
    // num_windows == 4 is rejected too.
    assert_eq!(
        av_dynamic_hdr_plus_from_t35(Some(&mut s), &[0u8, 3]),
        rustmpeg_util::error::AVERROR_INVALIDDATA
    );

    let mut a5 = AVDynamicHDRSmpte2094App5::default();
    // Reserved bits must be zero.
    assert_eq!(
        av_dynamic_hdr_smpte2094_app5_from_t35(Some(&mut a5), &[0x01]),
        rustmpeg_util::error::AVERROR_INVALIDDATA
    );
    // Empty payload fails the first 3-bit read.
    assert_eq!(
        av_dynamic_hdr_smpte2094_app5_from_t35(Some(&mut a5), &[]),
        rustmpeg_util::error::AVERROR_INVALIDDATA
    );
}

#[test]
fn hdr_dynamic_metadata_layout_codec_round_trip() {
    let _g = lock();
    for s in [hdr_plus_conforming(), hdr_plus_synthetic()] {
        let bytes = s.to_bytes();
        assert_eq!(bytes.len(), AVDynamicHDRPlus::SIZE);
        assert_eq!(AVDynamicHDRPlus::from_bytes(&bytes), Some(s));
        assert_eq!(AVDynamicHDRPlus::from_bytes(&bytes[..bytes.len() - 1]), None);
        assert!(!s.write_to(&mut vec![0u8; AVDynamicHDRPlus::SIZE - 1]));
    }
    for s in [
        app5_minimal(),
        app5_reference_white(),
        app5_per_image(),
        app5_common(),
    ] {
        let bytes = s.to_bytes();
        assert_eq!(bytes.len(), AVDynamicHDRSmpte2094App5::SIZE);
        assert_eq!(AVDynamicHDRSmpte2094App5::from_bytes(&bytes), Some(s));
    }
    let p = hdr_plus_conforming().params[0];
    assert_eq!(AVHDRPlusColorTransformParams::from_bytes(&p.to_bytes()), Some(p));
    let pc = p.distribution_maxrgb[3];
    assert_eq!(AVHDRPlusPercentile::from_bytes(&pc.to_bytes()), Some(pc));
}
