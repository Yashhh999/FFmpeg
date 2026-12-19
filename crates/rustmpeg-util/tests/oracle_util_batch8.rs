//! Oracle batch 8 for the `libavutil/spherical.c`,
//! `mastering_display_metadata.c`, `downmix_info.c` and
//! `film_grain_params.c` ports (release/9.1).
//!
//! Oracle sources (all built from the release/9.1 tree in scratch with the
//! system gcc and an unmodified `libavutil`):
//! * `libavutil/tests/spherical.c`, `tests/mastering_display_metadata.c`,
//!   `tests/downmix_info.c`, `tests/film_grain_params.c` - every printed
//!   observable is asserted here.
//! * A `sizeof`/`offsetof` dump program compiled against the real headers,
//!   giving the exact C ABI layout asserted by the `*_layout_codec` tests.
//!
//! No ffmpeg CLI option routes these metadata helpers through the command
//! line (the CLI carries its own copies of the metadata structs), so the
//! compiled upstream tests and the ABI dump are the oracle.

use std::sync::Mutex;

use rustmpeg_util::downmix_info::*;
use rustmpeg_util::film_grain_params::*;
use rustmpeg_util::frame::{
    av_frame_alloc, av_frame_get_side_data, av_frame_new_side_data, frame_side_data, AVFrame,
};
use rustmpeg_util::mastering_display_metadata::*;
use rustmpeg_util::mem::{av_max_alloc, av_max_alloc_get};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::spherical::*;

/// `av_max_alloc` is process-global (like upstream); serialize every test in
/// this file, exactly like `libavutil/mem.rs` does internally.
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

fn video_frame(format: i32) -> AVFrame {
    let mut frame = av_frame_alloc();
    frame.format = format;
    frame.width = 1920;
    frame.height = 1080;
    frame
}

/// Mutable side-data entry of the given type (C's `av_frame_get_side_data()`
/// returns a non-const pointer; the crate's helper returns a shared view).
fn side_data_mut(frame: &mut AVFrame, type_: i32) -> &mut rustmpeg_util::frame::AVFrameSideData {
    frame
        .side_data
        .iter_mut()
        .find(|sd| sd.type_ == type_)
        .expect("side data")
}

// ---------------------------------------------------------------------------
// libavutil/spherical.c
// ---------------------------------------------------------------------------

#[test]
fn spherical_upstream_test() {
    let _g = lock();
    // Testing av_spherical_alloc()
    let mut size = 0usize;
    let map = av_spherical_alloc(Some(&mut size)).expect("alloc");
    // alloc: OK, size>0=yes, default projection=4
    assert!(size > 0);
    assert_eq!(map.projection, spherical_projection::RECTILINEAR);
    assert_eq!(map.projection, 4);
    assert_eq!(map, AVSphericalMapping::default());
    assert!(av_spherical_alloc(None).is_some());

    // Testing av_spherical_projection_name()
    let expected = [
        (0, "equirectangular"),
        (1, "cubemap"),
        (2, "tiled equirectangular"),
        (3, "half equirectangular"),
        (4, "rectilinear"),
        (5, "fisheye"),
        (6, "parametric immersive"),
        (100, "unknown"),
        (-1, "unknown"),
    ];
    for (projection, name) in expected {
        assert_eq!(av_spherical_projection_name(projection), name);
    }

    // Testing av_spherical_from_name() + round-trip
    for (projection, name) in expected.iter().take(7) {
        assert_eq!(av_spherical_from_name(name), *projection);
        let rt = av_spherical_from_name(av_spherical_projection_name(*projection));
        assert_eq!(rt, *projection);
    }
    assert_eq!(av_spherical_from_name("nonexistent"), -1);
    assert_eq!(av_spherical_from_name(""), -1);
    // av_strstart() is a prefix match: a longer string still matches.
    assert_eq!(av_spherical_from_name("equirectangular extra"), 0);
    // "tiled equirectangular" must not be captured by an earlier entry.
    assert_eq!(av_spherical_from_name("tiled equirectangular x"), 2);
}

#[test]
fn spherical_tile_bounds() {
    let _g = lock();
    // Testing av_spherical_tile_bounds()
    let mut map = av_spherical_alloc(None).expect("alloc");
    map.projection = spherical_projection::EQUIRECTANGULAR_TILE;
    assert_eq!(
        av_spherical_projection_name(map.projection),
        "tiled equirectangular"
    );

    // no bounds (full frame)
    map.bound_left = 0;
    map.bound_top = 0;
    map.bound_right = 0;
    map.bound_bottom = 0;
    assert_eq!(
        av_spherical_tile_bounds(&map, 1920, 1080),
        (0, 0, 0, 0),
        "full frame"
    );

    // quarter tile at top-left (each bound is 0.32 fixed point)
    map.bound_left = 0;
    map.bound_top = 0;
    map.bound_right = u32::MAX / 2;
    map.bound_bottom = u32::MAX / 2;
    assert_eq!(
        av_spherical_tile_bounds(&map, 960, 540),
        (0, 0, 959, 539),
        "quarter top-left"
    );

    // centered tile with equal margins
    map.bound_left = u32::MAX / 4;
    map.bound_top = u32::MAX / 4;
    map.bound_right = u32::MAX / 4;
    map.bound_bottom = u32::MAX / 4;
    assert_eq!(
        av_spherical_tile_bounds(&map, 960, 540),
        (480, 270, 479, 269),
        "centered"
    );
}

#[test]
fn spherical_tile_bounds_differential_sweep() {
    let _g = lock();
    // 930 cases computed by the unmodified C av_spherical_tile_bounds()
    // (release/9.1) over a deterministic grid of sizes and 0.32 bounds,
    // including cases where the unsigned 64-bit math wraps (bottom/right
    // become SIZE_MAX). Cases with a zero denominator (C division by zero,
    // undefined behavior) are excluded by the generator.
    let mut checked = 0usize;
    for line in include_str!("fixtures/spherical_tile_bounds_oracle.txt").lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (input, expected) = line.split_once(" -> ").expect("arrow");
        let v: Vec<u64> = input.split_whitespace().map(|s| s.parse().unwrap()).collect();
        let e: Vec<u64> = expected.split_whitespace().map(|s| s.parse().unwrap()).collect();
        let map = AVSphericalMapping {
            bound_left: v[2] as u32,
            bound_top: v[3] as u32,
            bound_right: v[4] as u32,
            bound_bottom: v[5] as u32,
            ..Default::default()
        };
        assert_eq!(
            av_spherical_tile_bounds(&map, v[0] as usize, v[1] as usize),
            (e[0] as usize, e[1] as usize, e[2] as usize, e[3] as usize),
            "case {line}"
        );
        checked += 1;
    }
    assert_eq!(checked, 930);
}

#[test]
fn spherical_layout_codec() {
    let _g = lock();
    // ABI dump from the C headers: sizeof(AVSphericalMapping) = 36 with
    // projection 0, yaw 4, pitch 8, roll 12, bound_left 16, bound_top 20,
    // bound_right 24, bound_bottom 28, padding 32.
    assert_eq!(AVSphericalMapping::SIZE, 36);
    assert_eq!(std::mem::offset_of!(AVSphericalMapping, projection), 0);
    assert_eq!(std::mem::offset_of!(AVSphericalMapping, yaw), 4);
    assert_eq!(std::mem::offset_of!(AVSphericalMapping, pitch), 8);
    assert_eq!(std::mem::offset_of!(AVSphericalMapping, roll), 12);
    assert_eq!(std::mem::offset_of!(AVSphericalMapping, bound_left), 16);
    assert_eq!(std::mem::offset_of!(AVSphericalMapping, bound_top), 20);
    assert_eq!(std::mem::offset_of!(AVSphericalMapping, bound_right), 24);
    assert_eq!(std::mem::offset_of!(AVSphericalMapping, bound_bottom), 28);
    assert_eq!(std::mem::offset_of!(AVSphericalMapping, padding), 32);

    let map = AVSphericalMapping {
        projection: 2,
        yaw: -1,
        pitch: 0x7fff_ffff,
        roll: i32::MIN,
        bound_left: 1,
        bound_top: u32::MAX,
        bound_right: 0x1234_5678,
        bound_bottom: 0x8000_0000,
        padding: 42,
    };
    let bytes = map.to_bytes();
    assert_eq!(bytes.len(), 36);
    assert_eq!(AVSphericalMapping::from_bytes(&bytes), Some(map));
    assert_eq!(AVSphericalMapping::from_bytes(&bytes[..35]), None);
    assert_eq!(AVSphericalMapping::from_bytes(&bytes[..36]), Some(map));
    // Excess bytes are ignored (the payload is a prefix view).
    let mut longer = bytes.clone();
    longer.extend_from_slice(&[0xAA; 8]);
    assert_eq!(AVSphericalMapping::from_bytes(&longer), Some(map));
}

// ---------------------------------------------------------------------------
// libavutil/mastering_display_metadata.c
// ---------------------------------------------------------------------------

#[test]
fn mastering_display_metadata_upstream_test() {
    let _g = lock();
    // Testing av_mastering_display_metadata_alloc()
    let mdm = av_mastering_display_metadata_alloc().expect("alloc");
    for i in 0..3 {
        for j in 0..2 {
            assert_eq!(mdm.display_primaries[i][j], AVRational::new(0, 1));
        }
    }
    assert_eq!(mdm.white_point[0], AVRational::new(0, 1));
    assert_eq!(mdm.white_point[1], AVRational::new(0, 1));
    assert_eq!(mdm.min_luminance, AVRational::new(0, 1));
    assert_eq!(mdm.max_luminance, AVRational::new(0, 1));
    assert_eq!(mdm.has_primaries, 0);
    assert_eq!(mdm.has_luminance, 0);

    // Testing av_mastering_display_metadata_alloc_size()
    let mut size = 0usize;
    let mdm = av_mastering_display_metadata_alloc_size(Some(&mut size)).expect("alloc_size");
    assert!(size > 0);
    assert_eq!(mdm.display_primaries[0][0], AVRational::new(0, 1));

    // Testing write/read back
    let mut mdm = av_mastering_display_metadata_alloc().expect("alloc");
    mdm.display_primaries[0][0] = AVRational::new(34000, 50000);
    mdm.display_primaries[0][1] = AVRational::new(16000, 50000);
    mdm.white_point[0] = AVRational::new(15635, 50000);
    mdm.white_point[1] = AVRational::new(16450, 50000);
    mdm.min_luminance = AVRational::new(50, 10000);
    mdm.max_luminance = AVRational::new(10000000, 10000);
    mdm.has_primaries = 1;
    mdm.has_luminance = 1;
    assert_eq!(mdm.display_primaries[0][0], AVRational::new(34000, 50000));
    assert_eq!(mdm.display_primaries[0][1], AVRational::new(16000, 50000));
    assert_eq!(mdm.white_point[0], AVRational::new(15635, 50000));
    assert_eq!(mdm.white_point[1], AVRational::new(16450, 50000));
    assert_eq!(mdm.min_luminance, AVRational::new(50, 10000));
    assert_eq!(mdm.max_luminance, AVRational::new(10000000, 10000));

    // Testing av_mastering_display_metadata_create_side_data()
    let mut frame = av_frame_alloc();
    let side_data = av_mastering_display_metadata_create_side_data(&mut frame).expect("side_data");
    assert_eq!(
        side_data.type_,
        frame_side_data::MASTERING_DISPLAY_METADATA
    );
    let mdm = AVMasteringDisplayMetadata::from_bytes(side_data.data()).expect("payload");
    assert_eq!(mdm.display_primaries[0][0], AVRational::new(0, 1));
    assert_eq!(mdm, AVMasteringDisplayMetadata::default());

    // Testing av_content_light_metadata_alloc()
    let clm = av_content_light_metadata_alloc(Some(&mut size)).expect("content alloc");
    assert!(size > 0);
    assert_eq!(clm.max_cll, 0);
    assert_eq!(clm.max_fall, 0);
    let mut clm = clm;
    clm.max_cll = 1000;
    clm.max_fall = 400;
    assert_eq!(clm.max_cll, 1000);
    assert_eq!(clm.max_fall, 400);

    // Testing av_content_light_metadata_create_side_data()
    let mut frame = av_frame_alloc();
    let side_data =
        av_content_light_metadata_create_side_data(&mut frame).expect("content side_data");
    assert_eq!(side_data.type_, frame_side_data::CONTENT_LIGHT_LEVEL);
    let clm = AVContentLightMetadata::from_bytes(side_data.data()).expect("payload");
    assert_eq!(clm.max_cll, 0);
}

#[test]
fn mastering_display_metadata_oom() {
    let _g = lock();
    // Testing OOM paths: av_max_alloc(1) makes every av_mallocz fail.
    let _limit = MaxAllocGuard::set(1);
    assert!(av_mastering_display_metadata_alloc().is_none());
    let mut size = 123usize;
    assert!(av_mastering_display_metadata_alloc_size(Some(&mut size)).is_none());
    assert_eq!(size, 0, "size is zeroed on allocation failure");
    assert!(av_content_light_metadata_alloc(Some(&mut size)).is_none());
    assert_eq!(size, 0);

    let mut frame = av_frame_alloc();
    assert!(av_mastering_display_metadata_create_side_data(&mut frame).is_none());
    assert!(av_content_light_metadata_create_side_data(&mut frame).is_none());
    assert!(frame.side_data.is_empty());
}

#[test]
fn mastering_display_layout_codec() {
    let _g = lock();
    // ABI dump: sizeof = 88, primaries 0, white_point 48, min_luminance 64,
    // max_luminance 72, has_primaries 80, has_luminance 84.
    assert_eq!(AVMasteringDisplayMetadata::SIZE, 88);
    assert_eq!(std::mem::offset_of!(AVMasteringDisplayMetadata, display_primaries), 0);
    assert_eq!(std::mem::offset_of!(AVMasteringDisplayMetadata, white_point), 48);
    assert_eq!(std::mem::offset_of!(AVMasteringDisplayMetadata, min_luminance), 64);
    assert_eq!(std::mem::offset_of!(AVMasteringDisplayMetadata, max_luminance), 72);
    assert_eq!(std::mem::offset_of!(AVMasteringDisplayMetadata, has_primaries), 80);
    assert_eq!(std::mem::offset_of!(AVMasteringDisplayMetadata, has_luminance), 84);

    let mut m = AVMasteringDisplayMetadata::default();
    for i in 0..3 {
        for j in 0..2 {
            m.display_primaries[i][j] = AVRational::new(i as i32 * 2 + j as i32 + 1, 50000);
        }
    }
    m.white_point = [AVRational::new(15635, 50000), AVRational::new(16450, 50000)];
    m.min_luminance = AVRational::new(50, 10000);
    m.max_luminance = AVRational::new(10000000, 10000);
    m.has_primaries = 1;
    m.has_luminance = 1;
    let bytes = m.to_bytes();
    assert_eq!(bytes.len(), 88);
    assert_eq!(AVMasteringDisplayMetadata::from_bytes(&bytes), Some(m));
    assert_eq!(AVMasteringDisplayMetadata::from_bytes(&bytes[..87]), None);

    // ABI dump: sizeof = 8, MaxCLL 0, MaxFALL 4.
    assert_eq!(AVContentLightMetadata::SIZE, 8);
    assert_eq!(std::mem::offset_of!(AVContentLightMetadata, max_cll), 0);
    assert_eq!(std::mem::offset_of!(AVContentLightMetadata, max_fall), 4);
    let c = AVContentLightMetadata {
        max_cll: 1000,
        max_fall: u32::MAX,
    };
    let bytes = c.to_bytes();
    assert_eq!(AVContentLightMetadata::from_bytes(&bytes), Some(c));
    assert_eq!(AVContentLightMetadata::from_bytes(&bytes[..7]), None);
}

// ---------------------------------------------------------------------------
// libavutil/downmix_info.c
// ---------------------------------------------------------------------------

#[test]
fn downmix_info_upstream_test() {
    let _g = lock();
    // Testing av_downmix_info_update_side_data()
    let mut frame = av_frame_alloc();
    let side_data = av_downmix_info_update_side_data(&mut frame).expect("create");

    // defaults: everything zeroed
    let info = AVDownmixInfo::from_bytes(side_data.data()).expect("payload");
    assert_eq!(
        info,
        AVDownmixInfo {
            preferred_downmix_type: 0,
            center_mix_level: 0.0,
            center_mix_level_ltrt: 0.0,
            surround_mix_level: 0.0,
            surround_mix_level_ltrt: 0.0,
            lfe_mix_level: 0.0,
        }
    );

    // write: the mix levels are absolute scale factors.
    let info = AVDownmixInfo {
        preferred_downmix_type: downmix_type::LTRT,
        center_mix_level: 0.5,
        center_mix_level_ltrt: 0.625,
        surround_mix_level: 0.25,
        surround_mix_level_ltrt: 0.375,
        lfe_mix_level: 0.125,
    };
    info.write_to(side_data.buf.make_mut());
    let side_data = av_frame_get_side_data(&frame, frame_side_data::DOWNMIX_INFO).expect("entry");
    assert_eq!(AVDownmixInfo::from_bytes(side_data.data()), Some(info));

    // Second call must reuse the existing side data (same buffer, values
    // kept): the C test prints same_pointer=yes.
    let payload_ptr = side_data.buf.data_ptr();
    let info2 = av_downmix_info_update_side_data(&mut frame).expect("reuse");
    assert_eq!(info2.buf.data_ptr(), payload_ptr, "same pointer");
    assert_eq!(info2.type_, frame_side_data::DOWNMIX_INFO);
    let info2 = AVDownmixInfo::from_bytes(info2.data()).expect("payload");
    assert_eq!(info2.preferred_downmix_type, downmix_type::LTRT);
    assert_eq!(info2.center_mix_level, 0.5);
    assert_eq!(frame.side_data.len(), 1, "no second entry");
}

#[test]
fn downmix_info_oom() {
    let _g = lock();
    // Testing OOM path: av_max_alloc(1) forces av_frame_new_side_data to fail.
    let mut frame = av_frame_alloc();
    let _limit = MaxAllocGuard::set(1);
    assert!(av_downmix_info_update_side_data(&mut frame).is_none());
    assert!(frame.side_data.is_empty());
}

#[test]
fn downmix_matrix_alloc() {
    let _g = lock();
    // ABI dump: sizeof(AVDownmixMatrix) = 24 and the trailing coefficient
    // array starts at offset 24 (offsetof(struct { AVDownmixMatrix p;
    // AVDownmixCoeff b; }, b) with a 64-bit size_t).
    assert_eq!(std::mem::size_of::<usize>(), 8);
    assert_eq!(AV_DOWNMIX_MATRIX_COEFFS_OFFSET, 24);

    let mut size = 0usize;
    let mut m = av_downmix_matrix_alloc(downmix_type::LORO, 6, Some(&mut size)).expect("matrix");
    assert_eq!(m.downmix_type, downmix_type::LORO);
    assert_eq!(m.in_ch_count, 6);
    assert_eq!(m.nb_coeffs, 12);
    assert_eq!(m.coeffs_offset, 24);
    assert_eq!(size, 24 + 12 * 8);
    assert_eq!(m.size(), size);
    assert_eq!(m.coeffs.len(), 12);
    assert!(m.coeffs.iter().all(|&c| c == 0.0));

    // av_downmix_matrix_coeff(): index = in + in_ch_count * out.
    *m.coeff_mut(1, 2).expect("coeff") = 0.5;
    assert_eq!(m.coeff(1, 2), Some(0.5));
    assert_eq!(m.coeffs[2 + 6 * 1], 0.5);
    assert_eq!(m.coeff(0, 2), Some(0.0));
    assert_eq!(m.coeff(1, 0), Some(0.0));
    assert_eq!(m.coeff(2, 0), None, "out of range");
    assert_eq!(m.coeff(2, 6), None, "in out of range");
    assert_eq!(m.coeff(1, 2), Some(0.5));

    // Every valid type: UNKNOWN has no output channels.
    let m = av_downmix_matrix_alloc(downmix_type::UNKNOWN, 6, Some(&mut size)).expect("matrix");
    assert_eq!(m.nb_coeffs, 0);
    assert_eq!(size, 24);
    for t in [
        downmix_type::LORO,
        downmix_type::LTRT,
        downmix_type::DPLII,
    ] {
        let m = av_downmix_matrix_alloc(t, 6, None).expect("matrix");
        assert_eq!(m.nb_coeffs, 12);
    }

    // out_size untouched on failure.
    let mut untouched = 777usize;
    assert!(av_downmix_matrix_alloc(downmix_type::NB, 6, Some(&mut untouched)).is_none());
    assert_eq!(untouched, 777);
    assert!(av_downmix_matrix_alloc(-1, 6, None).is_none());
    assert!(av_downmix_matrix_alloc(downmix_type::LORO, 65, None).is_none());
    assert!(av_downmix_matrix_alloc(downmix_type::LORO, -1, None).is_none());
    // MAX_CHANNELS itself is allowed.
    let m = av_downmix_matrix_alloc(downmix_type::LORO, 64, None).expect("64 channels");
    assert_eq!(m.nb_coeffs, 128);

    // Allocation failure through av_max_alloc.
    let _limit = MaxAllocGuard::set(1);
    assert!(av_downmix_matrix_alloc(downmix_type::LORO, 6, None).is_none());
}

#[test]
fn downmix_info_layout_codec() {
    let _g = lock();
    // ABI dump: sizeof = 48, type 0, doubles at 8, 16, 24, 32, 40.
    assert_eq!(AVDownmixInfo::SIZE, 48);
    assert_eq!(std::mem::offset_of!(AVDownmixInfo, preferred_downmix_type), 0);
    assert_eq!(std::mem::offset_of!(AVDownmixInfo, center_mix_level), 8);
    assert_eq!(std::mem::offset_of!(AVDownmixInfo, center_mix_level_ltrt), 16);
    assert_eq!(std::mem::offset_of!(AVDownmixInfo, surround_mix_level), 24);
    assert_eq!(std::mem::offset_of!(AVDownmixInfo, surround_mix_level_ltrt), 32);
    assert_eq!(std::mem::offset_of!(AVDownmixInfo, lfe_mix_level), 40);

    let info = AVDownmixInfo {
        preferred_downmix_type: downmix_type::DPLII,
        center_mix_level: -1.5,
        center_mix_level_ltrt: f64::MIN_POSITIVE,
        surround_mix_level: 1.0 / 3.0,
        surround_mix_level_ltrt: -0.0,
        lfe_mix_level: f64::MAX,
    };
    let bytes = info.to_bytes();
    assert_eq!(bytes.len(), 48);
    assert_eq!(AVDownmixInfo::from_bytes(&bytes), Some(info));
    assert_eq!(AVDownmixInfo::from_bytes(&bytes[..47]), None);
}

// ---------------------------------------------------------------------------
// libavutil/film_grain_params.c
// ---------------------------------------------------------------------------

fn add_grain(
    frame: &mut AVFrame,
    type_: i32,
    width: i32,
    height: i32,
    sub_x: i32,
    sub_y: i32,
    bd_luma: i32,
    bd_chroma: i32,
) -> AVFilmGrainParams {
    let params = AVFilmGrainParams {
        type_,
        width,
        height,
        subsampling_x: sub_x,
        subsampling_y: sub_y,
        bit_depth_luma: bd_luma,
        bit_depth_chroma: bd_chroma,
        ..Default::default()
    };
    let side_data = av_frame_new_side_data(
        frame,
        frame_side_data::FILM_GRAIN_PARAMS,
        AVFilmGrainParams::SIZE,
    )
    .expect("side data");
    assert!(params.write_to(side_data.buf.make_mut()));
    params
}

#[test]
fn film_grain_params_upstream_test() {
    let _g = lock();
    // Testing av_film_grain_params_alloc()
    let mut size = 0usize;
    assert!(av_film_grain_params_alloc(Some(&mut size)).is_some());
    assert!(size > 0);
    assert!(av_film_grain_params_alloc(None).is_some());

    // Testing av_film_grain_params_create_side_data()
    let mut frame = av_frame_alloc();
    let side_data = av_film_grain_params_create_side_data(&mut frame).expect("create");
    assert_eq!(side_data.type_, frame_side_data::FILM_GRAIN_PARAMS);
    let fgp = AVFilmGrainParams::from_bytes(side_data.data()).expect("payload");
    assert_eq!(
        (
            fgp.color_range,
            fgp.color_primaries,
            fgp.color_trc,
            fgp.color_space
        ),
        (0, 2, 2, 2),
        "defaults: range=0 pri=2 trc=2 space=2"
    );
    assert_eq!(fgp.type_, film_grain_type::NONE);
    assert_eq!(fgp.seed, 0);
    assert_eq!(fgp.codec, AVFilmGrainCodecParams::Aom(AVFilmGrainAOMParams::default()));

    // Testing av_film_grain_params_select()
    // invalid format
    let mut frame = av_frame_alloc();
    frame.format = -1;
    assert!(av_film_grain_params_select(&frame).is_none());

    // no side data
    let frame = video_frame(AV_PIX_FMT_YUV420P);
    assert!(av_film_grain_params_select(&frame).is_none());

    // NONE type - skipped
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, film_grain_type::NONE, 0, 0, 1, 1, 0, 0);
    assert!(av_film_grain_params_select(&frame).is_none());

    // AV1 exact subsampling match (YUV420P: sub 1,1)
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, film_grain_type::AV1, 0, 0, 1, 1, 0, 0);
    assert!(av_film_grain_params_select(&frame).is_some(), "AV1 match");

    // AV1 subsampling mismatch
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, film_grain_type::AV1, 0, 0, 0, 0, 0, 0);
    assert!(av_film_grain_params_select(&frame).is_none(), "AV1 sub mismatch");

    // H274 exact match
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, film_grain_type::H274, 0, 0, 1, 1, 0, 0);
    assert!(av_film_grain_params_select(&frame).is_some(), "H274 match");

    // H274 lower subsampling OK (grain sub 0,0 < YUV420P sub 1,1)
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, film_grain_type::H274, 0, 0, 0, 0, 0, 0);
    assert!(av_film_grain_params_select(&frame).is_some(), "H274 lower sub");

    // H274 higher subsampling fails (grain sub 1,1 > YUV444P sub 0,0)
    let mut frame = video_frame(AV_PIX_FMT_YUV444P);
    add_grain(&mut frame, film_grain_type::H274, 0, 0, 1, 1, 0, 0);
    assert!(av_film_grain_params_select(&frame).is_none(), "H274 higher sub");

    // width too large
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, film_grain_type::AV1, 3840, 0, 1, 1, 0, 0);
    assert!(av_film_grain_params_select(&frame).is_none());

    // height too large
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, film_grain_type::AV1, 0, 2160, 1, 1, 0, 0);
    assert!(av_film_grain_params_select(&frame).is_none());

    // width/height = 0 (unspecified) - passes
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, film_grain_type::AV1, 0, 0, 1, 1, 0, 0);
    assert!(av_film_grain_params_select(&frame).is_some(), "size unspecified");

    // bit_depth_luma mismatch (grain=10, YUV420P=8)
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, film_grain_type::AV1, 0, 0, 1, 1, 10, 0);
    assert!(av_film_grain_params_select(&frame).is_none(), "bd_luma mismatch");

    // bit_depth_chroma mismatch (grain=10, YUV420P=8)
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, film_grain_type::AV1, 0, 0, 1, 1, 0, 10);
    assert!(av_film_grain_params_select(&frame).is_none(), "bd_chroma mismatch");

    // bit_depth = 0 (unspecified) - passes
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, film_grain_type::AV1, 0, 0, 1, 1, 0, 0);
    assert!(av_film_grain_params_select(&frame).is_some(), "bd unspecified");

    // bit_depth exact match (grain=8, YUV420P=8)
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, film_grain_type::AV1, 0, 0, 1, 1, 8, 8);
    assert!(av_film_grain_params_select(&frame).is_some(), "bd exact match");

    // color_range mismatch
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    frame.color_range = 1; // AVCOL_RANGE_MPEG
    let fgp = add_grain(&mut frame, film_grain_type::AV1, 0, 0, 1, 1, 0, 0);
    let mut fgp = fgp;
    fgp.color_range = 2; // AVCOL_RANGE_JPEG
    assert_eq!(frame.side_data.len(), 1);
    let sd = side_data_mut(&mut frame, frame_side_data::FILM_GRAIN_PARAMS);
    assert!(fgp.write_to(sd.buf.make_mut()));
    assert!(av_film_grain_params_select(&frame).is_none(), "color_range mismatch");

    // color_primaries mismatch
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    frame.color_primaries = 1; // AVCOL_PRI_BT709
    let mut fgp = add_grain(&mut frame, film_grain_type::AV1, 0, 0, 1, 1, 0, 0);
    fgp.color_primaries = 4; // AVCOL_PRI_BT470M
    let sd = side_data_mut(&mut frame, frame_side_data::FILM_GRAIN_PARAMS);
    assert!(fgp.write_to(sd.buf.make_mut()));
    assert!(av_film_grain_params_select(&frame).is_none(), "color_primaries mismatch");

    // color_trc mismatch
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    frame.color_trc = 1; // AVCOL_TRC_BT709
    let mut fgp = add_grain(&mut frame, film_grain_type::AV1, 0, 0, 1, 1, 0, 0);
    fgp.color_trc = 4; // AVCOL_TRC_GAMMA22
    let sd = side_data_mut(&mut frame, frame_side_data::FILM_GRAIN_PARAMS);
    assert!(fgp.write_to(sd.buf.make_mut()));
    assert!(av_film_grain_params_select(&frame).is_none(), "color_trc mismatch");

    // color_space mismatch
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    frame.colorspace = 1; // AVCOL_SPC_BT709
    let mut fgp = add_grain(&mut frame, film_grain_type::AV1, 0, 0, 1, 1, 0, 0);
    fgp.color_space = 5; // AVCOL_SPC_BT470BG
    let sd = side_data_mut(&mut frame, frame_side_data::FILM_GRAIN_PARAMS);
    assert!(fgp.write_to(sd.buf.make_mut()));
    assert!(av_film_grain_params_select(&frame).is_none(), "color_space mismatch");

    // color properties UNSPECIFIED - passes
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, film_grain_type::AV1, 0, 0, 1, 1, 0, 0);
    assert!(av_film_grain_params_select(&frame).is_some(), "color unspecified");

    // multiple entries - best selection by size
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, film_grain_type::AV1, 640, 480, 1, 1, 0, 0);
    add_grain(&mut frame, film_grain_type::AV1, 1280, 720, 1, 1, 0, 0);
    add_grain(&mut frame, film_grain_type::AV1, 1000, 1080, 1, 1, 0, 0);
    let sel = av_film_grain_params_select(&frame).expect("best");
    assert_eq!((sel.width, sel.height), (1000, 1080), "best selection");

    // No `default:` in the C switch: an unknown type skips the subsampling
    // checks entirely.
    let mut frame = video_frame(AV_PIX_FMT_YUV420P);
    add_grain(&mut frame, 99, 0, 0, 0, 0, 0, 0);
    assert!(av_film_grain_params_select(&frame).is_some(), "unknown type");
}

#[test]
fn film_grain_params_alloc_oom() {
    let _g = lock();
    let _limit = MaxAllocGuard::set(1);
    let mut size = 123usize;
    assert!(av_film_grain_params_alloc(Some(&mut size)).is_none());
    assert_eq!(size, 0);
    let mut frame = av_frame_alloc();
    assert!(av_film_grain_params_create_side_data(&mut frame).is_none());
    assert!(frame.side_data.is_empty());
}

#[test]
fn film_grain_layout_codec() {
    let _g = lock();
    // ABI dump: sizeof(AVFilmGrainAOMParams) = 208.
    assert_eq!(AVFilmGrainAOMParams::SIZE, 208);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, num_y_points), 0);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, y_points), 4);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, chroma_scaling_from_luma), 32);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, num_uv_points), 36);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, uv_points), 44);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, scaling_shift), 84);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, ar_coeff_lag), 88);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, ar_coeffs_y), 92);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, ar_coeffs_uv), 116);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, ar_coeff_shift), 168);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, grain_scale_shift), 172);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, uv_mult), 176);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, uv_mult_luma), 184);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, uv_offset), 192);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, overlap_flag), 200);
    assert_eq!(std::mem::offset_of!(AVFilmGrainAOMParams, limit_output_range), 204);

    // ABI dump: sizeof(AVFilmGrainH274Params) = 10788.
    assert_eq!(AVFilmGrainH274Params::SIZE, 10788);
    assert_eq!(std::mem::offset_of!(AVFilmGrainH274Params, model_id), 0);
    assert_eq!(std::mem::offset_of!(AVFilmGrainH274Params, blending_mode_id), 4);
    assert_eq!(std::mem::offset_of!(AVFilmGrainH274Params, log2_scale_factor), 8);
    assert_eq!(std::mem::offset_of!(AVFilmGrainH274Params, component_model_present), 12);
    assert_eq!(std::mem::offset_of!(AVFilmGrainH274Params, num_intensity_intervals), 24);
    assert_eq!(std::mem::offset_of!(AVFilmGrainH274Params, num_model_values), 30);
    assert_eq!(
        std::mem::offset_of!(AVFilmGrainH274Params, intensity_interval_lower_bound),
        33
    );
    assert_eq!(
        std::mem::offset_of!(AVFilmGrainH274Params, intensity_interval_upper_bound),
        801
    );
    assert_eq!(std::mem::offset_of!(AVFilmGrainH274Params, comp_model_value), 1570);

    // ABI dump: sizeof(AVFilmGrainParams) = 10848, header fields at
    // 0, 8, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52 and the union at 56.
    assert_eq!(AVFilmGrainParams::SIZE, 10848);

    let aom = AVFilmGrainAOMParams {
        num_y_points: 3,
        y_points: std::array::from_fn(|i| [i as u8, 200 - i as u8]),
        chroma_scaling_from_luma: 1,
        num_uv_points: [2, 4],
        uv_points: std::array::from_fn(|a| std::array::from_fn(|b| [a as u8 * 10 + b as u8, 111])),
        scaling_shift: 10,
        ar_coeff_lag: 2,
        ar_coeffs_y: std::array::from_fn(|i| (i as i8).wrapping_mul(3).wrapping_sub(9)),
        ar_coeffs_uv: std::array::from_fn(|a| std::array::from_fn(|b| (a as i8) * 30 + b as i8 - 60)),
        ar_coeff_shift: 7,
        grain_scale_shift: 9,
        uv_mult: [-3, 5],
        uv_mult_luma: [7, -11],
        uv_offset: [-128, 255],
        overlap_flag: 1,
        limit_output_range: 1,
    };
    let bytes = aom.to_bytes();
    assert_eq!(bytes.len(), 208);
    assert_eq!(AVFilmGrainAOMParams::from_bytes(&bytes), Some(aom));
    assert_eq!(AVFilmGrainAOMParams::from_bytes(&bytes[..207]), None);

    let h274 = AVFilmGrainH274Params {
        model_id: 1,
        blending_mode_id: 1,
        log2_scale_factor: 5,
        component_model_present: [1, 0, 1],
        num_intensity_intervals: [4, 5, 6],
        num_model_values: [3, 2, 1],
        intensity_interval_lower_bound: std::array::from_fn(|c| {
            std::array::from_fn(|i| (i as u8).wrapping_add(c as u8))
        }),
        intensity_interval_upper_bound: std::array::from_fn(|c| {
            std::array::from_fn(|i| 255u8.wrapping_sub((i as u8).wrapping_add(c as u8)))
        }),
        comp_model_value: std::array::from_fn(|c| {
            std::array::from_fn(|iv| {
                std::array::from_fn(|mv| (((c * 256 + iv) * 6 + mv) as i16).wrapping_sub(1000))
            })
        }),
    };
    let bytes = h274.to_bytes();
    assert_eq!(bytes.len(), 10788);
    assert_eq!(AVFilmGrainH274Params::from_bytes(&bytes), Some(h274));
    assert_eq!(AVFilmGrainH274Params::from_bytes(&bytes[..10787]), None);

    // Header layout is exercised through the exact native-endian offsets.
    let params = AVFilmGrainParams {
        type_: film_grain_type::H274,
        seed: 0x1122_3344_5566_7788,
        width: 0x0102_0304,
        height: 0x0506_0708,
        subsampling_x: 1,
        subsampling_y: 1,
        color_range: 1,
        color_primaries: 9,
        color_trc: 16,
        color_space: 9,
        bit_depth_luma: 10,
        bit_depth_chroma: 10,
        codec: AVFilmGrainCodecParams::H274(h274),
    };
    let bytes = params.to_bytes();
    assert_eq!(bytes.len(), 10848);
    let rd_i32 = |o: usize| i32::from_ne_bytes(bytes[o..o + 4].try_into().unwrap());
    let rd_u64 = |o: usize| u64::from_ne_bytes(bytes[o..o + 8].try_into().unwrap());
    assert_eq!(rd_i32(0), film_grain_type::H274);
    assert_eq!(rd_u64(8), 0x1122_3344_5566_7788);
    assert_eq!(rd_i32(16), 0x0102_0304);
    assert_eq!(rd_i32(20), 0x0506_0708);
    assert_eq!(rd_i32(24), 1);
    assert_eq!(rd_i32(28), 1);
    assert_eq!(rd_i32(32), 1);
    assert_eq!(rd_i32(36), 9);
    assert_eq!(rd_i32(40), 16);
    assert_eq!(rd_i32(44), 9);
    assert_eq!(rd_i32(48), 10);
    assert_eq!(rd_i32(52), 10);
    // union at 56: H274 model_id at 56, blending_mode_id at 60.
    assert_eq!(rd_i32(56), 1);
    assert_eq!(rd_i32(60), 1);
    assert_eq!(AVFilmGrainParams::from_bytes(&bytes), Some(params));
    assert_eq!(AVFilmGrainParams::from_bytes(&bytes[..10847]), None);

    // AOM union member round trip.
    let params = AVFilmGrainParams {
        type_: film_grain_type::AV1,
        codec: AVFilmGrainCodecParams::Aom(aom),
        ..Default::default()
    };
    let bytes = params.to_bytes();
    assert_eq!(
        i32::from_ne_bytes(bytes[56..60].try_into().unwrap()),
        aom.num_y_points
    );
    assert_eq!(AVFilmGrainParams::from_bytes(&bytes), Some(params));
}
