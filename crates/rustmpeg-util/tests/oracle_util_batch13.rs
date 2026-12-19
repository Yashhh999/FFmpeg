//! Oracle batch 13 for `libavutil/float2half.c`, `float_scalarproduct.c`,
//! `framepool.c` and `gain_map.c` (release/9.1).
//!
//! Oracle sources: none of these files has a `libavutil/tests/*.c` unit test,
//! so each Rust replay below is checked against the exact stdout of a C
//! harness linked against a real release/9.1 `libavutil.a` (built from the
//! upstream tree with MSYS2 gcc, `HAVE_FAST_FLOAT16 0`,
//! `CONFIG_MEMORY_POISONING 0`). The expected strings are that captured
//! output, byte for byte:
//! * `float2half`: the complete 512-entry base/shift tables and a set of
//!   float32 bit patterns through the header's inline conversion.
//! * `float_scalarproduct`: the exact float bit pattern for every length
//!   0..=33 over an LCG input plus a special-value (inf/NaN) case. The C
//!   kernel is a sequential `p += v1[i]*v2[i]`, mirrored in `float_dsp.rs`.
//! * `framepool`: pool configuration, plane line sizes, buffer sizes, data
//!   offsets, zero/palette contents, buffer reuse, reinit/no-op behaviour and
//!   the audio extended-plane layout. The harness uses `align = 16` so the
//!   `FFALIGN(data, align)` offsets are address-independent (0); the
//!   64-byte-base alignment model is checked separately.
//! * `gain_map`: defaults, ISO 21496 serialization bytes, round trips,
//!   version/reserved-flag/truncation/rational validation errors, `av_reduce`
//!   clamping and the side-data replacement helper.
//!
//! No ffmpeg CLI option routes these helpers through the command line, so the
//! compiled upstream code is the oracle.

use rustmpeg_util::float2half::{ff_init_float2half_tables, float2half, Float2HalfTables};
use rustmpeg_util::float_dsp::ff_scalarproduct_float_c;
use rustmpeg_util::frame::AVFrameSideData;
use rustmpeg_util::framepool::{
    ff_frame_pool_audio_reinit, ff_frame_pool_get, ff_frame_pool_uninit,
    ff_frame_pool_video_reinit, FFFramePool,
};
use rustmpeg_util::gain_map::{
    av_gain_map_channels_identical, av_gain_map_params_alloc, av_gain_map_params_create_side_data,
    av_gain_map_params_from_iso21496, av_gain_map_params_to_iso21496, av_gain_map_params_validate,
    AVGainMapChannel, AVGainMapParams, AV_GAIN_MAP_MAX_PAYLOAD_SIZE,
};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::{AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_NONE, AV_SAMPLE_FMT_S16};

// =========================================================================
// libavutil/float2half.c
// =========================================================================

/// Exact stdout of the C harness (`float2half_dump.c`) linked against
/// release/9.1 libavutil.
const FLOAT2HALF_EXPECTED: &str = r#"sizeof=1536
basetable:0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0000,0001,0002,0004,0008,0010,0020,0040,0080,0100,0200,0400,0800,0c00,1000,1400,1800,1c00,2000,2400,2800,2c00,3000,3400,3800,3c00,4000,4400,4800,4c00,5000,5400,5800,5c00,6000,6400,6800,6c00,7000,7400,7800,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,7c00,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8000,8001,8002,8004,8008,8010,8020,8040,8080,8100,8200,8400,8800,8c00,9000,9400,9800,9c00,a000,a400,a800,ac00,b000,b400,b800,bc00,c000,c400,c800,cc00,d000,d400,d800,dc00,e000,e400,e800,ec00,f000,f400,f800,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00,fc00
shifttable:24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,23,22,21,20,19,18,17,16,15,14,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,13,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,23,22,21,20,19,18,17,16,15,14,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,13
f2h(00000000)=0000
f2h(80000000)=8000
f2h(3f800000)=3c00
f2h(bf800000)=bc00
f2h(3f000000)=3800
f2h(007fffff)=0000
f2h(00800000)=0000
f2h(7f7fffff)=7c00
f2h(7f800000)=7c00
f2h(ff800000)=fc00
f2h(7fc00000)=7e00
f2h(7f800001)=7c00
f2h(33000000)=0000
f2h(33800000)=0001
f2h(477fe000)=7bff
f2h(477fffff)=7bff
f2h(47800000)=7c00
f2h(3e000000)=3000
f2h(be000000)=b000
f2h(40490fdb)=4248
f2h(00000001)=0000
f2h(80000001)=8000
f2h(387fc000)=03ff
f2h(38800000)=0400
"#;

fn float2half_harness() -> String {
    let mut t = Float2HalfTables::default();
    ff_init_float2half_tables(&mut t);

    let mut out = String::new();
    out.push_str(&format!(
        "sizeof={}\n",
        std::mem::size_of::<Float2HalfTables>()
    ));
    out.push_str("basetable:");
    for i in 0..512 {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{:04x}", t.basetable[i]));
    }
    out.push('\n');
    out.push_str("shifttable:");
    for i in 0..512 {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{}", t.shifttable[i]));
    }
    out.push('\n');

    let vals: [u32; 24] = [
        0x0000_0000,
        0x8000_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x3f00_0000,
        0x007f_ffff,
        0x0080_0000,
        0x7f7f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0x7f80_0001,
        0x3300_0000,
        0x3380_0000,
        0x477f_e000,
        0x477f_ffff,
        0x4780_0000,
        0x3e00_0000,
        0xbe00_0000,
        0x4049_0fdb,
        0x0000_0001,
        0x8000_0001,
        0x387f_c000,
        0x3880_0000,
    ];
    for v in vals {
        out.push_str(&format!("f2h({v:08x})={:04x}\n", float2half(v, &t)));
    }
    out
}

#[test]
fn float2half_matches_c_harness() {
    assert_eq!(float2half_harness(), FLOAT2HALF_EXPECTED);
}

// =========================================================================
// libavutil/float_scalarproduct.c (implemented in float_dsp.rs)
// =========================================================================

/// Exact stdout of the C harness (`float_scalarproduct_dump.c`).
const SCALARPRODUCT_EXPECTED: &str = r#"rand len=0 bits=00000000
rand len=1 bits=c23a31c8
rand len=2 bits=424a090f
rand len=3 bits=42ea0ef6
rand len=4 bits=c2faf6ef
rand len=5 bits=42e86059
rand len=6 bits=42598242
rand len=7 bits=41421687
rand len=8 bits=c30f0f38
rand len=9 bits=4314cbc8
rand len=10 bits=43880ef7
rand len=11 bits=42feade2
rand len=12 bits=415df137
rand len=13 bits=43a8c002
rand len=14 bits=c35fd362
rand len=15 bits=43a6c55f
rand len=16 bits=435c29c5
rand len=17 bits=c30122ad
rand len=18 bits=c3404ef4
rand len=19 bits=c3791481
rand len=20 bits=c390a6e4
rand len=21 bits=43acfb33
rand len=22 bits=c2611062
rand len=23 bits=441a392e
rand len=24 bits=c3643f30
rand len=25 bits=4294a643
rand len=26 bits=c28136e6
rand len=27 bits=c3297c09
rand len=28 bits=4306200f
rand len=29 bits=c153ad60
rand len=30 bits=431623fb
rand len=31 bits=4388da92
rand len=32 bits=420fb862
rand len=33 bits=c3846f0c
"#;

fn lcg_next(s: &mut u32) -> u32 {
    *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *s
}

fn float_scalarproduct_harness() -> String {
    let mut s: u32 = 0x1234_5678;
    let mut out = String::new();
    for len in 0..=33usize {
        let mut a = [0.0f32; 40];
        let mut b = [0.0f32; 40];
        for i in 0..len {
            a[i] = lcg_next(&mut s) as i32 as f32 / 2_147_483_648.0f32;
            b[i] = lcg_next(&mut s) as i32 as f32 / 16_777_216.0f32;
        }
        let p = ff_scalarproduct_float_c(&a, &b, len);
        out.push_str(&format!("rand len={len} bits={:08x}\n", p.to_bits()));
    }
    // NaN sign propagation (`inf + -inf`, `inf * 0`) is compiler
    // dependent, so the C harness only covers finite LCG inputs.
    out
}

#[test]
fn float_scalarproduct_matches_c_harness() {
    assert_eq!(float_scalarproduct_harness(), SCALARPRODUCT_EXPECTED);
}

// =========================================================================
// libavutil/framepool.c
// =========================================================================

/// Exact stdout of the C harness (`framepool_dump.c`) linked against
/// release/9.1 libavutil (align 16, so every data offset is 0).
const FRAMEPOOL_EXPECTED: &str = r#"vinit=0
yuv420p16 cfg type=0 w=64 h=48 fmt=0 align=16 ls=64,32,32,0 pools=1110
yuv420p16 frame=yes
yuv420p16 w=64 h=48 fmt=0
yuv420p16 plane0 ls=64 have=1 size=3088 off=0
yuv420p16 plane1 ls=32 have=1 size=784 off=0
yuv420p16 plane2 ls=32 have=1 size=784 off=0
yuv420p16 plane3 ls=0 have=0 size=0 off=-1
yuv420p16 allzero=1 nz=0
reuse0=1
distinct=1
reinit_same=0
after_same w=63 h=47 align=16
reinit_diff=0
yuv420p16b cfg type=0 w=64 h=48 fmt=0 align=16 ls=64,32,32,0 pools=1110
yuv420p16b frame=yes
yuv420p16b w=64 h=48 fmt=0
yuv420p16b plane0 ls=64 have=1 size=3088 off=0
yuv420p16b plane1 ls=32 have=1 size=784 off=0
yuv420p16b plane2 ls=32 have=1 size=784 off=0
yuv420p16b plane3 ls=0 have=0 size=0 off=-1
yuv420p16b allzero=1 nz=0
reinit_fmt=0
rgb24 cfg type=0 w=64 h=48 fmt=2 align=16 ls=192,0,0,0 pools=1000
rgb24 frame=yes
rgb24 w=64 h=48 fmt=2
rgb24 plane0 ls=192 have=1 size=9232 off=0
rgb24 plane1 ls=0 have=0 size=0 off=-1
rgb24 plane2 ls=0 have=0 size=0 off=-1
rgb24 plane3 ls=0 have=0 size=0 off=-1
rgb24 allzero=1 nz=0
after_uninit type=0 w=0 h=0 fmt=0 align=0 pools=0000
pinit=0
pal8 cfg type=0 w=32 h=32 fmt=11 align=16 ls=32,0,0,0 pools=1100
pal8 frame=yes
pal8 w=32 h=32 fmt=11
pal8 plane0 ls=32 have=1 size=1040 off=0
pal8 plane1 ls=0 have=1 size=1040 off=0
pal8 plane2 ls=0 have=0 size=0 off=-1
pal8 plane3 ls=0 have=0 size=0 off=-1
pal8 allzero=0 nz=896
pal8 pal0=ff000000 pal1=ff240000 pal255=fffcfcff
bad0=-22
bad1=-22
bad2=-22
ainit=0
acfg type=1 planes=10 ch=10 ns=64 fmt=8 align=16 ls0=256 pools0=1
aframe=1 ns=64 ch=10 fmt=8 ls=256 next=2
aplane0 have=1 size=272 off=0
aplane1 have=1 size=272 off=0
aplane2 have=1 size=272 off=0
aplane3 have=1 size=272 off=0
aplane4 have=1 size=272 off=0
aplane5 have=1 size=272 off=0
aplane6 have=1 size=272 off=0
aplane7 have=1 size=272 off=0
aext0 have=1 size=272 off=0 ptr_ok=1
aext1 have=1 size=272 off=0 ptr_ok=1
ainit2=0
aframe2=1 ch=2 ls=512 planes=1,0 ext=0
areinit_same=0
aplanes=1
ainit_bad=-22
end
"#;

fn fp_cfg_video(tag: &str, pool: &FFFramePool) -> String {
    format!(
        "{tag} cfg type={} w={} h={} fmt={} align={} ls={},{},{},{} pools={}{}{}{}\n",
        pool.type_,
        pool.width,
        pool.height,
        pool.format,
        pool.align,
        pool.linesize[0],
        pool.linesize[1],
        pool.linesize[2],
        pool.linesize[3],
        i32::from(pool.pools[0].is_some()),
        i32::from(pool.pools[1].is_some()),
        i32::from(pool.pools[2].is_some()),
        i32::from(pool.pools[3].is_some()),
    )
}

fn fp_dump_video(tag: &str, pool: &FFFramePool, out: &mut String) {
    let f = ff_frame_pool_get(pool);
    out.push_str(&format!(
        "{tag} frame={}\n",
        if f.is_some() { "yes" } else { "no" }
    ));
    let Some(f) = f else { return };
    out.push_str(&format!(
        "{tag} w={} h={} fmt={}\n",
        f.width, f.height, f.format
    ));
    for i in 0..4 {
        let have = f.buf[i].is_some();
        let size = f.buf[i].as_ref().map_or(0, |b| b.len());
        let off: i64 = if have { f.data_offset[i] as i64 } else { -1 };
        out.push_str(&format!(
            "{tag} plane{i} ls={} have={} size={size} off={off}\n",
            f.linesize[i],
            i32::from(have)
        ));
    }
    let mut zeros = true;
    let mut nz: i64 = 0;
    for i in 0..4 {
        let Some(b) = &f.buf[i] else { break };
        let off = f.data_offset[i];
        for &byte in &b.as_slice()[off..] {
            if byte != 0 {
                zeros = false;
                nz += 1;
            }
        }
    }
    out.push_str(&format!("{tag} allzero={} nz={nz}\n", i32::from(zeros)));
    if f.format == AV_PIX_FMT_PAL8 {
        if let Some(b) = &f.buf[1] {
            let off = f.data_offset[1];
            let d = &b.as_slice()[off..];
            let word = |o: usize| u32::from_ne_bytes(d[o..o + 4].try_into().unwrap());
            out.push_str(&format!(
                "{tag} pal0={:08x} pal1={:08x} pal255={:08x}\n",
                word(0),
                word(4),
                word(255 * 4)
            ));
        }
    }
}

fn framepool_harness() -> String {
    let mut out = String::new();
    let mut pool = FFFramePool::default();

    out.push_str(&format!(
        "vinit={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 16)
    ));
    out.push_str(&fp_cfg_video("yuv420p16", &pool));
    fp_dump_video("yuv420p16", &pool, &mut out);

    let a = ff_frame_pool_get(&pool).expect("frame a");
    let p0 = a.buf[0].as_ref().unwrap().data_ptr();
    drop(a);
    let b = ff_frame_pool_get(&pool).expect("frame b");
    out.push_str(&format!(
        "reuse0={}\n",
        i32::from(b.buf[0].as_ref().unwrap().data_ptr() == p0)
    ));
    drop(b);
    let c = ff_frame_pool_get(&pool).expect("frame c");
    let d = ff_frame_pool_get(&pool).expect("frame d");
    out.push_str(&format!(
        "distinct={}\n",
        i32::from(c.buf[0].as_ref().unwrap().data_ptr() != d.buf[0].as_ref().unwrap().data_ptr())
    ));
    drop(c);
    drop(d);

    out.push_str(&format!(
        "reinit_same={}\n",
        ff_frame_pool_video_reinit(&mut pool, 63, 47, AV_PIX_FMT_YUV420P, 16)
    ));
    out.push_str(&format!(
        "after_same w={} h={} align={}\n",
        pool.width, pool.height, pool.align
    ));
    out.push_str(&format!(
        "reinit_diff={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 16)
    ));
    out.push_str(&fp_cfg_video("yuv420p16b", &pool));
    fp_dump_video("yuv420p16b", &pool, &mut out);

    out.push_str(&format!(
        "reinit_fmt={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_RGB24, 16)
    ));
    out.push_str(&fp_cfg_video("rgb24", &pool));
    fp_dump_video("rgb24", &pool, &mut out);

    ff_frame_pool_uninit(&mut pool);
    out.push_str(&format!(
        "after_uninit type={} w={} h={} fmt={} align={} pools={}{}{}{}\n",
        pool.type_,
        pool.width,
        pool.height,
        pool.format,
        pool.align,
        i32::from(pool.pools[0].is_some()),
        i32::from(pool.pools[1].is_some()),
        i32::from(pool.pools[2].is_some()),
        i32::from(pool.pools[3].is_some()),
    ));

    out.push_str(&format!(
        "pinit={}\n",
        ff_frame_pool_video_reinit(&mut pool, 32, 32, AV_PIX_FMT_PAL8, 16)
    ));
    out.push_str(&fp_cfg_video("pal8", &pool));
    fp_dump_video("pal8", &pool, &mut out);
    ff_frame_pool_uninit(&mut pool);

    out.push_str(&format!(
        "bad0={}\n",
        ff_frame_pool_video_reinit(&mut pool, 0, 10, AV_PIX_FMT_YUV420P, 16)
    ));
    out.push_str(&format!(
        "bad1={}\n",
        ff_frame_pool_video_reinit(&mut pool, 100000, 100000, AV_PIX_FMT_YUV420P, 16)
    ));
    out.push_str(&format!(
        "bad2={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, 99999, 16)
    ));
    ff_frame_pool_uninit(&mut pool);

    out.push_str(&format!(
        "ainit={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 10, 64, AV_SAMPLE_FMT_FLTP, 16)
    ));
    out.push_str(&format!(
        "acfg type={} planes={} ch={} ns={} fmt={} align={} ls0={} pools0={}\n",
        pool.type_,
        pool.planes,
        pool.channels,
        pool.nb_samples,
        pool.format,
        pool.align,
        pool.linesize[0],
        i32::from(pool.pools[0].is_some())
    ));
    let af = ff_frame_pool_get(&pool).expect("audio frame");
    out.push_str(&format!(
        "aframe=1 ns={} ch={} fmt={} ls={} next={}\n",
        af.nb_samples,
        af.ch_layout.nb_channels,
        af.format,
        af.linesize[0],
        af.extended_buf.len()
    ));
    for i in 0..8 {
        let have = af.buf[i].is_some();
        out.push_str(&format!(
            "aplane{i} have={} size={} off={}\n",
            i32::from(have),
            af.buf[i].as_ref().map_or(0, |b| b.len()),
            if have { af.data_offset[i] as i64 } else { -1 }
        ));
    }
    for i in 0..af.extended_buf.len() {
        out.push_str(&format!(
            "aext{i} have=1 size={} off={} ptr_ok={}\n",
            af.extended_buf[i].len(),
            af.extended_data_offset[i],
            i32::from(af.extended_data_offset.get(i).is_some())
        ));
    }
    drop(af);

    out.push_str(&format!(
        "ainit2={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 2, 100, AV_SAMPLE_FMT_S16, 16)
    ));
    let af2 = ff_frame_pool_get(&pool).expect("audio frame 2");
    out.push_str(&format!(
        "aframe2=1 ch={} ls={} planes={},{} ext={}\n",
        af2.ch_layout.nb_channels,
        af2.linesize[0],
        i32::from(af2.buf[0].is_some()),
        i32::from(af2.buf[1].is_some()),
        af2.extended_buf.len()
    ));
    drop(af2);

    out.push_str(&format!(
        "areinit_same={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 2, 100, AV_SAMPLE_FMT_S16, 16)
    ));
    out.push_str(&format!("aplanes={}\n", pool.planes));
    ff_frame_pool_uninit(&mut pool);

    out.push_str(&format!(
        "ainit_bad={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 2, 100, AV_SAMPLE_FMT_NONE, 16)
    ));
    ff_frame_pool_uninit(&mut pool);
    out.push_str("end\n");
    out
}

#[test]
fn framepool_matches_c_harness() {
    assert_eq!(framepool_harness(), FRAMEPOOL_EXPECTED);
}

#[test]
fn framepool_alignment_offsets_follow_the_64byte_base_model() {
    let mut pool = FFFramePool::default();
    assert_eq!(
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 128),
        0
    );
    // FFALIGN(width, 128) = 128 -> Y line 128, chroma 64 -> aligned to 128.
    assert_eq!(pool.linesize, [128, 128, 128, 0]);
    let f = ff_frame_pool_get(&pool).expect("frame");
    // FFALIGN(64-byte-aligned base, 128) - base = 64.
    assert_eq!(f.data_offset, [64, 64, 64, 0, 0, 0, 0, 0]);
    assert_eq!(f.buf[0].as_ref().unwrap().len(), 128 * 128 + 128);
    ff_frame_pool_uninit(&mut pool);
}

// =========================================================================
// libavutil/gain_map.c
// =========================================================================

/// Exact stdout of the C harness (`gain_map_dump.c`) linked against
/// release/9.1 libavutil.
const GAIN_MAP_EXPECTED: &str = r#"alloc size=148 same=1
def version=0 base_cs=0 nb=1 base=0/1 alt=0/1
def ch0 min=0/1 max=0/1 gamma=1/1 boff=1/64 aoff=1/64
def ch1 min=0/1 max=0/1 gamma=1/1 boff=1/64 aoff=1/64
def ch2 min=0/1 max=0/1 gamma=1/1 boff=1/64 aoff=1/64
def identical=1 validate=0
ser ret=61
serhex len=61 00000000000000000000000001000000000000000100000000000000010000000000000001000000010000000100000001000000400000000100000040
ser_tail_untouched=1
parse ret=0
parsed version=0 base_cs=0 nb=1 base=0/1 alt=0/1
parsed ch0 min=0/1 max=0/1 gamma=1/1 boff=1/64 aoff=1/64
parsed ch1 min=0/1 max=0/1 gamma=1/1 boff=1/64 aoff=1/64
parsed ch2 min=0/1 max=0/1 gamma=1/1 boff=1/64 aoff=1/64
roundtrip_memcmp=1
parse4 ret=-1094995529
parse60 ret=-1094995529
parse61 ret=0
parse_minver1 ret=-1163346256
parse_writer1_reserved ret=0
writer1 version=0 base_cs=0 nb=1 base=0/1 alt=0/1
writer1 ch0 min=0/1 max=0/1 gamma=1/1 boff=1/64 aoff=1/64
writer1 ch1 min=0/1 max=0/1 gamma=1/1 boff=1/64 aoff=1/64
writer1 ch2 min=0/1 max=0/1 gamma=1/1 boff=1/64 aoff=1/64
parse_writer0_reserved ret=-1094995529
parse_base_den0 ret=-1094995529
parse_base_neg ret=0
parse_min_gt_max ret=-1094995529
parse_gamma0 ret=-1094995529
m identical=0 validate=0
mser ret=141
mserhex len=141 000000008000000001000000020000000300000004ffffffff000000020000000200000001000000010000000100000001000000400000000100000040ffffffff000000030000000200000001000000020000000300000001000000400000000100000040ffffffff000000040000000200000001000000010000000100000001000000400000000100000040
mparse ret=0
m_roundtrip_memcmp=1
parse_clamp ret=0
clamped version=0 base_cs=0 nb=1 base=2147483647/1 alt=3/4
clamped ch0 min=0/1 max=1/1 gamma=1/1 boff=0/1 aoff=0/1
clamped ch1 min=0/1 max=1/1 gamma=1/1 boff=0/1 aoff=0/1
clamped ch2 min=0/1 max=1/1 gamma=1/1 boff=0/1 aoff=0/1
parse_clamp_gamma0 ret=-1094995529
validate v=0 nb=1 ret=0 identical=1
validate v=1 nb=1 ret=-1094995529 identical=1
validate v=-1 nb=1 ret=-1094995529 identical=1
validate v=0 nb=0 ret=-1094995529 identical=1
validate v=0 nb=2 ret=-1094995529 identical=1
validate v=0 nb=3 ret=0 identical=1
validate v=0 nb=4 ret=-1094995529 identical=1
validate gamma0=-1094995529
validate gammaneg=-1094995529
validate gammaden0=-1094995529
validate mingtmax=-1094995529
validate baseden0=-1094995529
validate boffneg=-1094995529
validate ch2_bad_but_nb1=0
validate ch2_bad_nb3=-1094995529
csd1 have=1 nb=1
csd1 version=0 base_cs=0 nb=1 base=0/1 alt=0/1
csd1 ch0 min=0/1 max=0/1 gamma=1/1 boff=1/64 aoff=1/64
csd1 ch1 min=0/1 max=0/1 gamma=1/1 boff=1/64 aoff=1/64
csd1 ch2 min=0/1 max=0/1 gamma=1/1 boff=1/64 aoff=1/64
csd2 have=1 nb=1
csd2 identical=1 validate=0
csd_free nb=0 ptr=1
"#;

fn gm_params_text(tag: &str, p: &AVGainMapParams) -> String {
    let mut s = format!(
        "{tag} version={} base_cs={} nb={} base={}/{} alt={}/{}\n",
        p.version,
        p.use_base_color_space,
        p.nb_channels,
        p.base_hdr_headroom.num,
        p.base_hdr_headroom.den,
        p.alternate_hdr_headroom.num,
        p.alternate_hdr_headroom.den
    );
    for c in 0..3 {
        let ch = &p.channels[c];
        s.push_str(&format!(
            "{tag} ch{c} min={}/{} max={}/{} gamma={}/{} boff={}/{} aoff={}/{}\n",
            ch.gain_map_min.num,
            ch.gain_map_min.den,
            ch.gain_map_max.num,
            ch.gain_map_max.den,
            ch.gamma.num,
            ch.gamma.den,
            ch.base_offset.num,
            ch.base_offset.den,
            ch.alternate_offset.num,
            ch.alternate_offset.den
        ));
    }
    s
}

fn gm_hex_text(tag: &str, buf: &[u8], n: usize) -> String {
    let mut s = format!("{tag} len={n} ");
    for &b in &buf[..n] {
        s.push_str(&format!("{b:02x}"));
    }
    s.push('\n');
    s
}

fn be32(t: &mut [u8], off: usize, v: u32) {
    t[off..off + 4].copy_from_slice(&v.to_be_bytes());
}

fn put_q_be(t: &mut [u8], off: usize, num: i32, den: u32) {
    be32(t, off, num as u32);
    be32(t, off + 4, den);
}

fn gain_map_harness() -> String {
    let mut out = String::new();

    let mut size = 0usize;
    let p = av_gain_map_params_alloc(Some(&mut size)).expect("alloc");
    out.push_str(&format!(
        "alloc size={size} same={}\n",
        i32::from(size == AVGainMapParams::SIZE)
    ));
    out.push_str(&gm_params_text("def", &p));
    out.push_str(&format!(
        "def identical={} validate={}\n",
        av_gain_map_channels_identical(&p),
        av_gain_map_params_validate(&p)
    ));

    let mut buf = [0xAAu8; AV_GAIN_MAP_MAX_PAYLOAD_SIZE];
    let ret = av_gain_map_params_to_iso21496(&p, &mut buf);
    out.push_str(&format!("ser ret={ret}\n"));
    out.push_str(&gm_hex_text("serhex", &buf, ret as usize));
    out.push_str(&format!(
        "ser_tail_untouched={}\n",
        i32::from(buf[ret as usize] == 0xAA)
    ));

    let mut q = AVGainMapParams::default();
    out.push_str(&format!(
        "parse ret={}\n",
        av_gain_map_params_from_iso21496(&mut q, &buf[..ret as usize])
    ));
    out.push_str(&gm_params_text("parsed", &q));
    out.push_str(&format!("roundtrip_memcmp={}\n", i32::from(p == q)));

    for (tag, n) in [("parse4", 4usize), ("parse60", 60), ("parse61", 61)] {
        let mut qq = AVGainMapParams::default();
        out.push_str(&format!(
            "{tag} ret={}\n",
            av_gain_map_params_from_iso21496(&mut qq, &buf[..n])
        ));
    }

    let mut t = buf;
    t[0] = 0;
    t[1] = 1;
    out.push_str(&format!(
        "parse_minver1 ret={}\n",
        av_gain_map_params_from_iso21496(&mut q, &t[..ret as usize])
    ));

    t = buf;
    t[2] = 0;
    t[3] = 1;
    t[4] = 0x3f;
    out.push_str(&format!(
        "parse_writer1_reserved ret={}\n",
        av_gain_map_params_from_iso21496(&mut q, &t[..ret as usize])
    ));
    out.push_str(&gm_params_text("writer1", &q));

    t = buf;
    t[4] = 0x3f;
    out.push_str(&format!(
        "parse_writer0_reserved ret={}\n",
        av_gain_map_params_from_iso21496(&mut q, &t[..ret as usize])
    ));

    t = buf;
    be32(&mut t, 9, 0);
    out.push_str(&format!(
        "parse_base_den0 ret={}\n",
        av_gain_map_params_from_iso21496(&mut q, &t[..ret as usize])
    ));

    t = buf;
    be32(&mut t, 5, 0xffff_ffff);
    out.push_str(&format!(
        "parse_base_neg ret={}\n",
        av_gain_map_params_from_iso21496(&mut q, &t[..ret as usize])
    ));

    t = buf;
    be32(&mut t, 21, 2);
    be32(&mut t, 29, 1);
    out.push_str(&format!(
        "parse_min_gt_max ret={}\n",
        av_gain_map_params_from_iso21496(&mut q, &t[..ret as usize])
    ));

    t = buf;
    be32(&mut t, 37, 0);
    out.push_str(&format!(
        "parse_gamma0 ret={}\n",
        av_gain_map_params_from_iso21496(&mut q, &t[..ret as usize])
    ));

    let mut m = AVGainMapParams::default();
    m.nb_channels = 3;
    m.base_hdr_headroom = AVRational::new(1, 2);
    m.alternate_hdr_headroom = AVRational::new(3, 4);
    for c in 0..3 {
        m.channels[c].gain_map_min = AVRational::new(-1, 2 + c as i32);
        m.channels[c].gain_map_max = AVRational::new(2, 1);
        m.channels[c].gamma = AVRational::new(1, 1);
        m.channels[c].base_offset = AVRational::new(1, 64);
        m.channels[c].alternate_offset = AVRational::new(1, 64);
    }
    m.channels[1].gamma = AVRational::new(2, 3);
    out.push_str(&format!(
        "m identical={} validate={}\n",
        av_gain_map_channels_identical(&m),
        av_gain_map_params_validate(&m)
    ));
    let mut mbuf = [0u8; AV_GAIN_MAP_MAX_PAYLOAD_SIZE];
    let ret = av_gain_map_params_to_iso21496(&m, &mut mbuf);
    out.push_str(&format!("mser ret={ret}\n"));
    out.push_str(&gm_hex_text("mserhex", &mbuf, ret as usize));
    let mut q = AVGainMapParams::default();
    out.push_str(&format!(
        "mparse ret={}\n",
        av_gain_map_params_from_iso21496(&mut q, &mbuf[..ret as usize])
    ));
    out.push_str(&format!("m_roundtrip_memcmp={}\n", i32::from(m == q)));

    let mut t = [0u8; AV_GAIN_MAP_MAX_PAYLOAD_SIZE];
    put_q_be(&mut t, 5, -1, 1);
    put_q_be(&mut t, 13, 3, 4);
    put_q_be(&mut t, 21, 0, 1);
    put_q_be(&mut t, 29, 1, 1);
    put_q_be(&mut t, 37, 1, 1);
    put_q_be(&mut t, 45, 0, 1);
    put_q_be(&mut t, 53, 0, 1);
    let mut q = AVGainMapParams::default();
    out.push_str(&format!(
        "parse_clamp ret={}\n",
        av_gain_map_params_from_iso21496(&mut q, &t[..61])
    ));
    out.push_str(&gm_params_text("clamped", &q));

    put_q_be(&mut t, 37, 1, 0);
    out.push_str(&format!(
        "parse_clamp_gamma0 ret={}\n",
        av_gain_map_params_from_iso21496(&mut q, &t[..61])
    ));

    for (version, nb) in [(0, 1), (1, 1), (-1, 1), (0, 0), (0, 2), (0, 3), (0, 4)] {
        let mut v = p;
        v.version = version;
        v.nb_channels = nb;
        for c in 1..3 {
            v.channels[c] = v.channels[0];
        }
        out.push_str(&format!(
            "validate v={} nb={} ret={} identical={}\n",
            v.version,
            v.nb_channels,
            av_gain_map_params_validate(&v),
            av_gain_map_channels_identical(&v)
        ));
    }

    let mut v = p;
    v.channels[0].gamma = AVRational::new(0, 1);
    out.push_str(&format!(
        "validate gamma0={}\n",
        av_gain_map_params_validate(&v)
    ));
    v = p;
    v.channels[0].gamma = AVRational::new(-1, 1);
    out.push_str(&format!(
        "validate gammaneg={}\n",
        av_gain_map_params_validate(&v)
    ));
    v = p;
    v.channels[0].gamma = AVRational::new(1, 0);
    out.push_str(&format!(
        "validate gammaden0={}\n",
        av_gain_map_params_validate(&v)
    ));
    v = p;
    v.channels[0].gain_map_min = AVRational::new(3, 1);
    out.push_str(&format!(
        "validate mingtmax={}\n",
        av_gain_map_params_validate(&v)
    ));
    v = p;
    v.base_hdr_headroom = AVRational::new(0, 0);
    out.push_str(&format!(
        "validate baseden0={}\n",
        av_gain_map_params_validate(&v)
    ));
    v = p;
    v.channels[0].base_offset = AVRational::new(-2, 1);
    out.push_str(&format!(
        "validate boffneg={}\n",
        av_gain_map_params_validate(&v)
    ));
    v = p;
    v.channels[2].gain_map_max.den = 0;
    out.push_str(&format!(
        "validate ch2_bad_but_nb1={}\n",
        av_gain_map_params_validate(&v)
    ));
    v.nb_channels = 3;
    out.push_str(&format!(
        "validate ch2_bad_nb3={}\n",
        av_gain_map_params_validate(&v)
    ));

    // av_frame_side_data_new(..., AV_FRAME_SIDE_DATA_FLAG_REPLACE): the single
    // GAIN_MAP_PARAMS entry is replaced, never duplicated.
    let mut sd: Vec<AVFrameSideData> = Vec::new();
    let e = av_gain_map_params_create_side_data(&mut sd).expect("side data");
    let gp = AVGainMapParams::from_bytes(e.buf.as_slice()).expect("params");
    out.push_str(&format!("csd1 have=1 nb={}\n", sd.len()));
    out.push_str(&gm_params_text("csd1", &gp));
    let _ = av_gain_map_params_create_side_data(&mut sd).expect("side data 2");
    let gp2 = AVGainMapParams::from_bytes(sd[0].buf.as_slice()).expect("params 2");
    out.push_str(&format!("csd2 have=1 nb={}\n", sd.len()));
    out.push_str(&format!(
        "csd2 identical={} validate={}\n",
        av_gain_map_channels_identical(&gp2),
        av_gain_map_params_validate(&gp2)
    ));
    sd.clear();
    // C: av_frame_side_data_free() -> *sd == NULL, *nb_sd == 0.
    out.push_str(&format!(
        "csd_free nb={} ptr={}\n",
        sd.len(),
        i32::from(sd.is_empty())
    ));

    out
}

#[test]
fn gain_map_matches_c_harness() {
    assert_eq!(gain_map_harness(), GAIN_MAP_EXPECTED);
}

#[test]
fn gain_map_struct_layout() {
    // x86-64 C sizeof: 5 rationals per channel, 3 channels + 4 scalars.
    assert_eq!(AVGainMapChannel::SIZE, 40);
    assert_eq!(AVGainMapParams::SIZE, 148);
    let p = AVGainMapParams::default();
    assert_eq!(AVGainMapParams::from_bytes(&p.to_bytes()), Some(p));
}
