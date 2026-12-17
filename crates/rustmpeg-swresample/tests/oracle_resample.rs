//! Oracle tests against system FFmpeg 9.1 (Gyan build) libswresample.
//!
//! References were produced with the reference C implementation forced to
//! its scalar kernels (`-cpuflags 0`), so they are the C `resample_template.c`
//! / `audioconvert.c` / `rematrix.c` results our port reproduces bit-exactly:
//!
//! ```text
//! ffmpeg -cpuflags 0 -f s16le -ar <rate> -ac 1 -i in_<rate>_mono_s16.raw \
//!        -af "aresample=<opts>" -f <outfmt> <name>.<outfmt>
//! ```
//!
//! Inputs are 440 Hz sine waves (s16 mono) generated with
//! `ffmpeg -f lavfi -i sine=frequency=440:sample_rate=<rate>:duration=<d> -f s16le`.
//! Every fixture is compared sample-exactly (byte equality); the resampler
//! is expected to honor C's filter delay / flush-reflection trimming by
//! construction (same index/frac arithmetic).

use rustmpeg_swresample::context::SwrContext;
use rustmpeg_util::*;

struct Case {
    name: &'static str,
    input: &'static [u8],
    in_fmt: i32,
    in_rate: i32,
    out_rate: i32,
    in_layout: u64,
    out_layout: u64,
    out_fmt: i32,
    opts: &'static [(&'static str, i64)],
    reference: &'static [u8],
}

const MONO: u64 = 0x4;
const STEREO: u64 = 0x3;
const L51: u64 = 0x3F; // FL|FR|FC|LFE|BL|BR (5.1 back)
const L71: u64 = 0x63F; // 5.1 + SL|SR (7.1)

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "base_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/base_44k_to_48k.f32le"),
        },
        Case {
            name: "odd_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_odd_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/odd_44k_to_48k.f32le"),
        },
        Case {
            name: "down_48k_to_44k1",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_48000_mono_s16.raw"),
            in_rate: 48000,
            out_rate: 44100,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/down_48k_to_44k1.f32le"),
        },
        Case {
            name: "up_8k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_8000_mono_s16.raw"),
            in_rate: 8000,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/up_8k_to_48k.f32le"),
        },
        Case {
            name: "mono_to_stereo",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/mono_to_stereo.f32le"),
        },
        Case {
            name: "out_s16",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S16,
            opts: &[],
            reference: include_bytes!("resample/out_s16.s16le"),
        },
        Case {
            name: "out_s32",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S32,
            opts: &[],
            reference: include_bytes!("resample/out_s32.s32le"),
        },
        Case {
            name: "out_f64",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_DBL,
            opts: &[],
            reference: include_bytes!("resample/out_f64.f64le"),
        },
        Case {
            name: "out_u8",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_U8,
            opts: &[],
            reference: include_bytes!("resample/out_u8.u8"),
        },
        Case {
            name: "fs16",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("filter_size", 16)],
            reference: include_bytes!("resample/fs16.f32le"),
        },
        Case {
            name: "fs64",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("filter_size", 64)],
            reference: include_bytes!("resample/fs64.f32le"),
        },
        Case {
            name: "nolin",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("linear_interp", 0)],
            reference: include_bytes!("resample/nolin.f32le"),
        },
        Case {
            name: "cutoff08",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("cutoff", 8)],
            reference: include_bytes!("resample/cutoff08.f32le"),
        },
        Case {
            name: "ps8",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("phase_shift", 8)],
            reference: include_bytes!("resample/ps8.f32le"),
        },
        Case {
            name: "noexact",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("exact_rational", 0)],
            reference: include_bytes!("resample/noexact.f32le"),
        },
        Case {
            name: "tsf_s32p",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("tsf", AV_SAMPLE_FMT_S32P as i64)],
            reference: include_bytes!("resample/tsf_s32p.f32le"),
        },
        Case {
            name: "tsf_dblp",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("tsf", AV_SAMPLE_FMT_DBLP as i64)],
            reference: include_bytes!("resample/tsf_dblp.f32le"),
        },
        Case {
            name: "dither_tri",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 22050,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S16,
            opts: &[("dither_method", 2)],
            reference: include_bytes!("resample/dither_tri.s16le"),
        },
        Case {
            name: "dither_hp",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 22050,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S16,
            opts: &[("dither_method", 3)],
            reference: include_bytes!("resample/dither_hp.s16le"),
        },
        Case {
            name: "dither_lip",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_48000_mono_s16.raw"),
            in_rate: 48000,
            out_rate: 44100,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S16,
            opts: &[("dither_method", 65)],
            reference: include_bytes!("resample/dither_lip.s16le"),
        },
        Case {
            name: "dither_shibata",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_48000_mono_s16.raw"),
            in_rate: 48000,
            out_rate: 44100,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S16,
            opts: &[("dither_method", 69)],
            reference: include_bytes!("resample/dither_shibata.s16le"),
        },
        Case {
            name: "stereo_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_stereo_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: STEREO,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/stereo_44k_to_48k.f32le"),
        },
        Case {
            name: "stereo_to_mono_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_stereo_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: STEREO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/stereo_to_mono_44k_to_48k.f32le"),
        },
        Case {
            name: "short17_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_17_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/short17_44k_to_48k.f32le"),
        },
        Case {
            name: "short33_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_33_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/short33_44k_to_48k.f32le"),
        },
        Case {
            name: "fs0_up_44k_to_88k2",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 88200,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("filter_size", 0)],
            reference: include_bytes!("resample/fs0_up_44k_to_88k2.f32le"),
        },
        Case {
            name: "fs0_down_48k_to_24k",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_48000_mono_s16.raw"),
            in_rate: 48000,
            out_rate: 24000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("filter_size", 0)],
            reference: include_bytes!("resample/fs0_down_48k_to_24k.f32le"),
        },
        Case {
            name: "f32in_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_FLT,
            input: include_bytes!("resample/in_44100_mono_f32.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/f32in_44k_to_48k.f32le"),
        },
        Case {
            name: "s32in_44k_to_48k",
            in_fmt: AV_SAMPLE_FMT_S32,
            input: include_bytes!("resample/in_44100_mono_s32.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/s32in_44k_to_48k.f32le"),
        },
        Case {
            name: "samerate_stereo_to_mono",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_stereo_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 44100,
            in_layout: STEREO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/samerate_stereo_to_mono.f32le"),
        },
        Case {
            name: "dither_s32_bits24",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 22050,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S32,
            opts: &[("dither_method", 2), ("output_sample_bits", 24)],
            reference: include_bytes!("resample/dither_s32_bits24.s32le"),
        },
        Case {
            name: "down51_44k_to_48k_stereo",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_51_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: L51,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/down51_44k_to_48k_stereo.f32le"),
        },
        Case {
            name: "down71_44k_to_48k_stereo",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_71_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: L71,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[],
            reference: include_bytes!("resample/down71_44k_to_48k_stereo.f32le"),
        },
        Case {
            name: "down51_s16out",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_51_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: L51,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_S16,
            opts: &[],
            reference: include_bytes!("resample/down51_s16out.s16le"),
        },
        Case {
            name: "down51_u8out",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_51_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: L51,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_U8,
            opts: &[],
            reference: include_bytes!("resample/down51_u8out.u8"),
        },
        Case {
            name: "down51_dblp",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_51_44100_s16.raw"),
            in_rate: 44100,
            out_rate: 48000,
            in_layout: L51,
            out_layout: STEREO,
            out_fmt: AV_SAMPLE_FMT_FLT,
            opts: &[("tsf", AV_SAMPLE_FMT_DBLP as i64)],
            reference: include_bytes!("resample/down51_dblp.f32le"),
        },
        Case {
            name: "dither_u8_samerate",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_44100_mono_s16.raw"),
            in_rate: 44100,
            out_rate: 44100,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_U8,
            opts: &[("dither_method", 2)],
            reference: include_bytes!("resample/dither_u8_samerate.u8"),
        },
        Case {
            name: "dither_s32_samerate",
            in_fmt: AV_SAMPLE_FMT_S32,
            input: include_bytes!("resample/in_44100_mono_s32.raw"),
            in_rate: 44100,
            out_rate: 44100,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S32,
            opts: &[("dither_method", 2), ("output_sample_bits", 24)],
            reference: include_bytes!("resample/dither_s32_samerate.s32le"),
        },
        Case {
            name: "dither_lip_dblp",
            in_fmt: AV_SAMPLE_FMT_S16,
            input: include_bytes!("resample/in_48000_mono_s16.raw"),
            in_rate: 48000,
            out_rate: 44100,
            in_layout: MONO,
            out_layout: MONO,
            out_fmt: AV_SAMPLE_FMT_S16,
            opts: &[("dither_method", 65), ("tsf", AV_SAMPLE_FMT_DBLP as i64)],
            reference: include_bytes!("resample/dither_lip_dblp.s16le"),
        },
    ]
}

fn apply_option(ctx: &mut SwrContext, name: &str, value: i64) {
    match name {
        "filter_size" => ctx.filter_size = value as i32,
        "phase_shift" => ctx.phase_shift = value as i32,
        "linear_interp" => ctx.linear_interp = value != 0,
        "exact_rational" => ctx.exact_rational = value != 0,
        "cutoff" => ctx.cutoff = value as f64 / 10.0,
        "tsf" => ctx.user_int_sample_fmt = value as i32,
        "dither_method" => ctx.user_dither_method = value as i32,
        "output_sample_bits" => ctx.dither.output_sample_bits = value as i32,
        other => panic!("unknown option {other}"),
    }
}

fn run_case(c: &Case) -> Vec<u8> {
    let mut ctx = SwrContext::alloc_set_opts(
        c.out_layout,
        c.out_fmt,
        c.out_rate,
        c.in_layout,
        c.in_fmt,
        c.in_rate,
    )
    .unwrap();
    for (name, value) in c.opts {
        apply_option(&mut ctx, name, *value);
    }
    ctx.init().unwrap();

    let out_bps = av_get_bytes_per_sample(c.out_fmt) as usize;
    let out_ch = ctx.out_count() as usize;
    let planar = av_sample_fmt_is_planar(c.out_fmt) && out_ch > 1;
    let frame_bytes = if planar { out_bps } else { out_bps * out_ch };

    let in_bps = av_get_bytes_per_sample(c.in_fmt) as usize;
    let n_in = c.input.len() / in_bps / (c.in_layout.count_ones() as usize);
    let n_out_cap = (n_in as i64 * c.out_rate as i64 / c.in_rate as i64) as i32 + 32 + 4096;
    let mut out_buf = vec![0u8; n_out_cap as usize * frame_bytes * out_ch.max(1)];
    let mut planes: Vec<&mut [u8]> = if planar {
        let per = n_out_cap as usize * out_bps;
        out_buf
            .chunks_mut(per)
            .take(out_ch)
            .collect()
    } else {
        vec![&mut out_buf[..]]
    };
    let produced = ctx.convert(&mut planes, n_out_cap, &[c.input], n_in as i32).unwrap();

    let mut out = Vec::new();
    collect(&mut out, &out_buf, produced as usize, planar, out_ch, out_bps);
    loop {
        let mut fbuf = vec![0u8; 4096 * frame_bytes * out_ch.max(1)];
        let mut fplanes: Vec<&mut [u8]> = if planar {
            let per = 4096 * out_bps;
            fbuf.chunks_mut(per).take(out_ch).collect()
        } else {
            vec![&mut fbuf[..]]
        };
        let n = ctx.flush_convert(&mut fplanes, 4096).unwrap();
        if n <= 0 {
            break;
        }
        collect(&mut out, &fbuf, n as usize, planar, out_ch, out_bps);
    }
    out
}

fn collect(dst: &mut Vec<u8>, buf: &[u8], n: usize, planar: bool, out_ch: usize, bps: usize) {
    if planar {
        for i in 0..n {
            for ch in 0..out_ch {
                let off = ch * n * bps + i * bps;
                dst.extend_from_slice(&buf[off..off + bps]);
            }
        }
    } else {
        dst.extend_from_slice(&buf[..n * out_ch * bps]);
    }
}

#[test]
fn ffmpeg_oracle_sample_exact() {
    let cases = cases();
    let mut failures = Vec::new();
    for c in &cases {
        let got = run_case(c);
        if got != c.reference {
            let first = got
                .iter()
                .zip(c.reference.iter())
                .position(|(a, b)| a != b);
            let mut detail = String::new();
            if let Some(p) = first {
                let lo = p.saturating_sub(8);
                let hi = (p + 16).min(got.len().min(c.reference.len()));
                detail.push_str(&format!(" got[{lo}..{hi}]={:02x?}", &got[lo..hi]));
                detail.push_str(&format!(" ref[{lo}..{hi}]={:02x?}", &c.reference[lo..hi]));
            }
            failures.push(format!(
                "{}: len {} vs {} (first diff at {:?}){}",
                c.name,
                got.len(),
                c.reference.len(),
                first,
                detail
            ));
        }
    }
    assert!(failures.is_empty(), "mismatches:\n{}", failures.join("\n"));
}

/// Same-rate dither isolation: FLT input at 44100 -> S16 output with
/// Lipshitz noise shaping, no resampling involved.
/// ```text
/// ffmpeg -cpuflags 0 -f f32le -ar 44100 -ac 1 -i down_48k_to_44k1.f32le \
///        -af "aresample=44100:dither_method=lipshitz" -f s16le ...
/// ```
#[test]
fn ffmpeg_oracle_dither_same_rate() {
    let input = include_bytes!("resample/down_48k_to_44k1.f32le");
    let reference = include_bytes!("resample/dither_lip_samerate.s16le");
    let mut ctx = SwrContext::alloc_set_opts(
        MONO,
        AV_SAMPLE_FMT_S16,
        44100,
        MONO,
        AV_SAMPLE_FMT_FLT,
        44100,
    )
    .unwrap();
    ctx.user_dither_method = 65;
    ctx.init().unwrap();
    let n_in = input.len() / 4;
    let mut out = vec![0u8; (n_in + 8192) * 2];
    let mut planes: Vec<&mut [u8]> = vec![&mut out[..]];
    let produced = ctx.convert(&mut planes, (n_in + 8192) as i32, &[input], n_in as i32).unwrap();
    let mut got = out[..produced as usize * 2].to_vec();
    loop {
        let mut fbuf = vec![0u8; 4096 * 2];
        let mut fplanes: Vec<&mut [u8]> = vec![&mut fbuf[..]];
        let n = ctx.flush_convert(&mut fplanes, 4096).unwrap();
        if n <= 0 {
            break;
        }
        got.extend_from_slice(&fbuf[..n as usize * 2]);
    }
    assert_eq!(got.len(), reference.len());
    if got != reference {
        let p = got
            .iter()
            .zip(reference.iter())
            .position(|(a, b)| a != b)
            .unwrap();
        panic!("first diff at {p}: got {:02x?} ref {:02x?}", &got[p..(p + 8).min(got.len())], &reference[p..(p + 8).min(reference.len())]);
    }
}
