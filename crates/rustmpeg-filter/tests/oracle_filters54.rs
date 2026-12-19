//! Oracle differential for the filters54 filters (aderivative, aintegral,
//! adynamicsmooth, compensationdelay, crystalizer, earwax).
//!
//! Fixtures under `tests/fixtures/` (`f54_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w164_filters54`
//! from a pinned `aevalsrc` stereo input (44100 Hz, 0.025 s, 500-sample
//! source frames), every run with `-cpuflags 0 -filter_threads 1`,
//! `-fps_mode passthrough` and an explicit chain:
//!
//! * `aformat=sample_fmts=<fmt>:channel_layouts=stereo:sample_rates=44100,
//!   <filter>` for each case;
//! * the matching `f54_in_<fmt>.hex` is the same chain without the filter,
//!   replayed as 500-sample frames (the last one short).
//!
//! Every comparison is byte-exact (full raw output stream). No ffmpeg is
//! needed at test time.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow,
    clippy::assert_is_empty
)]

use rustmpeg_filter::filters54::{
    ADerivativeFilter, ADynamicSmoothFilter, CompensationDelayFilter, CrystalizerFilter,
    EarwaxFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_AUDIO};
use rustmpeg_filter::FilterInstance;
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational};

// ------------------------------------------------------------------ hex IO

fn unhex(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() / 2);
    let mut hi: Option<u8> = None;
    for c in s.bytes() {
        let v = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => continue,
        };
        match hi {
            None => hi = Some(v),
            Some(h) => {
                out.push(h << 4 | v);
                hi = None;
            }
        }
    }
    out
}

/// Byte-exact comparison with a compact first-mismatch report.
fn assert_bytes_eq(name: &str, got: &[u8], want: &[u8]) {
    if got == want {
        return;
    }
    assert_eq!(got.len(), want.len(), "{name}: output length");
    let ndiff = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let i = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
    let lo = i.saturating_sub(8);
    let hi = (i + 8).min(got.len());
    panic!(
        "{name}: {ndiff} bytes differ; first at byte {i}: got {:?} want {:?}",
        &got[lo..hi],
        &want[lo..hi]
    );
}

macro_rules! fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> Vec<u8> {
            unhex(include_str!(concat!("fixtures/", $file)))
        }
    };
}

// ------------------------------------------------------------------ inputs

fixture!(in_fltp, "f54_in_fltp.hex");
fixture!(in_dblp, "f54_in_dblp.hex");
fixture!(in_flt, "f54_in_flt.hex");
fixture!(in_dbl, "f54_in_dbl.hex");
fixture!(in_s16p, "f54_in_s16p.hex");
fixture!(in_s32p, "f54_in_s32p.hex");

// ------------------------------------------------------- aderivative/aintegral

fixture!(ader_s16p, "f54_ader_s16p.hex");
fixture!(ader_fltp, "f54_ader_fltp.hex");
fixture!(ader_s32p, "f54_ader_s32p.hex");
fixture!(ader_dblp, "f54_ader_dblp.hex");
fixture!(aint_fltp, "f54_aint_fltp.hex");
fixture!(aint_dblp, "f54_aint_dblp.hex");

// ------------------------------------------------------------ adynamicsmooth

fixture!(ads_default, "f54_ads_default.hex");
fixture!(ads_min, "f54_ads_min.hex");
fixture!(ads_max, "f54_ads_max.hex");
fixture!(ads_mid, "f54_ads_mid.hex");

// -------------------------------------------------------- compensationdelay

fixture!(comp_default, "f54_comp_default.hex");
fixture!(comp_neg, "f54_comp_neg.hex");
fixture!(comp_max, "f54_comp_max.hex");
fixture!(comp_mix, "f54_comp_mix.hex");

// --------------------------------------------------------------- crystalizer

fixture!(cry_fltp_default, "f54_cry_fltp_default.hex");
fixture!(cry_fltp_inv, "f54_cry_fltp_inv.hex");
fixture!(cry_dblp_max, "f54_cry_dblp_max.hex");
fixture!(cry_dblp_min, "f54_cry_dblp_min.hex");
fixture!(cry_flt_mid, "f54_cry_flt_mid.hex");
fixture!(cry_dbl_mid, "f54_cry_dbl_mid.hex");

// ------------------------------------------------------------------- earwax

fixture!(earwax_default, "f54_earwax_default.hex");

// ------------------------------------------------------------------ harness

const SR: i32 = 44100;
const CH: usize = 2;
const LAYOUT_STEREO: u64 = 3;
/// Source framing of every oracle run (`aevalsrc` n=500).
const FRAME_NS: usize = 500;

fn audio_link(fmt: i32) -> Link {
    let mut l = Link::new(MEDIA_AUDIO);
    l.format = fmt;
    l.channels = CH as i32;
    l.sample_rate = SR;
    l.channel_layout = LAYOUT_STEREO;
    l.time_base = AVRational::new(1, SR);
    l
}

/// Build a frame of `fmt` from packed (interleaved) little-endian samples,
/// de-interleaving when the target format is planar.
fn frame_from_packed(raw: &[u8], fmt: i32, ns: usize) -> AVFrame {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    assert!(raw.len() >= ns * CH * bps, "short raw input");
    let mut f = AVFrame::new();
    f.format = fmt;
    f.channels = CH as i32;
    f.channel_layout = LAYOUT_STEREO;
    f.sample_rate = SR;
    f.time_base = AVRational::new(1, SR);
    f.nb_samples = ns as i32;
    if av_sample_fmt_is_planar(fmt) {
        for ch in 0..CH {
            let mut buf = vec![0u8; ns * bps];
            for i in 0..ns {
                let so = (i * CH + ch) * bps;
                buf[i * bps..(i + 1) * bps].copy_from_slice(&raw[so..so + bps]);
            }
            f.linesize[ch] = buf.len() as i32;
            f.buf[ch] = Some(AVBuffer::from_bytes(&buf));
        }
    } else {
        let buf = raw[..ns * CH * bps].to_vec();
        f.linesize[0] = buf.len() as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&buf));
    }
    f
}

/// Serialize a frame back to packed (interleaved) little-endian samples.
fn frame_to_packed(f: &AVFrame) -> Vec<u8> {
    let fmt = f.format;
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let ns = f.nb_samples.max(0) as usize;
    if av_sample_fmt_is_planar(fmt) {
        let mut out = vec![0u8; ns * CH * bps];
        for ch in 0..CH {
            let p = f.plane(ch);
            for i in 0..ns {
                let dof = (i * CH + ch) * bps;
                out[dof..dof + bps].copy_from_slice(&p[i * bps..(i + 1) * bps]);
            }
        }
        out
    } else {
        f.plane(0)[..ns * CH * bps].to_vec()
    }
}

/// Split a packed raw stream into frames of `ns` samples (last frame short).
fn split_frames(raw: &[u8], fmt: i32, ns: usize) -> Vec<AVFrame> {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let frame_bytes = ns * CH * bps;
    raw.chunks(frame_bytes)
        .enumerate()
        .map(|(i, chunk)| {
            let n = chunk.len() / (CH * bps);
            let mut f = frame_from_packed(chunk, fmt, n);
            f.pts = (i * ns) as i64;
            f
        })
        .collect()
}

/// Push a whole stream through a [`FilterInstance`] and pack the output.
fn run_filter(f: &mut dyn FilterInstance, link: &Link, frames: Vec<AVFrame>) -> Vec<u8> {
    f.configure(link).unwrap();
    let mut out = Vec::new();
    for fr in frames {
        let o = f.filter_frame(link, fr).unwrap();
        out.extend(frame_to_packed(&o));
    }
    out
}

// ==================================================== aderivative/aintegral

#[test]
fn aderivative_oracle() {
    let cases: [(i32, Vec<u8>, Vec<u8>); 4] = [
        (AV_SAMPLE_FMT_S16P, in_s16p(), ader_s16p()),
        (AV_SAMPLE_FMT_FLTP, in_fltp(), ader_fltp()),
        (AV_SAMPLE_FMT_S32P, in_s32p(), ader_s32p()),
        (AV_SAMPLE_FMT_DBLP, in_dblp(), ader_dblp()),
    ];
    for (fmt, input, want) in cases {
        let link = audio_link(fmt);
        let mut f = ADerivativeFilter::parse("").unwrap();
        let got = run_filter(&mut *f, &link, split_frames(&input, fmt, FRAME_NS));
        assert_bytes_eq(&format!("aderivative fmt={fmt}"), &got, &want);
    }
}

#[test]
fn aintegral_oracle() {
    let cases: [(i32, Vec<u8>, Vec<u8>); 2] = [
        (AV_SAMPLE_FMT_FLTP, in_fltp(), aint_fltp()),
        (AV_SAMPLE_FMT_DBLP, in_dblp(), aint_dblp()),
    ];
    for (fmt, input, want) in cases {
        let link = audio_link(fmt);
        let mut f = ADerivativeFilter::parse_integral("").unwrap();
        let got = run_filter(&mut *f, &link, split_frames(&input, fmt, FRAME_NS));
        assert_bytes_eq(&format!("aintegral fmt={fmt}"), &got, &want);
    }
}

#[test]
fn aderivative_options_and_formats() {
    // No options: any argument is rejected.
    assert!(ADerivativeFilter::parse("").is_ok());
    assert!(ADerivativeFilter::parse("0").is_err());
    assert!(ADerivativeFilter::parse("foo=1").is_err());
    // aderivative rejects formats outside its list, aintegral only accepts
    // fltp/dblp.
    let mut f = ADerivativeFilter::parse("").unwrap();
    let fr = frame_from_packed(&in_flt(), AV_SAMPLE_FMT_FLT, 10);
    assert_eq!(
        f.filter_frame(&audio_link(AV_SAMPLE_FMT_FLT), fr).err(),
        Some(-22)
    );
    let mut f = ADerivativeFilter::parse_integral("").unwrap();
    let fr = frame_from_packed(&in_s16p(), AV_SAMPLE_FMT_S16P, 10);
    assert_eq!(
        f.filter_frame(&audio_link(AV_SAMPLE_FMT_S16P), fr).err(),
        Some(-22)
    );
    // Names and pad lists.
    assert_eq!(ADerivativeFilter::parse("").unwrap().name(), "aderivative");
    assert_eq!(
        ADerivativeFilter::parse_integral("").unwrap().name(),
        "aintegral"
    );
    assert_eq!(
        ADerivativeFilter::parse("").unwrap().inputs()[0].formats,
        vec![
            AV_SAMPLE_FMT_S16P,
            AV_SAMPLE_FMT_FLTP,
            AV_SAMPLE_FMT_S32P,
            AV_SAMPLE_FMT_DBLP
        ]
    );
    assert_eq!(
        ADerivativeFilter::parse_integral("").unwrap().inputs()[0].formats,
        vec![AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP]
    );
}

#[test]
fn aderivative_disabled_passthrough() {
    let link = audio_link(AV_SAMPLE_FMT_FLTP);
    let mut f = ADerivativeFilter::parse("").unwrap();
    f.disabled = true;
    let input = split_frames(&in_fltp(), AV_SAMPLE_FMT_FLTP, FRAME_NS);
    let got = run_filter(&mut *f, &link, input.clone());
    let want: Vec<u8> = input.iter().flat_map(frame_to_packed).collect();
    assert_bytes_eq("disabled passthrough", &got, &want);
}

// ========================================================== adynamicsmooth

#[test]
fn adynamicsmooth_oracle() {
    let cases: [(&str, Vec<u8>); 4] = [
        ("", ads_default()),
        ("sensitivity=0:basefreq=2", ads_min()),
        ("sensitivity=1000000:basefreq=1000000", ads_max()),
        ("5:1000", ads_mid()),
    ];
    let link = audio_link(AV_SAMPLE_FMT_DBLP);
    for (args, want) in cases {
        let mut f = ADynamicSmoothFilter::parse(args).unwrap();
        let got = run_filter(
            &mut *f,
            &link,
            split_frames(&in_dblp(), AV_SAMPLE_FMT_DBLP, FRAME_NS),
        );
        assert_bytes_eq(&format!("adynamicsmooth {args:?}"), &got, &want);
    }
}

#[test]
fn adynamicsmooth_options_and_formats() {
    let f = ADynamicSmoothFilter::parse("").unwrap();
    assert_eq!(f.sensitivity, 2.0);
    assert_eq!(f.basefreq, 22050.0);
    assert!(ADynamicSmoothFilter::parse("sensitivity=0:basefreq=2").is_ok());
    assert!(ADynamicSmoothFilter::parse("sensitivity=1000000:basefreq=1000000").is_ok());
    assert!(ADynamicSmoothFilter::parse("sensitivity=-1").is_err());
    assert!(ADynamicSmoothFilter::parse("basefreq=1.5").is_err());
    // dblp only.
    let mut f = ADynamicSmoothFilter::parse("").unwrap();
    let fr = frame_from_packed(&in_flt(), AV_SAMPLE_FMT_FLT, 10);
    assert_eq!(
        f.filter_frame(&audio_link(AV_SAMPLE_FMT_FLT), fr).err(),
        Some(-22)
    );
}

// ====================================================== compensationdelay

#[test]
fn compensationdelay_oracle() {
    let cases: [(&str, Vec<u8>); 4] = [
        ("", comp_default()),
        ("mm=10:cm=50:m=1:dry=0.25:wet=0.75:temp=-50", comp_neg()),
        ("m=2:temp=50:dry=1:wet=0", comp_max()),
        ("cm=100:mm=10:temp=0", comp_mix()),
    ];
    let link = audio_link(AV_SAMPLE_FMT_DBLP);
    for (args, want) in cases {
        let mut f = CompensationDelayFilter::parse(args).unwrap();
        let got = run_filter(
            &mut *f,
            &link,
            split_frames(&in_dblp(), AV_SAMPLE_FMT_DBLP, FRAME_NS),
        );
        assert_bytes_eq(&format!("compensationdelay {args:?}"), &got, &want);
    }
}

#[test]
fn compensationdelay_options_and_formats() {
    let f = CompensationDelayFilter::parse("").unwrap();
    assert_eq!(f.distance_mm, 0);
    assert_eq!(f.distance_cm, 0);
    assert_eq!(f.distance_m, 0);
    assert_eq!(f.dry, 0.0);
    assert_eq!(f.wet, 1.0);
    assert_eq!(f.temp, 20);
    // Ranges of every option.
    assert!(CompensationDelayFilter::parse("mm=0:cm=0:m=0:dry=0:wet=0:temp=-50").is_ok());
    assert!(CompensationDelayFilter::parse("mm=10:cm=100:m=100:dry=1:wet=1:temp=50").is_ok());
    assert!(CompensationDelayFilter::parse("mm=11").is_err());
    assert!(CompensationDelayFilter::parse("cm=101").is_err());
    assert!(CompensationDelayFilter::parse("m=101").is_err());
    assert!(CompensationDelayFilter::parse("dry=1.5").is_err());
    assert!(CompensationDelayFilter::parse("wet=-0.5").is_err());
    assert!(CompensationDelayFilter::parse("temp=51").is_err());
    // Positional shorthand in option-table order.
    let f = CompensationDelayFilter::parse("10:50:1:0.25:0.75:-50").unwrap();
    assert_eq!(f.distance_mm, 10);
    assert_eq!(f.distance_cm, 50);
    assert_eq!(f.distance_m, 1);
    assert_eq!(f.dry, 0.25);
    assert_eq!(f.wet, 0.75);
    assert_eq!(f.temp, -50);
    // Delay line: zero distance means zero delay; a positive distance
    // delays by a positive number of samples.
    let mut f = CompensationDelayFilter::parse("").unwrap();
    f.configure(&audio_link(AV_SAMPLE_FMT_DBLP)).unwrap();
    assert_eq!(f.delay_samples(), 0);
    let mut f = CompensationDelayFilter::parse("m=1").unwrap();
    f.configure(&audio_link(AV_SAMPLE_FMT_DBLP)).unwrap();
    assert!(f.delay_samples() > 0);
    // dblp only.
    let mut f = CompensationDelayFilter::parse("").unwrap();
    let fr = frame_from_packed(&in_flt(), AV_SAMPLE_FMT_FLT, 10);
    assert_eq!(
        f.filter_frame(&audio_link(AV_SAMPLE_FMT_FLT), fr).err(),
        Some(-22)
    );
}

// ============================================================= crystalizer

#[test]
fn crystalizer_oracle() {
    let cases: [(i32, &str, Vec<u8>, Vec<u8>); 6] = [
        (AV_SAMPLE_FMT_FLTP, "", in_fltp(), cry_fltp_default()),
        (AV_SAMPLE_FMT_FLTP, "i=-3.5:c=0", in_fltp(), cry_fltp_inv()),
        (AV_SAMPLE_FMT_DBLP, "i=10:c=1", in_dblp(), cry_dblp_max()),
        (AV_SAMPLE_FMT_DBLP, "i=-10:c=0", in_dblp(), cry_dblp_min()),
        (AV_SAMPLE_FMT_FLT, "i=0.5:c=0", in_flt(), cry_flt_mid()),
        (AV_SAMPLE_FMT_DBL, "i=-0.5:c=1", in_dbl(), cry_dbl_mid()),
    ];
    for (fmt, args, input, want) in cases {
        let link = audio_link(fmt);
        let mut f = CrystalizerFilter::parse(args).unwrap();
        let got = run_filter(&mut *f, &link, split_frames(&input, fmt, FRAME_NS));
        assert_bytes_eq(&format!("crystalizer fmt={fmt} {args:?}"), &got, &want);
    }
}

#[test]
fn crystalizer_options_and_formats() {
    let f = CrystalizerFilter::parse("").unwrap();
    assert_eq!(f.intensity, 2.0);
    assert!(f.clip);
    assert!(CrystalizerFilter::parse("i=-10:c=0").is_ok());
    assert!(CrystalizerFilter::parse("i=10").is_ok());
    assert!(CrystalizerFilter::parse("i=10.5").is_err());
    assert!(!CrystalizerFilter::parse("c=off").unwrap().clip);
    assert!(CrystalizerFilter::parse("c=2").is_err());
    // Formats outside flt/fltp/dbl/dblp are rejected.
    let mut f = CrystalizerFilter::parse("").unwrap();
    let fr = frame_from_packed(&in_s16p(), AV_SAMPLE_FMT_S16P, 10);
    assert_eq!(
        f.filter_frame(&audio_link(AV_SAMPLE_FMT_S16P), fr).err(),
        Some(-22)
    );
}

#[test]
fn crystalizer_disabled_is_neutral_first_frame() {
    // ctx->is_disabled forces mult = 0, which makes the filter a
    // passthrough for both the inverse and noinverse branches.
    let link = audio_link(AV_SAMPLE_FMT_FLTP);
    let mut f = CrystalizerFilter::parse("").unwrap();
    f.disabled = true;
    let frames = split_frames(&in_fltp(), AV_SAMPLE_FMT_FLTP, FRAME_NS);
    let first = frames[0].clone();
    let o = f.filter_frame(&link, first).unwrap();
    assert_bytes_eq("disabled first frame", &frame_to_packed(&o), &frame_to_packed(&frames[0]));
}

#[test]
fn crystalizer_small_frames_match() {
    // `prev` carries across frames: replaying the same samples in 7-sample
    // frames must reproduce the 500-sample oracle output.
    let link = audio_link(AV_SAMPLE_FMT_FLTP);
    let mut f = CrystalizerFilter::parse("i=-3.5:c=0").unwrap();
    let got = run_filter(
        &mut *f,
        &link,
        split_frames(&in_fltp(), AV_SAMPLE_FMT_FLTP, 7),
    );
    assert_bytes_eq("crystalizer 7-sample frames", &got, &cry_fltp_inv());
}

// ================================================================= earwax

#[test]
fn earwax_oracle() {
    let link = audio_link(AV_SAMPLE_FMT_S16P);
    let mut f = EarwaxFilter::parse("").unwrap();
    let got = run_filter(
        &mut *f,
        &link,
        split_frames(&in_s16p(), AV_SAMPLE_FMT_S16P, FRAME_NS),
    );
    assert_bytes_eq("earwax", &got, &earwax_default());
}

#[test]
fn earwax_small_frames_match() {
    // The 32-tap FIR state is streaming: replaying the same samples in
    // 10-sample frames (below NUMTAPS, the memmove branch) must reproduce
    // the 500-sample oracle output.
    let link = audio_link(AV_SAMPLE_FMT_S16P);
    let mut f = EarwaxFilter::parse("").unwrap();
    let got = run_filter(
        &mut *f,
        &link,
        split_frames(&in_s16p(), AV_SAMPLE_FMT_S16P, 10),
    );
    assert_bytes_eq("earwax 10-sample frames", &got, &earwax_default());
}

#[test]
fn earwax_options_and_formats() {
    assert!(EarwaxFilter::parse("").is_ok());
    assert!(EarwaxFilter::parse("x=1").is_err());
    let pads = EarwaxFilter::parse("").unwrap().inputs().to_vec();
    assert_eq!(pads[0].formats, vec![AV_SAMPLE_FMT_S16P]);
    assert_eq!(pads[0].channel_counts, vec![2]);
    assert_eq!(pads[0].sample_rates, vec![44100]);
    // Wrong format.
    let mut f = EarwaxFilter::parse("").unwrap();
    let fr = frame_from_packed(&in_fltp(), AV_SAMPLE_FMT_FLTP, 10);
    assert_eq!(
        f.filter_frame(&audio_link(AV_SAMPLE_FMT_FLTP), fr).err(),
        Some(-22)
    );
    // Wrong sample rate.
    let mut f = EarwaxFilter::parse("").unwrap();
    let fr = frame_from_packed(&in_s16p(), AV_SAMPLE_FMT_S16P, 10);
    let mut l = audio_link(AV_SAMPLE_FMT_S16P);
    l.sample_rate = 48000;
    assert_eq!(f.filter_frame(&l, fr).err(), Some(-22));
}

// =================================================================== misc

#[test]
fn filter_names_and_pads() {
    let filters: [Box<dyn FilterInstance>; 5] = [
        ADerivativeFilter::parse("").unwrap(),
        ADynamicSmoothFilter::parse("").unwrap(),
        CompensationDelayFilter::parse("").unwrap(),
        CrystalizerFilter::parse("").unwrap(),
        EarwaxFilter::parse("").unwrap(),
    ];
    let names: Vec<&str> = filters.iter().map(|f| f.name()).collect();
    assert_eq!(
        names,
        vec!["aderivative", "adynamicsmooth", "compensationdelay", "crystalizer", "earwax"]
    );
    for f in &filters {
        assert_eq!(f.inputs().len(), 1);
        assert_eq!(f.outputs().len(), 1);
        assert_eq!(f.inputs()[0].media_type, MEDIA_AUDIO);
        assert_eq!(f.outputs()[0].media_type, MEDIA_AUDIO);
        assert_eq!(f.inputs()[0].name, "default");
        assert_eq!(f.outputs()[0].name, "default");
    }
}
