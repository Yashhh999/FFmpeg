//! Oracle differential for the filters53 filters (asetnsamples, dcshift,
//! extrastereo, haas, stereowiden).
//!
//! Fixtures under `tests/fixtures/` (`f53_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w163_filters53`
//! from pinned `aevalsrc` multitone inputs (44100 Hz stereo, packed
//! little-endian s16/s32/f32/f64), every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and an explicit
//! chain:
//!
//! * `aformat=...,asetnsamples=n=500:p=0,<filter>` for dcshift (s32p),
//!   extrastereo (flt), haas (dbl) and stereowiden (flt);
//! * `asetnsamples=n=700:p=0,asetnsamples=<test>,ashowinfo` for
//!   asetnsamples: the first filter pins the input framing the test
//!   replays, the second is the filter under test, and `ashowinfo` records
//!   the exact output `nb_samples` sequence
//!   (`f53_asns_*_sizes.txt.hex`).
//!
//! Every comparison is byte-exact (full raw output stream) plus, for
//! asetnsamples, the exact output frame-size sequence; no ffmpeg is needed
//! at test time.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow,
    clippy::assert_is_empty
)]

use rustmpeg_filter::filters53::{
    AsetNsamplesFilter, DcShiftFilter, ExtraStereoFilter, HaasFilter, StereoWidenFilter,
    HAAS_SOURCE_LEFT, HAAS_SOURCE_MID, HAAS_SOURCE_SIDE,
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

fn text_of(fixture: &[u8]) -> String {
    String::from_utf8(fixture.to_vec()).unwrap()
}

// ------------------------------------------------------------------ inputs

fixture!(in_s16, "f53_in_s16.hex");
fixture!(in_s32, "f53_in_s32.hex");
fixture!(in_flt, "f53_in_flt.hex");
fixture!(in_dbl, "f53_in_dbl.hex");

const SR: i32 = 44100;
const CH: usize = 2;
const LAYOUT_STEREO: u64 = 3;
/// Input framing used by every non-asetnsamples oracle run.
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

// ============================================================ asetnsamples

fixture!(asns_default, "f53_asns_default.hex");
fixture!(asns_default_sizes, "f53_asns_default_sizes.txt.hex");
fixture!(asns_nopad, "f53_asns_nopad.hex");
fixture!(asns_nopad_sizes, "f53_asns_nopad_sizes.txt.hex");
fixture!(asns_100, "f53_asns_100.hex");
fixture!(asns_100_sizes, "f53_asns_100_sizes.txt.hex");
fixture!(asns_512_nopad, "f53_asns_512_nopad.hex");
fixture!(asns_512_nopad_sizes, "f53_asns_512_nopad_sizes.txt.hex");
fixture!(asns_pos, "f53_asns_pos.hex");
fixture!(asns_pos_sizes, "f53_asns_pos_sizes.txt.hex");

fn parse_sizes(fixture: &[u8]) -> Vec<i32> {
    text_of(fixture)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| l.parse().unwrap())
        .collect()
}

fn check_asns(args: &str, want: &[u8], want_sizes: &[u8]) {
    let link = audio_link(AV_SAMPLE_FMT_S16);
    let mut f = AsetNsamplesFilter::parse(args).unwrap();
    let mut out = Vec::new();
    for fr in split_frames(&in_s16(), AV_SAMPLE_FMT_S16, 700) {
        out.extend(f.push_frame(&link, fr).unwrap());
    }
    out.extend(f.flush(&link, usize::MAX).unwrap());
    let sizes: Vec<i32> = out.iter().map(|f| f.nb_samples).collect();
    let raw: Vec<u8> = out.iter().flat_map(frame_to_packed).collect();
    assert_bytes_eq(&format!("asetnsamples {args:?} payload"), &raw, want);
    assert_eq!(
        sizes,
        parse_sizes(want_sizes),
        "asetnsamples {args:?} sizes"
    );
    // ff_filter_frame sets pts from the first queued frame; with a
    // contiguous input the output frame starts are the prefix sums.
    let pts: Vec<i64> = out.iter().map(|f| f.pts).collect();
    let mut want_pts = Vec::new();
    let mut acc = 0i64;
    for s in &sizes {
        want_pts.push(acc);
        acc += i64::from(*s);
    }
    assert_eq!(pts, want_pts, "asetnsamples {args:?} pts");
}

#[test]
fn asetnsamples_oracle() {
    check_asns("", &asns_default(), &asns_default_sizes());
    check_asns("n=1024:pad=0", &asns_nopad(), &asns_nopad_sizes());
    check_asns("n=100", &asns_100(), &asns_100_sizes());
    check_asns("n=512:p=0", &asns_512_nopad(), &asns_512_nopad_sizes());
    check_asns("2048:0", &asns_pos(), &asns_pos_sizes());
}

#[test]
fn asetnsamples_rechunks_exactly() {
    let link = audio_link(AV_SAMPLE_FMT_S16);
    let mut f = AsetNsamplesFilter::parse("n=1024").unwrap();
    // Feed a single 2000-sample frame: one full frame plus a padded tail.
    let fr = frame_from_packed(&in_s16()[..2000 * CH * 2], AV_SAMPLE_FMT_S16, 2000);
    let out = f.push_frame(&link, fr).unwrap();
    assert_eq!(
        out.iter().map(|f| f.nb_samples).collect::<Vec<_>>(),
        vec![1024]
    );
    assert_eq!(f.queued_samples(), 976);
    let tail = f.flush(&link, usize::MAX).unwrap();
    assert_eq!(
        tail.iter().map(|f| f.nb_samples).collect::<Vec<_>>(),
        vec![1024]
    );
}

#[test]
fn asetnsamples_positional_and_defaults() {
    let f = AsetNsamplesFilter::parse("").unwrap();
    assert_eq!(f.nb_out_samples, 1024);
    assert!(f.pad);
    let f = AsetNsamplesFilter::parse("777:0").unwrap();
    assert_eq!(f.nb_out_samples, 777);
    assert!(!f.pad);
    // Runtime option aliases.
    let f = AsetNsamplesFilter::parse("p=1:n=64").unwrap();
    assert_eq!(f.nb_out_samples, 64);
    assert!(f.pad);
}

#[test]
fn asetnsamples_disabled_passthrough() {
    let link = audio_link(AV_SAMPLE_FMT_S16);
    let mut f = AsetNsamplesFilter::parse("n=1024").unwrap();
    f.nb_out_samples_disabled = true;
    let fr = frame_from_packed(&in_s16()[..700 * CH * 2], AV_SAMPLE_FMT_S16, 700);
    let out = f.push_frame(&link, fr).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].nb_samples, 700);
    assert_bytes_eq(
        "disabled passthrough",
        &frame_to_packed(&out[0]),
        &in_s16()[..700 * CH * 2],
    );
}

// ================================================================= dcshift

fixture!(dcs_default, "f53_dcs_default.hex");
fixture!(dcs_shift05, "f53_dcs_shift05.hex");
fixture!(dcs_lim, "f53_dcs_lim.hex");
fixture!(dcs_neglim, "f53_dcs_neglim.hex");
fixture!(dcs_max, "f53_dcs_max.hex");
fixture!(dcs_min, "f53_dcs_min.hex");

#[test]
fn dcshift_oracle() {
    let link = audio_link(AV_SAMPLE_FMT_S32P);
    let cases: [(&str, &[u8]); 6] = [
        ("", &dcs_default()),
        ("shift=0.5", &dcs_shift05()),
        ("shift=0.5:limitergain=0.1", &dcs_lim()),
        ("shift=-0.5:limitergain=0.2", &dcs_neglim()),
        ("shift=1:limitergain=0", &dcs_max()),
        ("shift=-1", &dcs_min()),
    ];
    for (args, want) in cases {
        let mut f = DcShiftFilter::parse(args).unwrap();
        let got = run_filter(
            &mut *f,
            &link,
            split_frames(&in_s32(), AV_SAMPLE_FMT_S32P, FRAME_NS),
        );
        assert_bytes_eq(&format!("dcshift {args:?}"), &got, want);
    }
}

#[test]
fn dcshift_threshold_and_options() {
    let f = DcShiftFilter::parse("shift=0.5:limitergain=0.1").unwrap();
    let mut f = f;
    f.configure(&audio_link(AV_SAMPLE_FMT_S32P)).unwrap();
    assert_eq!(
        f.limiter_threshold(),
        f64::from(i32::MAX) * (1.0 - (0.5 - 0.1))
    );
    assert!(DcShiftFilter::parse("shift=-1").is_ok());
    assert!(DcShiftFilter::parse("shift=-1.5").is_err());
    assert!(DcShiftFilter::parse("limitergain=1").is_ok());
    assert!(DcShiftFilter::parse("limitergain=2").is_err());

    // Wrong sample format is rejected.
    let mut f = DcShiftFilter::parse("").unwrap();
    let mut fr = frame_from_packed(&in_flt(), AV_SAMPLE_FMT_FLT, FRAME_NS);
    fr.format = AV_SAMPLE_FMT_FLT;
    assert_eq!(
        f.filter_frame(&audio_link(AV_SAMPLE_FMT_FLT), fr).err(),
        Some(-22)
    );
}

// ============================================================= extrastereo

fixture!(es_default, "f53_es_default.hex");
fixture!(es_neg, "f53_es_neg.hex");
fixture!(es_max, "f53_es_max.hex");
fixture!(es_min, "f53_es_min.hex");

#[test]
fn extrastereo_oracle() {
    let link = audio_link(AV_SAMPLE_FMT_FLT);
    let cases: [(&str, &[u8]); 4] = [
        ("", &es_default()),
        ("m=-1.5:c=0", &es_neg()),
        ("m=10:c=1", &es_max()),
        ("m=-10:c=1", &es_min()),
    ];
    for (args, want) in cases {
        let mut f = ExtraStereoFilter::parse(args).unwrap();
        let got = run_filter(
            &mut *f,
            &link,
            split_frames(&in_flt(), AV_SAMPLE_FMT_FLT, FRAME_NS),
        );
        assert_bytes_eq(&format!("extrastereo {args:?}"), &got, want);
    }
}

#[test]
fn extrastereo_options_and_formats() {
    let f = ExtraStereoFilter::parse("").unwrap();
    assert_eq!(f.mult, 2.5);
    assert!(f.clip);
    assert!(ExtraStereoFilter::parse("m=-10").is_ok());
    assert!(ExtraStereoFilter::parse("m=10").is_ok());
    assert!(ExtraStereoFilter::parse("m=10.5").is_err());
    // c accepts opt.c's bool names.
    assert!(!ExtraStereoFilter::parse("c=off").unwrap().clip);
    // Format constraint: flt only.
    let mut f = ExtraStereoFilter::parse("").unwrap();
    let fr = frame_from_packed(&in_s16(), AV_SAMPLE_FMT_S16, FRAME_NS);
    assert_eq!(
        f.filter_frame(&audio_link(AV_SAMPLE_FMT_S16), fr).err(),
        Some(-22)
    );
}

// =================================================================== haas

fixture!(haas_default, "f53_haas_default.hex");
fixture!(haas_left, "f53_haas_left.hex");
fixture!(haas_side, "f53_haas_side.hex");
fixture!(haas_zero, "f53_haas_zero.hex");
fixture!(haas_bal, "f53_haas_bal.hex");
fixture!(haas_gain, "f53_haas_gain.hex");

#[test]
fn haas_oracle() {
    let link = audio_link(AV_SAMPLE_FMT_DBL);
    let cases: [(&str, &[u8]); 6] = [
        ("", &haas_default()),
        ("middle_source=left", &haas_left()),
        ("middle_source=side:middle_phase=1", &haas_side()),
        ("left_delay=0:right_delay=0", &haas_zero()),
        (
            "left_balance=1:right_balance=-1:left_gain=2:right_gain=0.5:left_phase=1:right_phase=0",
            &haas_bal(),
        ),
        ("level_in=2:level_out=0.5:side_gain=1.5", &haas_gain()),
    ];
    for (args, want) in cases {
        let mut f = HaasFilter::parse(args).unwrap();
        let got = run_filter(
            &mut *f,
            &link,
            split_frames(&in_dbl(), AV_SAMPLE_FMT_DBL, FRAME_NS),
        );
        assert_bytes_eq(&format!("haas {args:?}"), &got, want);
    }
}

#[test]
fn haas_options_and_formats() {
    let f = HaasFilter::parse("").unwrap();
    assert_eq!(f.middle_source, HAAS_SOURCE_MID);
    assert_eq!(f.level_in, 1.0);
    assert_eq!(f.left_delay, 2.05);
    assert_eq!(f.right_delay, 2.12);
    assert!(f.right_phase);
    assert!(!f.left_phase);
    // Named source constants and numeric forms.
    assert_eq!(
        HaasFilter::parse("middle_source=left")
            .unwrap()
            .middle_source,
        HAAS_SOURCE_LEFT
    );
    assert_eq!(
        HaasFilter::parse("middle_source=3").unwrap().middle_source,
        HAAS_SOURCE_SIDE
    );
    assert!(HaasFilter::parse("middle_source=4").is_err());
    // Format constraint: packed double only.
    let mut f = HaasFilter::parse("").unwrap();
    let fr = frame_from_packed(&in_flt(), AV_SAMPLE_FMT_FLT, FRAME_NS);
    assert_eq!(
        f.filter_frame(&audio_link(AV_SAMPLE_FMT_FLT), fr).err(),
        Some(-22)
    );
}

// ============================================================ stereowiden

fixture!(sw_default, "f53_sw_default.hex");
fixture!(sw_delay1, "f53_sw_delay1.hex");
fixture!(sw_delay100, "f53_sw_delay100.hex");
fixture!(sw_wet, "f53_sw_wet.hex");
fixture!(sw_dry, "f53_sw_dry.hex");

#[test]
fn stereowiden_oracle() {
    let link = audio_link(AV_SAMPLE_FMT_FLT);
    let cases: [(&str, &[u8]); 5] = [
        ("", &sw_default()),
        ("delay=1", &sw_delay1()),
        ("delay=100", &sw_delay100()),
        ("feedback=0.9:crossfeed=0.8:drymix=0", &sw_wet()),
        ("feedback=0:crossfeed=0:drymix=1", &sw_dry()),
    ];
    for (args, want) in cases {
        let mut f = StereoWidenFilter::parse(args).unwrap();
        let got = run_filter(
            &mut *f,
            &link,
            split_frames(&in_flt(), AV_SAMPLE_FMT_FLT, FRAME_NS),
        );
        assert_bytes_eq(&format!("stereowiden {args:?}"), &got, want);
    }
}

#[test]
fn stereowiden_options_and_formats() {
    let f = StereoWidenFilter::parse("").unwrap();
    assert_eq!(f.delay, 20.0);
    assert_eq!(f.feedback, 0.3);
    assert_eq!(f.crossfeed, 0.3);
    assert_eq!(f.drymix, 0.8);
    assert!(StereoWidenFilter::parse("delay=1").is_ok());
    assert!(StereoWidenFilter::parse("delay=100").is_ok());
    assert!(StereoWidenFilter::parse("delay=101").is_err());
    // Format constraint: flt only.
    let mut f = StereoWidenFilter::parse("").unwrap();
    let fr = frame_from_packed(&in_s32(), AV_SAMPLE_FMT_S32, FRAME_NS);
    assert_eq!(
        f.filter_frame(&audio_link(AV_SAMPLE_FMT_S32), fr).err(),
        Some(-22)
    );
}

// ============================================================ shared misc

#[test]
fn filter_names_and_pads() {
    let filters: [Box<dyn FilterInstance>; 5] = [
        AsetNsamplesFilter::parse("").unwrap(),
        DcShiftFilter::parse("").unwrap(),
        ExtraStereoFilter::parse("").unwrap(),
        HaasFilter::parse("").unwrap(),
        StereoWidenFilter::parse("").unwrap(),
    ];
    let names = [
        "asetnsamples",
        "dcshift",
        "extrastereo",
        "haas",
        "stereowiden",
    ];
    for (f, name) in filters.iter().zip(names) {
        assert_eq!(f.name(), name);
        assert_eq!(f.inputs()[0].media_type, MEDIA_AUDIO);
        assert_eq!(f.outputs()[0].media_type, MEDIA_AUDIO);
    }
    // Advertised sample formats.
    assert_eq!(
        filters[1].inputs()[0].formats,
        vec![AV_SAMPLE_FMT_S32P],
        "dcshift"
    );
    assert_eq!(filters[2].inputs()[0].formats, vec![AV_SAMPLE_FMT_FLT]);
    assert_eq!(filters[3].inputs()[0].formats, vec![AV_SAMPLE_FMT_DBL]);
    assert_eq!(filters[4].inputs()[0].formats, vec![AV_SAMPLE_FMT_FLT]);
    // Stereo-only pads where upstream restricts the layout.
    for i in 2..5 {
        assert_eq!(filters[i].inputs()[0].channel_counts, vec![2]);
        assert_eq!(filters[i].outputs()[0].channel_counts, vec![2]);
    }
    // asetnsamples accepts everything.
    assert!(filters[0].inputs()[0].formats.is_empty());
    assert!(filters[0].inputs()[0].channel_counts.is_empty());
}

#[test]
fn shared_buffer_input_is_not_modified() {
    // C copies when av_frame_is_writable() is false; the shared clone keeps
    // the original bytes.
    let link = audio_link(AV_SAMPLE_FMT_FLT);
    let fr = frame_from_packed(&in_flt(), AV_SAMPLE_FMT_FLT, FRAME_NS);
    let shared = fr.clone();
    let original = frame_to_packed(&shared);
    let mut f = ExtraStereoFilter::parse("m=2").unwrap();
    let o = f.filter_frame(&link, fr).unwrap();
    assert_eq!(frame_to_packed(&shared), original);
    assert_ne!(frame_to_packed(&o), original);
}
