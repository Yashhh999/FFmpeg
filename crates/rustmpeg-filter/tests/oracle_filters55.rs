//! Oracle differential for the filters55 filters (tremolo, adenorm,
//! aphaser, apulsator, volumedetect).
//!
//! Fixtures under `tests/fixtures/` (`f55_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w166_filters55`
//! from a pinned `aevalsrc` multitone input (44100 Hz stereo, 0.05 s,
//! `0.4*sin(2*PI*440*t)+0.2*sin(2*PI*1234*t)` /
//! `0.3*sin(2*PI*321*t)+0.1*sin(2*PI*7777*t)`), every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and an explicit
//! chain:
//!
//! * `aformat=sample_fmts=<fmt>:channel_layouts=stereo,<filter>` for tremolo
//!   (dbl), adenorm (fltp/dblp), aphaser (dbl..s16p) and apulsator (dbl);
//! * `aformat=sample_fmts=<s16|s16p>,volumedetect` for volumedetect, whose
//!   expected INFO lines are stored as text
//!   (`f55_vd_*.txt.hex`, prefix `[Parsed_volumedetect_N @ 0x...]` stripped,
//!   the initial empty `n_samples: 0` block dropped).
//!
//! The packed raw inputs are replayed as 500-sample frames in this test;
//! every fixture was re-checked to be invariant under the input framing
//! (re-running the oracle with `asetnsamples=n=333` inserted gives the same
//! bytes), so frame boundaries cannot hide a state bug. Every comparison is
//! byte-exact (full raw output stream); no ffmpeg is needed at test time.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::filters55::{
    ADenormFilter, APhaserFilter, APulsatorFilter, TremoloFilter, VolumeDetectFilter,
    ADENORM_AC, ADENORM_DC, ADENORM_PS, ADENORM_SQ, APULSATOR_SAWDOWN, APULSATOR_SAWUP,
    APULSATOR_SINE, APULSATOR_SQUARE, APULSATOR_TRIANGLE, APULSATOR_UNIT_BPM, APULSATOR_UNIT_HZ,
    APULSATOR_UNIT_MS, WAVE_SIN, WAVE_TRI,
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

fixture!(in_dbl, "f55_in_dbl.hex");
fixture!(in_flt, "f55_in_flt.hex");
fixture!(in_s16, "f55_in_s16.hex");
fixture!(in_s32, "f55_in_s32.hex");

const SR: i32 = 44100;
const CH: usize = 2;
const LAYOUT_STEREO: u64 = 3;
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

// ================================================================= tremolo

fixture!(trem_default, "f55_trem_default.hex");
fixture!(trem_1000, "f55_trem_1000.hex");
fixture!(trem_slow, "f55_trem_slow.hex");
fixture!(trem_fast, "f55_trem_fast.hex");
fixture!(trem_pos, "f55_trem_pos.hex");

#[test]
fn tremolo_oracle() {
    let link = audio_link(AV_SAMPLE_FMT_DBL);
    let cases: [(&str, &[u8]); 5] = [
        ("", &trem_default()),
        ("f=1000:d=0.25", &trem_1000()),
        ("f=0.1:d=1", &trem_slow()),
        ("f=20000:d=0", &trem_fast()),
        ("13:0.75", &trem_pos()),
    ];
    for (args, want) in cases {
        let mut f = TremoloFilter::parse(args).unwrap();
        let got = run_filter(
            &mut *f,
            &link,
            split_frames(&in_dbl(), AV_SAMPLE_FMT_DBL, FRAME_NS),
        );
        assert_bytes_eq(&format!("tremolo {args:?}"), &got, want);
    }
}

#[test]
fn tremolo_table_matches_generator() {
    let f = TremoloFilter::parse("f=1000:d=0.5").unwrap();
    let mut f = f;
    f.configure(&audio_link(AV_SAMPLE_FMT_DBL)).unwrap();
    // table_size = lrint(44100 / 1000 + 0.5) = 45
    assert_eq!(f.table.len(), 45);
    // offset = 1 - 0.25 = 0.75; table[i] in [1 - |offset| .. 1] + offset.
    for &v in &f.table {
        assert!((0.25..=1.0).contains(&v), "{v}");
    }
    // Deterministic table: the same options rebuild the same values.
    let mut g = TremoloFilter::parse("f=1000:d=0.5").unwrap();
    g.configure(&audio_link(AV_SAMPLE_FMT_DBL)).unwrap();
    assert_eq!(f.table, g.table);
}

// ================================================================= adenorm

fixture!(aden_default, "f55_aden_default.hex");
fixture!(aden_ac, "f55_aden_ac.hex");
fixture!(aden_sq, "f55_aden_sq.hex");
fixture!(aden_ps, "f55_aden_ps.hex");
fixture!(aden_pos, "f55_aden_pos.hex");

#[test]
fn adenorm_oracle() {
    let cases: [(&str, i32, &[u8]); 5] = [
        ("", AV_SAMPLE_FMT_FLTP, &aden_default()),
        ("type=ac:level=-200", AV_SAMPLE_FMT_FLTP, &aden_ac()),
        ("type=square:level=-120", AV_SAMPLE_FMT_DBLP, &aden_sq()),
        ("type=pulse:level=-451", AV_SAMPLE_FMT_DBLP, &aden_ps()),
        ("-300:2", AV_SAMPLE_FMT_FLTP, &aden_pos()),
    ];
    for (args, fmt, want) in cases {
        let link = audio_link(fmt);
        let raw = if fmt == AV_SAMPLE_FMT_FLTP {
            in_flt()
        } else {
            in_dbl()
        };
        let mut f = ADenormFilter::parse(args).unwrap();
        let got = run_filter(&mut *f, &link, split_frames(&raw, fmt, FRAME_NS));
        assert_bytes_eq(&format!("adenorm {args:?}"), &got, want);
    }
}

#[test]
fn adenorm_sample_patterns() {
    // ac alternates the offset sign every sample, exactly like C's
    // ((N + n) & 1) over the running total.
    let mut f = ADenormFilter::parse("type=ac:level=-90").unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBLP);
    let raw = vec![0u8; 3 * FRAME_NS * CH * 8];
    let frames = split_frames(&raw, AV_SAMPLE_FMT_DBLP, FRAME_NS);
    let out = run_filter(&mut *f, &link, frames);
    let first = f64::from_le_bytes(out[0..8].try_into().unwrap());
    // Packed output: [ch0 s0, ch1 s0, ch0 s1, ...]; read ch0 s1.
    let second = f64::from_le_bytes(out[16..24].try_into().unwrap());
    assert!(first > 0.0);
    assert!(second < 0.0);
    assert_eq!(first, -second);
    // Three 500-sample frames were fed.
    assert_eq!(f.in_samples, 1500);
}

// ================================================================= aphaser

fixture!(aph_dbl, "f55_aph_dbl.hex");
fixture!(aph_dblp, "f55_aph_dblp.hex");
fixture!(aph_flt, "f55_aph_flt.hex");
fixture!(aph_fltp, "f55_aph_fltp.hex");
fixture!(aph_s16, "f55_aph_s16.hex");
fixture!(aph_s32p, "f55_aph_s32p.hex");

#[test]
fn aphaser_oracle() {
    let cases: [(&str, i32, &[u8], &[u8]); 6] = [
        ("", AV_SAMPLE_FMT_DBL, &in_dbl(), &aph_dbl()),
        (
            "in_gain=0.8:out_gain=1.5:delay=5:decay=0.9:speed=2",
            AV_SAMPLE_FMT_DBLP,
            &in_dbl(),
            &aph_dblp(),
        ),
        ("delay=0.5:type=sinusoidal", AV_SAMPLE_FMT_FLT, &in_flt(), &aph_flt()),
        ("type=s:decay=0:in_gain=1", AV_SAMPLE_FMT_FLTP, &in_flt(), &aph_fltp()),
        ("delay=1:decay=0.5:out_gain=2", AV_SAMPLE_FMT_S16, &in_s16(), &aph_s16()),
        ("0.2:0.5:2:0.3:1:s", AV_SAMPLE_FMT_S32P, &in_s32(), &aph_s32p()),
    ];
    for (args, fmt, raw, want) in cases {
        let link = audio_link(fmt);
        let mut f = APhaserFilter::parse(args).unwrap();
        let got = run_filter(&mut *f, &link, split_frames(raw, fmt, FRAME_NS));
        assert_bytes_eq(&format!("aphaser {args:?}"), &got, want);
    }
}

#[test]
fn aphaser_config() {
    let mut f = APhaserFilter::parse("delay=3:speed=0.5").unwrap();
    f.configure(&audio_link(AV_SAMPLE_FMT_DBL)).unwrap();
    // delay_buffer_length = 3 * 0.001 * 44100 + 0.5 = 132.8 -> 132
    assert_eq!(f.delay_buffer_length, 132);
    // modulation_buffer_length = 44100 / 0.5 + 0.5 = 88200.5 -> 88200
    assert_eq!(f.modulation_buffer_length, 88200);
    assert_eq!(f.modulation_buffer.len(), 88200);
    // Tri table values stay within [1, delay_buffer_length].
    for &v in &f.modulation_buffer {
        assert!((1..=132).contains(&v), "{v}");
    }
    // delay=0 is rejected at configure time (delay_buffer_length <= 0).
    let mut g = APhaserFilter::parse("delay=0").unwrap();
    assert_eq!(g.configure(&audio_link(AV_SAMPLE_FMT_DBL)).err(), Some(-22));
}

// =============================================================== apulsator

fixture!(apul_default, "f55_apul_default.hex");
fixture!(apul_tri, "f55_apul_tri.hex");
fixture!(apul_square, "f55_apul_square.hex");
fixture!(apul_sawup, "f55_apul_sawup.hex");
fixture!(apul_sawdown, "f55_apul_sawdown.hex");
fixture!(apul_ms, "f55_apul_ms.hex");
fixture!(apul_pos, "f55_apul_pos.hex");

#[test]
fn apulsator_oracle() {
    let link = audio_link(AV_SAMPLE_FMT_DBL);
    let cases: [(&str, &[u8]); 7] = [
        ("", &apul_default()),
        ("mode=triangle:amount=0.5", &apul_tri()),
        (
            "mode=square:offset_l=0.2:offset_r=0.8:width=2",
            &apul_square(),
        ),
        ("mode=sawup:timing=hz:hz=5", &apul_sawup()),
        ("mode=sawdown:timing=bpm:bpm=90", &apul_sawdown()),
        ("timing=ms:ms=250:level_in=2:level_out=0.5", &apul_ms()),
        (
            "1:2:3:0.3:0.2:0.9:1.5:1:100:10:0.3",
            &apul_pos(),
        ),
    ];
    for (args, want) in cases {
        let mut f = APulsatorFilter::parse(args).unwrap();
        let got = run_filter(
            &mut *f,
            &link,
            split_frames(&in_dbl(), AV_SAMPLE_FMT_DBL, FRAME_NS),
        );
        assert_bytes_eq(&format!("apulsator {args:?}"), &got, want);
    }
}

#[test]
fn apulsator_constants_and_lfo() {
    assert_eq!(APULSATOR_SINE, 0);
    assert_eq!(APULSATOR_TRIANGLE, 1);
    assert_eq!(APULSATOR_SQUARE, 2);
    assert_eq!(APULSATOR_SAWUP, 3);
    assert_eq!(APULSATOR_SAWDOWN, 4);
    assert_eq!(APULSATOR_UNIT_BPM, 0);
    assert_eq!(APULSATOR_UNIT_MS, 1);
    assert_eq!(APULSATOR_UNIT_HZ, 2);
    let mut f = APulsatorFilter::parse("timing=bpm:bpm=120").unwrap();
    f.configure(&audio_link(AV_SAMPLE_FMT_DBL)).unwrap();
    assert_eq!(f.lfo_l.freq, 2.0);
    assert_eq!(f.lfo_r.freq, 2.0);
    assert_eq!(f.lfo_l.offset, 0.0);
    assert_eq!(f.lfo_r.offset, 0.5);
    let mut f = APulsatorFilter::parse("timing=ms:ms=500").unwrap();
    f.configure(&audio_link(AV_SAMPLE_FMT_DBL)).unwrap();
    assert_eq!(f.lfo_l.freq, 2.0);
    // Stereo only: a one-channel frame is rejected (the pad advertises a
    // single stereo layout; C would read src[1] out of bounds).
    let mut l = audio_link(AV_SAMPLE_FMT_DBL);
    l.channels = 1;
    let mut f = APulsatorFilter::parse("").unwrap();
    let mut fr = frame_from_packed(&in_dbl()[..FRAME_NS * CH * 8], AV_SAMPLE_FMT_DBL, FRAME_NS);
    fr.channels = 1;
    assert_eq!(f.filter_frame(&l, fr).err(), Some(-22));
}

// ============================================================ volumedetect

fixture!(vd_s16_txt, "f55_vd_s16.txt.hex");
fixture!(vd_s16p_txt, "f55_vd_s16p.txt.hex");

fn text_of(fixture: &[u8]) -> String {
    String::from_utf8(fixture.to_vec()).unwrap()
}

fn vd_check(fmt: i32, want_txt: &[u8]) {
    let link = audio_link(fmt);
    let mut f = VolumeDetectFilter::parse("").unwrap();
    let raw = in_s16();
    let frames = split_frames(&raw, fmt, FRAME_NS);
    let mut passthrough = Vec::new();
    for fr in frames {
        let o = f.filter_frame(&link, fr).unwrap();
        passthrough.extend(frame_to_packed(&o));
    }
    // Metadata-only: the stream is forwarded untouched.
    assert_bytes_eq(&format!("volumedetect {fmt} passthrough"), &passthrough, &raw);
    let want = text_of(want_txt);
    let got = f.log_lines().join("\n") + "\n";
    assert_eq!(got, want, "volumedetect {fmt} log");
}

#[test]
fn volumedetect_oracle() {
    vd_check(AV_SAMPLE_FMT_S16, &vd_s16_txt());
    vd_check(AV_SAMPLE_FMT_S16P, &vd_s16p_txt());
}

#[test]
fn volumedetect_histogram_totals() {
    let link = audio_link(AV_SAMPLE_FMT_S16);
    let mut f = VolumeDetectFilter::parse("").unwrap();
    for fr in split_frames(&in_s16(), AV_SAMPLE_FMT_S16, FRAME_NS) {
        let _ = f.filter_frame(&link, fr).unwrap();
    }
    // Every sample of the s16 stream lands in exactly one bin.
    let total: u64 = f.histogram.iter().sum();
    let samples = in_s16().len() / 2;
    assert_eq!(total, samples as u64);
    assert_eq!(f.histogram.len(), 0x10001);
}

// ============================================================ shared misc

#[test]
fn filter_names_and_pads() {
    let filters: [Box<dyn FilterInstance>; 5] = [
        TremoloFilter::parse("").unwrap(),
        ADenormFilter::parse("").unwrap(),
        APhaserFilter::parse("").unwrap(),
        APulsatorFilter::parse("").unwrap(),
        VolumeDetectFilter::parse("").unwrap(),
    ];
    let names = ["tremolo", "adenorm", "aphaser", "apulsator", "volumedetect"];
    for (f, name) in filters.iter().zip(names) {
        assert_eq!(f.name(), name);
        assert_eq!(f.inputs()[0].media_type, MEDIA_AUDIO);
        assert_eq!(f.outputs()[0].media_type, MEDIA_AUDIO);
    }
    assert_eq!(filters[0].inputs()[0].formats, vec![AV_SAMPLE_FMT_DBL]);
    assert_eq!(
        filters[1].inputs()[0].formats,
        vec![AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP]
    );
    assert_eq!(
        filters[2].inputs()[0].formats,
        vec![
            AV_SAMPLE_FMT_DBL,
            AV_SAMPLE_FMT_DBLP,
            AV_SAMPLE_FMT_FLT,
            AV_SAMPLE_FMT_FLTP,
            AV_SAMPLE_FMT_S32,
            AV_SAMPLE_FMT_S32P,
            AV_SAMPLE_FMT_S16,
            AV_SAMPLE_FMT_S16P
        ]
    );
    assert_eq!(filters[3].inputs()[0].formats, vec![AV_SAMPLE_FMT_DBL]);
    assert_eq!(filters[3].inputs()[0].channel_counts, vec![2]);
    assert_eq!(
        filters[4].inputs()[0].formats,
        vec![AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P]
    );
    assert_eq!(WAVE_SIN, 0);
    assert_eq!(WAVE_TRI, 1);
    assert_eq!(ADENORM_DC, 0);
    assert_eq!(ADENORM_AC, 1);
    assert_eq!(ADENORM_SQ, 2);
    assert_eq!(ADENORM_PS, 3);
}

#[test]
fn shared_buffer_input_is_not_modified() {
    // C copies when av_frame_is_writable() is false; the shared clone keeps
    // the original bytes.
    let link = audio_link(AV_SAMPLE_FMT_DBL);
    let fr = frame_from_packed(&in_dbl(), AV_SAMPLE_FMT_DBL, FRAME_NS);
    let shared = fr.clone();
    let original = frame_to_packed(&shared);
    let mut f = TremoloFilter::parse("").unwrap();
    let o = f.filter_frame(&link, fr).unwrap();
    assert_eq!(frame_to_packed(&shared), original);
    assert_ne!(frame_to_packed(&o), original);
}
