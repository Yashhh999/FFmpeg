//! Oracle differential for the filters56 filters (aemphasis, atilt,
//! acontrast, stereotools, silencedetect).
//!
//! Fixtures under `tests/fixtures/` (`f56_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w171_filters56`
//! from a pinned stereo multitone input (44100 Hz, 0.05 s,
//! `0.4*sin(2*PI*440*t)+0.2*sin(2*PI*1234*t)` /
//! `0.3*sin(2*PI*321*t)+0.1*sin(2*PI*7777*t)`) or, for silencedetect, a
//! piecewise tone/silence signal (44100 Hz, 0.08 s), every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and an explicit
//! chain:
//!
//! * `aformat=sample_fmts=<fmt>:channel_layouts=stereo,<filter>` for
//!   aemphasis (dblp), atilt (dblp/fltp), acontrast (dbl..flt) and
//!   stereotools (dbl stereo);
//! * `aformat=sample_fmts=<fmt>:channel_layouts=stereo,silencedetect` for
//!   silencedetect, whose expected INFO lines are stored as text
//!   (`f56_sd_*.txt.hex`, prefix `[Parsed_silencedetect_N @ 0x...]`
//!   stripped).
//!
//! The packed raw inputs are replayed as 500-sample frames in this test;
//! every fixture was re-checked to be invariant under the input framing
//! (re-running the oracle with `asetnsamples=n=333:p=0` inserted gives the
//! same bytes / log text), so frame boundaries cannot hide a state bug.
//! Every comparison is byte-exact (full raw output stream or full log
//! text); no ffmpeg is needed at test time.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters56::{
    AContrastFilter, AEMPHASIS_MODE_PRODUCTION, AEMPHASIS_MODE_REPRODUCTION, AEMPHASIS_TYPE_50FM,
    AEMPHASIS_TYPE_50KF, AEMPHASIS_TYPE_75FM, AEMPHASIS_TYPE_75KF, AEMPHASIS_TYPE_BSI,
    AEMPHASIS_TYPE_CD, AEMPHASIS_TYPE_COL, AEMPHASIS_TYPE_EMI, AEMPHASIS_TYPE_RIAA,
    AEmphasisFilter, ATILT_MAX_ORDER, ATiltFilter, SILENCEDETECT_MAX_DURATION,
    STEREOTOOLS_BMODE_AMPLITUDE, STEREOTOOLS_BMODE_BALANCE, STEREOTOOLS_BMODE_POWER,
    STEREOTOOLS_MODE_LR_LR, STEREOTOOLS_MODE_MS_RL, SilenceDetectFilter, StereoToolsFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_AUDIO};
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

fixture!(in_dbl, "f56_in_dbl.hex");
fixture!(in_flt, "f56_in_flt.hex");
fixture!(in_sil_dbl, "f56_in_sil_dbl.hex");
fixture!(in_sil_flt, "f56_in_sil_flt.hex");
fixture!(in_sil_s16, "f56_in_sil_s16.hex");
fixture!(in_sil_s32, "f56_in_sil_s32.hex");
fixture!(in_sil_eof, "f56_in_sil_eof.hex");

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

// =============================================================== aemphasis

fixture!(emph_default, "f56_emph_default.hex");
fixture!(emph_col, "f56_emph_col.hex");
fixture!(emph_emi, "f56_emph_emi.hex");
fixture!(emph_bsi, "f56_emph_bsi.hex");
fixture!(emph_riaa, "f56_emph_riaa.hex");
fixture!(emph_50fm, "f56_emph_50fm.hex");
fixture!(emph_75fm, "f56_emph_75fm.hex");
fixture!(emph_50kf, "f56_emph_50kf.hex");
fixture!(emph_75kf, "f56_emph_75kf.hex");
fixture!(emph_prod, "f56_emph_prod.hex");
fixture!(emph_cd_prod, "f56_emph_cd_prod.hex");
fixture!(emph_pos, "f56_emph_pos.hex");

#[test]
fn aemphasis_oracle() {
    let link = audio_link(AV_SAMPLE_FMT_DBLP);
    let cases: [(&str, &[u8]); 12] = [
        ("", &emph_default()),
        ("type=col", &emph_col()),
        ("type=emi", &emph_emi()),
        ("type=bsi", &emph_bsi()),
        ("type=riaa", &emph_riaa()),
        ("type=50fm", &emph_50fm()),
        ("type=75fm", &emph_75fm()),
        ("type=50kf", &emph_50kf()),
        ("type=75kf", &emph_75kf()),
        ("type=riaa:mode=production", &emph_prod()),
        (
            "type=cd:mode=production:level_in=2:level_out=0.5",
            &emph_cd_prod(),
        ),
        ("2:0.5:1:3", &emph_pos()),
    ];
    for (args, want) in cases {
        let mut f = AEmphasisFilter::parse(args).unwrap();
        let got = run_filter(
            &mut *f,
            &link,
            split_frames(&in_dbl(), AV_SAMPLE_FMT_DBLP, FRAME_NS),
        );
        assert_bytes_eq(&format!("aemphasis {args:?}"), &got, want);
    }
}

#[test]
fn aemphasis_options_and_constants() {
    let f = AEmphasisFilter::parse("level_in=2:level_out=0.5:mode=production:type=50kf").unwrap();
    assert_eq!(f.level_in, 2.0);
    assert_eq!(f.level_out, 0.5);
    assert_eq!(f.mode, AEMPHASIS_MODE_PRODUCTION);
    assert_eq!(f.type_, AEMPHASIS_TYPE_50KF);
    let f = AEmphasisFilter::parse("").unwrap();
    assert_eq!(f.level_in, 1.0);
    assert_eq!(f.level_out, 1.0);
    assert_eq!(f.mode, AEMPHASIS_MODE_REPRODUCTION);
    assert_eq!(f.type_, AEMPHASIS_TYPE_CD);
    assert_eq!(AEMPHASIS_TYPE_COL, 0);
    assert_eq!(AEMPHASIS_TYPE_EMI, 1);
    assert_eq!(AEMPHASIS_TYPE_BSI, 2);
    assert_eq!(AEMPHASIS_TYPE_RIAA, 3);
    assert_eq!(AEMPHASIS_TYPE_CD, 4);
    assert_eq!(AEMPHASIS_TYPE_50FM, 5);
    assert_eq!(AEMPHASIS_TYPE_75FM, 6);
    assert_eq!(AEMPHASIS_TYPE_50KF, 7);
    assert_eq!(AEMPHASIS_TYPE_75KF, 8);
    // Ranges are enforced.
    assert!(AEmphasisFilter::parse("level_in=65").is_err());
    assert!(AEmphasisFilter::parse("type=9").is_err());
    assert!(AEmphasisFilter::parse("mode=2").is_err());
    assert!(AEmphasisFilter::parse("bogus=1").is_err());
    // Only DBLP is accepted.
    let mut f = AEmphasisFilter::parse("").unwrap();
    let mut l = audio_link(AV_SAMPLE_FMT_DBL);
    assert_eq!(f.configure(&l).err(), Some(-22));
    l.format = AV_SAMPLE_FMT_DBLP;
    assert!(f.configure(&l).is_ok());
}

// ==================================================================== atilt

fixture!(tilt_default, "f56_tilt_default.hex");
fixture!(tilt_f1000, "f56_tilt_f1000.hex");
fixture!(tilt_slope1, "f56_tilt_slope1.hex");
fixture!(tilt_w100_o2, "f56_tilt_w100_o2.hex");
fixture!(tilt_o30, "f56_tilt_o30.hex");
fixture!(tilt_level4, "f56_tilt_level4.hex");
fixture!(tilt_mix, "f56_tilt_mix.hex");
fixture!(tilt_pos, "f56_tilt_pos.hex");
fixture!(tilt_fltp, "f56_tilt_fltp.hex");
fixture!(tilt_fltp2, "f56_tilt_fltp2.hex");

#[test]
fn atilt_oracle() {
    let dbl = audio_link(AV_SAMPLE_FMT_DBLP);
    let cases: [(&str, &[u8]); 8] = [
        ("", &tilt_default()),
        ("freq=1000", &tilt_f1000()),
        ("slope=1", &tilt_slope1()),
        ("width=100:order=2", &tilt_w100_o2()),
        ("order=30", &tilt_o30()),
        ("level=4", &tilt_level4()),
        (
            "freq=440:slope=-0.5:width=5000:order=10:level=2",
            &tilt_mix(),
        ),
        ("1000:0.5:2000:3:2", &tilt_pos()),
    ];
    for (args, want) in cases {
        let mut f = ATiltFilter::parse(args).unwrap();
        let got = run_filter(
            &mut *f,
            &dbl,
            split_frames(&in_dbl(), AV_SAMPLE_FMT_DBLP, FRAME_NS),
        );
        assert_bytes_eq(&format!("atilt {args:?}"), &got, want);
    }

    let flt = audio_link(AV_SAMPLE_FMT_FLTP);
    let cases: [(&str, &[u8]); 2] = [("", &tilt_fltp()), ("freq=500:order=8", &tilt_fltp2())];
    for (args, want) in cases {
        let mut f = ATiltFilter::parse(args).unwrap();
        let got = run_filter(
            &mut *f,
            &flt,
            split_frames(&in_flt(), AV_SAMPLE_FMT_FLTP, FRAME_NS),
        );
        assert_bytes_eq(&format!("atilt fltp {args:?}"), &got, want);
    }
}

#[test]
fn atilt_options() {
    let f = ATiltFilter::parse("").unwrap();
    assert_eq!(f.freq, 10000.0);
    assert_eq!(f.slope, 0.0);
    assert_eq!(f.width, 1000.0);
    assert_eq!(f.order, 5);
    assert_eq!(f.level, 1.0);
    assert!(ATiltFilter::parse("order=1").is_err());
    assert!(ATiltFilter::parse("order=31").is_err());
    assert!(ATiltFilter::parse("freq=19").is_err());
    assert!(ATiltFilter::parse("slope=2").is_err());
    assert!(ATiltFilter::parse("width=99").is_err());
    assert!(ATiltFilter::parse("level=5").is_err());
    assert_eq!(ATILT_MAX_ORDER, 30);
}

// ================================================================= acontrast

fixture!(con_default, "f56_con_default.hex");
fixture!(con_c0, "f56_con_c0.hex");
fixture!(con_c100, "f56_con_c100.hex");
fixture!(con_c50_dbl, "f56_con_c50_dbl.hex");
fixture!(con_fltp, "f56_con_fltp.hex");
fixture!(con_flt, "f56_con_flt.hex");
fixture!(con_pos, "f56_con_pos.hex");

#[test]
fn acontrast_oracle() {
    let dbl = audio_link(AV_SAMPLE_FMT_DBLP);
    let cases: [(&str, &[u8]); 3] = [
        ("", &con_default()),
        ("contrast=0", &con_c0()),
        ("contrast=100", &con_c100()),
    ];
    for (args, want) in cases {
        let mut f = AContrastFilter::parse(args).unwrap();
        let got = run_filter(
            &mut *f,
            &dbl,
            split_frames(&in_dbl(), AV_SAMPLE_FMT_DBLP, FRAME_NS),
        );
        assert_bytes_eq(&format!("acontrast dblp {args:?}"), &got, want);
    }

    // Packed double.
    let dbl_packed = audio_link(AV_SAMPLE_FMT_DBL);
    let mut f = AContrastFilter::parse("contrast=50").unwrap();
    let got = run_filter(
        &mut *f,
        &dbl_packed,
        split_frames(&in_dbl(), AV_SAMPLE_FMT_DBL, FRAME_NS),
    );
    assert_bytes_eq("acontrast dbl contrast=50", &got, &con_c50_dbl());

    // Planar float.
    let fltp = audio_link(AV_SAMPLE_FMT_FLTP);
    for (args, want) in [("", &con_fltp()), ("75", &con_pos())] {
        let mut f = AContrastFilter::parse(args).unwrap();
        let got = run_filter(
            &mut *f,
            &fltp,
            split_frames(&in_flt(), AV_SAMPLE_FMT_FLTP, FRAME_NS),
        );
        assert_bytes_eq(&format!("acontrast fltp {args:?}"), &got, want);
    }

    // Packed float.
    let flt = audio_link(AV_SAMPLE_FMT_FLT);
    let mut f = AContrastFilter::parse("contrast=10").unwrap();
    let got = run_filter(
        &mut *f,
        &flt,
        split_frames(&in_flt(), AV_SAMPLE_FMT_FLT, FRAME_NS),
    );
    assert_bytes_eq("acontrast flt contrast=10", &got, &con_flt());
}

#[test]
fn acontrast_options() {
    let f = AContrastFilter::parse("").unwrap();
    assert_eq!(f.contrast, 33.0);
    let f = AContrastFilter::parse("contrast=12.5").unwrap();
    assert_eq!(f.contrast, 12.5);
    assert!(AContrastFilter::parse("contrast=101").is_err());
    assert!(AContrastFilter::parse("contrast=-1").is_err());
}

// =============================================================== stereotools

fixture!(st_default, "f56_st_default.hex");
fixture!(st_lr_ms, "f56_st_lr_ms.hex");
fixture!(st_ms_lr, "f56_st_ms_lr.hex");
fixture!(st_lr_ll, "f56_st_lr_ll.hex");
fixture!(st_lr_rr, "f56_st_lr_rr.hex");
fixture!(st_lr_lpr, "f56_st_lr_lpr.hex");
fixture!(st_lr_rl, "f56_st_lr_rl.hex");
fixture!(st_ms_ll, "f56_st_ms_ll.hex");
fixture!(st_ms_rr, "f56_st_ms_rr.hex");
fixture!(st_ms_rl, "f56_st_ms_rl.hex");
fixture!(st_lr_lmr, "f56_st_lr_lmr.hex");
fixture!(st_softclip, "f56_st_softclip.hex");
fixture!(st_delay10, "f56_st_delay10.hex");
fixture!(st_delaym10, "f56_st_delaym10.hex");
fixture!(st_phase90, "f56_st_phase90.hex");
fixture!(st_msmix, "f56_st_msmix.hex");
fixture!(st_bal, "f56_st_bal.hex");
fixture!(st_bmode, "f56_st_bmode.hex");
fixture!(st_mute, "f56_st_mute.hex");
fixture!(st_levels, "f56_st_levels.hex");
fixture!(st_pos, "f56_st_pos.hex");

#[test]
fn stereotools_oracle() {
    let link = audio_link(AV_SAMPLE_FMT_DBL);
    let cases: [(&str, &[u8]); 21] = [
        ("", &st_default()),
        ("mode=lr>ms", &st_lr_ms()),
        ("mode=ms>lr", &st_ms_lr()),
        ("mode=lr>ll", &st_lr_ll()),
        ("mode=lr>rr", &st_lr_rr()),
        ("mode=lr>l+r", &st_lr_lpr()),
        ("mode=lr>rl", &st_lr_rl()),
        ("mode=ms>ll", &st_ms_ll()),
        ("mode=ms>rr", &st_ms_rr()),
        ("mode=ms>rl", &st_ms_rl()),
        ("mode=lr>l-r", &st_lr_lmr()),
        ("softclip=1:sclevel=50", &st_softclip()),
        ("delay=10", &st_delay10()),
        ("delay=-10", &st_delaym10()),
        ("phase=90", &st_phase90()),
        ("base=1:slev=2:sbal=0.5:mlev=0.5:mpan=-0.5", &st_msmix()),
        ("balance_in=-0.5:balance_out=0.5", &st_bal()),
        ("bmode_in=amplitude:bmode_out=power", &st_bmode()),
        ("mutel=1:phaser=1", &st_mute()),
        ("level_in=0.5:level_out=2", &st_levels()),
        (
            "1:2:0.5:-0.5:1:0:1:0:0:2:2:0.5:1.5:-0.5:0.5:0.5:1.5:5:1:2",
            &st_pos(),
        ),
    ];
    for (args, want) in cases {
        let mut f = StereoToolsFilter::parse(args).unwrap();
        let got = run_filter(
            &mut *f,
            &link,
            split_frames(&in_dbl(), AV_SAMPLE_FMT_DBL, FRAME_NS),
        );
        assert_bytes_eq(&format!("stereotools {args:?}"), &got, want);
    }
}

#[test]
fn stereotools_options() {
    let f = StereoToolsFilter::parse("").unwrap();
    assert_eq!(f.level_in, 1.0);
    assert_eq!(f.level_out, 1.0);
    assert_eq!(f.balance_in, 0.0);
    assert_eq!(f.balance_out, 0.0);
    assert!(!f.softclip);
    assert!(!f.mute_l);
    assert!(!f.mute_r);
    assert!(!f.phase_l);
    assert!(!f.phase_r);
    assert_eq!(f.mode, STEREOTOOLS_MODE_LR_LR);
    assert_eq!(f.slev, 1.0);
    assert_eq!(f.sbal, 0.0);
    assert_eq!(f.mlev, 1.0);
    assert_eq!(f.mpan, 0.0);
    assert_eq!(f.base, 0.0);
    assert_eq!(f.delay, 0.0);
    assert_eq!(f.sc_level, 1.0);
    assert_eq!(f.phase, 0.0);
    assert_eq!(f.bmode_in, STEREOTOOLS_BMODE_BALANCE);
    assert_eq!(f.bmode_out, STEREOTOOLS_BMODE_BALANCE);
    assert_eq!(STEREOTOOLS_BMODE_AMPLITUDE, 1);
    assert_eq!(STEREOTOOLS_BMODE_POWER, 2);
    assert_eq!(STEREOTOOLS_MODE_MS_RL, 9);
    // Ranges and names.
    assert!(StereoToolsFilter::parse("level_in=0.01").is_err());
    assert!(StereoToolsFilter::parse("delay=21").is_err());
    assert!(StereoToolsFilter::parse("sclevel=0.5").is_err());
    assert!(StereoToolsFilter::parse("mode=11").is_err());
    assert!(StereoToolsFilter::parse("bmode_in=3").is_err());
    assert!(StereoToolsFilter::parse("softclip=maybe").is_err());
    assert!(StereoToolsFilter::parse("softclip=yes").unwrap().softclip);
    // Stereo DBL only.
    let mut f = StereoToolsFilter::parse("").unwrap();
    let mut l = audio_link(AV_SAMPLE_FMT_DBLP);
    assert_eq!(f.configure(&l).err(), Some(-22));
    l.format = AV_SAMPLE_FMT_DBL;
    l.channels = 1;
    assert_eq!(f.configure(&l).err(), Some(-22));
    l.channels = 2;
    assert!(f.configure(&l).is_ok());
}

// ============================================================ silencedetect

fixture!(sd_default, "f56_sd_default.txt.hex");
fixture!(sd_d001, "f56_sd_d001.txt.hex");
fixture!(sd_mono, "f56_sd_mono.txt.hex");
fixture!(sd_noise01, "f56_sd_noise01.txt.hex");
fixture!(sd_flt, "f56_sd_flt.txt.hex");
fixture!(sd_fltp, "f56_sd_fltp.txt.hex");
fixture!(sd_s16, "f56_sd_s16.txt.hex");
fixture!(sd_s16p, "f56_sd_s16p.txt.hex");
fixture!(sd_s32p, "f56_sd_s32p.txt.hex");
fixture!(sd_d02, "f56_sd_d02.txt.hex");
fixture!(sd_pos, "f56_sd_pos.txt.hex");
fixture!(sd_dbl, "f56_sd_dbl.txt.hex");
fixture!(sd_s32, "f56_sd_s32.txt.hex");
fixture!(sd_eof, "f56_sd_eof.txt.hex");
fixture!(sd_eof_mono, "f56_sd_eof_mono.txt.hex");

fn text_of(fixture: &[u8]) -> String {
    String::from_utf8(fixture.to_vec()).unwrap()
}

fn sd_check(args: &str, fmt: i32, raw: &[u8], want_txt: &[u8]) {
    let link = audio_link(fmt);
    let mut f = SilenceDetectFilter::parse(args).unwrap();
    f.configure(&link).unwrap();
    let mut passthrough = Vec::new();
    for fr in split_frames(raw, fmt, FRAME_NS) {
        let o = f.filter_frame(&link, fr).unwrap();
        passthrough.extend(frame_to_packed(&o));
    }
    f.drain();
    // Metadata-only: the stream is forwarded untouched.
    assert_bytes_eq(
        &format!("silencedetect {args:?} {fmt} passthrough"),
        &passthrough,
        raw,
    );
    let want = text_of(want_txt);
    let got = f.log_lines().join("\n") + "\n";
    assert_eq!(got, want, "silencedetect {args:?} {fmt} log");
}

#[test]
fn silencedetect_oracle() {
    sd_check(
        "n=0.001:d=0.005",
        AV_SAMPLE_FMT_DBLP,
        &in_sil_dbl(),
        &sd_default(),
    );
    sd_check("d=0.001", AV_SAMPLE_FMT_DBLP, &in_sil_dbl(), &sd_d001());
    sd_check(
        "d=0.005:mono=1",
        AV_SAMPLE_FMT_DBLP,
        &in_sil_dbl(),
        &sd_mono(),
    );
    sd_check(
        "n=0.1:d=0.005",
        AV_SAMPLE_FMT_DBLP,
        &in_sil_dbl(),
        &sd_noise01(),
    );
    sd_check("d=0.005", AV_SAMPLE_FMT_FLT, &in_sil_flt(), &sd_flt());
    sd_check("d=0.005", AV_SAMPLE_FMT_FLTP, &in_sil_flt(), &sd_fltp());
    sd_check("d=0.005", AV_SAMPLE_FMT_S16, &in_sil_s16(), &sd_s16());
    sd_check("d=0.005", AV_SAMPLE_FMT_S16P, &in_sil_s16(), &sd_s16p());
    sd_check("d=0.005", AV_SAMPLE_FMT_S32P, &in_sil_s32(), &sd_s32p());
    sd_check("d=0.02", AV_SAMPLE_FMT_DBLP, &in_sil_dbl(), &sd_d02());
    sd_check(
        "0.001:0.005:1",
        AV_SAMPLE_FMT_DBLP,
        &in_sil_dbl(),
        &sd_pos(),
    );
    sd_check("d=0.005", AV_SAMPLE_FMT_DBL, &in_sil_dbl(), &sd_dbl());
    sd_check("d=0.005", AV_SAMPLE_FMT_S32, &in_sil_s32(), &sd_s32());
    sd_check("d=0.005", AV_SAMPLE_FMT_DBLP, &in_sil_eof(), &sd_eof());
    sd_check(
        "d=0.005:mono=1",
        AV_SAMPLE_FMT_DBLP,
        &in_sil_eof(),
        &sd_eof_mono(),
    );
}

#[test]
fn silencedetect_options_and_metadata() {
    let f = SilenceDetectFilter::parse("").unwrap();
    assert_eq!(f.noise, 0.001);
    assert_eq!(f.duration, 2_000_000);
    assert!(!f.mono);
    assert_eq!(SILENCEDETECT_MAX_DURATION, 24 * 3600 * 1_000_000);
    assert_eq!(
        SilenceDetectFilter::parse("d=500ms").unwrap().duration,
        500_000
    );
    assert_eq!(
        SilenceDetectFilter::parse("duration=1.5s")
            .unwrap()
            .duration,
        1_500_000
    );
    assert!(SilenceDetectFilter::parse("d=25h").is_err());
    assert!(SilenceDetectFilter::parse("n=-1").is_err());
    assert!(SilenceDetectFilter::parse("mono=maybe").is_err());
    assert!(SilenceDetectFilter::parse("mono=on").unwrap().mono);

    // Metadata entries carry av_ts2timestr values; mono keys are per channel.
    let link = audio_link(AV_SAMPLE_FMT_DBLP);
    let mut f = SilenceDetectFilter::parse("d=0.005").unwrap();
    f.configure(&link).unwrap();
    let mut frames = split_frames(&in_sil_dbl(), AV_SAMPLE_FMT_DBLP, FRAME_NS);
    let first = f.filter_frame(&link, frames.remove(0)).unwrap();
    let md = first.metadata.expect("metadata dictionary");
    let start = md
        .entries()
        .iter()
        .find(|e| e.key == "lavfi.silence_start")
        .expect("silence_start metadata");
    assert_eq!(start.value.as_deref(), Some("0"));

    let mut f = SilenceDetectFilter::parse("d=0.005:mono=1").unwrap();
    f.configure(&link).unwrap();
    let mut frames = split_frames(&in_sil_dbl(), AV_SAMPLE_FMT_DBLP, FRAME_NS);
    let first = f.filter_frame(&link, frames.remove(0)).unwrap();
    let md = first.metadata.expect("metadata dictionary");
    assert!(
        md.entries()
            .iter()
            .any(|e| e.key == "lavfi.silence_start.1")
    );
    assert!(
        md.entries()
            .iter()
            .any(|e| e.key == "lavfi.silence_start.2")
    );
}

// ============================================================= shared misc

#[test]
fn filter_names_and_pads() {
    let filters: [Box<dyn FilterInstance>; 5] = [
        AEmphasisFilter::parse("").unwrap(),
        ATiltFilter::parse("").unwrap(),
        AContrastFilter::parse("").unwrap(),
        StereoToolsFilter::parse("").unwrap(),
        SilenceDetectFilter::parse("").unwrap(),
    ];
    let names = [
        "aemphasis",
        "atilt",
        "acontrast",
        "stereotools",
        "silencedetect",
    ];
    for (f, name) in filters.iter().zip(names) {
        assert_eq!(f.name(), name);
        assert_eq!(f.inputs()[0].media_type, MEDIA_AUDIO);
        assert_eq!(f.outputs()[0].media_type, MEDIA_AUDIO);
    }
    assert_eq!(filters[0].inputs()[0].formats, vec![AV_SAMPLE_FMT_DBLP]);
    assert_eq!(
        filters[1].inputs()[0].formats,
        vec![AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP]
    );
    assert_eq!(
        filters[2].inputs()[0].formats,
        vec![
            AV_SAMPLE_FMT_FLT,
            AV_SAMPLE_FMT_FLTP,
            AV_SAMPLE_FMT_DBL,
            AV_SAMPLE_FMT_DBLP
        ]
    );
    assert_eq!(filters[3].inputs()[0].formats, vec![AV_SAMPLE_FMT_DBL]);
    assert_eq!(filters[3].inputs()[0].channel_counts, vec![2]);
    assert_eq!(
        filters[4].inputs()[0].formats,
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
}

#[test]
fn shared_buffer_input_is_not_modified() {
    // C copies when av_frame_is_writable() is false; the shared clone keeps
    // the original bytes.
    for (name, filter, fmt) in [
        (
            "aemphasis",
            AEmphasisFilter::parse("").unwrap() as Box<dyn FilterInstance>,
            AV_SAMPLE_FMT_DBLP,
        ),
        (
            "atilt",
            ATiltFilter::parse("").unwrap() as Box<dyn FilterInstance>,
            AV_SAMPLE_FMT_DBLP,
        ),
        (
            "acontrast",
            AContrastFilter::parse("").unwrap() as Box<dyn FilterInstance>,
            AV_SAMPLE_FMT_DBLP,
        ),
    ] {
        let mut f = filter;
        let link = audio_link(fmt);
        let fr = frame_from_packed(&in_dbl(), fmt, FRAME_NS);
        let shared = fr.clone();
        let original = frame_to_packed(&shared);
        let o = f.filter_frame(&link, fr).unwrap();
        assert_eq!(frame_to_packed(&shared), original, "{name}: input modified");
        assert_ne!(frame_to_packed(&o), original, "{name}: no output");
    }
}
