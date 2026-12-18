//! Oracle differential test for the `AVCodecContext` option table against
//! real ffmpeg help output.
//!
//! `tests/fixtures/avcodeccontext_help.txt` is the `AVCodecContext AVOptions:`
//! block of `ffmpeg -h full` captured verbatim from system ffmpeg 9.1
//! (9.1-full_build-www.gyan.dev, gcc 16.2.0):
//!
//! ```text
//! ffmpeg -hide_banner -h full  ->  lines 250..713
//! ```
//!
//! The test builds the `AVCodecContext` `AVClass` from
//! [`rustmpeg_codec_core::options::avcodec_options`], applies the defaults to
//! an [`OptObject`] exactly like `avcodec_alloc_context3(NULL)` does
//! (`av_opt_set_defaults2(obj, 0, 0)`), and renders the help with
//! `av_opt_show2(obj, ..., AV_OPT_FLAG_ENCODING_PARAM | AV_OPT_FLAG_DECODING_PARAM, 0)`
//! - the same call ffmpeg's `show_help_default()` makes. The output must match
//!   the fixture byte for byte: option names, type names, flags column, help
//!   text, numeric ranges and default rendering for every one of the 463
//!   rendered entries.

use std::sync::Arc;

use rustmpeg_codec_core::options::{
    avcodec_get_class, avcodec_options, CtxField, AV_CODEC_DEFAULT_BITRATE, FF_LAMBDA_MAX,
    FF_QP2LAMBDA,
};
use rustmpeg_util::opt::{
    av_opt_next, av_opt_set_defaults, av_opt_show2, class_category, AVOptionType, OptObject,
    AV_OPT_FLAG_DECODING_PARAM, AV_OPT_FLAG_ENCODING_PARAM,
};

const FIXTURE: &str = include_str!("fixtures/avcodeccontext_help.txt");

fn class_object() -> OptObject {
    let mut obj = OptObject::new(Arc::clone(avcodec_get_class()));
    av_opt_set_defaults(&mut obj);
    obj
}

/// The core oracle: `av_opt_show2()` output == `ffmpeg -h full` block.
#[test]
fn avcodec_context_help_matches_ffmpeg() {
    let obj = class_object();
    let mut out = String::new();
    let ret = av_opt_show2(
        &obj,
        &mut out,
        AV_OPT_FLAG_ENCODING_PARAM | AV_OPT_FLAG_DECODING_PARAM,
        0,
    );
    assert_eq!(ret, 0);
    let expected = FIXTURE.replace("\r\n", "\n");
    assert_eq!(out, expected, "AVCodecContext help text differs from ffmpeg 9.1");
}

/// Every rendered option line of the fixture is backed by exactly one table
/// entry with the same name (and every rendered constant by a constant of
/// the parent's unit with matching flags).
#[test]
fn every_fixture_line_is_in_the_table() {
    let table = avcodec_options();
    let flag_mask = AV_OPT_FLAG_ENCODING_PARAM | AV_OPT_FLAG_DECODING_PARAM;
    // av_opt_show2() renders an option when `opt->flags & req_flags != 0`.
    let mut top: Vec<&str> = Vec::new();
    for o in table {
        if o.type_ != AVOptionType::CONST && o.flags & flag_mask != 0 {
            top.push(&o.name);
        }
    }

    let fixture = FIXTURE.replace("\r\n", "\n");
    let mut fx_top: Vec<&str> = Vec::new();
    let mut fx_consts = 0usize;
    for line in fixture.lines().skip(1) {
        if let Some(rest) = line.strip_prefix("  -") {
            let name = rest.split_whitespace().next().unwrap_or("");
            fx_top.push(name.trim_start_matches('-'));
        } else if line.starts_with("     ") {
            fx_consts += 1;
        }
    }

    assert_eq!(top, fx_top, "top-level option names / order differ");

    // Constants are printed after every rendered parent sharing their unit.
    let mut expected_consts = 0usize;
    for o in table {
        if o.type_ == AVOptionType::CONST || o.flags & flag_mask == 0 {
            continue;
        }
        let Some(unit) = o.unit.as_deref() else { continue };
        expected_consts += table
            .iter()
            .filter(|c| {
                c.type_ == AVOptionType::CONST
                    && c.flags & flag_mask != 0
                    && c.unit.as_deref() == Some(unit)
            })
            .count();
    }
    assert_eq!(fx_consts, expected_consts);
    assert!(fx_consts > 0);
}

/// Exact table shape: 398 entries, 287 named constants.
#[test]
fn option_table_shape() {
    let table = avcodec_options();
    assert_eq!(table.len(), 398);
    let consts = table.iter().filter(|o| o.type_ == AVOptionType::CONST).count();
    assert_eq!(consts, 287);
    assert_eq!(table.len() - consts, 111);
    // No duplicate non-const name+offset pairs (aliases share the offset).
    for (i, a) in table.iter().enumerate() {
        for b in &table[i + 1..] {
            if a.type_ != AVOptionType::CONST && b.type_ != AVOptionType::CONST {
                assert_ne!(
                    (&a.name, a.offset),
                    (&b.name, b.offset),
                    "duplicate option name at the same offset"
                );
            }
        }
    }
}

/// Aliased fields really share one symbolic offset.
#[test]
fn aliased_offsets() {
    let table = avcodec_options();
    let find = |name: &str| table.iter().find(|o| o.name == name).unwrap();
    assert_eq!(find("b").offset, find("ab").offset);
    assert_eq!(find("b").offset, CtxField::BitRate.offset());
    assert_eq!(find("aspect").offset, find("sar").offset);
    assert_eq!(find("aspect").offset, CtxField::SampleAspectRatio.offset());
    assert_ne!(CtxField::BitRate.offset(), CtxField::SampleAspectRatio.offset());
    assert_eq!(CtxField::BitRate.offset(), (CtxField::BitRate as usize + 1) * 8);
}

/// Defaults of the option table, read back through `av_opt_get`.
#[test]
fn option_defaults() {
    let obj = class_object();

    assert_eq!(rustmpeg_util::opt::av_opt_get_int(&obj, "threads", 0), Ok(1));
    assert_eq!(rustmpeg_util::opt::av_opt_get_int(&obj, "g", 0), Ok(12));
    assert_eq!(rustmpeg_util::opt::av_opt_get_int(&obj, "qmin", 0), Ok(2));
    assert_eq!(rustmpeg_util::opt::av_opt_get_int(&obj, "qmax", 0), Ok(31));
    assert_eq!(rustmpeg_util::opt::av_opt_get_int(&obj, "mblmin", 0), Ok(2 * FF_QP2LAMBDA));
    assert_eq!(rustmpeg_util::opt::av_opt_get_int(&obj, "mblmax", 0), Ok(31 * FF_QP2LAMBDA));
    assert_eq!(FF_LAMBDA_MAX, 256 * 128 - 1);
    // "b" then "ab" both write bit_rate; the later entry wins.
    assert_eq!(
        rustmpeg_util::opt::av_opt_get_int(&obj, "b", 0),
        Ok(128_000)
    );
    assert_eq!(AV_CODEC_DEFAULT_BITRATE, 200_000);
    assert_eq!(
        rustmpeg_util::opt::av_opt_get_int(&obj, "apply_cropping", 0),
        Ok(1)
    );
}

/// Options with no E/D flag are absent from `ffmpeg -h full` but present in
/// the table (they are still settable by name).
#[test]
fn unrendered_options_are_present() {
    let table = avcodec_options();
    for name in [
        "time_base",
        "pkt_timebase",
        "frame_number",
        "delay",
        "codec_tag",
        "slice_flags",
        "log_level_offset",
    ] {
        let opt = table
            .iter()
            .find(|o| o.name == name)
            .unwrap_or_else(|| panic!("missing option {name}"));
        assert_eq!(opt.flags & (AV_OPT_FLAG_ENCODING_PARAM | AV_OPT_FLAG_DECODING_PARAM), 0);
    }
}

/// The class metadata mirrors options.c's `av_codec_context_class`.
#[test]
fn class_metadata() {
    let class = avcodec_get_class();
    assert_eq!(class.class_name, "AVCodecContext");
    assert_eq!(class.category, class_category::ENCODER);
    assert_eq!(
        class.log_level_offset_offset,
        CtxField::LogLevelOffset.offset()
    );
    assert!(!class.option.is_empty());
}

/// Iterating the class options visits the table in order, including
/// constants (`av_opt_next`).
#[test]
fn av_opt_next_visits_every_entry() {
    let obj = class_object();
    let mut count = 0usize;
    let mut last = None;
    while let Some(o) = av_opt_next(&obj, last) {
        last = Some(o);
        count += 1;
    }
    assert_eq!(count, 398);
}
