//! Oracle differential test for the libavcodec descriptor/profile tables.
//!
//! Fixtures are verbatim captures from the system FFmpeg 9.1 build (the
//! reference oracle on this host):
//!
//! - `oracle_codecs.txt`   - `ffmpeg -codecs`
//! - `oracle_encoders.txt` - `ffmpeg -encoders`
//! - `oracle_decoders.txt` - `ffmpeg -decoders`
//! - `oracle_formats.txt`  - `ffmpeg -formats`
//! - `oracle_profile_probe.txt` - ffprobe `profile` fields of tiny samples,
//!   which ffprobe resolves through `avcodec_profile_name()`.
//!
//! `ffmpeg -codecs` walks `avcodec_descriptor_next()` and prints, per
//! descriptor, the media type, the INTRA_ONLY/LOSSY/LOSSLESS props, the name
//! and the long name. The encoder/decoder listings are grouped by descriptor
//! as well (`(codec X)` names the descriptor when the codec name differs).
//!
//! Documented oracle limits: `-codecs` does not print REORDER, FIELDS,
//! BITMAP_SUB, TEXT_SUB or the MIME/profile pointers, and `ffmpeg -h
//! encoder=X` in 9.1 does not print `AVCodecDescriptor.profiles` at all
//! (only the private encoder AVOption constants). Those parts are covered by
//! the literal-port assertions below plus the ffprobe profile fixture.

use rustmpeg_codec_core::codec_desc::{
    AV_CODEC_PROP_INTRA_ONLY, AV_CODEC_PROP_LOSSLESS, AV_CODEC_PROP_LOSSY, AVCodecDescriptor,
    CODEC_DESCRIPTORS, avcodec_descriptor_get, avcodec_descriptor_get_by_name,
    avcodec_descriptor_next, avcodec_get_name, avcodec_get_type, avcodec_profile_name,
};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AAC, AV_CODEC_ID_H264, AV_CODEC_ID_MPEG4, AV_CODEC_ID_NONE, AV_CODEC_ID_PCM_S16LE,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_SUBTITLE, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::profiles::AV_PROFILE_UNKNOWN;

const ORACLE_CODECS: &str = include_str!("fixtures/oracle_codecs.txt");
const ORACLE_ENCODERS: &str = include_str!("fixtures/oracle_encoders.txt");
const ORACLE_DECODERS: &str = include_str!("fixtures/oracle_decoders.txt");
const ORACLE_FORMATS: &str = include_str!("fixtures/oracle_formats.txt");
const ORACLE_PROFILE_PROBE: &str = include_str!("fixtures/oracle_profile_probe.txt");

/// Lines after the `-------` legend separator (CRLF tolerant).
fn payload_lines(text: &str) -> Vec<&str> {
    let mut after = false;
    let mut out = Vec::new();
    for line in text.lines() {
        if !after {
            if line.trim_start().starts_with("---") {
                after = true;
            }
            continue;
        }
        if !line.trim().is_empty() {
            out.push(line);
        }
    }
    out
}

/// Split ` D.VI.S name                long name` into (flags, name, rest).
fn split_entry(line: &str) -> Option<(&str, &str, &str)> {
    let rest = line.strip_prefix(' ')?;
    if rest.len() < 8 {
        return None;
    }
    let (flags, rest) = rest.split_at(6);
    let rest = rest.strip_prefix(' ')?;
    let name_end = rest.find(' ')?;
    let name = &rest[..name_end];
    let tail = rest[name_end..].trim_start();
    Some((flags, name, tail))
}

/// `-codecs` appends ` (decoders: ...)` / ` (encoders: ...)` to the long name.
fn strip_codec_list_suffix(s: &str) -> String {
    let mut out = s.to_string();
    loop {
        let pos = [" (decoders: ", " (encoders: "]
            .iter()
            .filter_map(|p| out.find(p))
            .min();
        let Some(pos) = pos else { break };
        let end = out[pos..].find(')').expect("unterminated codec list") + pos;
        out.replace_range(pos..=end, "");
    }
    out
}

fn media_type_char(t: i32) -> char {
    match t {
        AVMEDIA_TYPE_VIDEO => 'V',
        AVMEDIA_TYPE_AUDIO => 'A',
        AVMEDIA_TYPE_SUBTITLE => 'S',
        AVMEDIA_TYPE_DATA => 'D',
        4 => 'T', // AVMEDIA_TYPE_ATTACHMENT
        _ => '?',
    }
}

fn desc_by_name(name: &str) -> &'static AVCodecDescriptor {
    avcodec_descriptor_get_by_name(name).unwrap_or_else(|| panic!("descriptor {name:?} not found"))
}

// ---------------------------------------------------------------------------
// ffmpeg -codecs
// ---------------------------------------------------------------------------

#[test]
fn codecs_oracle_matches_every_descriptor() {
    let lines = payload_lines(ORACLE_CODECS);
    assert_eq!(lines.len(), CODEC_DESCRIPTORS.len());

    let mut seen = std::collections::BTreeSet::new();
    for line in lines {
        let (flags, name, long_name) = split_entry(line).expect("codec line");
        let desc = desc_by_name(name);
        assert!(seen.insert(name), "duplicate oracle entry {name}");

        assert_eq!(
            flags.as_bytes()[2] as char,
            media_type_char(desc.media_type),
            "media type mismatch for {name}"
        );
        assert_eq!(
            flags.as_bytes()[3] == b'I',
            desc.props & AV_CODEC_PROP_INTRA_ONLY != 0,
            "INTRA_ONLY mismatch for {name}"
        );
        assert_eq!(
            flags.as_bytes()[4] == b'L',
            desc.props & AV_CODEC_PROP_LOSSY != 0,
            "LOSSY mismatch for {name}"
        );
        assert_eq!(
            flags.as_bytes()[5] == b'S',
            desc.props & AV_CODEC_PROP_LOSSLESS != 0,
            "LOSSLESS mismatch for {name}"
        );
        assert_eq!(
            strip_codec_list_suffix(long_name),
            desc.long_name
                .expect("every 9.1 descriptor has a long name"),
            "long name mismatch for {name}"
        );
    }

    for desc in CODEC_DESCRIPTORS {
        assert!(
            seen.contains(desc.name),
            "{} missing from oracle",
            desc.name
        );
    }
}

// ---------------------------------------------------------------------------
// ffmpeg -encoders / -decoders
// ---------------------------------------------------------------------------

fn check_codec_listing(text: &str) {
    let lines = payload_lines(text);
    assert!(!lines.is_empty());
    let mut checked = 0usize;
    for line in lines {
        let (flags, name, long_name) = split_entry(line).expect("codec listing line");
        // The trailing " (codec X)" names the descriptor when it differs
        // from the codec name; otherwise the codec name is the descriptor.
        let desc_name = match long_name.rfind(" (codec ") {
            Some(pos) if long_name.ends_with(')') => &long_name[pos + 8..long_name.len() - 1],
            _ => name,
        };
        let desc = desc_by_name(desc_name);
        assert_eq!(
            flags.as_bytes()[0] as char,
            media_type_char(desc.media_type),
            "media type mismatch for codec {name} (descriptor {desc_name})"
        );
        checked += 1;
    }
    assert!(checked > 100, "suspiciously few codec entries: {checked}");
}

#[test]
fn encoders_oracle_maps_to_descriptors() {
    check_codec_listing(ORACLE_ENCODERS);
}

#[test]
fn decoders_oracle_maps_to_descriptors() {
    check_codec_listing(ORACLE_DECODERS);
}

// ---------------------------------------------------------------------------
// ffmpeg -formats
// ---------------------------------------------------------------------------

#[test]
fn formats_oracle_is_well_formed() {
    // Formats do not expose codec descriptors; this keeps the captured text
    // honest (every payload line has the 3-column format flag field) without
    // pretending it validates the descriptor table.
    let lines = payload_lines(ORACLE_FORMATS);
    assert!(lines.len() > 100);
    for line in lines {
        let rest = line
            .strip_prefix(' ')
            .expect("format line starts with space");
        assert!(rest.len() > 4, "short format line: {line:?}");
        let flags = &rest[..3];
        assert!(
            flags.chars().all(|c| matches!(c, 'D' | 'E' | 'd' | ' ')),
            "bad format flags {flags:?} in {line:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// avcodec_profile_name() via ffprobe
// ---------------------------------------------------------------------------

#[test]
fn profile_names_match_ffprobe_oracle() {
    let mut section = "";
    let mut exact = 0;
    let mut named = 0;
    let mut nulls = 0;
    for raw in ORACLE_PROFILE_PROBE.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            section = line;
            continue;
        }
        let fields: Vec<&str> = line.split('|').collect();
        match section {
            "[exact]" => {
                assert_eq!(fields.len(), 3);
                let desc = desc_by_name(fields[0]);
                let profile: i32 = fields[1].parse().unwrap();
                assert_eq!(
                    avcodec_profile_name(desc.id, profile),
                    Some(fields[2]),
                    "exact profile mismatch for {} {profile}",
                    fields[0]
                );
                assert!(
                    desc.profiles
                        .iter()
                        .any(|p| p.profile == profile && p.name == Some(fields[2])),
                    "profile not in descriptor table for {} {profile}",
                    fields[0]
                );
                exact += 1;
            }
            "[name]" => {
                assert_eq!(fields.len(), 3);
                let desc = desc_by_name(fields[0]);
                assert!(
                    desc.profiles.iter().any(|p| p.name == Some(fields[2])),
                    "reported profile {:?} missing from {}",
                    fields[2],
                    fields[0]
                );
                named += 1;
            }
            "[null]" => {
                assert_eq!(fields.len(), 2);
                let desc = desc_by_name(fields[0]);
                let profile: i32 = fields[1].parse().unwrap();
                assert_eq!(
                    avcodec_profile_name(desc.id, profile),
                    None,
                    "expected NULL profile for {} {profile}",
                    fields[0]
                );
                nulls += 1;
            }
            other => panic!("bad section {other:?}"),
        }
    }
    // The probe fixture must stay meaningful, not silently shrink.
    assert!(
        exact >= 30,
        "exact profile oracle coverage dropped: {exact}"
    );
    assert!(named >= 6, "named profile oracle coverage dropped: {named}");
    assert!(nulls >= 1, "null profile oracle coverage dropped: {nulls}");
}

// ---------------------------------------------------------------------------
// Literal-port invariants (the parts -codecs cannot observe)
// ---------------------------------------------------------------------------

#[test]
fn descriptor_table_is_sorted_unique_and_complete() {
    let mut prev = None;
    let mut names = std::collections::BTreeSet::new();
    for desc in CODEC_DESCRIPTORS {
        if let Some(p) = prev {
            assert!(p < desc.id, "descriptors unsorted at {}", desc.name);
        }
        prev = Some(desc.id);
        assert!(names.insert(desc.name), "duplicate name {}", desc.name);
        assert!(!desc.name.is_empty());
        // Upstream documents [A-Za-z0-9_] only, but 9.1 ships the literal
        // "acelp.kelvin" descriptor, so a dot is accepted too.
        assert!(
            desc.name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
        );
        for mime in desc.mime_types {
            assert!(!mime.is_empty());
        }
        if !desc.profiles.is_empty() {
            let last = desc.profiles.last().unwrap();
            assert_eq!(
                last.profile, AV_PROFILE_UNKNOWN,
                "{} not terminated",
                desc.name
            );
            assert_eq!(last.name, None);
            let mut ints = std::collections::BTreeSet::new();
            for p in desc.profiles {
                assert!(
                    ints.insert(p.profile),
                    "{} duplicate profile {}",
                    desc.name,
                    p.profile
                );
            }
        }
    }
    assert_eq!(CODEC_DESCRIPTORS.len(), 546);
}

#[test]
fn descriptor_lookup_functions_follow_upstream() {
    let mut prev = None;
    let mut count = 0;
    while let Some(desc) = avcodec_descriptor_next(prev) {
        assert_eq!(avcodec_descriptor_get(desc.id), Some(desc));
        assert_eq!(avcodec_descriptor_get_by_name(desc.name), Some(desc));
        assert_eq!(avcodec_get_type(desc.id), desc.media_type);
        prev = Some(desc);
        count += 1;
    }
    assert_eq!(count, CODEC_DESCRIPTORS.len());
    assert_eq!(avcodec_descriptor_next(prev), None);

    assert_eq!(avcodec_descriptor_get(AV_CODEC_ID_NONE), None);
    assert_eq!(avcodec_descriptor_get_by_name("does_not_exist"), None);
    assert_eq!(avcodec_get_type(i32::MAX), -1);

    assert_eq!(avcodec_get_name(AV_CODEC_ID_NONE), "none");
    assert_eq!(avcodec_get_name(AV_CODEC_ID_H264), "h264");
    assert_eq!(avcodec_get_name(i32::MAX), "unknown_codec");
}

#[test]
fn profile_name_returns_null_for_unresolvable_profiles() {
    assert_eq!(
        avcodec_profile_name(AV_CODEC_ID_H264, AV_PROFILE_UNKNOWN),
        None
    );
    assert_eq!(avcodec_profile_name(AV_CODEC_ID_H264, 12345), None);
    assert_eq!(avcodec_profile_name(AV_CODEC_ID_MPEG4, 9999), None);
    // Codec without a profile table.
    assert_eq!(avcodec_profile_name(AV_CODEC_ID_PCM_S16LE, 1), None);
    // Unknown codec id.
    assert_eq!(avcodec_profile_name(i32::MAX, 1), None);
    // Known pairs.
    assert_eq!(avcodec_profile_name(AV_CODEC_ID_H264, 100), Some("High"));
    assert_eq!(avcodec_profile_name(AV_CODEC_ID_AAC, 1), Some("LC"));
}

#[test]
fn profile_tables_are_terminated_and_unique() {
    use rustmpeg_codec_core::profiles::*;
    let tables: &[(&str, &[AVProfile])] = &[
        ("ff_aac_profiles", FF_AAC_PROFILES),
        ("ff_dca_profiles", FF_DCA_PROFILES),
        ("ff_eac3_profiles", FF_EAC3_PROFILES),
        ("ff_truehd_profiles", FF_TRUEHD_PROFILES),
        ("ff_mpegh_3da_profiles", FF_MPEGH_3DA_PROFILES),
        ("ff_dnxhd_profiles", FF_DNXHD_PROFILES),
        ("ff_h264_profiles", FF_H264_PROFILES),
        ("ff_vvc_profiles", FF_VVC_PROFILES),
        ("ff_hevc_profiles", FF_HEVC_PROFILES),
        ("ff_jpeg2000_profiles", FF_JPEG2000_PROFILES),
        ("ff_mpeg2_video_profiles", FF_MPEG2_VIDEO_PROFILES),
        ("ff_mpeg4_video_profiles", FF_MPEG4_VIDEO_PROFILES),
        ("ff_vc1_profiles", FF_VC1_PROFILES),
        ("ff_vp9_profiles", FF_VP9_PROFILES),
        ("ff_av1_profiles", FF_AV1_PROFILES),
        ("ff_sbc_profiles", FF_SBC_PROFILES),
        ("ff_prores_profiles", FF_PRORES_PROFILES),
        ("ff_prores_raw_profiles", FF_PRORES_RAW_PROFILES),
        ("ff_mjpeg_profiles", FF_MJPEG_PROFILES),
        ("ff_arib_caption_profiles", FF_ARIB_CAPTION_PROFILES),
        ("ff_evc_profiles", FF_EVC_PROFILES),
        ("ff_apv_profiles", FF_APV_PROFILES),
        ("ff_astc_profiles", FF_ASTC_PROFILES),
    ];
    // profiles.c (release/9.1) defines exactly 23 AVProfile arrays.
    assert_eq!(tables.len(), 23);
    for (name, table) in tables {
        let last = table.last().unwrap_or_else(|| panic!("{name} empty"));
        assert_eq!(last.profile, AV_PROFILE_UNKNOWN, "{name} not terminated");
        assert_eq!(last.name, None, "{name} terminator has a name");
        let mut seen = std::collections::BTreeSet::new();
        for p in *table {
            assert!(seen.insert(p.profile), "{name} duplicate {}", p.profile);
            if p.profile != AV_PROFILE_UNKNOWN {
                assert!(p.name.is_some(), "{name} named entry without name");
            }
        }
    }
}

#[test]
fn mime_types_are_the_upstream_ones() {
    let with_mime: Vec<(&str, &[&str])> = CODEC_DESCRIPTORS
        .iter()
        .filter(|d| !d.mime_types.is_empty())
        .map(|d| (d.name, d.mime_types))
        .collect();
    // codec_desc.c (release/9.1) has 25 descriptors carrying mime_types.
    assert_eq!(with_mime.len(), 25);
    assert_eq!(desc_by_name("mjpeg").mime_types, &["image/jpeg"] as &[&str]);
    assert_eq!(
        desc_by_name("ttf").mime_types,
        &["application/x-truetype-font", "application/x-font"] as &[&str]
    );
    assert_eq!(desc_by_name("png").mime_types, &["image/png"] as &[&str]);
    assert_eq!(
        desc_by_name("mpegts").mime_types,
        &["application/MP2T"] as &[&str]
    );
    assert_eq!(
        desc_by_name("bin_data").mime_types,
        &["application/octet-stream"] as &[&str]
    );
}
