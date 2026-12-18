//! Oracle test for `pixfmt`: the embedded fixture is generated at dev time from
//! FFmpeg release/9.1 (7b14643) `libavutil/pixfmt.h` (enum order -> numeric id)
//! joined with `libavutil/pixdesc.c` (`av_pix_fmt_descriptors[].name`/`.flags`).
//!
//! Every entry is checked in both directions against `av_pix_fmt_name` /
//! `av_pix_fmt_from_name`, and every descriptor flag word is checked against
//! `av_pix_fmt_flags`.

use rustmpeg_util::pixfmt::*;

const ORACLE: &str = include_str!("fixtures/pixfmt_oracle.txt");

#[derive(Debug, Clone, Copy)]
struct OracleEntry {
    id: i32,
    name: &'static str,
    flags: u64,
    enum_name: &'static str,
}

fn oracle() -> Vec<OracleEntry> {
    ORACLE
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let mut it = l.split('\t');
            let id: i32 = it.next().unwrap().parse().unwrap();
            let name = it.next().unwrap();
            let flags: u64 = it.next().unwrap().parse().unwrap();
            let enum_name = it.next().unwrap();
            assert!(it.next().is_none(), "malformed oracle line: {l}");
            OracleEntry { id, name, flags, enum_name }
        })
        .collect()
}

#[test]
fn name_and_id_round_trip_both_ways() {
    for e in oracle() {
        assert_eq!(
            av_pix_fmt_name(e.id),
            Some(e.name),
            "av_pix_fmt_name({}) should be {:?} ({})",
            e.id,
            e.name,
            e.enum_name
        );
        assert_eq!(
            av_pix_fmt_from_name(e.name),
            Some(e.id),
            "av_pix_fmt_from_name({:?}) should be {} ({})",
            e.name,
            e.id,
            e.enum_name
        );
    }
}

#[test]
fn table_covers_exactly_the_upstream_id_range() {
    let o = oracle();
    assert_eq!(o.len(), AV_PIX_FMT_NB as usize, "one descriptor per upstream format");
    for id in -1..AV_PIX_FMT_NB {
        let expected = o.iter().find(|e| e.id == id);
        match expected {
            Some(e) => assert_eq!(av_pix_fmt_name(id), Some(e.name), "id {id}"),
            None => assert_eq!(av_pix_fmt_name(id), None, "id {id} has no upstream descriptor"),
        }
    }
    assert_eq!(av_pix_fmt_name(AV_PIX_FMT_NONE), None);
    assert_eq!(av_pix_fmt_name(AV_PIX_FMT_NB), None);
    assert_eq!(av_pix_fmt_from_name("not_a_pix_fmt"), None);

    // No duplicated ids or names in the table.
    for (i, a) in o.iter().enumerate() {
        for b in &o[i + 1..] {
            assert_ne!(a.id, b.id);
            assert_ne!(a.name, b.name);
        }
    }
}

#[test]
fn flags_match_pixdesc() {
    for e in oracle() {
        assert_eq!(
            av_pix_fmt_flags(e.id),
            e.flags,
            "flags for {} ({})",
            e.enum_name,
            e.id
        );
    }
}

#[test]
fn flags_spot_checks_against_pixdesc_c() {
    // Entries chosen to cover every flag bit used by pixdesc.c.
    assert_eq!(av_pix_fmt_flags(AV_PIX_FMT_YUV420P), AV_PIX_FMT_FLAG_PLANAR);
    assert_eq!(av_pix_fmt_flags(AV_PIX_FMT_RGB24), AV_PIX_FMT_FLAG_RGB);
    assert_eq!(av_pix_fmt_flags(AV_PIX_FMT_MONOWHITE), AV_PIX_FMT_FLAG_BITSTREAM);
    assert_eq!(av_pix_fmt_flags(AV_PIX_FMT_RGB48BE), AV_PIX_FMT_FLAG_BE | AV_PIX_FMT_FLAG_RGB);
    assert_eq!(
        av_pix_fmt_flags(AV_PIX_FMT_PAL8),
        AV_PIX_FMT_FLAG_PALETTE | AV_PIX_FMT_FLAG_ALPHA
    );
    assert_eq!(
        av_pix_fmt_flags(AV_PIX_FMT_GBRAP),
        AV_PIX_FMT_FLAG_PLANAR | AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_ALPHA
    );
    assert_eq!(av_pix_fmt_flags(99), AV_PIX_FMT_FLAG_XYZ); // AV_PIX_FMT_XYZ12LE
    assert_eq!(av_pix_fmt_flags(183), AV_PIX_FMT_FLAG_FLOAT); // AV_PIX_FMT_GRAYF32LE
    assert_eq!(
        av_pix_fmt_flags(139), // AV_PIX_FMT_BAYER_BGGR8
        AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_BAYER
    );
    assert_eq!(av_pix_fmt_flags(44), AV_PIX_FMT_FLAG_HWACCEL); // AV_PIX_FMT_VAAPI
    // The two entries that were stale before the 9.1 sync:
    assert_eq!(av_pix_fmt_flags(179), AV_PIX_FMT_FLAG_HWACCEL); // AV_PIX_FMT_OPENCL
    assert_eq!(
        av_pix_fmt_flags(234), // AV_PIX_FMT_RGBF16LE
        AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_FLOAT
    );
    assert_eq!(av_pix_fmt_name(234), Some("rgbf16le"));
    assert_eq!(av_pix_fmt_name(179), Some("opencl"));
}

#[test]
fn exported_constants_match_upstream_ids() {
    // Native-endian aliases (GBRP10, RGB555, RGB565) resolve to their LE
    // variants on this little-endian host, mirroring AV_PIX_FMT_NE.
    let constants: &[(&str, i32)] = &[
        ("AV_PIX_FMT_YUV420P", AV_PIX_FMT_YUV420P),
        ("AV_PIX_FMT_YUYV422", AV_PIX_FMT_YUYV422),
        ("AV_PIX_FMT_RGB24", AV_PIX_FMT_RGB24),
        ("AV_PIX_FMT_BGR24", AV_PIX_FMT_BGR24),
        ("AV_PIX_FMT_YUV422P", AV_PIX_FMT_YUV422P),
        ("AV_PIX_FMT_YUV444P", AV_PIX_FMT_YUV444P),
        ("AV_PIX_FMT_GRAY8", AV_PIX_FMT_GRAY8),
        ("AV_PIX_FMT_NV12", AV_PIX_FMT_NV12),
        ("AV_PIX_FMT_NV21", AV_PIX_FMT_NV21),
        ("AV_PIX_FMT_UYVY422", AV_PIX_FMT_UYVY422),
        ("AV_PIX_FMT_BGRA", AV_PIX_FMT_BGRA),
        ("AV_PIX_FMT_0RGB", AV_PIX_FMT_0RGB),
        ("AV_PIX_FMT_RGBA", AV_PIX_FMT_RGBA),
        ("AV_PIX_FMT_ARGB", AV_PIX_FMT_ARGB),
        ("AV_PIX_FMT_ABGR", AV_PIX_FMT_ABGR),
        ("AV_PIX_FMT_YUV420P10LE", AV_PIX_FMT_YUV420P10LE),
        ("AV_PIX_FMT_YUV422P10LE", AV_PIX_FMT_YUV422P10LE),
        ("AV_PIX_FMT_YUV444P10LE", AV_PIX_FMT_YUV444P10LE),
        ("AV_PIX_FMT_GRAY16BE", AV_PIX_FMT_GRAY16BE),
        ("AV_PIX_FMT_RGB48BE", AV_PIX_FMT_RGB48BE),
        ("AV_PIX_FMT_RGB48LE", AV_PIX_FMT_RGB48LE),
        ("AV_PIX_FMT_RGB555LE", AV_PIX_FMT_RGB555LE),
        ("AV_PIX_FMT_RGBA64BE", AV_PIX_FMT_RGBA64BE),
        ("AV_PIX_FMT_YA16BE", AV_PIX_FMT_YA16BE),
        ("AV_PIX_FMT_YA16LE", AV_PIX_FMT_YA16LE),
        ("AV_PIX_FMT_YA8", AV_PIX_FMT_YA8),
        ("AV_PIX_FMT_P010LE", AV_PIX_FMT_P010LE),
        ("AV_PIX_FMT_YUVJ420P", AV_PIX_FMT_YUVJ420P),
        ("AV_PIX_FMT_YUVJ444P", AV_PIX_FMT_YUVJ444P),
        ("AV_PIX_FMT_PAL8", AV_PIX_FMT_PAL8),
        ("AV_PIX_FMT_MONOWHITE", AV_PIX_FMT_MONOWHITE),
        ("AV_PIX_FMT_MONOBLACK", AV_PIX_FMT_MONOBLACK),
        ("AV_PIX_FMT_YUV410P", AV_PIX_FMT_YUV410P),
        ("AV_PIX_FMT_YUV411P", AV_PIX_FMT_YUV411P),
        ("AV_PIX_FMT_GBRP", AV_PIX_FMT_GBRP),
        ("AV_PIX_FMT_YUV440P", AV_PIX_FMT_YUV440P),
        ("AV_PIX_FMT_YUVA420P", AV_PIX_FMT_YUVA420P),
        ("AV_PIX_FMT_YUVA422P", AV_PIX_FMT_YUVA422P),
        ("AV_PIX_FMT_YUVA444P", AV_PIX_FMT_YUVA444P),
        ("AV_PIX_FMT_GBRP10LE", AV_PIX_FMT_GBRP10LE),
        ("AV_PIX_FMT_GBRP10LE", AV_PIX_FMT_GBRP10),
        ("AV_PIX_FMT_GRAY16LE", AV_PIX_FMT_GRAY16LE),
        ("AV_PIX_FMT_RGB555LE", AV_PIX_FMT_RGB555),
        ("AV_PIX_FMT_RGB565LE", AV_PIX_FMT_RGB565),
        ("AV_PIX_FMT_BGR555LE", AV_PIX_FMT_BGR555LE),
        ("AV_PIX_FMT_GBRP16LE", AV_PIX_FMT_GBRP16LE),
        ("AV_PIX_FMT_GBRAP16LE", AV_PIX_FMT_GBRAP16LE),
        ("AV_PIX_FMT_GBRAP", AV_PIX_FMT_GBRAP),
        ("AV_PIX_FMT_GBRAP10LE", AV_PIX_FMT_GBRAP10LE),
        ("AV_PIX_FMT_RGB565LE", AV_PIX_FMT_RGB565LE),
        ("AV_PIX_FMT_BGR565LE", AV_PIX_FMT_BGR565LE),
    ];
    let o = oracle();
    assert_eq!(AV_PIX_FMT_NONE, -1);
    assert_eq!(AV_PIX_FMT_NB, o.len() as i32);
    for (enum_name, value) in constants {
        let expected = o
            .iter()
            .find(|e| e.enum_name == *enum_name)
            .unwrap_or_else(|| panic!("{enum_name} not in upstream oracle"));
        assert_eq!(*value, expected.id, "{enum_name}");
    }
}
