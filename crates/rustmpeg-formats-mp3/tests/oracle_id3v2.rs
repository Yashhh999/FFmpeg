//! Oracle differential for the ID3v2 core.
//!
//! Every fixture under `tests/id3v2/` was produced either by the reference
//! build (`ffmpeg version 9.1-full_build-www.gyan.dev`, libavformat 63.16.100)
//! or hand-crafted from the same audio stub; the `*.ffprobe.txt` files are
//! verbatim `ffprobe -show_entries format_tags / stream / chapter` output of
//! the reference demuxer, so they encode exactly what libavformat's ID3v2
//! parser produced. The writer checks re-encode parsed metadata with
//! `Id3v2Writer` and require the bytes to be identical to the reference
//! muxer's tag (`ref/*.ref.mp3`).

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_formats_mp3::id3v2::*;
use rustmpeg_formats_mp3::id3v2enc::*;

fn load(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/id3v2")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

#[derive(Default, Debug, PartialEq, Eq)]
struct PStream {
    codec_name: String,
    width: u32,
    height: u32,
    attached_pic: i32,
    tags: Vec<(String, String)>,
}

#[derive(Default, Debug, PartialEq, Eq)]
struct PChapter {
    id: i64,
    start: i64,
    end: i64,
    tags: Vec<(String, String)>,
}

#[derive(Default, Debug)]
struct PExpect {
    streams: Vec<PStream>,
    chapters: Vec<PChapter>,
    format_tags: Vec<(String, String)>,
}

/// Parse the stored ffprobe output (default writer sections).
fn parse_expect(name: &str) -> PExpect {
    let text = String::from_utf8(load(&format!("{name}.ffprobe.txt"))).unwrap();
    let mut e = PExpect::default();
    let mut section = "";
    for line in text.lines() {
        match line {
            "[STREAM]" => {
                e.streams.push(PStream::default());
                section = "stream";
                continue;
            }
            "[/STREAM]" => {
                section = "";
                continue;
            }
            "[CHAPTER]" => {
                e.chapters.push(PChapter::default());
                section = "chapter";
                continue;
            }
            "[/CHAPTER]" => {
                section = "";
                continue;
            }
            "[FORMAT]" => {
                section = "format";
                continue;
            }
            "[/FORMAT]" => {
                section = "";
                continue;
            }
            _ => {}
        }
        let (k, v) = line.split_once('=').unwrap_or((line, ""));
        match section {
            "stream" => {
                let s = e.streams.last_mut().unwrap();
                match k {
                    "codec_name" => s.codec_name = v.into(),
                    "width" => s.width = v.parse().unwrap(),
                    "height" => s.height = v.parse().unwrap(),
                    "DISPOSITION:attached_pic" => s.attached_pic = v.parse().unwrap(),
                    _ => {
                        if let Some(k) = k.strip_prefix("TAG:") {
                            s.tags.push((k.into(), v.into()));
                        }
                    }
                }
            }
            "chapter" => {
                let c = e.chapters.last_mut().unwrap();
                match k {
                    "id" => c.id = v.parse().unwrap(),
                    "start" => c.start = v.parse().unwrap(),
                    "end" => c.end = v.parse().unwrap(),
                    _ => {
                        if let Some(k) = k.strip_prefix("TAG:") {
                            c.tags.push((k.into(), v.into()));
                        }
                    }
                }
            }
            "format" => {
                if let Some(k) = k.strip_prefix("TAG:") {
                    e.format_tags.push((k.into(), v.into()));
                }
            }
            _ => {}
        }
    }
    e
}

fn read_id3v2(name: &str) -> Id3v2ReadResult {
    let data = load(name);
    let mut io = MemoryIo::from_slice(&data);
    id3v2_read_dict(&mut io, ID3V2_DEFAULT_MAGIC)
}

fn codec_name(id: i32) -> &'static str {
    use rustmpeg_codec_core::codec_id::*;
    match id {
        AV_CODEC_ID_PNG => "png",
        AV_CODEC_ID_MJPEG => "mjpeg",
        AV_CODEC_ID_GIF => "gif",
        AV_CODEC_ID_BMP => "bmp",
        AV_CODEC_ID_TIFF => "tiff",
        AV_CODEC_ID_WEBP => "webp",
        AV_CODEC_ID_JPEGXL => "jxl",
        _ => "none",
    }
}

fn png_dims(data: &[u8]) -> Option<(u32, u32)> {
    if data.len() < 24 || &data[..8] != b"\x89PNG\r\n\x1a\n" || &data[12..16] != b"IHDR" {
        return None;
    }
    Some((
        u32::from_be_bytes(data[16..20].try_into().unwrap()),
        u32::from_be_bytes(data[20..24].try_into().unwrap()),
    ))
}

/// Compare our parse of `name` against the stored ffprobe expectation for
/// format tags (after the PRIV merge the demuxer performs), attached picture
/// streams and chapters.
fn check_fixture(name: &str) {
    let exp = parse_expect(name);
    let res = read_id3v2(name);

    let mut md = res.metadata.clone();
    id3v2_parse_priv_dict(&mut md, &res.extra_meta);
    assert_eq!(md, exp.format_tags, "{name}: format tags");

    let pics = id3v2_parse_apic(&res.extra_meta);
    let exp_pics: Vec<&PStream> = exp.streams.iter().filter(|s| s.attached_pic == 1).collect();
    assert_eq!(pics.len(), exp_pics.len(), "{name}: picture count");
    for (p, e) in pics.iter().zip(exp_pics) {
        assert_eq!(codec_name(p.codec_id), e.codec_name, "{name}: picture codec");
        let mut tags = Vec::new();
        if !p.description.is_empty() {
            tags.push(("title".to_string(), p.description.clone()));
        }
        tags.push(("comment".to_string(), p.picture_type.to_string()));
        assert_eq!(tags, e.tags, "{name}: picture tags");
        if e.width != 0 || e.height != 0 {
            assert_eq!(
                png_dims(&p.data),
                Some((e.width, e.height)),
                "{name}: picture dimensions"
            );
        }
    }

    let chaps = id3v2_parse_chapters(&res.extra_meta);
    assert_eq!(chaps.len(), exp.chapters.len(), "{name}: chapter count");
    for (c, e) in chaps.iter().zip(&exp.chapters) {
        assert_eq!(
            (c.id as i64, c.start, c.end),
            (e.id, e.start, e.end),
            "{name}: chapter times"
        );
        assert_eq!(c.metadata, e.tags, "{name}: chapter tags");
    }
}

#[test]
fn parse_ffmpeg_generated_tags() {
    for name in [
        "ff_v24_all_bx.mp3",
        "ff_v23_all.mp3",
        "ff_v23_utf16.mp3",
        "ff_v24_utf8.mp3",
        "ff_v24_pic.mp3",
        "ff_v23_pic.mp3",
        "ff_v24_chap.mp3",
        "ff_v24_lang.mp3",
        "ff_v24_priv_txxx.mp3",
        "ff_v24_genre_num.mp3",
    ] {
        check_fixture(name);
    }
}

#[test]
fn parse_crafted_tags() {
    for name in [
        "c_v22_full.mp3",
        "c_v23_unsync_global.mp3",
        "c_v24_frame_unsync.mp3",
        "c_v24_footer.mp3",
        "c_v24_ext.mp3",
        "c_v23_ext.mp3",
        "c_v24_encrypted.mp3",
        "c_v24_priv.mp3",
        "c_v24_chap_big.mp3",
        "c_v24_chap_plain_nested.mp3",
        "c_v24_plain_size.mp3",
        "c_v24_broken_size.mp3",
        "c_multi_tag.mp3",
        "c_v24_empty_frame.mp3",
        "c_v24_encodings.mp3",
        "c_v24_surrogate.mp3",
        "c_v22_compressed.mp3",
        "c_v24_bad_version.mp3",
        "c_v24_datalen.mp3",
        "c_v24_dup_text.mp3",
        "c_v24_tcon_odd.mp3",
        "c_v24_tcon_over.mp3",
        "c_v24_comm_lang.mp3",
        "c_v24_apic_edge.mp3",
        "c_v24_surrogate_bad.mp3",
        "c_v24_utf16_empty_bom.mp3",
        "c_v22_pic_ok.mp3",
        "c_v24_ext_bad.mp3",
        "c_v23_ext_long.mp3",
    ] {
        check_fixture(name);
    }
}

#[test]
fn v22_date_and_genre_conversion() {
    let res = read_id3v2("c_v22_full.mp3");
    let get = |k: &str| {
        res.metadata
            .iter()
            .find(|(key, _)| key == k)
            .map(|(_, v)| v.clone())
    };
    assert_eq!(get("date").as_deref(), Some("1987-31-12 10:11"));
    assert_eq!(get("genre").as_deref(), Some("Rock"));
    assert_eq!(get("title").as_deref(), Some("Title 22"));
    assert_eq!(get("comment-eng").as_deref(), Some("v22 comment"));
    assert_eq!(get("mykey").as_deref(), Some("myval"));
}

#[test]
fn geob_extra_meta() {
    let res = read_id3v2("c_v24_geob.mp3");
    assert_eq!(res.extra_meta.len(), 1);
    let Id3v2ExtraMetaData::Geob(g) = &res.extra_meta[0].data else {
        panic!("not GEOB: {:?}", res.extra_meta[0]);
    };
    assert_eq!(g.mime_type, "application/octet-stream");
    assert_eq!(g.file_name, "file.bin");
    assert_eq!(g.description, "desc");
    assert_eq!(g.data, (0u8..8).collect::<Vec<_>>());
    assert_eq!(g.datasize, 8);

    // ID3v2.2 "GEO" frame (3-char id, same layout)
    let res = read_id3v2("c_v22_pic_ok.mp3");
    let geob: Vec<&Id3v2ExtraMetaGeob> = res
        .extra_meta
        .iter()
        .filter_map(|m| match &m.data {
            Id3v2ExtraMetaData::Geob(g) => Some(g),
            _ => None,
        })
        .collect();
    assert_eq!(geob.len(), 1);
    assert_eq!(geob[0].mime_type, "text/plain");
    assert_eq!(geob[0].file_name, "a.txt");
    assert_eq!(geob[0].description, "gdesc");
    assert_eq!(geob[0].data, b"xyz");
}

#[test]
fn apic_payload_matches_embedded_cover() {
    let res = read_id3v2("ff_v24_pic.mp3");
    let pics = id3v2_parse_apic(&res.extra_meta);
    assert_eq!(pics.len(), 1);
    assert_eq!(pics[0].codec_id, rustmpeg_codec_core::codec_id::AV_CODEC_ID_PNG);
    assert_eq!(pics[0].data, load("cover.png"), "APIC payload must be the PNG verbatim");
    assert_eq!(png_dims(&pics[0].data), Some((16, 16)));
}

#[test]
fn id3v1_only_tag() {
    let exp = parse_expect("c_v1_only.mp3");
    let data = load("c_v1_only.mp3");
    let mut io = MemoryIo::from_slice(&data);
    let res = id3v2_read_dict(&mut io, ID3V2_DEFAULT_MAGIC);
    assert!(res.metadata.is_empty());
    assert!(res.extra_meta.is_empty());
    let mut md = Metadata::new();
    id3v1_read(&mut io, &mut md);
    assert_eq!(md, exp.format_tags);
    // get_string trims trailing spaces and stops at NUL.
    assert_eq!(md[0], ("title".to_string(), "Title One".to_string()));
    assert_eq!(md[4], ("comment".to_string(), "Comment One".to_string()));
    assert_eq!(md[5], ("track".to_string(), "7".to_string()));
    assert_eq!(md[6], ("genre".to_string(), "Rock".to_string()));
}

/// zlib-compressed frames are skipped by this port (the reference build has
/// zlib enabled and decodes them) - see the documented limit in id3v2.rs.
#[test]
fn compressed_frame_is_skipped_without_zlib() {
    let exp = parse_expect("c_v24_compressed.mp3");
    let res = read_id3v2("c_v24_compressed.mp3");
    assert_eq!(
        res.metadata,
        vec![("artist".to_string(), "After Comp".to_string())]
    );
    // The oracle (zlib enabled) additionally sees the decompressed title.
    assert!(exp
        .format_tags
        .contains(&("title".to_string(), "Compressed Title".to_string())));
    // The following frame is still reachable: the compressed frame is skipped
    // by its on-disk length.
    assert_eq!(exp.format_tags[1], res.metadata[0]);
}

#[test]
fn probe_and_syncsafe_helpers() {
    let hdr = b"ID3\x04\x00\x00\x00\x00\x00\x0a";
    assert!(id3v2_match(hdr, ID3V2_DEFAULT_MAGIC));
    assert_eq!(id3v2_tag_len(hdr), 20);
    // footer flag adds 10
    let mut hdr_footer = *hdr;
    hdr_footer[5] = 0x10;
    assert_eq!(id3v2_tag_len(&hdr_footer), 30);
    // version 0xff is rejected, as are non-syncsafe size bytes
    let mut bad = *hdr;
    bad[3] = 0xff;
    assert!(!id3v2_match(&bad, ID3V2_DEFAULT_MAGIC));
    let mut bad = *hdr;
    bad[7] = 0x80;
    assert!(!id3v2_match(&bad, ID3V2_DEFAULT_MAGIC));
    assert!(!id3v2_match(b"ID", ID3V2_DEFAULT_MAGIC));
    // size 0x0FFFFFFF round trip through the syncsafe encoders
    assert_eq!(id3v2_tag_len(b"ID3\x03\x00\x00\x7f\x7f\x7f\x7f"), 10 + 0x0FFFFFFF);
}

#[test]
fn metadata_conversion_is_case_insensitive_and_ordered() {
    let mut m: Metadata = vec![
        ("title".into(), "T".into()),
        ("TPE1".into(), "A".into()),
        ("artist".into(), "A2".into()),
    ];
    metadata_conv(&mut m, Some(ID3V2_34_METADATA_CONV), None);
    assert_eq!(
        m,
        vec![
            ("TIT2".to_string(), "T".to_string()),
            ("TPE1".to_string(), "A".to_string()),
            ("TPE1".to_string(), "A2".to_string()),
        ]
    );
}

#[test]
fn dict_set_semantics() {
    let mut m: Metadata = vec![("a".into(), "1".into()), ("b".into(), "2".into())];
    // overwrite: swap-remove then append
    dict_set(&mut m, "a", Some("9"), 0);
    assert_eq!(
        m,
        vec![("b".to_string(), "2".to_string()), ("a".to_string(), "9".to_string())]
    );
    // dont-overwrite keeps the existing entry
    dict_set(&mut m, "A", Some("x"), AV_DICT_DONT_OVERWRITE);
    assert_eq!(m[1], ("a".to_string(), "9".to_string()));
    // case-insensitive lookup, delete by None
    assert_eq!(dict_get(&m, "B", None, 0), Some(0));
    dict_set(&mut m, "b", None, 0);
    assert_eq!(m, vec![("a".to_string(), "9".to_string())]);
}

// ---------------------------------------------------------------------------
// Writer: metadata dictionary -> ID3v2 tag bytes, compared against the
// reference muxer's output for the same input file.
// ---------------------------------------------------------------------------

fn tag_of(data: &[u8]) -> &[u8] {
    if data.starts_with(b"ID3") {
        &data[..id3v2_tag_len(data) as usize]
    } else {
        &[]
    }
}

/// What the muxer receives: demuxed format metadata (with the PRIV merge the
/// demuxer does) minus the `encoder` key that mux.c deletes for bit-exact
/// output (`AVFMT_FLAG_BITEXACT`).
fn metadata_for_write(name: &str) -> Metadata {
    let res = read_id3v2(name);
    let mut md = res.metadata.clone();
    id3v2_parse_priv_dict(&mut md, &res.extra_meta);
    // mux.c: av_dict_set(&s->metadata, "encoder", NULL, 0) - a swap-remove,
    // so the last entry takes the encoder slot.
    dict_set(&mut md, "encoder", None, 0);
    md
}

/// Encode `fixture`'s metadata (and optional APIC stream) with `version` and
/// require byte identity with the reference tag in `refname`, plus the
/// reference ID3v1 trailer when the muxer wrote one.
fn check_writer(fixture: &str, refname: &str, version: i32, padding: i32, apic: bool) {
    let mut md = metadata_for_write(fixture);
    let refdata = load(&format!("ref/{refname}"));
    let mut w = Id3v2Writer::start(version, ID3V2_DEFAULT_MAGIC);
    if apic {
        // write_apic is fed from the picture stream the demuxer created.
        let res = read_id3v2(fixture);
        let pics = id3v2_parse_apic(&res.extra_meta);
        assert_eq!(pics.len(), 1);
        let p = &pics[0];
        let mut st: Metadata = Vec::new();
        if !p.description.is_empty() {
            dict_set(&mut st, "title", Some(&p.description), 0);
        }
        dict_set(&mut st, "comment", Some(p.picture_type), 0);
        w.write_metadata(&mut md, &mut []).unwrap();
        w.write_apic(p.codec_id, &st, &p.data).unwrap();
    } else {
        w.write_metadata(&mut md, &mut []).unwrap();
    }
    w.finish(padding);
    let ours = w.into_bytes();
    assert_eq!(ours, tag_of(&refdata), "{fixture} -> {refname}: ID3v2 tag");

    let mut v1 = [0u8; ID3V1_TAG_SIZE];
    let cnt = id3v1_create_tag(&md, &mut v1);
    let tail = &refdata[refdata.len() - ID3V1_TAG_SIZE..];
    assert_eq!(
        tail.starts_with(b"TAG"),
        cnt > 0,
        "{fixture} -> {refname}: ID3v1 presence"
    );
    if cnt > 0 {
        assert_eq!(v1, tail, "{fixture} -> {refname}: ID3v1 tag");
    }
}

#[test]
fn writer_v24_matches_reference() {
    check_writer("ff_v24_all_bx.mp3", "v24_all_bx_v4.mp3.ref.mp3", 4, -1, false);
    check_writer("ff_v24_utf8.mp3", "v24_utf8_v4.mp3.ref.mp3", 4, -1, false);
    check_writer("ff_v24_lang.mp3", "v24_lang_v4.mp3.ref.mp3", 4, -1, false);
    check_writer("ff_v24_priv_txxx.mp3", "v24_priv_txxx_v4.mp3.ref.mp3", 4, -1, false);
    check_writer("ff_v24_genre_num.mp3", "v24_genre_num_v4.mp3.ref.mp3", 4, -1, false);
    check_writer("ff_v23_all.mp3", "v23_all_v4.mp3.ref.mp3", 4, -1, false);
}

#[test]
fn writer_v23_matches_reference() {
    check_writer("ff_v23_all.mp3", "v23_all_v3.mp3.ref.mp3", 3, -1, false);
    check_writer("ff_v23_utf16.mp3", "v23_utf16_v3.mp3.ref.mp3", 3, -1, false);
}

#[test]
fn writer_apic_matches_reference() {
    check_writer("ff_v24_pic.mp3", "v24_pic_v4.mp3.ref.mp3", 4, -1, true);
    check_writer("ff_v23_pic.mp3", "v23_pic_v3.mp3.ref.mp3", 3, -1, true);
}

#[test]
fn writer_padding_matches_reference() {
    check_writer("ff_v24_all_bx.mp3", "v24_pad100.mp3.ref.mp3", 4, 100, false);
}

#[test]
fn writer_chapter_roundtrip_is_byte_identical() {
    let data = load("ff_v24_chap.mp3");
    let res = read_id3v2("ff_v24_chap.mp3");
    let chaps = id3v2_parse_chapters(&res.extra_meta);
    let mut inputs: Vec<Id3v2ChapterInput> = chaps
        .iter()
        .map(|c| Id3v2ChapterInput {
            start: c.start,
            end: c.end,
            time_base: c.time_base,
            metadata: c.metadata.clone(),
        })
        .collect();
    let mut md = res.metadata.clone();
    let mut w = Id3v2Writer::start(4, ID3V2_DEFAULT_MAGIC);
    w.write_metadata(&mut md, &mut inputs).unwrap();
    w.finish(-1);
    assert_eq!(w.into_bytes(), tag_of(&data));
}

#[test]
fn writer_frame_layout_and_syncsafe_sizes() {
    // A >127-byte frame forces a syncsafe size in v2.4 and a plain size in
    // v2.3; the header must stay well-formed either way.
    let mut md: Metadata = vec![("TIT2".into(), "A".repeat(200))];
    let v4 = id3v2_write_simple(&mut md.clone(), 4, ID3V2_DEFAULT_MAGIC, -1).unwrap();
    assert_eq!(&v4[..3], b"ID3");
    assert_eq!(v4[3], 4);
    assert_eq!(&v4[10..14], b"TIT2");
    // syncsafe 202 = 0x00 0x00 0x01 0x4A
    assert_eq!(&v4[14..18], &[0x00, 0x00, 0x01, 0x4A]);
    let v3 = id3v2_write_simple(&mut md, 3, ID3V2_DEFAULT_MAGIC, -1).unwrap();
    assert_eq!(v3[3], 3);
    // plain 202 = 0x000000CA
    assert_eq!(&v3[14..18], &[0x00, 0x00, 0x00, 0xCA]);
    // tag size field excludes header and is syncsafe
    assert_eq!(&v4[6..10], &[0x00, 0x00, 0x01, 0x5e]); // 222 = 212 + 10 padding
}

#[test]
fn writer_utf16_bom_and_ascii_downgrade() {
    // v2.3 default encoding is UTF-16+BOM, but an all-ASCII value is
    // downgraded to ISO-8859-1 (same rule as id3v2_put_text_tag).
    let md: Metadata = vec![("TIT2".into(), "ascii".into())];
    let v3 = id3v2_write_simple(&mut md.clone(), 3, ID3V2_DEFAULT_MAGIC, -1).unwrap();
    assert_eq!(v3[20], 0); // encoding byte ISO8859
    // non-ASCII keeps UTF-16 with the LE BOM ff fe.
    let mut md2: Metadata = vec![("TIT2".into(), "Ünï".into())];
    let v3b = id3v2_write_simple(&mut md2, 3, ID3V2_DEFAULT_MAGIC, -1).unwrap();
    assert_eq!(v3b[20], 1);
    assert_eq!(&v3b[21..23], &[0xff, 0xfe]);
    // UTF-16LE bytes of Ünï
    assert_eq!(&v3b[23..31], &[0xdc, 0x00, 0x6e, 0x00, 0xef, 0x00, 0x00, 0x00]);
}

#[test]
fn writer_priv_escaping_and_error() {
    let mut md: Metadata = vec![("id3v2_priv.x".into(), "a\\x41b".into())];
    let tag = id3v2_write_simple(&mut md, 4, ID3V2_DEFAULT_MAGIC, -1).unwrap();
    // PRIV frame, payload owner "x\0" + "aAb"
    let pos = tag.windows(4).position(|w| w == b"PRIV").unwrap();
    assert_eq!(&tag[pos + 4..pos + 8], &[0x00, 0x00, 0x00, 0x05]);
    assert_eq!(&tag[pos + 10..pos + 15], b"x\x00aAb");
    // invalid escape -> AVERROR(EINVAL)
    let mut bad: Metadata = vec![("id3v2_priv.x".into(), "a\\xzz".into())];
    assert_eq!(
        id3v2_write_simple(&mut bad, 4, ID3V2_DEFAULT_MAGIC, -1),
        Err(-22)
    );
}

#[test]
fn writer_creation_time_is_standardized() {
    // ff_standardize_creation_time + ff_dict_set_timestamp
    let mut md: Metadata = vec![(
        "creation_time".into(),
        "2004-05-06T07:08:09Z".into(),
    )];
    let tag = id3v2_write_simple(&mut md, 4, ID3V2_DEFAULT_MAGIC, -1).unwrap();
    // TDEN frame with "2004-05-06T07:08:09.000000Z"
    let needle = b"2004-05-06T07:08:09.000000Z";
    assert!(tag.windows(needle.len()).any(|w| w == needle));
    // no timezone: treated as UTC (documented difference from mktime path)
    let mut md2: Metadata = vec![("creation_time".into(), "2004-05-06 07:08:09".into())];
    let tag2 = id3v2_write_simple(&mut md2, 4, ID3V2_DEFAULT_MAGIC, -1).unwrap();
    assert!(tag2.windows(needle.len()).any(|w| w == needle));
}
