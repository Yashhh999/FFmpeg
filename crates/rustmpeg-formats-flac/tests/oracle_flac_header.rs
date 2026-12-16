//! Oracle differentials for the FLAC picture parser and the FLAC muxer
//! header/trailer, against ffmpeg/ffprobe 9.1 (the reference build).
//!
//! Standalone: the oracle outputs are embedded under `tests/fixtures/`
//! (generated with system ffmpeg 9.1, see `tests/fixtures/README.md`), so no
//! ffmpeg is needed at test time.
//!
//! 1. `flac_picture.c`: the METADATA_BLOCK_PICTURE payloads of the embedded
//!    files are parsed and every field C reads is compared with the block,
//!    while the created attached-pic stream fields are compared with the
//!    captured `ffprobe -show_streams` record.
//! 2. `flacenc.c`/`flacenc_header.c`: each embedded FLAC is demuxed with our
//!    FLAC demuxer, remuxed with our FLAC muxer (metadata, padding and
//!    bitexact flag read back from the fixture), and the result must be
//!    BYTE-IDENTICAL to the oracle file - header and audio frames.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{
    disposition, flags, AVFormatContext, InputFormat, OutputFormat,
};
use rustmpeg_formats_flac::{
    parse_picture, parse_picture_payload, FlacDemuxer, FlacMuxer, PictureParseOptions,
    LIBAVFORMAT_IDENT,
};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket};

const ORACLE_BITEXACT: &[u8] = include_bytes!("fixtures/oracle_bitexact.flac");
const ORACLE_TAGS: &[u8] = include_bytes!("fixtures/oracle_tags.flac");
const ORACLE_PAD0: &[u8] = include_bytes!("fixtures/oracle_pad0.flac");
const ORACLE_PAD1234: &[u8] = include_bytes!("fixtures/oracle_pad1234.flac");
const ORACLE_PIC: &[u8] = include_bytes!("fixtures/oracle_pic.flac");
const ORACLE_PIC_FRONT: &[u8] = include_bytes!("fixtures/oracle_pic_front.flac");
const FFPROBE_PIC: &str = include_str!("fixtures/oracle_pic.ffprobe.txt");
const FFPROBE_PIC_FRONT: &str = include_str!("fixtures/oracle_pic_front.ffprobe.txt");

const FLAC_METADATA_TYPE_PADDING: u8 = 1;
const FLAC_METADATA_TYPE_VORBIS_COMMENT: u8 = 4;
const FLAC_METADATA_TYPE_PICTURE: u8 = 6;

struct Block<'a> {
    typ: u8,
    last: bool,
    body: &'a [u8],
}

fn metadata_blocks(data: &[u8]) -> Vec<Block<'_>> {
    assert_eq!(&data[..4], b"fLaC", "not a FLAC file");
    let mut out = Vec::new();
    let mut p = 4usize;
    loop {
        let h = data[p];
        let size = ((data[p + 1] as usize) << 16) | ((data[p + 2] as usize) << 8) | data[p + 3] as usize;
        out.push(Block {
            typ: h & 0x7f,
            last: h & 0x80 != 0,
            body: &data[p + 4..p + 4 + size],
        });
        p += 4 + size;
        if h & 0x80 != 0 {
            break;
        }
    }
    out
}

fn first_frame_offset(data: &[u8]) -> usize {
    let mut p = 4usize;
    loop {
        let h = data[p];
        let size = ((data[p + 1] as usize) << 16) | ((data[p + 2] as usize) << 8) | data[p + 3] as usize;
        p += 4 + size;
        if h & 0x80 != 0 {
            return p;
        }
    }
}

/// Vorbis comment payload -> (vendor, entries) in dictionary order.
fn vorbis_entries(body: &[u8]) -> (Vec<u8>, Vec<(String, String)>) {
    let vl = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
    let vendor = body[4..4 + vl].to_vec();
    let mut p = 4 + vl;
    let n = u32::from_le_bytes(body[p..p + 4].try_into().unwrap()) as usize;
    p += 4;
    let mut entries = Vec::with_capacity(n);
    for _ in 0..n {
        let l = u32::from_le_bytes(body[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        let e = &body[p..p + l];
        p += l;
        let eq = e.iter().position(|&b| b == b'=').unwrap();
        entries.push((
            String::from_utf8_lossy(&e[..eq]).to_string(),
            String::from_utf8_lossy(&e[eq + 1..]).to_string(),
        ));
    }
    (vendor, entries)
}

struct Demuxed {
    ctx: AVFormatContext,
    packets: Vec<AVPacket>,
}

fn demux(data: &[u8]) -> Demuxed {
    let mut io = MemoryIo::from_slice(data);
    let mut demux = FlacDemuxer::new();
    let mut ctx = AVFormatContext::new("oracle.flac");
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    Demuxed { ctx, packets }
}

fn mux_ctx_from(d: &Demuxed) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("remux.flac");
    ctx.streams.clone_from(&d.ctx.streams);
    ctx
}

fn assert_bytes_eq(actual: &[u8], expected: &[u8], what: &str) {
    if actual == expected {
        return;
    }
    let i = actual
        .iter()
        .zip(expected.iter())
        .position(|(a, b)| a != b)
        .unwrap_or(actual.len().min(expected.len()));
    let lo = i.saturating_sub(8);
    panic!(
        "{what}: first difference at byte {i} (ours {} bytes, oracle {} bytes)\n  ours:   {:02x?}\n  oracle: {:02x?}",
        actual.len(),
        expected.len(),
        &actual[lo..(i + 9).min(actual.len())],
        &expected[lo..(i + 9).min(expected.len())],
    );
}

/// Demux -> mux -> compare with the oracle, including the header prefix.
fn roundtrip(data: &[u8], force_rgb24: bool) {
    let blocks = metadata_blocks(data);
    let padding = blocks
        .iter()
        .find(|b| b.typ == FLAC_METADATA_TYPE_PADDING)
        .map_or(0, |b| b.body.len() as i32);
    let comment = blocks.iter().find(|b| b.typ == FLAC_METADATA_TYPE_VORBIS_COMMENT);
    let (vendor, entries) = comment.map_or((Vec::new(), Vec::new()), |b| vorbis_entries(b.body));
    let bitexact = vendor == b"ffmpeg";

    let d = demux(data);
    let mut ctx = mux_ctx_from(&d);
    if bitexact {
        ctx.flags |= flags::BITEXACT;
    }
    if force_rgb24 {
        for st in &mut ctx.streams {
            if st.disposition & disposition::ATTACHED_PIC != 0 {
                // ffprobe's pix_fmt comes from avformat_find_stream_info
                // probing the picture; ff_flac_parse_picture itself leaves
                // codecpar->format untouched. The muxer's depth field needs it.
                st.codecpar.format = rustmpeg_util::AV_PIX_FMT_RGB24;
            }
        }
    }

    let mut mux = FlacMuxer::new();
    mux.metadata = entries;
    mux.metadata_header_padding = padding;
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();

    // Audio packets first: with an attached picture they must be queued
    // until the picture arrives.
    for p in &d.packets {
        mux.write_packet(&mut ctx, &mut io, p).unwrap();
    }
    // Attached pictures are sent as packets by fftools (attached_pic).
    let pic_packets: Vec<AVPacket> = ctx
        .streams
        .iter()
        .filter(|st| st.disposition & disposition::ATTACHED_PIC != 0)
        .map(|st| {
            let mut pkt = AVPacket::new(&st.codecpar.extradata);
            pkt.stream_index = st.index;
            pkt
        })
        .collect();
    for pkt in &pic_packets {
        mux.write_packet(&mut ctx, &mut io, pkt).unwrap();
    }
    mux.write_trailer(&mut ctx, &mut io).unwrap();
    let out = io.into_bytes();

    let header = first_frame_offset(data);
    assert_bytes_eq(&out[..header], &data[..header], "header prefix");
    assert_bytes_eq(&out, data, "whole file");
}

#[test]
fn oracle_bitexact_roundtrip() {
    roundtrip(ORACLE_BITEXACT, false);
}

#[test]
fn oracle_tags_roundtrip() {
    roundtrip(ORACLE_TAGS, false);
}

#[test]
fn oracle_padding_zero_roundtrip() {
    roundtrip(ORACLE_PAD0, false);
}

#[test]
fn oracle_padding_1234_roundtrip() {
    roundtrip(ORACLE_PAD1234, false);
}

#[test]
fn oracle_picture_roundtrip() {
    roundtrip(ORACLE_PIC, true);
}

#[test]
fn oracle_picture_front_roundtrip() {
    roundtrip(ORACLE_PIC_FRONT, true);
}

/// ffprobe `-show_streams` text -> key/value map of one stream section.
fn ffprobe_stream<'a>(text: &'a str, index: u32) -> Vec<(&'a str, &'a str)> {
    let mut out = Vec::new();
    let mut in_stream = false;
    for line in text.lines() {
        let line = line.trim_end();
        if line == "[STREAM]" {
            in_stream = false;
            continue;
        }
        if line == "[/STREAM]" {
            in_stream = false;
            continue;
        }
        if let Some(v) = line.strip_prefix("index=") {
            in_stream = v.parse::<u32>().unwrap() == index;
            continue;
        }
        if in_stream {
            if let Some((k, v)) = line.split_once('=') {
                out.push((k, v));
            }
        }
    }
    out
}

fn probe<'a>(fields: &[(&'a str, &'a str)], key: &str) -> &'a str {
    fields
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, v)| *v)
        .unwrap_or_else(|| panic!("ffprobe field {key} missing"))
}

fn check_picture_oracle(
    data: &[u8],
    probe_text: &str,
    exp_type: u32,
    exp_comment: &str,
    exp_title: Option<&str>,
) {
    let blocks = metadata_blocks(data);
    let pic_block = blocks
        .iter()
        .find(|b| b.typ == FLAC_METADATA_TYPE_PICTURE)
        .expect("picture block");
    let payload = pic_block.body;

    // Raw field mapping of the block.
    let pic = parse_picture_payload(
        payload,
        payload.len(),
        PictureParseOptions {
            truncate_workaround: true,
            ..PictureParseOptions::default()
        },
    )
    .unwrap()
    .expect("valid picture");
    assert_eq!(pic.pic_type, exp_type);
    assert_eq!(pic.mime, b"image/png");
    assert_eq!(pic.codec_id, AV_CODEC_ID_PNG);
    assert_eq!(pic.description, exp_title.map_or(&[][..], str::as_bytes));
    assert_eq!((pic.width, pic.height), (16, 16));
    assert_eq!(pic.depth, 24); // rgb24, as ffprobe reports
    assert_eq!(pic.colors, 0);
    assert_eq!(pic.data.len(), payload.len() - (4 + 4 + 9 + 4 + pic.description.len() + 20));
    assert_eq!(&pic.data[..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);

    // Stream fields vs the captured ffprobe record.
    let mut ctx = AVFormatContext::new("pic.flac");
    parse_picture(&mut ctx, payload, payload.len(), true).unwrap();
    assert_eq!(ctx.streams.len(), 1);
    let st = &ctx.streams[0];
    let fields = ffprobe_stream(probe_text, 1);
    assert_eq!(probe(&fields, "codec_name"), "png");
    assert_eq!(probe(&fields, "codec_type"), "video");
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PNG);
    assert_eq!(probe(&fields, "width"), st.codecpar.width.to_string());
    assert_eq!(probe(&fields, "height"), st.codecpar.height.to_string());
    assert_eq!(probe(&fields, "DISPOSITION:attached_pic"), "1");
    assert_eq!(st.disposition & disposition::ATTACHED_PIC, disposition::ATTACHED_PIC);
    assert_eq!(probe(&fields, "TAG:comment"), exp_comment);
    assert_eq!(st.metadata.iter().find(|(k, _)| k == "comment").unwrap().1, exp_comment);
    match exp_title {
        Some(t) => {
            assert_eq!(probe(&fields, "TAG:title"), t);
            assert_eq!(st.metadata.iter().find(|(k, _)| k == "title").unwrap().1, t);
        }
        None => {
            assert!(fields.iter().all(|(k, _)| *k != "TAG:title"));
            assert!(st.metadata.iter().all(|(k, _)| k != "title"));
        }
    }
    // ffprobe's pix_fmt is set by avformat_find_stream_info (decoder
    // probing), not by flac_picture.c; the parser leaves codecpar->format
    // untouched (zero-initialized AVCodecParameters -> 0).
    assert_eq!(probe(&fields, "pix_fmt"), "rgb24");
    assert_eq!(st.codecpar.format, 0);
    // The image travels as the attached-pic payload (extradata analogue).
    assert_eq!(st.codecpar.extradata, pic.data);
}

#[test]
fn picture_parser_fields_match_block_and_ffprobe() {
    check_picture_oracle(ORACLE_PIC, FFPROBE_PIC, 0, "Other", None);
    check_picture_oracle(
        ORACLE_PIC_FRONT,
        FFPROBE_PIC_FRONT,
        3,
        "Cover (front)",
        Some("Front cover"),
    );
}

#[test]
fn demuxer_exposes_attached_pic_stream() {
    let d = demux(ORACLE_PIC_FRONT);
    assert_eq!(d.ctx.streams.len(), 2);
    assert_eq!(d.ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_FLAC);
    let st = &d.ctx.streams[1];
    assert_eq!(st.disposition & disposition::ATTACHED_PIC, disposition::ATTACHED_PIC);
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PNG);
    assert_eq!((st.codecpar.width, st.codecpar.height), (16, 16));
    assert_eq!(st.metadata[0], ("comment".to_string(), "Cover (front)".to_string()));
    assert_eq!(st.metadata[1], ("title".to_string(), "Front cover".to_string()));
    // No picture packets are returned by read_packet (attached_pic).
    assert!(d.packets.iter().all(|p| p.stream_index == 0));
}

#[test]
fn picture_truncation_error_codes() {
    let blocks = metadata_blocks(ORACLE_PIC);
    let body = blocks.iter().find(|b| b.typ == FLAC_METADATA_TYPE_PICTURE).unwrap().body;
    let mut truncated = body.to_vec();
    truncated.truncate(body.len() - 10); // data length field still claims more
    assert_eq!(
        parse_picture_payload(
            &truncated,
            truncated.len(),
            PictureParseOptions {
                truncate_workaround: true,
                ..PictureParseOptions::default()
            }
        ),
        Ok(None)
    );
    assert_eq!(
        parse_picture_payload(
            &truncated,
            truncated.len(),
            PictureParseOptions {
                truncate_workaround: true,
                error_recognition: rustmpeg_formats_flac::picture::AV_EF_EXPLODE,
                ..PictureParseOptions::default()
            }
        ),
        Err(AVERROR_INVALIDDATA)
    );

    // Mime type length field beyond the block.
    let mut bad = body.to_vec();
    bad[4..8].copy_from_slice(&40u32.to_be_bytes());
    assert_eq!(
        parse_picture_payload(&bad, bad.len(), PictureParseOptions::default()),
        Ok(None)
    );
}

#[test]
fn demux_picture_truncation_respects_error_recognition() {
    // Shorten the PICTURE block by 10 bytes and fix its block size field:
    // the picture's internal data length now exceeds the block (soft error).
    let blocks = metadata_blocks(ORACLE_PIC);
    let mut off = 4usize;
    let mut pic = None;
    for b in &blocks {
        if b.typ == FLAC_METADATA_TYPE_PICTURE {
            pic = Some((off, b.body.len()));
            break;
        }
        off += 4 + b.body.len();
    }
    let (off, size) = pic.unwrap();
    let mut d = ORACLE_PIC.to_vec();
    d.drain(off + 4 + size - 10..off + 4 + size);
    let new_size = size - 10;
    d[off + 1..off + 4].copy_from_slice(&[(new_size >> 16) as u8, (new_size >> 8) as u8, new_size as u8]);

    // Default error_recognition (AV_EF_CRCCHECK): picture dropped, no error.
    let mut io = MemoryIo::from_slice(&d);
    let mut demux = FlacDemuxer::new();
    let mut ctx = AVFormatContext::new("t.flac");
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams.len(), 1);

    // AV_EF_EXPLODE: read_header fails with AVERROR_INVALIDDATA.
    let mut io = MemoryIo::from_slice(&d);
    let mut demux = FlacDemuxer::new();
    demux.error_recognition |= rustmpeg_formats_flac::picture::AV_EF_EXPLODE;
    let mut ctx = AVFormatContext::new("t.flac");
    assert_eq!(
        demux.read_header(&mut ctx, &mut io),
        Err(AVERROR_INVALIDDATA)
    );
}

#[test]
fn vendor_strings_match_reference_build() {
    assert_eq!(LIBAVFORMAT_IDENT, "Lavf63.16.100");
    let blocks = metadata_blocks(ORACLE_BITEXACT);
    let (vendor, entries) = vorbis_entries(
        blocks
            .iter()
            .find(|b| b.typ == FLAC_METADATA_TYPE_VORBIS_COMMENT)
            .unwrap()
            .body,
    );
    assert_eq!(vendor, b"ffmpeg");
    assert!(entries.is_empty());

    let blocks = metadata_blocks(ORACLE_TAGS);
    let (vendor, entries) = vorbis_entries(
        blocks
            .iter()
            .find(|b| b.typ == FLAC_METADATA_TYPE_VORBIS_COMMENT)
            .unwrap()
            .body,
    );
    assert_eq!(vendor, LIBAVFORMAT_IDENT.as_bytes());
    assert!(entries.contains(&("encoder".to_string(), LIBAVFORMAT_IDENT.to_string())));
    // Generic keys were converted to their VorbisComment spelling.
    assert!(entries.iter().any(|(k, _)| k == "ALBUMARTIST"));
    assert!(entries.iter().any(|(k, _)| k == "TRACKNUMBER"));
    assert!(entries.iter().any(|(k, _)| k == "DESCRIPTION"));
}

/// `ff_vorbiscomment_metadata_conv` in reverse: native -> generic key.
fn generic_key(k: &str) -> &str {
    match k {
        "ALBUMARTIST" => "album_artist",
        "TRACKNUMBER" => "track",
        "DISCNUMBER" => "disc",
        "DISCSUBTITLE" => "disc_subtitle",
        "DESCRIPTION" => "comment",
        _ => k,
    }
}

#[test]
fn metadata_generic_keys_convert_like_oracle() {
    let blocks = metadata_blocks(ORACLE_TAGS);
    let (vendor, entries) = vorbis_entries(
        blocks
            .iter()
            .find(|b| b.typ == FLAC_METADATA_TYPE_VORBIS_COMMENT)
            .unwrap()
            .body,
    );
    // Feed the generic spellings of the oracle's native tags in the oracle
    // order; the muxer must rebuild exactly the oracle comment block.
    let generic: Vec<(String, String)> = entries
        .iter()
        .map(|(k, v)| (generic_key(k).to_string(), v.clone()))
        .collect();
    let d = demux(ORACLE_TAGS);
    let mut ctx = mux_ctx_from(&d);
    let mut mux = FlacMuxer::new();
    mux.metadata = generic;
    mux.metadata_header_padding = 8192;
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    let out_blocks = metadata_blocks(io.as_bytes());
    let (v2, e2) = vorbis_entries(
        out_blocks
            .iter()
            .find(|b| b.typ == FLAC_METADATA_TYPE_VORBIS_COMMENT)
            .unwrap()
            .body,
    );
    assert_eq!(v2, vendor);
    assert_eq!(e2, entries);
}
