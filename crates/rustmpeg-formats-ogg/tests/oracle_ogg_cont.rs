//! Continuous oracle tests for the Ogg container.
//!
//! Two independent layers:
//!
//! 1. `ogg_pages_walk` is a literal port of `libavformat/tests/ogg_pages.c`
//!    (the only PENDING `libavformat/ogg*` entry in `.rustmpeg/PROGRESS.json`):
//!    it walks a file page by page, validates the capture pattern, the segment
//!    table, the page size and the CRC-32 (poly 0x04C11DB7, CRC field zeroed),
//!    and prints/records serial, sequence, granule, flags, segment count and
//!    body size. The C tool's three failure modes are reproduced exactly:
//!    `Invalid page at %ld` (bad capture or short segment table),
//!    `Truncated page at %ld` (short body or trailing partial header) and
//!    `Checksum mismatch in page at %ld`.
//!
//! 2. A six-codec matrix (Vorbis, Opus, FLAC, Theora, VP8, Speex) generated
//!    once with the system Gyan FFmpeg 9.1:
//!
//!    ```text
//!    ffmpeg -f lavfi -i sine=... -c:a libvorbis  -f ogg cont_vorbis.ogg
//!    ffmpeg -f lavfi -i sine=... -c:a libopus    -f ogg cont_opus.ogg
//!    ffmpeg -f lavfi -i sine=... -c:a flac       -f ogg cont_flac.ogg
//!    ffmpeg -f lavfi -i testsrc2=... -c:v libtheora -f ogg cont_theora.ogg
//!    ffmpeg -f lavfi -i testsrc2=... -c:v libvpx     -f ogg cont_vp8.ogg
//!    ffmpeg -f lavfi -i sine=... -c:a libspeex   -f ogg cont_speex.ogg
//!    ```
//!
//!    `tests/fixtures/ogg_cont_oracle.txt` records the ffprobe 9.1
//!    stream/packet values (including extradata bytes) and the MD5 of the
//!    reference remux, and `tests/fixtures/remux_cont_*.ogg.hex` embeds the
//!    full reference remux bytes:
//!
//!    ```text
//!    ffmpeg -i cont_<codec>.ogg -c copy -fflags +bitexact -f ogg out.ogg
//!    ```
//!
//!    The test compares every stream field and packet (pts/dts/size/duration/
//!    key/pos) against ffprobe, then rebuilds the remux and requires it to be
//!    byte-identical for all six mappings (the muxer supports them all).
//!
//! `-fflags +bitexact` fixes the vendor string (`ffmpeg`) and the serial
//! numbering (CRC-32 of the header packets). The reference CLI shifts
//! timestamps by `-ic->start_time` (no `-copyts`), which
//! [`cli_ts_offset`]/[`cli_ts_shift`] model exactly, as in
//! `oracle_ogg_speex.rs`.

use std::path::PathBuf;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{
    flags, AVFormatContext, AVStream, InputFormat, OutputFormat, AV_TIME_BASE_Q,
};
use rustmpeg_formats_ogg::{OggDemuxer, OggMuxer};
use rustmpeg_util::{
    av_crc_with, av_rescale_q, pkt_flag, AvCrcId, AVPacket, AVERROR_EOF, AV_NOPTS_VALUE,
};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let digits: Vec<u8> = s.bytes().filter(|b| b.is_ascii_hexdigit()).collect();
    assert!(digits.len() % 2 == 0, "odd hex digit count");
    digits
        .chunks(2)
        .map(|pair| {
            let hi = (pair[0] as char).to_digit(16).expect("hex digit");
            let lo = (pair[1] as char).to_digit(16).expect("hex digit");
            (hi * 16 + lo) as u8
        })
        .collect()
}

fn hex_fixture(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(name);
    let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    hex_bytes(&text)
}

fn md5_hex(data: &[u8]) -> String {
    rustmpeg_util::av_md5_digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

// ---------------------------------------------------------------------------
// libavformat/tests/ogg_pages.c
// ---------------------------------------------------------------------------

const OGG_PAGE_HEADER_SIZE: usize = 27;
const OGG_PAGE_MAX_SIZE: usize = OGG_PAGE_HEADER_SIZE + 255 + 255 * 255;

/// One line of the C tool's output.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PageInfo {
    pos: i64,
    serial: u32,
    sequence: u32,
    granule: i64,
    /// `flags` as the C `%c%c%c` columns: continued, beginning-of-stream, EOS.
    flags: String,
    segments: usize,
    body_size: usize,
}

impl PageInfo {
    fn page_size(&self) -> usize {
        OGG_PAGE_HEADER_SIZE + self.segments + self.body_size
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PageError {
    /// `Invalid page at %ld`
    Invalid { pos: i64 },
    /// `Truncated page at %ld`
    Truncated { pos: i64 },
    /// `Checksum mismatch in page at %ld`
    ChecksumMismatch { pos: i64 },
}

fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn le_u64(b: &[u8]) -> u64 {
    let mut v = [0u8; 8];
    v.copy_from_slice(&b[..8]);
    u64::from_le_bytes(v)
}

/// Literal port of `main()` from `libavformat/tests/ogg_pages.c`: returns the
/// page records printed before the failure, and the failure (if any).
fn ogg_pages_walk(data: &[u8]) -> (Vec<PageInfo>, Option<PageError>) {
    let mut pages = Vec::new();
    let mut pos: i64 = 0;
    let mut off = 0usize;

    // while ((nb_read = fread(page, 1, OGG_PAGE_HEADER_SIZE, file)) == OGG_PAGE_HEADER_SIZE)
    loop {
        let nb_read = (data.len() - off).min(OGG_PAGE_HEADER_SIZE);
        if nb_read != OGG_PAGE_HEADER_SIZE {
            // ret = nb_read || ferror(file);
            return (
                pages,
                (nb_read != 0).then_some(PageError::Truncated { pos }),
            );
        }
        let page = &data[off..off + OGG_PAGE_HEADER_SIZE];
        let nb_segments = page[26] as usize;
        let mut body_size = 0usize;

        // if (memcmp(page, "OggS", 4) || fread(page + 27, 1, nb_segments, file) != nb_segments)
        let seg_avail = (data.len() - off - OGG_PAGE_HEADER_SIZE).min(nb_segments);
        if &page[..4] != b"OggS" || seg_avail != nb_segments {
            return (pages, Some(PageError::Invalid { pos }));
        }
        let segments = &data[off + OGG_PAGE_HEADER_SIZE..off + OGG_PAGE_HEADER_SIZE + nb_segments];
        for &s in segments {
            body_size += s as usize;
        }

        // page_size = 27 + nb_segments + body_size;
        let page_size = OGG_PAGE_HEADER_SIZE + nb_segments + body_size;
        debug_assert!(page_size <= OGG_PAGE_MAX_SIZE);
        // if (fread(page + page_size - body_size, 1, body_size, file) != body_size)
        let body_avail = (data.len() - off - OGG_PAGE_HEADER_SIZE - nb_segments).min(body_size);
        if body_avail != body_size {
            return (pages, Some(PageError::Truncated { pos }));
        }

        // crc = AV_RB32(page + 22); AV_WB32(page + 22, 0);
        // if (av_crc(crc_table, 0, page, page_size) != crc)
        let mut full = data[off..off + page_size].to_vec();
        let crc = u32::from_be_bytes([full[22], full[23], full[24], full[25]]);
        full[22..26].fill(0);
        if av_crc_with(AvCrcId::Crc32Ieee, 0, &full) != crc {
            return (pages, Some(PageError::ChecksumMismatch { pos }));
        }

        // printf("pos=%ld serial=%u sequence=%u granule=%"PRId64" flags=%c%c%c
        //        segments=%d size=%d\n", ...)
        let mut f = String::with_capacity(3);
        f.push(if page[5] & 1 != 0 { 'c' } else { '-' });
        f.push(if page[5] & 2 != 0 { 'b' } else { '-' });
        f.push(if page[5] & 4 != 0 { 'e' } else { '-' });
        pages.push(PageInfo {
            pos,
            serial: le_u32(&page[14..18]),
            sequence: le_u32(&page[18..22]),
            granule: le_u64(&page[6..14]) as i64,
            flags: f,
            segments: nb_segments,
            body_size,
        });

        pos += page_size as i64;
        off += page_size;
    }
}

fn fixture_file(name: &str) -> Vec<u8> {
    if name.ends_with(".hex") {
        hex_fixture(name)
    } else {
        let p = fixture_dir().join(name);
        std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
    }
}

fn ogg_fixtures() -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let mut names: Vec<String> = std::fs::read_dir(fixture_dir())
        .expect("fixture dir")
        .filter_map(|e| {
            let p = e.expect("dir entry").path();
            let name = p.file_name()?.to_str()?.to_string();
            (name.ends_with(".ogg") || name.ends_with(".hex")).then_some(name)
        })
        .collect();
    names.sort();
    assert!(names.len() >= 30, "expected the whole Ogg fixture set");
    for name in names {
        out.push((name.clone(), fixture_file(&name)));
    }
    out
}

#[test]
fn ogg_pages_walk_validates_every_fixture() {
    let fixtures = ogg_fixtures();
    let mut total_pages = 0usize;
    for (name, data) in &fixtures {
        let (pages, err) = ogg_pages_walk(data);
        assert_eq!(err, None, "{name}: page walk failed");
        assert!(!pages.is_empty(), "{name}: no pages");
        assert_eq!(pages[0].pos, 0, "{name}: first page position");
        // Every page is contiguous and the last one ends exactly at EOF.
        let mut pos = 0i64;
        for p in &pages {
            assert_eq!(p.pos, pos, "{name}: page position");
            pos += p.page_size() as i64;
        }
        assert_eq!(pos as usize, data.len(), "{name}: pages cover the file");
        // The parsed fields are self-consistent: every BOS page starts a link
        // at sequence 0 and sequence numbers are consecutive inside a link
        // (chained files restart at 0, even with the same serial).
        let mut expected = std::collections::HashMap::<u32, u32>::new();
        for p in &pages {
            if p.flags.as_bytes()[1] == b'b' {
                assert_eq!(p.sequence, 0, "{name}: serial {} BOS sequence", p.serial);
                expected.insert(p.serial, 1);
            } else {
                let e = expected.entry(p.serial).or_insert(0);
                assert_eq!(
                    p.sequence, *e,
                    "{name}: serial {} page sequence",
                    p.serial
                );
                *e += 1;
            }
        }
        assert!(
            pages.iter().any(|p| p.flags.ends_with('e')),
            "{name}: has an EOS page"
        );
        // All pages of a plain Ogg file belong to the streams the demuxer
        // exposes (chained fixtures keep the serial of each chain link in
        // the file but only the last link's streams survive replacement, so
        // only require that each demuxed stream's serial appears).
        let mut demux = OggDemuxer::new();
        let mut ctx = AVFormatContext::new(name.as_str());
        let mut io = MemoryIo::from_slice(data);
        if demux.read_header(&mut ctx, &mut io).is_ok() {
            for st in &demux.streams {
                assert!(
                    pages.iter().any(|p| p.serial == st.serial),
                    "{name}: page serial {} missing",
                    st.serial
                );
            }
        }
        total_pages += pages.len();
    }
    assert!(total_pages > 100, "expected a meaningful page corpus");
}

#[test]
fn ogg_pages_walk_reports_the_c_tool_errors() {
    let data = fixture_file("vorbis.ogg");
    let (pages, err) = ogg_pages_walk(&data);
    assert_eq!(err, None);
    assert!(pages.len() > 2);

    // Checksum mismatch: flip one byte of the last page's body.
    let mut corrupt = data.clone();
    let last = pages.last().unwrap();
    let idx = last.pos as usize + last.page_size() - 1;
    corrupt[idx] ^= 0xA5;
    let (seen, err) = ogg_pages_walk(&corrupt);
    assert_eq!(seen.len(), pages.len() - 1, "pages before the corrupt one");
    assert_eq!(err, Some(PageError::ChecksumMismatch { pos: last.pos }));

    // Truncated body: drop the final byte of the last page.
    let (seen, err) = ogg_pages_walk(&data[..data.len() - 1]);
    assert_eq!(seen.len(), pages.len() - 1);
    assert_eq!(err, Some(PageError::Truncated { pos: last.pos }));

    // Truncated header: keep 10 bytes of the last page.
    let (seen, err) = ogg_pages_walk(&data[..last.pos as usize + 10]);
    assert_eq!(seen.len(), pages.len() - 1);
    assert_eq!(err, Some(PageError::Truncated { pos: last.pos }));

    // Invalid capture pattern on the first page.
    let mut bad = data.clone();
    bad[..4].copy_from_slice(b"XggS");
    assert_eq!(
        ogg_pages_walk(&bad),
        (Vec::new(), Some(PageError::Invalid { pos: 0 }))
    );
}

// ---------------------------------------------------------------------------
// Six-codec continuous matrix
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
struct StreamRec {
    index: i32,
    codec: String,
    codec_type: String,
    sample_rate: i32,
    channels: i32,
    width: i32,
    height: i32,
    sar: String,
    time_base: String,
    start_pts: Option<i64>,
    duration_ts: Option<i64>,
    extra_size: usize,
    extra: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    size: usize,
    duration: Option<i64>,
    pos: Option<i64>,
    key: bool,
}

#[derive(Debug, Clone, Default)]
struct OracleFile {
    hex_name: String,
    remux_hex: String,
    streams: Vec<StreamRec>,
    packets: Vec<PktRec>,
    remux_md5: String,
    remux_size: usize,
}

fn opt_i64(s: &str) -> Option<i64> {
    if s == "N" || s.is_empty() {
        None
    } else {
        Some(s.parse().expect("timestamp"))
    }
}

fn fields(line: &str) -> Vec<(&str, &str)> {
    line.split('|')
        .skip(1)
        .filter_map(|f| f.split_once('='))
        .collect()
}

fn field<'a>(fields: &[(&'a str, &'a str)], key: &str) -> Option<&'a str> {
    fields.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

fn field_or<'a>(fields: &[(&'a str, &'a str)], key: &str, default: &'a str) -> &'a str {
    field(fields, key).unwrap_or(default)
}

fn load_oracle() -> Vec<OracleFile> {
    let text = std::fs::read_to_string(fixture_dir().join("ogg_cont_oracle.txt"))
        .expect("oracle text");
    let mut out: Vec<OracleFile> = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') || line == "END" {
            continue;
        }
        let kind = line.split('|').next().unwrap();
        if kind == "FILE" {
            let mut it = line.split('|');
            let _ = it.next();
            let hex_name = it.next().expect("hex name").to_string();
            let remux_hex = it
                .next()
                .and_then(|f| f.split_once('='))
                .map(|(_, v)| v.to_string())
                .unwrap_or_default();
            out.push(OracleFile {
                hex_name,
                remux_hex,
                ..Default::default()
            });
            continue;
        }
        let cur = out.last_mut().expect("FILE first");
        let f = fields(line);
        match kind {
            "STREAM" => cur.streams.push(StreamRec {
                index: field_or(&f, "index", "0").parse().unwrap(),
                codec: field_or(&f, "codec_name", "none").to_string(),
                codec_type: field_or(&f, "codec_type", "unknown").to_string(),
                sample_rate: field_or(&f, "sample_rate", "0").parse().unwrap(),
                channels: field_or(&f, "channels", "0").parse().unwrap(),
                width: field_or(&f, "width", "0").parse().unwrap(),
                height: field_or(&f, "height", "0").parse().unwrap(),
                sar: field_or(&f, "sample_aspect_ratio", "0:1").to_string(),
                time_base: field_or(&f, "time_base", "0/1").to_string(),
                start_pts: opt_i64(field_or(&f, "start_pts", "N")),
                duration_ts: opt_i64(field_or(&f, "duration_ts", "N")),
                extra_size: field_or(&f, "extradata_size", "0").parse().unwrap(),
                extra: Vec::new(),
            }),
            "EXTRA" => {
                let last = cur.streams.last_mut().expect("STREAM before EXTRA");
                last.extra = hex_bytes(line.split_once('|').map(|(_, v)| v).unwrap_or(""));
            }
            "PACKET" => cur.packets.push(PktRec {
                stream: field_or(&f, "stream_index", "0").parse().unwrap(),
                pts: opt_i64(field_or(&f, "pts", "N")),
                dts: opt_i64(field_or(&f, "dts", "N")),
                size: field_or(&f, "size", "0").parse().unwrap(),
                duration: opt_i64(field_or(&f, "duration", "N")),
                pos: opt_i64(field_or(&f, "pos", "N")),
                key: field_or(&f, "flags", "").starts_with('K'),
            }),
            "REMUX" => {
                cur.remux_md5 = field_or(&f, "md5", "").to_string();
                cur.remux_size = field_or(&f, "size", "0").parse().unwrap();
            }
            other => panic!("unknown oracle record {other}"),
        }
    }
    out
}

struct Demuxed {
    ctx: AVFormatContext,
    packets: Vec<AVPacket>,
}

fn demux_all(name: &str, data: &[u8]) -> Demuxed {
    let mut io = MemoryIo::from_slice(data);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new(name);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{name}: read_header failed with {e}"));
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "{name}: expected clean EOF, got {e}");
                break;
            }
        }
    }
    Demuxed { ctx, packets }
}

fn codec_name(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_VORBIS => "vorbis",
        AV_CODEC_ID_OPUS => "opus",
        AV_CODEC_ID_FLAC => "flac",
        AV_CODEC_ID_THEORA => "theora",
        AV_CODEC_ID_VP8 => "vp8",
        AV_CODEC_ID_SPEEX => "speex",
        _ => "none",
    }
}

fn media_type_name(t: i32) -> &'static str {
    match t {
        AVMEDIA_TYPE_AUDIO => "audio",
        AVMEDIA_TYPE_VIDEO => "video",
        _ => "unknown",
    }
}

#[test]
fn demux_matrix_matches_ffprobe_9_1() {
    let oracle = load_oracle();
    assert_eq!(oracle.len(), 6, "six mappings");
    let mut codecs = Vec::new();
    for o in &oracle {
        let data = hex_fixture(&o.hex_name);
        assert_eq!(OggDemuxer::probe_bytes(&data), 100, "{}: probe", o.hex_name);
        let Demuxed { ctx, packets } = demux_all(&o.hex_name, &data);
        assert_eq!(ctx.format_name, "ogg", "{}: format name", o.hex_name);
        assert_eq!(ctx.format_long_name, "Ogg", "{}: long name", o.hex_name);
        assert_eq!(ctx.streams.len(), o.streams.len(), "{}: streams", o.hex_name);
        codecs.push(o.streams[0].codec.clone());

        for exp in &o.streams {
            let st = &ctx.streams[exp.index as usize];
            let s = format!("{}: stream {}", o.hex_name, exp.index);
            assert_eq!(st.index, exp.index, "{s}: index");
            assert_eq!(codec_name(st.codecpar.codec_id), exp.codec, "{s}: codec");
            assert_eq!(
                media_type_name(st.codecpar.codec_type),
                exp.codec_type,
                "{s}: codec type"
            );
            assert_eq!(st.codecpar.sample_rate, exp.sample_rate, "{s}: sample rate");
            assert_eq!(
                st.codecpar.ch_layout.nb_channels, exp.channels,
                "{s}: channels"
            );
            assert_eq!(st.codecpar.width, exp.width, "{s}: width");
            assert_eq!(st.codecpar.height, exp.height, "{s}: height");
            let (sn, sd) = exp.sar.split_once(':').expect("sar");
            assert_eq!(
                (st.sample_aspect_ratio.num, st.sample_aspect_ratio.den),
                (sn.parse().unwrap(), sd.parse().unwrap()),
                "{s}: sar"
            );
            assert_eq!(
                format!("{}/{}", st.time_base.num, st.time_base.den),
                exp.time_base,
                "{s}: time base"
            );
            // avformat_find_stream_info fills start_time from the first packet
            // when the demuxer leaves it unset (FLAC).
            let start = if st.start_time == AV_NOPTS_VALUE {
                packets
                    .iter()
                    .find(|p| p.stream_index == exp.index)
                    .map_or(AV_NOPTS_VALUE, |p| p.pts)
            } else {
                st.start_time
            };
            assert_eq!(start, exp.start_pts.unwrap_or(AV_NOPTS_VALUE), "{s}: start pts");
            assert_eq!(
                st.duration,
                exp.duration_ts.unwrap_or(AV_NOPTS_VALUE),
                "{s}: duration"
            );
            assert_eq!(
                st.codecpar.extradata.len(),
                exp.extra_size,
                "{s}: extradata size"
            );
            assert_eq!(st.codecpar.extradata, exp.extra, "{s}: extradata bytes");
        }

        // compute_pkt_fields marks intra-only (audio) codecs as key frames.
        let ours: Vec<PktRec> = packets
            .iter()
            .map(|p| {
                let audio = ctx.streams[p.stream_index as usize].codecpar.codec_type
                    == AVMEDIA_TYPE_AUDIO;
                PktRec {
                    stream: p.stream_index,
                    pts: (p.pts != AV_NOPTS_VALUE).then_some(p.pts),
                    dts: (p.dts != AV_NOPTS_VALUE).then_some(p.dts),
                    size: p.size(),
                    duration: (p.duration != 0).then_some(p.duration),
                    pos: (p.pos >= 0).then_some(p.pos),
                    key: p.flags & pkt_flag::KEY != 0 || audio,
                }
            })
            .collect();
        assert_eq!(ours.len(), o.packets.len(), "{}: packet count", o.hex_name);
        for (i, (a, b)) in ours.iter().zip(o.packets.iter()).enumerate() {
            assert_eq!(a, b, "{}: packet {i}", o.hex_name);
        }
        assert!(!packets.is_empty(), "{}: no packets", o.hex_name);
    }
    codecs.sort();
    assert_eq!(codecs, ["flac", "opus", "speex", "theora", "vorbis", "vp8"]);
}

/// `fftools/ffmpeg_demux.c`: `ts_offset = -ic->start_time` in AV_TIME_BASE
/// units (the minimum stream start), added back by `fftools/ffmpeg_mux.c`
/// rescaled to each packet's time base.
fn cli_ts_offset(ctx: &AVFormatContext) -> i64 {
    let mut start = AV_NOPTS_VALUE;
    for st in &ctx.streams {
        if st.start_time == AV_NOPTS_VALUE {
            continue;
        }
        let t = av_rescale_q(st.start_time, st.time_base, AV_TIME_BASE_Q);
        if start == AV_NOPTS_VALUE || t < start {
            start = t;
        }
    }
    if start == AV_NOPTS_VALUE { 0 } else { -start }
}

fn cli_ts_shift(offset: i64, time_base: rustmpeg_util::AVRational) -> i64 {
    av_rescale_q(offset, AV_TIME_BASE_Q, time_base)
}

fn mux_ctx_from(demuxed: &Demuxed) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("mux.ogg");
    for st in &demuxed.ctx.streams {
        let mut n = AVStream::new(st.index);
        n.id = st.id;
        n.codecpar = st.codecpar.clone();
        n.time_base = st.time_base;
        n.sample_aspect_ratio = st.sample_aspect_ratio;
        n.r_frame_rate = st.r_frame_rate;
        n.metadata.clone_from(&st.metadata);
        ctx.streams.push(n);
    }
    ctx
}

fn remux(demuxed: &Demuxed) -> Vec<u8> {
    let mut ctx = mux_ctx_from(demuxed);
    ctx.flags |= flags::BITEXACT;
    let offset = cli_ts_offset(&demuxed.ctx);
    let mut muxer = OggMuxer::new();
    let mut out = MemoryIo::new_writable();
    muxer.write_header(&mut ctx, &mut out).unwrap();
    for p in &demuxed.packets {
        let mut p = p.clone();
        let shift = cli_ts_shift(offset, p.time_base);
        if p.pts != AV_NOPTS_VALUE {
            p.pts += shift;
        }
        if p.dts != AV_NOPTS_VALUE {
            p.dts += shift;
        }
        muxer.write_packet(&mut ctx, &mut out, &p).unwrap();
    }
    muxer.write_trailer(&mut ctx, &mut out).unwrap();
    out.into_bytes()
}

#[test]
fn remux_matrix_is_byte_identical_to_ffmpeg_9_1() {
    let oracle = load_oracle();
    for o in &oracle {
        let data = hex_fixture(&o.hex_name);
        let demuxed = demux_all(&o.hex_name, &data);
        let bytes = remux(&demuxed);
        assert_eq!(bytes.len(), o.remux_size, "{}: remux size", o.hex_name);
        assert_eq!(md5_hex(&bytes), o.remux_md5, "{}: remux md5", o.hex_name);
        let expected = hex_fixture(&o.remux_hex);
        assert_eq!(bytes, expected, "{}: remuxed bytes", o.hex_name);
        // The reference output is a valid Ogg stream for the page walker too.
        let (pages, err) = ogg_pages_walk(&bytes);
        assert_eq!(err, None, "{}: remux page walk", o.hex_name);
        assert!(!pages.is_empty());
    }
}
