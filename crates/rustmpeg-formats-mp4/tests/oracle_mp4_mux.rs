//! Oracle tests for the MP4/M4A/MOV muxer against FFmpeg 9.1.
//!
//! Fixtures live in `tests/mux/`: the source media (produced by the system
//! ffmpeg 9.1) and the reference muxes produced with
//! `ffmpeg -i <input> -c copy -fflags +bitexact -f <format> <ref>` (plus
//! `-movflags +faststart` / `+empty_moov` variants).
//!
//! The muxer input is reconstructed from `MovDemuxer` output plus the
//! fftools/mov.c pre-processing that happens before packets reach the muxer:
//! edit lists are applied (timestamp shift + `AV_PKT_DATA_SKIP_SAMPLES`
//! side data) and packets are interleaved by DTS. That keeps the comparison
//! strictly about `movenc.c` output.
//!
//! Every case must produce output byte-identical to the reference; the
//! header/packet fields of our output are additionally compared with the
//! reference through the demuxer, and structural boxes (ftyp brands,
//! edts/elst, stss, avcC/esds, faststart layout, moof/mfra, ilst metadata)
//! are asserted explicitly.

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_formats_mp4::mux::{mov_flags, MovMode, MovMuxOptions};
use rustmpeg_formats_mp4::{finish_buffer, MovDemuxer, MovMuxer};
use rustmpeg_util::{AVERROR_EOF, AV_NOPTS_VALUE};

// ---------------------------------------------------------------------------
// fixture access
// ---------------------------------------------------------------------------

fn fixture(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mux")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// edit-list emulation (mov.c `mov_fix_index` + fftools behaviour)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
struct TrackEdit {
    media_time: i64,
    duration_movie: i64,
    empty_delay_movie: i64,
}

#[derive(Debug, Clone, Default)]
struct EditList {
    movie_timescale: u32,
    tracks: Vec<Option<TrackEdit>>,
}

fn be32(d: &[u8], p: usize) -> u32 {
    u32::from_be_bytes(d[p..p + 4].try_into().unwrap())
}

fn walk_boxes(d: &[u8], start: usize, end: usize, out: &mut Vec<([u8; 4], usize, usize)>) {
    let mut p = start;
    while p + 8 <= end {
        let mut sz = be32(d, p) as usize;
        let typ: [u8; 4] = d[p + 4..p + 8].try_into().unwrap();
        if sz == 1 {
            if p + 16 > end {
                break;
            }
            sz = u64::from_be_bytes(d[p + 8..p + 16].try_into().unwrap()) as usize;
        } else if sz == 0 {
            sz = end - p;
        }
        if sz < 8 || p + sz > end {
            break;
        }
        out.push((typ, p, sz));
        p += sz;
    }
}

fn parse_edit_list(d: &[u8]) -> EditList {
    let mut res = EditList::default();
    let mut top = Vec::new();
    walk_boxes(d, 0, d.len(), &mut top);
    let moov = match top.iter().find(|(t, _, _)| t == b"moov") {
        Some(b) => *b,
        None => return res,
    };
    let mut children = Vec::new();
    walk_boxes(d, moov.1 + 8, moov.1 + moov.2, &mut children);
    for (typ, p, sz) in &children {
        if typ == b"mvhd" {
            let ver = d[*p + 8];
            let off = *p + 8 + if ver == 1 { 20 } else { 12 };
            res.movie_timescale = be32(d, off);
        }
        if typ != b"trak" {
            continue;
        }
        let mut trak_boxes = Vec::new();
        walk_boxes(d, *p + 8, *p + sz, &mut trak_boxes);
        let mut edit: Option<TrackEdit> = None;
        for (t2, p2, sz2) in &trak_boxes {
            if t2 != b"edts" {
                continue;
            }
            let mut edts_boxes = Vec::new();
            walk_boxes(d, *p2 + 8, *p2 + sz2, &mut edts_boxes);
            for (t3, p3, _) in &edts_boxes {
                if t3 != b"elst" {
                    continue;
                }
                let body = *p3 + 8;
                let ver = d[body];
                let n = be32(d, body + 4);
                let mut q = body + 8;
                let mut e = TrackEdit::default();
                for _ in 0..n {
                    let (dur, mt) = if ver == 1 {
                        let v = (
                            u64::from_be_bytes(d[q..q + 8].try_into().unwrap()) as i64,
                            u64::from_be_bytes(d[q + 8..q + 16].try_into().unwrap()) as i64,
                        );
                        q += 16;
                        v
                    } else {
                        let v = (be32(d, q) as i64, be32(d, q + 4) as i64);
                        q += 8;
                        v
                    };
                    q += 4;
                    if mt == -1 {
                        e.empty_delay_movie += dur;
                    } else if e.media_time == 0 && e.duration_movie == 0 {
                        e.media_time = mt;
                        e.duration_movie = dur;
                    }
                }
                edit = Some(e);
            }
        }
        res.tracks.push(edit);
    }
    res
}

/// Apply the edit list to one stream's packets (mov.c side-data emulation).
fn apply_edit_list(edits: &EditList, stream_index: usize, track_timescale: i64, pkts: &mut [rustmpeg_util::AVPacket]) {
    let edit = match edits.tracks.get(stream_index).and_then(|e| e.as_ref()) {
        Some(e) => e,
        None => return,
    };
    if edits.movie_timescale == 0 || track_timescale <= 0 {
        return;
    }
    let scale = |v: i64| v * track_timescale / edits.movie_timescale as i64;
    let shift = edit.media_time + scale(edit.empty_delay_movie);
    let duration = scale(edit.duration_movie);
    for p in pkts.iter_mut() {
        p.dts -= shift;
        if p.pts != AV_NOPTS_VALUE {
            p.pts -= shift;
        }
    }
    let media_start = edit.media_time;
    let mut skip = 0i64;
    for p in pkts.iter() {
        let start = p.dts + shift;
        if start + p.duration > media_start && start <= media_start {
            skip = media_start - start;
            break;
        }
        if start > media_start {
            break;
        }
    }
    if skip > 0 {
        if let Some(p) = pkts.first_mut() {
            p.side_data.push((11, skip_side_data(skip, 0)));
        }
    }
    if let Some(last) = pkts.last() {
        let raw_end = last.dts + shift + last.duration;
        let discard = (raw_end - (media_start + duration)).max(0);
        if discard > 0 {
            let n = pkts.len();
            pkts[n - 1].side_data.push((11, skip_side_data(0, discard)));
        }
    }
}

fn skip_side_data(skip: i64, discard: i64) -> Vec<u8> {
    let mut v = Vec::with_capacity(10);
    v.extend_from_slice(&(skip as u32).to_le_bytes());
    v.extend_from_slice(&(discard as u32).to_le_bytes());
    v.push(0);
    v.push(0);
    v
}

// ---------------------------------------------------------------------------
// muxing pipeline
// ---------------------------------------------------------------------------

fn demux_all(data: &[u8]) -> (AVFormatContext, Vec<rustmpeg_util::AVPacket>) {
    let mut demux = MovDemuxer::new();
    let mut ctx = AVFormatContext::new("input");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut pkts = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    (ctx, pkts)
}

struct Case {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    mode: MovMode,
    flags: u32,
    metadata: &'static [(&'static str, &'static str)],
    /// Fragmented references cannot be fed back through the demuxer for the
    /// field-by-field comparison.
    fragmented: bool,
}

fn cases() -> Vec<Case> {
    vec![
        Case { name: "mpeg4 video", input: "v.mp4", reference: "ref_v.mp4", mode: MovMode::Mp4, flags: 0, metadata: &[], fragmented: false },
        Case { name: "h264 video", input: "h.mp4", reference: "ref_h.mp4", mode: MovMode::Mp4, flags: 0, metadata: &[], fragmented: false },
        Case { name: "h264 b-frames", input: "hb.mp4", reference: "ref_hb.mp4", mode: MovMode::Mp4, flags: 0, metadata: &[], fragmented: false },
        Case { name: "aac m4a", input: "a.m4a", reference: "ref_a.m4a", mode: MovMode::Mp4, flags: 0, metadata: &[], fragmented: false },
        Case { name: "a/v mp4", input: "av.mp4", reference: "ref_av.mp4", mode: MovMode::Mp4, flags: 0, metadata: &[], fragmented: false },
        Case { name: "aac 5.1", input: "ch51.m4a", reference: "ref_ch51.m4a", mode: MovMode::Mp4, flags: 0, metadata: &[], fragmented: false },
        Case { name: "ipod audio", input: "a.m4a", reference: "ref_ipod_a.m4a", mode: MovMode::Ipod, flags: 0, metadata: &[], fragmented: false },
        Case { name: "mov audio", input: "a.m4a", reference: "ref_mov_a.mov", mode: MovMode::Mov, flags: 0, metadata: &[], fragmented: false },
        Case { name: "mov video", input: "v.mp4", reference: "ref_mov_v.mov", mode: MovMode::Mov, flags: 0, metadata: &[], fragmented: false },
        Case { name: "pcm ipcm", input: "pcm.mp4", reference: "ref_pcm.mp4", mode: MovMode::Mp4, flags: 0, metadata: &[], fragmented: false },
        Case { name: "opus", input: "opus.mp4", reference: "ref_opus.mp4", mode: MovMode::Mp4, flags: 0, metadata: &[], fragmented: false },
        Case { name: "flac", input: "flac.mp4", reference: "ref_flac.mp4", mode: MovMode::Mp4, flags: 0, metadata: &[], fragmented: false },
        Case { name: "metadata tags", input: "meta_v.mp4", reference: "ref_meta_v.mp4", mode: MovMode::Mp4, flags: 0, metadata: &[("title", "T"), ("artist", "A")], fragmented: false },
        Case { name: "faststart", input: "v.mp4", reference: "ref_fs.mp4", mode: MovMode::Mp4, flags: mov_flags::FASTSTART, metadata: &[], fragmented: false },
        Case { name: "fragmented video", input: "v.mp4", reference: "ref_frag.mp4", mode: MovMode::Mp4, flags: mov_flags::FRAGMENT | mov_flags::EMPTY_MOOV, metadata: &[], fragmented: true },
        Case { name: "fragmented audio", input: "a.m4a", reference: "ref_frag_a.mp4", mode: MovMode::Mp4, flags: mov_flags::FRAGMENT | mov_flags::EMPTY_MOOV, metadata: &[], fragmented: true },
    ]
}

fn mux_case(c: &Case) -> Vec<u8> {
    let input = fixture(c.input);
    let (ctx, mut pkts) = demux_all(&input);

    // mov.c edit-list application
    let edits = parse_edit_list(&input);
    for si in 0..ctx.streams.len() {
        let idxs: Vec<usize> = pkts
            .iter()
            .enumerate()
            .filter(|(_, p)| p.stream_index as usize == si)
            .map(|(i, _)| i)
            .collect();
        let mut sub: Vec<_> = idxs.iter().map(|&i| pkts[i].clone()).collect();
        apply_edit_list(&edits, si, ctx.streams[si].time_base.den as i64, &mut sub);
        for (k, &i) in idxs.iter().enumerate() {
            pkts[i] = sub[k].clone();
        }
    }
    // av_interleaved_write_frame: DTS order across streams.
    use rustmpeg_util::av_compare_ts;
    pkts.sort_by(|a, b| {
        let cmp = av_compare_ts(a.dts, a.time_base, b.dts, b.time_base);
        if cmp == 0 {
            a.stream_index.cmp(&b.stream_index)
        } else {
            cmp.cmp(&0)
        }
    });

    let mut opts = MovMuxOptions::default();
    opts.mode = c.mode;
    opts.flags = c.flags;
    opts.iods_skip = true;
    for (k, v) in c.metadata {
        opts.metadata.push((k.to_string(), v.to_string()));
    }
    let mut mux = MovMuxer::with_options(opts);
    let mut out_ctx = AVFormatContext::new("output");
    for st in &ctx.streams {
        let s = out_ctx.new_stream();
        s.codecpar = st.codecpar.clone();
        s.time_base = st.time_base;
        s.sample_aspect_ratio = st.sample_aspect_ratio;
        s.metadata = st.metadata.clone();
        s.disposition = st.disposition;
    }
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut out_ctx, &mut io).unwrap();
    for p in &pkts {
        mux.write_packet(&mut out_ctx, &mut io, p).unwrap();
    }
    mux.write_trailer(&mut out_ctx, &mut io).unwrap();
    let mut bytes = io.into_bytes();
    finish_buffer(&mut bytes, &out_ctx, &mux);
    bytes
}

// ---------------------------------------------------------------------------
// small box parser for structural assertions
// ---------------------------------------------------------------------------

fn boxes(d: &[u8], start: usize, end: usize) -> Vec<([u8; 4], usize, usize)> {
    let mut out = Vec::new();
    walk_boxes(d, start, end, &mut out);
    out
}

fn find_box(d: &[u8], start: usize, end: usize, typ: &[u8; 4]) -> Option<(usize, usize)> {
    const CONTAINERS: &[[u8; 4]] = &[
        *b"moov", *b"trak", *b"mdia", *b"minf", *b"stbl", *b"edts", *b"dinf", *b"udta",
        *b"meta", *b"ilst", *b"mvex", *b"moof", *b"traf", *b"mfra",
    ];
    for (t, p, sz) in boxes(d, start, end) {
        if &t == typ {
            return Some((p, sz));
        }
        if CONTAINERS.contains(&t) {
            let inner = p + 8 + if &t == b"meta" { 4 } else { 0 };
            if let Some(v) = find_box(d, inner, p + sz, typ) {
                return Some(v);
            }
        }
    }
    None
}

fn contains_box(d: &[u8], typ: &[u8; 4]) -> bool {
    find_box(d, 0, d.len(), typ).is_some() || d.windows(4).any(|w| w == typ)
}

/// Walk moov/trak/mdia/minf/stbl and return the stsd sample-entry types.
fn stsd_entries(d: &[u8]) -> Vec<[u8; 4]> {
    let mut out = Vec::new();
    let moov = match find_box(d, 0, d.len(), b"moov") {
        Some(v) => v,
        None => return out,
    };
    for trak in boxes(d, moov.0 + 8, moov.0 + moov.1) {
        if &trak.0 != b"trak" {
            continue;
        }
        let mdia = match find_box(d, trak.1 + 8, trak.1 + trak.2, b"mdia") {
            Some(v) => v,
            None => continue,
        };
        let minf = match find_box(d, mdia.0 + 8, mdia.0 + mdia.1, b"minf") {
            Some(v) => v,
            None => continue,
        };
        let stbl = match find_box(d, minf.0 + 8, minf.0 + minf.1, b"stbl") {
            Some(v) => v,
            None => continue,
        };
        let stsd = match find_box(d, stbl.0 + 8, stbl.0 + stbl.1, b"stsd") {
            Some(v) => v,
            None => continue,
        };
        // stsd body: version/flags, entry count, entries
        let mut p = stsd.0 + 8 + 8;
        let end = stsd.0 + stsd.1;
        while p + 8 <= end {
            let sz = be32(d, p) as usize;
            out.push(d[p + 4..p + 8].try_into().unwrap());
            if sz < 8 {
                break;
            }
            p += sz;
        }
    }
    out
}

/// iTunes ilst entries as (fourcc, value bytes).
fn ilst_entries(d: &[u8]) -> Vec<([u8; 4], Vec<u8>)> {
    let mut out = Vec::new();
    let moov = match find_box(d, 0, d.len(), b"moov") {
        Some(v) => v,
        None => return out,
    };
    let udta = match find_box(d, moov.0 + 8, moov.0 + moov.1, b"udta") {
        Some(v) => v,
        None => return out,
    };
    let meta = match find_box(d, udta.0 + 8, udta.0 + udta.1, b"meta") {
        Some(v) => v,
        None => return out,
    };
    let ilst = match find_box(d, meta.0 + 8 + 4, meta.0 + meta.1, b"ilst") {
        Some(v) => v,
        None => return out,
    };
    for (t, p, sz) in boxes(d, ilst.0 + 8, ilst.0 + ilst.1) {
        // entry: size, fourcc, then data box
        if let Some((dp, dsz)) = find_box(d, p + 8, p + sz, b"data") {
            let body = dp + 8;
            let payload = &d[body + 8..dp + dsz];
            out.push((t, payload.to_vec()));
        }
    }
    out
}

fn has_elst(d: &[u8]) -> bool {
    contains_box(d, b"elst")
}

// ---------------------------------------------------------------------------
// field-by-field comparison through the demuxer
// ---------------------------------------------------------------------------

fn stream_fields(data: &[u8]) -> Vec<String> {
    let (ctx, _) = demux_all(data);
    ctx.streams
        .iter()
        .map(|s| {
            format!(
                "type={} id={} tag={:08x} tb={}/{} w={} h={} sr={} ch={} bits={} ed={} dur={} lang={:?}",
                s.codecpar.codec_type,
                s.codecpar.codec_id,
                s.codecpar.codec_tag,
                s.time_base.num,
                s.time_base.den,
                s.codecpar.width,
                s.codecpar.height,
                s.codecpar.sample_rate,
                s.codecpar.ch_layout.nb_channels,
                s.codecpar.bits_per_raw_sample,
                s.codecpar.extradata.len(),
                s.duration,
                s.metadata
            )
        })
        .collect()
}

fn packet_fields(data: &[u8]) -> Vec<String> {
    let (_, pkts) = demux_all(data);
    pkts.iter()
        .map(|p| format!("{} {} {} {} {:x} {}", p.stream_index, p.dts, p.pts, p.duration, p.flags, p.size()))
        .collect()
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[test]
fn muxer_matches_ffmpeg_oracle() {
    let mut failures = Vec::new();
    for c in cases() {
        let reference = fixture(c.reference);
        let ours = mux_case(&c);
        if ours != reference {
            let mut d = 0;
            while d < ours.len() && d < reference.len() && ours[d] == reference[d] {
                d += 1;
            }
            failures.push(format!(
                "{}: differs from {} at byte {} (ours {}, ref {})",
                c.name,
                c.reference,
                d,
                ours.len(),
                reference.len()
            ));
            continue;
        }
        // Header/packet/trailer fields through the demuxer (non-fragmented
        // references only; fragmented output is checked by bytes above).
        if !c.fragmented {
            assert_eq!(
                stream_fields(&ours),
                stream_fields(&reference),
                "{}: stream fields differ",
                c.name
            );
            assert_eq!(
                packet_fields(&ours),
                packet_fields(&reference),
                "{}: packet fields differ",
                c.name
            );
        }
    }
    assert!(failures.is_empty(), "byte mismatches:\n{}", failures.join("\n"));
}

#[test]
fn header_boxes_and_brands() {
    // MP4 video: isom/iso2/mp41 (+avc1 for H.264).
    let v = mux_case(&cases()[0]);
    let (fp, fsz) = find_box(&v, 0, v.len(), b"ftyp").unwrap();
    let ftyp = &v[fp + 8..fp + fsz];
    assert_eq!(&ftyp[..4], b"isom");
    assert!(ftyp.windows(4).any(|w| w == b"iso2"));
    assert!(ftyp.windows(4).any(|w| w == b"mp41"));
    assert!(!ftyp.windows(4).any(|w| w == b"avc1"));

    // H.264 adds the avc1 compatible brand.
    let h = mux_case(&cases()[1]);
    let (fp, fsz) = find_box(&h, 0, h.len(), b"ftyp").unwrap();
    assert!(h[fp + 8..fp + fsz].windows(4).any(|w| w == b"avc1"));

    // ipod brand.
    let ip = mux_case(&cases()[6]);
    let (fp, _fsz) = find_box(&ip, 0, ip.len(), b"ftyp").unwrap();
    assert_eq!(&ip[fp + 8..fp + 12], b"M4A ");

    // mov brand.
    let mv = mux_case(&cases()[8]);
    let (fp, fsz) = find_box(&mv, 0, mv.len(), b"ftyp").unwrap();
    assert_eq!(&mv[fp + 8..fp + 12], b"qt  ");
    assert_eq!(fsz, 20); // major + minor only

    // Each track carries an edit list.
    assert!(has_elst(&v));
    // stss is present for video with a single keyframe.
    assert!(contains_box(&v, b"stss"));
    // avcC for H.264, esds for mpeg4/AAC.
    assert!(contains_box(&h, b"avcC"));
    assert!(contains_box(&v, b"esds"));
    // Sample-entry fourccs per codec.
    assert_eq!(stsd_entries(&v), vec![*b"mp4v"]);
    assert_eq!(stsd_entries(&h), vec![*b"avc1"]);
    assert_eq!(stsd_entries(&mux_case(&cases()[3])), vec![*b"mp4a"]);
    let a = mux_case(&cases()[3]);
    assert!(contains_box(&a, b"esds"));
    assert!(contains_box(&a, b"sgpd"));
    assert!(contains_box(&a, b"sbgp"));
    // No stss for audio-only.
    assert!(!contains_box(&a, b"stss"));
}

#[test]
fn faststart_moves_moov_before_mdat() {
    let c = cases().into_iter().find(|c| c.name == "faststart").unwrap();
    let data = mux_case(&c);
    let ftyp = find_box(&data, 0, data.len(), b"ftyp").unwrap();
    let moov = find_box(&data, 0, data.len(), b"moov").unwrap();
    let mdat = find_box(&data, 0, data.len(), b"mdat").unwrap();
    assert_eq!(ftyp.0, 0);
    assert!(moov.0 > ftyp.0 && moov.0 < mdat.0, "moov must precede mdat");
    // The 8-byte free box stays between moov and mdat (as upstream).
    let free = find_box(&data, moov.0 + moov.1, mdat.0, b"free").unwrap();
    assert_eq!(free.1, 8);
    assert_eq!(free.0 + free.1, mdat.0);

    // Non-faststart layout is the opposite.
    let plain = mux_case(&cases()[0]);
    let moov = find_box(&plain, 0, plain.len(), b"moov").unwrap();
    let mdat = find_box(&plain, 0, plain.len(), b"mdat").unwrap();
    assert!(mdat.0 < moov.0);
}

#[test]
fn metadata_tags_roundtrip() {
    let c = cases()
        .into_iter()
        .find(|c| c.name == "metadata tags")
        .unwrap();
    let data = mux_case(&c);
    let entries = ilst_entries(&data);
    let get = |key: &[u8; 4]| {
        entries
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.clone())
    };
    assert_eq!(get(b"\xa9nam").as_deref(), Some(&b"T"[..]));
    assert_eq!(get(b"\xa9ART").as_deref(), Some(&b"A"[..]));
    // hdlr of the meta box is the iTunes 'mdir'/'appl' handler.
    assert!(contains_box(&data, b"mdir"));
}

#[test]
fn fragmented_trailer_has_mfra() {
    for idx in [14, 15] {
        let c = &cases()[idx];
        let data = mux_case(c);
        let ftyp = find_box(&data, 0, data.len(), b"ftyp").unwrap();
        assert!(ftyp.1 >= 32, "{}: fragmented ftyp has iso6", c.name);
        assert!(contains_box(&data, b"mvex"));
        assert!(contains_box(&data, b"trex"));
        assert!(contains_box(&data, b"moof"));
        assert!(contains_box(&data, b"traf"));
        assert!(contains_box(&data, b"tfhd"));
        assert!(contains_box(&data, b"tfdt"));
        assert!(contains_box(&data, b"trun"));
        assert!(contains_box(&data, b"mfra"));
        assert!(contains_box(&data, b"tfra"));
        assert!(contains_box(&data, b"mfro"));
        // The initial moov has empty sample tables.
        let moov = find_box(&data, 0, data.len(), b"moov").unwrap();
        let stsz = find_box(&data, moov.0, moov.0 + moov.1, b"stsz").unwrap();
        assert_eq!(be32(&data, stsz.0 + 8 + 8), 0, "empty stsz in init moov");
    }
    // frag_keyframe output equals a single fragment for this 5-frame clip.
    let data = mux_case(&cases()[14]);
    let moofs = data.windows(4).filter(|w| w == b"moof").count();
    assert_eq!(moofs, 1);
}

#[test]
fn empty_stream_set_is_rejected() {
    use rustmpeg_format_core::context::OutputFormat;
    let mut mux = MovMuxer::new();
    let mut ctx = AVFormatContext::new("empty.mp4");
    let mut io = MemoryIo::new_writable();
    assert!(mux.write_header(&mut ctx, &mut io).is_err());
}
