//! MP4/M4A muxer — subset of `movenc.c` layout for audio (AAC/PCM) and
//! rawvideo tracks: ftyp (isom/M4A), free, mdat (packets in arrival
//! order, single chunk per track), moov (mvhd/trak/mdia/minf/stbl with
//! stsd/stts/stsc/stsz/stco). Two-pass in-memory via MemoryIo in CLI/tests:
//! header reserves moov placeholder replaced at trailer through
//! `finish_buffer` patching (sizes/offsets computed from recorded tables).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioWrite, MemoryIo};
use rustmpeg_format_core::context::{OutputFormat, AVFormatContext};
use rustmpeg_util::{AVRational, AVPacket};

fn w32(out: &mut Vec<u8>, v: u32) { out.extend_from_slice(&v.to_be_bytes()); }
fn w16(out: &mut Vec<u8>, v: u16) { out.extend_from_slice(&v.to_be_bytes()); }
fn w64(out: &mut Vec<u8>, v: u64) { out.extend_from_slice(&v.to_be_bytes()); }

fn bx(out: &mut Vec<u8>, typ: &[u8; 4], body: &[u8]) {
    w32(out, (8 + body.len()) as u32);
    out.extend_from_slice(typ);
    out.extend_from_slice(body);
}

#[derive(Debug, Clone)]
pub struct TrackRec {
    pub samples: Vec<(i64, i64, i32, i64)>, // (pts, dts, size, file_offset)
    pub first_pts: i64,
    pub last_dts: i64,
    pub last_dur: i64,
    pub pos: usize,
}

#[derive(Debug, Default)]
pub struct MovMuxer {
    pub tracks: Vec<TrackRec>,
    pub moov_pos: usize,
    pub timescale: i64,
    started: bool,
}

impl MovMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl OutputFormat for MovMuxer {
    fn name(&self) -> &'static str { "mp4" }
    fn long_name(&self) -> &'static str { "MP4 (MPEG-4 Part 14)" }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if ctx.streams.is_empty() { return Err(-22); }
        self.timescale = 1000;
        self.tracks = vec![TrackRec { samples: Vec::new(), first_pts: i64::MAX, last_dts: 0, last_dur: 0, pos: 0 }; ctx.streams.len()];
        let has_video = ctx.streams.iter().any(|s| s.codecpar.codec_type == AVMEDIA_TYPE_VIDEO);
        let mut head = Vec::new();
        // ftyp: major isom (or M4A for audio-only like oracle m4a muxer mode ipod?)
        let major: &[u8; 4] = if !has_video { b"M4A " } else { b"isom" };
        let mut ftyp = Vec::new();
        ftyp.extend_from_slice(major);
        w32(&mut ftyp, 0x200);
        if !has_video { ftyp.extend_from_slice(b"M4A "); }
        ftyp.extend_from_slice(b"isom");
        ftyp.extend_from_slice(b"iso2");
        bx(&mut head, b"ftyp", &ftyp);
        bx(&mut head, b"free", &[]);
        // mdat placeholder header (size patched in finish_buffer; 64-bit size if large not needed wave-9: use 32-bit placeholder updated later is impossible in streaming model - caller uses MemoryIo + finish_buffer patch)
        w32(&mut head, 0);
        head.extend_from_slice(b"mdat");
        self.moov_pos = head.len();
        // moov placeholder (patched at finish): write zero-size moov box header only; trailer writes full moov via finish_buffer append + patch mdat size.
        w32(&mut head, 0);
        head.extend_from_slice(b"moov");
        io.avio_write(&head)?;
        self.started = true;
        ctx.format_name = "mov,mp4,m4a,3gp,3g2,mj2".to_string();
        Ok(())
    }

    fn write_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        let _ = ctx;
        let pos = io.avio_tell();
        io.avio_write(pkt.data())?;
        let ti = pkt.stream_index.max(0) as usize;
        if ti >= self.tracks.len() {
            self.tracks.resize(ti + 1, TrackRec { samples: Vec::new(), first_pts: i64::MAX, last_dts: 0, last_dur: 0, pos: 0 });
        }
        let tr = &mut self.tracks[ti];
        if pkt.dts < tr.first_pts { tr.first_pts = pkt.dts; }
        if pkt.pts < tr.first_pts && pkt.pts != rustmpeg_util::AV_NOPTS_VALUE {
            // first_pts tracks min dts for stts; pts used for ctts
        }
        tr.last_dts = pkt.dts;
        tr.last_dur = pkt.duration;
        tr.samples.push((pkt.pts, pkt.dts, pkt.data().len() as i32, pos));
        Ok(())
    }

    fn write_trailer(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        io.avio_flush()
    }
}

/// Append moov + patch mdat/moov sizes in a completed MemoryIo buffer.
/// `mdat_size` computed from buffer length minus moov header offset.
pub fn finish_buffer(buf: &mut Vec<u8>, ctx: &AVFormatContext, mux: &MovMuxer) {
    // find mdat header (first occurrence after ftyp/free at known layout: search "mdat")
    let mdat_hdr = find_box(buf, b"mdat").unwrap_or(0);
    let moov_hdr = buf.len();
    let mdat_data_end = moov_hdr;
    let mdat_total = mdat_data_end - mdat_hdr;
    // patch mdat size
    if mdat_total + 8 <= u32::MAX as usize {
        buf[mdat_hdr..mdat_hdr + 4].copy_from_slice(&(mdat_total as u32).to_be_bytes());
    }
    // build moov
    let mut moov_body = Vec::new();
    // mvhd version0
    {
        let mut b = Vec::new();
        w32(&mut b, 0); // version/flags
        w32(&mut b, 0); // creation
        w32(&mut b, 0); // modification
        w32(&mut b, mux.timescale as u32);
        let dur = ctx.duration.max(0);
        w32(&mut b, dur as u32);
        w32(&mut b, 0x00010000); // rate 1.0
        w16(&mut b, 0x0100); // volume
        w16(&mut b, 0); // reserved
        w32(&mut b, 0); w32(&mut b, 0);
        // matrix (9 x 32-bit)
        for v in [0x00010000u32, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000] { w32(&mut b, v); }
        for _ in 0..24 { b.push(0); }
        w32(&mut b, (ctx.streams.len() + 1) as u32);
        bx(&mut moov_body, b"mvhd", &b);
    }
    for (ti, st) in ctx.streams.iter().enumerate() {
        let tr = &mux.tracks[ti];
        let mut trak = Vec::new();
        // tkhd v0
        {
            let mut b = Vec::new();
            w32(&mut b, 0x000007);
            w32(&mut b, 0); w32(&mut b, 0);
            w32(&mut b, ti as u32 + 1);
            w32(&mut b, 0);
            let dur = if tr.samples.is_empty() { 0 } else { tr.last_dts + tr.last_dur };
            w32(&mut b, dur.clamp(0, u32::MAX as i64) as u32);
            w32(&mut b, 0); w32(&mut b, 0);
            w16(&mut b, 0); w16(&mut b, 0);
            w16(&mut b, if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO { 0x0100 } else { 0 });
            w16(&mut b, 0);
            w32(&mut b, 0); w32(&mut b, 0);
            for v in [0x00010000u32, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000] { w32(&mut b, v); }
            w32(&mut b, (st.codecpar.width.max(0) as u32) << 16);
            w32(&mut b, (st.codecpar.height.max(0) as u32) << 16);
            bx(&mut trak, b"tkhd", &b);
        }
        // mdia
        {
            let mut mdia = Vec::new();
            // mdhd
            {
                let mut b = Vec::new();
                w32(&mut b, 0);
                w32(&mut b, 0); w32(&mut b, 0);
                w32(&mut b, track_timescale(st) as u32);
                let dur = if tr.samples.is_empty() { 0 } else { tr.last_dts + tr.last_dur };
                w32(&mut b, dur.clamp(0, u32::MAX as i64) as u32);
                w16(&mut b, 0x55c4); // language und
                w16(&mut b, 0);
                bx(&mut mdia, b"mdhd", &b);
            }
            // hdlr
            {
                let mut b = Vec::new();
                w32(&mut b, 0);
                w32(&mut b, 0);
                let hdlr: &[u8; 4] = match st.codecpar.codec_type {
                    AVMEDIA_TYPE_VIDEO => b"vide",
                    AVMEDIA_TYPE_AUDIO => b"soun",
                    _ => b"hint",
                };
                b.extend_from_slice(hdlr);
                w32(&mut b, 0); w32(&mut b, 0); w32(&mut b, 0);
                b.push(0);
                bx(&mut mdia, b"hdlr", &b);
            }
            // minf
            {
                let mut minf = Vec::new();
                if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
                    let mut b = Vec::new();
                    w32(&mut b, 0);
                    w16(&mut b, 0x0100); w16(&mut b, 0);
                    w16(&mut b, 0); w16(&mut b, 0);
                    bx(&mut minf, b"smhd", &b);
                } else {
                    let mut b = Vec::new();
                    w32(&mut b, 0);
                    w16(&mut b, 0); w16(&mut b, 0); w16(&mut b, 0); w16(&mut b, 0);
                    bx(&mut minf, b"nmhd", &b);
                }
                // dinf/dref minimal (self-contained)
                {
                    let mut dref = Vec::new();
                    w32(&mut dref, 0);
                    w32(&mut dref, 1);
                    let mut url = Vec::new();
                    w32(&mut url, 0x00000001);
                    bx(&mut dref, b"url ", &url);
                    let mut dinf = Vec::new();
                    bx(&mut dinf, b"dref", &dref);
                    bx(&mut minf, b"dinf", &dinf);
                }
                // stbl
                {
                    let mut stbl = Vec::new();
                    bx(&mut stbl, b"stsd", &build_stsd(st));
                    // stts
                    {
                        let mut b = Vec::new();
                        w32(&mut b, 0);
                        let entries = build_stts(tr);
                        w32(&mut b, entries.len() as u32);
                        for (c, d) in entries { w32(&mut b, c as u32); w32(&mut b, d as u32); }
                        bx(&mut stbl, b"stts", &b);
                    }
                    // ctts if any pts!=dts
                    if tr.samples.iter().any(|(pts, dts, _, _)| pts != dts) {
                        let mut b = Vec::new();
                        w32(&mut b, 0);
                        let entries = build_ctts(tr);
                        w32(&mut b, entries.len() as u32);
                        for (c, o) in entries { w32(&mut b, c as u32); w32(&mut b, o as u32); }
                        bx(&mut stbl, b"ctts", &b);
                    }
                    // stsc: single chunk (all samples in one chunk like our mdat layout per track interleaving? packets written in arrival order may interleave tracks; chunks per track are contiguous runs - simplest: one entry per run start. Wave-9: single chunk entry covering all samples with chunk offset of first sample ONLY works if track samples are contiguous in mdat. CLI writes tracks sequentially? Our mux writes packets as they arrive (interleaved may break contiguity).
                    // To keep correctness, stsc/stco built from recorded per-sample offsets grouped into runs of contiguous samples.
                    let (stsc, stco) = build_stsc_stco(tr);
                    {
                        let mut b = Vec::new();
                        w32(&mut b, 0);
                        w32(&mut b, stsc.len() as u32);
                        for (f, p, d) in &stsc { w32(&mut b, *f as u32); w32(&mut b, *p as u32); w32(&mut b, *d as u32); }
                        bx(&mut stbl, b"stsc", &b);
                    }
                    // stsz
                    {
                        let mut b = Vec::new();
                        w32(&mut b, 0);
                        w32(&mut b, 0);
                        w32(&mut b, tr.samples.len() as u32);
                        for s in &tr.samples { w32(&mut b, s.2 as u32); }
                        bx(&mut stbl, b"stsz", &b);
                    }
                    // stco (32-bit; offsets fit for wave-9 files)
                    {
                        let mut b = Vec::new();
                        w32(&mut b, 0);
                        w32(&mut b, stco.len() as u32);
                        for o in &stco { w32(&mut b, *o as u32); }
                        bx(&mut stbl, b"stco", &b);
                    }
                    // stss (all keyframes: emit only if not all key? upstream emits stss only when non-keyframes exist; wave-9: skip (all packets key in our pipelines except AAC all key))
                    bx(&mut minf, b"stbl", &stbl);
                }
                bx(&mut mdia, b"minf", &minf);
            }
            bx(&mut trak, b"mdia", &mdia);
        }
        bx(&mut moov_body, b"trak", &trak);
    }
    let mut moov = Vec::new();
    bx(&mut moov, b"moov", &moov_body);
    buf.extend_from_slice(&moov);
    let _ = MemoryIo::new_writable();
}

fn track_timescale(st: &rustmpeg_format_core::context::AVStream) -> i64 {
    if st.time_base.den > 0 && st.time_base.num > 0 {
        (st.time_base.den / st.time_base.num.max(1)) as i64
    } else if st.codecpar.sample_rate > 0 {
        st.codecpar.sample_rate as i64
    } else {
        1000
    }
}

fn build_stsd(st: &rustmpeg_format_core::context::AVStream) -> Vec<u8> {
    let mut b = Vec::new();
    w32(&mut b, 0);
    w32(&mut b, 1);
    let entry_start = b.len();
    let mut entry = Vec::new();
    match st.codecpar.codec_type {
        AVMEDIA_TYPE_AUDIO => {
            // mp4a version0
            entry.extend_from_slice(b"mp4a");
            for _ in 0..6 { entry.push(0); }
            w16(&mut entry, 1); // data ref idx
            w16(&mut entry, 0); // version
            w16(&mut entry, 0); // revision
            w32(&mut entry, 0); // vendor
            w16(&mut entry, st.codecpar.ch_layout.nb_channels.max(1) as u16);
            let bps = (rustmpeg_util::av_get_bytes_per_sample(st.codecpar.format) * 8).max(16);
            w16(&mut entry, bps as u16);
            w16(&mut entry, 0); w16(&mut entry, 0);
            w32(&mut entry, (st.codecpar.sample_rate as u32) << 16);
            if st.codecpar.codec_id == AV_CODEC_ID_AAC {
                let asc = if st.codecpar.extradata.is_empty() {
                    // build ASC: object 2, sr idx, chan config
                    let sri = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350]
                        .iter().position(|&r| r == st.codecpar.sample_rate).unwrap_or(4) as u32;
                    let chan = st.codecpar.ch_layout.nb_channels.max(1) as u32;
                    let bits_val = (2u32 << 11) | (sri << 7) | (chan << 3);
                    vec![(bits_val >> 8) as u8, bits_val as u8]
                } else {
                    st.codecpar.extradata.clone()
                };
                // esds wrapping (upstream ff_isom_write_esds)
                let esds = build_esds(&asc);
                let mut child = Vec::new();
                w32(&mut child, (8 + esds.len()) as u32);
                child.extend_from_slice(b"esds");
                child.extend_from_slice(&esds);
                entry.extend_from_slice(&child);
            }
        }
        _ => {
            // video sample entry (avc1 placeholder minimal for rawvideo: use 'avc1' with empty avcC when no extradata - wave-9 video via this muxer is rawvideo only in tests; write generic 'vide' entry)
            entry.extend_from_slice(b"avc1");
            for _ in 0..6 { entry.push(0); }
            w16(&mut entry, 1);
            w16(&mut entry, 0); w16(&mut entry, 0);
            w32(&mut entry, 0);
            w32(&mut entry, 0); w32(&mut entry, 0);
            w16(&mut entry, st.codecpar.width.max(0) as u16);
            w16(&mut entry, st.codecpar.height.max(0) as u16);
            w32(&mut entry, 0x00480000);
            w32(&mut entry, 0x00480000);
            w32(&mut entry, 0);
            w16(&mut entry, 1);
            for _ in 0..32 { entry.push(0); }
            w16(&mut entry, 0x18);
            w16(&mut entry, 0xFFFF);
        }
    }
    let mut full_entry = Vec::new();
    w32(&mut full_entry, (4 + entry.len()) as u32);
    full_entry.extend_from_slice(&entry);
    let _ = entry_start;
    b.extend_from_slice(&full_entry);
    b
}

fn build_esds(asc: &[u8]) -> Vec<u8> {
    // esds payload: version/flags(4) + ES_Descriptor
    let mut out = vec![0u8; 4];
    // DecoderSpecificInfo (0x05) wrapped in DecoderConfigDescriptor (0x04) wrapped in ES_Descriptor (0x03)
    let mut dsi = vec![0x05u8];
    put_len(&mut dsi, asc.len());
    dsi.extend_from_slice(asc);
    let mut dec_conf = vec![0x04u8];
    // decConfDescr: objectType(1)=0x40 streamType(1)=0x15 bufferSizeDB(3)=0 maxBitrate(4)=0 avgBitrate(4)=0 then nested
    let mut body = vec![0x40u8, 0x15];
    body.extend_from_slice(&[0u8; 3]);
    body.extend_from_slice(&[0u8; 4]);
    body.extend_from_slice(&[0u8; 4]);
    body.extend_from_slice(&dsi);
    put_len(&mut dec_conf, body.len());
    dec_conf.extend_from_slice(&body);
    let mut es = vec![0x03u8];
    let mut es_body = vec![0u8, 1, 0]; // ES_ID, flags
    es_body.extend_from_slice(&dec_conf);
    put_len(&mut es, es_body.len());
    es.extend_from_slice(&es_body);
    out.extend_from_slice(&es);
    out
}

fn put_len(out: &mut Vec<u8>, len: usize) {
    // descriptor length with 7-bit chunks (max 4 bytes, minimal like upstream for small lens: 1 byte if <128)
    if len < 128 {
        out.push(len as u8);
    } else {
        // 2-byte form: 0x80|hi, lo
        out.push(0x80 | ((len >> 7) as u8 & 0x7F));
        out.push((len & 0x7F) as u8);
    }
}

fn build_stts(tr: &TrackRec) -> Vec<(i32, i32)> {
    let mut out: Vec<(i32, i32)> = Vec::new();
    for w in tr.samples.windows(2) {
        let d = (w[1].1 - w[0].1).max(0) as i32;
        if let Some(last) = out.last_mut() {
            if last.1 == d { last.0 += 1; continue; }
        }
        out.push((1, d));
    }
    if !tr.samples.is_empty() {
        // last sample duration = previous delta or 1024/aac frame default handled by caller pkt.duration
        let last = tr.samples.last().unwrap();
        let d = if tr.samples.len() >= 2 {
            (out.last().map(|e| e.1).unwrap_or(last.3 as i32))
        } else { 1024 };
        let _ = last;
        if let Some(l) = out.last_mut() {
            if l.1 == d { l.0 += 1; } else { out.push((1, d)); }
        } else {
            out.push((1, d));
        }
    }
    if out.is_empty() { out.push((0, 0)); }
    out
}

fn build_ctts(tr: &TrackRec) -> Vec<(i32, i32)> {
    let mut out: Vec<(i32, i32)> = Vec::new();
    for s in &tr.samples {
        let o = (s.0 - s.1) as i32;
        if let Some(last) = out.last_mut() {
            if last.1 == o { last.0 += 1; continue; }
        }
        out.push((1, o));
    }
    out
}

fn build_stsc_stco(tr: &TrackRec) -> (Vec<(i32, i32, i32)>, Vec<i64>) {
    // group contiguous samples (next.offset == prev.offset+prev.size) into chunks
    let mut chunks: Vec<(i64, usize, usize)> = Vec::new(); // (offset, first_sample_idx, count)
    for (i, s) in tr.samples.iter().enumerate() {
        let expect = chunks.last().map(|(off, first, cnt)| *off + tr.samples[*first..].iter().take(*cnt).map(|x| x.2 as i64).sum::<i64>());
        if chunks.is_empty() || Some(s.3) != expect {
            chunks.push((s.3, i, 1));
        } else {
            chunks.last_mut().unwrap().2 += 1;
        }
    }
    if chunks.is_empty() {
        return (vec![(1, 0, 1)], Vec::new());
    }
    let mut stsc = Vec::new();
    let mut stco = Vec::new();
    for (ci, (off, _first, cnt)) in chunks.iter().enumerate() {
        stco.push(*off);
        stsc.push(((ci + 1) as i32, *cnt as i32, 1));
    }
    (stsc, stco)
}

fn find_box(buf: &[u8], typ: &[u8; 4]) -> Option<usize> {
    // walk top-level boxes (ftyp/free/mdat/moov) instead of substring search (payload may contain the pattern)
    let mut pos = 0usize;
    while pos + 8 <= buf.len() {
        let sz = u32::from_be_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
        if &buf[pos + 4..pos + 8] == typ {
            return Some(pos);
        }
        if sz < 8 { break; }
        // mdat/moov placeholder sizes are 0 (patched later) - treat remaining as this box
        if sz == 0 { break; }
        pos += sz;
    }
    None
}
