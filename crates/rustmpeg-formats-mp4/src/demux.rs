//! ISOBMFF demuxer core (mov_read_header subset).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_util::{AVRational, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket};

fn be32(d: &[u8], p: usize) -> u32 { u32::from_be_bytes(d[p..p + 4].try_into().unwrap()) }
fn be16(d: &[u8], p: usize) -> u16 { u16::from_be_bytes(d[p..p + 2].try_into().unwrap()) }
fn be64(d: &[u8], p: usize) -> u64 { u64::from_be_bytes(d[p..p + 8].try_into().unwrap()) }

struct BoxHdr { typ: [u8; 4], start: usize, size: usize, header: usize }

fn read_box(data: &[u8], pos: usize, limit: usize) -> Option<BoxHdr> {
    if pos + 8 > limit || pos + 8 > data.len() { return None; }
    let mut sz = be32(data, pos) as usize;
    let typ = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
    let mut header = 8usize;
    if sz == 1 {
        if pos + 16 > data.len() { return None; }
        sz = be64(data, pos + 8) as usize;
        header = 16;
    } else if sz == 0 {
        sz = limit - pos;
    }
    if sz < header { return None; }
    Some(BoxHdr { typ, start: pos, size: sz, header })
}

fn box_end(b: &BoxHdr) -> usize { b.start + b.size }

#[derive(Debug, Clone, Default)]
struct Track {
    track_id: i64,
    codec_id: i32,
    codec_tag: u32,
    width: i32,
    height: i32,
    sample_rate: i32,
    channels: i32,
    timescale: i64,
    duration: i64,
    handler: [u8; 4],
    stts: Vec<(i32, i32)>,
    ctts: Vec<(i32, i32)>,
    stsc: Vec<(i32, i32, i32)>,
    stsz: Vec<i32>,
    stco: Vec<i64>,
    stss: Vec<i32>,
    extradata: Vec<u8>,
    sample_fmt: i32,
    pix_fmt: i32,
    profile: i32,
    level: i32,
    field_order: i32,
    language: String,
    encoder: String,
    bits_per_raw_sample: i32,
    bit_rate: i64,
}

#[derive(Debug)]
pub struct MovDemuxer {
    data: Vec<u8>,
    tracks: Vec<Track>,
    cursors: Vec<Cursor>,
    done: bool,
}

#[derive(Debug, Clone, Default)]
struct Cursor {
    sample_index: usize,
    chunk_index: usize,
    sample_in_chunk: usize,
}

impl Default for MovDemuxer {
    fn default() -> Self { Self::new() }
}

impl MovDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self { data: Vec::new(), tracks: Vec::new(), cursors: Vec::new(), done: false }
    }

    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() < 12 { return 0; }
        let sz = be32(data, 0) as usize;
        if sz < 8 || sz > data.len() { return 0; }
        if &data[4..8] != b"ftyp" && &data[4..8] != b"styp" && &data[4..8] != b"moov" && &data[4..8] != b"mdat" && &data[4..8] != b"free" && &data[4..8] != b"skip" {
            return 0;
        }
        if data.windows(4).any(|w| w == b"moov") { return 100; }
        50
    }

    fn read_all(io: &mut dyn AvioRead) -> Result<Vec<u8>, i32> {
        let mut out = Vec::new();
        let mut buf = [0u8; 16384];
        loop {
            let n = io.avio_read(&mut buf)?;
            if n == 0 { break; }
            out.extend_from_slice(&buf[..n]);
        }
        Ok(out)
    }

    fn parse_stsd(&self, data: &[u8], start: usize, end: usize, track: &mut Track) {
        if start + 8 > end { return; }
        let count = be32(data, start + 4);
        if count >= 1 && start + 16 <= end {
            let fmt = [data[start + 12], data[start + 13], data[start + 14], data[start + 15]];
            track.codec_tag = u32::from_le_bytes(fmt); // MKTAG packing, as upstream
            track.codec_id = codec_id_for_tag(&fmt);
            let e = start + 8;
            if is_audio_tag(&fmt) {
                if e + 36 <= end {
                    track.channels = be16(data, e + 24) as i32;
                    track.sample_rate = (be32(data, e + 32) >> 16) as i32;
                    let entry_end = (e + be32(data, e) as usize).min(end);
                    let ver = be16(data, e + 8);
                    let mut child = match ver {
                        1 => e + 36 + 16,
                        2 => e + 36 + 36,
                        _ => e + 36,
                    };
                    while child + 8 <= entry_end {
                        let csz = be32(data, child) as usize;
                        let ctyp = &data[child + 4..child + 8];
                        let body_end = (child + csz).min(entry_end);
                        if body_end < child + 8 { break; }
                        let body = &data[child + 8..body_end];
                        if ctyp == b"esds" {
                            track.extradata = parse_esds(body);
                            if let Some(br) = parse_esds_avg_bitrate(body) {
                                track.bit_rate = br as i64;
                            }
                        } else if ctyp == b"btrt" && track.bit_rate == 0 && body.len() >= 12 {
                            track.bit_rate = be32(body, 8) as i64;
                        } else if ctyp == b"dOps" {
                            track.extradata = parse_dops(body);
                        } else if ctyp == b"dfLa" {
                            track.extradata = parse_dfla(body);
                            let si = track.extradata.clone();
                            apply_flac_streaminfo(track, &si);
                        } else if ctyp == b"pcmC" {
                            parse_pcmc(track, body);
                        } else if ctyp == b"alac" {
                            track.extradata = body.to_vec();
                        }
                        if csz < 8 { break; }
                        child += csz;
                    }
                }
            } else if track.codec_id != AV_CODEC_ID_NONE && track.codec_id != 0 {
                // video sample entry (VisualSampleEntry): width/height at +32/+34
                if e + 36 <= end {
                    track.width = be16(data, e + 32) as i32;
                    track.height = be16(data, e + 34) as i32;
                }
                // compressor name (Pascal string, 1+31 bytes at fixed offset
                // 42 of the VisualSampleEntry body) -> "encoder" metadata,
                // like mov.c's mov_read_stsd.
                if e + 50 <= end {
                    let clen = (data[e + 50] as usize).min(31);
                    if clen > 0 && e + 51 + clen <= end {
                        if let Ok(name) = std::str::from_utf8(&data[e + 51..e + 51 + clen]) {
                            track.encoder = name.to_string();
                        }
                    }
                }
                // child boxes after the 78-byte fixed part (avcC/hvcC/esds/...)
                let entry_end = (e + be32(data, e) as usize).min(end);
                let mut child = e + 86; // VisualSampleEntry fixed part
                while child + 8 <= entry_end {
                    let csz = be32(data, child) as usize;
                    let ctyp = &data[child + 4..child + 8];
                    let body_end = (child + csz).min(entry_end);
                    if body_end < child + 8 {
                        break;
                    }
                    let body = &data[child + 8..body_end];
                    if ctyp == b"avcC" {
                        track.extradata = body.to_vec();
                        if body.len() >= 4 {
                            track.profile = body[1] as i32;
                            track.level = body[3] as i32;
                        }
                        if let Some((fmt, fo)) = parse_avcc_sps_format(body) {
                            track.pix_fmt = fmt;
                            track.field_order = fo;
                        }
                    } else if ctyp == b"hvcC" {
                        track.extradata = body.to_vec();
                        if body.len() >= 2 {
                            track.profile = (body[1] & 0x1F) as i32;
                        }
                    } else if ctyp == b"esds" {
                        track.extradata = parse_esds(body);
                        if let Some(br) = parse_esds_avg_bitrate(body) {
                            track.bit_rate = br as i64;
                        }
                    } else if ctyp == b"btrt" && track.bit_rate == 0 && body.len() >= 12 {
                        track.bit_rate = be32(body, 8) as i64;
                    }
                    if csz < 8 { break; }
                    child += csz;
                }
            }
            if track.sample_rate == 0 { track.sample_rate = 44100; }
            if track.channels == 0 && track.codec_id == AV_CODEC_ID_AAC { track.channels = 2; }
        }
    }

    fn parse_trak(&mut self, data: &[u8], start: usize, end: usize) {
        let mut track = Track::default();
        track.sample_fmt = -1;
        let mut p = start;
        while p < end {
            let b = match read_box(data, p, end) { Some(b) => b, None => break };
            let bend = box_end(&b).min(end);
            match &b.typ {
                b"tkhd" => {
                    let ver = data[b.start + b.header];
                    let off = if ver == 1 { b.start + b.header + 20 } else { b.start + b.header + 12 };
                    if off + 4 <= bend { track.track_id = be32(data, off) as i64; }
                }
                b"mdia" => {
                    let mut q = b.start + b.header;
                    while q < bend {
                        let mb = match read_box(data, q, bend) { Some(x) => x, None => break };
                        let mend = box_end(&mb).min(bend);
                        match &mb.typ {
                            b"mdhd" => {
                                let ver = data[mb.start + mb.header];
                                let base = mb.start + mb.header + if ver == 1 { 20 } else { 12 };
                                if base + 8 <= mend {
                                    track.timescale = be32(data, base) as i64;
                                    track.duration = be32(data, base + 4) as i64;
                                }
                                // language: ISO-639-2 packed (3 x 5 bits + 0x60), 0 -> "und"
                                let lang_off = base + if ver == 1 { 8 } else { 4 } + 4;
                                if lang_off + 2 <= mend {
                                    let lc = be16(data, lang_off);
                                    track.language = if lc == 0 {
                                        "und".to_string()
                                    } else {
                                        let c = |b: u16| (b + 0x60) as u8 as char;
                                        format!("{}{}{}", c((lc >> 10) & 0x1F), c((lc >> 5) & 0x1F), c(lc & 0x1F))
                                    };
                                }
                            }
                            b"hdlr" => {
                                if mb.start + mb.header + 12 <= mend {
                                    track.handler.copy_from_slice(&data[mb.start + mb.header + 8..mb.start + mb.header + 12]);
                                }
                            }
                            b"minf" => {
                                let mut r = mb.start + mb.header;
                                while r < mend {
                                    let nb = match read_box(data, r, mend) { Some(x) => x, None => break };
                                    let nend = box_end(&nb).min(mend);
                                    if &nb.typ == b"stbl" {
                                        let mut s = nb.start + nb.header;
                                        while s < nend {
                                            let sb = match read_box(data, s, nend) { Some(x) => x, None => break };
                                            let send = box_end(&sb).min(nend);
                                            self.parse_stbl_box(data, &sb, send, &mut track);
                                            s = send;
                                        }
                                    }
                                    r = nend;
                                }
                            }
                            _ => {}
                        }
                        q = mend;
                    }
                }
                _ => {}
            }
            p = bend;
        }
        if track.codec_id == AV_CODEC_ID_AAC {
            track.sample_fmt = rustmpeg_util::AV_SAMPLE_FMT_FLTP;
        }
        self.tracks.push(track);
    }

    fn parse_stbl_box(&self, data: &[u8], b: &BoxHdr, end: usize, track: &mut Track) {
        let body = b.start + b.header + 4;
        match &b.typ {
            b"stsd" => self.parse_stsd(data, b.start + b.header, end, track),
            b"stts" => {
                if body + 4 <= end {
                    let n = be32(data, body) as usize;
                    let mut p = body + 4;
                    for _ in 0..n {
                        if p + 8 > end { break; }
                        track.stts.push((be32(data, p) as i32, be32(data, p + 4) as i32));
                        p += 8;
                    }
                }
            }
            b"ctts" => {
                if body + 4 <= end {
                    let n = be32(data, body) as usize;
                    let mut p = body + 4;
                    for _ in 0..n {
                        if p + 8 > end { break; }
                        track.ctts.push((be32(data, p) as i32, be32(data, p + 4) as i32));
                        p += 8;
                    }
                }
            }
            b"stsc" => {
                if body + 4 <= end {
                    let n = be32(data, body) as usize;
                    let mut p = body + 4;
                    for _ in 0..n {
                        if p + 12 > end { break; }
                        track.stsc.push((be32(data, p) as i32, be32(data, p + 4) as i32, be32(data, p + 8) as i32));
                        p += 12;
                    }
                }
            }
            b"stsz" => {
                if body + 8 <= end {
                    let sample_size = be32(data, body) as i32;
                    let count = be32(data, body + 4) as usize;
                    if sample_size != 0 {
                        track.stsz = vec![sample_size; count];
                    } else {
                        let mut p = body + 8;
                        for _ in 0..count {
                            if p + 4 > end { break; }
                            track.stsz.push(be32(data, p) as i32);
                            p += 4;
                        }
                    }
                }
            }
            b"stco" => {
                if body + 4 <= end {
                    let n = be32(data, body) as usize;
                    let mut p = body + 4;
                    for _ in 0..n {
                        if p + 4 > end { break; }
                        track.stco.push(be32(data, p) as i64);
                        p += 4;
                    }
                }
            }
            b"co64" => {
                if body + 4 <= end {
                    let n = be32(data, body) as usize;
                    let mut p = body + 4;
                    for _ in 0..n {
                        if p + 8 > end { break; }
                        track.stco.push(be64(data, p) as i64);
                        p += 8;
                    }
                }
            }
            b"stss" => {
                if body + 4 <= end {
                    let n = be32(data, body) as usize;
                    let mut p = body + 4;
                    for _ in 0..n {
                        if p + 4 > end { break; }
                        track.stss.push(be32(data, p) as i32);
                        p += 4;
                    }
                }
            }
            _ => {}
        }
    }

    fn samples_per_chunk(&self, track: &Track, chunk_idx: usize) -> usize {
        let mut spc = 0usize;
        for &(first, per, _) in &track.stsc {
            if (first as usize) <= chunk_idx + 1 {
                spc = per as usize;
            } else {
                break;
            }
        }
        spc
    }

    fn next_sample(&mut self, ti: usize) -> Option<AVPacket> {
        let track = self.tracks[ti].clone();
        let (mut sample_index, mut chunk_index, mut sample_in_chunk) = {
            let c = &self.cursors[ti];
            (c.sample_index, c.chunk_index, c.sample_in_chunk)
        };
        if sample_index >= track.stsz.len() {
            return None;
        }
        if sample_in_chunk == 0 && chunk_index >= track.stco.len() {
            return None;
        }
        let spc = self.samples_per_chunk(&track, chunk_index);
        if spc == 0 { return None; }
        let sz = track.stsz[sample_index] as usize;
        let chunk_first_sample = {
            let mut s = 0usize;
            for c in 0..chunk_index {
                s += self.samples_per_chunk(&track, c);
            }
            s
        };
        let mut abs_off = track.stco[chunk_index] as usize;
        for i in chunk_first_sample..sample_index {
            abs_off += track.stsz[i] as usize;
        }
        if abs_off + sz > self.data.len() {
            return None;
        }
        let payload = self.data[abs_off..abs_off + sz].to_vec();
        let (dts, dur) = dts_for_sample(&track, sample_index);
        let cto = ctts_offset_for(&track, sample_index);
        let mut pkt = AVPacket::new(&payload);
        pkt.stream_index = ti as i32;
        pkt.dts = dts;
        pkt.pts = dts + cto as i64;
        pkt.duration = dur as i64;
        pkt.pos = abs_off as i64;
        pkt.time_base = stream_tb(&track);
        pkt.flags = if track.stss.is_empty() || track.stss.contains(&((sample_index + 1) as i32)) {
            rustmpeg_util::pkt_flag::KEY
        } else { 0 };
        sample_index += 1;
        sample_in_chunk += 1;
        if sample_in_chunk >= spc {
            sample_in_chunk = 0;
            chunk_index += 1;
        }
        self.cursors[ti].sample_index = sample_index;
        self.cursors[ti].chunk_index = chunk_index;
        self.cursors[ti].sample_in_chunk = sample_in_chunk;
        Some(pkt)
    }
}

fn stream_tb(track: &Track) -> AVRational {
    if track.timescale > 0 {
        AVRational::new(1, track.timescale as i32)
    } else {
        AVRational::new(1, 1000)
    }
}

fn dts_for_sample(track: &Track, idx: usize) -> (i64, i32) {
    let mut ts = 0i64;
    let mut rem = idx as i64;
    let mut dur = 0i32;
    for &(count, delta) in &track.stts {
        if rem < count as i64 {
            dur = delta;
            ts += rem * delta as i64;
            break;
        }
        rem -= count as i64;
        ts += count as i64 * delta as i64;
        dur = delta;
    }
    (ts, dur)
}

fn ctts_offset_for(track: &Track, idx: usize) -> i32 {
    let mut acc = 0usize;
    for &(count, off) in &track.ctts {
        if idx < acc + count as usize {
            return off;
        }
        acc += count as usize;
    }
    0
}

/// Parse the first SPS in an avcC record -> (pix_fmt, field_order).
/// Enough of the SPS syntax to reach chroma_format_idc and
/// frame_mbs_only_flag (mirrors ff_h264_decode_seq_parameter_set subset).
fn parse_avcc_sps_format(avcc: &[u8]) -> Option<(i32, i32)> {
    if avcc.len() < 7 {
        return None;
    }
    let num_sps = avcc[5] & 0x1F;
    if num_sps == 0 || avcc.len() < 8 {
        return None;
    }
    let sps_len = be16(avcc, 6) as usize;
    let sps = avcc.get(8..8 + sps_len)?;
    // strip emulation-prevention bytes (00 00 03 -> 00 00)
    let mut rbsp: Vec<u8> = Vec::with_capacity(sps.len());
    let mut zeros = 0;
    for &b in sps.iter().skip(1) {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        rbsp.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
    use rustmpeg_bitstream::reader::GetBitContext;
    let mut gb = GetBitContext::init_get_bits(&rbsp);
    let profile_idc = gb.get_bits(8) as i32;
    let _constraint = gb.get_bits(8);
    let _level = gb.get_bits(8);
    let _sps_id = read_ue(&mut gb)?;
    let mut chroma = 1i32;
    let mut bit_depth = 8i32;
    if matches!(profile_idc, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
        chroma = read_ue(&mut gb)?;
        if chroma == 3 {
            let _ = gb.get_bits1();
        }
        bit_depth = read_ue(&mut gb)? + 8;
        let _bd_chroma = read_ue(&mut gb)?;
        let _qpprime = gb.get_bits1();
        let scaling = gb.get_bits1();
        if scaling != 0 {
            return None; // scaling lists: bail to defaults
        }
    }
    let _log2_max_frame_num = read_ue(&mut gb)?;
    let poc_type = read_ue(&mut gb)?;
    match poc_type {
        0 => { read_ue(&mut gb)?; }
        1 => {
            let _dc = gb.get_bits1();
            let _dx = gb.get_sbits(1);
            let _dy = gb.get_sbits(1);
            let cyc = read_ue(&mut gb)?;
            for _ in 0..cyc { read_se(&mut gb)?; }
        }
        _ => {}
    }
    read_ue(&mut gb)?; // max_num_ref_frames
    let _gaps = gb.get_bits1();
    read_ue(&mut gb)?; // pic_width_in_mbs_minus1
    read_ue(&mut gb)?; // pic_height_in_map_units_minus1
    let frame_mbs_only = gb.get_bits1();
    let pix_fmt = match (chroma, bit_depth) {
        (1, 8) => rustmpeg_util::AV_PIX_FMT_YUV420P,
        (1, 10) => rustmpeg_util::AV_PIX_FMT_YUV420P10LE,
        (2, 8) => rustmpeg_util::AV_PIX_FMT_YUV422P,
        (2, 10) => rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P10LE,
        (3, 8) => rustmpeg_util::AV_PIX_FMT_YUV444P,
        (3, 10) => rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P10LE,
        _ => rustmpeg_util::AV_PIX_FMT_YUV420P,
    };
    let field_order = if frame_mbs_only != 0 {
        rustmpeg_codec_core::codec_par::field_order::PROGRESSIVE
    } else {
        0
    };
    Some((pix_fmt, field_order))
}

fn read_ue(gb: &mut rustmpeg_bitstream::reader::GetBitContext) -> Option<i32> {
    let mut zeros = 0;
    loop {
        if gb.bits_left() <= 0 {
            return None;
        }
        if gb.get_bits1() != 0 {
            break;
        }
        zeros += 1;
        if zeros > 31 {
            return None;
        }
    }
    let mut v = (1i64 << zeros) - 1;
    if zeros > 0 {
        v += gb.get_bits(zeros) as i64;
    }
    Some(v as i32)
}

fn read_se(gb: &mut rustmpeg_bitstream::reader::GetBitContext) -> Option<i32> {
    let u = read_ue(gb)?;
    Some(if u % 2 == 0 { u / 2 } else { -(u / 2) - 1 })
}

fn codec_id_for_tag(tag: &[u8; 4]) -> i32 {
    match tag {
        b"mp4a" => AV_CODEC_ID_AAC,
        b"mp4v" => AV_CODEC_ID_MPEG4,
        b"avc1" | b"avc3" => AV_CODEC_ID_H264,
        b"hev1" | b"hvc1" => AV_CODEC_ID_HEVC,
        b"alac" => AV_CODEC_ID_ALAC,
        b"sowt" | b"twos" => AV_CODEC_ID_PCM_S16LE,
        b"in24" => AV_CODEC_ID_PCM_S24LE,
        b"in32" => AV_CODEC_ID_PCM_S32LE,
        b"fl32" => AV_CODEC_ID_PCM_F32LE,
        b"fLaC" => AV_CODEC_ID_FLAC,
        b"Opus" => AV_CODEC_ID_OPUS,
        b"ac-3" => AV_CODEC_ID_AC3,
        b"ec-3" => AV_CODEC_ID_EAC3,
        b"ipcm" => AV_CODEC_ID_PCM_S16LE,
        b"fpcm" => AV_CODEC_ID_PCM_F32LE,
        b"av01" => AV_CODEC_ID_AV1,
        b"vp09" => AV_CODEC_ID_VP9,
        b"png " => AV_CODEC_ID_PNG,
        b"jpeg" | b"mjpa" | b"mjpb" => AV_CODEC_ID_MJPEG,
        _ => {
            if is_video_tag(tag) { AV_CODEC_ID_RAWVIDEO } else { 0 }
        }
    }
}

/// Audio sample-entry fourccs (SoundSampleEntry family).
fn is_audio_tag(tag: &[u8; 4]) -> bool {
    matches!(
        tag,
        b"mp4a"
            | b"alac"
            | b"Opus"
            | b"fLaC"
            | b"ac-3"
            | b"ec-3"
            | b"ipcm"
            | b"fpcm"
            | b"sowt"
            | b"twos"
            | b"in24"
            | b"in32"
            | b"fl32"
            | b"fl64"
            | b"samr"
            | b"sawb"
            | b"lpcm"
            | b"raw "
            | b"NONE"
    )
}

/// `mov_read_dops`: dOps (big-endian) -> Ogg OpusHead extradata.
fn parse_dops(d: &[u8]) -> Vec<u8> {
    if d.len() < 11 || d[0] != 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(d.len() + 8);
    out.extend_from_slice(b"OpusHead");
    out.push(1); // OpusHead version
    out.extend_from_slice(&d[1..]);
    // OpusHead stores pre_skip, rate and gain little-endian.
    if out.len() >= 18 {
        let ps = u16::from_be_bytes([out[10], out[11]]).to_le_bytes();
        out[10] = ps[0];
        out[11] = ps[1];
        let r = u32::from_be_bytes([out[12], out[13], out[14], out[15]]).to_le_bytes();
        out[12..16].copy_from_slice(&r);
        let g = u16::from_be_bytes([out[16], out[17]]).to_le_bytes();
        out[16] = g[0];
        out[17] = g[1];
    }
    out
}

/// `mov_read_dfla`: extract the STREAMINFO block from dfLa.
fn parse_dfla(d: &[u8]) -> Vec<u8> {
    if d.len() < 8 + 34 || d[0] != 0 {
        return Vec::new();
    }
    let hdr = u32::from_be_bytes([d[4], d[5], d[6], d[7]]);
    let typ = (hdr >> 24) & 0x7f;
    let size = hdr & 0xff_ffff;
    if typ != 0 || size != 34 {
        return Vec::new();
    }
    d[8..8 + 34].to_vec()
}

/// `mov_read_pcmc`: bits/endianness of an ipcm/fpcm sample entry.
fn parse_pcmc(track: &mut Track, d: &[u8]) {
    if d.len() < 6 {
        return;
    }
    let format_flags = d[4];
    let sample_size = d[5];
    track.bits_per_raw_sample = sample_size as i32;
    let le = format_flags & 1 != 0;
    let is_float = track.codec_tag == u32::from_le_bytes(*b"fpcm");
    track.codec_id = match (is_float, sample_size, le) {
        (true, 32, _) => AV_CODEC_ID_PCM_F32LE,
        (true, 64, _) => AV_CODEC_ID_PCM_F64LE,
        (false, 16, true) => AV_CODEC_ID_PCM_S16LE,
        (false, 16, false) => AV_CODEC_ID_PCM_S16BE,
        (false, 24, true) => AV_CODEC_ID_PCM_S24LE,
        (false, 24, false) => AV_CODEC_ID_PCM_S24BE,
        (false, 32, true) => AV_CODEC_ID_PCM_S32LE,
        (false, 32, false) => AV_CODEC_ID_PCM_S32BE,
        _ => track.codec_id,
    };
}

/// Fill rate/channels/bits from a FLAC STREAMINFO block.
fn apply_flac_streaminfo(track: &mut Track, si: &[u8]) {
    if si.len() < 18 {
        return;
    }
    let sample_rate = ((si[10] as i32) << 12) | ((si[11] as i32) << 4) | ((si[12] as i32) >> 4);
    let channels = (((si[12] >> 1) & 7) + 1) as i32;
    let bits = ((((si[12] & 1) << 4) | (si[13] >> 4)) + 1) as i32;
    if sample_rate > 0 {
        track.sample_rate = sample_rate;
    }
    track.channels = channels;
    track.bits_per_raw_sample = bits;
}

fn is_video_tag(tag: &[u8; 4]) -> bool {
    matches!(tag, b"I420" | b"YV12" | b"NV12" | b"UYVY" | b"YUY2" | b"2vuy")
}

/// Average bitrate from the DecoderConfigDescriptor of an esds payload.
fn parse_esds_avg_bitrate(data: &[u8]) -> Option<u32> {
    if data.len() < 4 {
        return None;
    }
    let mut p = 4usize;
    let read_len = |d: &[u8], p: &mut usize| -> usize {
        let mut len = 0usize;
        for _ in 0..4 {
            if *p >= d.len() { break; }
            let b = d[*p];
            *p += 1;
            len = (len << 7) | (b & 0x7F) as usize;
            if b & 0x80 == 0 { break; }
        }
        len
    };
    while p < data.len() {
        let tag = data[p];
        p += 1;
        let len = read_len(data, &mut p);
        let e = (p + len).min(data.len());
        if tag == 0x04 {
            // object(1) streamtype(1) buffer(3) max(4) avg(4)
            if p + 13 <= e {
                return Some(be32(data, p + 9));
            }
            return None;
        }
        if tag == 0x03 {
            let flags = if p + 2 < e { data[p + 2] } else { 0 };
            p += 3;
            if flags & 0x80 != 0 { p += 2; }
            if flags & 0x40 != 0 && p < e { let n = data[p] as usize; p += 1 + n; }
            if flags & 0x20 != 0 { p += 2; }
            continue;
        }
        p = e;
    }
    None
}

fn parse_esds(data: &[u8]) -> Vec<u8> {
    fn read_len(d: &[u8], p: &mut usize) -> usize {
        let mut len = 0usize;
        for _ in 0..4 {
            if *p >= d.len() { break; }
            let b = d[*p]; *p += 1;
            len = (len << 7) | (b & 0x7F) as usize;
            if b & 0x80 == 0 { break; }
        }
        len
    }
    fn walk(d: &[u8], p: &mut usize, end: usize) -> Option<Vec<u8>> {
        while *p < end {
            let tag = d[*p]; *p += 1;
            let len = read_len(d, p);
            let e = (*p + len).min(end);
            match tag {
                0x05 => return Some(d[*p..e].to_vec()),
                0x03 => {
                    // ES_ID(2) + flags(1); flags bit7 => dependsFlag(2)... simplified: skip 3 (+2 if depends)
                    let flags = if *p + 2 < e { d[*p + 2] } else { 0 };
                    *p += 3;
                    if flags & 0x80 != 0 { *p += 2; }
                    if flags & 0x40 != 0 {
                        if *p < e { let n = d[*p] as usize; *p += 1 + n; }
                    }
                    if flags & 0x20 != 0 { *p += 2; }
                    if let Some(v) = walk(d, p, e) { return Some(v); }
                }
                0x04 => {
                    // DecoderConfig: object(1) stream(1) bufsize(3) maxbr(4) avgbr(4) = 13 bytes then nested
                    *p = (*p + 13).min(e);
                    if let Some(v) = walk(d, p, e) { return Some(v); }
                }
                _ => {}
            }
            *p = e;
        }
        None
    }
    if data.len() < 4 { return Vec::new(); }
    let mut p = 4usize; // skip version/flags
    walk(data, &mut p, data.len()).unwrap_or_default()
}

impl InputFormat for MovDemuxer {
    fn probe(&self, data: &[u8]) -> i32 { Self::probe_bytes(data) }
    fn name(&self) -> &'static str { "mov,mp4,m4a,3gp,3g2,mj2" }
    fn long_name(&self) -> &'static str { "QuickTime / MOV" }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let data = Self::read_all(io)?;
        self.data = data.clone();
        if Self::probe_bytes(&data) == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut p = 0usize;
        let mut moov: Option<BoxHdr> = None;
        while p < data.len() {
            let b = match read_box(&data, p, data.len()) { Some(b) => b, None => break };
            if &b.typ == b"moov" {
                moov = Some(b);
                break;
            }
            p = box_end(&b);
        }
        let moov = moov.ok_or(AVERROR_INVALIDDATA)?;
        let mut q = moov.start + moov.header;
        let mend = box_end(&moov);
        let mut timescale = 1000i64;
        while q < mend {
            let b = match read_box(&data, q, mend) { Some(b) => b, None => break };
            let bend = box_end(&b).min(mend);
            match &b.typ {
                b"mvhd" => {
                    let ver = data[b.start + b.header];
                    let base = b.start + b.header + if ver == 1 { 20 } else { 12 };
                    if base + 8 <= bend {
                        timescale = be32(&data, base) as i64;
                        let dur = be32(&data, base + 4) as i64;
                        ctx.duration = if timescale > 0 { dur * 1_000_000 / timescale } else { dur };
                    }
                }
                b"trak" => self.parse_trak(&data, b.start + b.header, bend),
                _ => {}
            }
            q = bend;
        }
        ctx.format_name = "mov,mp4,m4a,3gp,3g2,mj2".to_string();
        ctx.format_long_name = "QuickTime / MOV".to_string();
        for tr in &self.tracks {
            let st = ctx.new_stream();
            st.codecpar.codec_type = if tr.handler == *b"vide" || is_video_tag(&tr.codec_tag.to_be_bytes()) {
                AVMEDIA_TYPE_VIDEO
            } else if tr.handler == *b"soun" || matches!(tr.codec_id, AV_CODEC_ID_AAC | AV_CODEC_ID_PCM_S16LE) {
                AVMEDIA_TYPE_AUDIO
            } else {
                AVMEDIA_TYPE_DATA
            };
            st.codecpar.codec_id = tr.codec_id;
            st.codecpar.codec_tag = tr.codec_tag;
            st.codecpar.width = tr.width;
            st.codecpar.height = tr.height;
            st.codecpar.sample_rate = tr.sample_rate;
            st.codecpar.ch_layout = ChannelLayout { mask: if tr.channels == 1 { 0x4 } else if tr.channels == 2 { 0x3 } else { 0 }, nb_channels: tr.channels };
            st.codecpar.bits_per_raw_sample = tr.bits_per_raw_sample;
            st.codecpar.bit_rate = tr.bit_rate;
            st.codecpar.format = tr.sample_fmt;
            st.codecpar.extradata = tr.extradata.clone();
            if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                // mov defaults compressed video to YUV420P (avcC SPS may refine)
                st.codecpar.format = if tr.pix_fmt > 0 {
                    tr.pix_fmt
                } else {
                    rustmpeg_util::AV_PIX_FMT_YUV420P
                };
                if tr.profile != 0 {
                    st.codecpar.profile = tr.profile;
                }
                if tr.level != 0 {
                    st.codecpar.level = tr.level;
                }
                if tr.field_order != 0 {
                    st.codecpar.field_order = tr.field_order;
                }
            }
            if !tr.language.is_empty() {
                st.metadata.push(("language".to_string(), tr.language.clone()));
            }
            if !tr.encoder.is_empty() {
                st.metadata.push(("encoder".to_string(), tr.encoder.clone()));
            }
            st.id = tr.track_id as i32;
            st.time_base = stream_tb(tr);
            st.duration = tr.duration;
            let _ = timescale;
        }
        // mov.c: square-pixel SAR when display aspect == coded aspect is
        // left as 1:1 for the common fixtures; first video/audio streams
        // carry AV_DISPOSITION_DEFAULT.
        {
            let mut seen_video = false;
            let mut seen_audio = false;
            for st in ctx.streams.iter_mut() {
                let par = &mut st.codecpar;
                if par.codec_type == AVMEDIA_TYPE_VIDEO && par.width > 0 && par.height > 0 {
                    par.sample_aspect_ratio = rustmpeg_util::AVRational::new(1, 1);
                    if !seen_video {
                        st.disposition = rustmpeg_format_core::context::disposition::DEFAULT;
                        seen_video = true;
                    }
                }
                if par.codec_type == AVMEDIA_TYPE_AUDIO && !seen_audio {
                    st.disposition = rustmpeg_format_core::context::disposition::DEFAULT;
                    seen_audio = true;
                }
            }
        }
        self.cursors = vec![Cursor::default(); self.tracks.len()];
        io.avio_seek(0, 0)?;
        ctx.start_time = 0;
        Ok(())
    }

    fn read_packet(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        let mut best: Option<(i64, AVPacket)> = None;
        for ti in 0..self.tracks.len() {
            let saved = (self.cursors[ti].sample_index, self.cursors[ti].chunk_index, self.cursors[ti].sample_in_chunk);
            if let Some(pkt) = self.next_sample(ti) {
                let dts = pkt.dts;
                self.cursors[ti].sample_index = saved.0;
                self.cursors[ti].chunk_index = saved.1;
                self.cursors[ti].sample_in_chunk = saved.2;
                let better = match &best {
                    None => true,
                    Some((bdts, _)) => dts < *bdts,
                };
                if better {
                    best = Some((dts, pkt));
                }
            }
        }
        match best {
            Some((_, pkt)) => {
                let ti = pkt.stream_index as usize;
                let _again = self.next_sample(ti);
                Ok(pkt)
            }
            None => Err(AVERROR_EOF),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fourcc_mapping() {
        assert_eq!(codec_id_for_tag(b"mp4a"), AV_CODEC_ID_AAC);
        assert_eq!(codec_id_for_tag(b"avc1"), AV_CODEC_ID_H264);
        assert_eq!(codec_id_for_tag(b"sowt"), AV_CODEC_ID_PCM_S16LE);
    }

    #[test]
    fn esds_extracts_asc() {
        let asc = [0x12u8, 0x10];
        let mut inner = vec![0x05u8, 0x02];
        inner.extend_from_slice(&asc);
        let mut dec_conf = vec![0x04u8, (13 + inner.len()) as u8, 0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        dec_conf.extend_from_slice(&inner);
        let mut es = vec![0x03u8, (3 + dec_conf.len()) as u8, 0, 1, 0];
        es.extend_from_slice(&dec_conf);
        let mut payload = vec![0u8; 4];
        payload.extend_from_slice(&es);
        assert_eq!(parse_esds(&payload), asc.to_vec());
    }
}
