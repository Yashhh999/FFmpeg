//! Vorbis-in-Ogg parsing (`libavformat/oggparsevorbis.c`) and the Vorbis
//! packet duration parser (`libavcodec/vorbis_parser.c`).

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_VORBIS};
use rustmpeg_format_core::context::{AVFormatContext, AVStream};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AV_NOPTS_VALUE};

use crate::codecs::CodecPrivate;
use crate::demux::{OggDemuxer, OggStream, OGG_FLAG_EOS};
use crate::vorbiscomment;

/// `VORBIS_FLAG_HEADER`.
pub const VORBIS_FLAG_HEADER: i32 = 0x0001;
/// `VORBIS_FLAG_COMMENT`.
pub const VORBIS_FLAG_COMMENT: i32 = 0x0002;
/// `VORBIS_FLAG_SETUP`.
pub const VORBIS_FLAG_SETUP: i32 = 0x0004;

/// Per-stream Vorbis private state (`struct oggvorbis_private` + parser).
#[derive(Debug, Clone)]
pub struct VorbisPrivate {
    pub len: [u32; 3],
    pub packet: [Option<Vec<u8>>; 3],
    pub vp: Option<VorbisParseContext>,
    pub header: Option<Vec<u8>>,
    pub header_size: usize,
    pub comment: Option<Vec<u8>>,
    pub comment_size: usize,
    pub setup: Option<Vec<u8>>,
    pub setup_size: usize,
    pub bos_page_pos: i64,
    pub ts_offset: i32,
    pub last_page_granule: u64,
    pub eos_page_duration: i32,
}

impl Default for VorbisPrivate {
    fn default() -> Self {
        Self {
            len: [0; 3],
            packet: [None, None, None],
            vp: None,
            header: None,
            header_size: 0,
            comment: None,
            comment_size: 0,
            setup: None,
            setup_size: 0,
            bos_page_pos: -1,
            ts_offset: 0,
            last_page_granule: 0,
            eos_page_duration: 0,
        }
    }
}

/// `struct AVVorbisParseContext`.
#[derive(Debug, Clone)]
pub struct VorbisParseContext {
    pub valid_extradata: bool,
    pub blocksize: [i32; 2],
    pub previous_blocksize: i32,
    pub mode_blocksize: [i32; 64],
    pub mode_count: i32,
    pub mode_mask: i32,
    pub prev_mask: i32,
}

/// MSB-first bit reader (FFmpeg `get_bits`).
struct BitReader<'a> {
    buf: &'a [u8],
    bitpos: usize,
}

impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, bitpos: 0 }
    }

    fn left(&self) -> usize {
        self.buf.len() * 8 - self.bitpos
    }

    fn get_bits1(&mut self) -> u32 {
        let v = if self.bitpos < self.buf.len() * 8 {
            u32::from((self.buf[self.bitpos >> 3] >> (7 - (self.bitpos & 7))) & 1)
        } else {
            0
        };
        self.bitpos += 1;
        v
    }

    fn get_bits(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.get_bits1();
        }
        v
    }

    fn skip_bits(&mut self, n: usize) {
        self.bitpos += n;
    }
}

fn av_log2_u32(v: u32) -> u32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros()
    }
}

impl VorbisParseContext {
    /// `ff_vorbis_parse_init` / `av_vorbis_parse_init`.
    #[must_use]
    pub fn init(extradata: &[u8]) -> Option<Self> {
        let (headers, lens) = split_xiph_headers(extradata, 30)?;
        let mut s = Self {
            valid_extradata: false,
            blocksize: [0; 2],
            previous_blocksize: 0,
            mode_blocksize: [0; 64],
            mode_count: 0,
            mode_mask: 0,
            prev_mask: 0,
        };
        s.parse_id_header(headers[0], lens[0]).ok()?;
        s.parse_setup_header(headers[2], lens[2]).ok()?;
        s.valid_extradata = true;
        s.previous_blocksize = s.blocksize[s.mode_blocksize[0] as usize];
        Some(s)
    }

    fn parse_id_header(&mut self, buf: &[u8], size: usize) -> Result<(), i32> {
        if size < 30 {
            return Err(AVERROR_INVALIDDATA);
        }
        let buf = &buf[..size];
        if buf[0] != 1 || &buf[1..7] != b"vorbis" {
            return Err(AVERROR_INVALIDDATA);
        }
        if buf[29] & 0x1 == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.blocksize[0] = 1 << (buf[28] & 0xF);
        self.blocksize[1] = 1 << (buf[28] >> 4);
        Ok(())
    }

    fn parse_setup_header(&mut self, buf: &[u8], size: usize) -> Result<(), i32> {
        if size < 7 {
            return Err(AVERROR_INVALIDDATA);
        }
        let buf = &buf[..size];
        if buf[0] != 5 || &buf[1..7] != b"vorbis" {
            return Err(AVERROR_INVALIDDATA);
        }
        let rev_buf: Vec<u8> = buf.iter().rev().copied().collect();

        let mut gb = BitReader::new(&rev_buf);
        let mut got_framing_bit = 0usize;
        while gb.left() > 97 {
            if gb.get_bits1() != 0 {
                got_framing_bit = gb.bitpos;
                break;
            }
        }
        if got_framing_bit == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut mode_count = 0i32;
        let mut got_mode_header = false;
        let mut last_mode_count = 0i32;
        while gb.left() >= 97 {
            if gb.get_bits(8) > 63 || gb.get_bits(16) != 0 || gb.get_bits(16) != 0 {
                break;
            }
            gb.skip_bits(1);
            mode_count += 1;
            if mode_count > 64 {
                break;
            }
            let mut gb0 = BitReader {
                buf: gb.buf,
                bitpos: gb.bitpos,
            };
            if gb0.get_bits(6) + 1 == mode_count as u32 {
                got_mode_header = true;
                last_mode_count = mode_count;
            }
        }
        if !got_mode_header || last_mode_count > 63 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.mode_count = last_mode_count;
        self.mode_mask = ((1 << (av_log2_u32(last_mode_count as u32 - 1) + 1)) - 1) << 1;
        self.prev_mask = (self.mode_mask | 0x1) + 1;

        let mut gb = BitReader::new(&rev_buf);
        gb.skip_bits(got_framing_bit);
        for i in (0..last_mode_count as usize).rev() {
            gb.skip_bits(40);
            self.mode_blocksize[i] = gb.get_bits1() as i32;
        }
        Ok(())
    }

    /// `av_vorbis_parse_frame_flags`.
    pub fn parse_frame_flags(&mut self, buf: &[u8], flags: Option<&mut i32>) -> i32 {
        let mut duration = 0;
        if self.valid_extradata && !buf.is_empty() {
            let mut previous_blocksize = self.previous_blocksize;
            if buf[0] & 1 != 0 {
                let Some(fl) = flags else {
                    return AVERROR_INVALIDDATA;
                };
                match buf[0] {
                    1 => *fl |= VORBIS_FLAG_HEADER,
                    3 => *fl |= VORBIS_FLAG_COMMENT,
                    5 => *fl |= VORBIS_FLAG_SETUP,
                    _ => {}
                }
                return 0;
            }
            let mode = if self.mode_count == 1 {
                0
            } else {
                ((i32::from(buf[0]) & self.mode_mask) >> 1) as usize
            };
            if mode >= self.mode_count as usize {
                return AVERROR_INVALIDDATA;
            }
            if self.mode_blocksize[mode] != 0 {
                let flag = usize::from((i32::from(buf[0]) & self.prev_mask) != 0);
                previous_blocksize = self.blocksize[flag];
            }
            let current_blocksize = self.blocksize[self.mode_blocksize[mode] as usize];
            duration = (previous_blocksize + current_blocksize) >> 2;
            self.previous_blocksize = current_blocksize;
        }
        duration
    }

    /// `av_vorbis_parse_reset`.
    pub fn reset(&mut self) {
        if self.valid_extradata {
            self.previous_blocksize = self.blocksize[0];
        }
    }
}

fn read_le32(buf: &[u8]) -> u32 {
    u32::from_le_bytes(buf[..4].try_into().unwrap())
}

/// `avpriv_split_xiph_headers`.
#[must_use]
pub fn split_xiph_headers(extradata: &[u8], first_header_size: usize) -> Option<([&[u8]; 3], [usize; 3])> {
    let mut start: [&[u8]; 3] = [&[], &[], &[]];
    let mut len = [0usize; 3];
    if extradata.len() >= 6 && u16::from_be_bytes([extradata[0], extradata[1]]) as usize == first_header_size {
        let mut p = 0usize;
        let mut overall_len = 6usize;
        for i in 0..3 {
            len[i] = u16::from_be_bytes([extradata[p], extradata[p + 1]]) as usize;
            p += 2;
            if p + len[i] > extradata.len() {
                return None;
            }
            start[i] = &extradata[p..p + len[i]];
            p += len[i];
            if overall_len > extradata.len() - len[i] {
                return None;
            }
            overall_len += len[i];
        }
    } else if extradata.len() >= 3 && extradata[0] == 2 {
        let mut p = 1usize;
        let mut overall_len = 3usize;
        for i in 0..2 {
            len[i] = 0;
            while overall_len < extradata.len() && extradata[p] == 0xff {
                len[i] += 0xff;
                overall_len += 0xff + 1;
                p += 1;
            }
            if p >= extradata.len() {
                return None;
            }
            len[i] += extradata[p] as usize;
            overall_len += extradata[p] as usize;
            if overall_len > extradata.len() {
                return None;
            }
            p += 1;
        }
        len[2] = extradata.len() - overall_len;
        start[0] = &extradata[p..];
        start[1] = &extradata[p + len[0]..];
        start[2] = &extradata[p + len[0] + len[1]..];
    } else {
        return None;
    }
    Some((start, len))
}

fn xiph_lacing(dst: &mut [u8], val: u32) -> usize {
    let mut v = val;
    let mut n = 0usize;
    while v >= 255 {
        dst[n] = 255;
        n += 1;
        v -= 255;
    }
    dst[n] = v as u8;
    n + 1
}

/// `fixup_vorbis_headers`: build the Xiph-laced extradata.
fn fixup_vorbis_headers(pdata: &mut VorbisPrivate) -> Result<Vec<u8>, i32> {
    let total: u64 = u64::from(pdata.len[0]) + u64::from(pdata.len[1]) + u64::from(pdata.len[2]);
    if total + total / 255 + 64 > i32::MAX as u64 {
        return Err(AVERROR_INVALIDDATA);
    }
    let len = total as usize;
    let buf_len = len + len / 255 + 64;
    let mut out = vec![0u8; buf_len];
    out[0] = 2;
    let mut offset = 1usize;
    offset += xiph_lacing(&mut out[offset..], pdata.len[0]);
    offset += xiph_lacing(&mut out[offset..], pdata.len[1]);
    for i in 0..3 {
        let n = pdata.len[i] as usize;
        let pkt = pdata.packet[i].take().ok_or(AVERROR_INVALIDDATA)?;
        out[offset..offset + n].copy_from_slice(&pkt[..n]);
        offset += n;
    }
    out.truncate(offset);
    Ok(out)
}

/// `vorbis_parse_header` (identification header).
fn vorbis_parse_header(st: &mut AVStream, packet: &[u8]) -> Result<i32, i32> {
    if packet.len() != 30 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut p = 7usize;
    if read_le32(&packet[p..]) != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    p += 4;
    let channels = i32::from(packet[p]);
    p += 1;
    if st.codecpar.ch_layout.nb_channels != 0 && channels != st.codecpar.ch_layout.nb_channels {
        return Err(AVERROR_PATCHWELCOME);
    }
    st.codecpar.ch_layout.nb_channels = channels;
    let srate = read_le32(&packet[p..]) as i32;
    p += 4;
    p += 4; // maximum bitrate
    // bytestream_get_le32 returns unsigned int; C widens it to int64_t.
    st.codecpar.bit_rate = i64::from(read_le32(&packet[p..]));
    p += 4;
    p += 4; // minimum bitrate
    let blocksize = packet[p];
    p += 1;
    let bs0 = blocksize & 15;
    let bs1 = blocksize >> 4;
    if bs0 > bs1 || bs0 < 6 || bs1 > 13 {
        return Err(AVERROR_INVALIDDATA);
    }
    if packet[p] != 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_VORBIS;
    if srate > 0 {
        if st.codecpar.sample_rate != 0 && srate != st.codecpar.sample_rate {
            return Err(AVERROR_PATCHWELCOME);
        }
        st.codecpar.sample_rate = srate;
        st.time_base = rustmpeg_util::AVRational::new(1, srate);
    }
    Ok(1)
}

/// Pack `AVDictionary`-style metadata into the binary form used by
/// `AV_PKT_DATA_STRINGS_METADATA` (key\0value\0 pairs).
#[must_use]
pub fn pack_dictionary(meta: &[(String, String)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (k, v) in meta {
        out.extend_from_slice(k.as_bytes());
        out.push(0);
        out.extend_from_slice(v.as_bytes());
        out.push(0);
    }
    out
}

/// `ff_vorbis_update_metadata`: reparse the comment packet, replace stream
/// metadata and queue the packed dictionary for the next packet.
pub fn update_metadata(os: &mut OggStream, st: &mut AVStream) -> i32 {
    if os.psize <= 8 {
        return 0;
    }
    let start = os.pstart + 7;
    let size = os.psize - 8;
    update_metadata_range(os, st, start, size)
}

/// `ff_vorbis_update_metadata` over an explicit buffer range.
pub fn update_metadata_range(
    os: &mut OggStream,
    st: &mut AVStream,
    start: usize,
    size: usize,
) -> i32 {
    let buf = os.buf[start..start + size].to_vec();
    st.metadata.clear();
    match vorbiscomment::parse_comment(&buf, &mut st.metadata) {
        Err(e) => e,
        Ok(updates) => {
            let packed = pack_dictionary(&st.metadata);
            os.new_metadata_size = if st.metadata.is_empty() { 0 } else { packed.len() };
            os.new_metadata = Some(packed);
            updates
        }
    }
}

/// `ff_vorbis_stream_comment`.
pub fn stream_comment(st: &mut AVStream, buf: &[u8]) -> i32 {
    match vorbiscomment::parse_comment(buf, &mut st.metadata) {
        Ok(updates) => updates,
        Err(e) => e,
    }
}

/// `vorbis_header` (`ogg_codec.header`).
pub fn vorbis_header(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    let os = &mut d.streams[idx];
    let st = &mut ctx.streams[idx];

    if os.private.is_none() {
        os.private = Some(CodecPrivate::Vorbis(VorbisPrivate::default()));
    }
    let CodecPrivate::Vorbis(pdata) = os.private.as_mut().unwrap() else {
        return Err(AVERROR_INVALIDDATA);
    };
    pdata.bos_page_pos = -1;

    let pkt_type = os.buf[os.pstart] as i32;
    if pkt_type & 1 == 0 {
        return if pdata.vp.is_some() { Ok(0) } else { Err(AVERROR_INVALIDDATA) };
    }
    if pkt_type > 5 {
        return Ok(1);
    }
    if os.psize < 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    if pdata.packet[(pkt_type >> 1) as usize].is_some() {
        return Err(AVERROR_INVALIDDATA);
    }
    if (pkt_type > 1 && pdata.packet[0].is_none()) || (pkt_type > 3 && pdata.packet[1].is_none()) {
        return if pdata.vp.is_some() { Ok(0) } else { Err(AVERROR_INVALIDDATA) };
    }

    pdata.len[(pkt_type >> 1) as usize] = os.psize as u32;
    pdata.packet[(pkt_type >> 1) as usize] =
        Some(os.buf[os.pstart..os.pstart + os.psize].to_vec());

    if pkt_type == 1 {
        return vorbis_parse_header(st, &os.buf[os.pstart..os.pstart + os.psize]);
    }

    if pkt_type == 3 {
        let updated = update_metadata(os, st) >= 0;
        let psize = os.psize;
        let CodecPrivate::Vorbis(pdata) = os.private.as_mut().unwrap() else {
            return Err(AVERROR_INVALIDDATA);
        };
        if updated && pdata.len[1] > 10 {
            let new_len = 7 + 4 + read_le32(&pdata.packet[1].as_ref().unwrap()[7..]) as usize + 4 + 1;
            if new_len >= 16 && new_len < psize {
                let c = pdata.packet[1].as_mut().unwrap();
                for b in &mut c[new_len - 5..new_len - 1] {
                    *b = 0;
                }
                c[new_len - 1] = 1;
                pdata.len[1] = new_len as u32;
            }
        }
    } else {
        if pdata.vp.is_some() {
            return Err(AVERROR_INVALIDDATA);
        }
        let extradata = fixup_vorbis_headers(pdata)?;
        pdata.vp = VorbisParseContext::init(&extradata);
        st.codecpar.extradata = extradata;
        if pdata.vp.is_none() {
            st.codecpar.extradata.clear();
            return Err(-1); // AVERROR_UNKNOWN
        }
    }

    Ok(1)
}

/// `vorbis_packet` (`ogg_codec.packet`).
pub fn vorbis_packet(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    if d.streams[idx].psize == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    {
        let os = &d.streams[idx];
        let Some(CodecPrivate::Vorbis(pdata)) = &os.private else {
            return Err(AVERROR_INVALIDDATA);
        };
        if pdata.vp.is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    let mut flags = 0i32;
    let bos;
    {
        let os = &mut d.streams[idx];
        let st = &mut ctx.streams[idx];
        let CodecPrivate::Vorbis(pdata) = os.private.as_mut().unwrap() else {
            return Err(AVERROR_INVALIDDATA);
        };

        if pdata.bos_page_pos < 0 {
            pdata.bos_page_pos = os.page_pos;
        }
        bos = os.page_start != 0 && os.page_pos == pdata.bos_page_pos;

        if bos || (os.page_start != 0 && os.lastpts == AV_NOPTS_VALUE) {
            pdata.vp.as_mut().unwrap().reset();
        }
        if bos {
            pdata.last_page_granule = 0;
        }

        let duration = pdata.vp.as_mut().unwrap().parse_frame_flags(
            &os.buf[os.pstart..os.pstart + os.psize],
            Some(&mut flags),
        );
        if duration < 0 {
            os.pflags |= rustmpeg_util::pkt_flag::CORRUPT;
            return Ok(0);
        }
        os.pduration = duration;

        if pdata.ts_offset == 0 {
            pdata.ts_offset = os.pduration;
        }

        if bos {
            if os.lastpts != AV_NOPTS_VALUE {
                if st.start_time == AV_NOPTS_VALUE {
                    st.start_time = os.lastpts;
                    if st.duration != AV_NOPTS_VALUE {
                        st.duration -= st.start_time;
                    }
                }
                os.lastpts -= i64::from(pdata.ts_offset);
            }
            if os.lastdts != AV_NOPTS_VALUE {
                os.lastdts -= i64::from(pdata.ts_offset);
            }
        } else if os.page_start != 0
            && os.lastpts == AV_NOPTS_VALUE
            && os.flags & OGG_FLAG_EOS == 0
            && (os.granule as i64) >= 0
        {
            let mut page_duration = i64::from(os.pduration);
            let mut last_pkt = os.pstart + os.psize;
            let mut next_pkt = last_pkt;
            let mut seg = os.segp;
            while seg < os.nsegs {
                next_pkt += os.segments[seg as usize] as usize;
                if os.segments[seg as usize] < 255 && next_pkt != last_pkt {
                    let mut pkt_flags = 0;
                    let d2 = pdata.vp.as_mut().unwrap().parse_frame_flags(
                        &os.buf[last_pkt..next_pkt],
                        Some(&mut pkt_flags),
                    );
                    if d2 < 0 {
                        page_duration = os.granule as i64;
                        break;
                    }
                    page_duration += i64::from(d2);
                    last_pkt = next_pkt;
                }
                seg += 1;
            }
            let _ = pdata.vp.as_mut().unwrap().parse_frame_flags(
                &os.buf[os.pstart..os.pstart + os.psize],
                Some(&mut flags),
            );
            os.lastpts = os.granule.wrapping_sub(page_duration as u64) as i64;
            os.lastdts = os.lastpts;
        }

        if os.granule == 0 && os.pduration != 0 {
            os.lastpts = AV_NOPTS_VALUE;
            os.lastdts = AV_NOPTS_VALUE;
        }

        if os.flags & OGG_FLAG_EOS != 0 {
            if os.page_start != 0 {
                pdata.eos_page_duration = 0;
            }
            if os.segp != os.nsegs {
                pdata.eos_page_duration = pdata.eos_page_duration.wrapping_add(os.pduration);
            } else {
                // C mixes int and uint64_t here, then stores into int64_t.
                let page_diff = os.granule.wrapping_sub(pdata.last_page_granule);
                let skip = i64::from(pdata.eos_page_duration)
                    .wrapping_add(i64::from(os.pduration))
                    .wrapping_sub(page_diff as i64);
                if skip > 0 {
                    os.end_trimming = skip as i32;
                }
            }
        } else {
            pdata.last_page_granule = os.granule;
        }
    }

    let mut skip_packet = 0i32;
    if flags & VORBIS_FLAG_HEADER != 0 {
        let os = &mut d.streams[idx];
        let st = &mut ctx.streams[idx];
        vorbis_parse_header(st, &os.buf[os.pstart..os.pstart + os.psize])?;
        let CodecPrivate::Vorbis(pdata) = os.private.as_mut().unwrap() else {
            return Err(AVERROR_INVALIDDATA);
        };
        pdata.header = Some(os.buf[os.pstart..os.pstart + os.psize].to_vec());
        pdata.header_size = os.psize;
        skip_packet = 1;
    }

    if flags & VORBIS_FLAG_COMMENT != 0 {
        let ret = update_metadata(&mut d.streams[idx], &mut ctx.streams[idx]);
        if ret < 0 {
            return Err(ret);
        }
        let os = &mut d.streams[idx];
        let CodecPrivate::Vorbis(pdata) = os.private.as_mut().unwrap() else {
            return Err(AVERROR_INVALIDDATA);
        };
        pdata.comment = Some(os.buf[os.pstart..os.pstart + os.psize].to_vec());
        pdata.comment_size = os.psize;
        skip_packet = 1;
    }

    if flags & VORBIS_FLAG_SETUP != 0 {
        let os = &mut d.streams[idx];
        let CodecPrivate::Vorbis(pdata) = os.private.as_mut().unwrap() else {
            return Err(AVERROR_INVALIDDATA);
        };
        pdata.setup = Some(os.buf[os.pstart..os.pstart + os.psize].to_vec());
        pdata.setup_size = os.psize;
        skip_packet = 1;
    }

    // All three headers of a chained stream collected: build new extradata.
    {
        let os = &mut d.streams[idx];
        let CodecPrivate::Vorbis(pdata) = os.private.as_mut().unwrap() else {
            return Err(AVERROR_INVALIDDATA);
        };
        if pdata.header.is_some() && pdata.comment.is_some() && pdata.setup.is_some() {
            let new_extradata_size =
                pdata.header_size + pdata.comment_size + pdata.setup_size + 6;
            let mut ext = Vec::with_capacity(new_extradata_size);
            for (data, size) in [
                (&pdata.header, pdata.header_size),
                (&pdata.comment, pdata.comment_size),
                (&pdata.setup, pdata.setup_size),
            ] {
                ext.extend_from_slice(&(size as u16).to_be_bytes());
                ext.extend_from_slice(data.as_ref().unwrap());
            }
            os.new_extradata = Some(ext);
            os.new_extradata_size = new_extradata_size;

            pdata.header = None;
            pdata.header_size = 0;
            pdata.comment = None;
            pdata.comment_size = 0;
            pdata.setup = None;
            pdata.setup_size = 0;

            pdata.vp = VorbisParseContext::init(os.new_extradata.as_ref().unwrap());
            if pdata.vp.is_none() {
                return Err(AVERROR_INVALIDDATA);
            }
            pdata.bos_page_pos = -1;
        }
    }

    Ok(skip_packet)
}
