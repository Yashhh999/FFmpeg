//! FLAC demuxer — container side of `libavformat/flacdec.c`:
//! `fLaC` marker + metadata blocks (STREAMINFO → extradata), audio
//! frames as packets. Frame boundaries are found by walking the frame
//! bits exactly as the decoder consumes them (header, subframe
//! warmup/coefficients, Rice residuals, CRC-16 footer) without
//! materializing samples; this mirrors upstream's
//! `ff_flac_parse_file`-style sync search closely enough that packet
//! sizes/pts match `ffprobe -show_packets` on conforming files.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_util::{pkt_flag, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE};

#[derive(Debug, Clone, Default)]
pub struct FlacStreamInfo {
    pub sample_rate: i32,
    pub channels: i32,
    pub bps: i32,
    pub total_samples: i64,
}

/// Parse the 34-byte STREAMINFO body (same bit layout as the decoder's
/// `ff_flac_parse_streaminfo` core: 20b sr, 3b ch-1, 4b bps-1, 36b total).
pub fn parse_streaminfo_body(d: &[u8]) -> Option<FlacStreamInfo> {
    if d.len() < 34 {
        return None;
    }
    let v = |o: usize| d[o] as u32;
    Some(FlacStreamInfo {
        sample_rate: ((v(10) << 12) | (v(11) << 4) | (v(12) >> 4)) as i32,
        channels: (((v(12) >> 1) & 0x7) + 1) as i32,
        bps: ((((v(12) & 0x1) << 4) | (v(13) >> 4)) + 1) as i32,
        total_samples: (((v(13) & 0x0F) as i64) << 32)
            | ((v(14) as i64) << 24)
            | ((v(15) as i64) << 16)
            | ((v(16) as i64) << 8)
            | v(17) as i64,
    })
}

#[derive(Debug)]
pub struct FlacDemuxer {
    data: Vec<u8>,
    pos: usize,
    info: Option<FlacStreamInfo>,
    /// STREAMINFO 34-byte body (codecpar extradata convention of our decoder:
    /// upstream stores "fLaC"+blockhdr+body (42B); our decoder's `open`
    /// expects the bare body, so we expose the bare body here).
    streaminfo_body: Vec<u8>,
    next_pts: i64,
    started: bool,
    /// `AVFormatContext.error_recognition` (picture block error handling).
    pub error_recognition: i32,
    /// `AVFormatContext.strict_std_compliance` (picture truncation workaround).
    pub strict_std_compliance: i32,
}

impl Default for FlacDemuxer {
    fn default() -> Self {
        Self {
            data: Vec::new(),
            pos: 0,
            info: None,
            streaminfo_body: Vec::new(),
            next_pts: 0,
            started: false,
            error_recognition: crate::picture::AV_EF_CRCCHECK,
            strict_std_compliance: crate::picture::FF_COMPLIANCE_NORMAL,
        }
    }
}

impl FlacDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Probe score mirroring `flac_probe`: `fLaC` magic with a STREAMINFO
    /// block header (type 0, size 34) scores AVPROBE_SCORE_MAX; a bare
    /// frame sync scores lower (50).
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() >= 12 && &data[0..4] == b"fLaC" {
            let typ = data[4] & 0x7F;
            let size = ((data[5] as usize) << 16) | ((data[6] as usize) << 8) | data[7] as usize;
            if typ == 0 && size == 34usize {
                return 100;
            }
            return 50;
        }
        if data.len() >= 2 && data[0] == 0xFF && (data[1] & 0xFE) == 0xF8 {
            return 50;
        }
        0
    }

    fn load_all(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut buf = vec![0u8; 8192];
        loop {
            match io.avio_read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    self.data.extend_from_slice(&buf[..n]);
                    if n < buf.len() {
                        break;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Skip `fLaC` metadata blocks; capture the first STREAMINFO and the
    /// offsets of picture blocks (parsed once the audio stream exists).
    /// Returns the offset of the first audio frame.
    fn skip_metadata(&mut self) -> Result<(usize, Vec<(usize, usize)>), i32> {
        let mut pictures = Vec::new();
        let d = &self.data;
        if d.len() < 4 || &d[0..4] != b"fLaC" {
            return Ok((0, pictures));
        }
        let mut pos = 4usize;
        loop {
            if pos + 4 > d.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let last = d[pos] & 0x80 != 0;
            let typ = d[pos] & 0x7F;
            let size = ((d[pos + 1] as usize) << 16) | ((d[pos + 2] as usize) << 8) | d[pos + 3] as usize;
            let body = pos + 4;
            if body + size > d.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            if typ == 0 && size >= 34 && self.info.is_none() {
                let b = &d[body..body + 34];
                self.info = parse_streaminfo_body(b);
                self.streaminfo_body = b.to_vec();
            } else if typ == 6 {
                // METADATA_BLOCK_PICTURE, parsed after the audio stream is
                // created so stream indices match upstream (audio first).
                pictures.push((body, size));
            }
            pos = body + size;
            if last {
                break;
            }
        }
        Ok((pos, pictures))
    }
}

impl InputFormat for FlacDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }
    fn name(&self) -> &'static str {
        "flac"
    }
    fn long_name(&self) -> &'static str {
        "raw FLAC"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.load_all(io)?;
        if self.data.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let (first_frame_off, pictures) = self.skip_metadata()?;
        self.pos = first_frame_off;

        // Stream parameters: STREAMINFO if present, else first frame header.
        let (mut sr, mut ch, mut bps) = match &self.info {
            Some(i) => (i.sample_rate, i.channels, i.bps),
            None => (0, 0, 0),
        };
        if self.info.is_none() {
            if let Some(fh) = peek_frame_header(&self.data[self.pos..]) {
                sr = fh.sample_rate;
                ch = fh.channels;
                bps = fh.bps;
            }
        }
        if sr <= 0 || ch <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let st = ctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_FLAC;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.sample_rate = sr;
        st.codecpar.ch_layout.nb_channels = ch;
        st.codecpar.ch_layout.mask = default_mask(ch);
        st.codecpar.bits_per_raw_sample = bps;
        st.codecpar.bits_per_coded_sample = bps;
        st.codecpar.format = if bps <= 16 {
            rustmpeg_util::AV_SAMPLE_FMT_S16P
        } else {
            rustmpeg_util::AV_SAMPLE_FMT_S32P
        };
        st.codecpar.extradata = self.streaminfo_body.clone();
        st.time_base = rustmpeg_util::AVRational::new(1, sr);
        st.start_time = 0;
        if let Some(i) = &self.info {
            if i.total_samples > 0 {
                st.duration = i.total_samples;
                ctx.duration = i.total_samples * 1_000_000 / sr as i64;
            }
        }
        // METADATA_BLOCK_PICTURE blocks become attached-pic streams (audio
        // stream index 0 first, like upstream's stream creation order).
        let pic_opts = crate::picture::PictureParseOptions {
            error_recognition: self.error_recognition,
            truncate_workaround: true,
            strict_std_compliance: self.strict_std_compliance,
        };
        for (off, size) in pictures {
            crate::picture::parse_picture_with_options(ctx, &self.data[off..], size, pic_opts)?;
        }
        ctx.format_name = "flac".to_string();
        ctx.start_time = 0;
        self.started = true;
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        if !self.started {
            return Err(AVERROR_INVALIDDATA);
        }
        // sync-scan to next frame (tolerates padding between frames)
        let mut start = self.pos;
        loop {
            if start + 2 > self.data.len() {
                return Err(AVERROR_EOF);
            }
            if self.data[start] == 0xFF && (self.data[start + 1] & 0xFE) == 0xF8 {
                break;
            }
            start += 1;
        }
        let (info_bps, info_sr) = match &self.info {
            Some(i) => (i.bps, i.sample_rate),
            None => (0, 0),
        };
        let (len, blocksize) = frame_len(&self.data[start..], info_bps, info_sr).ok_or(AVERROR_INVALIDDATA)?;
        if len == 0 || start + len > self.data.len() {
            return Err(AVERROR_EOF);
        }
        let mut pkt = AVPacket::new(&self.data[start..start + len]);
        pkt.stream_index = 0;
        pkt.pts = self.next_pts;
        pkt.dts = self.next_pts;
        pkt.duration = blocksize;
        pkt.pos = start as i64;
        pkt.flags = pkt_flag::KEY;
        if let Some(st) = ctx.streams.first_mut() {
            pkt.time_base = st.time_base;
        }
        self.next_pts += blocksize;
        self.pos = start + len;
        Ok(pkt)
    }
}

fn default_mask(ch: i32) -> u64 {
    match ch {
        1 => 0x4,
        2 => 0x3,
        3 => 0x7,
        4 => 0x33,
        5 => 0x37,
        6 => 0x3F,
        7 => 0x13F,
        8 => 0x63F,
        _ => 0,
    }
}

/// Header-only peek (for raw streams without STREAMINFO).
pub struct FrameHeader {
    pub blocksize: i64,
    pub sample_rate: i32,
    pub channels: i32,
    pub ch_mode: i32,
    pub bps: i32,
}

fn read_utf8_number(gb: &mut GetBitContext) -> Result<i64, i32> {
    // Literal GET_UTF8 (libavutil/common.h)
    let mut val = gb.get_bits(8);
    let mut top = (val & 128) >> 1;
    if (val & 0xC0) == 0x80 || val >= 0xFE {
        return Err(AVERROR_INVALIDDATA);
    }
    while val & top != 0 {
        let tmp = (gb.get_bits(8) as u32).wrapping_sub(128);
        if tmp >> 6 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        val = (val << 6).wrapping_add(tmp);
        top <<= 5;
    }
    Ok((val & ((top << 1).wrapping_sub(1))) as i64)
}

const BPS_TABLE: [i32; 8] = [0, 8, 12, 0, 16, 20, 24, 32];

fn parse_header(gb: &mut GetBitContext, info_bps: i32, info_sr: i32, info_ch: i32) -> Result<FrameHeader, i32> {
    if gb.get_bits(15) & 0x7FFF != 0x7FFC {
        return Err(AVERROR_INVALIDDATA);
    }
    let _var = gb.get_bits1();
    let bs_code = gb.get_bits(4) as i32;
    let sr_code = gb.get_bits(4) as i32;
    let ch_assign = gb.get_bits(4) as i32;
    let (channels, ch_mode) = if ch_assign < 8 {
        (ch_assign + 1, 0)
    } else if ch_assign < 11 {
        (2, ch_assign - 7)
    } else {
        return Err(AVERROR_INVALIDDATA);
    };
    let bps_code = gb.get_bits(3) as i32;
    if bps_code == 3 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut bps = BPS_TABLE[bps_code as usize];
    if gb.get_bits1() != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let _ = read_utf8_number(gb)?;
    let blocksize: i64 = match bs_code {
        0 => return Err(AVERROR_INVALIDDATA),
        1 => 192,
        2 => 576,
        3 => 1152,
        4 => 2304,
        5 => 4608,
        6 => gb.get_bits(8) as i64 + 1,
        7 => gb.get_bits(16) as i64 + 1,
        8 => 256,
        9 => 512,
        10 => 1024,
        11 => 2048,
        12 => 4096,
        13 => 8192,
        14 => 16384,
        15 => 32768,
        _ => return Err(AVERROR_INVALIDDATA),
    };
    let mut sr = match sr_code {
        0 => info_sr,
        1 => 88200,
        2 => 176400,
        3 => 192000,
        4 => 8000,
        5 => 16000,
        6 => 22050,
        7 => 24000,
        8 => 32000,
        9 => 44100,
        10 => 48000,
        11 => 96000,
        12 => gb.get_bits(8) as i32 * 1000,
        13 => gb.get_bits(16) as i32,
        14 => gb.get_bits(16) as i32 * 10,
        _ => return Err(AVERROR_INVALIDDATA),
    };
    if sr == 0 {
        sr = info_sr;
    }
    let _ = info_ch;
    let _crc8 = gb.get_bits(8);
    if bps == 0 {
        bps = info_bps;
    }
    if bps == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(FrameHeader {
        blocksize,
        sample_rate: sr,
        channels,
        ch_mode,
        bps,
    })
}

fn peek_frame_header(data: &[u8]) -> Option<FrameHeader> {
    let mut gb = GetBitContext::init_get_bits(data);
    parse_header(&mut gb, 0, 0, 0).ok()
}

/// Bit-walk of one subframe (mirrors decoder reads; values discarded).
fn walk_subframe(gb: &mut GetBitContext, blocksize: i64, mut bps: i32, ch_mode: i32, ch: i32) -> Result<(), i32> {
    if ch == 0 && ch_mode == 2 {
        bps += 1;
    }
    if ch == 1 && (ch_mode == 1 || ch_mode == 3) {
        bps += 1;
    }
    if gb.get_bits1() != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let typ = gb.get_bits(6) as i32;
    if gb.get_bits1() != 0 {
        let mut cnt = 0i32;
        while gb.get_bits1() != 0 {
            cnt += 1;
            if cnt > 32 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        bps -= cnt + 1;
        if bps < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    let wide = bps >= 33;
    let sb = if wide { 33 } else { bps };
    match typ {
        0 => {
            gb.skip_bits(sb);
        }
        1 => {
            for _ in 0..blocksize {
                gb.skip_bits(sb);
            }
        }
        8..=12 => {
            let order = (typ & !0x8) as i64;
            for _ in 0..order {
                gb.skip_bits(sb);
            }
            walk_residuals(gb, blocksize, order as usize)?;
        }
        _ if typ >= 32 => {
            let order = ((typ & !0x20) + 1) as i64;
            for _ in 0..order {
                gb.skip_bits(sb);
            }
            let coeff_prec = gb.get_bits(4) as i32 + 1;
            if coeff_prec == 16 {
                return Err(AVERROR_INVALIDDATA);
            }
            let _qlevel = gb.get_sbits(5);
            for _ in 0..order {
                gb.skip_bits(coeff_prec);
            }
            walk_residuals(gb, blocksize, order as usize)?;
        }
        _ => return Err(AVERROR_INVALIDDATA),
    }
    Ok(())
}

fn walk_residuals(gb: &mut GetBitContext, blocksize: i64, pred_order: usize) -> Result<(), i32> {
    let method = gb.get_bits(2);
    let rice_order = gb.get_bits(4) as usize;
    if method > 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    let samples = (blocksize as usize) >> rice_order;
    if (samples << rice_order) != blocksize as usize {
        return Err(AVERROR_INVALIDDATA);
    }
    if pred_order > samples {
        return Err(AVERROR_INVALIDDATA);
    }
    let rice_bits = 4 + method;
    let esc = (1u32 << rice_bits) - 1;
    let mut idx = pred_order;
    for part in 0..(1usize << rice_order) {
        let tmp = gb.get_bits(rice_bits as i32);
        let end = if part == 0 { samples } else { idx + samples };
        if tmp == esc {
            let bits = gb.get_bits(5) as i32;
            while idx < end {
                gb.skip_bits(bits);
                idx += 1;
            }
        } else {
            while idx < end {
                walk_golomb(gb, tmp as i32)?;
                idx += 1;
            }
        }
    }
    Ok(())
}

fn walk_golomb(gb: &mut GetBitContext, k: i32) -> Result<(), i32> {
    // Mirror get_sr_golomb_flac consumption incl. escape semantics.
    let limit = if k > 1 { (i32::MAX >> (k - 1)) + 2 } else { i32::MAX };
    let mut i = 0i32;
    while i < limit && gb.get_bits1() == 0 && gb.bits_left() > 0 {
        i += 1;
    }
    if i < limit - 1 {
        if k > 0 {
            gb.skip_bits(k);
        }
    } else if i == limit - 1 {
        gb.skip_bits1();
    } else {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `(frame byte length, blocksize)` for the frame at `data[0..]`, or None
/// when the frame bits are invalid/incomplete.
pub fn frame_len(data: &[u8], info_bps: i32, info_sr: i32) -> Option<(usize, i64)> {
    let mut gb = GetBitContext::init_get_bits(data);
    let fh = parse_header(&mut gb, info_bps, info_sr, 0).ok()?;
    for ch in 0..fh.channels {
        walk_subframe(&mut gb, fh.blocksize, fh.bps, fh.ch_mode, ch).ok()?;
    }
    gb.align_get_bits();
    let _crc16 = gb.get_bits(16);
    let consumed = ((gb.get_bits_count() + 7) / 8) as usize;
    if consumed == 0 || consumed > data.len() {
        return None;
    }
    let _ = AV_NOPTS_VALUE;
    Some((consumed, fh.blocksize))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_scores() {
        let mut v = Vec::new();
        v.extend_from_slice(b"fLaC");
        v.push(0x80);
        v.extend_from_slice(&[0, 0, 34]);
        v.resize(4 + 4 + 34, 0);
        assert_eq!(FlacDemuxer::probe_bytes(&v), 100);
        assert_eq!(FlacDemuxer::probe_bytes(&[0xFF, 0xF8, 0x69]), 50);
        assert_eq!(FlacDemuxer::probe_bytes(b"RIFF...."), 0);
    }
}
