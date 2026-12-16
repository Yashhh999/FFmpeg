//! WavPack container — port of `libavformat/wvdec.c` and
//! `libavformat/wvenc.c` (plus the shared `ff_wv_parse_header` from
//! `libavformat/wv.c`):
//! probe by `wvpk` magic + version range (score MAX), packets group
//! block headers until FINAL_BLOCK, pts = first block's block_idx,
//! duration = block samples, tb = 1/sample_rate. APEv2 trailing tags
//! terminate the stream. Channel info / custom sample rate come from
//! the first block's sub-blocks when flags require it.
//!
//! The muxer writes packets verbatim and sums each packet's first-block
//! sample count; the trailer update of the first block's total-samples
//! field is exposed as `WavpackMuxer::patch_samples` because this port's
//! `AvioWrite` cannot seek.

#![forbid(unsafe_code)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_util::{pkt_flag, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE};

const WV_HEADER_SIZE: usize = 32;
const WV_BLOCK_LIMIT: u32 = 1048576;
const WV_FLAG_INITIAL_BLOCK: u32 = 1 << 11;
const WV_FLAG_FINAL_BLOCK: u32 = 1 << 12;
const WV_DSD: u32 = 0x8000_0000;

const WV_RATES: [i64; 16] = [
    6000, 8000, 9600, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000,
    192000, -1,
];

fn rl16(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}
fn rl24(d: &[u8], o: usize) -> u32 {
    d[o] as u32 | (d[o + 1] as u32) << 8 | (d[o + 2] as u32) << 16
}
fn rl32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

/// `WvHeader` (libavformat/wv.h).
#[derive(Debug, Clone, Copy, Default)]
pub struct WvHeader {
    /// Size of the block data, excluding the 32-byte header.
    pub blocksize: u32,
    /// Bitstream version.
    pub version: u16,
    /// Total number of samples in the stream.
    pub total_samples: u32,
    /// Index of the first sample in this block.
    pub block_idx: u32,
    /// Number of samples in this block.
    pub samples: u32,
    pub flags: u32,
    pub crc: u32,
    pub initial: bool,
    pub fin: bool,
}

/// `ff_wv_parse_header` (libavformat/wv.c): parse a 32-byte WavPack block
/// header.  `initial`/`fin` mirror `WV_FLAG_INITIAL_BLOCK`/`FINAL_BLOCK`.
pub fn wv_parse_header(data: &[u8]) -> Result<WvHeader, i32> {
    if data.len() < WV_HEADER_SIZE || &data[0..4] != b"wvpk" {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut blocksize = rl32(data, 4);
    if !(24..=WV_BLOCK_LIMIT).contains(&blocksize) {
        return Err(AVERROR_INVALIDDATA);
    }
    blocksize -= 24;
    let flags = rl32(data, 24);
    Ok(WvHeader {
        blocksize,
        version: rl16(data, 8),
        total_samples: rl32(data, 12),
        block_idx: rl32(data, 16),
        samples: rl32(data, 20),
        flags,
        crc: rl32(data, 28),
        initial: flags & WV_FLAG_INITIAL_BLOCK != 0,
        fin: flags & WV_FLAG_FINAL_BLOCK != 0,
    })
}

fn parse_header(data: &[u8]) -> Option<WvHeader> {
    wv_parse_header(data).ok()
}

/// Probe mirroring `wv_probe` (AVPROBE_SCORE_MAX = 100).
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() > 32
        && &data[0..4] == b"wvpk"
        && (24..=WV_BLOCK_LIMIT).contains(&rl32(data, 4))
        && (0x402..=0x410).contains(&rl16(data, 8))
    {
        100
    } else {
        0
    }
}

fn default_layout_mask(channels: i32) -> u64 {
    match channels {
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

/// APEv2 tag start offset (footer "APETAGEX" at EOF-32), usize::MAX if none.
/// The footer size covers items+footer; a header copy (32B) precedes the
/// items when present — audio ends before it.
fn ape_tag_start(data: &[u8]) -> usize {
    if data.len() >= 32 && &data[data.len() - 32..data.len() - 24] == b"APETAGEX" {
        let size = rl32(data, data.len() - 32 + 12) as usize;
        if size >= 32 && size <= data.len() {
            let items_start = data.len() - size;
            if items_start >= 32 && &data[items_start - 32..items_start - 24] == b"APETAGEX" {
                return items_start - 32;
            }
            return items_start;
        }
    }
    usize::MAX
}

#[derive(Debug, Default)]
struct BlockInfo {
    rate: i64,
    chan: i32,
    bpp: i32,
    chmask: u64,
    multichannel: bool,
}

#[derive(Debug, Default)]
pub struct WavpackDemuxer {
    data: Vec<u8>,
    pos: usize,
    apetag_start: usize,
    pending: Option<WvHeader>,
    pending_pos: usize,
    info: BlockInfo,
    bpp_set: bool,
    chan_set: bool,
    chmask_set: bool,
    rate_set: bool,
    block_parsed: bool,
    started: bool,
}

impl WavpackDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            apetag_start: usize::MAX,
            ..Default::default()
        }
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

    /// Parse block header at `pos` (updates stream info on first parse).
    /// Returns (header, block_total_len).
    fn parse_block_at(&mut self, pos: usize) -> Result<(WvHeader, usize), i32> {
        if pos >= self.apetag_start || pos + 32 > self.data.len() {
            return Err(AVERROR_EOF);
        }
        let data = &self.data[pos..];
        let wh = parse_header(data).ok_or(AVERROR_INVALIDDATA)?;
        if !(0x402..=0x410).contains(&wh.version) {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let total = 32 + wh.blocksize as usize;
        if wh.samples == 0 {
            return Ok((wh, total));
        }
        let flags = wh.flags;
        let mut rate_x: u32 = if flags & WV_DSD != 0 { 4 } else { 1 };
        let bpp = if flags & WV_DSD != 0 { 0 } else { (((flags & 3) + 1) << 3) as i32 };
        let stereo = flags & 0x04 == 0;
        let mut chan = if stereo { 2 } else { 1 };
        let mut chmask: u64 = if flags & 0x04 != 0 { 0x4 } else { 0x3 };
        let mut rate = WV_RATES[((flags >> 23) & 0xF) as usize];
        let multichannel = !(wh.initial && wh.fin);
        self.info.multichannel = multichannel;
        if multichannel {
            chan = self.info.chan;
            chmask = self.info.chmask;
        }
        if (rate == -1 || chan == 0 || flags & WV_DSD != 0) && !self.block_parsed {
            let block_end = (pos + total).min(self.data.len());
            let mut p = pos + 32;
            while p < block_end && p < self.data.len() {
                let id = self.data[p] as i32;
                p += 1;
                if p >= self.data.len() {
                    break;
                }
                let mut size = if id & 0x80 != 0 {
                    if p + 3 > self.data.len() {
                        break;
                    }
                    let v = rl24(&self.data, p) as i32;
                    p += 3;
                    v
                } else {
                    let v = self.data[p] as i32;
                    p += 1;
                    v
                };
                size <<= 1;
                if id & 0x40 != 0 {
                    size -= 1;
                }
                match id & 0x3F {
                    0x0D => {
                        if size <= 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        chan = self.data[p] as i32;
                        p += 1;
                        match size - 2 {
                            0 => { chmask = self.data[p] as u64; p += 1; }
                            1 => { chmask = rl16(&self.data, p) as u64; p += 2; }
                            2 => { chmask = rl24(&self.data, p) as u64; p += 3; }
                            3 => { chmask = rl32(&self.data, p) as u64; p += 4; }
                            4 => {
                                p += 1;
                                chan |= ((self.data[p] & 0xF) as i32) << 8;
                                p += 1;
                                chan += 1;
                                chmask = rl24(&self.data, p) as u64;
                                p += 3;
                            }
                            5 => {
                                p += 1;
                                chan |= ((self.data[p] & 0xF) as i32) << 8;
                                p += 1;
                                chan += 1;
                                chmask = rl32(&self.data, p) as u64;
                                p += 4;
                            }
                            _ => return Err(AVERROR_INVALIDDATA),
                        }
                    }
                    0x0E => {
                        if size <= 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        rate_x = 1u32 << (self.data[p] & 0x1f);
                        p += size as usize;
                    }
                    0x27 => {
                        rate = rl24(&self.data, p) as i64;
                        p += 3;
                    }
                    _ => { p += size.max(0) as usize; }
                }
                if id & 0x40 != 0 {
                    p += 1;
                }
            }
            if rate == -1 || rate * rate_x as i64 >= i32::MAX as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if !self.bpp_set { self.info.bpp = bpp; self.bpp_set = true; }
        if !self.chan_set { self.info.chan = chan; self.chan_set = true; }
        if !self.chmask_set { self.info.chmask = chmask; self.chmask_set = true; }
        if !self.rate_set { self.info.rate = rate * rate_x as i64; self.rate_set = true; }
        if flags != 0 && bpp != self.info.bpp {
            return Err(AVERROR_INVALIDDATA);
        }
        if flags != 0 && !multichannel && chan != self.info.chan {
            return Err(AVERROR_INVALIDDATA);
        }
        if flags != 0 && rate != -1 && flags & WV_DSD == 0 && rate * rate_x as i64 != self.info.rate {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok((wh, total))
    }
}

impl InputFormat for WavpackDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "wv"
    }

    fn long_name(&self) -> &'static str {
        "WavPack"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.load_all(io)?;
        self.apetag_start = ape_tag_start(&self.data);
        // first non-empty block
        let mut first: Option<WvHeader> = None;
        let mut probe_pos = 0usize;
        loop {
            let (wh, total) = self.parse_block_at(probe_pos)?;
            probe_pos += total;
            if wh.samples != 0 {
                first = Some(wh);
                break;
            }
        }
        let wh = first.ok_or(AVERROR_INVALIDDATA)?;
        self.pos = 0;
        self.block_parsed = true;
        let rate = self.info.rate;
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_WAVPACK;
        let mut ed = self.info.chmask.to_le_bytes().to_vec();
        ed.truncate(2);
        let _ = ed;
        st.codecpar.extradata = (wh.version).to_le_bytes().to_vec();
        st.codecpar.ch_layout.mask = if self.info.chmask != 0 {
            self.info.chmask
        } else {
            default_layout_mask(self.info.chan)
        };
        st.codecpar.ch_layout.nb_channels = if self.info.chmask != 0 {
            self.info.chmask.count_ones() as i32
        } else {
            self.info.chan
        };
        st.codecpar.sample_rate = rate as i32;
        st.codecpar.bits_per_coded_sample = self.info.bpp;
        st.codecpar.bits_per_raw_sample = self.info.bpp;
        st.codecpar.format = if wh.flags & WV_DSD != 0 {
            rustmpeg_util::AV_SAMPLE_FMT_DSD
        } else if wh.flags & 0x80 != 0 {
            rustmpeg_util::AV_SAMPLE_FMT_FLTP
        } else if (wh.flags & 0x03) <= 1 {
            rustmpeg_util::AV_SAMPLE_FMT_S16P
        } else {
            rustmpeg_util::AV_SAMPLE_FMT_S32P
        };
        st.time_base = rustmpeg_util::AVRational::new(1, rate.max(1) as i32);
        st.start_time = 0;
        if wh.total_samples != 0xFFFF_FFFF {
            st.duration = wh.total_samples as i64;
            ctx.duration = (wh.total_samples as i128 * 1_000_000 / rate.max(1) as i128) as i64;
        }
        ctx.format_name = "wv".to_string();
        ctx.format_long_name = "WavPack".to_string();
        ctx.start_time = 0;
        self.started = true;
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        if !self.started {
            return Err(AVERROR_INVALIDDATA);
        }
        let first_pos = self.pos;
        let mut payload: Vec<u8> = Vec::new();
        let mut first_idx: u32 = 0;
        let mut last_samples: u32 = 0;
        loop {
            if self.pos >= self.apetag_start || self.pos + 32 > self.data.len() {
                if payload.is_empty() {
                    return Err(AVERROR_EOF);
                }
                break;
            }
            let pos_save = self.pos;
            let (wh, total) = self.parse_block_at(self.pos)?;
            if wh.samples == 0 {
                // zero-sample blocks are skipped by upstream read_packet loop
                // only via header reads between packets; inside a packet group
                // they are still copied. Mirror: copy and continue.
                payload.extend_from_slice(&self.data[pos_save..pos_save + total]);
                self.pos += total;
                if wh.fin {
                    break;
                }
                continue;
            }
            if payload.is_empty() {
                first_idx = wh.block_idx;
            }
            last_samples = wh.samples;
            payload.extend_from_slice(&self.data[pos_save..pos_save + total]);
            self.pos += total;
            if wh.fin {
                break;
            }
        }
        if payload.is_empty() {
            return Err(AVERROR_EOF);
        }
        let mut pkt = AVPacket::new(&payload);
        pkt.stream_index = 0;
        pkt.pts = first_idx as i64;
        pkt.dts = first_idx as i64;
        pkt.duration = last_samples as i64;
        pkt.pos = first_pos as i64;
        pkt.flags = pkt_flag::KEY;
        if let Some(st) = ctx.streams.first() {
            pkt.time_base = st.time_base;
        }
        Ok(pkt)
    }
}

/// WavPack muxer (`libavformat/wvenc.c`): writes every packet verbatim and
/// accumulates the sample count of each packet's first block so that the
/// total-samples field of the first block can be updated in the trailer.
///
/// `wv_write_trailer` seeks back to offset 12 when the output is seekable;
/// `AvioWrite` in this port is write-only, so the seek-back patch is exposed
/// as [`WavpackMuxer::patch_samples`] and applied by the caller to the
/// finished buffer (the same pattern as `AuMuxer::patch_sizes`).
///
/// `ff_ape_write_tag` is a no-op here: this port's `AVFormatContext` has no
/// format-level metadata dictionary (stream metadata is not what upstream
/// writes), so there is nothing to serialise into an APEv2 tag.
#[derive(Debug, Default)]
pub struct WavpackMuxer {
    samples: u64,
    started: bool,
}

impl WavpackMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Total samples accumulated by `wv_write_packet`.
    #[must_use]
    pub fn samples(&self) -> u64 {
        self.samples
    }

    /// `wv_write_trailer`'s update of the first block's `total_samples`
    /// field (offset 12), applied when the output is seekable, the count is
    /// non-zero and fits in 32 bits.  Returns whether the field was written.
    pub fn patch_samples(&self, buf: &mut [u8]) -> bool {
        if buf.len() >= 16 && self.samples != 0 && self.samples < u64::from(u32::MAX) {
            buf[12..16].copy_from_slice(&(self.samples as u32).to_le_bytes());
            return true;
        }
        false
    }
}

impl OutputFormat for WavpackMuxer {
    fn name(&self) -> &'static str {
        "wv"
    }

    fn long_name(&self) -> &'static str {
        "WavPack"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite) -> Result<(), i32> {
        let st = ctx.streams.first().ok_or(-22)?;
        if st.codecpar.codec_id != AV_CODEC_ID_WAVPACK {
            return Err(-22);
        }
        self.started = true;
        ctx.format_name = "wv".to_string();
        Ok(())
    }

    fn write_packet(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        if !self.started {
            return Err(-22);
        }
        let data = pkt.data();
        // wv_write_packet: invalid packets map to AVERROR(EINVAL).
        if data.len() < WV_HEADER_SIZE {
            return Err(-22);
        }
        let hdr = wv_parse_header(data).map_err(|_| -22)?;
        self.samples += u64::from(hdr.samples);
        io.avio_write(data)?;
        Ok(())
    }

    fn write_trailer(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite) -> Result<(), i32> {
        // The seek-back patch is caller-applied (patch_samples); no APE tag
        // is written (no format-level metadata in this port).
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_rejects_garbage() {
        assert_eq!(probe_bytes(b"hello world, not wavpack at all....."), 0);
    }

    #[test]
    fn probe_accepts_header() {
        let mut d = vec![0u8; 64];
        d[0..4].copy_from_slice(b"wvpk");
        d[4..8].copy_from_slice(&100u32.to_le_bytes());
        d[8..10].copy_from_slice(&0x407u16.to_le_bytes());
        assert_eq!(probe_bytes(&d), 100);
        let _ = AV_NOPTS_VALUE;
    }
}
