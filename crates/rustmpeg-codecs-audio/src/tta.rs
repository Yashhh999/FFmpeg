//! TTA (True Audio) decoder — port of `libavcodec/tta.c` + `ttadata.c`
//! + `ttadsp.c` (C path). Integer Rice/hybrid-filter decode; bps 1/2/3
//! map to packed U8/S16/S32 (24-bit values shifted left 8), exactly like
//! upstream. Encrypted streams (format 2) are not supported (no password
//! plumbing), matching an unset `-password` in the CLI.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA};

const FORMAT_SIMPLE: i32 = 1;
const FORMAT_ENCRYPTED: i32 = 2;

const TTA_SHIFT_1: [u32; 38] = [
    0x0000_0001, 0x0000_0002, 0x0000_0004, 0x0000_0008, 0x0000_0010, 0x0000_0020,
    0x0000_0040, 0x0000_0080, 0x0000_0100, 0x0000_0200, 0x0000_0400, 0x0000_0800,
    0x0000_1000, 0x0000_2000, 0x0000_4000, 0x0000_8000, 0x0001_0000, 0x0002_0000,
    0x0004_0000, 0x0008_0000, 0x0010_0000, 0x0020_0000, 0x0040_0000, 0x0080_0000,
    0x0100_0000, 0x0200_0000, 0x0400_0000, 0x0800_0000, 0x1000_0000, 0x2000_0000,
    0x4000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000,
    0x8000_0000, 0xFFFF_FFFF,
];
fn shift16(k: u32) -> u32 {
    TTA_SHIFT_1[(k as usize) + 4]
}
const FILTER_CONFIGS: [i32; 4] = [10, 9, 10, 12];

const CHANNEL_LAYOUTS: [u64; 7] = [
    0x3,    // stereo FL|FR
    0x3 | 0x8, // + LFE
    0x33,   // quad FL|FR|BL|BR
    0,
    0x3F,       // 5.1 back FL|FR|FC|LFE|BL|BR
    0x3F | 0x100, // + back center
    0x63F,    // 7.1 wide
];

#[derive(Debug, Clone, Copy, Default)]
struct Rice {
    k0: u32,
    k1: u32,
    sum0: u32,
    sum1: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct Filter {
    qm: [i32; 8],
    dx: [i32; 8],
    dl: [i32; 8],
    error: i32,
    shift: i32,
    round: i32,
}

#[derive(Debug, Clone, Copy, Default)]
struct Chan {
    predictor: i32,
    filter: Filter,
    rice: Rice,
}

fn rice_init(k0: u32, k1: u32) -> Rice {
    Rice {
        k0,
        k1,
        sum0: shift16(k0),
        sum1: shift16(k1),
    }
}

fn filter_init(shift: i32) -> Filter {
    let mut f = Filter::default();
    f.shift = shift;
    f.round = TTA_SHIFT_1[(shift - 1) as usize] as i32;
    f
}

/// `tta_filter_process_c` — all arithmetic wraps (C on x86 wraps in
/// practice; the oracle build is compiled that way).
fn filter_process(f: &mut Filter, input: i32) -> i32 {
    let mut round = f.round;
    if f.error < 0 {
        for i in 0..8 {
            f.qm[i] = f.qm[i].wrapping_sub(f.dx[i]);
        }
    } else if f.error > 0 {
        for i in 0..8 {
            f.qm[i] = f.qm[i].wrapping_add(f.dx[i]);
        }
    }
    for i in 0..8 {
        round = round.wrapping_add(f.dl[i].wrapping_mul(f.qm[i]));
    }
    f.dx[0] = f.dx[1];
    f.dx[1] = f.dx[2];
    f.dx[2] = f.dx[3];
    f.dx[3] = f.dx[4];
    f.dl[0] = f.dl[1];
    f.dl[1] = f.dl[2];
    f.dl[2] = f.dl[3];
    f.dl[3] = f.dl[4];
    f.dx[4] = (f.dl[4] >> 30) | 1;
    f.dx[5] = ((f.dl[5] >> 30) | 2) & !1;
    f.dx[6] = ((f.dl[6] >> 30) | 2) & !1;
    f.dx[7] = ((f.dl[7] >> 30) | 4) & !3;
    f.error = input;
    let mut v = input.wrapping_add(round >> f.shift);
    f.dl[4] = f.dl[5].wrapping_neg();
    f.dl[5] = f.dl[6].wrapping_neg();
    f.dl[6] = v.wrapping_sub(f.dl[7]);
    f.dl[7] = v;
    f.dl[5] = f.dl[5].wrapping_add(f.dl[6]);
    f.dl[4] = f.dl[4].wrapping_add(f.dl[5]);
    let _ = &mut v;
    v
}

pub struct TtaDecoder {
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    format: i32,
    channels: i32,
    bps: i32, // bytes per sample: 1,2,3
    bits_per_raw: i32,
    sample_rate: i32,
    data_length: u32,
    frame_length: i32,
    last_frame_length: i32,
    ch_layout_mask: u64,
    leftover: Vec<u8>,
}

impl Default for TtaDecoder {
    fn default() -> Self {
        Self {
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            format: 0,
            channels: 0,
            bps: 0,
            bits_per_raw: 0,
            sample_rate: 0,
            data_length: 0,
            frame_length: 0,
            last_frame_length: 0,
            ch_layout_mask: 0,
            leftover: Vec::new(),
        }
    }
}

impl TtaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn out_format(&self) -> i32 {
        match self.bps {
            1 => rustmpeg_util::AV_SAMPLE_FMT_U8,
            2 => rustmpeg_util::AV_SAMPLE_FMT_S16,
            _ => rustmpeg_util::AV_SAMPLE_FMT_S32,
        }
    }

    fn decode_one(&mut self, buf: &[u8]) -> Result<(AVFrame, usize), i32> {
        let channels = self.channels as usize;
        let mut gb = GetBitContext::init_get_bits(buf);
        let mut chs: Vec<Chan> = vec![Chan::default(); channels];
        for c in chs.iter_mut() {
            c.predictor = 0;
            c.filter = filter_init(FILTER_CONFIGS[(self.bps - 1) as usize]);
            c.rice = rice_init(10, 10);
        }
        let framelen = self.frame_length as usize;
        let mut decode_buf: Vec<i32> = vec![0; framelen * channels];
        let mut cur_chan = 0usize;
        let mut i = 0usize;
        let mut nb_samples = framelen;
        let mut pidx = 0usize;
        'outer: while pidx < framelen * channels {
            let chan = &mut chs[cur_chan];
            // get_unary(gb, 0, bits_left): count one-bits until the first
            // zero (stop value 0), bounded by bits_left
            let max_unary = gb.bits_left();
            let mut unary: u32 = 0;
            while (unary as i32) < max_unary {
                if gb.get_bits_le(1) == 0 {
                    break;
                }
                unary += 1;
            }
            let (depth, k) = if unary == 0 {
                (0u32, chan.rice.k0)
            } else {
                (1u32, chan.rice.k1)
            };
            if unary > 0 {
                unary -= 1;
            }
            if gb.bits_left() < k as i32 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut value: i32 = if k > 0 {
                if k > 25 || unary > (i32::MAX as u32 >> k) {
                    return Err(AVERROR_INVALIDDATA);
                }
                ((unary << k) + gb.get_bits_le(k as i32)) as i32
            } else {
                unary as i32
            };
            match depth {
                1 => {
                    chan.rice.sum1 = chan.rice.sum1.wrapping_add((value as u32).wrapping_sub(chan.rice.sum1 >> 4));
                    if chan.rice.k1 > 0 && chan.rice.sum1 < shift16(chan.rice.k1) {
                        chan.rice.k1 -= 1;
                    } else if chan.rice.sum1 > shift16(chan.rice.k1 + 1) {
                        chan.rice.k1 += 1;
                    }
                    value = value.wrapping_add(TTA_SHIFT_1[chan.rice.k0 as usize] as i32);
                    // fallthrough to depth-0 update
                    chan.rice.sum0 = chan.rice.sum0.wrapping_add((value as u32).wrapping_sub(chan.rice.sum0 >> 4));
                    if chan.rice.k0 > 0 && chan.rice.sum0 < shift16(chan.rice.k0) {
                        chan.rice.k0 -= 1;
                    } else if chan.rice.sum0 > shift16(chan.rice.k0 + 1) {
                        chan.rice.k0 += 1;
                    }
                }
                _ => {
                    chan.rice.sum0 = chan.rice.sum0.wrapping_add((value as u32).wrapping_sub(chan.rice.sum0 >> 4));
                    if chan.rice.k0 > 0 && chan.rice.sum0 < shift16(chan.rice.k0) {
                        chan.rice.k0 -= 1;
                    } else if chan.rice.sum0 > shift16(chan.rice.k0 + 1) {
                        chan.rice.k0 += 1;
                    }
                }
            }
            value = 1 + ((value >> 1) ^ ((value & 1) - 1));
            value = filter_process(&mut chan.filter, value);
            // PRED(x, k) = ((x << k) - x) >> k with uint64 intermediate
            let pred = match self.bps {
                1 => (((chan.predictor as i64) << 4) - chan.predictor as i64) >> 4,
                2 | 3 => (((chan.predictor as i64) << 5) - chan.predictor as i64) >> 5,
                _ => chan.predictor as i64,
            };
            value = value.wrapping_add(pred as i32);
            chan.predictor = value;
            decode_buf[pidx] = value;

            if cur_chan < channels - 1 {
                cur_chan += 1;
            } else {
                if channels > 1 {
                    // decorrelate: *p += *r/2 for last ch; *r = *(r+1) - *r walking back
                    // (C: r = p-1; for (*p += *r/2; r > p-channels; r--) *r = *(r+1) - *r)
                    let p = pidx as i64;
                    let at = |idx: i64| decode_buf[idx as usize];
                    let add = at(p - 1) / 2;
                    decode_buf[p as usize] = at(p).wrapping_add(add);
                    let mut r = p - 1;
                    let stop = p - channels as i64 + 1;
                    loop {
                        let next = decode_buf[(r + 1) as usize];
                        decode_buf[r as usize] = next.wrapping_sub(decode_buf[r as usize]);
                        if r == stop {
                            break;
                        }
                        r -= 1;
                    }
                }
                cur_chan = 0;
                i += 1;
                if i == self.last_frame_length as usize && gb.bits_left() / 8 == 4 {
                    nb_samples = self.last_frame_length as usize;
                    break 'outer;
                }
            }
            pidx += 1;
        }
        gb.align_get_bits();
        if gb.bits_left() < 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip_bits(32); // frame CRC32 (skipped without checking, as upstream)
        let consumed = (gb.get_bits_count() / 8) as usize;

        // convert to packed output
        let nch = channels;
        let total = nb_samples * nch;
        let mut frame = AVFrame::new();
        frame.format = self.out_format();
        frame.channels = self.channels;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = nb_samples as i32;
        frame.width = nb_samples as i32;
        frame.height = nb_samples as i32;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        frame.channel_layout = self.ch_layout_mask;
        let mut bytes: Vec<u8> = Vec::with_capacity(total * self.bps as usize);
        match self.bps {
            1 => {
                for &v in &decode_buf[..total] {
                    bytes.push(v.wrapping_add(0x80) as u8);
                }
            }
            2 => {
                for &v in &decode_buf[..total] {
                    bytes.extend_from_slice(&(v as i16).to_le_bytes());
                }
            }
            _ => {
                for &v in &decode_buf[..total] {
                    bytes.extend_from_slice(&v.wrapping_mul(256).to_le_bytes());
                }
            }
        }
        frame.linesize[0] = bytes.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        Ok((frame, consumed))
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        let mut buf: Vec<u8> = Vec::with_capacity(self.leftover.len() + data.len());
        buf.extend_from_slice(&self.leftover);
        buf.extend_from_slice(data);
        self.leftover.clear();
        // Packets are whole TTA frames (demuxer seek table). Decode every
        // complete frame in the buffer; keep any incomplete tail buffered.
        // A frame is complete when it decodes and the remaining bytes after
        // it are either none or enough for another attempt; decode_one is
        // deterministic, so loop on consumed prefixes. If a decode fails
        // mid-buffer after at least one frame, keep the tail (it may be a
        // split packet); errors are only fatal when nothing decoded and
        // the buffer was a whole packet from the demuxer... to stay safe,
        // surface the error only if no frame was produced and the same
        // buffer fails again unchanged (avoids infinite buffering).
        let mut off = 0usize;
        let mut produced = 0;
        loop {
            match self.decode_one(&buf[off..]) {
                Ok((frame, consumed)) if consumed > 0 && off + consumed <= buf.len() => {
                    self.queue.push_back(frame);
                    produced += 1;
                    off += consumed;
                    if off >= buf.len() {
                        break;
                    }
                }
                Ok(_) => break,
                Err(e) => {
                    if produced == 0 {
                        self.leftover = buf;
                        return Err(e);
                    }
                    break;
                }
            }
        }
        self.leftover = buf[off..].to_vec();
        Ok(())
    }
}

impl Decoder for TtaDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = &par.extradata;
        if ed.len() < 22 || &ed[0..4] != b"TTA1" {
            return Err(AVERROR_INVALIDDATA);
        }
        let rd16 = |o: usize| u16::from_le_bytes([ed[o], ed[o + 1]]) as i32;
        let rd32 = |o: usize| u32::from_le_bytes([ed[o], ed[o + 1], ed[o + 2], ed[o + 3]]);
        self.format = rd16(4);
        if self.format > 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.format == FORMAT_ENCRYPTED {
            return Err(-22); // EINVAL: missing password
        }
        self.channels = rd16(6);
        self.bits_per_raw = rd16(8);
        self.bps = (self.bits_per_raw + 7) / 8;
        self.sample_rate = rd32(10) as i32;
        self.data_length = rd32(14);
        if self.channels == 0 || self.channels > 16 || self.sample_rate == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if !(1..=3).contains(&self.bps) {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.sample_rate > 0x7F_FFFF {
            return Err(-22);
        }
        self.frame_length = 256 * self.sample_rate / 245;
        self.last_frame_length = (self.data_length % self.frame_length as u32) as i32;
        self.ch_layout_mask = if self.channels > 1 && self.channels < 9 {
            CHANNEL_LAYOUTS[(self.channels - 2) as usize]
        } else {
            0
        };
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.decode_packet(pkt.data())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.leftover.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_TTA
    }

    fn name(&self) -> &'static str {
        "tta"
    }
}
