//! Shorten decoder — port of `libavcodec/shorten.c`.
//! Bitstream is buffered internally (upstream only decodes once
//! >=8192 bytes are buffered or at EOF); frames are emitted per
//! completed block across all channels.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA};

const MAX_CHANNELS: usize = 8;
const MAX_BLOCKSIZE: usize = 65535;
const DEFAULT_BLOCK_SIZE: usize = 256;
const TYPESIZE: i32 = 4;
const CHANSIZE: i32 = 0;
const LPCQSIZE: i32 = 2;
const ENERGYSIZE: i32 = 3;
const BITSHIFTSIZE: i32 = 2;
const TYPE_U8: i32 = 2;
const TYPE_S16HL: i32 = 3;
const TYPE_S16LH: i32 = 5;
const NWRAP: usize = 3;
const NSKIPSIZE: i32 = 1;
const LPCQUANT: i32 = 5;
const V2LPCQOFFSET: i32 = 1 << LPCQUANT;
const FNSIZE: i32 = 2;
const FN_DIFF0: i32 = 0;
const FN_QUIT: i32 = 4;
const FN_BLOCKSIZE: i32 = 5;
const FN_BITSHIFT: i32 = 6;
const FN_QLPC: i32 = 7;
const FN_ZERO: i32 = 8;
const FN_VERBATIM: i32 = 9;
const IS_AUDIO_COMMAND: [bool; 10] = [true, true, true, true, false, false, false, true, true, false];
const VERBATIM_CKSIZE_SIZE: i32 = 5;
const VERBATIM_BYTE_SIZE: i32 = 8;
const CANONICAL_HEADER_SIZE: usize = 44;
const OUT_BUFFER_SIZE: usize = 16384;

fn get_ur_golomb_shorten(gb: &mut GetBitContext, k: i32) -> u32 {
    // get_ur_golomb_jpegls(gb, k, INT_MAX, 0): unary zeros then k bits
    let mut i = 0i32;
    while gb.bits_left() > 0 && gb.get_bits1() == 0 {
        i += 1;
        if i >= i32::MAX {
            break;
        }
    }
    let buf = if k > 0 { gb.get_bits(k) } else { 0 };
    buf.wrapping_add(((i as u32) << k))
}

fn av_log2(v: u32) -> i32 {
    if v == 0 { 0 } else { (31 - v.leading_zeros()) as i32 }
}

fn get_sr_golomb_shorten(gb: &mut GetBitContext, k: i32) -> i32 {
    let uvar = get_ur_golomb_shorten(gb, k + 1) as i32;
    (uvar >> 1) ^ -(uvar & 1)
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn get_u8(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn get_le16(&mut self) -> u16 {
        u16::from_le_bytes([self.get_u8(), self.get_u8()])
    }
    fn get_be16(&mut self) -> u16 {
        u16::from_be_bytes([self.get_u8(), self.get_u8()])
    }
    fn get_le32(&mut self) -> u32 {
        u32::from_le_bytes([self.get_u8(), self.get_u8(), self.get_u8(), self.get_u8()])
    }
    fn get_be32(&mut self) -> u32 {
        u32::from_be_bytes([self.get_u8(), self.get_u8(), self.get_u8(), self.get_u8()])
    }
    fn get_be64(&mut self) -> u64 {
        let mut v = 0u64;
        for _ in 0..8 {
            v = (v << 8) | self.get_u8() as u64;
        }
        v
    }
    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.data.len());
    }
}

fn decode_wave_header(header: &[u8], sample_rate: &mut i32, bits: &mut i32) -> Result<(), i32> {
    let mut gb = ByteReader::new(header);
    if gb.get_le32() != u32::from_le_bytes(*b"RIFF") {
        return Err(AVERROR_INVALIDDATA);
    }
    gb.skip(4);
    if gb.get_le32() != u32::from_le_bytes(*b"WAVE") {
        return Err(AVERROR_INVALIDDATA);
    }
    loop {
        if gb.get_le32() == u32::from_le_bytes(*b"fmt ") {
            break;
        }
        let len = gb.get_le32() as i32;
        gb.skip(len.max(0) as usize);
        if len < 0 || gb.left() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    let mut len = gb.get_le32() as i32;
    if len < 16 {
        return Err(AVERROR_INVALIDDATA);
    }
    let wave_format = gb.get_le16();
    if wave_format != 0x0001 {
        return Err(-38); // ENOSYS
    }
    gb.skip(2);
    *sample_rate = gb.get_le32() as i32;
    gb.skip(4);
    gb.skip(2);
    *bits = gb.get_le16() as i32;
    if *bits != 16 && *bits != 8 {
        return Err(-38);
    }
    len -= 16;
    let _ = len;
    Ok(())
}

fn decode_aiff_header(header: &[u8], sample_rate: &mut i32, bits: &mut i32, swap: &mut bool) -> Result<(), i32> {
    let mut gb = ByteReader::new(header);
    if gb.get_le32() != u32::from_le_bytes(*b"FORM") {
        return Err(AVERROR_INVALIDDATA);
    }
    gb.skip(4);
    let tag = gb.get_le32();
    if tag != u32::from_le_bytes(*b"AIFF") && tag != u32::from_le_bytes(*b"AIFC") {
        return Err(AVERROR_INVALIDDATA);
    }
    loop {
        if gb.get_le32() == u32::from_le_bytes(*b"COMM") {
            break;
        }
        let len = gb.get_be32() as i64;
        if len < 0 || (gb.left() as i64) < 18 + len + (len & 1) {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip((len + (len & 1)) as usize);
    }
    let mut len = gb.get_be32() as i32;
    if len < 18 {
        return Err(AVERROR_INVALIDDATA);
    }
    gb.skip(6);
    let bps = gb.get_be16() as i32;
    *bits = bps;
    *swap = tag == u32::from_le_bytes(*b"AIFC");
    if bps != 16 && bps != 8 {
        return Err(-38);
    }
    let exp = gb.get_be16() as i32 - 16383 - 63;
    let val = gb.get_be64();
    if exp < -63 || exp > 63 {
        return Err(AVERROR_INVALIDDATA);
    }
    *sample_rate = if exp >= 0 {
        (val << exp) as i32
    } else {
        ((val + (1u64 << (-exp - 1))) >> -exp) as i32
    };
    len -= 18;
    let _ = len;
    Ok(())
}

const FIXED_COEFFS: [[i32; 3]; 4] = [[0, 0, 0], [1, 0, 0], [2, -1, 0], [3, -3, 1]];

pub struct ShortenDecoder {
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    // stream buffer (upstream bitstream + bitindex carry)
    bitstream: Vec<u8>,
    bitindex: i32,
    max_framesize: usize,
    got_header: bool,
    got_quit: bool,
    version: i32,
    channels: usize,
    internal_ftype: i32,
    blocksize: usize,
    nmean: i32,
    nwrap: usize,
    lpcqoffset: i32,
    bitshift: i32,
    swap: bool,
    decoded_base: Vec<Vec<i32>>,
    offset: Vec<Vec<i32>>,
    coeffs: Vec<i32>,
    cur_chan: usize,
    sample_rate: i32,
    bits_per_coded: i32,
    extradata_header_done: bool,
}

impl Default for ShortenDecoder {
    fn default() -> Self {
        Self {
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            bitstream: Vec::new(),
            bitindex: 0,
            max_framesize: 0,
            got_header: false,
            got_quit: false,
            version: 0,
            channels: 0,
            internal_ftype: 0,
            blocksize: DEFAULT_BLOCK_SIZE,
            nmean: -1,
            nwrap: NWRAP,
            lpcqoffset: 0,
            bitshift: 0,
            swap: false,
            decoded_base: Vec::new(),
            offset: Vec::new(),
            coeffs: Vec::new(),
            cur_chan: 0,
            sample_rate: 0,
            bits_per_coded: 0,
            extradata_header_done: false,
        }
    }
}

impl ShortenDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn get_uint(&self, gb: &mut GetBitContext, k: i32) -> Result<u32, i32> {
        if self.version != 0 {
            let k2 = get_ur_golomb_shorten(gb, 2);
            if k2 > 31 {
                return Err(AVERROR_INVALIDDATA);
            }
            Ok(get_ur_golomb_shorten(gb, k2 as i32))
        } else {
            Ok(get_ur_golomb_shorten(gb, k))
        }
    }

    fn allocate_buffers(&mut self) -> Result<(), i32> {
        self.decoded_base = vec![vec![0i32; self.blocksize + self.nwrap]; self.channels];
        let nblock = (self.nmean.max(1)) as usize;
        self.offset = vec![vec![0i32; nblock]; self.channels];
        self.coeffs = vec![0i32; self.nwrap];
        Ok(())
    }

    fn decoded(&mut self, chan: usize) -> &mut [i32] {
        // view starting after nwrap prefix
        let nwrap = self.nwrap;
        &mut self.decoded_base[chan][nwrap..]
    }

    fn init_offset(&mut self) -> Result<(), i32> {
        let mean: i32 = match self.internal_ftype {
            TYPE_U8 => 0x80,
            TYPE_S16HL | TYPE_S16LH => 0,
            _ => return Err(rustmpeg_util::AVERROR_PATCHWELCOME),
        };
        let nblock = self.nmean.max(1) as usize;
        for slot in self.offset.iter_mut() {
            for v in slot.iter_mut() {
                *v = mean;
            }
        }
        Ok(())
    }

    fn read_header(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        if gb.get_bits_long(32) != u32::from_be_bytes(*b"ajkg") {
            return Err(AVERROR_INVALIDDATA);
        }
        self.lpcqoffset = 0;
        self.blocksize = DEFAULT_BLOCK_SIZE;
        self.nmean = -1;
        self.version = gb.get_bits(8) as i32;
        self.internal_ftype = self.get_uint(gb, TYPESIZE)? as i32;
        let channels = self.get_uint(gb, CHANSIZE)? as usize;
        if channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if channels > MAX_CHANNELS {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channels = channels;

        let mut maxnlpc = 0usize;
        if self.version > 0 {
            let blocksize = self.get_uint(gb, av_log2(DEFAULT_BLOCK_SIZE as u32) as i32)? as usize;
            if blocksize == 0 || blocksize > MAX_BLOCKSIZE {
                return Err(-22);
            }
            self.blocksize = blocksize;
            maxnlpc = self.get_uint(gb, LPCQSIZE)? as usize;
            if maxnlpc > 1024 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.nmean = self.get_uint(gb, 0)? as i32;
            if self.nmean > 32768 {
                return Err(AVERROR_INVALIDDATA);
            }
            let skip_bytes = self.get_uint(gb, NSKIPSIZE)? as usize;
            if skip_bytes as i64 > (gb.bits_left().max(0) / 8) as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            for _ in 0..skip_bytes {
                gb.skip_bits(8);
            }
        }
        self.nwrap = NWRAP.max(maxnlpc);
        if self.version > 1 {
            self.lpcqoffset = V2LPCQOFFSET;
        }
        if self.extradata_header_done {
            // upstream: extradata present -> skip verbatim header parse
        } else {
            if get_ur_golomb_shorten(gb, FNSIZE) != FN_VERBATIM as u32 {
                return Err(AVERROR_INVALIDDATA);
            }
            let header_size = get_ur_golomb_shorten(gb, VERBATIM_CKSIZE_SIZE) as usize;
            if header_size >= OUT_BUFFER_SIZE || header_size < CANONICAL_HEADER_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut header = vec![0u8; header_size];
            for h in header.iter_mut() {
                *h = get_ur_golomb_shorten(gb, VERBATIM_BYTE_SIZE) as u8;
            }
            if header.len() >= 4 && &header[0..4] == b"RIFF" {
                decode_wave_header(&header, &mut self.sample_rate, &mut self.bits_per_coded)?;
            } else if header.len() >= 4 && &header[0..4] == b"FORM" {
                decode_aiff_header(&header, &mut self.sample_rate, &mut self.bits_per_coded, &mut self.swap)?;
            } else {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
        }
        self.allocate_buffers()?;
        self.init_offset()?;
        self.cur_chan = 0;
        self.bitshift = 0;
        self.got_header = true;
        Ok(())
    }

    fn decode_subframe_lpc(
        &mut self,
        gb: &mut GetBitContext,
        command: i32,
        channel: usize,
        residual_size: i32,
        coffset: i32,
    ) -> Result<(), i32> {
        let (pred_order, coeffs_local, qshift): (usize, Vec<i32>, i32);
        let mut coeffs_buf: [i32; 3] = [0; 3];
        if command == FN_QLPC {
            let po = get_ur_golomb_shorten(gb, LPCQSIZE) as usize;
            if po > self.nwrap {
                return Err(-22);
            }
            pred_order = po;
            for i in 0..pred_order {
                self.coeffs[i] = get_sr_golomb_shorten(gb, LPCQUANT);
            }
            coeffs_local = self.coeffs[..pred_order].to_vec();
            qshift = LPCQUANT;
        } else {
            pred_order = command as usize;
            if pred_order >= FIXED_COEFFS.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            coeffs_buf[..pred_order.min(3)].copy_from_slice(&FIXED_COEFFS[pred_order][..pred_order.min(3)]);
            coeffs_local = coeffs_buf[..pred_order].to_vec();
            qshift = 0;
        }
        let nwrap = self.nwrap;
        if command == FN_QLPC && coffset != 0 {
            for i in (-(pred_order as i32))..0 {
                let idx = (nwrap as i32 + i) as usize;
                self.decoded_base[channel][idx] = self.decoded_base[channel][idx].wrapping_sub(coffset as u32 as i32);
            }
        }
        let init_sum: i32 = if pred_order != 0 {
            if command == FN_QLPC { self.lpcqoffset } else { 0 }
        } else {
            coffset
        };
        for i in 0..self.blocksize {
            let mut sum: i32 = init_sum;
            for j in 0..pred_order {
                let past = self.decoded_base[channel][nwrap + i - j - 1];
                sum = sum.wrapping_add(coeffs_local[j].wrapping_mul(past as u32 as i32));
            }
            let v = get_sr_golomb_shorten(gb, residual_size)
                .wrapping_add((sum >> qshift) as u32 as i32);
            self.decoded_base[channel][nwrap + i] = v;
        }
        if command == FN_QLPC && coffset != 0 {
            for i in 0..self.blocksize {
                self.decoded_base[channel][nwrap + i] = self.decoded_base[channel][nwrap + i].wrapping_add(coffset as u32 as i32);
            }
        }
        Ok(())
    }

    fn fix_bitshift(&mut self, chan: usize) {
        let nwrap = self.nwrap;
        if self.bitshift == 32 {
            for i in 0..self.blocksize {
                self.decoded_base[chan][nwrap + i] = 0;
            }
        } else if self.bitshift != 0 {
            for i in 0..self.blocksize {
                self.decoded_base[chan][nwrap + i] = self.decoded_base[chan][nwrap + i].wrapping_mul((1u32 << self.bitshift) as i32);
            }
        }
    }

    fn sample_fmt(&self) -> i32 {
        match self.internal_ftype {
            TYPE_U8 => rustmpeg_util::AV_SAMPLE_FMT_U8P,
            _ => rustmpeg_util::AV_SAMPLE_FMT_S16P,
        }
    }

    fn make_frame(&self) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.format = self.sample_fmt();
        frame.channels = self.channels as i32;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = self.blocksize as i32;
        frame.width = self.blocksize as i32;
        frame.height = self.blocksize as i32;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        frame.channel_layout = 0;
        for chan in 0..self.channels {
            let mut bytes: Vec<u8> = Vec::with_capacity(self.blocksize * 2);
            for i in 0..self.blocksize {
                let v = self.decoded_base[chan][self.nwrap + i];
                match self.internal_ftype {
                    TYPE_U8 => bytes.push(v.clamp(0, 255) as u8),
                    _ => {
                        let mut s = v.clamp(-32768, 32767) as i16;
                        if self.swap {
                            s = s.swap_bytes();
                        }
                        bytes.extend_from_slice(&s.to_le_bytes());
                    }
                }
            }
            frame.linesize[chan] = bytes.len() as i32;
            frame.buf[chan] = Some(AVBuffer::from_bytes(&bytes));
        }
        frame
    }

    /// Decode as many complete blocks as the buffered bitstream allows.
    /// Mirrors upstream's buffering: stop when fewer than max_framesize
    /// bytes remain (unless flushing).
    fn decode_available(&mut self, flush: bool) -> Result<(), i32> {
        if self.max_framesize == 0 {
            self.max_framesize = 8192;
        }
        if !self.got_header {
            if self.bitstream.len() < self.max_framesize && !flush {
                return Ok(());
            }
            let buf = std::mem::take(&mut self.bitstream);
            let mut gb = GetBitContext::init_get_bits(&buf);
            if self.bitindex > 0 {
                gb.skip_bits(self.bitindex);
            }
            let hdr_res = self.read_header(&mut gb);
            let consumed = gb.get_bits_count();
            let bytes = (consumed / 8) as usize;
            self.bitindex = consumed - (bytes as i32) * 8;
            drop(gb);
            self.bitstream = buf;
            self.bitstream.drain(..bytes.min(self.bitstream.len()));
            hdr_res?;
            let max_framesize = self.blocksize * self.channels * 8;
            self.max_framesize = self.max_framesize.max(max_framesize);
            return Ok(());
        }
        if self.got_quit {
            return Ok(());
        }
        loop {
            if !flush && self.bitstream.len() < self.max_framesize {
                break;
            }
            if self.cur_chan == 0 {
                // need a full block's worth of commands; decode one block
                let buf = std::mem::take(&mut self.bitstream);
                let mut gb = GetBitContext::init_get_bits(&buf);
                if self.bitindex > 0 {
                    gb.skip_bits(self.bitindex);
                }
                let mut produced = false;
                let mut err: Option<i32> = None;
                'blocks: while self.cur_chan < self.channels {
                    if gb.bits_left() < 3 + FNSIZE {
                        break 'blocks;
                    }
                    let cmd = get_ur_golomb_shorten(&mut gb, FNSIZE) as i32;
                    if cmd > FN_VERBATIM {
                        break 'blocks;
                    }
                    if !IS_AUDIO_COMMAND[cmd as usize] {
                        match cmd {
                            FN_VERBATIM => {
                                let mut len = get_ur_golomb_shorten(&mut gb, VERBATIM_CKSIZE_SIZE) as i32;
                                if len < 0 || len > gb.bits_left() {
                                    err = Some(AVERROR_INVALIDDATA);
                                    break 'blocks;
                                }
                                while len > 0 {
                                    get_ur_golomb_shorten(&mut gb, VERBATIM_BYTE_SIZE);
                                    len -= 1;
                                }
                            }
                            FN_BITSHIFT => {
                                let bs = get_ur_golomb_shorten(&mut gb, BITSHIFTSIZE);
                                if bs > 32 {
                                    err = Some(AVERROR_INVALIDDATA);
                                    break 'blocks;
                                }
                                self.bitshift = bs as i32;
                            }
                            FN_BLOCKSIZE => {
                                let bs = match self.get_uint(&mut gb, av_log2(self.blocksize as u32) as i32) {
                                    Ok(v) => v as usize,
                                    Err(e) => {
                                        err = Some(e);
                                        break 'blocks;
                                    }
                                };
                                if bs > self.blocksize {
                                    err = Some(rustmpeg_util::AVERROR_PATCHWELCOME);
                                    break 'blocks;
                                }
                                if bs == 0 || bs > MAX_BLOCKSIZE {
                                    err = Some(-22);
                                    break 'blocks;
                                }
                                self.blocksize = bs;
                                // upstream does not realloc here (buffers sized at header);
                                // blocks only shrink after this point in practice.
                            }
                            FN_QUIT => {
                                self.got_quit = true;
                                break 'blocks;
                            }
                            _ => {}
                        }
                        if cmd == FN_QUIT {
                            break 'blocks;
                        }
                    } else {
                        let channel = self.cur_chan;
                        let mut residual_size = 0i32;
                        if cmd != FN_ZERO {
                            residual_size = get_ur_golomb_shorten(&mut gb, ENERGYSIZE) as i32;
                            if self.version == 0 {
                                residual_size -= 1;
                            }
                            if residual_size > 30 {
                                err = Some(AVERROR_INVALIDDATA);
                                break 'blocks;
                            }
                        }
                        let coffset: i32 = if self.nmean == 0 {
                            self.offset[channel][0]
                        } else {
                            let mut sum: i64 = if self.version < 2 { 0 } else { (self.nmean / 2) as i64 };
                            for i in 0..self.nmean as usize {
                                sum += self.offset[channel][i] as u32 as i64;
                            }
                            let mut co = (sum / self.nmean as i64) as i32;
                            if self.version >= 2 {
                                co = if self.bitshift == 0 { co } else { co >> self.bitshift - 1 >> 1 };
                            }
                            co
                        };
                        if cmd == FN_ZERO {
                            for i in 0..self.blocksize {
                                self.decoded_base[channel][self.nwrap + i] = 0;
                            }
                        } else if let Err(e) = self.decode_subframe_lpc(&mut gb, cmd, channel, residual_size, coffset) {
                            err = Some(e);
                            break 'blocks;
                        }
                        if self.nmean > 0 {
                            let mut sum: i64 = if self.version < 2 { 0 } else { (self.blocksize / 2) as i64 };
                            for i in 0..self.blocksize {
                                sum += self.decoded_base[channel][self.nwrap + i] as i64;
                            }
                            for i in 1..self.nmean as usize {
                                self.offset[channel][i - 1] = self.offset[channel][i];
                            }
                            let last = (self.nmean - 1) as usize;
                            self.offset[channel][last] = if self.version < 2 {
                                (sum / self.blocksize as i64) as i32
                            } else if self.bitshift == 32 {
                                0
                            } else {
                                ((sum / self.blocksize as i64) * (1i64 << self.bitshift)) as i32
                            };
                        }
                        // copy wrap samples: decoded[-i] = decoded[blocksize-i]
                        let nwrap = self.nwrap;
                        for k in 0..nwrap {
                            self.decoded_base[channel][k] = self.decoded_base[channel][k + self.blocksize];
                        }
                        self.fix_bitshift(channel);
                        self.cur_chan += 1;
                        if self.cur_chan == self.channels {
                            produced = true;
                            break 'blocks;
                        }
                    }
                }
                let consumed = gb.get_bits_count();
                let bytes = (consumed / 8) as usize;
                self.bitindex = consumed - (bytes as i32) * 8;
                drop(gb);
                self.bitstream = buf;
                self.bitstream.drain(..bytes.min(self.bitstream.len()));
                if let Some(e) = err {
                    return Err(e);
                }
                if produced {
                    let frame = self.make_frame();
                    self.queue.push_back(frame);
                    self.cur_chan = 0;
                    continue;
                }
                break;
            }
            break;
        }
        Ok(())
    }
}

impl Decoder for ShortenDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.sample_rate = par.sample_rate;
        self.bits_per_coded = par.bits_per_coded_sample;
        if !par.extradata.is_empty() {
            // upstream skips verbatim header parse when extradata present;
            // raw demuxer provides none. Mark handled so read_header skips it.
            self.extradata_header_done = true;
        }
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                self.decode_available(true)
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.bitstream.extend_from_slice(pkt.data());
                self.decode_available(false)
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
        self.bitstream.clear();
        self.bitindex = 0;
        self.got_header = false;
        self.got_quit = false;
        self.max_framesize = 0;
        self.cur_chan = 0;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SHORTEN
    }

    fn name(&self) -> &'static str {
        "shorten"
    }
}
