//! RealAudio Lossless decoder - literal port of `libavcodec/ralf.c` from
//! release/9.1 (plus the `ralfdata.h` VLC code-length tables in
//! [`crate::ralf_tables`]).
//!
//! Every decode path is integer arithmetic; the output is `S16P`. Packets of
//! exactly 8192 bytes are stored and completed by the following packet
//! (`ctx->has_pkt`), exactly like the C decoder.

use crate::ralf_tables::{
    BIAS_DEF, CODING_MODE_DEF, FILTER_COEFFS_DEF, FILTER_PARAM_DEF, LONG_CODES_DEF, SHORT_CODES_DEF,
};
use rustmpeg_bitstream::golomb::get_ue_golomb;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{ff_vlc_init_sparse, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RALF;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::char::av_log2;
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
    AV_SAMPLE_FMT_S16P,
};
use std::collections::VecDeque;

const FILTER_NONE: i32 = 0;
const FILTER_RAW: i32 = 642;

const RALF_MAX_PKT_SIZE: usize = 8192;
const MAX_ELEMS: usize = 644;

const FILTERPARAM_ELEMENTS: usize = 643;
const BIAS_ELEMENTS: usize = 255;
const CODING_MODE_ELEMENTS: usize = 140;
const FILTER_COEFFS_ELEMENTS: usize = 43;
const SHORT_CODES_ELEMENTS: usize = 169;
const LONG_CODES_ELEMENTS: usize = 441;

/// `VLCSet`.
#[derive(Debug)]
struct VlcSet {
    filter_params: VlcTable,
    bias: VlcTable,
    coding_mode: VlcTable,
    filter_coeffs: Vec<Vec<VlcTable>>,
    short_codes: Vec<VlcTable>,
    long_codes: Vec<VlcTable>,
}

/// `init_ralf_vlc()`: expand nibble-packed code lengths and build a sparse
/// VLC with canonical codes.
fn init_ralf_vlc(data: &[u8], elems: usize) -> Result<VlcTable, i32> {
    let mut lens = [0u8; MAX_ELEMS];
    let mut codes = [0u32; MAX_ELEMS];
    let mut counts = [0i32; 17];
    let mut prefixes = [0i32; 18];
    let mut max_bits = 0i32;
    let mut nb = 0usize;
    let mut di = 0usize;

    for i in 0..elems {
        let byte = data.get(di).copied().unwrap_or(0);
        let cur_len = (if nb != 0 { byte & 0xF } else { byte >> 4 }) + 1;
        counts[cur_len as usize] += 1;
        max_bits = max_bits.max(cur_len as i32);
        lens[i] = cur_len;
        di += nb;
        nb ^= 1;
    }
    prefixes[1] = 0;
    for i in 1..=16 {
        prefixes[i + 1] = (prefixes[i] + counts[i]) << 1;
    }
    for i in 0..elems {
        let l = lens[i] as usize;
        codes[i] = prefixes[l] as u32;
        prefixes[l] += 1;
    }

    ff_vlc_init_sparse(
        max_bits.min(9),
        &lens[..elems],
        &codes[..elems],
        None,
    )
}

/// `extend_code()`.
fn extend_code(gb: &mut GetBitContext, mut val: i32, range: i32, bits: i32) -> i32 {
    if val == 0 {
        // C: get_ue_golomb() may return AVERROR_INVALIDDATA, which the
        // caller then uses as an ordinary int.
        let ue = match get_ue_golomb(gb) {
            Ok(v) => v,
            Err(e) => e,
        };
        val = -range - ue;
    } else if val == range * 2 {
        let ue = match get_ue_golomb(gb) {
            Ok(v) => v,
            Err(e) => e,
        };
        val = range + ue;
    } else {
        val -= range;
    }
    if bits != 0 {
        val = (((val as u32) << bits) | gb.get_bits(bits)) as i32;
    }
    val
}

/// `get_unary()` from `unary.h`.
fn get_unary(gb: &mut GetBitContext, stop: u32, len: i32) -> i32 {
    let mut i = 0;
    while i < len && gb.get_bits1() != stop {
        i += 1;
    }
    i
}

/// Minimal checked-mode big-endian bit reader with an explicit bit size,
/// mirroring `GetBitContext` exactly for the block-table parse in
/// `decode_frame` (C calls `init_get_bits(&gb, src + 2, table_size)` where
/// `table_size` is a *bit* count).
struct TableBits<'a> {
    buffer: &'a [u8],
    index: i32,
    size_in_bits: i32,
    size_in_bits_plus8: i32,
}

impl<'a> TableBits<'a> {
    fn new(buffer: &'a [u8], bit_size: i32) -> Self {
        Self {
            buffer,
            index: 0,
            size_in_bits: bit_size,
            size_in_bits_plus8: bit_size + 8,
        }
    }

    fn byte_at(&self, i: usize) -> u32 {
        self.buffer.get(i).copied().unwrap_or(0) as u32
    }

    /// `UPDATE_CACHE` (BE, 32-bit load shifted by the bit offset).
    fn cache(&self) -> u32 {
        let p = (self.index >> 3) as usize;
        let v = (self.byte_at(p) << 24)
            | (self.byte_at(p + 1) << 16)
            | (self.byte_at(p + 2) << 8)
            | self.byte_at(p + 3);
        v << (self.index & 7)
    }

    fn get_bits(&mut self, n: i32) -> u32 {
        debug_assert!((0..=25).contains(&n));
        if n <= 0 {
            return 0;
        }
        let v = self.cache() >> (32 - n as u32);
        self.index = (self.index + n).min(self.size_in_bits_plus8);
        v
    }

    fn get_bits1(&mut self) -> u32 {
        self.get_bits(1)
    }

    fn bits_left(&self) -> i32 {
        self.size_in_bits - self.index
    }
}

/// `RALFContext` + packet queue.
#[derive(Debug)]
pub struct RalfDecoder {
    queue: VecDeque<Vec<u8>>,
    eof: bool,
    opened: bool,

    version: i32,
    max_frame_size: usize,
    sets: Vec<VlcSet>,
    channel_data: [Vec<i32>; 2],

    filter_params: i32,
    filter_length: i32,
    filter_bits: i32,
    filter: [i32; 64],

    bias: [u32; 2],

    sample_offset: usize,
    block_size: Vec<i32>,
    block_pts: Vec<i32>,

    pkt: Vec<u8>,
    has_pkt: bool,

    channels: i32,
    sample_rate: i32,
}

impl RalfDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            eof: false,
            opened: false,
            version: 0,
            max_frame_size: 0,
            sets: Vec::new(),
            channel_data: [vec![0; 4096], vec![0; 4096]],
            filter_params: 0,
            filter_length: 0,
            filter_bits: 0,
            filter: [0; 64],
            bias: [0; 2],
            sample_offset: 0,
            block_size: vec![0; 1 << 12],
            block_pts: vec![0; 1 << 12],
            pkt: vec![0; 16384],
            has_pkt: false,
            channels: 0,
            sample_rate: 0,
        }
    }

    /// `decode_init()`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ex = &par.extradata;
        if ex.len() < 24 || &ex[..4] != b"LSD:" {
            return Err(AVERROR_INVALIDDATA);
        }
        self.version = i32::from(u16::from_be_bytes([ex[4], ex[5]]));
        if self.version != 0x103 {
            return Err(AVERROR_PATCHWELCOME);
        }
        let channels = u16::from_be_bytes([ex[8], ex[9]]) as i32;
        let sample_rate = i32::from_be_bytes([ex[12], ex[13], ex[14], ex[15]]);
        if !(1..=2).contains(&channels) || !(8000..=96000).contains(&sample_rate) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channels = channels;
        self.sample_rate = sample_rate;

        let max_frame_size = i32::from_be_bytes([ex[16], ex[17], ex[18], ex[19]]) as i64;
        if max_frame_size > (1 << 20) || max_frame_size == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.max_frame_size = max_frame_size.max(sample_rate as i64) as usize;

        self.sets.clear();
        for i in 0..3 {
            let mut filter_coeffs = Vec::with_capacity(10);
            for j in 0..10 {
                let mut row = Vec::with_capacity(11);
                for k in 0..11 {
                    row.push(init_ralf_vlc(
                        &FILTER_COEFFS_DEF[i][j][k],
                        FILTER_COEFFS_ELEMENTS,
                    )?);
                }
                filter_coeffs.push(row);
            }
            let mut short_codes = Vec::with_capacity(15);
            for j in 0..15 {
                short_codes.push(init_ralf_vlc(&SHORT_CODES_DEF[i][j], SHORT_CODES_ELEMENTS)?);
            }
            let mut long_codes = Vec::with_capacity(125);
            for j in 0..125 {
                long_codes.push(init_ralf_vlc(&LONG_CODES_DEF[i][j], LONG_CODES_ELEMENTS)?);
            }
            self.sets.push(VlcSet {
                filter_params: init_ralf_vlc(&FILTER_PARAM_DEF[i], FILTERPARAM_ELEMENTS)?,
                bias: init_ralf_vlc(&BIAS_DEF[i], BIAS_ELEMENTS)?,
                coding_mode: init_ralf_vlc(&CODING_MODE_DEF[i], CODING_MODE_ELEMENTS)?,
                filter_coeffs,
                short_codes,
                long_codes,
            });
        }
        Ok(())
    }

    /// `decode_channel()`.
    fn decode_channel(
        &mut self,
        gb: &mut GetBitContext,
        ch: usize,
        length: usize,
        mode: usize,
        bits: i32,
    ) -> Result<(), i32> {
        self.filter_params = self.sets[mode].filter_params.get_vlc2(gb, 2);
        if self.filter_params > 1 {
            self.filter_bits = (self.filter_params - 2) >> 6;
            self.filter_length = self.filter_params - (self.filter_bits << 6) - 1;
        }

        if self.filter_params == FILTER_RAW {
            for i in 0..length {
                self.channel_data[ch][i] = gb.get_bits(bits) as i32;
            }
            self.bias[ch] = 0;
            return Ok(());
        }

        let bias_code = self.sets[mode].bias.get_vlc2(gb, 2);
        self.bias[ch] = extend_code(gb, bias_code, 127, 4) as u32;

        if self.filter_params == FILTER_NONE {
            self.channel_data[ch][..length].fill(0);
            return Ok(());
        }

        if self.filter_params > 1 {
            let mut cmode = 0i32;
            let mut coeff = 0i32;
            let add_bits = self.filter_bits;

            for i in 0..self.filter_length as usize {
                let vlc_idx = (cmode + 5) as usize;
                let t = self.sets[mode].filter_coeffs[self.filter_bits as usize][vlc_idx]
                    .get_vlc2(gb, 2);
                let t = extend_code(gb, t, 21, add_bits);
                if cmode == 0 {
                    coeff = coeff.wrapping_sub((12u32 << add_bits) as i32);
                }
                coeff = (t as u32).wrapping_sub(coeff as u32) as i32;
                self.filter[i] = coeff;

                cmode = coeff >> add_bits;
                if cmode < 0 {
                    cmode = -1 - av_log2((-cmode) as u32);
                    if cmode < -5 {
                        cmode = -5;
                    }
                } else if cmode > 0 {
                    cmode = 1 + av_log2(cmode as u32);
                    if cmode > 5 {
                        cmode = 5;
                    }
                }
            }
        }

        let code_params = self.sets[mode].coding_mode.get_vlc2(gb, 2);
        let (add_bits, range, range2, long): (i32, i32, i32, bool) = if code_params >= 15 {
            let mut add_bits = ((code_params / 5 - 3) / 2).clamp(0, 10);
            if add_bits > 9 && (code_params % 5) != 2 {
                add_bits -= 1;
            }
            (add_bits, 10, 21, true)
        } else {
            (0, 6, 13, false)
        };
        let code_idx = if long {
            (code_params - 15) as usize
        } else {
            code_params as usize
        };

        let mut i = 0;
        while i < length {
            let t = if long {
                self.sets[mode].long_codes[code_idx].get_vlc2(gb, 2)
            } else {
                self.sets[mode].short_codes[code_idx].get_vlc2(gb, 2)
            };
            let code1 = t / range2;
            let code2 = t % range2;
            let mut v0 = (extend_code(gb, code1, range, 0) as u32)
                .wrapping_mul(1u32 << add_bits) as i32;
            let mut v1 = (extend_code(gb, code2, range, 0) as u32)
                .wrapping_mul(1u32 << add_bits) as i32;
            if add_bits != 0 {
                v0 |= gb.get_bits(add_bits) as i32;
                v1 |= gb.get_bits(add_bits) as i32;
            }
            self.channel_data[ch][i] = v0;
            self.channel_data[ch][i + 1] = v1;
            i += 2;
        }

        Ok(())
    }

    /// `apply_lpc()`.
    fn apply_lpc(&mut self, ch: usize, length: usize, bits: i32) {
        let bias = 1i32 << (self.filter_bits - 1);
        let max_clip = (1i32 << bits) - 1;
        let min_clip = -max_clip - 1;

        for i in 1..length {
            let flen = (self.filter_length as usize).min(i);
            let mut acc: i32 = 0;
            for j in 0..flen {
                acc = acc.wrapping_add(
                    (self.filter[j] as u32)
                        .wrapping_mul(self.channel_data[ch][i - j - 1] as u32)
                        as i32,
                );
            }
            if acc < 0 {
                acc = acc.wrapping_add(bias).wrapping_sub(1) >> self.filter_bits;
                acc = acc.max(min_clip);
            } else {
                acc = ((acc as u32).wrapping_add(bias as u32) >> self.filter_bits) as i32;
                acc = acc.min(max_clip);
            }
            self.channel_data[ch][i] = self.channel_data[ch][i].wrapping_add(acc);
        }
    }

    /// `decode_block()`: appends `len` samples of every channel to `out`.
    fn decode_block(
        &mut self,
        gb: &mut GetBitContext,
        out: &mut [Vec<i16>; 2],
    ) -> Result<(), i32> {
        let mut len = 12 - get_unary(gb, 0, 6);
        if len <= 7 {
            len ^= 1; // codes for length = 6 and 7 are swapped
        }
        let len = 1usize << len;

        if self.sample_offset + len > self.max_frame_size {
            return Err(AVERROR_INVALIDDATA);
        }

        let dmode = if self.channels > 1 {
            gb.get_bits(2) as i32 + 1
        } else {
            0
        };
        let mode = [if dmode == 4 { 1 } else { 0 }, if dmode >= 2 { 2 } else { 0 }];
        let bits = [16, if mode[1] == 2 { 17 } else { 16 }];

        for ch in 0..self.channels as usize {
            self.decode_channel(gb, ch, len, mode[ch], bits[ch])?;
            if self.filter_params > 1 && self.filter_params != FILTER_RAW {
                self.filter_bits += 3;
                self.apply_lpc(ch, len, bits[ch]);
            }
            if gb.bits_left() < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        let n0 = out[0].len();
        match dmode {
            0 => {
                for i in 0..len {
                    out[0].push((self.channel_data[0][i].wrapping_add(self.bias[0] as i32)) as i16);
                }
            }
            1 => {
                for i in 0..len {
                    out[0].push((self.channel_data[0][i].wrapping_add(self.bias[0] as i32)) as i16);
                    out[1].push((self.channel_data[1][i].wrapping_add(self.bias[1] as i32)) as i16);
                }
            }
            2 => {
                for i in 0..len {
                    let t0 = self.channel_data[0][i].wrapping_add(self.bias[0] as i32);
                    self.channel_data[0][i] = t0;
                    out[0].push(t0 as i16);
                    out[1].push(
                        t0.wrapping_sub(self.channel_data[1][i].wrapping_add(self.bias[1] as i32))
                            as i16,
                    );
                }
            }
            3 => {
                for i in 0..len {
                    let t = self.channel_data[0][i].wrapping_add(self.bias[0] as i32) as u32;
                    let t2 = self.channel_data[1][i].wrapping_add(self.bias[1] as i32) as u32;
                    out[0].push(t.wrapping_add(t2) as i16);
                    out[1].push(t as i16);
                }
            }
            _ => {
                // dmode == 4
                for i in 0..len {
                    let t = self.channel_data[1][i].wrapping_add(self.bias[1] as i32) as u32;
                    let t2 = (self.channel_data[0][i].wrapping_add(self.bias[0] as i32) as u32)
                        .wrapping_mul(2)
                        | (t & 1);
                    out[0].push(((t2.wrapping_add(t)) as i32 / 2) as i16);
                    out[1].push(((t2.wrapping_sub(t)) as i32 / 2) as i16);
                }
            }
        }
        debug_assert!(dmode == 0 || out[1].len() == n0 + len);

        self.sample_offset += len;
        Ok(())
    }

    /// `decode_frame()`: one packet -> optional frame.
    fn decode_packet(&mut self, packet: &[u8]) -> Result<Option<AVFrame>, i32> {
        let mut combined = std::mem::take(&mut self.pkt);
        let (src, src_size): (&[u8], usize) = if self.has_pkt {
            self.has_pkt = false;
            // AV_RB16(packet) without panicking on short packets.
            let table_size_first = u16::from_be_bytes([
                packet.first().copied().unwrap_or(0),
                packet.get(1).copied().unwrap_or(0),
            ]);
            let table_bytes = ((table_size_first as u32 + 7) >> 3) as usize;
            if table_bytes + 3 > packet.len() || packet.len() > RALF_MAX_PKT_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            if combined.get(..2 + table_bytes) != packet.get(..2 + table_bytes) {
                return Err(AVERROR_INVALIDDATA);
            }
            let n = packet.len() - 2 - table_bytes;
            if combined.len() < RALF_MAX_PKT_SIZE + n {
                combined.resize(RALF_MAX_PKT_SIZE + n, 0);
            }
            combined[RALF_MAX_PKT_SIZE..RALF_MAX_PKT_SIZE + n]
                .copy_from_slice(&packet[2 + table_bytes..]);
            (&combined, RALF_MAX_PKT_SIZE + packet.len())
        } else {
            if packet.len() == RALF_MAX_PKT_SIZE {
                combined.clear();
                combined.extend_from_slice(packet);
                combined.resize(16384, 0);
                self.pkt = combined;
                self.has_pkt = true;
                return Ok(None);
            }
            (packet, packet.len())
        };

        let res = self.decode_stream(src, src_size);
        self.pkt = combined;
        res
    }

    /// Body of `decode_frame()` after the packet-assembly step.
    fn decode_stream(&mut self, src: &[u8], src_size: usize) -> Result<Option<AVFrame>, i32> {
        if src_size < 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        let table_size = u16::from_be_bytes([src[0], src[1]]) as i32;
        let table_bytes = ((table_size + 7) >> 3) as usize;
        if src_size < table_bytes + 3 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut tb = TableBits::new(&src[2..], table_size);
        let mut num_blocks = 0usize;
        while tb.bits_left() > 0 {
            if num_blocks >= self.block_size.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            self.block_size[num_blocks] = tb.get_bits(13 + self.channels) as i32;
            if tb.get_bits1() != 0 {
                self.block_pts[num_blocks] = tb.get_bits(9) as i32;
            } else {
                self.block_pts[num_blocks] = 0;
            }
            num_blocks += 1;
        }

        let mut out: [Vec<i16>; 2] = [Vec::new(), Vec::new()];
        let mut block_pointer = table_bytes + 2;
        let mut bytes_left = src_size - table_bytes - 2;
        self.sample_offset = 0;
        for i in 0..num_blocks {
            let bsize = self.block_size[i];
            if bsize < 0 || bytes_left < bsize as usize {
                break;
            }
            let mut gb = GetBitContext::init_get_bits(
                &src[block_pointer..block_pointer + bsize as usize],
            );
            if self.decode_block(&mut gb, &mut out).is_err() {
                break;
            }
            block_pointer += bsize as usize;
            bytes_left -= bsize as usize;
        }

        if self.sample_offset == 0 {
            return Ok(None);
        }

        let mut frame = AVFrame::new();
        frame.nb_samples = self.sample_offset as i32;
        frame.format = AV_SAMPLE_FMT_S16P;
        frame.channels = self.channels;
        frame.ch_layout.nb_channels = self.channels;
        frame.sample_rate = self.sample_rate;
        frame.channel_layout = if self.channels == 2 { 3 } else { 1 };
        for ch in 0..self.channels as usize {
            let bytes: Vec<u8> = out[ch].iter().flat_map(|v| v.to_le_bytes()).collect();
            frame.linesize[ch] = bytes.len() as i32;
            frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
        }
        Ok(Some(frame))
    }
}

impl Default for RalfDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for RalfDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)?;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.eof = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.queue.push_back(pkt.data().to_vec());
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        loop {
            let pkt = match self.queue.pop_front() {
                Some(p) => p,
                None => {
                    return Err(if self.eof { AVERROR_EOF } else { AVERROR_EAGAIN });
                }
            };
            if let Some(f) = self.decode_packet(&pkt)? {
                return Ok(f);
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RALF
    }

    fn name(&self) -> &'static str {
        "real_ralf"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RALF;

    fn par_with(extradata: Vec<u8>) -> AVCodecParameters {
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_RALF);
        par.extradata = extradata;
        par
    }

    fn good_extradata() -> Vec<u8> {
        let mut ex = vec![0u8; 24];
        ex[..4].copy_from_slice(b"LSD:");
        ex[4..6].copy_from_slice(&0x0103u16.to_be_bytes());
        ex[8..10].copy_from_slice(&2u16.to_be_bytes());
        ex[12..16].copy_from_slice(&44100u32.to_be_bytes());
        ex[16..20].copy_from_slice(&16384u32.to_be_bytes());
        ex
    }

    #[test]
    fn init_rejects_bad_extradata() {
        let mut d = RalfDecoder::new();
        assert_eq!(d.open(&par_with(vec![0; 24])), Err(AVERROR_INVALIDDATA));
        let mut ex = good_extradata();
        ex[4..6].copy_from_slice(&0x0102u16.to_be_bytes());
        assert_eq!(d.open(&par_with(ex)), Err(AVERROR_PATCHWELCOME));
        let mut ex = good_extradata();
        ex[8..10].copy_from_slice(&3u16.to_be_bytes());
        assert_eq!(d.open(&par_with(ex)), Err(AVERROR_INVALIDDATA));
        let mut ex = good_extradata();
        ex[16..20].copy_from_slice(&0u32.to_be_bytes());
        assert_eq!(d.open(&par_with(ex)), Err(AVERROR_INVALIDDATA));
        assert!(d.open(&par_with(good_extradata())).is_ok());
    }

    #[test]
    fn garbage_never_panics() {
        let mut d = RalfDecoder::new();
        d.open(&par_with(good_extradata())).unwrap();
        let mut x = 0x1234_5678u32;
        for len in [0usize, 1, 2, 3, 5, 16, 100, 8192, 8193] {
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    (x >> 24) as u8
                })
                .collect();
            let _ = d.send_packet(Some(&AVPacket::new(&data)));
            while d.receive_frame().is_ok() {}
        }
        let _ = d.send_packet(None);
        while d.receive_frame().is_ok() {}
    }
}
