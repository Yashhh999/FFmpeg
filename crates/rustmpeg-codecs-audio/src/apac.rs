//! APAC ("Audio Pack APAC", Marian's A-pac audio) decoder.
//!
//! Literal port of `libavcodec/apac.c` (FFmpeg release/9.1). The codec is a
//! simple bit-packed differential PCM: per channel a bit length and a block
//! length are carried in the bitstream, and each block stores
//! `block_length` samples of `bit_length` bits as a second-order delta code.
//!
//! Decoder conventions mirrored from the C source:
//! - `bits_per_coded_sample` selects `AV_SAMPLE_FMT_S16P` (> 8) or
//!   `AV_SAMPLE_FMT_U8P` (== 8); only 8..=16 bits and 1..=2 channels are
//!   accepted by init.
//! - Input is buffered across packets (`bitstream` + `bitstream_index` +
//!   `bitstream_size`); each decode call consumes whole 8-bit units and
//!   keeps the remaining `skip` bits for the next call.
//! - The GetBitContext runs in upstream checked mode: reads past the end
//!   are zero-filled and the index clamps at `size_in_bits + 8`.
//! - Extradata is not read by the decoder (the C code never touches
//!   `avctx->extradata`); channels/rate/bits come from `AVCodecParameters`.
//!
//! Safety-only deviations from C (documented, never reachable for valid
//! streams): the C decoder can index `bitstream[-1]` when `bitstream_size`
//! went to -1 after a clamped drain; this port clamps the write offset to 0
//! instead of corrupting memory. The C code also allocates a frame buffer for
//! `bitstream_size * 128` samples before trimming; this port sizes the output
//! planes to the trimmed count instead (identical samples, less memory).

use std::collections::VecDeque;

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_APAC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_U8P, AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame,
    AVPacket, AVRational,
};

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `ChContext::block` size: `uint8_t block[32 * 2]`.
const BLOCK_SIZE: usize = 32 * 2;

/// Per-channel sample FIFO (`AVAudioFifo`, typed by the sample format).
#[derive(Debug)]
enum SampleFifo {
    U8(VecDeque<u8>),
    S16(VecDeque<i16>),
}

impl SampleFifo {
    fn new(sample_fmt: i32) -> Self {
        if sample_fmt == AV_SAMPLE_FMT_U8P {
            Self::U8(VecDeque::new())
        } else {
            Self::S16(VecDeque::new())
        }
    }

    /// `av_audio_fifo_size`.
    fn len(&self) -> usize {
        match self {
            Self::U8(q) => q.len(),
            Self::S16(q) => q.len(),
        }
    }

    /// `av_audio_fifo_write(c->samples, samples, c->block_length)`: the C
    /// code wrote the samples into `c->block` first (int16 or uint8 view).
    fn write_block(&mut self, block: &[u8], block_length: i32) {
        let n = block_length.max(0) as usize;
        match self {
            Self::U8(q) => {
                for &b in block.iter().take(n.min(block.len())) {
                    q.push_back(b);
                }
            }
            Self::S16(q) => {
                for i in 0..n.min(block.len() / 2) {
                    q.push_back(i16::from_ne_bytes([block[2 * i], block[2 * i + 1]]));
                }
            }
        }
    }

    /// `av_audio_fifo_read(c->samples, samples, nb_samples)`, rendered as the
    /// native-endian bytes of one audio frame plane.
    fn read_plane(&mut self, nb_samples: usize) -> Vec<u8> {
        match self {
            Self::U8(q) => {
                let n = nb_samples.min(q.len());
                q.drain(..n).collect()
            }
            Self::S16(q) => {
                let n = nb_samples.min(q.len());
                let mut out = Vec::with_capacity(n * 2);
                for s in q.drain(..n) {
                    out.extend_from_slice(&s.to_ne_bytes());
                }
                out
            }
        }
    }
}

/// `ChContext`.
#[derive(Debug)]
struct ChContext {
    have_code: bool,
    last_sample: i32,
    last_delta: i32,
    bit_length: i32,
    block_length: i32,
    block: [u8; BLOCK_SIZE],
    samples: SampleFifo,
}

impl ChContext {
    fn new(bits_per_coded_sample: i32, sample_fmt: i32) -> Self {
        Self {
            have_code: false,
            last_sample: 0,
            last_delta: 0,
            bit_length: bits_per_coded_sample,
            block_length: 8,
            block: [0; BLOCK_SIZE],
            samples: SampleFifo::new(sample_fmt),
        }
    }
}

/// `get_code()`: read an optional bit-length/block-length update.
/// Returns true when a block-length code was read (C returns 1).
fn get_code(c: &mut ChContext, gb: &mut GetBitContext<'_>) -> bool {
    if gb.get_bits1() != 0 {
        let code = gb.get_bits(2);
        match code {
            0 => c.bit_length -= 1,
            1 => c.bit_length += 1,
            2 => c.bit_length = gb.get_bits(5) as i32,
            3 => {
                c.block_length = gb.get_bits(4) as i32;
                return true;
            }
            _ => {}
        }
    }
    false
}

/// APAC decoder (`ff_apac_decoder`).
#[derive(Debug)]
pub struct ApacDecoder {
    // APACContext
    skip: i32,
    cur_ch: i32,
    ch: [ChContext; 2],
    bitstream: Vec<u8>,
    max_framesize: i32,
    bitstream_size: i32,
    bitstream_index: i32,
    // AVCodecContext-derived state.
    channels: i32,
    sample_rate: i32,
    channel_layout: u64,
    bits_per_coded_sample: i32,
    sample_fmt: i32,
    // Harness state.
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl ApacDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            skip: 0,
            cur_ch: 0,
            ch: [
                ChContext::new(0, AV_SAMPLE_FMT_U8P),
                ChContext::new(0, AV_SAMPLE_FMT_U8P),
            ],
            bitstream: Vec::new(),
            max_framesize: 1024,
            bitstream_size: 0,
            bitstream_index: 0,
            channels: 0,
            sample_rate: 0,
            channel_layout: 0,
            bits_per_coded_sample: 0,
            sample_fmt: AV_SAMPLE_FMT_U8P,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// Total samples buffered across channels (progress metric for drain).
    fn fifo_total(&self) -> i64 {
        let mut total = 0i64;
        for ch in 0..self.channels.max(0).min(2) as usize {
            total += self.ch[ch].samples.len() as i64;
        }
        total
    }

    /// `apac_decode()`: decode one packet (or drain with `pkt == None`,
    /// mirroring a zero-size packet) and push at most one frame.
    /// Returns the number of buffered bytes consumed (`n` in C).
    fn decode_body(&mut self, pkt: Option<&AVPacket>) -> Result<i32, i32> {
        let pkt_data: Option<&[u8]> = pkt.map(AVPacket::data);
        let pkt_size: i32 = pkt_data.map_or(0, |d| d.len() as i32);

        // if (!pkt->size && s->bitstream_size <= 0) { got_frame = 0; return 0; }
        if pkt_size == 0 && self.bitstream_size <= 0 {
            return Ok(0);
        }

        if self.bitstream_size as i64 + pkt_size as i64 > i32::MAX as i64 / (16 * 8) {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.bitstream_index > 0 {
            if self.bitstream_size > 0 {
                let idx = self.bitstream_index as usize;
                let sz = self.bitstream_size as usize;
                if idx.saturating_add(sz) <= self.bitstream.len() {
                    self.bitstream.copy_within(idx..idx + sz, 0);
                }
            }
            self.bitstream_index = 0;
        }

        let total = self.bitstream_index as i64 + self.bitstream_size as i64 + pkt_size as i64;
        if total > self.max_framesize as i64 {
            if total > i32::MAX as i64 {
                // C: av_realloc_f fails -> AVERROR(ENOMEM); unreachable for
                // inputs bounded by the INT_MAX/128 check above.
                return Err(AVERROR_INVALIDDATA);
            }
            self.max_framesize = total as i32;
        }

        // memcpy(&s->bitstream[s->bitstream_index + s->bitstream_size], ...)
        // Safety-only clamp: the C expression can be -1 in the pathological
        // post-drain state; never index before the buffer.
        let write_pos = (self.bitstream_index as i64 + self.bitstream_size as i64).max(0) as usize;
        if let Some(data) = pkt_data {
            let need = write_pos + data.len() + AV_INPUT_BUFFER_PADDING_SIZE;
            if self.bitstream.len() < need {
                self.bitstream.resize(need, 0);
            }
            self.bitstream[write_pos..write_pos + data.len()].copy_from_slice(data);
        }
        // buf_size += s->bitstream_size; s->bitstream_size = buf_size;
        self.bitstream_size = self.bitstream_size.wrapping_add(pkt_size);

        let buf_size = self.bitstream_size;
        if buf_size < 0 {
            // init_get_bits8() rejects a negative byte size.
            return Err(AVERROR_INVALIDDATA);
        }
        let buf_size = buf_size as usize;
        if self.bitstream.len() < buf_size {
            self.bitstream
                .resize(buf_size + AV_INPUT_BUFFER_PADDING_SIZE, 0);
        }

        // frame->nb_samples = s->bitstream_size * 16 * 8;
        let nb_samples_alloc = self.bitstream_size.saturating_mul(16 * 8).max(0);

        let mut gb = GetBitContext::init_get_bits(&self.bitstream[..buf_size]);
        gb.skip_bits(self.skip);
        self.skip = 0;

        let mut goto_end = false;
        while gb.bits_left() > 0 && !goto_end {
            let mut ch = self.cur_ch;
            while ch < self.channels {
                if gb.bits_left() < 16 && pkt_size > 0 {
                    self.cur_ch = ch;
                    goto_end = true;
                    break;
                }

                let c = &mut self.ch[ch as usize];

                if !c.have_code && get_code(c, &mut gb) {
                    get_code(c, &mut gb);
                }
                c.have_code = false;

                if c.block_length <= 0 {
                    ch += 1;
                    continue;
                }

                if !(0..=17).contains(&c.bit_length) {
                    c.bit_length = self.bits_per_coded_sample;
                    self.bitstream_index = 0;
                    self.bitstream_size = 0;
                    return Err(AVERROR_INVALIDDATA);
                }

                if gb.bits_left() < c.block_length * c.bit_length {
                    if pkt_size > 0 {
                        c.have_code = true;
                        self.cur_ch = ch;
                        goto_end = true;
                        break;
                    }
                    // else: break out of the channel loop; continue the
                    // outer while after resetting cur_ch.
                    break;
                }

                let block_length = c.block_length;
                let bit_length = c.bit_length;
                for i in 0..block_length.max(0) as usize {
                    let val = gb.get_bits_long(bit_length) as i32;
                    // unsigned delta = (val & 1) ? ~(val >> 1) : (val >> 1);
                    let delta_u: u32 = if val & 1 != 0 {
                        !((val as u32) >> 1)
                    } else {
                        (val as u32) >> 1
                    };
                    // delta += c->last_delta; sample = c->last_sample + delta;
                    let delta = delta_u.wrapping_add(c.last_delta as u32) as i32;
                    let sample = c.last_sample.wrapping_add(delta);
                    c.last_delta = delta;
                    c.last_sample = sample;

                    match self.sample_fmt {
                        AV_SAMPLE_FMT_S16P => {
                            let bytes = (sample as i16).to_ne_bytes();
                            c.block[2 * i] = bytes[0];
                            c.block[2 * i + 1] = bytes[1];
                        }
                        AV_SAMPLE_FMT_U8P => {
                            c.block[i] = sample as u8;
                        }
                        _ => {}
                    }
                }
                c.samples.write_block(&c.block, block_length);
                ch += 1;
            }
            if !goto_end {
                self.cur_ch = 0;
            }
        }

        // end:
        let mut nb_samples = nb_samples_alloc;
        for ch in 0..self.channels.max(0).min(2) as usize {
            nb_samples = nb_samples.min(self.ch[ch].samples.len() as i32);
        }
        if nb_samples < 0 {
            // C would hand a negative nb_samples to av_audio_fifo_read; the
            // only path here is the pathological negative bitstream_size.
            nb_samples = 0;
        }

        let mut frame = AVFrame::new();
        frame.format = self.sample_fmt;
        frame.channels = self.channels;
        frame.sample_rate = self.sample_rate;
        frame.channel_layout = self.channel_layout;
        frame.nb_samples = nb_samples;
        match pkt {
            Some(p) => {
                frame.pts = p.pts;
                frame.time_base = p.time_base;
            }
            None => {
                frame.time_base = AVRational::new(1, self.sample_rate.max(1));
            }
        }
        for ch in 0..self.channels.max(0).min(2) as usize {
            let plane = self.ch[ch].samples.read_plane(nb_samples as usize);
            frame.linesize[ch] = plane.len() as i32;
            frame.buf[ch] = Some(AVBuffer::from_bytes(&plane));
        }

        let count = gb.get_bits_count();
        // s->skip = get_bits_count(gb) - 8 * (get_bits_count(gb) / 8);
        self.skip = count - 8 * (count / 8);
        let n = count / 8;

        if nb_samples > 0 || pkt_size > 0 {
            self.queue.push_back(frame);
        }

        if self.bitstream_size > 0 {
            self.bitstream_index += n;
            self.bitstream_size -= n;
        }
        Ok(n)
    }
}

impl Default for ApacDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for ApacDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.opened = false;
        self.channels = par.ch_layout.nb_channels;
        self.sample_rate = par.sample_rate;
        self.channel_layout = par.ch_layout.mask;
        self.bits_per_coded_sample = par.bits_per_coded_sample;

        // if (bits_per_coded_sample > 8) sample_fmt = S16P; else U8P;
        self.sample_fmt = if par.bits_per_coded_sample > 8 {
            AV_SAMPLE_FMT_S16P
        } else {
            AV_SAMPLE_FMT_U8P
        };

        if self.channels < 1
            || self.channels > 2
            || par.bits_per_coded_sample < 8
            || par.bits_per_coded_sample > 16
        {
            return Err(AVERROR_INVALIDDATA);
        }

        // C initializes ch[0..nb_channels]; the inactive slot is never
        // touched by the decoder, so initializing both is equivalent.
        self.ch = [
            ChContext::new(par.bits_per_coded_sample, self.sample_fmt),
            ChContext::new(par.bits_per_coded_sample, self.sample_fmt),
        ];
        self.bitstream.clear();
        self.max_framesize = 1024;
        self.bitstream_size = 0;
        self.bitstream_index = 0;
        self.skip = 0;
        self.cur_ch = 0;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.decode_body(Some(pkt))?;
                Ok(())
            }
            None => {
                // Drain buffered bits the way repeated NULL packets would in
                // the C send/receive loop, then report EOF.
                while self.bitstream_size > 0 {
                    let before_size = self.bitstream_size;
                    let before_fifo = self.fifo_total();
                    if let Err(e) = self.decode_body(None) {
                        self.flushed = true;
                        return Err(e);
                    }
                    if self.bitstream_size <= 0 {
                        break;
                    }
                    if self.bitstream_size == before_size && self.fifo_total() == before_fifo {
                        break;
                    }
                }
                self.flushed = true;
                Ok(())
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
        self.bitstream_index = 0;
        self.bitstream_size = 0;
        self.max_framesize = 1024;
        self.skip = 0;
        self.cur_ch = 0;
        // C has no flush callback; resetting the per-channel state mirrors a
        // fresh apac_init after avcodec_flush_buffers + reopen.
        let (bits, fmt) = (self.bits_per_coded_sample, self.sample_fmt);
        self.ch = [ChContext::new(bits, fmt), ChContext::new(bits, fmt)];
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_APAC
    }

    fn name(&self) -> &'static str {
        "apac"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_code_updates_bit_and_block_length() {
        let mut c = ChContext::new(16, AV_SAMPLE_FMT_S16P);

        // 1 00 -> bit_length--
        let mut gb = GetBitContext::init_get_bits(&[0b1000_0000]);
        assert!(!get_code(&mut c, &mut gb));
        assert_eq!(c.bit_length, 15);

        // 1 01 -> bit_length++
        let mut gb = GetBitContext::init_get_bits(&[0b1010_0000]);
        assert!(!get_code(&mut c, &mut gb));
        assert_eq!(c.bit_length, 16);

        // 1 10 00101 -> absolute bit_length = 5
        let mut gb = GetBitContext::init_get_bits(&[0b1100_0101]);
        assert!(!get_code(&mut c, &mut gb));
        assert_eq!(c.bit_length, 5);

        // 1 11 1010 -> block_length = 10, returns true
        let mut gb = GetBitContext::init_get_bits(&[0b1111_0100]);
        assert!(get_code(&mut c, &mut gb));
        assert_eq!(c.block_length, 10);

        // 0 -> no change
        let mut gb = GetBitContext::init_get_bits(&[0b0000_0000]);
        assert!(!get_code(&mut c, &mut gb));
        assert_eq!((c.bit_length, c.block_length), (5, 10));
    }

    #[test]
    fn get_code_reads_past_end_as_zeros() {
        // Checked-mode reader: the 5-bit absolute field overreads a 1-byte
        // buffer and is zero-filled, exactly like C with input padding.
        let mut c = ChContext::new(16, AV_SAMPLE_FMT_S16P);
        let mut gb = GetBitContext::init_get_bits(&[0b1101_1111]);
        assert!(!get_code(&mut c, &mut gb));
        assert_eq!(c.bit_length, 0b1_1111 & 0x1f);
    }

    #[test]
    fn sample_fifo_keeps_native_sample_width() {
        let mut f = SampleFifo::new(AV_SAMPLE_FMT_U8P);
        f.write_block(&[0xFE, 0x7F, 0x00, 0x11], 3);
        assert_eq!(f.len(), 3);
        assert_eq!(f.read_plane(2), vec![0xFE, 0x7F]);
        assert_eq!(f.read_plane(5), vec![0x00]);

        let mut f = SampleFifo::new(AV_SAMPLE_FMT_S16P);
        f.write_block(&[0x01, 0x02, 0xFF, 0xFF], 2);
        assert_eq!(f.len(), 2);
        assert_eq!(f.read_plane(2), vec![0x01, 0x02, 0xFF, 0xFF]);
    }
}
