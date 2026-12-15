//! DST (Digital Stream Transfer) decoder — port of libavcodec/dstdec.c.
//! Output is packed DSD bits in plane 0 (AV_SAMPLE_FMT_DSD layout).

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DST;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket};
use std::collections::VecDeque;

const MAX_CHANNELS: usize = 6;
const MAX_ELEMENTS: usize = 2 * MAX_CHANNELS;

const FSETS_PRED: [[i32; 3]; 3] = [[-8, 0, 0], [-16, 8, 0], [-9, -5, 6]];
const PROBS_PRED: [[i32; 3]; 3] = [[-8, 0, 0], [-16, 8, 0], [-24, 24, -8]];

#[derive(Clone)]
struct Table {
    elements: u32,
    length: [u32; MAX_ELEMENTS],
    coeff: [[i32; 128]; MAX_ELEMENTS],
}

impl Default for Table {
    fn default() -> Self {
        Table { elements: 0, length: [0; MAX_ELEMENTS], coeff: [[0; 128]; MAX_ELEMENTS] }
    }
}

struct ArithCoder {
    a: u32,
    c: u32,
}

fn log2_u32(v: u32) -> u32 {
    31 - v.leading_zeros()
}

fn get_ur_golomb_jpegls(gb: &mut GetBitContext, k: i32) -> i32 {
    // ff_get_ur_golomb_jpegls(gb, k, bits_left, 0): count leading zeros
    // (unary), then read k bits: value = (zeros << k) | bits.
    let mut e: u32 = 0;
    while gb.bits_left() > 0 && gb.get_bits1() == 0 {
        e += 1;
        if e > 31 {
            break;
        }
    }
    if k > 0 {
        e = (e << k) | gb.get_bits(k);
    }
    e as i32
}

fn get_sr_golomb_dst(gb: &mut GetBitContext, k: i32) -> i32 {
    let mut v = get_ur_golomb_jpegls(gb, k);
    if v != 0 && gb.get_bits(1) != 0 {
        v = -v;
    }
    v
}

fn read_map(gb: &mut GetBitContext, t: &mut Table, map: &mut [u32; MAX_CHANNELS], channels: usize) -> Result<(), i32> {
    t.elements = 1;
    map[0] = 0;
    if gb.get_bits(1) == 0 {
        for ch in 1..channels {
            let bits = log2_u32(t.elements) + 1;
            map[ch] = gb.get_bits(bits as i32);
            if map[ch] == t.elements {
                t.elements += 1;
                if t.elements as usize >= MAX_ELEMENTS {
                    return Err(AVERROR_INVALIDDATA);
                }
            } else if map[ch] > t.elements {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    } else {
        for m in map.iter_mut() {
            *m = 0;
        }
    }
    Ok(())
}

fn read_uncoded_coeff(gb: &mut GetBitContext, dst: &mut [i32], elements: usize, coeff_bits: u32, is_signed: bool, offset: i32) {
    for i in 0..elements {
        dst[i] = if is_signed {
            gb.get_sbits(coeff_bits as i32) as i32
        } else {
            gb.get_bits(coeff_bits as i32) as i32
        } + offset;
    }
}

fn read_table(gb: &mut GetBitContext, t: &mut Table, pred: &[[i32; 3]; 3],
              length_bits: u32, coeff_bits: u32, is_signed: bool, offset: i32) -> Result<(), i32> {
    for i in 0..t.elements as usize {
        t.length[i] = gb.get_bits(length_bits as i32) + 1;
        if gb.get_bits(1) == 0 {
            read_uncoded_coeff(gb, &mut t.coeff[i], t.length[i] as usize, coeff_bits, is_signed, offset);
        } else {
            let method = gb.get_bits(2);
            if method == 3 {
                return Err(AVERROR_INVALIDDATA);
            }
            read_uncoded_coeff(gb, &mut t.coeff[i], (method + 1) as usize, coeff_bits, is_signed, offset);
            let lsb_size = gb.get_bits(3);
            let len = t.length[i] as usize;
            for j in (method + 1) as usize..len {
                let mut x = 0i32;
                for k in 0..(method + 1) as usize {
                    x += pred[method as usize][k] * (t.coeff[i][j - k - 1] as u32) as i32;
                }
                let mut c = get_sr_golomb_dst(gb, lsb_size as i32);
                if x >= 0 {
                    c -= (x + 4) / 8;
                } else {
                    c += (-x + 3) / 8;
                }
                if !is_signed && (c < offset || c >= offset + (1 << coeff_bits)) {
                    return Err(AVERROR_INVALIDDATA);
                }
                t.coeff[i][j] = c;
            }
        }
    }
    Ok(())
}

impl ArithCoder {
    fn init(gb: &mut GetBitContext) -> Self {
        ArithCoder { a: 4095, c: gb.get_bits(12) }
    }
    fn get(&mut self, gb: &mut GetBitContext, p: u32) -> i32 {
        let k = (self.a >> 8) | ((self.a >> 7) & 1);
        let q = k * p;
        let a_q = self.a - q;
        let e = (self.c < a_q) as i32;
        if e != 0 {
            self.a = a_q;
        } else {
            self.a = q;
            self.c -= a_q;
        }
        if self.a < 2048 {
            let n = 11 - log2_u32(self.a);
            self.a <<= n;
            self.c = (self.c << n) | gb.get_bits(n as i32);
        }
        e
    }
}

fn prob_dst_x_bit(c: i32) -> u32 {
    // ff_reverse[c & 127] >> 1) + 1 ; ff_reverse = bit-reversed byte table
    let rev = ((c & 127) as u8).reverse_bits() as u32;
    (rev >> 1) + 1
}

fn build_filter(table: &mut [[[i16; 256]; 16]; MAX_ELEMENTS], fsets: &Table) -> Result<(), i32> {
    for i in 0..fsets.elements as usize {
        let length = fsets.length[i] as i32;
        for j in 0..16 {
            let total = (length - j as i32 * 8).clamp(0, 8);
            for k in 0..256usize {
                let mut v: i64 = 0;
                for l in 0..total as usize {
                    v += (((k >> l) & 1) as i32 * 2 - 1) as i64 * fsets.coeff[i][j * 8 + l] as i64;
                }
                if v as i16 as i64 != v {
                    return Err(AVERROR_INVALIDDATA);
                }
                table[i][j][k] = v as i16;
            }
        }
    }
    Ok(())
}

pub struct DstDecoder {
    channels: usize,
    sample_rate: i32,
    fsets: Table,
    probs: Table,
    status: [[u8; 16]; MAX_CHANNELS],
    filter: [[[i16; 256]; 16]; MAX_ELEMENTS],
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl DstDecoder {
    pub fn new() -> Self {
        DstDecoder {
            channels: 0,
            sample_rate: 0,
            fsets: Table::default(),
            probs: Table::default(),
            status: [[0; 16]; MAX_CHANNELS],
            filter: [[[0; 256]; 16]; MAX_ELEMENTS],
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    fn samples_per_frame(&self) -> usize {
        // DST_SAMPLES_PER_FRAME(rate) = 588 * (rate*8/44100)
        (588 * (self.sample_rate as i64 * 8 / 44100)) as usize
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        if data.len() <= 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let channels = self.channels;
        let spf = self.samples_per_frame();
        let nb_samples = spf / 8;
        let mut dsd = vec![0u8; nb_samples * channels];
        let mut gb = GetBitContext::init_get_bits(data);

        if gb.get_bits(1) == 0 {
            let total = nb_samples * channels;
            let n = (data.len() - 1).min(total);
            gb.skip_bits(1);
            if gb.get_bits(6) != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            dsd[..n].copy_from_slice(&data[1..1 + n]);
            for v in dsd[n..].iter_mut() {
                *v = 0x69;
            }
        } else {
            // Segmentation: all three must be 1 (same-seg variants unsupported)
            if gb.get_bits(1) == 0 {
                return Err(AVERROR_PATCHWELCOME);
            }
            if gb.get_bits(1) == 0 {
                return Err(AVERROR_PATCHWELCOME);
            }
            if gb.get_bits(1) == 0 {
                return Err(AVERROR_PATCHWELCOME);
            }
            let same_map = gb.get_bits(1) != 0;
            let mut map_felem = [0u32; MAX_CHANNELS];
            let mut map_pelem = [0u32; MAX_CHANNELS];
            read_map(&mut gb, &mut self.fsets, &mut map_felem, channels)?;
            if same_map {
                self.probs.elements = self.fsets.elements;
                map_pelem = map_felem;
            } else {
                // Not same mapping: read probs map anyway (C requests sample but continues? 
                // C: avpriv_request_sample then read_map; both happen.)
                read_map(&mut gb, &mut self.probs, &mut map_pelem, channels)?;
            }
            let mut half_prob = [0u32; MAX_CHANNELS];
            for ch in 0..channels {
                half_prob[ch] = gb.get_bits(1);
            }
            let mut fsets = std::mem::take(&mut self.fsets);
            let r = read_table(&mut gb, &mut fsets, &FSETS_PRED, 7, 9, true, 0);
            self.fsets = fsets;
            r?;
            let mut probs = std::mem::take(&mut self.probs);
            let r = read_table(&mut gb, &mut probs, &PROBS_PRED, 6, 7, false, 1);
            self.probs = probs;
            r?;
            if gb.get_bits(1) != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut ac = ArithCoder::init(&mut gb);
            build_filter(&mut self.filter, &self.fsets)?;
            for s in self.status.iter_mut() {
                *s = [0xAA; 16];
            }
            let _dst_x_bit = ac.get(&mut gb, prob_dst_x_bit(self.fsets.coeff[0][0]));
            for i in 0..spf {
                for ch in 0..channels {
                    let felem = map_felem[ch] as usize;
                    let filter = &self.filter[felem];
                    let status = &self.status[ch];
                    let mut predict: i32 = 0;
                    for x in 0..16 {
                        predict += filter[x][status[x] as usize] as i32;
                    }
                    let prob = if half_prob[ch] == 0 || i >= self.fsets.length[felem] as usize {
                        let pelem = map_pelem[ch] as usize;
                        let index = (predict.abs() >> 3).min(self.probs.length[pelem] as i32 - 1);
                        self.probs.coeff[pelem][index as usize] as u32
                    } else {
                        128
                    };
                    let residual = ac.get(&mut gb, prob);
                    let v = ((predict >> 15) ^ residual) & 1;
                    dsd[(i >> 3) * channels + ch] |= (v as u8) << (7 - (i & 7));
                    // status shift: two LE u64s
                    let lo = u64::from_le_bytes(self.status[ch][0..8].try_into().unwrap());
                    let hi = u64::from_le_bytes(self.status[ch][8..16].try_into().unwrap());
                    let new_hi = (hi << 1) | (lo >> 63);
                    let new_lo = (lo << 1) | v as u64;
                    self.status[ch][8..16].copy_from_slice(&new_hi.to_le_bytes());
                    self.status[ch][0..8].copy_from_slice(&new_lo.to_le_bytes());
                }
            }
        }

        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("dsd");
        frame.nb_samples = nb_samples as i32;
        frame.channels = channels as i32;
        frame.sample_rate = self.sample_rate;
        frame.buf[0] = Some(AVBuffer::from_bytes(&dsd));
        frame.linesize[0] = dsd.len() as i32;
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Default for DstDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for DstDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.ch_layout.nb_channels > MAX_CHANNELS as i32 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if par.sample_rate > 512 * 44100 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.sample_rate = par.sample_rate;
        let spf = 588 * (par.sample_rate as i64 * 8 / 44100);
        if spf & 7 != 0 {
            return Err(AVERROR_PATCHWELCOME);
        }
        self.channels = par.ch_layout.nb_channels as usize;
        if self.channels == 0 {
            self.channels = 1;
        }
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DST
    }

    fn name(&self) -> &'static str {
        "dst"
    }
}
