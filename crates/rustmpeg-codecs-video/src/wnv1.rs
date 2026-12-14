//! Winnov WNV1 decoder - port of wnv1.c.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_WNV1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

const CODE_TAB: [(i32, u8); 16] = [
    (7, 1), (8, 3), (6, 3), (9, 4), (5, 4), (10, 5), (4, 5),
    (11, 6), (3, 6), (12, 7), (2, 7), (13, 8), (1, 8), (14, 9),
    (0, 9), (15, 8),
];

fn code_vlc() -> &'static VlcTable {
    static T: OnceLock<VlcTable> = OnceLock::new();
    T.get_or_init(|| {
        // VLC_INIT_STATIC_TABLE_FROM_LENGTHS(..., -7, OUTPUT_LE):
        // canonical depth-aligned assignment, symbols offset by -7.
        let mut bits: Vec<u8> = Vec::new();
        let mut codes: Vec<u32> = Vec::new();
        let mut syms: Vec<i32> = Vec::new();
        let mut code: u64 = 0;
        let mut prev_len: i32 = 0;
        for &(sym, len) in CODE_TAB.iter() {
            let d = len as i32;
            if d > prev_len {
                code <<= (d - prev_len) as u32;
            } else if d < prev_len {
                code >>= (prev_len - d) as u32;
            }
            let rev = (code as u32).reverse_bits() >> (32 - d as u32);
            bits.push(len);
            codes.push(rev);
            syms.push(sym - 7);
            code += 1;
            prev_len = d;
        }
        VlcTable::init_sparse_le(9, &bits, &codes, Some(&syms)).unwrap()
    })
}

#[derive(Debug, Default)]
pub struct Wnv1Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Wnv1Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn get_code(gb: &mut GetBitContext, shift: i32, base: i32) -> i32 {
        let v = code_vlc().get_vlc2_le(gb);
        if v == 8 {
            (gb.get_bits_le(8 - shift) as i32) << shift
        } else {
            base + v * (1 << shift)
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let width = self.width;
        let height = self.height;
        if (data.len() as i32) < 8 + height * (width / 2) / 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let hdr = data[2] >> 4;
        let shift = if hdr == 6 {
            2
        } else {
            (8 - hdr as i32).clamp(1, 4)
        };
        let mut gb = GetBitContext::init_get_bits(&data[8..]);
        let cw = (width / 2) as usize;
        let mut y = vec![0u8; (width * height) as usize];
        let mut u = vec![0u8; cw * height as usize];
        let mut v = vec![0u8; cw * height as usize];
        let (mut prev_y, mut prev_u, mut prev_v) = (0i32, 0i32, 0i32);
        for j in 0..height as usize {
            for i in 0..cw {
                let yv0 = Self::get_code(&mut gb, shift, prev_y);
                y[j * (width as usize) + i * 2] = yv0 as u8;
                prev_u = Self::get_code(&mut gb, shift, prev_u);
                u[j * cw + i] = prev_u as u8;
                prev_y = Self::get_code(&mut gb, shift, yv0);
                y[j * (width as usize) + i * 2 + 1] = prev_y as u8;
                prev_v = Self::get_code(&mut gb, shift, prev_v);
                v[j * cw + i] = prev_v as u8;
            }
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = 5; // YUV422P
        frame.buf[0] = Some(AVBuffer::from_bytes(&y));
        frame.buf[1] = Some(AVBuffer::from_bytes(&u));
        frame.buf[2] = Some(AVBuffer::from_bytes(&v));
        frame.linesize[0] = width;
        frame.linesize[1] = width / 2;
        frame.linesize[2] = width / 2;
        Ok(frame)
    }
}

impl Decoder for Wnv1Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        let _ = code_vlc();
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
                let f = self.decode(pkt.data())?;
                self.queue.push_back(f);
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_WNV1
    }
    fn name(&self) -> &'static str {
        "wnv1"
    }
}
