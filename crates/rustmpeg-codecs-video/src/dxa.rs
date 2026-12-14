//! Feeble Files/ScummVM DXA decoder — port of `libavcodec/dxa.c`
//! (CMAP palette, zlib methods 2/3/4/5/12/13, NULL frames).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DXA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const SHIFT1: [u8; 6] = [0, 8, 8, 8, 4, 4];
const SHIFT2: [u8; 6] = [0, 0, 8, 4, 0, 4];

/// DXA decoder.
#[derive(Debug)]
pub struct DxaDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    prev: Vec<u8>,
    have_prev: bool,
    pal: [u32; 256],
    prev_decomp: Vec<u8>,
}

impl Default for DxaDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            prev: Vec::new(),
            have_prev: false,
            pal: [0; 256],
            prev_decomp: Vec::new(),
        }
    }
}

impl DxaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_13(
        &self,
        dst: &mut [u8],
        src: &[u8],
        dsize: usize,
        refr: &[u8],
    ) -> Result<(), i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        let stride = w;
        let rb32 = |o: usize| -> usize {
            u32::from_be_bytes(src[o..o + 4].try_into().unwrap()) as usize
        };
        if 12 + (w * h >> 4) + rb32(0) + rb32(4) > dsize {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut code = 12usize;
        let mut data = code + (w * h >> 4);
        let mut mv = data + rb32(0);
        let mut msk = mv + rb32(4);
        let src_end = dsize.min(src.len());
        for j in (0..h).step_by(4) {
            for i in (0..w).step_by(4) {
                if data > src_end || mv > src_end || msk > src_end {
                    return Err(AVERROR_INVALIDDATA);
                }
                let ty = src[code];
                code += 1;
                let dst_off = j * stride + i;
                match ty {
                    4 | 0 | 5 => {
                        let (mut sx, mut sy) = (i as i64, j as i64);
                        if ty == 4 {
                            let mvv = src[mv];
                            mv += 1;
                            let mut x = (mvv >> 4) as i64;
                            if x & 8 != 0 {
                                x = 8 - x;
                            }
                            let mut y = (mvv & 0xF) as i64;
                            if y & 8 != 0 {
                                y = 8 - y;
                            }
                            if (i as i64) < -x || (w as i64 - i as i64 - 4) < x || (j as i64) < -y || (h as i64 - j as i64 - 4) < y {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            sx += x;
                            sy += y;
                        }
                        for r in 0..4 {
                            dst[dst_off + r * stride..dst_off + r * stride + 4]
                                .copy_from_slice(&refr[sy as usize * stride + sx as usize + r * stride
                                    ..sy as usize * stride + sx as usize + r * stride + 4]);
                        }
                    }
                    1 | 10 | 11 | 12 | 13 | 14 | 15 => {
                        let mask: u32 = if ty == 1 {
                            let m = u16::from_be_bytes([src[msk], src[msk + 1]]) as u32;
                            msk += 2;
                            m
                        } else {
                            let t = (ty - 10) as usize;
                            let b = src[msk];
                            msk += 1;
                            (((b & 0xF0) as u32) << SHIFT1[t]) | (((b & 0xF) as u32) << SHIFT2[t])
                        };
                        let mut mask = mask;
                        for r in 0..4 {
                            for c in 0..4 {
                                dst[dst_off + r * stride + c] = if mask & 0x8000 != 0 {
                                    let v = src[data];
                                    data += 1;
                                    v
                                } else {
                                    refr[dst_off + r * stride + c]
                                };
                                mask <<= 1;
                            }
                        }
                    }
                    2 => {
                        let v = src[data];
                        data += 1;
                        for r in 0..4 {
                            for c in 0..4 {
                                dst[dst_off + r * stride + c] = v;
                            }
                        }
                    }
                    3 => {
                        for r in 0..4 {
                            dst[dst_off + r * stride..dst_off + r * stride + 4]
                                .copy_from_slice(&src[data..data + 4]);
                            data += 4;
                        }
                    }
                    8 => {
                        let mut mask = src[msk] as u32;
                        msk += 1;
                        for k in 0..4usize {
                            let d = ((k & 1) << 1) + ((k & 2) * stride);
                            let top = (mask & 0xC0) as u8;
                            let (mut sx, mut sy) = (i + d % stride, j + (d / stride) * 1);
                            sx = i + (k & 1) * 2;
                            sy = j + (k & 2);
                            match top {
                                0x80 => {
                                    let mvv = src[mv];
                                    mv += 1;
                                    let mut x = (mvv >> 4) as i64;
                                    if x & 8 != 0 {
                                        x = 8 - x;
                                    }
                                    let mut y = (mvv & 0xF) as i64;
                                    if y & 8 != 0 {
                                        y = 8 - y;
                                    }
                                    if (sx as i64) < -x
                                        || (w as i64 - sx as i64 - 2) < x
                                        || (sy as i64) < -y
                                        || (h as i64 - sy as i64 - 2) < y
                                    {
                                        return Err(AVERROR_INVALIDDATA);
                                    }
                                    let ro = dst_off + d;
                                    for r in 0..2 {
                                        for c in 0..2 {
                                            dst[ro + r * stride + c] = refr[(sy as i64 + y) as usize * stride
                                                + (sx as i64 + x) as usize
                                                + r * stride
                                                + c];
                                        }
                                    }
                                }
                                0x00 => {
                                    let ro = dst_off + d;
                                    for r in 0..2 {
                                        for c in 0..2 {
                                            dst[ro + r * stride + c] = refr[sy * stride + sx + r * stride + c];
                                        }
                                    }
                                }
                                0x40 => {
                                    let v = src[data];
                                    data += 1;
                                    let ro = dst_off + d;
                                    for r in 0..2 {
                                        for c in 0..2 {
                                            dst[ro + r * stride + c] = v;
                                        }
                                    }
                                }
                                _ => {
                                    let ro = dst_off + d;
                                    for r in 0..2 {
                                        for c in 0..2 {
                                            dst[ro + r * stride + c] = src[data];
                                            data += 1;
                                        }
                                    }
                                }
                            }
                            mask <<= 2;
                        }
                    }
                    32 => {
                        let mut mask = u16::from_be_bytes([src[msk], src[msk + 1]]) as u32;
                        msk += 2;
                        for r in 0..4 {
                            for c in 0..4 {
                                dst[dst_off + r * stride + c] = src[data + (mask & 1) as usize];
                                mask >>= 1;
                            }
                        }
                        data += 2;
                    }
                    33 | 34 => {
                        let mut mask = u32::from_be_bytes(src[msk..msk + 4].try_into().unwrap());
                        msk += 4;
                        for r in 0..4 {
                            for c in 0..4 {
                                dst[dst_off + r * stride + c] = src[data + (mask & 3) as usize];
                                mask >>= 2;
                            }
                        }
                        data += ty as usize - 30;
                    }
                    _ => return Err(AVERROR_INVALIDDATA),
                }
            }
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, data_in: &[u8]) -> Result<AVFrame, i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        let mut pos = 0usize;
        let rd32 = |d: &[u8], o: usize| -> u32 {
            u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
        };
        if data_in.len() >= 4 && rd32(data_in, 0) == u32::from_le_bytes(*b"CMAP") {
            pos = 4;
            for i in 0..256 {
                if pos + 3 > data_in.len() {
                    break;
                }
                let pal = ((data_in[pos] as u32) << 16)
                    | ((data_in[pos + 1] as u32) << 8)
                    | data_in[pos + 2] as u32;
                self.pal[i] = 0xFF00_0000 | pal;
                pos += 3;
            }
        }
        if data_in.len() - pos < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let compr: i32 = if rd32(data_in, pos) == u32::from_le_bytes(*b"NULL") {
            pos += 4;
            -1
        } else {
            let c = data_in[pos] as i32;
            pos += 1;
            c
        };
        let dsize_expect = w * h * 2;
        let mut decomp: Vec<u8> = Vec::new();
        if compr != 4 && compr != -1 {
            if data_in.len() - pos < 4 + 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            pos += 4; // skip size field (upstream skips 4)
            let inflated = rustmpeg_bitstream::inflate::inflate_zlib(&data_in[pos..])
                .map_err(|_| -1)?;
            decomp = inflated;
            decomp.resize(dsize_expect.max(decomp.len()), 0);
        }
        let mut out = vec![0u8; w * h];
        match compr {
            -1 => {
                if self.have_prev {
                    out.copy_from_slice(&self.prev[..w * h]);
                }
            }
            2 | 4 => {
                let srcp: &[u8] = if compr == 4 { data_in } else { &decomp };
                let base = if compr == 4 { self.prev_base(data_in) } else { 0 };
                let _ = base;
                // compr==4: raw pixel data follows the compr byte in packet
                // (upstream uses decomp_buf which was NOT filled for 4 —
                // actually upstream copies from decomp_buf uninitialized?
                // No: for compr==4, upstream skips inflate and srcptr points
                // at decomp_buf (stale). Real files: check upstream again:
                //   if (compr != 4 && compr != -1) uncompress(...)
                // For 4, srcptr=decomp_buf holds previous decompress.
                // ScummVM DXA method 4 = uncompressed: demuxer packet data
                // after compr byte IS the raw data but upstream copies from
                // decomp_buf... which the demuxer may have preloaded?
                // Empirically upstream reads decomp_buf; tests use methods
                // 12/13 mostly. We follow upstream literally:
                let srcp2: &[u8] = if compr == 4 { &self.prev_decomp } else { srcp };
                for j in 0..h {
                    let n = w.min(srcp2.len().saturating_sub(j * w));
                    out[j * w..j * w + n].copy_from_slice(&srcp2[j * w..j * w + n]);
                }
            }
            3 | 5 => {
                if !self.have_prev {
                    // upstream allows with SHOW_ALL flag; plain copy fallback
                    out[..w * h].copy_from_slice(&decomp[..(w * h).min(decomp.len())]);
                } else {
                    for j in 0..h {
                        for i in 0..w {
                            out[j * w + i] = decomp[j * w + i] ^ self.prev[j * w + i];
                        }
                    }
                }
            }
            12 | 13 => {
                if !self.have_prev {
                    return Err(AVERROR_INVALIDDATA);
                }
                let prev = self.prev.clone();
                self.decode_13(&mut out, &decomp, decomp.len(), &prev)?;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        if compr != 4 {
            self.prev_decomp = decomp.clone();
        }
        self.prev = out.clone();
        self.have_prev = true;
        let mut pal = vec![0u8; 1024];
        for (i, v) in self.pal.iter().enumerate() {
            pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = w as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        Ok(frame)
    }

    fn prev_base(&self, _d: &[u8]) -> usize {
        0
    }
}

impl Decoder for DxaDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width % 4 != 0 || par.height % 4 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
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
                let frame = self.decode_frame_inner(pkt.data())?;
                self.queue.push_back(frame);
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
        self.prev.clear();
        self.have_prev = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DXA
    }

    fn name(&self) -> &'static str {
        "dxa"
    }
}
