//! ViewQuest VQC decoder — port of `libavcodec/vqcdec.c`.
//!
//! Decodes a VQC packet into a YUV420P frame using vector-quantized
//! coefficients and an inverse wavelet-like transform.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VQC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const VECTOR_VLC_BITS: i32 = 6;

const SKIP_3: i32 = 0x10;
const SKIP_4: i32 = 0x11;
const SKIP_5: i32 = 0x12;
const SKIP_6: i32 = 0x13;
const STOP_RUN: i32 = 0x14;
const SIGNED_8BIT: i32 = 0x15;
const SIGNED_6BIT: i32 = 0x16;

const VECTOR_NBITS: [i8; 16] = [2, 4, 4, 4, 4, 2, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6];

const VECTOR_SYMBOLS: [i32; 16] = [
    0,
    SKIP_3,
    SKIP_4,
    SKIP_5,
    SKIP_6,
    STOP_RUN,
    1,
    -1,
    2,
    3,
    4,
    SIGNED_8BIT,
    -2,
    -3,
    -4,
    SIGNED_6BIT,
];

fn seed_pow1(x: i32) -> i32 {
    if (1..=5).contains(&x) { 1 << x } else { 0 }
}

fn seed_pow2(x: i32) -> i32 {
    if (1..=4).contains(&x) { 1 << x } else { 1 }
}

fn bias(x: i32, c: i32) -> i32 {
    if x < 0 {
        x - c
    } else if x > 0 {
        x + c
    } else {
        0
    }
}

/// VQC decoder.
pub struct VqcDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: usize,
    height: usize,
    vector_vlc: VlcTable,
    vectors: Vec<u8>,
    coeff: Vec<i16>,
    tmp1: Vec<i16>,
    tmp2: Vec<i16>,
    codebook: [[i16; 256]; 4],
}

impl std::fmt::Debug for VqcDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VqcDecoder")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

impl Default for VqcDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            vector_vlc: VlcTable::init_from_lengths(
                VECTOR_VLC_BITS,
                &VECTOR_NBITS,
                Some(&VECTOR_SYMBOLS),
                0,
            )
            .expect("static VQC vector table"),
            vectors: Vec::new(),
            coeff: Vec::new(),
            tmp1: Vec::new(),
            tmp2: Vec::new(),
            codebook: [[0; 256]; 4],
        }
    }
}

impl VqcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn seed_codebooks(&mut self, seed: &[i32; 7]) {
        let mut book1 = -256 * seed[3];
        let mut book2 = -128 * seed[4];
        let mut book3 = -128 * seed[5];
        let mut book4 = -128 * seed[6];

        for i in -128i32..128 {
            let idx = i as u8 as usize;
            self.codebook[0][idx] = book1 as i16;
            self.codebook[1][idx] = bias(book2, seed[0]) as i16;
            self.codebook[2][idx] = bias(book3, seed[1]) as i16;
            self.codebook[3][idx] = bias(book4, seed[2]) as i16;

            book1 += 2 * seed[3];
            book2 += seed[4];
            book3 += seed[5];
            book4 += seed[6];
        }
    }

    fn decode_vectors(&mut self, buf: &[u8]) -> Result<(), i32> {
        let width = self.width;
        let height = self.height;
        let total = (width * height * 3) / 2;
        let mut gb = GetBitContext::init_get_bits(buf);

        for b in &mut self.vectors[..total] {
            *b = 0;
        }

        let mut vpos = 0usize;
        for _ in 0..total / 32 {
            let mut dst = vpos;

            if dst + 1 >= total {
                return Ok(());
            }
            self.vectors[dst] = gb.get_bits(8) as u8;
            dst += 1;
            self.vectors[dst] = gb.get_bits(8) as u8;
            dst += 1;

            while gb.show_bits(2) != 2 {
                if dst >= total - 1 {
                    return Ok(());
                }
                if gb.bits_left() < 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if gb.show_bits(4) == 0 {
                    self.vectors[dst] = 0;
                    dst += 1;
                    self.vectors[dst] = 0;
                    dst += 1;
                    gb.skip_bits(4);
                    continue;
                }

                let symbol = self.vector_vlc.get_vlc2(&mut gb, 1);
                match symbol {
                    SKIP_3 => dst += 3,
                    SKIP_4 => dst += 4,
                    SKIP_5 => dst += 5,
                    SKIP_6 => dst += 6,
                    SIGNED_8BIT => {
                        self.vectors[dst] = gb.get_sbits(8) as u8;
                        dst += 1;
                    }
                    SIGNED_6BIT => {
                        self.vectors[dst] = gb.get_sbits(6) as u8;
                        dst += 1;
                    }
                    other => {
                        self.vectors[dst] = other as u8;
                        dst += 1;
                    }
                }
            }
            gb.skip_bits(2);
            vpos += 32;
        }
        Ok(())
    }

    fn load_coeffs(
        codebook: &[[i16; 256]; 4],
        coeff: &mut [i16],
        v: &[u8],
        width: usize,
        coeff_width: usize,
    ) {
        let mut i0 = 0usize;
        let mut i1 = coeff_width;
        let mut i0125 = coeff_width >> 3;
        let mut i1125 = coeff_width + (coeff_width >> 3);
        let mut i025 = coeff_width >> 2;
        let mut i125 = coeff_width + (coeff_width >> 2);
        let mut i05 = coeff_width >> 1;
        let mut i15 = coeff_width + (coeff_width >> 1);

        let cb = codebook;
        let c = coeff;
        for i in 0..width {
            let v = &v[i * 32..i * 32 + 32];
            c[i0] = cb[0][v[0] as usize];
            c[i0 + 1] = cb[0][v[1] as usize];
            i0 += 2;

            c[i1] = cb[0][v[2] as usize];
            c[i1 + 1] = cb[0][v[3] as usize];
            i1 += 2;

            c[i0125] = cb[1][v[4] as usize];
            c[i0125 + 1] = cb[1][v[5] as usize];
            i0125 += 2;

            c[i1125] = cb[1][v[6] as usize];
            c[i1125 + 1] = cb[1][v[7] as usize];
            i1125 += 2;

            c[i025] = cb[2][v[8] as usize];
            c[i025 + 1] = cb[2][v[9] as usize];
            c[i025 + 2] = cb[2][v[10] as usize];
            c[i025 + 3] = cb[2][v[11] as usize];
            i025 += 4;

            c[i125] = cb[2][v[12] as usize];
            c[i125 + 1] = cb[2][v[13] as usize];
            c[i125 + 2] = cb[2][v[14] as usize];
            c[i125 + 3] = cb[2][v[15] as usize];
            i125 += 4;

            if v[16] | v[17] | v[18] | v[19] != 0 {
                c[i05] = cb[3][v[16] as usize];
                c[i05 + 1] = cb[3][v[17] as usize];
                c[i05 + 2] = cb[3][v[18] as usize];
                c[i05 + 3] = cb[3][v[19] as usize];
            } else {
                c[i05] = 0;
                c[i05 + 1] = 0;
                c[i05 + 2] = 0;
                c[i05 + 3] = 0;
            }
            if v[20] | v[21] | v[22] | v[23] != 0 {
                c[i05 + 4] = cb[3][v[20] as usize];
                c[i05 + 5] = cb[3][v[21] as usize];
                c[i05 + 6] = cb[3][v[22] as usize];
                c[i05 + 7] = cb[3][v[23] as usize];
            } else {
                c[i05 + 4] = 0;
                c[i05 + 5] = 0;
                c[i05 + 6] = 0;
                c[i05 + 7] = 0;
            }
            i05 += 8;

            if v[24] | v[25] | v[26] | v[27] != 0 {
                c[i15] = cb[3][v[24] as usize];
                c[i15 + 1] = cb[3][v[25] as usize];
                c[i15 + 2] = cb[3][v[26] as usize];
                c[i15 + 3] = cb[3][v[27] as usize];
            } else {
                c[i15] = 0;
                c[i15 + 1] = 0;
                c[i15 + 2] = 0;
                c[i15 + 3] = 0;
            }
            if v[28] | v[29] | v[30] | v[31] != 0 {
                c[i15 + 4] = cb[3][v[28] as usize];
                c[i15 + 5] = cb[3][v[29] as usize];
                c[i15 + 6] = cb[3][v[30] as usize];
                c[i15 + 7] = cb[3][v[31] as usize];
            } else {
                c[i15 + 4] = 0;
                c[i15 + 5] = 0;
                c[i15 + 6] = 0;
                c[i15 + 7] = 0;
            }
            i15 += 8;
        }
    }

    fn decode_strip(&mut self, dst: &mut [u8], stride: usize, width: usize) {
        for i in 0..width {
            let v0 = self.coeff[i] as i32;
            let v1 = self.coeff[width + i] as i32;
            self.coeff[i] = (v0 - v1) as i16;
            self.coeff[width + i] = (v0 + v1) as i16;
        }

        for row in 0..2 {
            let base = row * width;
            let coeff = &self.coeff[base..base + width];
            transform1(coeff, &coeff[width / 8..], &mut self.tmp1, width / 4);
            transform1(&self.tmp1, &coeff[width / 4..], &mut self.tmp2, width / 2);
            transform2(
                &self.tmp2,
                &coeff[width / 2..],
                &mut dst[row * stride..],
                width,
            );
        }
    }

    fn decode_frame_pixels(&mut self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let width = self.width;
        let height = self.height;
        let ls0 = width;
        let ls1 = width / 2;
        let ls2 = width / 2;
        let mut y = vec![0u8; ls0 * height];
        let mut u = vec![0u8; ls1 * ((height + 1) / 2)];
        let mut v = vec![0u8; ls2 * ((height + 1) / 2)];

        let mut vec_pos = 0usize;
        let mut y_off = 0usize;
        let mut u_off = 0usize;
        let mut v_off = 0usize;

        for _j in 0..height / 4 {
            Self::load_coeffs(
                &self.codebook,
                &mut self.coeff,
                &self.vectors[vec_pos..],
                width / 16,
                width,
            );
            self.decode_strip(&mut y[y_off..], ls0, width);
            vec_pos += 2 * width;
            y_off += 2 * ls0;

            Self::load_coeffs(
                &self.codebook,
                &mut self.coeff,
                &self.vectors[vec_pos..],
                width / 32,
                width / 2,
            );
            self.decode_strip(&mut u[u_off..], ls1, width / 2);
            vec_pos += width;
            u_off += 2 * ls1;

            Self::load_coeffs(
                &self.codebook,
                &mut self.coeff,
                &self.vectors[vec_pos..],
                width / 16,
                width,
            );
            self.decode_strip(&mut y[y_off..], ls0, width);
            vec_pos += 2 * width;
            y_off += 2 * ls0;

            Self::load_coeffs(
                &self.codebook,
                &mut self.coeff,
                &self.vectors[vec_pos..],
                width / 32,
                width / 2,
            );
            self.decode_strip(&mut v[v_off..], ls2, width / 2);
            vec_pos += width;
            v_off += 2 * ls2;
        }

        (y, u, v)
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 7 {
            return Err(AVERROR_INVALIDDATA);
        }

        if ((data[0] >> 1) & 7) != 5 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }

        let cache = (data[4] as i32) | ((data[5] as i32) << 8) | ((data[6] as i32) << 16);
        let mut seed = [0i32; 7];
        seed[2] = seed_pow1((cache >> 1) & 7);
        seed[1] = seed_pow1((cache >> 4) & 7);
        seed[0] = seed_pow1((cache >> 7) & 7);
        seed[6] = seed_pow2((cache >> 10) & 7);
        seed[5] = seed_pow2((cache >> 13) & 7);
        seed[4] = seed_pow2((cache >> 16) & 7);
        seed[3] = seed_pow2((cache >> 19) & 7);

        let _gamma = data[0] >> 4;
        let _contrast = i32::from(u16::from_le_bytes([data[2], data[3]])) >> 1;

        self.seed_codebooks(&seed);
        self.decode_vectors(&data[7..])?;
        let (y, u, v) = self.decode_frame_pixels();

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV420P;
        frame.width = self.width as i32;
        frame.height = self.height as i32;
        frame.linesize[0] = self.width as i32;
        frame.linesize[1] = (self.width / 2) as i32;
        frame.linesize[2] = (self.width / 2) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&y));
        frame.buf[1] = Some(AVBuffer::from_bytes(&u));
        frame.buf[2] = Some(AVBuffer::from_bytes(&v));
        frame.pict_type = rustmpeg_util::frame::picture_type::I;
        Ok(frame)
    }
}

fn transform1(a: &[i16], b: &[i16], dst: &mut [i16], width: usize) {
    let mut s0 = a[0] as i32 + ((b[0] as i32) >> 1);

    for i in 0..width / 2 - 1 {
        dst[i * 2] = s0 as i16;
        s0 = a[i + 1] as i32 + (((b[i] as i32) + (b[i + 1] as i32)) >> 1);
        dst[i * 2 + 1] = ((((dst[i * 2] as i32) + s0) >> 1) - 2 * (b[i] as i32)) as i16;
    }

    dst[width - 2] = s0 as i16;
    dst[width - 1] = (a[width / 2 - 1] as i32
        + (((b[width / 2 - 2] as i32) - 2 * (b[width / 2 - 1] as i32)) >> 2)
        - b[width / 2 - 1] as i32) as i16;
}

fn clip(x: i32) -> u8 {
    if x >= -128 {
        if x <= 127 { (x + 0x80) as u8 } else { 0x00 }
    } else {
        0xFF
    }
}

fn transform2(a: &[i16], b: &[i16], dst: &mut [u8], width: usize) {
    let mut s0 = a[0] as i32 + ((b[0] as i32) >> 1);

    for i in 0..width / 2 - 1 {
        dst[i * 2] = av_clip_uint8(s0 + 0x80);
        let tmp = a[i + 1] as i32 + (((b[i] as i32) + (b[i + 1] as i32)) >> 1);
        dst[i * 2 + 1] = av_clip_uint8(((tmp + s0) >> 1) - 2 * (b[i] as i32) + 0x80);
        s0 = tmp;
    }

    dst[width - 2] = clip(s0);
    dst[width - 1] = clip(
        a[width / 2 - 1] as i32
            + (((b[width / 2 - 2] as i32) - 2 * (b[width / 2 - 1] as i32)) >> 2)
            - b[width / 2 - 1] as i32,
    );
}

fn av_clip_uint8(a: i32) -> u8 {
    if (0..=255).contains(&a) {
        a as u8
    } else if a < 0 {
        0
    } else {
        255
    }
}

impl Decoder for VqcDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let w = par.width;
        let h = par.height;
        if w <= 0 || h <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if w & 15 != 0 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let w = w as usize;
        let h = h as usize;
        // s->vectors = av_malloc((width * height * 3) / 2)
        let vsize = w
            .checked_mul(h)
            .and_then(|x| x.checked_mul(3))
            .map(|x| x / 2)
            .ok_or(AVERROR_INVALIDDATA)?;
        let mut vectors = Vec::new();
        if vectors.try_reserve_exact(vsize).is_err() {
            return Err(-12);
        }
        vectors.resize(vsize, 0);
        // s->coeff = av_malloc_array(2 * width, sizeof(int16_t))
        let mut coeff = Vec::new();
        if coeff.try_reserve_exact(2 * w).is_err() {
            return Err(-12);
        }
        coeff.resize(2 * w, 0);
        let mut tmp1 = Vec::new();
        if tmp1.try_reserve_exact(w / 2).is_err() {
            return Err(-12);
        }
        tmp1.resize(w / 2, 0);
        let mut tmp2 = Vec::new();
        if tmp2.try_reserve_exact(w / 2).is_err() {
            return Err(-12);
        }
        tmp2.resize(w / 2, 0);

        self.width = w;
        self.height = h;
        self.vectors = vectors;
        self.coeff = coeff;
        self.tmp1 = tmp1;
        self.tmp2 = tmp2;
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
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VQC
    }

    fn name(&self) -> &'static str {
        "vqc"
    }
}
