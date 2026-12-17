//! OpenEXR encoder - literal port of `libavcodec/exrenc.c`.
//!
//! Supports the three input formats of the C encoder (`GBRPF32`,
//! `GBRAPF32`, `GRAYF32`), both pixel types (FLOAT/HALF) and the four
//! compression modes (NONE/RLE/ZIP1/ZIP16). The header is written attribute
//! by attribute in the exact upstream order and byte layout.
//!
//! ## Deviation
//! ZIP1/ZIP16 in upstream call zlib's `compress()`. This crate has no zlib
//! compressor, so the same predictor/reorder output is compressed with
//! [`rustmpeg_bitstream::inflate::deflate_zlib_fixed`]. The result is a valid
//! zlib stream (upstream inflates it fine) but not byte-identical to zlib's
//! dynamic-Huffman output. NONE and RLE are byte-identical to upstream.

use crate::exr::{f2h_tables, float2half};
use rustmpeg_bitstream::inflate::deflate_zlib_fixed;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_EXR;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

// Values from the AVPixelFormat enum (not all exported by rustmpeg-util).
const AV_PIX_FMT_GBRPF32: i32 = 175; // native LE
const AV_PIX_FMT_GBRAPF32: i32 = 177; // native LE
const AV_PIX_FMT_GRAYF32: i32 = 183; // native LE

// exrenc.c enums.
pub const EXR_RAW: i32 = 0;
pub const EXR_RLE: i32 = 1;
pub const EXR_ZIP1: i32 = 2;
pub const EXR_ZIP16: i32 = 3;
pub const EXR_UINT: i32 = 0;
pub const EXR_HALF: i32 = 1;
pub const EXR_FLOAT: i32 = 2;

const ABGR_CHLIST: [u8; 4] = *b"ABGR";
const BGR_CHLIST: [u8; 4] = *b"BGRA";
const Y_CHLIST: [u8; 4] = [b'Y', 0, 0, 0];
const GBRA_ORDER: [usize; 4] = [3, 1, 0, 2];
const GBR_ORDER: [usize; 4] = [1, 0, 2, 0];
const Y_ORDER: [usize; 4] = [0, 0, 0, 0];

/// Encoder options mirroring the AVOptions of `ff_exr_encoder`.
#[derive(Debug, Clone, Copy)]
pub struct ExrEncoderOptions {
    /// `compression`: 0 = none, 1 = rle, 2 = zip1, 3 = zip16.
    pub compression: i32,
    /// `format`: [`EXR_HALF`] or [`EXR_FLOAT`].
    pub pixel_type: i32,
    /// `gamma` attribute.
    pub gamma: f32,
}

impl Default for ExrEncoderOptions {
    fn default() -> Self {
        Self {
            compression: EXR_RAW,
            pixel_type: EXR_FLOAT,
            gamma: 1.0,
        }
    }
}

/// `av_float2int()`.
fn av_float2int(f: f32) -> u32 {
    f.to_bits()
}

/// `reorder_pixels()` from exrenc.c (`size` is even in every call here).
fn reorder_pixels(dst: &mut [u8], src: &[u8], size: usize) {
    let half_size = (size + 1) / 2;
    let (t1, t2) = dst.split_at_mut(half_size);
    let mut s = 0usize;
    for i in 0..half_size {
        t1[i] = src.get(s).copied().unwrap_or(0);
        s += 1;
        t2[i] = src.get(s).copied().unwrap_or(0);
        s += 1;
    }
}

/// `predictor()` from exrenc.c.
fn predictor(src: &mut [u8]) {
    if src.is_empty() {
        return;
    }
    let mut p = src[0] as i32;
    for i in 1..src.len() {
        let d = src[i] as i32 - p + 384;
        p = src[i] as i32;
        src[i] = d as u8;
    }
}

/// `rle_compress()` from exrenc.c; returns a negative value on overflow.
fn rle_compress(out: &mut [u8], input: &[u8]) -> i64 {
    let out_size = out.len() as i64;
    let in_size = input.len() as i64;
    let mut i: i64 = 0;
    let mut o: i64 = 0;
    let mut run: i64 = 1;
    let mut copy: i64 = 0;

    while i < in_size {
        while i + run < in_size
            && input[i as usize] == input[(i + run) as usize]
            && run < 128
        {
            run += 1;
        }

        if run >= 3 {
            if o + 2 >= out_size {
                return -1;
            }
            out[o as usize] = (run - 1) as u8;
            out[(o + 1) as usize] = input[i as usize];
            o += 2;
            i += run;
        } else {
            if i + run < in_size {
                copy += run;
            }
            while i + copy < in_size && copy < 127 {
                let idx = (i + copy) as usize;
                let prev = if idx == 0 { 0 } else { input[idx - 1] };
                if input[idx] == prev {
                    break;
                }
                copy += 1;
            }

            if o + 1 + copy >= out_size {
                return -1;
            }
            out[o as usize] = (-copy) as u8;
            o += 1;

            for x in 0..copy {
                out[(o + x) as usize] = input[(i + x) as usize];
            }

            o += copy;
            i += copy;
            copy = 0;
        }

        run = 1;
    }

    o
}

struct Scanline {
    data: Vec<u8>,
}

/// OpenEXR encoder.
#[derive(Debug)]
pub struct ExrEncoder {
    opts: ExrEncoderOptions,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    planes: usize,
    nb_scanlines: usize,
    scanline_height: usize,
    ch_names: &'static [u8; 4],
    ch_order: &'static [usize; 4],
    sample_aspect_ratio: rustmpeg_util::AVRational,
    framerate: rustmpeg_util::AVRational,
}

impl Default for ExrEncoder {
    fn default() -> Self {
        Self {
            opts: ExrEncoderOptions::default(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            planes: 0,
            nb_scanlines: 0,
            scanline_height: 0,
            ch_names: &Y_CHLIST,
            ch_order: &Y_ORDER,
            sample_aspect_ratio: rustmpeg_util::AVRational { num: 0, den: 1 },
            framerate: rustmpeg_util::AVRational { num: 0, den: 1 },
        }
    }
}

impl ExrEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_options(opts: ExrEncoderOptions) -> Self {
        Self {
            opts,
            ..Self::default()
        }
    }

    fn element_size(&self) -> usize {
        if self.opts.pixel_type == EXR_HALF {
            2
        } else {
            4
        }
    }

    /// `encode_scanline_rle()`.
    fn encode_scanline_rle(&mut self, frame: &AVFrame) -> Result<Vec<Scanline>, i32> {
        let element_size = self.element_size();
        let width = self.width as usize;
        let height = self.height as usize;
        let tmp_size = element_size * self.planes * width;
        let max_compressed_size = tmp_size * 3 / 2;
        let mut out = Vec::with_capacity(height);

        for y in 0..height {
            let mut uncompressed = vec![0u8; tmp_size];
            match self.opts.pixel_type {
                EXR_FLOAT => {
                    for p in 0..self.planes {
                        let ch = self.ch_order[p];
                        let ls = frame.linesize[ch];
                        if ls <= 0 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let plane = frame.plane(ch);
                        let row = y * ls as usize;
                        let src = plane
                            .get(row..row + width * 4)
                            .ok_or(AVERROR_INVALIDDATA)?;
                        uncompressed[width * 4 * p..width * 4 * (p + 1)].copy_from_slice(src);
                    }
                }
                EXR_HALF => {
                    for p in 0..self.planes {
                        let ch = self.ch_order[p];
                        let ls = frame.linesize[ch];
                        if ls <= 0 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let plane = frame.plane(ch);
                        let row = y * ls as usize;
                        let src = plane
                            .get(row..row + width * 4)
                            .ok_or(AVERROR_INVALIDDATA)?;
                        let dst_off = width * 2 * p;
                        for x in 0..width {
                            let v = u32::from_le_bytes([
                                src[x * 4],
                                src[x * 4 + 1],
                                src[x * 4 + 2],
                                src[x * 4 + 3],
                            ]);
                            let h = float2half(v, f2h_tables());
                            uncompressed[dst_off + 2 * x..dst_off + 2 * x + 2]
                                .copy_from_slice(&h.to_le_bytes());
                        }
                    }
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }

            let mut tmp = vec![0u8; tmp_size];
            reorder_pixels(&mut tmp, &uncompressed, tmp_size);
            predictor(&mut tmp);

            let mut compressed = vec![0u8; max_compressed_size];
            let actual = rle_compress(&mut compressed, &tmp);
            if actual <= 0 || actual as usize >= tmp_size {
                // Upstream swaps the buffers and emits the *untransformed*
                // data; a chunk whose size equals the uncompressed size is
                // stored raw by the decoder.
                out.push(Scanline { data: uncompressed });
            } else {
                compressed.truncate(actual as usize);
                out.push(Scanline { data: compressed });
            }
        }
        Ok(out)
    }

    /// `encode_scanline_zip()`.
    fn encode_scanline_zip(&mut self, frame: &AVFrame) -> Result<Vec<Scanline>, i32> {
        let element_size = self.element_size();
        let width = self.width as usize;
        let height = self.height as usize;
        let scanline_height = self.scanline_height;
        let mut out = Vec::with_capacity(self.nb_scanlines);

        for y in 0..self.nb_scanlines {
            let sh = scanline_height.min(height - y * scanline_height);
            let tmp_size = element_size * self.planes * width * sh;
            let mut uncompressed = vec![0u8; tmp_size];

            match self.opts.pixel_type {
                EXR_FLOAT => {
                    let scanline_size = width * 4 * self.planes;
                    for l in 0..sh {
                        for p in 0..self.planes {
                            let ch = self.ch_order[p];
                            let ls = frame.linesize[ch];
                            if ls <= 0 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            let plane = frame.plane(ch);
                            let row = (y * scanline_height + l) * ls as usize;
                            let src = plane
                                .get(row..row + width * 4)
                                .ok_or(AVERROR_INVALIDDATA)?;
                            let dst = scanline_size * l + p * width * 4;
                            uncompressed[dst..dst + width * 4].copy_from_slice(src);
                        }
                    }
                }
                EXR_HALF => {
                    let scanline_size = width * 2 * self.planes;
                    for l in 0..sh {
                        for p in 0..self.planes {
                            let ch = self.ch_order[p];
                            let ls = frame.linesize[ch];
                            if ls <= 0 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            let plane = frame.plane(ch);
                            let row = (y * scanline_height + l) * ls as usize;
                            let src = plane
                                .get(row..row + width * 4)
                                .ok_or(AVERROR_INVALIDDATA)?;
                            let dst = scanline_size * l + p * width * 2;
                            for x in 0..width {
                                let v = u32::from_le_bytes([
                                    src[x * 4],
                                    src[x * 4 + 1],
                                    src[x * 4 + 2],
                                    src[x * 4 + 3],
                                ]);
                                let h = float2half(v, f2h_tables());
                                uncompressed[dst + 2 * x..dst + 2 * x + 2]
                                    .copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    }
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }

            let mut tmp = vec![0u8; tmp_size];
            reorder_pixels(&mut tmp, &uncompressed, tmp_size);
            predictor(&mut tmp);

            let compressed = deflate_zlib_fixed(&tmp);
            if compressed.len() >= tmp_size {
                // See encode_scanline_rle: upstream emits the untransformed
                // buffer when compression does not shrink the data.
                out.push(Scanline { data: uncompressed });
            } else {
                out.push(Scanline { data: compressed });
            }
        }
        Ok(out)
    }

    fn put_le32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn put_le64(out: &mut Vec<u8>, v: u64) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn encode(&mut self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let width = self.width;
        let height = self.height;
        let mut out: Vec<u8> = Vec::new();

        Self::put_le32(&mut out, 20_000_630);
        out.push(2);
        out.extend_from_slice(&[0, 0, 0]);
        out.extend_from_slice(b"channels\0chlist\0");
        Self::put_le32(&mut out, (self.planes * 18 + 1) as u32);

        for p in 0..self.planes {
            out.push(self.ch_names[p]);
            out.push(0);
            Self::put_le32(&mut out, self.opts.pixel_type as u32);
            Self::put_le32(&mut out, 0);
            Self::put_le32(&mut out, 1);
            Self::put_le32(&mut out, 1);
        }
        out.push(0);

        out.extend_from_slice(b"compression\0compression\0");
        Self::put_le32(&mut out, 1);
        out.push(self.opts.compression as u8);

        out.extend_from_slice(b"dataWindow\0box2i\0");
        Self::put_le32(&mut out, 16);
        Self::put_le32(&mut out, 0);
        Self::put_le32(&mut out, 0);
        Self::put_le32(&mut out, (width - 1) as u32);
        Self::put_le32(&mut out, (height - 1) as u32);

        out.extend_from_slice(b"displayWindow\0box2i\0");
        Self::put_le32(&mut out, 16);
        Self::put_le32(&mut out, 0);
        Self::put_le32(&mut out, 0);
        Self::put_le32(&mut out, (width - 1) as u32);
        Self::put_le32(&mut out, (height - 1) as u32);

        out.extend_from_slice(b"lineOrder\0lineOrder\0");
        Self::put_le32(&mut out, 1);
        out.push(0);

        out.extend_from_slice(b"screenWindowCenter\0v2f\0");
        Self::put_le32(&mut out, 8);
        Self::put_le64(&mut out, 0);

        out.extend_from_slice(b"screenWindowWidth\0float\0");
        Self::put_le32(&mut out, 4);
        Self::put_le32(&mut out, av_float2int(1.0));

        let sar = self.sample_aspect_ratio;
        if sar.num != 0 && sar.den != 0 {
            out.extend_from_slice(b"pixelAspectRatio\0float\0");
            Self::put_le32(&mut out, 4);
            Self::put_le32(&mut out, av_float2int(sar.num as f32 / sar.den as f32));
        }

        let fr = self.framerate;
        if fr.num != 0 && fr.den != 0 {
            out.extend_from_slice(b"framesPerSecond\0rational\0");
            Self::put_le32(&mut out, 8);
            Self::put_le32(&mut out, fr.num as u32);
            Self::put_le32(&mut out, fr.den as u32);
        }

        out.extend_from_slice(b"gamma\0float\0");
        Self::put_le32(&mut out, 4);
        Self::put_le32(&mut out, av_float2int(self.opts.gamma));

        out.extend_from_slice(b"writer\0string\0");
        Self::put_le32(&mut out, 4);
        out.extend_from_slice(b"lavc");
        out.push(0);

        match self.opts.compression {
            EXR_RAW => {
                self.encode_raw(frame, &mut out)?;
                Ok(out)
            }
            EXR_RLE => {
                self.encode_chunked(frame, &mut out, true)?;
                Ok(out)
            }
            EXR_ZIP16 | EXR_ZIP1 => {
                self.encode_chunked(frame, &mut out, false)?;
                Ok(out)
            }
            _ => Err(AVERROR_INVALIDDATA),
        }
    }

    fn encode_raw(&mut self, frame: &AVFrame, out: &mut Vec<u8>) -> Result<(), i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        let planes = self.planes;
        let bytes = self.element_size();
        let mut offset = out.len() as u64 + height as u64 * 8;

        for _ in 0..height {
            Self::put_le64(out, offset);
            offset += (width * planes * bytes + 8) as u64;
        }

        for y in 0..height {
            Self::put_le32(out, y as u32);
            Self::put_le32(out, (planes * width * bytes) as u32);
            for p in 0..planes {
                let ch = self.ch_order[p];
                let ls = frame.linesize[ch];
                if ls <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let plane = frame.plane(ch);
                let row = y * ls as usize;
                if self.opts.pixel_type == EXR_FLOAT {
                    let src = plane
                        .get(row..row + width * 4)
                        .ok_or(AVERROR_INVALIDDATA)?;
                    out.extend_from_slice(src);
                } else {
                    let src = plane
                        .get(row..row + width * 4)
                        .ok_or(AVERROR_INVALIDDATA)?;
                    for x in 0..width {
                        let v = u32::from_le_bytes([
                            src[x * 4],
                            src[x * 4 + 1],
                            src[x * 4 + 2],
                            src[x * 4 + 3],
                        ]);
                        out.extend_from_slice(&float2half(v, f2h_tables()).to_le_bytes());
                    }
                }
            }
        }
        Ok(())
    }

    fn encode_chunked(
        &mut self,
        frame: &AVFrame,
        out: &mut Vec<u8>,
        rle: bool,
    ) -> Result<(), i32> {
        let scanlines = if rle {
            self.encode_scanline_rle(frame)?
        } else {
            self.encode_scanline_zip(frame)?
        };

        let mut offset = out.len() as u64 + self.nb_scanlines as u64 * 8;
        for s in &scanlines {
            Self::put_le64(out, offset);
            offset += s.data.len() as u64 + 8;
        }

        for (y, s) in scanlines.iter().enumerate() {
            Self::put_le32(out, (y * self.scanline_height) as u32);
            Self::put_le32(out, s.data.len() as u32);
            out.extend_from_slice(&s.data);
        }
        Ok(())
    }
}

impl Encoder for ExrEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        match par.format {
            AV_PIX_FMT_GBRPF32 => {
                self.planes = 3;
                self.ch_names = &BGR_CHLIST;
                self.ch_order = &GBR_ORDER;
            }
            AV_PIX_FMT_GBRAPF32 => {
                self.planes = 4;
                self.ch_names = &ABGR_CHLIST;
                self.ch_order = &GBRA_ORDER;
            }
            AV_PIX_FMT_GRAYF32 => {
                self.planes = 1;
                self.ch_names = &Y_CHLIST;
                self.ch_order = &Y_ORDER;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if !matches!(self.opts.pixel_type, EXR_HALF | EXR_FLOAT) {
            return Err(AVERROR_INVALIDDATA);
        }
        match self.opts.compression {
            EXR_RAW | EXR_RLE | EXR_ZIP1 => {
                self.scanline_height = 1;
                self.nb_scanlines = par.height as usize;
            }
            EXR_ZIP16 => {
                self.scanline_height = 16;
                self.nb_scanlines = (par.height as usize + 15) / 16;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        self.width = par.width;
        self.height = par.height;
        self.sample_aspect_ratio = par.sample_aspect_ratio;
        self.framerate = par.framerate;
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = self.encode(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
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
        AV_CODEC_ID_EXR
    }

    fn name(&self) -> &'static str {
        "exr"
    }
}
