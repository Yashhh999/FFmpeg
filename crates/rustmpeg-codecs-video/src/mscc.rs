//! Mandsoft Screen Capture Codec (MSCC) / Screen Recorder Gold Codec (SRGC)
//! decoder.
//!
//! Literal port of `libavcodec/mscc.c` (release/9.1). The codec is a
//! zlib-compressed RLE screen capture codec:
//!
//! - the packet is a zlib stream whose output is an RLE byte stream
//!   (for MSCC the first zlib byte is stored XORed with packet byte 0:
//!   `start = data[2] ^ data[0]`, then the stream continues at `data + 3`);
//! - the RLE stream fills a bottom-up bitmap of `height` rows with
//!   `stride = 4 * ((width * bits_per_coded_sample + 31) / 32)` bytes per
//!   row (the write buffer is `height * stride` bytes, zeroed once at
//!   init and preserved across frames);
//! - rows are copied into the frame top-down, `bpp * width` bytes each.
//!
//! `bits_per_coded_sample` selects PAL8 (8), RGB555 (16), BGR24 (24) or
//! BGRA (32). For 8 bpp the 1024-byte palette comes from
//! `AV_PKT_DATA_PALETTE` packet side data and is retained between frames,
//! exactly like upstream's `MSCCContext.pal`.
//!
//! This module is *not* the Microsoft Screen 1 (MSS1) decoder: MSS1 is
//! `libavcodec/mss1.c` (range coder, tiles, intra/inter regions) and is
//! already ported in [`crate::mss1`]. `mscc.c` registers the distinct
//! `mscc` and `srgc` codecs, ported here as [`MsccDecoder`] and
//! [`SrgcDecoder`].

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MSCC, AV_CODEC_ID_SRGC};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::error::AVERROR_UNKNOWN;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_BGR24, AV_PIX_FMT_BGRA, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB555,
};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `AV_PKT_DATA_PALETTE` (first entry of `enum AVPacketSideDataType`).
const AV_PKT_DATA_PALETTE: i32 = 0;
/// `AVPALETTE_SIZE` (libavutil/pixfmt.h).
const AVPALETTE_SIZE: usize = 1024;

/// Documented limit: the two decoder buffers are capped at 1 GiB each so a
/// malformed `AVCodecParameters` cannot trigger an absurd allocation. The C
/// decoder has no explicit cap (it just fails `av_malloc` with ENOMEM).
const MAX_BUFFER_SIZE: usize = 1 << 30;

// ---------------------------------------------------------------------------
// bytestream.h analogues (checked GetByteContext / PutByteContext)
// ---------------------------------------------------------------------------

/// `GetByteContext` over the inflated packet: checked reads never advance
/// past the end and return 0 there.
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn bytes_left(&self) -> usize {
        self.data.len() - self.pos
    }

    /// `bytestream2_get_byte`: 0 (without advancing) at EOF.
    #[inline]
    fn get_byte(&mut self) -> u32 {
        match self.data.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                b as u32
            }
            None => 0,
        }
    }

    /// Checked multi-byte read: all `N` bytes or nothing (returns 0).
    #[inline]
    fn read_n<const N: usize>(&mut self) -> [u8; N] {
        if self.bytes_left() < N {
            return [0; N];
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.data[self.pos..self.pos + N]);
        self.pos += N;
        out
    }

    /// `bytestream2_get_le16`.
    #[inline]
    fn get_le16(&mut self) -> u32 {
        u16::from_le_bytes(self.read_n::<2>()) as u32
    }

    /// `bytestream2_get_le24`.
    #[inline]
    fn get_le24(&mut self) -> u32 {
        let b = self.read_n::<3>();
        (b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16)
    }

    /// `bytestream2_get_le32`.
    #[inline]
    fn get_le32(&mut self) -> u32 {
        u32::from_le_bytes(self.read_n::<4>())
    }

    /// `bytestream2_skip`: advance by at most the bytes left.
    #[inline]
    fn skip(&mut self, n: usize) {
        self.pos += n.min(self.bytes_left());
    }
}

/// `PutByteContext` over the persistent uncompressed bitmap.
struct ByteWriter<'a> {
    data: &'a mut [u8],
    pos: usize,
}

impl<'a> ByteWriter<'a> {
    fn new(data: &'a mut [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn bytes_left(&self) -> usize {
        self.data.len() - self.pos
    }

    /// `bytestream2_put_byte`: write only when space remains.
    #[inline]
    fn put_byte(&mut self, v: u32) {
        if let Some(p) = self.data.get_mut(self.pos) {
            *p = v as u8;
            self.pos += 1;
        }
    }

    #[inline]
    fn put_n<const N: usize>(&mut self, bytes: [u8; N]) {
        if self.bytes_left() < N {
            return;
        }
        self.data[self.pos..self.pos + N].copy_from_slice(&bytes);
        self.pos += N;
    }

    /// `bytestream2_put_le16`.
    #[inline]
    fn put_le16(&mut self, v: u32) {
        self.put_n::<2>((v as u16).to_le_bytes());
    }

    /// `bytestream2_put_le24`.
    #[inline]
    fn put_le24(&mut self, v: u32) {
        self.put_n::<3>([v as u8, (v >> 8) as u8, (v >> 16) as u8]);
    }

    /// `bytestream2_put_le32`.
    #[inline]
    fn put_le32(&mut self, v: u32) {
        self.put_n::<4>(v.to_le_bytes());
    }

    /// `bytestream2_seek_p(..., SEEK_SET)`: `av_clip(offset, 0, size)`.
    /// The C offset is a signed `int`, so the unsigned row/column expression
    /// is converted to `int` first (wrapping) before clipping.
    #[inline]
    fn seek(&mut self, offset: i32) {
        let max = self.data.len().min(i32::MAX as usize) as i32;
        self.pos = offset.clamp(0, max) as usize;
    }
}

// ---------------------------------------------------------------------------
// MSCCContext
// ---------------------------------------------------------------------------

struct MsccState {
    codec_id: i32,
    /// `MSCCContext.bpp` = bits_per_coded_sample >> 3.
    bpp: u32,
    bits_per_coded_sample: i32,
    /// `decomp_size` = 2 * height * stride (inflate output limit).
    decomp_size: usize,
    /// `uncomp_size` = height * stride (RLE write buffer size).
    uncomp_size: usize,
    /// Persistent, zero-initialised RLE write buffer (`uncomp_buf`).
    uncomp_buf: Vec<u8>,
    /// Persistent palette (`MSCCContext.pal`), entries 0xAARRGGBB.
    pal: [u32; 256],
    width: i32,
    height: i32,
    pix_fmt: i32,
    opened: bool,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl MsccState {
    fn new(codec_id: i32) -> Self {
        Self {
            codec_id,
            bpp: 0,
            bits_per_coded_sample: 0,
            decomp_size: 0,
            uncomp_size: 0,
            uncomp_buf: Vec::new(),
            pal: [0; 256],
            width: 0,
            height: 0,
            pix_fmt: -1,
            opened: false,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    /// `decode_init` (without the zlib stream setup: this port inflates
    /// through `rustmpeg_bitstream::inflate`, which is stateless).
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let bpcs = par.bits_per_coded_sample;
        self.pix_fmt = match bpcs {
            8 => AV_PIX_FMT_PAL8,
            16 => AV_PIX_FMT_RGB555,
            24 => AV_PIX_FMT_BGR24,
            32 => AV_PIX_FMT_BGRA,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        self.bits_per_coded_sample = bpcs;
        self.bpp = (bpcs >> 3) as u32;
        self.width = par.width;
        self.height = par.height;
        // C does not validate here: ff_get_buffer()/av_malloc() fail later.
        // Reject degenerate geometry up front instead of allocating.
        if self.width <= 0 || self.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let stride = 4i64 * ((self.width as i64 * bpcs as i64 + 31) / 32);
        let uncomp = stride
            .checked_mul(self.height as i64)
            .ok_or(AVERROR_INVALIDDATA)?;
        let decomp = uncomp.checked_mul(2).ok_or(AVERROR_INVALIDDATA)?;
        if uncomp > MAX_BUFFER_SIZE as i64 || decomp > MAX_BUFFER_SIZE as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.uncomp_size = uncomp as usize;
        self.decomp_size = decomp as usize;
        self.uncomp_buf = Vec::new();
        self.uncomp_buf
            .try_reserve_exact(self.uncomp_size)
            .map_err(|_| AVERROR_INVALIDDATA)?;
        self.uncomp_buf.resize(self.uncomp_size, 0);
        self.opened = true;
        Ok(())
    }

    /// `rle_uncompress` (the parts of the C `MSCCContext` it reads are
    /// passed explicitly so the write buffer can be borrowed separately).
    fn rle_uncompress(
        gb: &mut ByteReader,
        pb: &mut ByteWriter,
        bpp: u32,
        bits_per_coded_sample: i32,
        width: i32,
    ) -> Result<(), i32> {
        let mut x: u32 = 0;
        let mut y: u32 = 0;

        while gb.bytes_left() > 0 {
            let run = gb.get_byte();
            if run != 0 {
                if pb.bytes_left() < run as usize * bpp as usize {
                    return Err(AVERROR_INVALIDDATA);
                }
                let fill = match bits_per_coded_sample {
                    8 => gb.get_byte(),
                    16 => gb.get_le16(),
                    24 => gb.get_le24(),
                    32 => gb.get_le32(),
                    _ => 0,
                };
                for _ in 0..run {
                    match bits_per_coded_sample {
                        8 => pb.put_byte(fill),
                        16 => pb.put_le16(fill),
                        24 => pb.put_le24(fill),
                        32 => pb.put_le32(fill),
                        _ => {}
                    }
                }
                x = x.wrapping_add(run);
            } else {
                let copy = gb.get_byte();
                if copy == 0 {
                    x = 0;
                    y = y.wrapping_add(1);
                    pb.seek(y.wrapping_mul(width as u32).wrapping_mul(bpp) as i32);
                } else if copy == 1 {
                    return Ok(());
                } else if copy == 2 {
                    x = x.wrapping_add(gb.get_byte());
                    y = y.wrapping_add(gb.get_byte());
                    pb.seek(
                        y.wrapping_mul(width as u32)
                            .wrapping_mul(bpp)
                            .wrapping_add(x.wrapping_mul(bpp)) as i32,
                    );
                } else {
                    if pb.bytes_left() < copy as usize * bpp as usize {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for _ in 0..copy {
                        match bits_per_coded_sample {
                            8 => {
                                let v = gb.get_byte();
                                pb.put_byte(v);
                            }
                            16 => {
                                let v = gb.get_le16();
                                pb.put_le16(v);
                            }
                            24 => {
                                let v = gb.get_le24();
                                pb.put_le24(v);
                            }
                            32 => {
                                let v = gb.get_le32();
                                pb.put_le32(v);
                            }
                            _ => {}
                        }
                    }
                    if bpp == 1 && copy & 1 != 0 {
                        gb.skip(1);
                    }
                    x = x.wrapping_add(copy);
                }
            }
        }

        Err(AVERROR_INVALIDDATA)
    }

    /// `decode_frame`; `Ok(None)` is the `avpkt->size < 3` early return
    /// (upstream returns the positive packet size without a frame).
    fn decode_packet(&mut self, pkt: &AVPacket) -> Result<Option<AVFrame>, i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        let data = pkt.data();
        if data.len() < 3 {
            return Ok(None);
        }

        let inflated = if self.codec_id == AV_CODEC_ID_MSCC {
            // C: feed `start` alone with Z_NO_FLUSH, require it consumed,
            // then continue with data + 3. Concatenating is equivalent.
            let start = data[2] ^ data[0];
            let mut input = Vec::with_capacity(1 + data.len() - 3);
            input.push(start);
            input.extend_from_slice(&data[3..]);
            inflate_zlib(&input)
        } else {
            inflate_zlib(data)
        }
        .map_err(|_| AVERROR_UNKNOWN)?;
        // zlib's avail_out is decomp_size: more output means Z_BUF_ERROR
        // (or Z_OK without Z_STREAM_END), both AVERROR_UNKNOWN upstream.
        if inflated.len() > self.decomp_size {
            return Err(AVERROR_UNKNOWN);
        }

        // Palette from AV_PKT_DATA_PALETTE side data (PAL8 only). The
        // palette is retained across frames; a wrong-sized palette is
        // ignored after logging upstream.
        if self.pix_fmt == AV_PIX_FMT_PAL8 {
            if let Some((_, bytes)) = pkt
                .side_data
                .iter()
                .find(|(ty, _)| *ty == AV_PKT_DATA_PALETTE)
            {
                if bytes.len() == AVPALETTE_SIZE {
                    for (j, chunk) in bytes.chunks_exact(4).enumerate() {
                        let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        self.pal[j] = 0xFF00_0000 | v;
                    }
                }
            }
        }

        // gb over the inflate output, pb over the persistent bitmap.
        let mut gb = ByteReader::new(&inflated);
        let mut pb = ByteWriter::new(&mut self.uncomp_buf);
        Self::rle_uncompress(
            &mut gb,
            &mut pb,
            self.bpp,
            self.bits_per_coded_sample,
            self.width,
        )?;

        // Frame: rows copied top-down from the bottom-up bitmap.
        let row_bytes = self.bpp as usize * self.width as usize;
        let mut plane = vec![0u8; row_bytes * self.height as usize];
        for j in 0..self.height as usize {
            let dst = (self.height as usize - 1 - j) * row_bytes;
            let src = j * row_bytes;
            plane[dst..dst + row_bytes].copy_from_slice(&self.uncomp_buf[src..src + row_bytes]);
        }

        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = self.pix_fmt;
        frame.linesize[0] = row_bytes as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        if self.pix_fmt == AV_PIX_FMT_PAL8 {
            let mut pal_plane = [0u8; AVPALETTE_SIZE];
            for (j, v) in self.pal.iter().enumerate() {
                pal_plane[j * 4..j * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            frame.linesize[1] = AVPALETTE_SIZE as i32;
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal_plane));
        }
        Ok(Some(frame))
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if let Some(f) = self.decode_packet(pkt)? {
                    self.queue.push_back(f);
                }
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
}

macro_rules! screen_decoder {
    ($name:ident, $codec:expr, $cname:expr, $doc:expr) => {
        #[doc = $doc]
        pub struct $name {
            st: MsccState,
        }

        impl $name {
            #[must_use]
            pub fn new() -> Self {
                Self {
                    st: MsccState::new($codec),
                }
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl Decoder for $name {
            fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
                self.st.open(par)
            }
            fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
                self.st.send_packet(packet)
            }
            fn receive_frame(&mut self) -> Result<AVFrame, i32> {
                self.st.receive_frame()
            }
            fn codec_id(&self) -> i32 {
                $codec
            }
            fn name(&self) -> &'static str {
                $cname
            }
        }
    };
}

screen_decoder!(
    MsccDecoder,
    AV_CODEC_ID_MSCC,
    "mscc",
    "Mandsoft Screen Capture Codec decoder (`ff_mscc_decoder`)."
);
screen_decoder!(
    SrgcDecoder,
    AV_CODEC_ID_SRGC,
    "srgc",
    "Screen Recorder Gold Codec decoder (`ff_srgc_decoder`)."
);

#[cfg(test)]
mod tests {
    use super::*;

    fn params(width: i32, height: i32, bpcs: i32) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(0, AV_CODEC_ID_MSCC);
        p.width = width;
        p.height = height;
        p.bits_per_coded_sample = bpcs;
        p
    }

    #[test]
    fn init_rejects_unsupported_bpp() {
        let mut d = MsccDecoder::new();
        assert_eq!(d.open(&params(4, 4, 12)).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn init_rejects_degenerate_geometry() {
        let mut d = MsccDecoder::new();
        assert_eq!(d.open(&params(0, 4, 24)).unwrap_err(), AVERROR_INVALIDDATA);
        let mut d = MsccDecoder::new();
        assert_eq!(d.open(&params(4, -1, 24)).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn short_packet_is_a_noop() {
        let mut d = MsccDecoder::new();
        d.open(&params(4, 4, 24)).unwrap();
        d.send_packet(Some(&AVPacket::new(&[1, 2]))).unwrap();
        assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    }

    #[test]
    fn garbage_packet_errors_without_panic() {
        let mut d = MsccDecoder::new();
        d.open(&params(4, 4, 24)).unwrap();
        let pkt = AVPacket::new(&[0, 0, 0xFF, 0xFF, 0xFF, 0xFF]);
        assert_eq!(d.send_packet(Some(&pkt)).unwrap_err(), AVERROR_UNKNOWN);
    }

    #[test]
    fn rle_truncated_stream_is_invalid_data() {
        // A valid zlib stream of a run without the terminating 0,1.
        let rle = [2u8, 1, 2, 3];
        let z = rustmpeg_bitstream::inflate::deflate_zlib_stored(&rle);
        // SRGC-style packet: the whole zlib stream (no MSCC header XOR).
        let mut d = SrgcDecoder::new();
        let mut p = params(4, 4, 24);
        p.codec_id = AV_CODEC_ID_SRGC;
        d.open(&p).unwrap();
        assert_eq!(
            d.send_packet(Some(&AVPacket::new(&z))).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }
}
