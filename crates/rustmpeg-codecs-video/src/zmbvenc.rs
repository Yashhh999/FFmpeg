//! Zip Motion Blocks Video encoder - literal port of `libavcodec/zmbvenc.c`
//! (FFmpeg release/9.1), with one documented substitution: upstream compresses
//! with zlib's `deflate(Z_SYNC_FLUSH)`; this port emits an equivalent
//! continuous zlib stream made of stored (uncompressed) deflate blocks plus a
//! sync flush. Any conforming inflater - including FFmpeg's - decodes it to
//! the same bytes; the compressed bytes themselves are not zlib-identical.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ZMBV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB555LE, AV_PIX_FMT_RGB565LE,
};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const ZMBV_KEYFRAME: u8 = 1;
const ZMBV_DELTAPAL: u8 = 2;
const ZMBV_BLOCK: usize = 16;

const AV_PIX_FMT_BGR0: i32 = 121;

// Keyframe header format values.
const ZMBV_FMT_8BPP: u8 = 4;
const ZMBV_FMT_15BPP: u8 = 5;
const ZMBV_FMT_16BPP: u8 = 6;
const ZMBV_FMT_32BPP: u8 = 8;

/// ZMBV encoder (`ff_zmbv_encoder`).
#[derive(Debug)]
pub struct ZmbvEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    lrange: i32,
    urange: i32,
    work_buf: Vec<u8>,
    pal: [u8; 768],
    pal2: [u32; 256],
    prev_buf: Vec<u8>,
    prev_off: usize,
    pstride: usize,
    keyint: i32,
    curfrm: i32,
    bypp: usize,
    fmt: u8,
    score_tab: [i32; ZMBV_BLOCK * ZMBV_BLOCK * 4 + 1],
    z_started: bool,
    /// `avctx->me_range` (option, default 0).
    pub me_range: i32,
    /// `avctx->compression_level` (-1 = `FF_COMPRESSION_DEFAULT`).
    pub compression_level: i32,
}

impl Default for ZmbvEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            lrange: 8,
            urange: 8,
            work_buf: Vec::new(),
            pal: [0; 768],
            pal2: [0; 256],
            prev_buf: Vec::new(),
            prev_off: 0,
            pstride: 0,
            keyint: 0,
            curfrm: 0,
            bypp: 0,
            fmt: 0,
            score_tab: [0; ZMBV_BLOCK * ZMBV_BLOCK * 4 + 1],
            z_started: false,
            me_range: 0,
            compression_level: -1,
        }
    }
}

/// Emit one stored deflate block (BFINAL=0) carrying `data`.
fn put_stored_block(out: &mut Vec<u8>, data: &[u8]) {
    let mut off = 0usize;
    while off < data.len() {
        let n = (data.len() - off).min(0xffff);
        out.push(0); // BFINAL=0, BTYPE=00, padded to byte boundary
        out.extend_from_slice(&(n as u16).to_le_bytes());
        out.extend_from_slice(&(!(n as u16)).to_le_bytes());
        out.extend_from_slice(&data[off..off + n]);
        off += n;
    }
}

/// zlib `Z_SYNC_FLUSH`: empty stored block.
fn put_sync_flush(out: &mut Vec<u8>) {
    out.extend_from_slice(&[0x00, 0x00, 0x00, 0xFF, 0xFF]);
}

impl ZmbvEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn block_cmp(
        &self,
        src: &[u8],
        src_off: usize,
        stride: usize,
        src2: &[u8],
        src2_off: isize,
        stride2: usize,
        bw: usize,
        bh: usize,
        xored: &mut bool,
    ) -> i32 {
        let mut histogram = [0u32; 256];
        let bw_bytes = bw * self.bypp;
        for j in 0..bh {
            let so = src_off + j * stride;
            let s2o = src2_off + (j * stride2) as isize;
            for i in 0..bw_bytes {
                let a = src.get(so + i).copied().unwrap_or(0);
                let b = if s2o + i as isize >= 0 {
                    src2.get((s2o + i as isize) as usize).copied().unwrap_or(0)
                } else {
                    0
                };
                histogram[(a ^ b) as usize] += 1;
            }
        }
        *xored = histogram[0] < (bw_bytes * bh) as u32;
        if !*xored {
            return 0;
        }
        let mut sum = 0i32;
        for h in histogram {
            sum = sum.wrapping_add(self.score_tab[h as usize]);
        }
        sum
    }

    #[allow(clippy::too_many_arguments)]
    fn me(
        &self,
        src: &[u8],
        src_off: usize,
        sstride: usize,
        prev: &[u8],
        prev_off: usize,
        pstride: usize,
        x: usize,
        y: usize,
        mx: &mut i32,
        my: &mut i32,
        xored: &mut bool,
    ) -> i32 {
        let mx0 = *mx;
        let my0 = *my;
        let bw = ZMBV_BLOCK.min(self.width as usize - x);
        let bh = ZMBV_BLOCK.min(self.height as usize - y);

        let mut bv = self.block_cmp(src, src_off, sstride, prev, prev_off as isize, pstride, bw, bh, xored);
        *mx = 0;
        *my = 0;
        if bv == 0 {
            return 0;
        }
        if mx0 != 0 || my0 != 0 {
            let off = prev_off as isize + (mx0 * self.bypp as i32) as isize + (my0 * pstride as i32) as isize;
            let mut txored = false;
            let tv = self.block_cmp(src, src_off, sstride, prev, off, pstride, bw, bh, &mut txored);
            if tv < bv {
                bv = tv;
                *mx = mx0;
                *my = my0;
                *xored = txored;
                if bv == 0 {
                    return 0;
                }
            }
        }
        for dy in -self.lrange..=self.urange {
            for dx in -self.lrange..=self.urange {
                if dx == 0 && dy == 0 {
                    continue;
                }
                if dx == mx0 && dy == my0 {
                    continue;
                }
                let off = prev_off as isize + (dx * self.bypp as i32) as isize + (dy * pstride as i32) as isize;
                let mut txored = false;
                let tv = self.block_cmp(src, src_off, sstride, prev, off, pstride, bw, bh, &mut txored);
                if tv < bv {
                    bv = tv;
                    *mx = dx;
                    *my = dy;
                    *xored = txored;
                    if bv == 0 {
                        return 0;
                    }
                }
            }
        }
        bv
    }

    fn encode_frame(&mut self, frame: &AVFrame) -> Result<AVPacket, i32> {
        let keyframe = self.curfrm == 0;
        self.curfrm += 1;
        if self.curfrm == self.keyint {
            self.curfrm = 0;
        }

        let palptr: Option<Vec<u32>> = if self.fmt == ZMBV_FMT_8BPP {
            frame.buf[1].as_ref().map(|b| {
                let d = b.as_slice();
                let mut v = vec![0u32; 256];
                for (i, e) in v.iter_mut().enumerate() {
                    let o = i * 4;
                    if o + 4 <= d.len() {
                        *e = u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]);
                    }
                }
                v
            })
        } else {
            None
        };
        let chpal = !keyframe
            && palptr.as_ref().map_or(false, |p| {
                let mut changed = false;
                for (i, &v) in p.iter().enumerate() {
                    if v != self.pal2[i] {
                        changed = true;
                        break;
                    }
                }
                changed
            });

        let mut work_size = 0usize;
        if chpal {
            if let Some(p) = &palptr {
                for i in 0..256 {
                    let v = p[i];
                    let tpal = [(v >> 16) as u8, (v >> 8) as u8, v as u8];
                    self.work_buf[work_size] = tpal[0] ^ self.pal[i * 3];
                    self.work_buf[work_size + 1] = tpal[1] ^ self.pal[i * 3 + 1];
                    self.work_buf[work_size + 2] = tpal[2] ^ self.pal[i * 3 + 2];
                    work_size += 3;
                    self.pal[i * 3] = tpal[0];
                    self.pal[i * 3 + 1] = tpal[1];
                    self.pal[i * 3 + 2] = tpal[2];
                }
                self.pal2.copy_from_slice(p);
            }
        }

        let src_plane = frame.plane(0);
        let src_stride = frame.linesize[0] as usize;
        let w = self.width as usize;
        let h = self.height as usize;

        if keyframe {
            if let Some(p) = &palptr {
                for i in 0..256 {
                    let v = p[i];
                    self.pal[i * 3] = (v >> 16) as u8;
                    self.pal[i * 3 + 1] = (v >> 8) as u8;
                    self.pal[i * 3 + 2] = v as u8;
                }
                self.work_buf[..768].copy_from_slice(&self.pal);
                self.pal2.copy_from_slice(p);
                work_size = 768;
            }
            for i in 0..h {
                let s = i * src_stride;
                let d = work_size;
                let n = w * self.bypp;
                if s + n <= src_plane.len() {
                    self.work_buf[d..d + n].copy_from_slice(&src_plane[s..s + n]);
                }
                work_size += n;
            }
        } else {
            let bw = (w + ZMBV_BLOCK - 1) / ZMBV_BLOCK;
            let bh = (h + ZMBV_BLOCK - 1) / ZMBV_BLOCK;
            let mv_start = work_size;
            let mv_len = (bw * bh * 2 + 3) & !3;
            for v in self.work_buf[mv_start..mv_start + mv_len].iter_mut() {
                *v = 0;
            }
            work_size += mv_len;
            let mut mx = 0i32;
            let mut my = 0i32;
            let mut prev_off = self.prev_off;
            let prev = std::mem::take(&mut self.prev_buf);
            let mut src_off = 0usize;
            let mut mv_pos = mv_start;
            let mut y = 0usize;
            while y < h {
                let bh2 = ZMBV_BLOCK.min(h - y);
                let mut x = 0usize;
                while x < w {
                    let bw2 = ZMBV_BLOCK.min(w - x);
                    let tsrc = src_off + x * self.bypp;
                    let tprev = prev_off + x * self.bypp;
                    let mut xored = false;
                    self.me(
                        &src_plane,
                        tsrc,
                        src_stride,
                        &prev,
                        tprev,
                        self.pstride,
                        x,
                        y,
                        &mut mx,
                        &mut my,
                        &mut xored,
                    );
                    self.work_buf[mv_pos] = ((mx * 2) | i32::from(xored)) as u8;
                    self.work_buf[mv_pos + 1] = (my * 2) as u8;
                    mv_pos += 2;
                    let tprev2 = (tprev as isize + (mx * self.bypp as i32) as isize + (my * self.pstride as i32) as isize) as usize;
                    if xored {
                        for j in 0..bh2 {
                            for i in 0..bw2 * self.bypp {
                                let a = src_plane.get(tsrc + j * src_stride + i).copied().unwrap_or(0);
                                let b = prev.get(tprev2 + j * self.pstride + i).copied().unwrap_or(0);
                                if work_size < self.work_buf.len() {
                                    self.work_buf[work_size] = a ^ b;
                                }
                                work_size += 1;
                            }
                        }
                    }
                    x += ZMBV_BLOCK;
                }
                src_off += src_stride * ZMBV_BLOCK;
                prev_off += self.pstride * ZMBV_BLOCK;
                y += ZMBV_BLOCK;
            }
            self.prev_buf = prev;
        }

        // Save the previous frame.
        for i in 0..h {
            let s = i * src_stride;
            let d = self.prev_off + i * self.pstride;
            let n = w * self.bypp;
            if s + n <= src_plane.len() && d + n <= self.prev_buf.len() {
                self.prev_buf[d..d + n].copy_from_slice(&src_plane[s..s + n]);
            }
        }

        // Compress with a continuous zlib stream (stored blocks + sync flush).
        let mut comp = Vec::new();
        if keyframe || !self.z_started {
            comp.extend_from_slice(&[0x78, 0x01]);
            self.z_started = true;
        }
        put_stored_block(&mut comp, &self.work_buf[..work_size]);
        put_sync_flush(&mut comp);

        let mut pkt_data = Vec::with_capacity(comp.len() + 7);
        let mut fl = 0u8;
        if keyframe {
            fl |= ZMBV_KEYFRAME;
        }
        if chpal {
            fl |= ZMBV_DELTAPAL;
        }
        pkt_data.push(fl);
        if keyframe {
            pkt_data.push(0); // hi version
            pkt_data.push(1); // lo version
            pkt_data.push(1); // compression
            pkt_data.push(self.fmt); // format
            pkt_data.push(ZMBV_BLOCK as u8); // block width
            pkt_data.push(ZMBV_BLOCK as u8); // block height
        }
        pkt_data.extend_from_slice(&comp);
        let mut pkt = AVPacket::new(&pkt_data);
        if keyframe {
            pkt.flags |= rustmpeg_util::pkt_flag::KEY;
        }
        Ok(pkt)
    }
}

impl Encoder for ZmbvEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        match par.format {
            AV_PIX_FMT_PAL8 => {
                self.fmt = ZMBV_FMT_8BPP;
                self.bypp = 1;
            }
            AV_PIX_FMT_RGB555LE => {
                self.fmt = ZMBV_FMT_15BPP;
                self.bypp = 2;
            }
            AV_PIX_FMT_RGB565LE => {
                self.fmt = ZMBV_FMT_16BPP;
                self.bypp = 2;
            }
            AV_PIX_FMT_BGR0 => {
                self.fmt = ZMBV_FMT_32BPP;
                self.bypp = 4;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        if self.width <= 0 || self.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let total = ZMBV_BLOCK * ZMBV_BLOCK * self.bypp;
        for i in 1..=total {
            let p = i as f64 / total as f64;
            self.score_tab[i] = (-(i as f64) * p.log2() * 256.0) as i32;
        }

        self.curfrm = 0;
        self.keyint = 0; // avctx->keyint_min default
        self.lrange = 8;
        self.urange = 8;
        if self.me_range > 0 {
            self.lrange = self.me_range.min(64);
            self.urange = self.me_range.min(63);
        }

        let w = self.width as usize;
        let h = self.height as usize;
        let comp_size = w * self.bypp * h + 1024 + ((w + ZMBV_BLOCK - 1) / ZMBV_BLOCK) * ((h + ZMBV_BLOCK - 1) / ZMBV_BLOCK) * 2 + 4;
        self.work_buf = vec![0u8; comp_size];
        self.pstride = align16((w + self.lrange as usize) * self.bypp);
        let prev_size = align16(self.lrange as usize * self.bypp)
            + self.pstride * (self.lrange as usize + h + self.urange as usize);
        self.prev_off = align16(self.lrange as usize * self.bypp) + self.pstride * self.lrange as usize;
        self.prev_buf = vec![0u8; prev_size];
        self.pal = [0; 768];
        self.pal2 = [0; 256];
        self.z_started = false;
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
                let pkt = self.encode_frame(f)?;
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
        AV_CODEC_ID_ZMBV
    }

    fn name(&self) -> &'static str {
        "zmbv"
    }
}

fn align16(v: usize) -> usize {
    (v + 15) & !15
}
