//! CDToons video decoder - literal port of `libavcodec/cdtoons.c`.
//!
//! Packets carry a 44-byte header, a table of newly defined sprites (sprite
//! bitmaps plus palette sprites), optional embedded `Diff` frames, and a list
//! of referenced sprites composited onto a persistent `AV_PIX_FMT_PAL8`
//! canvas.
//!
//! # Documented limits
//! * Sprite/palette stores are fixed at `CDTOONS_MAX_SPRITES` (1200), exactly
//!   like upstream.
//! * Rendering that runs past a sprite's data is a warning upstream; this
//!   port returns normally after the same partial render (the canvas keeps
//!   whatever was drawn).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CDTOONS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const CDTOONS_HEADER_SIZE: usize = 44;
const CDTOONS_MAX_SPRITES: usize = 1200;
const AVPALETTE_SIZE: usize = 1024;

#[inline]
fn be16(data: &[u8], pos: usize) -> u16 {
    u16::from_be_bytes([data[pos], data[pos + 1]])
}

#[inline]
fn be32(data: &[u8], pos: usize) -> u32 {
    u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
}

/// `CDToonsSprite`.
#[derive(Debug, Default)]
struct CdToonsSprite {
    flags: u16,
    owner_frame: u16,
    start_frame: u16,
    end_frame: u16,
    size: u32,
    data: Vec<u8>,
    active: bool,
}

/// CDToons decoder (`ff_cdtoons_decoder`).
#[derive(Debug)]
pub struct CdToonsDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    frame: AVFrame,
    last_pal_id: u16,
    pal: [u32; 256],
    sprites: Vec<CdToonsSprite>,
}

impl Default for CdToonsDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            frame: AVFrame::new(),
            last_pal_id: 0,
            pal: [0; 256],
            sprites: (0..CDTOONS_MAX_SPRITES)
                .map(|_| CdToonsSprite::default())
                .collect(),
        }
    }
}

impl CdToonsDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `ff_reget_buffer`: persistent canvas, copy-on-write when a queued
    /// output frame still shares the buffer.
    fn reget_frame(&mut self) -> AVFrame {
        let mut frame = self.frame.clone();
        if frame.buf[0].is_none() {
            frame.format = AV_PIX_FMT_PAL8;
            frame.width = self.width;
            frame.height = self.height;
            frame.linesize[0] = self.width;
            frame.buf[0] = Some(AVBuffer::from_bytes(&vec![
                0u8;
                (self.width.max(0) as usize)
                    * (self.height.max(0)
                        as usize)
            ]));
        }
        if frame.buf[1].is_none() {
            frame.buf[1] = Some(AVBuffer::from_bytes(&[0u8; AVPALETTE_SIZE]));
        }
        frame
    }

    /// `cdtoons_render_sprite`: returns 0 on success, 1 when the sprite data
    /// is exhausted.
    fn render_sprite(
        &mut self,
        frame: &mut AVFrame,
        data: &[u8],
        dst_x: i32,
        dst_y: i32,
        width: i32,
        height: i32,
    ) -> i32 {
        let end = data.len();
        let mut next_line = 0usize;
        let mut width = width;
        let mut height = height;
        let mut dst_x = dst_x;

        if dst_x + width > self.width {
            width = self.width - dst_x;
        }
        if dst_y + height > self.height {
            height = self.height - dst_y;
        }

        let mut skip = 0i32;
        if dst_x < 0 {
            skip = -dst_x;
            if width <= skip {
                return 0;
            }
            dst_x = 0;
        }

        let linesize = frame.linesize[0] as usize;
        let plane = frame.plane_mut(0);

        for y in 0..height {
            let mut d = next_line;
            if end - d < 2 {
                return 1;
            }
            let line_size = be16(data, d) as usize;
            d += 2;
            if end - d < line_size {
                return 1;
            }
            next_line = d + line_size;
            if dst_y + y < 0 {
                continue;
            }

            let row = (dst_y + y) as usize;
            let dest = &mut plane[row * linesize + dst_x as usize..];

            let mut to_skip = skip;
            let mut x = 0i32;
            while x < width - skip {
                if d >= end {
                    return 1;
                }
                let val = data[d];
                d += 1;
                let raw = val & 0x80 == 0;
                let mut size = i32::from(val & 0x7F) + 1;

                if to_skip >= size {
                    to_skip -= size;
                    let step = if raw { size } else { 1 };
                    if (next_line as i64 - d as i64) < i64::from(step) {
                        return 1;
                    }
                    d += step as usize;
                    continue;
                } else if to_skip != 0 {
                    size -= to_skip;
                    if raw {
                        if (next_line as i64 - d as i64) < i64::from(to_skip) {
                            return 1;
                        }
                        d += to_skip as usize;
                    }
                    to_skip = 0;
                }

                if x + size >= width - skip {
                    size = width - skip - x;
                }

                if raw {
                    if (next_line as i64 - d as i64) < i64::from(size) {
                        return 1;
                    }
                    dest[x as usize..(x + size) as usize]
                        .copy_from_slice(&data[d..d + size as usize]);
                    d += size as usize;
                } else {
                    let color = data[d];
                    d += 1;
                    if color != 0 {
                        dest[x as usize..(x + size) as usize].fill(color);
                    }
                }
                x += size;
            }
        }

        0
    }

    fn decode_frame(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let data = pkt.data();
        let buf_size = data.len();
        if buf_size < CDTOONS_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut frame = self.reget_frame();

        let mut pos = 0usize;
        pos += 2; // version?
        let frame_id = be16(data, pos);
        pos += 2;
        pos += 2; // blocks_valid_until
        pos += 1;
        let background_color = data[pos];
        pos += 1;
        pos += 16; // clip rect, dirty rect
        pos += 4; // flags
        let sprite_count = be16(data, pos);
        pos += 2;
        let sprite_offset = be16(data, pos) as usize;
        pos += 2;
        pos += 2; // max block id?
        let referenced_count = data[pos];
        pos += 1;
        pos += 1;
        let palette_id = be16(data, pos);
        pos += 2;
        let palette_set = data[pos];
        pos += 1;
        pos += 5;
        debug_assert_eq!(pos, CDTOONS_HEADER_SIZE);

        if sprite_offset > buf_size {
            return Err(AVERROR_INVALIDDATA);
        }

        // Read new sprites introduced in this frame.
        let mut buf = sprite_offset;
        for _ in 0..sprite_count {
            if buf + 14 > buf_size {
                return Err(AVERROR_INVALIDDATA);
            }
            let sprite_id = be16(data, buf) as usize;
            buf += 2;
            if sprite_id >= CDTOONS_MAX_SPRITES {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.sprites[sprite_id].active {
                return Err(AVERROR_INVALIDDATA);
            }
            let flags = be16(data, buf);
            buf += 2;
            let size = be32(data, buf);
            buf += 4;
            if size < 14 {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = size - 14;
            self.sprites[sprite_id].flags = flags;
            self.sprites[sprite_id].size = size;
            self.sprites[sprite_id].owner_frame = frame_id;
            self.sprites[sprite_id].start_frame = be16(data, buf);
            buf += 2;
            self.sprites[sprite_id].end_frame = be16(data, buf);
            buf += 2;
            buf += 2;

            if size as usize > buf_size || buf + size as usize > buf_size {
                return Err(AVERROR_INVALIDDATA);
            }
            self.sprites[sprite_id].data = data[buf..buf + size as usize].to_vec();
            self.sprites[sprite_id].active = true;
            buf += size as usize;
        }

        // Render embedded sprites.
        let mut saw_embedded_sprites = false;
        while buf < buf_size {
            if buf + 8 > buf_size {
                return Err(AVERROR_INVALIDDATA);
            }
            let tag = be32(data, buf);
            buf += 4;
            let size = be32(data, buf);
            buf += 4;
            if tag == u32::from_be_bytes(*b"Diff") {
                if buf + 10 > buf_size {
                    return Err(AVERROR_INVALIDDATA);
                }
                let diff_count = be16(data, buf);
                buf += 2;
                buf += 8; // clip rect?
                for _ in 0..diff_count {
                    if buf + 16 > buf_size {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let top = be16(data, buf) as i16;
                    buf += 2;
                    let left = be16(data, buf) as i16;
                    buf += 2;
                    buf += 4; // bottom, right
                    let diff_size = be32(data, buf);
                    buf += 4;
                    let width = be16(data, buf);
                    buf += 2;
                    let height = be16(data, buf);
                    buf += 2;
                    if diff_size < 8 || i64::from(diff_size) - 4 > (buf_size - buf) as i64 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let render_len = (diff_size - 8) as usize;
                    let render_data = data[buf + 4..buf + 4 + render_len].to_vec();
                    let _ = self.render_sprite(
                        &mut frame,
                        &render_data,
                        i32::from(left),
                        i32::from(top),
                        i32::from(width),
                        i32::from(height),
                    );
                    buf += (diff_size - 4) as usize;
                }
                saw_embedded_sprites = true;
            } else {
                if size < 8 || i64::from(size) - 8 > (buf_size - buf) as i64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                buf += (size - 8) as usize;
            }
        }

        if !saw_embedded_sprites {
            // Render referenced sprites.
            let mut rbuf = CDTOONS_HEADER_SIZE;
            let eod = sprite_offset;
            for i in 0..referenced_count {
                if rbuf + 10 > eod {
                    return Err(AVERROR_INVALIDDATA);
                }
                let sprite_id = be16(data, rbuf) as usize;
                rbuf += 2;
                let top = be16(data, rbuf) as i16;
                rbuf += 2;
                let left = be16(data, rbuf) as i16;
                rbuf += 2;
                rbuf += 2; // bottom
                let right = be16(data, rbuf) as i16;
                rbuf += 2;

                if i == 0 && sprite_id == 0 {
                    // Clear background (memset over linesize*height).
                    frame.plane_mut(0).fill(background_color);
                }
                if right == 0 {
                    continue;
                }
                if sprite_id >= CDTOONS_MAX_SPRITES {
                    return Err(AVERROR_INVALIDDATA);
                }
                if !self.sprites[sprite_id].active {
                    continue;
                }
                if self.sprites[sprite_id].size < 14 {
                    continue;
                }

                let sprite_data = self.sprites[sprite_id].data.clone();
                let size = self.sprites[sprite_id].size as usize;
                let height = be16(&sprite_data, 0);
                let width = be16(&sprite_data, 2);
                let _ = self.render_sprite(
                    &mut frame,
                    &sprite_data[14..size],
                    i32::from(left),
                    i32::from(top),
                    i32::from(width),
                    i32::from(height),
                );
            }

            if palette_id != 0 && palette_id != self.last_pal_id {
                if palette_id as usize >= CDTOONS_MAX_SPRITES {
                    return Err(AVERROR_INVALIDDATA);
                }
                let pid = palette_id as usize;
                if !self.sprites[pid].active {
                    // Sprite missing (can happen while seeking): upstream
                    // jumps to the discard/output tail.
                } else if self.sprites[pid].size != 256 * 2 * 3 {
                    return Err(AVERROR_INVALIDDATA);
                } else {
                    self.last_pal_id = palette_id;
                    if palette_set == 0 {
                        let palette_data = &self.sprites[pid].data;
                        for i in 0..256 {
                            let r = u32::from(palette_data[i * 6]);
                            let g = u32::from(palette_data[i * 6 + 2]);
                            let b = u32::from(palette_data[i * 6 + 4]);
                            self.pal[i] = 0xFF00_0000 | (r << 16) | (g << 8) | b;
                        }
                        // First palette entry indicates transparency.
                        self.pal[0] = 0;
                    }
                }
            }
        }
        // Discard outdated blocks.
        for sprite in &mut self.sprites {
            if sprite.end_frame > frame_id {
                continue;
            }
            sprite.active = false;
        }

        {
            let pal_plane = frame.plane_mut(1);
            for (i, v) in self.pal.iter().enumerate() {
                pal_plane[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        self.frame = frame.clone_ref();
        Ok(frame)
    }
}

impl Decoder for CdToonsDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width < 0 || par.height < 0 {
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
                let frame = self.decode_frame(pkt)?;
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
        self.last_pal_id = 0;
        for sprite in &mut self.sprites {
            sprite.active = false;
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_CDTOONS
    }

    fn name(&self) -> &'static str {
        "cdtoons"
    }
}
