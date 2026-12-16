//! ASCII/ANSI art decoder - port of `libavcodec/ansi.c` (release/9.1).
//!
//! Renders a text/attribute stream into a persistent PAL8 frame with the
//! CGA/VGA fonts, exactly mirroring the C state machine (`STATE_NORMAL`,
//! `STATE_ESCAPE`, `STATE_CODE`, `STATE_MUSIC_PREAMBLE`) and the escape-code
//! executor. Frames are emitted per packet, like the C decoder.
//!
//! Known limit: the C decoder registers `max_pixels = 640*480`, so a screen
//! mode switch beyond that (e.g. mode 17 -> 640x960) fails inside
//! `ff_set_dimensions`. `max_pixels` is an API option and this crate has no
//! option plumbing, so the port performs the resize instead. FATE samples
//! never exceed 640x400.

use crate::bintext::CGA_PALETTE;
use crate::cga_font::CGA_FONT;
use crate::vga16_font::VGA16_FONT;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ANSI;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket, av_clip};
use std::collections::VecDeque;

/// Bold/Bright-foreground (mode 1).
const ATTR_BOLD: i32 = 0x01;
/// Faint (mode 2). Set generically by the `m` handler, never inspected.
#[allow(dead_code)]
const ATTR_FAINT: i32 = 0x02;
/// Italics (mode 3).
#[allow(dead_code)]
const ATTR_ITALICS: i32 = 0x04;
/// Underline (mode 4).
#[allow(dead_code)]
const ATTR_UNDERLINE: i32 = 0x08;
/// Blink/Bright-background (mode 5).
const ATTR_BLINK: i32 = 0x10;
/// Reverse (mode 7).
const ATTR_REVERSE: i32 = 0x40;
/// Concealed (mode 8).
const ATTR_CONCEALED: i32 = 0x80;

/// CGA color index.
const DEFAULT_FG_COLOR: i32 = 7;
const DEFAULT_BG_COLOR: i32 = 0;
/// 80x25.
const DEFAULT_SCREEN_MODE: i32 = 3;

/// Font width in pixels.
const FONT_WIDTH: i32 = 8;

/// Map an ANSI color index to a CGA palette index.
const ANSI_TO_CGA: [u8; 16] = [0, 4, 2, 6, 1, 5, 3, 7, 8, 12, 10, 14, 9, 13, 11, 15];

/// Maximum number of escape arguments retained.
const MAX_NB_ARGS: i32 = 4;

/// ANSI parser state machine states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Normal,
    Escape,
    Code,
    MusicPreamble,
}

/// ANSI art decoder.
#[derive(Debug)]
pub struct AnsiDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    /// x cursor position (pixels).
    x: i32,
    /// y cursor position (pixels).
    y: i32,
    /// saved x cursor position.
    sx: i32,
    /// saved y cursor position.
    sy: i32,
    font: &'static [u8],
    font_height: i32,
    attributes: i32,
    fg: i32,
    bg: i32,
    first_frame: bool,
    state: State,
    args: [i32; MAX_NB_ARGS as usize],
    nb_args: i32,
    /// Persistent PAL8 pixel plane (`s->frame->data[0]`), stride = width.
    plane: Vec<u8>,
    /// Persistent palette (`s->frame->data[1]`), one `uint32_t` per entry.
    palette: [u32; 256],
    /// `AVCodecContext.frame_num` (frames decoded so far).
    frame_num: i64,
}

impl Default for AnsiDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            x: 0,
            y: 0,
            sx: 0,
            sy: 0,
            font: &VGA16_FONT,
            font_height: 16,
            attributes: 0,
            fg: DEFAULT_FG_COLOR,
            bg: DEFAULT_BG_COLOR,
            first_frame: false,
            state: State::Normal,
            args: [0; MAX_NB_ARGS as usize],
            nb_args: 0,
            plane: Vec::new(),
            palette: [0; 256],
            frame_num: 0,
        }
    }
}

impl AnsiDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn stride(&self) -> usize {
        self.width as usize
    }

    /// `set_palette`: CGA palette + 6x6x6 color cube + 24 grays.
    fn set_palette(&mut self) {
        self.palette[..16].copy_from_slice(&CGA_PALETTE);
        let mut n = 16usize;
        let color = |x: i32| (x * 40 + 55) as u32;
        for r in 0..6 {
            for g in 0..6 {
                for b in 0..6 {
                    self.palette[n] = 0xFF00_0000 | (color(r) << 16) | (color(g) << 8) | color(b);
                    n += 1;
                }
            }
        }
        for g in 0..24 {
            let gray = (g * 10 + 8) as u32;
            self.palette[n] = 0xFF00_0000 | (gray << 16) | (gray << 8) | gray;
            n += 1;
        }
    }

    /// `hscroll`: advance one text row, or scroll the frame up one row and
    /// blank the last row.
    fn hscroll(&mut self) {
        if self.y <= self.height - 2 * self.font_height {
            self.y += self.font_height;
            return;
        }
        let stride = self.stride();
        let width = stride;
        let fh = self.font_height as usize;
        let height = self.height as usize;
        let mut i = 0usize;
        while i + fh < height {
            self.plane
                .copy_within((i + fh) * stride..(i + fh) * stride + width, i * stride);
            i += 1;
        }
        while i < height {
            let off = i * stride;
            self.plane[off..off + width].fill(0);
            i += 1;
        }
    }

    /// `erase_line`: blank `xlength` bytes on the `font_height` rows starting
    /// at `y`, from column `xoffset`.
    fn erase_line(&mut self, xoffset: i32, xlength: i32) {
        if xlength <= 0 || xoffset < 0 {
            return;
        }
        let stride = self.stride();
        let xo = xoffset as usize;
        let xl = xlength as usize;
        for i in 0..self.font_height {
            let row = self.y + i;
            if row < 0 || row >= self.height {
                continue;
            }
            let off = row as usize * stride;
            let end = (xo + xl).min(stride);
            if xo < stride {
                self.plane[off + xo..off + end].fill(0);
            }
        }
    }

    /// `erase_screen`: blank the whole frame and home the cursor.
    fn erase_screen(&mut self) {
        self.plane.fill(0);
        self.x = 0;
        self.y = 0;
    }

    /// `ff_draw_pc_font`: draw one glyph with foreground/background indices.
    #[allow(clippy::too_many_arguments)]
    fn draw_pc_font(
        plane: &mut [u8],
        stride: usize,
        font: &[u8],
        font_height: i32,
        x: i32,
        y: i32,
        ch: u8,
        fg: i32,
        bg: i32,
    ) {
        let fh = font_height as usize;
        let base = ch as usize * fh;
        for char_y in 0..fh {
            let bits = font[base + char_y];
            let row = (y as usize + char_y) * stride + x as usize;
            for (col, dst) in plane[row..row + 8].iter_mut().enumerate() {
                *dst = if bits & (0x80 >> col) != 0 {
                    fg as u8
                } else {
                    bg as u8
                };
            }
        }
    }

    /// `draw_char`: render one character at the cursor, honoring attributes,
    /// then advance/wrap.
    fn draw_char(&mut self, c: u8) {
        let mut fg = self.fg;
        let mut bg = self.bg;
        if self.attributes & ATTR_BOLD != 0 {
            fg += 8;
        }
        if self.attributes & ATTR_BLINK != 0 {
            bg += 8;
        }
        if self.attributes & ATTR_REVERSE != 0 {
            std::mem::swap(&mut fg, &mut bg);
        }
        if self.attributes & ATTR_CONCEALED != 0 {
            fg = bg;
        }
        let stride = self.stride();
        Self::draw_pc_font(
            &mut self.plane,
            stride,
            self.font,
            self.font_height,
            self.x,
            self.y,
            c,
            fg,
            bg,
        );
        self.x += FONT_WIDTH;
        if self.x > self.width - FONT_WIDTH {
            self.x = 0;
            self.hscroll();
        }
    }

    /// `execute_code`: run one ANSI escape final byte.
    fn execute_code(&mut self, c: u8) {
        let mut width = self.width;
        let mut height = self.height;
        match c {
            b'A' => {
                // Cursor Up
                let d = if self.nb_args > 0 {
                    self.args[0] * self.font_height
                } else {
                    self.font_height
                };
                self.y = (self.y - d).max(0);
            }
            b'B' => {
                // Cursor Down
                let d = if self.nb_args > 0 {
                    self.args[0] * self.font_height
                } else {
                    self.font_height
                };
                self.y = (self.y + d).min(self.height - self.font_height);
            }
            b'C' => {
                // Cursor Right
                let d = if self.nb_args > 0 {
                    self.args[0] * FONT_WIDTH
                } else {
                    FONT_WIDTH
                };
                self.x = (self.x + d).min(self.width - FONT_WIDTH);
            }
            b'D' => {
                // Cursor Left
                let d = if self.nb_args > 0 {
                    self.args[0] * FONT_WIDTH
                } else {
                    FONT_WIDTH
                };
                self.x = (self.x - d).max(0);
            }
            b'H' | b'f' => {
                // Cursor Position / Horizontal and Vertical Position
                self.y = if self.nb_args > 0 {
                    av_clip(
                        (self.args[0] - 1) * self.font_height,
                        0,
                        self.height - self.font_height,
                    )
                } else {
                    0
                };
                self.x = if self.nb_args > 1 {
                    av_clip((self.args[1] - 1) * FONT_WIDTH, 0, self.width - FONT_WIDTH)
                } else {
                    0
                };
            }
            b'h' | b'l' => {
                // set/reset screen mode
                if self.nb_args < 2 {
                    self.args[0] = DEFAULT_SCREEN_MODE;
                }
                match self.args[0] {
                    0 | 1 | 4 | 5 | 13 | 19 => {
                        // 320x200 (25 rows)
                        self.font = &CGA_FONT;
                        self.font_height = 8;
                        width = 40 << 3;
                        height = 25 << 3;
                    }
                    2 | 3 => {
                        // 640x400 (25 rows)
                        self.font = &VGA16_FONT;
                        self.font_height = 16;
                        width = 80 << 3;
                        height = 25 << 4;
                    }
                    6 | 14 => {
                        // 640x200 (25 rows)
                        self.font = &CGA_FONT;
                        self.font_height = 8;
                        width = 80 << 3;
                        height = 25 << 3;
                    }
                    7 => {
                        // set line wrapping
                    }
                    15 | 16 => {
                        // 640x350 (43 rows)
                        self.font = &CGA_FONT;
                        self.font_height = 8;
                        width = 80 << 3;
                        height = 43 << 3;
                    }
                    17 | 18 => {
                        // 640x480 (60 rows)
                        self.font = &CGA_FONT;
                        self.font_height = 8;
                        width = 80 << 3;
                        height = 60 << 4;
                    }
                    _ => {
                        // avpriv_request_sample: Unsupported screen mode
                    }
                }
                self.x = av_clip(self.x, 0, width - FONT_WIDTH);
                self.y = av_clip(self.y, 0, height - self.font_height);
                if width != self.width || height != self.height {
                    self.width = width;
                    self.height = height;
                    self.plane = vec![0u8; width as usize * height as usize];
                    self.set_palette();
                    self.erase_screen();
                } else if c == b'l' {
                    self.erase_screen();
                }
            }
            b'J' => {
                // Erase in Page
                match self.args[0] {
                    0 => {
                        self.erase_line(self.x, self.width - self.x);
                        if self.y < self.height - self.font_height {
                            let stride = self.stride();
                            let start = (self.y + self.font_height) as usize * stride;
                            self.plane[start..].fill(0);
                        }
                    }
                    1 => {
                        self.erase_line(0, self.x);
                        if self.y > 0 {
                            let stride = self.stride();
                            self.plane[..self.y as usize * stride].fill(0);
                        }
                    }
                    2 => self.erase_screen(),
                    _ => {}
                }
            }
            b'K' => {
                // Erase in Line
                match self.args[0] {
                    0 => self.erase_line(self.x, self.width - self.x),
                    1 => self.erase_line(0, self.x),
                    2 => self.erase_line(0, self.width),
                    _ => {}
                }
            }
            b'm' => {
                // Select Graphics Rendition
                if self.nb_args == 0 {
                    self.nb_args = 1;
                    self.args[0] = 0;
                }
                let nb = self.nb_args.min(MAX_NB_ARGS);
                let mut i = 0;
                while i < nb {
                    let m = self.args[i as usize];
                    if m == 0 {
                        self.attributes = 0;
                        self.fg = DEFAULT_FG_COLOR;
                        self.bg = DEFAULT_BG_COLOR;
                    } else if m == 1 || m == 2 || m == 3 || m == 4 || m == 5 || m == 7 || m == 8 {
                        self.attributes |= 1 << (m - 1);
                    } else if (30..=37).contains(&m) {
                        self.fg = i32::from(ANSI_TO_CGA[(m - 30) as usize]);
                    } else if m == 38
                        && i + 2 < nb
                        && self.args[(i + 1) as usize] == 5
                        && self.args[(i + 2) as usize] < 256
                    {
                        let index = self.args[(i + 2) as usize];
                        self.fg = if index < 16 {
                            i32::from(ANSI_TO_CGA[index as usize])
                        } else {
                            index
                        };
                        i += 2;
                    } else if m == 39 {
                        self.fg = i32::from(ANSI_TO_CGA[DEFAULT_FG_COLOR as usize]);
                    } else if (40..=47).contains(&m) {
                        self.bg = i32::from(ANSI_TO_CGA[(m - 40) as usize]);
                    } else if m == 48
                        && i + 2 < nb
                        && self.args[(i + 1) as usize] == 5
                        && self.args[(i + 2) as usize] < 256
                    {
                        let index = self.args[(i + 2) as usize];
                        self.bg = if index < 16 {
                            i32::from(ANSI_TO_CGA[index as usize])
                        } else {
                            index
                        };
                        i += 2;
                    } else if m == 49 {
                        self.bg = i32::from(ANSI_TO_CGA[DEFAULT_BG_COLOR as usize]);
                    } else {
                        // avpriv_request_sample: Unsupported rendition parameter
                    }
                    i += 1;
                }
            }
            b'n' | b'R' => {
                // Device Status Report / report current line and column: ignore
            }
            b's' => {
                // Save Cursor Position
                self.sx = self.x;
                self.sy = self.y;
            }
            b'u' => {
                // Restore Cursor Position
                self.x = av_clip(self.sx, 0, self.width - FONT_WIDTH);
                self.y = av_clip(self.sy, 0, self.height - self.font_height);
            }
            _ => {
                // avpriv_request_sample: Unknown escape code
            }
        }
        self.x = av_clip(self.x, 0, self.width - FONT_WIDTH);
        self.y = av_clip(self.y, 0, self.height - self.font_height);
    }

    /// `decode_frame` body: parse one packet into the persistent frame.
    fn decode(&mut self, data: &[u8]) -> AVFrame {
        if self.frame_num == 0 {
            self.plane.fill(0);
            self.palette = [0; 256];
        }
        self.set_palette();
        if !self.first_frame {
            self.erase_screen();
            self.first_frame = true;
        }

        let mut pos = 0usize;
        while pos < data.len() {
            let b = data[pos];
            match self.state {
                State::Normal => match b {
                    0x00 | 0x07 | 0x1A => {} // NUL / BEL / SUB: ignore
                    0x08 => {
                        // BS
                        self.x = (self.x - 1).max(0);
                    }
                    0x09 => {
                        // HT
                        let i = self.x / FONT_WIDTH;
                        let count = ((i + 8) & !7) - i;
                        for _ in 0..count {
                            self.draw_char(b' ');
                        }
                    }
                    0x0A => {
                        // LF, falls through to CR
                        self.hscroll();
                        self.x = 0;
                    }
                    0x0D => {
                        // CR
                        self.x = 0;
                    }
                    0x0C => {
                        // FF
                        self.erase_screen();
                    }
                    0x1B => {
                        // ESC
                        self.state = State::Escape;
                    }
                    _ => self.draw_char(b),
                },
                State::Escape => {
                    if b == b'[' {
                        self.state = State::Code;
                        self.nb_args = 0;
                        self.args[0] = -1;
                    } else {
                        self.state = State::Normal;
                        self.draw_char(0x1B);
                        // C `continue`: re-process this byte in STATE_NORMAL.
                        continue;
                    }
                }
                State::Code => match b {
                    b'0'..=b'9' => {
                        let n = self.nb_args;
                        if n < MAX_NB_ARGS && self.args[n as usize] < 6553 {
                            self.args[n as usize] =
                                self.args[n as usize].max(0) * 10 + i32::from(b - b'0');
                        }
                    }
                    b';' => {
                        if self.nb_args < MAX_NB_ARGS {
                            self.nb_args += 1;
                        }
                        if self.nb_args < MAX_NB_ARGS {
                            self.args[self.nb_args as usize] = 0;
                        }
                    }
                    b'M' => self.state = State::MusicPreamble,
                    b'=' | b'?' => {} // ignore
                    _ => {
                        let n = self.nb_args;
                        if n < MAX_NB_ARGS && self.args[n as usize] >= 0 {
                            self.nb_args += 1;
                        }
                        self.execute_code(b);
                        self.state = State::Normal;
                    }
                },
                State::MusicPreamble => {
                    if b == 0x0E || b == 0x1B {
                        self.state = State::Normal;
                    }
                    // ignore music data
                }
            }
            pos += 1;
        }

        self.frame_num += 1;
        self.make_frame()
    }

    /// Snapshot the persistent frame (plane copy + palette) as an `AVFrame`.
    fn make_frame(&self) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = AV_PIX_FMT_PAL8;
        frame.linesize[0] = self.width;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        let mut pal = [0u8; 1024];
        for (i, v) in self.palette.iter().enumerate() {
            pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        frame.linesize[1] = 1024;
        frame
    }
}

impl Decoder for AnsiDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.font = &VGA16_FONT;
        self.font_height = 16;
        self.fg = DEFAULT_FG_COLOR;
        self.bg = DEFAULT_BG_COLOR;
        if self.width <= 0 || self.height <= 0 {
            self.width = 80 << 3;
            self.height = 25 << 4;
        } else if self.width % FONT_WIDTH != 0 || self.height % self.font_height != 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        self.plane = vec![0u8; self.width as usize * self.height as usize];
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
                let frame = self.decode(pkt.data());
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
        // avcodec_flush_buffers() resets the generic frame counter; the
        // ANSI-specific context (cursor, parser state, plane) persists.
        self.frame_num = 0;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ANSI
    }

    fn name(&self) -> &'static str {
        "ansi"
    }
}
