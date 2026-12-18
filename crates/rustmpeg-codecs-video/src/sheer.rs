//! BitJazz SheerVideo decoder - port of `libavcodec/sheervideo.c`
//! (release/9.1) plus the VLC tables of `sheervideodata.h`.
//!
//! Supported format: `YbYr` (8-bit YUV 4:2:2, `AV_PIX_FMT_YUV422P`), the
//! format of the verified sample. The remaining Sheer formats are
//! declined with [`AVERROR_PATCHWELCOME`]; they share the same packet
//! header and differ only in the per-component prediction loops.
//!
//! The bitstream is a 20-byte header (`Shir`/`Zwak` tag, format fourcc at
//! offset 16) followed by a bit-packed frame: one flag bit per row that
//! selects either raw 8-bit samples or VLC-coded DPCM residuals.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{get_vlc2, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SHEERVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use std::collections::VecDeque;

const SHEER_VLC_BITS: i32 = 12;

/// `SheerTable` from sheervideodata.h.
struct SheerTable {
    lens: [u8; 2 * 15],
    nb_16s: u16,
}

/// VLC tables for the `YbYr` format (`ybyr[2]` in sheervideodata.h).
const YBYR: [SheerTable; 2] = [
    SheerTable {
        lens: [
            0, 0, 2, 2, 3, 3, 5, 5, 8, 8, 10, 10, 13, 15, 19, 18, 15, 12, 10, 10, 8, 7, 6, 5, 3,
            2, 3, 0, 0, 0,
        ],
        nb_16s: 54,
    },
    SheerTable {
        lens: [
            1, 1, 0, 1, 0, 1, 0, 1, 1, 2, 2, 3, 2, 5, 5, 5, 4, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0, 1,
            0, 0,
        ],
        nb_16s: 208,
    },
];

/// `build_vlc`.
fn build_vlc(table: &SheerTable) -> Result<VlcTable, i32> {
    let mut lens = [0u8; 1024];
    let mut count = 0usize;
    let mut cur = 0usize;
    let mut step = 1i32;
    let mut len = 1i32;
    while len > 0 {
        let mut new_count = count;
        if len == 16 {
            new_count += usize::from(table.nb_16s);
            step = -1;
        } else {
            new_count += usize::from(table.lens[cur]);
            cur += 1;
        }
        while count < new_count {
            lens[count] = len as u8;
            count += 1;
        }
        len += step;
    }
    let lens8: Vec<i8> = lens[..count].iter().map(|&l| l as i8).collect();
    VlcTable::init_from_lengths(SHEER_VLC_BITS, &lens8, None, 0)
}

fn align32(x: usize) -> usize {
    (x + 31) & !31
}

/// BitJazz SheerVideo decoder.
pub struct SheerVideoDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    format: u32,
    vlc: Option<[VlcTable; 2]>,
}

impl Default for SheerVideoDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            format: 0,
            vlc: None,
        }
    }
}

impl SheerVideoDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `decode_ybyr`: 8-bit YUV 4:2:2 with per-row raw/DPCM selection.
    fn decode_ybyr(&self, gb: &mut GetBitContext, planes: &mut [Vec<u8>; 3], strides: [usize; 3]) {
        let vlc = self.vlc.as_ref().expect("vlc built");
        let width = self.width as usize;
        let height = self.height as usize;
        let (sy, su, sv) = (strides[0], strides[1], strides[2]);

        // First row.
        let (mut y_off, mut u_off, mut v_off) = (0usize, 0usize, 0usize);
        if gb.get_bits1() != 0 {
            let mut x = 0;
            while x < width {
                planes[0][y_off + x] = gb.get_bits(8) as u8;
                planes[1][u_off + x / 2] = (gb.get_bits(8) as u8).wrapping_add(128);
                planes[0][y_off + x + 1] = gb.get_bits(8) as u8;
                planes[2][v_off + x / 2] = (gb.get_bits(8) as u8).wrapping_add(128);
                x += 2;
            }
        } else {
            let mut pred = [-128i32, 128, 128, 0];
            let mut x = 0;
            while x < width {
                let y1 = get_vlc2(&vlc[0], gb, 2);
                let u = get_vlc2(&vlc[1], gb, 2);
                let y2 = get_vlc2(&vlc[0], gb, 2);
                let v = get_vlc2(&vlc[1], gb, 2);

                pred[0] = (y1 + pred[0]) & 0xff;
                planes[0][y_off + x] = pred[0] as u8;
                pred[1] = (u + pred[1]) & 0xff;
                planes[1][u_off + x / 2] = pred[1] as u8;
                pred[0] = (y2 + pred[0]) & 0xff;
                planes[0][y_off + x + 1] = pred[0] as u8;
                pred[2] = (v + pred[2]) & 0xff;
                planes[2][v_off + x / 2] = pred[2] as u8;
                x += 2;
            }
        }

        y_off += sy;
        u_off += su;
        v_off += sv;

        for _y in 1..height {
            if gb.get_bits1() != 0 {
                let mut x = 0;
                while x < width {
                    planes[0][y_off + x] = gb.get_bits(8) as u8;
                    planes[1][u_off + x / 2] = (gb.get_bits(8) as u8).wrapping_add(128);
                    planes[0][y_off + x + 1] = gb.get_bits(8) as u8;
                    planes[2][v_off + x / 2] = (gb.get_bits(8) as u8).wrapping_add(128);
                    x += 2;
                }
            } else {
                let mut pred_tl = [0i32; 4];
                let mut pred_l = [0i32; 4];
                let mut pred_t = [0i32; 4];

                pred_tl[0] = i32::from(planes[0][y_off - sy]);
                pred_l[0] = pred_tl[0];
                pred_tl[1] = i32::from(planes[1][u_off - su]);
                pred_l[1] = pred_tl[1];
                pred_tl[2] = i32::from(planes[2][v_off - sv]);
                pred_l[2] = pred_tl[2];

                let mut x = 0;
                while x < width {
                    pred_t[0] = i32::from(planes[0][y_off - sy + x]);
                    pred_t[3] = i32::from(planes[0][y_off - sy + x + 1]);
                    pred_t[1] = i32::from(planes[1][u_off - su + x / 2]);
                    pred_t[2] = i32::from(planes[2][v_off - sv + x / 2]);

                    let y1 = get_vlc2(&vlc[0], gb, 2);
                    let u = get_vlc2(&vlc[1], gb, 2);
                    let y2 = get_vlc2(&vlc[0], gb, 2);
                    let v = get_vlc2(&vlc[1], gb, 2);

                    pred_l[0] = (y1 + ((3 * (pred_t[0] + pred_l[0]) - 2 * pred_tl[0]) >> 2)) & 0xff;
                    planes[0][y_off + x] = pred_l[0] as u8;
                    pred_l[1] = (u + (((pred_l[1] - pred_tl[1]) >> 1) + pred_t[1])) & 0xff;
                    planes[1][u_off + x / 2] = pred_l[1] as u8;
                    pred_l[0] = (y2 + ((3 * (pred_t[3] + pred_l[0]) - 2 * pred_t[0]) >> 2)) & 0xff;
                    planes[0][y_off + x + 1] = pred_l[0] as u8;
                    pred_l[2] = (v + (((pred_l[2] - pred_tl[2]) >> 1) + pred_t[2])) & 0xff;
                    planes[2][v_off + x / 2] = pred_l[2] as u8;

                    pred_tl[0] = pred_t[3];
                    pred_tl[1] = pred_t[1];
                    pred_tl[2] = pred_t[2];
                    x += 2;
                }
            }

            y_off += sy;
            u_off += su;
            v_off += sv;
        }
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() <= 20 {
            return Err(AVERROR_INVALIDDATA);
        }
        let tag = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        if tag != u32::from_le_bytes(*b"Shir") && tag != u32::from_le_bytes(*b"Zwak") {
            return Err(AVERROR_INVALIDDATA);
        }
        let format = u32::from_le_bytes([data[16], data[17], data[18], data[19]]);
        if format != u32::from_le_bytes(*b"YbYr") {
            return Err(AVERROR_PATCHWELCOME);
        }
        if self.format != format || self.vlc.is_none() {
            let v0 = build_vlc(&YBYR[0])?;
            let v1 = build_vlc(&YBYR[1])?;
            self.vlc = Some([v0, v1]);
            self.format = format;
        }
        let width = self.width as usize;
        let height = self.height as usize;
        if width == 0 || height == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() < 20 + width * height / 16 {
            return Err(AVERROR_INVALIDDATA);
        }

        let sy = align32(width);
        let cw = (width + 1) / 2;
        let su = align32(cw);
        let sv = su;
        let mut planes = [vec![0u8; sy * height], vec![0u8; su * height], vec![0u8; sv * height]];

        let mut gb = GetBitContext::init_get_bits(&data[20..]);
        self.decode_ybyr(&mut gb, &mut planes, [sy, su, sv]);

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV422P;
        frame.width = self.width;
        frame.height = self.height;
        for (p, (plane, (stride, w))) in planes
            .iter()
            .zip([(sy, width), (su, cw), (sv, cw)])
            .enumerate()
        {
            let mut packed = Vec::with_capacity(w * height);
            for row in 0..height {
                packed.extend_from_slice(&plane[row * stride..row * stride + w]);
            }
            frame.linesize[p] = w as i32;
            frame.buf[p] = Some(AVBuffer::from_bytes(&packed));
        }
        Ok(frame)
    }
}

impl Decoder for SheerVideoDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        let Some(pkt) = packet else {
            self.flushed = true;
            return Ok(());
        };
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        let frame = self.decode_packet(pkt.data())?;
        self.queue.push_back(frame);
        Ok(())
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
        AV_CODEC_ID_SHEERVIDEO
    }

    fn name(&self) -> &'static str {
        "sheervideo"
    }
}
