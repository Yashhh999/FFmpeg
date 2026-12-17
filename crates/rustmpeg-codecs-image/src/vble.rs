//! VBLE lossless decoder — literal port of `libavcodec/vble.c`.
//!
//! The packet is a little-endian bitstream: a 32-bit version word followed by
//! a reverse-unary coded length per sample, then the raw values. Planes are
//! restored with the Huffyuv-style median predictor (YUV420P, 8-bit).

use rustmpeg_bitstream::GetBitContext;

const VBLE_LUT: [u8; 256] = [
        8,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,4,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,
        5,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,4,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,
        6,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,4,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,
        5,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,4,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,
        7,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,4,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,
        5,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,4,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,
        6,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,4,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,
        5,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,4,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,
    ];

/// `mid_pred` = `median3_c` (libavcodec/mathops.h).
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let (max2, min2) = if a >= b { (a, b) } else { (b, a) };
    let m = if c >= max2 { max2 } else { c };
    if m >= min2 { m } else { min2 }
}

/// `add_median_pred_c` (libavcodec/lossless_videodsp.c).
fn add_median_pred(
    dst: &mut [u8],
    src1: &[u8],
    diff: &[u8],
    w: usize,
    left: &mut u8,
    left_top: &mut u8,
) {
    let mut l = *left;
    let mut lt = *left_top;
    for i in 0..w {
        let m = mid_pred(
            l as i32,
            src1[i] as i32,
            ((l as i32) + src1[i] as i32 - lt as i32) & 0xFF,
        );
        l = (m + diff[i] as i32) as u8;
        lt = src1[i];
        dst[i] = l;
    }
    *left = l;
    *left_top = lt;
}

/// VBLE decoder.
#[derive(Debug)]
pub struct VbleDecoder {
    queue: std::collections::VecDeque<rustmpeg_util::AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    size: usize,
    val: Vec<u8>,
}

impl Default for VbleDecoder {
    fn default() -> Self {
        Self {
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            size: 0,
            val: Vec::new(),
        }
    }
}

impl VbleDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `vble_unpack`: read all lengths first, then check the remaining bits.
    fn unpack(&mut self, gb: &mut GetBitContext<'_>) -> Result<(), i32> {
        let mut allbits: i64 = 0;
        for i in 0..self.size {
            let mut v = gb.show_bits_le(8);
            if v != 0 {
                v = u32::from(VBLE_LUT[v as usize]);
                gb.skip_bits((v + 1) as i32);
                self.val[i] = v as u8;
            } else {
                gb.skip_bits(8);
                if gb.get_bits_le(1) == 0 {
                    return Err(rustmpeg_util::AVERROR_INVALIDDATA);
                }
                self.val[i] = 8;
            }
            allbits += i64::from(self.val[i]);
        }
        if i64::from(gb.bits_left()) < allbits {
            return Err(rustmpeg_util::AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    /// `vble_restore_plane`.
    fn restore_plane(
        dst: &mut [u8],
        stride: usize,
        gb: &mut GetBitContext<'_>,
        val: &mut [u8],
        offset: usize,
        width: usize,
        height: usize,
    ) {
        for i in 0..height {
            let val_row = &mut val[offset + i * width..offset + (i + 1) * width];
            for v in val_row.iter_mut() {
                // get_bits can't take a length of 0
                if *v != 0 {
                    let x = (1i32 << *v) + gb.get_bits_le(i32::from(*v)) as i32 - 1;
                    *v = (((x >> 1) ^ -(x & 1)) & 0xFF) as u8;
                }
            }
            let row_start = i * stride;
            if i > 0 {
                let (above, rest) = dst.split_at_mut(row_start);
                let src1 = &above[row_start - stride..row_start];
                let cur = &mut rest[..width];
                let mut left: u8 = 0;
                let mut left_top: u8 = src1[0];
                add_median_pred(cur, src1, val_row, width, &mut left, &mut left_top);
            } else {
                let cur = &mut dst[..width];
                cur[0] = val_row[0];
                for j in 1..width {
                    cur[j] = val_row[j].wrapping_add(cur[j - 1]);
                }
            }
        }
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<rustmpeg_util::AVFrame, i32> {
        use rustmpeg_util::{AVBuffer, AVFrame, AVERROR_INVALIDDATA};

        if data.len() < 4 || data.len() - 4 > i32::MAX as usize / 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        // version word (upstream only warns when != 1)
        let mut gb = GetBitContext::init_get_bits(&data[4..]);

        // Unpack
        self.unpack(&mut gb)?;

        let w = self.width as usize;
        let h = self.height as usize;
        let wuv = w / 2;
        let huv = h / 2;

        let mut y = vec![0u8; w * h];
        let mut u = vec![0u8; wuv * huv];
        let mut v = vec![0u8; wuv * huv];

        // Restore planes. Should be almost identical to Huffyuv's.
        let mut offset = 0usize;
        Self::restore_plane(&mut y, w, &mut gb, &mut self.val, offset, w, h);

        offset += w * h;
        Self::restore_plane(&mut u, wuv, &mut gb, &mut self.val, offset, wuv, huv);

        offset += wuv * huv;
        Self::restore_plane(&mut v, wuv, &mut gb, &mut self.val, offset, wuv, huv);

        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = w as i32;
        frame.linesize[1] = wuv as i32;
        frame.linesize[2] = wuv as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&y));
        frame.buf[1] = Some(AVBuffer::from_bytes(&u));
        frame.buf[2] = Some(AVBuffer::from_bytes(&v));
        Ok(frame)
    }
}

impl rustmpeg_codec_core::traits::Decoder for VbleDecoder {
    fn open(
        &mut self,
        par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
    ) -> Result<(), i32> {
        use rustmpeg_util::AVERROR_INVALIDDATA;
        let w = par.width;
        let h = par.height;
        if w <= 0
            || h <= 0
            || ((w as u64) + 128) * ((h as u64) + 128) >= (i32::MAX as u64) / 8
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = w as usize;
        let h = h as usize;
        let size = w
            .checked_mul(h)
            .and_then(|l| {
                let c = ((w + 1) / 2).checked_mul((h + 1) / 2)?;
                l.checked_add(2 * c)
            })
            .ok_or(AVERROR_INVALIDDATA)?;
        self.width = w as i32;
        self.height = h as i32;
        self.size = size;
        self.val = vec![0u8; size];
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&rustmpeg_util::AVPacket>) -> Result<(), i32> {
        use rustmpeg_util::AVERROR_INVALIDDATA;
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

    fn receive_frame(&mut self) -> Result<rustmpeg_util::AVFrame, i32> {
        use rustmpeg_codec_core::traits::AVERROR_EAGAIN;
        use rustmpeg_util::AVERROR_EOF;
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
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_VBLE
    }

    fn name(&self) -> &'static str {
        "vble"
    }
}
