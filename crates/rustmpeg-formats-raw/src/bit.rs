//! G.729 BIT file format demuxer and muxer - port of `libavformat/bit.c`
//! (`ff_bit_demuxer` + `ff_bit_muxer`, FFmpeg release/9.1).
//!
//! File layout: a sequence of frames, each
//!
//! ```text
//! u16le sync word (0x6b21)
//! u16le frame size in bits (multiple of 8; at most 10 bytes)
//! u16le words: 0x81 = bit 1, anything else = bit 0 (one word per bit)
//! ```
//!
//! The demuxer packs the words MSB-first into `size/8`-byte packets with
//! duration 1 (time base 1/100). The muxer only accepts 10-byte G.729
//! packets, requires one channel, and writes the inverse representation.
//!
//! The muxer has no header/trailer: its output is the concatenation of the
//! frame encodings, which lets the oracle test require byte-identical output
//! against `ffmpeg -f bit -i ... -c copy -f bit`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

/// `MAX_FRAME_SIZE` (bytes).
const MAX_FRAME_SIZE: u32 = 10;

/// `SYNC_WORD`.
const SYNC_WORD: u32 = 0x6b21;

/// `BIT_0` / `BIT_1` word values.
const BIT_0: u16 = 0x7f;
const BIT_1: u16 = 0x81;

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;
/// `AVPROBE_SCORE_EXTENSION`.
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `bit_probe`: walks the frame chain, counting non-empty frames.
///
/// * more than 10 valid frames -> `AVPROBE_SCORE_MAX`
/// * more than 2 -> `AVPROBE_SCORE_EXTENSION - 1`
/// * otherwise 0
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl16 = |off: usize| u32::from(b(off)) | (u32::from(b(off + 1)) << 8);
    let mut i: usize = 0;
    let mut valid = 0i32;
    while 2 * i + 3 < data.len() {
        if rl16(2 * i) != SYNC_WORD {
            return 0;
        }
        i += 1;
        let j = rl16(2 * i);
        i += 1;
        if j != 0 && j != 0x10 && j != 0x40 && j != 0x50 && j != 0x76 {
            return 0;
        }
        if j != 0 {
            valid += 1;
        }
        i += j as usize;
    }
    if valid > 10 {
        AVPROBE_SCORE_MAX
    } else if valid > 2 {
        AVPROBE_SCORE_EXTENSION - 1
    } else {
        0
    }
}

/// G.729 BIT demuxer.
#[derive(Debug, Default)]
pub struct BitDemuxer {
    /// `AVIOContext.eof_reached` analogue: set when a read hit EOF, cleared
    /// by `avio_feof()` (which immediately re-detects EOF on a dead source).
    eof_reached: bool,
}

impl BitDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `avio_r8` with the AVIO EOF latch.
    fn read_u8(&mut self, io: &mut dyn AvioRead) -> u32 {
        let mut b = [0u8; 1];
        match io.avio_read(&mut b) {
            Ok(1) => u32::from(b[0]),
            _ => {
                self.eof_reached = true;
                0
            }
        }
    }

    /// `avio_rl16`.
    fn read_rl16(&mut self, io: &mut dyn AvioRead) -> u32 {
        let lo = self.read_u8(io);
        let hi = self.read_u8(io);
        lo | (hi << 8)
    }

    /// `avio_feof`: true when the stream is exhausted. The C version clears
    /// the flag and refills; on an exhausted source the flag is set again.
    fn avio_feof(&mut self) -> bool {
        self.eof_reached
    }

    /// `ffio_read_size`: exactly `len` bytes.
    ///
    /// `avio_read(0)` reports `AVERROR_EOF` when EOF was already latched,
    /// which `ffio_read_size` turns into `AVERROR_INVALIDDATA`.
    fn ffio_read_size(&mut self, io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
        if buf.is_empty() {
            return if self.eof_reached {
                Err(AVERROR_INVALIDDATA)
            } else {
                Ok(())
            };
        }
        let mut filled = 0usize;
        while filled < buf.len() {
            match io.avio_read(&mut buf[filled..]) {
                Ok(0) => {
                    self.eof_reached = true;
                    return Err(AVERROR_INVALIDDATA);
                }
                Ok(n) => filled += n,
                Err(e) => {
                    self.eof_reached = true;
                    return Err(if e == AVERROR_EOF {
                        AVERROR_INVALIDDATA
                    } else {
                        e
                    });
                }
            }
        }
        Ok(())
    }
}

impl InputFormat for BitDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "bit"
    }

    fn long_name(&self) -> &'static str {
        "G.729 BIT file format"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let _ = io;
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_G729;
        st.codecpar.sample_rate = 8000;
        st.codecpar.block_align = 16;
        st.codecpar.ch_layout.nb_channels = 1;
        st.time_base = set_pts_info(1, 100);

        ctx.format_name = "bit".to_string();
        ctx.format_long_name = "G.729 BIT file format".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.avio_feof() {
            return Err(AVERROR_EOF);
        }

        let pos = io.avio_tell();

        let _sync = self.read_rl16(io);
        let packet_size = self.read_rl16(io) / 8;
        if packet_size > MAX_FRAME_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }

        // uint16_t buf[8 * MAX_FRAME_SIZE + 2] filled from the file.
        let mut words = vec![0u8; (8 * packet_size) as usize * 2];
        self.ffio_read_size(io, &mut words)?;

        let mut payload = vec![0u8; packet_size as usize];
        let mut bit_index = 0usize;
        for byte in &mut payload {
            for i in 0..8 {
                let off = bit_index * 2;
                let word = u16::from_le_bytes([words[off], words[off + 1]]);
                if word == BIT_1 {
                    *byte |= 1 << (7 - i);
                }
                bit_index += 1;
            }
        }

        let mut pkt = AVPacket::new(&payload);
        pkt.duration = 1;
        pkt.pos = pos;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}

/// G.729 BIT muxer.
#[derive(Debug, Default)]
pub struct BitMuxer;

impl BitMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    let n = io.avio_write(data)?;
    if n == data.len() {
        Ok(())
    } else {
        Err(-5) // AVERROR(EIO): short write
    }
}

/// `avio_wl16`.
fn wl16(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    write_all(io, &(v as u16).to_le_bytes())
}

impl OutputFormat for BitMuxer {
    fn name(&self) -> &'static str {
        "bit"
    }

    fn long_name(&self) -> &'static str {
        "G.729 BIT file format"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let _ = io;
        let Some(st) = ctx.streams.first_mut() else {
            // Upstream init() dereferences streams[0].
            return Err(-22);
        };
        if st.codecpar.ch_layout.nb_channels != 1 {
            return Err(-22); // AVERROR(EINVAL)
        }
        st.codecpar.bits_per_coded_sample = 16;
        st.codecpar.block_align =
            (st.codecpar.bits_per_coded_sample * st.codecpar.ch_layout.nb_channels) >> 3;
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if pkt.size() != 10 {
            return Err(-22); // AVERROR(EINVAL)
        }
        wl16(io, SYNC_WORD)?;
        wl16(io, 8 * pkt.size() as u32)?;
        for i in 0..8 * pkt.size() {
            let bit = (pkt.data()[i / 8] >> (7 - (i % 8))) & 1;
            wl16(io, if bit != 0 { BIT_1 as u32 } else { BIT_0 as u32 })?;
        }
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        io.avio_flush()
    }
}
