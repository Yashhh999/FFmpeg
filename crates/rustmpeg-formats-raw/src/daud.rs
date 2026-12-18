//! D-Cinema audio demuxer and muxer - port of `libavformat/dauddec.c`
//! (`ff_daud_demuxer`) and `libavformat/daudenc.c` (`ff_daud_muxer`), FFmpeg
//! release/9.1.
//!
//! There is no file header. The stream is fixed by the demuxer:
//! `PCM_S24DAUD`, codec tag `daud`, 5.1(side) (`AV_CHANNEL_LAYOUT_5POINT1`,
//! mask 0x60F), 96000 Hz, 24 bits per coded sample, `block_align` 18 and
//! `bit_rate = 3 * 6 * 96000 * 8`. Each packet is framed as:
//!
//! ```text
//! u16 be  payload size
//! u16 be  0x8010 (unknown)
//! [size]  payload bytes
//! ```
//!
//! The demuxer has no `read_probe` (FFmpeg detects the format by extension),
//! so [`DaudDemuxer::probe`] scores 0.
//!
//! The muxer's `daud_init` rejects anything but 6 channels at 96000 Hz and
//! installs the `pcm_rechunk` bitstream filter (`n=2000:pad=0`) on the stream;
//! the filter lives outside the muxer, so this module only frames packets
//! exactly like `daud_write_packet` (the test feeds it 2000-sample chunks,
//! 36000 bytes for this codec, as the filter produces).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, av_reduce, mktag, pkt_flag};

use crate::muxio::wb16;
use crate::pcm::av_get_packet;

/// `AV_CH_LAYOUT_5POINT1` (FL|FR|FC|LFE|SL|SR): the layout dauddec.c assigns.
pub const CH_LAYOUT_5POINT1: u64 = 0x60F;

/// `MKTAG('d','a','u','d')`: the codec tag dauddec.c assigns.
pub const DAUD_CODEC_TAG: u32 = mktag(b'd', b'a', b'u', b'd') as u32;

/// `avpriv_set_pts_info(st, 64, 1, sample_rate)`: reduced time base, kept at
/// the stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `avio_r8` with the AVIOContext `eof_reached` latch: a read that hits EOF
/// (short read) keeps `eof` set for every later `avio_feof` call.
fn avio_r8(io: &mut dyn AvioRead, eof: &mut bool) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        Ok(_) => {
            *eof = true;
            0
        }
        Err(_) => {
            *eof = true;
            0
        }
    }
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead, eof: &mut bool) -> u32 {
    let hi = avio_r8(io, eof);
    let lo = avio_r8(io, eof);
    (hi << 8) | lo
}

/// D-Cinema audio demuxer (`ff_daud_demuxer`).
#[derive(Debug, Default)]
pub struct DaudDemuxer {
    /// `AVIOContext.eof_reached` latch.
    eof: bool,
}

impl DaudDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for DaudDemuxer {
    /// Upstream has no `read_probe` for daud.
    fn probe(&self, _data: &[u8]) -> i32 {
        0
    }

    fn name(&self) -> &'static str {
        "daud"
    }

    fn long_name(&self) -> &'static str {
        "D-Cinema audio"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_PCM_S24DAUD;
        st.codecpar.codec_tag = DAUD_CODEC_TAG;
        st.codecpar.ch_layout.nb_channels = 6;
        st.codecpar.ch_layout.mask = CH_LAYOUT_5POINT1;
        st.codecpar.sample_rate = 96000;
        st.codecpar.bit_rate = 3 * 6 * 96000 * 8;
        st.codecpar.block_align = 3 * 6;
        st.codecpar.bits_per_coded_sample = 24;

        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        ctx.format_name = "daud".to_string();
        ctx.format_long_name = "D-Cinema audio".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.eof {
            return Err(AVERROR_EOF);
        }
        let size = avio_rb16(io, &mut self.eof);
        avio_rb16(io, &mut self.eof); // unknown
        let mut pkt = match av_get_packet(io, size as i32) {
            Ok(pkt) => pkt,
            Err(e) => {
                // The failed read reached EOF and latches avio_feof.
                self.eof = true;
                return Err(e);
            }
        };
        if pkt.flags & pkt_flag::CORRUPT != 0 {
            // A short read hit EOF: avio_feof is latched from now on.
            self.eof = true;
        }
        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}

/// D-Cinema audio muxer (`ff_daud_muxer`).
#[derive(Debug, Default)]
pub struct DaudMuxer;

impl DaudMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for DaudMuxer {
    fn name(&self) -> &'static str {
        "daud"
    }

    fn long_name(&self) -> &'static str {
        "D-Cinema audio"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // daud_init(): exactly 6 channels at 96000 Hz.
        let Some(st) = ctx.streams.first() else {
            return Err(-22); // AVERROR(EINVAL)
        };
        if st.codecpar.ch_layout.nb_channels != 6 || st.codecpar.sample_rate != 96000 {
            return Err(-22); // AVERROR(EINVAL)
        }
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // avio_wb16 truncates the packet size to 16 bits like the C code.
        wb16(io, pkt.size() as u32)?;
        wb16(io, 0x8010)?; // unknown
        let n = io.avio_write(pkt.data())?;
        if n == pkt.data().len() {
            Ok(())
        } else {
            Err(-5) // AVERROR(EIO): short write
        }
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}
