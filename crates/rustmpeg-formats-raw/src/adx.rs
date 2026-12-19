//! CRI ADX demuxer and raw ADX muxer - ports of `libavformat/adxdec.c`
//! (`ff_adx_demuxer`) and the `adx` muxer from `libavformat/rawenc.c`
//! (`ff_adx_muxer`), FFmpeg release/9.1.
//!
//! ADX layout (big-endian fields):
//!
//! ```text
//! 0    u16  0x8000 magic
//! 2    u16  header payload size (header_size = value + 4)
//! 4    u8   format (3 = ADPCM ADX, 16 = AHX)
//! 5    u8   block size (18)
//! 6    u8   sample size (4)
//! 7    u8   channel count
//! 8    u32  sample rate
//! ..       remaining header bytes
//! h-6  "(c)CRI" copyright string (h = header_size)
//! h        ADPCM blocks: 18 bytes per channel block, 32 samples each
//! ```
//!
//! The whole header (including the magic) becomes `codecpar.extradata`.
//! ADPCM packets carry up to 128 blocks per channel; AHX packets use the
//! generic raw reader (`raw_packet_size`, default 1024).
//!
//! The muxer writes packets verbatim and, when the output is seekable,
//! patches the sample count at offset 12 in the trailer.
//!
//! Not modelled by the local traits: `AVStream.need_parsing` (the ADX parser
//! lives in libavcodec) and the `AVFMT_GENERIC_INDEX` index entries.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat, OutputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, pkt_flag};

use crate::muxio::{AvioWriteSeek, wb32};
use crate::pcm::av_get_packet;

/// `BLOCK_SIZE` (adxdec.c).
const BLOCK_SIZE: i32 = 18;
/// `BLOCK_SAMPLES` (adxdec.c).
const BLOCK_SAMPLES: i32 = 32;
/// `RAW_PACKET_SIZE` (rawdec.c): the `raw_packet_size` option default.
const RAW_PACKET_SIZE: i32 = 1024;
/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `ffio_read_size` (aviobuf.c): fill the buffer or fail.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e != AVERROR_EOF => return Err(e),
            Err(_) => break,
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `ff_get_extradata` (demux_utils.c): read exactly `size` bytes; on failure
/// the extradata is freed (here: an empty vector is never installed).
fn get_extradata(io: &mut dyn AvioRead, size: i32) -> Result<Vec<u8>, i32> {
    if size < 0 {
        return Err(-22); // AVERROR(EINVAL)
    }
    let mut extradata = vec![0u8; size as usize];
    ffio_read_size(io, &mut extradata)?;
    Ok(extradata)
}

/// `av_shrink_packet`: cut the payload down to `size` bytes, keeping the
/// packet metadata the demuxer already set.
fn shrink_packet(pkt: &mut AVPacket, size: usize) {
    if pkt.size() <= size {
        return;
    }
    let data = pkt.data()[..size].to_vec();
    let (pos, flags, stream_index) = (pkt.pos, pkt.flags, pkt.stream_index);
    *pkt = AVPacket::new(&data);
    pkt.pos = pos;
    pkt.flags = flags;
    pkt.stream_index = stream_index;
}

/// `avpriv_set_pts_info`: reduced time base, left untouched when invalid.
fn set_pts_info(st: &mut AVStream, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// `adx_probe`.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb16 = |off: usize| (u32::from(b(off)) << 8) | u32::from(b(off + 1));

    if rb16(0) != 0x8000 {
        return 0;
    }
    let offset = rb16(2) as i32;
    if offset < 8 || offset > data.len() as i32 - 4 {
        return 0;
    }
    let start = (offset - 2) as usize;
    if data.get(start..start + 6) != Some(b"(c)CRI".as_slice()) {
        return 0;
    }
    AVPROBE_SCORE_MAX * 3 / 4
}

/// ADX/AHX demuxer (`ff_adx_demuxer`).
#[derive(Debug)]
pub struct AdxDemuxer {
    /// The `raw_packet_size` AVOption (rawdec.c, default 1024).
    pub raw_packet_size: i32,
    /// `ADXDemuxerContext.header_size`.
    header_size: i32,
}

impl Default for AdxDemuxer {
    fn default() -> Self {
        Self {
            raw_packet_size: RAW_PACKET_SIZE,
            header_size: 0,
        }
    }
}

impl AdxDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `ff_raw_read_partial_packet` (rawdec.c): one partial read into a
    /// `raw_packet_size` packet; the packet is shrunk to the bytes read.
    fn raw_read_partial_packet(&self, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        let size = self.raw_packet_size;
        if size < 0 {
            // av_new_packet() rejects negative sizes with AVERROR(EINVAL).
            return Err(-22);
        }
        let pos = io.avio_tell();
        let mut data = vec![0u8; size as usize];
        // avio_read_partial: a single read from the buffer.
        let ret = io.avio_read(&mut data)?;
        if ret == 0 {
            // The file protocol reports AVERROR_EOF at end of file.
            return Err(AVERROR_EOF);
        }
        data.truncate(ret);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}

impl InputFormat for AdxDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "adx"
    }

    fn long_name(&self) -> &'static str {
        "CRI ADX"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        {
            let st = ctx.streams.last_mut().unwrap();

            if avio_rb16(io) != 0x8000 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.header_size = avio_rb16(io) as i32 + 4;
            io.avio_seek(-4, 1)?;

            let extradata = get_extradata(io, self.header_size)?;
            if extradata.len() < 12 {
                return Err(AVERROR_INVALIDDATA);
            }
            let channels = i32::from(extradata[7]);
            let sample_rate =
                i32::from_be_bytes([extradata[8], extradata[9], extradata[10], extradata[11]])
                    as u32 as i32;

            if channels <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if sample_rate <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }

            st.codecpar.ch_layout.nb_channels = channels;
            st.codecpar.sample_rate = sample_rate;
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            match extradata[4] {
                3 => {
                    st.codecpar.codec_id = AV_CODEC_ID_ADPCM_ADX;
                    st.codecpar.bit_rate =
                        i64::from(sample_rate) * i64::from(channels) * i64::from(BLOCK_SIZE) * 8
                            / i64::from(BLOCK_SAMPLES);
                    set_pts_info(st, BLOCK_SAMPLES as u32, sample_rate as u32);
                }
                16 => {
                    st.codecpar.codec_id = AV_CODEC_ID_AHX;
                    set_pts_info(st, 1, sample_rate as u32);
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }
            st.codecpar.extradata = extradata;
        }

        ctx.format_name = "adx".to_string();
        ctx.format_long_name = "CRI ADX".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let codec_id = ctx.streams[0].codecpar.codec_id;
        if codec_id == AV_CODEC_ID_AHX {
            let mut pkt = self.raw_read_partial_packet(io)?;
            pkt.time_base = ctx.streams[0].time_base;
            return Ok(pkt);
        }

        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }

        let channels = ctx.streams[0].codecpar.ch_layout.nb_channels;
        let size = BLOCK_SIZE * channels;
        if size <= 0 {
            // Upstream would divide by zero later; reject instead.
            return Err(AVERROR_INVALIDDATA);
        }

        let mut pkt = av_get_packet(io, size * 128)?;
        let ret = pkt.size() as i32;
        let size = if ret % size != 0 && ret >= size {
            let size = ret - ret % size;
            shrink_packet(&mut pkt, size as usize);
            pkt.flags &= !pkt_flag::CORRUPT;
            size
        } else if ret < size {
            return Err(AVERROR_INVALIDDATA);
        } else {
            ret
        };

        pkt.duration = i64::from(size / (BLOCK_SIZE * channels));
        pkt.pts = (pkt.pos - i64::from(self.header_size)) / i64::from(BLOCK_SIZE * channels);
        pkt.time_base = ctx.streams[0].time_base;
        Ok(pkt)
    }
}

/// ADX raw muxer (`ff_adx_muxer`, rawenc.c).
#[derive(Debug, Default)]
pub struct AdxMuxer;

impl AdxMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// `adx_write_trailer`: patch the sample count at offset 12 when the
    /// output is seekable.
    ///
    /// # Errors
    /// Propagates seek/write errors from the sink.
    pub fn write_trailer_seekable<S: AvioWriteSeek>(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut S,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22); // AVERROR(EINVAL)
        };
        let channels = st.codecpar.ch_layout.nb_channels;
        if channels <= 0 {
            // Upstream divides by zero; report the invalid stream instead.
            return Err(-22); // AVERROR(EINVAL)
        }
        let file_size = io.avio_tell();
        let sample_count = (file_size - 36) / i64::from(channels) / i64::from(BLOCK_SIZE)
            * i64::from(BLOCK_SAMPLES);
        // C assigns the signed result to uint64_t.
        let sample_count = sample_count as u64;
        if sample_count <= u64::from(u32::MAX) {
            io.avio_seek(12, 0)?;
            wb32(io, sample_count as u32)?;
            io.avio_seek(file_size, 0)?;
        }
        Ok(())
    }
}

impl OutputFormat for AdxMuxer {
    fn name(&self) -> &'static str {
        "adx"
    }

    fn long_name(&self) -> &'static str {
        "CRI ADX"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        ctx.format_name = "adx".to_string();
        ctx.format_long_name = "CRI ADX".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // ff_raw_write_packet
        io.avio_write(pkt.data())?;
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
