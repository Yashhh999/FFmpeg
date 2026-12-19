//! MxPEG clip demuxer - port of `libavformat/mxg.c` (`ff_mxg_demuxer`),
//! FFmpeg release/9.1.
//!
//! The format is a bare MxPEG (Mobotix JPEG) byte stream: JPEG marker
//! segments with SOI/EOI framing and no container header. The demuxer scans
//! for 0xff markers, emits one video packet per SOI..EOI span, parses the
//! `MXF` comment segment for the video timestamp and turns APP13 segments
//! into A-law audio packets. Stream parameters are fixed:
//!
//! * video: MXPEG, time base 1/1000000
//! * audio: PCM A-law, mono, 8 kHz, 8 bits, block align 1, 1/1000000
//!
//! There is no probe function upstream, so the format is selected by
//! extension or `-f mxg`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational};

/// `DEFAULT_PACKET_SIZE` (mxg.c).
const DEFAULT_PACKET_SIZE: usize = 1024;
/// `OVERREAD_SIZE` (mxg.c).
const OVERREAD_SIZE: usize = 3;

/// JPEG markers used by mxg.c.
const SOI: u8 = 0xD8;
const EOI: u8 = 0xD9;
const SOF0: u8 = 0xC0;
const SOF15: u8 = 0xCF;
const SOS: u8 = 0xDA;
const COM: u8 = 0xFE;
const APP13: u8 = 0xED;

/// `AV_CH_LAYOUT_MONO` (libavutil/channel_layout.h).
const AV_CH_LAYOUT_MONO: u64 = 0x4;

/// `AV_RB16` at `buf[off..]` (0 past the end).
fn rb16(buf: &[u8], off: usize) -> u16 {
    let b = |i: usize| u16::from(buf.get(i).copied().unwrap_or(0));
    (b(off) << 8) | b(off + 1)
}

/// `AV_RL64` at `buf[off..]` (0 past the end).
fn rl64(buf: &[u8], off: usize) -> i64 {
    let mut v = 0u64;
    for i in 0..8 {
        v |= u64::from(buf.get(off + i).copied().unwrap_or(0)) << (8 * i);
    }
    v as i64
}

/// MxPEG demuxer (`ff_mxg_demuxer`).
#[derive(Debug)]
pub struct MxgDemuxer {
    /// Internal read buffer (the `MXGContext.buffer` allocation).
    buffer: Vec<u8>,
    /// `MXGContext.buffer_ptr`: read position inside `buffer`.
    buffer_ptr: usize,
    /// `MXGContext.soi_ptr`: start of the current frame, if a SOI was seen.
    soi_ptr: Option<usize>,
    /// `MXGContext.dts`: timestamp from the last `MXF` comment.
    dts: i64,
    /// `MXGContext.cache_size`: valid bytes at `buffer_ptr`.
    cache_size: usize,
    /// `AVIOContext.eof_reached`: latched when a read returns 0 bytes.
    eof_reached: bool,
}

impl Default for MxgDemuxer {
    fn default() -> Self {
        Self {
            buffer: Vec::new(),
            buffer_ptr: 0,
            soi_ptr: None,
            dts: AV_NOPTS_VALUE,
            cache_size: 0,
            eof_reached: false,
        }
    }
}

impl MxgDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `mxg_find_startmarker`: first 0xff byte in `[p, end)`, else `end`.
    fn find_startmarker(&self, mut p: usize, end: usize) -> usize {
        // for (; p < end - 3; p += 4)
        while (p as i64) < end as i64 - 3 {
            let x = u32::from_le_bytes([
                self.buffer[p],
                self.buffer[p + 1],
                self.buffer[p + 2],
                self.buffer[p + 3],
            ]);
            if x & !x.wrapping_add(0x0101_0101) & 0x8080_8080 != 0 {
                if self.buffer[p] == 0xff {
                    return p;
                } else if self.buffer[p + 1] == 0xff {
                    return p + 1;
                } else if self.buffer[p + 2] == 0xff {
                    return p + 2;
                } else if self.buffer[p + 3] == 0xff {
                    return p + 3;
                }
            }
            p += 4;
        }
        while p < end {
            if self.buffer[p] == 0xff {
                return p;
            }
            p += 1;
        }
        end
    }

    /// `mxg_update_cache`: grow the buffer and read `cache_size - cache_size`
    /// bytes at `buffer_ptr + cache_size`. Returns the bytes read.
    fn update_cache(&mut self, io: &mut dyn AvioRead, cache_size: usize) -> Result<i32, i32> {
        let current_pos = self.buffer_ptr;
        // if (current_pos > current_pos + cache_size) return AVERROR(ENOMEM);
        if current_pos > current_pos.wrapping_add(cache_size) {
            return Err(-12);
        }
        let needed = current_pos + cache_size;
        if self.buffer.len() < needed {
            self.buffer.resize(needed, 0);
        }
        let want = cache_size - self.cache_size;
        let start = current_pos + self.cache_size;
        let ret = io.avio_read(&mut self.buffer[start..start + want])?;
        if ret == 0 {
            // AVIOContext.eof_reached is latched by a zero-byte read.
            self.eof_reached = true;
        }
        self.cache_size += ret;
        Ok(ret as i32)
    }
}

impl InputFormat for MxgDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        // mxg.c has no read_probe: the format is selected by extension.
        0
    }

    fn name(&self) -> &'static str {
        "mxg"
    }

    fn long_name(&self) -> &'static str {
        "MxPEG clip"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_MXPEG;
            st.time_base = AVRational::new(1, 1_000_000);
        }
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_PCM_ALAW;
            st.codecpar.ch_layout = ChannelLayout {
                mask: AV_CH_LAYOUT_MONO,
                nb_channels: 1,
            };
            st.codecpar.sample_rate = 8000;
            st.codecpar.bits_per_coded_sample = 8;
            st.codecpar.block_align = 1;
            st.time_base = AVRational::new(1, 1_000_000);
        }

        self.buffer = Vec::new();
        self.buffer_ptr = 0;
        self.soi_ptr = None;
        self.dts = AV_NOPTS_VALUE;
        self.cache_size = 0;
        self.eof_reached = false;

        ctx.format_name = "mxg".to_string();
        ctx.format_long_name = "MxPEG clip".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        loop {
            if self.eof_reached {
                return Err(AVERROR_EOF);
            }
            if self.cache_size <= OVERREAD_SIZE {
                self.update_cache(io, DEFAULT_PACKET_SIZE + OVERREAD_SIZE)?;
            }
            let end = self.buffer_ptr + self.cache_size;

            let search_end;
            let mut startmarker_ptr;
            if self.cache_size > OVERREAD_SIZE {
                search_end = end - OVERREAD_SIZE;
                startmarker_ptr = self.find_startmarker(self.buffer_ptr, search_end);
            } else {
                search_end = end;
                startmarker_ptr = self.find_startmarker(self.buffer_ptr, search_end);
                // if (startmarker_ptr >= search_end - 1 ||
                //     *(startmarker_ptr + 1) != EOI) break;
                if startmarker_ptr as i64 >= search_end as i64 - 1
                    || self.buffer.get(startmarker_ptr + 1) != Some(&EOI)
                {
                    break;
                }
            }

            if startmarker_ptr != search_end {
                // start marker found
                let marker = self.buffer[startmarker_ptr + 1];
                self.buffer_ptr = startmarker_ptr + 2;
                self.cache_size = end - self.buffer_ptr;

                if marker == SOI {
                    self.soi_ptr = Some(startmarker_ptr);
                } else if marker == EOI {
                    let Some(soi) = self.soi_ptr else {
                        // "Found EOI before SOI, skipping"
                        continue;
                    };
                    let size = self.buffer_ptr - soi;
                    let data = self.buffer[soi..soi + size].to_vec();
                    let mut pkt = AVPacket::new(&data);
                    pkt.pts = self.dts;
                    pkt.dts = self.dts;
                    pkt.stream_index = 0;

                    if soi > self.cache_size {
                        if self.cache_size > 0 {
                            self.buffer
                                .copy_within(self.buffer_ptr..self.buffer_ptr + self.cache_size, 0);
                        }
                        self.buffer_ptr = 0;
                    }
                    self.soi_ptr = None;

                    pkt.time_base = ctx.streams[0].time_base;
                    return Ok(pkt);
                } else if (SOF0..=SOF15).contains(&marker) || (SOS..=COM).contains(&marker) {
                    // marker segments with a 16-bit length
                    let size = rb16(&self.buffer, self.buffer_ptr);
                    if size < 2 {
                        return Err(-22); // AVERROR(EINVAL)
                    }
                    if self.cache_size < usize::from(size) {
                        self.update_cache(io, usize::from(size))?;
                        if self.cache_size < usize::from(size) {
                            return Err(AVERROR_EOF);
                        }
                        startmarker_ptr = self.buffer_ptr - 2;
                        self.cache_size = 0;
                    } else {
                        self.cache_size -= usize::from(size);
                    }
                    self.buffer_ptr += usize::from(size);

                    if marker == APP13 && size >= 16 {
                        // audio data
                        let audio = self.buffer
                            [startmarker_ptr + 16..startmarker_ptr + 2 + usize::from(size)]
                            .to_vec();
                        let mut pkt = AVPacket::new(&audio);
                        pkt.pts = rl64(&self.buffer, startmarker_ptr + 8);
                        pkt.dts = pkt.pts;
                        pkt.stream_index = 1;

                        if startmarker_ptr > self.cache_size {
                            if self.cache_size > 0 {
                                self.buffer.copy_within(
                                    self.buffer_ptr..self.buffer_ptr + self.cache_size,
                                    0,
                                );
                            }
                            self.buffer_ptr = 0;
                        }

                        pkt.time_base = ctx.streams[1].time_base;
                        return Ok(pkt);
                    } else if marker == COM
                        && size >= 18
                        && self.buffer.get(startmarker_ptr + 4..startmarker_ptr + 7)
                            == Some(b"MXF".as_slice())
                    {
                        self.dts = rl64(&self.buffer, startmarker_ptr + 12);
                    }
                }
            } else {
                // start marker not found
                self.buffer_ptr = search_end;
                self.cache_size = OVERREAD_SIZE;
            }
        }
        Err(AVERROR_EOF)
    }
}
