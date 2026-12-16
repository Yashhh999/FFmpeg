//! TTA (True Audio) container — port of `libavformat/tta.c` and
//! `libavformat/ttaenc.c`:
//! 22-byte header (magic, format, channels, bps, sample rate, sample
//! count, header CRC32), then a seek table of per-frame byte sizes
//! followed by its CRC32, then the frame payloads. Packets are whole
//! frames; time_base is 1/sample_rate. APEv2 trailing tags are not
//! parsed (documented deviation; upstream also parses them only when
//! the input is seekable), and the muxer writes no APEv2 tag.

#![forbid(unsafe_code)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_util::{pkt_flag, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

fn rl16(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}
fn rl32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

/// Probe mirroring `tta_probe` (score = AVPROBE_SCORE_EXTENSION + 30).
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() >= 14
        && &data[0..4] == b"TTA1"
        && (rl16(data, 4) == 1 || rl16(data, 4) == 2)
        && rl16(data, 6) > 0
        && rl16(data, 8) > 0
        && rl32(data, 10) > 0
    {
        80
    } else {
        0
    }
}

#[derive(Debug, Default)]
pub struct TtaDemuxer {
    data: Vec<u8>,
    pos: usize,
    frame_sizes: Vec<u32>,
    current_frame: usize,
    frame_size: i64,
    last_frame_size: i64,
    total_frames: usize,
    started: bool,
}

impl TtaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn load_all(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut buf = vec![0u8; 8192];
        loop {
            match io.avio_read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    self.data.extend_from_slice(&buf[..n]);
                    if n < buf.len() {
                        break;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

impl InputFormat for TtaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "tta"
    }

    fn long_name(&self) -> &'static str {
        "TTA (True Audio)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.load_all(io)?;
        let d = &self.data;
        if d.len() < 22 || &d[0..4] != b"TTA1" {
            return Err(AVERROR_INVALIDDATA);
        }
        let header = &d[..22];
        let channels = rl16(header, 6) as i32;
        let bps = rl16(header, 8) as i32;
        let samplerate = rl32(header, 10) as i32;
        if samplerate <= 0 || samplerate > 1_000_000 {
            return Err(AVERROR_INVALIDDATA);
        }
        let nb_samples = rl32(header, 14);
        if nb_samples == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // Header CRC32 (IEEE_LE, init/xorout all-ones), enforced like
        // upstream under default error recognition (CRCCHECK on).
        let tab = rustmpeg_util::av_crc_get_table(rustmpeg_util::AvCrcId::Crc32IeeeLe)
            .ok_or(AVERROR_INVALIDDATA)?;
        let crc = rustmpeg_util::av_crc(tab, u32::MAX, &header[..18]) ^ u32::MAX;
        if crc != rl32(header, 18) {
            return Err(AVERROR_INVALIDDATA);
        }

        let frame_size = (samplerate as i64 * 256 / 245).max(1);
        let mut last_frame_size = (nb_samples as i64) % frame_size;
        if last_frame_size == 0 {
            last_frame_size = frame_size;
        }
        let total_frames = (nb_samples as i64 / frame_size + (last_frame_size < frame_size) as i64) as usize;
        if total_frames == 0 || total_frames >= (i32::MAX as usize - 4) / 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.frame_size = frame_size;
        self.last_frame_size = last_frame_size;
        self.total_frames = total_frames;

        // Seek table: total_frames u32 sizes + CRC32 over the table bytes.
        let table_off = 22usize;
        let table_len = total_frames * 4;
        if table_off + table_len + 4 > d.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut sizes = Vec::with_capacity(total_frames);
        for i in 0..total_frames {
            sizes.push(rl32(d, table_off + 4 * i));
        }
        let tcrc = rustmpeg_util::av_crc(tab, u32::MAX, &d[table_off..table_off + table_len]) ^ u32::MAX;
        if tcrc != rl32(d, table_off + table_len) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.frame_sizes = sizes;
        self.pos = table_off + table_len + 4;
        self.current_frame = 0;

        let tb = rustmpeg_util::AVRational::new(1, samplerate);
        let dur_us = (nb_samples as i128 * 1_000_000 + samplerate as i128 / 2) / samplerate as i128;
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_TTA;
            st.codecpar.extradata = header.to_vec();
            st.codecpar.ch_layout.nb_channels = channels;
            // decoder-side default layouts (tta_channel_layouts): the
            // demuxer leaves mask 0; ffprobe reflects the decoder's mask.
            st.codecpar.ch_layout.mask = if (2..=8).contains(&channels) {
                const LAYOUTS: [u64; 7] = [0x3, 0xB, 0x33, 0, 0x3F, 0x13F, 0x63F];
                LAYOUTS[(channels - 2) as usize]
            } else {
                0
            };
            st.codecpar.sample_rate = samplerate;
            st.codecpar.bits_per_coded_sample = bps;
            st.codecpar.bits_per_raw_sample = bps;
            st.codecpar.format = match bps {
                8 => rustmpeg_util::AV_SAMPLE_FMT_U8,
                24 => rustmpeg_util::AV_SAMPLE_FMT_S32,
                _ => rustmpeg_util::AV_SAMPLE_FMT_S16,
            };
            st.time_base = tb;
            st.start_time = 0;
            st.duration = nb_samples as i64;
        }
        ctx.format_name = "tta".to_string();
        ctx.format_long_name = "TTA (True Audio)".to_string();
        ctx.start_time = 0;
        ctx.duration = dur_us as i64;
        if ctx.duration > 0 {
            ctx.bit_rate = (d.len() as i128 * 8 * 1_000_000 / dur_us) as i64;
        }
        self.started = true;
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        if !self.started || self.current_frame >= self.total_frames {
            return Err(AVERROR_EOF);
        }
        let idx = self.current_frame;
        let size = self.frame_sizes[idx] as usize;
        if size == 0 || self.pos + size > self.data.len() {
            return Err(AVERROR_EOF);
        }
        let mut pkt = AVPacket::new(&self.data[self.pos..self.pos + size]);
        pkt.stream_index = 0;
        let ts = idx as i64 * self.frame_size;
        pkt.dts = ts;
        pkt.pts = ts;
        pkt.duration = if idx + 1 == self.total_frames {
            self.last_frame_size
        } else {
            self.frame_size
        };
        pkt.pos = self.pos as i64;
        pkt.flags = pkt_flag::KEY;
        if let Some(st) = ctx.streams.first() {
            pkt.time_base = st.time_base;
        }
        self.current_frame += 1;
        self.pos += size;
        Ok(pkt)
    }
}

/// TTA muxer (`libavformat/ttaenc.c`).
///
/// `tta_write_header` emits the 14 fixed header bytes; every packet is
/// queued while its size goes to the seek table; `tta_write_trailer` appends
/// the total sample count, the header CRC32, the seek-table CRC32, the seek
/// table and finally the queued frames.  The muxer never seeks, so it maps
/// 1:1 onto the write-only `AvioWrite` interface.
///
/// `ff_ape_write_tag` is a no-op here: this port's `AVFormatContext` has no
/// format-level metadata dictionary, and the demuxer does not parse APEv2
/// tags (documented deviation), so no tag is carried through a remux.
#[derive(Debug, Default)]
pub struct TtaMuxer {
    frame_size: i32,
    samples: u32,
    last_frame: bool,
    seek_table: Vec<u32>,
    queue: Vec<Vec<u8>>,
    header_crc: u32,
    started: bool,
}

impl TtaMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn update_header_crc(&mut self, data: &[u8]) {
        if let Some(tab) = rustmpeg_util::av_crc_get_table(rustmpeg_util::AvCrcId::Crc32IeeeLe) {
            self.header_crc = rustmpeg_util::av_crc(tab, self.header_crc, data);
        }
    }
}

impl OutputFormat for TtaMuxer {
    fn name(&self) -> &'static str {
        "tta"
    }

    fn long_name(&self) -> &'static str {
        "TTA (True Audio)"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        let st = ctx.streams.first().ok_or(-22)?;
        let par = &st.codecpar;
        if par.codec_id != AV_CODEC_ID_TTA {
            return Err(-22);
        }
        if !par.extradata.is_empty() && par.extradata.len() < 22 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.sample_rate > 0x7F_FFFF {
            return Err(-22);
        }
        let frame_size = par.sample_rate.wrapping_mul(256) / 245;
        let format = if par.extradata.is_empty() {
            1u16
        } else {
            u16::from_le_bytes([par.extradata[4], par.extradata[5]])
        };
        let channels = par.ch_layout.nb_channels as u16;
        let bits = par.bits_per_raw_sample as u16;
        let rate = par.sample_rate as u32;
        let sample_rate = par.sample_rate;

        let mut hdr = Vec::with_capacity(14);
        hdr.extend_from_slice(b"TTA1");
        hdr.extend_from_slice(&format.to_le_bytes());
        hdr.extend_from_slice(&channels.to_le_bytes());
        hdr.extend_from_slice(&bits.to_le_bytes());
        hdr.extend_from_slice(&rate.to_le_bytes());
        io.avio_write(&hdr)?;
        self.header_crc = u32::MAX;
        self.update_header_crc(&hdr);
        self.frame_size = frame_size;
        self.started = true;
        if sample_rate > 0 {
            // avpriv_set_pts_info(s->streams[0], 64, 1, par->sample_rate)
            ctx.streams[0].time_base = rustmpeg_util::AVRational::new(1, sample_rate);
        }
        ctx.format_name = "tta".to_string();
        Ok(())
    }

    fn write_packet(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        if !self.started {
            return Err(-22);
        }
        let data = pkt.data();
        self.queue.push(data.to_vec());
        self.seek_table.push(data.len() as u32);
        self.samples = self.samples.wrapping_add(pkt.duration as u32);
        if pkt.duration != i64::from(self.frame_size) {
            if self.last_frame {
                // Two frames with a non-default duration: the stream came
                // from a faulty container and the last frame duration is
                // unknowable.
                return Err(AVERROR_INVALIDDATA);
            }
            self.last_frame = true;
        }
        Ok(())
    }

    fn write_trailer(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if !self.started {
            return Err(-22);
        }
        let samples = self.samples.to_le_bytes();
        io.avio_write(&samples)?;
        self.update_header_crc(&samples);
        let crc = self.header_crc ^ u32::MAX;
        io.avio_write(&crc.to_le_bytes())?;

        let mut table = Vec::with_capacity(self.seek_table.len() * 4);
        for size in &self.seek_table {
            table.extend_from_slice(&size.to_le_bytes());
        }
        let table_crc = rustmpeg_util::av_crc_with(rustmpeg_util::AvCrcId::Crc32IeeeLe, u32::MAX, &table)
            ^ u32::MAX;
        io.avio_write(&table)?;
        io.avio_write(&table_crc.to_le_bytes())?;
        for frame in &self.queue {
            io.avio_write(frame)?;
        }
        io.avio_flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_rejects_garbage() {
        assert_eq!(probe_bytes(b"hello world, not tta at all"), 0);
    }

    #[test]
    fn probe_accepts_header_shape() {
        let mut d = vec![0u8; 22];
        d[0..4].copy_from_slice(b"TTA1");
        d[4..6].copy_from_slice(&1u16.to_le_bytes());
        d[6..8].copy_from_slice(&2u16.to_le_bytes());
        d[8..10].copy_from_slice(&16u16.to_le_bytes());
        d[10..14].copy_from_slice(&44100u32.to_le_bytes());
        assert_eq!(probe_bytes(&d), 80);
    }
}
