//! WAV demuxer — port of `wav_probe` / `wav_read_header` (core paths) /
//! `wav_read_packet` / `wav_read_seek` (PCM path via ff_pcm_read_seek).

use crate::wav_tags::wav_codec_get_id;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_util::intreadwrite::{av_rl16, av_rl32, av_rb16, av_rb32};
use rustmpeg_util::{mktag, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket};

/// `AVPROBE_SCORE_MAX` (avformat.h).
pub const AVPROBE_SCORE_MAX: i32 = 100;


/// `ff_pcm_default_packet_size` (libavformat/pcm.c): block_align * pow2(samples per ~0.1s).
pub fn default_packet_size(par: &rustmpeg_codec_core::codec_par::AVCodecParameters) -> i64 {
    if par.block_align <= 0 {
        return 4096;
    }
    let ba = par.block_align as i64;
    let max_samples = i32::MAX as i64 / ba;
    let mut bitrate = par.bit_rate;
    // bits_per_sample for PCM codecs: use bits_per_coded_sample as proxy when codec is PCM-family
    let bps = par.bits_per_coded_sample;
    if bps > 0 && par.sample_rate > 0 && par.ch_layout.nb_channels > 0 {
        bitrate = (bps as i64) * par.sample_rate as i64 * par.ch_layout.nb_channels as i64;
    }
    let nb_samples = if bitrate > 0 {
        let v = bitrate / 8 / 10 / ba;
        let v = v.clamp(1, max_samples);
        1i64 << (63 - v.leading_zeros())
    } else {
        (4096 / ba).clamp(1, max_samples)
    };
    ba * nb_samples
}

/// Max packet bytes per read (upstream `set_max_size`/`ff_pcm_read_seek`
/// chunking: `wav->max_size` defaults via ffio helpers; we use 64 KiB
/// block-aligned reads like av_get_packet callers in fftools).
const MAX_PACKET: i64 = 65536;

/// `WAVDemuxContext` subset.
#[derive(Debug, Default)]
pub struct WavDemuxState {
    pub rifx: bool,
    pub data_end: i64,
    pub data_ofs: i64,
    pub ignore_length: bool,
    started: bool,
    pts_accum: i64,
}

/// WAV demuxer.
#[derive(Debug, Default)]
pub struct WavDemuxer {
    state: WavDemuxState,
}

impl WavDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `wav_probe`.
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() <= 32 {
            return 0;
        }
        if &data[8..12] == b"WAVE" {
            if &data[0..4] == b"RIFF" || &data[0..4] == b"RIFX" {
                return AVPROBE_SCORE_MAX - 1;
            } else if (&data[0..4] == b"RF64" || &data[0..4] == b"BW64") && &data[12..16] == b"ds64" {
                return AVPROBE_SCORE_MAX;
            }
        }
        0
    }

    fn read_u32_le(io: &mut dyn AvioRead) -> Result<u32, i32> {
        let mut b = [0u8; 4];
        let n = io.avio_read(&mut b)?;
        if n < 4 {
            return Err(AVERROR_EOF);
        }
        Ok(av_rl32(&b))
    }

    fn read_u16_le(io: &mut dyn AvioRead) -> Result<u16, i32> {
        let mut b = [0u8; 2];
        let n = io.avio_read(&mut b)?;
        if n < 2 {
            return Err(AVERROR_EOF);
        }
        Ok(av_rl16(&b))
    }

    fn read_u64_le(io: &mut dyn AvioRead) -> Result<u64, i32> {
        let mut b = [0u8; 8];
        let n = io.avio_read(&mut b)?;
        if n < 8 {
            return Err(AVERROR_EOF);
        }
        Ok(u64::from_le_bytes(b))
    }

    fn skip(io: &mut dyn AvioRead, n: i64) -> Result<(), i32> {
        if n <= 0 {
            return Ok(());
        }
        io.avio_seek(n, 1).map(|_| ()).map_err(|_| AVERROR_INVALIDDATA)
    }

    /// `ff_get_wav_header` (core WAVEFORMAT/WAVEFORMATEX; extensible GUID
    /// channel-mask + subformat tag supported).
    fn parse_fmt(
        &self,
        io: &mut dyn AvioRead,
        par: &mut rustmpeg_codec_core::codec_par::AVCodecParameters,
        mut size: i64,
        big_endian: bool,
    ) -> Result<(), i32> {
        if size < 14 {
            return Err(AVERROR_INVALIDDATA);
        }
        par.codec_type = AVMEDIA_TYPE_AUDIO;
        let (id, channels, sample_rate, bitrate, block_align);
        if !big_endian {
            id = Self::read_u16_le(io)? as i32;
            if id != 0x0165 {
                channels = Self::read_u16_le(io)? as i32;
                sample_rate = Self::read_u32_le(io)? as i32;
                bitrate = Self::read_u32_le(io)? as u64 * 8;
                block_align = Self::read_u16_le(io)? as i32;
            } else {
                channels = 0;
                sample_rate = 0;
                bitrate = 0;
                block_align = 0;
            }
        } else {
            let mut b2 = [0u8; 2];
            let mut b4 = [0u8; 4];
            io.avio_read(&mut b2)?;
            id = av_rb16(&b2) as i32;
            io.avio_read(&mut b2)?;
            channels = av_rb16(&b2) as i32;
            io.avio_read(&mut b4)?;
            sample_rate = av_rb32(&b4) as i32;
            io.avio_read(&mut b4)?;
            bitrate = av_rb32(&b4) as u64 * 8;
            io.avio_read(&mut b2)?;
            block_align = av_rb16(&b2) as i32;
        }
        par.sample_rate = sample_rate;
        par.block_align = block_align;
        par.bit_rate = bitrate as i64;
        if size == 14 {
            par.bits_per_coded_sample = 8;
        } else if !big_endian {
            par.bits_per_coded_sample = Self::read_u16_le(io)? as i32;
        } else {
            let mut b2 = [0u8; 2];
            io.avio_read(&mut b2)?;
            par.bits_per_coded_sample = av_rb16(&b2) as i32;
        }
        if id == 0xFFFE {
            par.codec_tag = 0;
        } else {
            par.codec_tag = id as u32;
            par.codec_id = ff_wav_codec_get_id_full(par.codec_tag, par.bits_per_coded_sample);
        }
        if size >= 18 && id != 0x0165 {
            let cb_size_raw = Self::read_u16_le(io)? as i64;
            size -= 18;
            let mut cb_size = cb_size_raw.min(size);
            if cb_size >= 22 && id == 0xFFFE {
                // WAVEFORMATEXTENSIBLE: validBits(2) + mask(4) + GUID(16)
                let _valid_bits = Self::read_u16_le(io)?;
                let mask = Self::read_u32_le(io)?;
                let mut guid = [0u8; 16];
                io.avio_read(&mut guid)?;
                let sub = u16::from_le_bytes([guid[0], guid[1]]);
                par.codec_tag = sub as u32;
                par.codec_id = ff_wav_codec_get_id_full(par.codec_tag, par.bits_per_coded_sample);
                par.ch_layout = ChannelLayout {
                    mask: mask as u64,
                    nb_channels: channels,
                };
                cb_size -= 22;
                size -= 22;
            }
            if cb_size > 0 {
                let mut extra = vec![0u8; cb_size as usize];
                io.avio_read(&mut extra)?;
                par.extradata = extra;
                size -= cb_size;
            }
            if size > 0 {
                Self::skip(io, size)?;
            }
        } else if id == 0x0165 && size >= 32 {
            // XMA1: whole rest is extradata
            let n = (size - 4).max(0) as usize;
            let mut extra = vec![0u8; n];
            io.avio_read(&mut extra)?;
            par.extradata = extra;
            par.codec_id = AV_CODEC_ID_XMA1;
        }
        if par.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.codec_id == AV_CODEC_ID_ADPCM_G726 && par.sample_rate != 0 {
            par.bits_per_coded_sample = (par.bit_rate / par.sample_rate as i64) as i32;
        }
        par.ch_layout.nb_channels = if par.ch_layout.mask != 0 {
            par.ch_layout.nb_channels
        } else {
            channels
        };
        if par.ch_layout.mask != 0 && par.ch_layout.nb_channels == 0 {
            par.ch_layout.nb_channels = par.ch_layout.mask.count_ones() as i32;
        }
        // default channel layout by count (C: av_channel_layout_default)
        if par.ch_layout.mask == 0 && par.ch_layout.nb_channels > 0 {
            par.ch_layout.mask = default_channel_mask(par.ch_layout.nb_channels);
        }
        par.format = pcm_format_for(par.codec_id);
        Ok(())
    }
}

fn default_channel_mask(nb: i32) -> u64 {
    // libavutil/channel_layout.c av_channel_layout_default (native order):
    // 1: FC, 2: FL|FR, 3: FL|FR|FC, 4: FL|FR|FC|LFE, 5: FL|FR|FC|LFE|BL,
    // 6: FL|FR|FC|LFE|BL|BR, 7: +BC, 8: +SL|SR ...
    const BACK: [u64; 9] = [
        0,
        0x4,        // FC (bit 2)
        0x3,        // FL|FR
        0x3 | 0x4,  // +FC
        0x3 | 0x4 | 0x8, // +LFE (bit 3)
        0x3 | 0x4 | 0x8 | 0x10, // +BL (bit 4)
        0x3 | 0x4 | 0x8 | 0x10 | 0x20, // +BR (bit 5)
        0x3 | 0x4 | 0x8 | 0x10 | 0x20 | 0x200, // +BC (bit 9)
        0x3 | 0x4 | 0x8 | 0x10 | 0x20 | 0x200 | 0x2000 | 0x1000, // +SL|SR
    ];
    if nb >= 0 && (nb as usize) < BACK.len() {
        BACK[nb as usize]
    } else {
        (1u64 << nb.min(63)) - 1
    }
}

fn pcm_format_for(codec_id: i32) -> i32 {
    use rustmpeg_util::*;
    match codec_id {
        AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE => AV_SAMPLE_FMT_S16,
        AV_CODEC_ID_PCM_S32LE | AV_CODEC_ID_PCM_S32BE => AV_SAMPLE_FMT_S32,
        AV_CODEC_ID_PCM_S64LE | AV_CODEC_ID_PCM_S64BE => AV_SAMPLE_FMT_S64,
        AV_CODEC_ID_PCM_U8 => AV_SAMPLE_FMT_U8,
        AV_CODEC_ID_PCM_F32LE | AV_CODEC_ID_PCM_F32BE => AV_SAMPLE_FMT_FLT,
        AV_CODEC_ID_PCM_F64LE | AV_CODEC_ID_PCM_F64BE => AV_SAMPLE_FMT_DBL,
        AV_CODEC_ID_PCM_S24LE | AV_CODEC_ID_PCM_S24BE => AV_SAMPLE_FMT_S32,
        x if (278..=330).contains(&x) => -1, // other PCM variants: filled by decoder open
        _ => AV_SAMPLE_FMT_NONE,
    }
}

/// `ff_wav_codec_get_id(tag, bps)` = tag lookup + PCM bps refinement.
pub fn ff_wav_codec_get_id_full(tag: u32, bps: i32) -> i32 {
    let id = wav_codec_get_id(tag);
    if id <= 0 {
        return id;
    }
    if id == AV_CODEC_ID_PCM_S16LE {
        return ff_get_pcm_codec_id(bps, false, false, !1);
    }
    if id == AV_CODEC_ID_PCM_F32LE {
        return ff_get_pcm_codec_id(bps, true, false, 0);
    }
    if id == AV_CODEC_ID_ADPCM_IMA_WAV && bps == 8 {
        return AV_CODEC_ID_ADPCM_ZORK;
    }
    id
}

/// `ff_get_pcm_codec_id(bps, flt, be, sflags)` (libavformat/utils.c).
pub fn ff_get_pcm_codec_id(bps_in: i32, flt: bool, be: bool, sflags: i32) -> i32 {
    if bps_in <= 0 || bps_in > 64 {
        return AV_CODEC_ID_NONE;
    }
    if flt {
        return match bps_in {
            32 => {
                if be { AV_CODEC_ID_PCM_F32BE } else { AV_CODEC_ID_PCM_F32LE }
            }
            64 => {
                if be { AV_CODEC_ID_PCM_F64BE } else { AV_CODEC_ID_PCM_F64LE }
            }
            _ => AV_CODEC_ID_NONE,
        };
    }
    let bps = (bps_in + 7) >> 3;
    if sflags & (1 << (bps - 1)) != 0 {
        return match bps {
            1 => AV_CODEC_ID_PCM_S8,
            2 => {
                if be { AV_CODEC_ID_PCM_S16BE } else { AV_CODEC_ID_PCM_S16LE }
            }
            3 => {
                if be { AV_CODEC_ID_PCM_S24BE } else { AV_CODEC_ID_PCM_S24LE }
            }
            4 => {
                if be { AV_CODEC_ID_PCM_S32BE } else { AV_CODEC_ID_PCM_S32LE }
            }
            8 => {
                if be { AV_CODEC_ID_PCM_S64BE } else { AV_CODEC_ID_PCM_S64LE }
            }
            _ => AV_CODEC_ID_NONE,
        };
    }
    AV_CODEC_ID_NONE
}

impl InputFormat for WavDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "wav"
    }

    fn long_name(&self) -> &'static str {
        "WAV / WAVE (Waveform Audio)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let tag = Self::read_u32_le(io)?;
        let mut rf64_or_bw64 = false;
        let mut data_size_ds64: i64 = -1;
        let mut sample_count_ds64: i64 = 0;
        match tag {
            x if x == mktag(b'R', b'I', b'F', b'F') as u32 => {}
            x if x == mktag(b'R', b'I', b'F', b'X') as u32 => {
                self.state.rifx = true;
            }
            x if x == mktag(b'R', b'F', b'6', b'4') as u32 => {
                rf64_or_bw64 = true;
            }
            x if x == mktag(b'B', b'W', b'6', b'4') as u32 => {
                rf64_or_bw64 = true;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        let _riff_size = Self::read_u32_le(io)?;
        let fmt_tag = Self::read_u32_le(io)?;
        if fmt_tag != mktag(b'W', b'A', b'V', b'E') as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if rf64_or_bw64 {
            let t = Self::read_u32_le(io)?;
            if t != mktag(b'd', b's', b'6', b'4') as u32 {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = Self::read_u32_le(io)? as i64;
            if size < 24 {
                return Err(AVERROR_INVALIDDATA);
            }
            let _riff64 = Self::read_u64_le(io)?;
            data_size_ds64 = Self::read_u64_le(io)? as i64;
            sample_count_ds64 = Self::read_u64_le(io)? as i64;
            if data_size_ds64 < 0 || sample_count_ds64 < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            Self::skip(io, size - 24)?;
        }

        let st_idx = ctx.streams.len();
        ctx.new_stream();
        ctx.streams[st_idx].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;

        let mut got_fmt = false;
        let mut data_ofs: i64 = -1;
        let mut data_size: i64 = -1;
        let filesize = io.avio_size();
        loop {
            let mut tagb = [0u8; 4];
            let start = io.avio_tell();
            let n = io.avio_read(&mut tagb)?;
            if n < 4 {
                break;
            }
            let chunk_size_raw = Self::read_u32_le(io).unwrap_or(0) as i64;
            let chunk_size = if self.state.rifx {
                let s = chunk_size_raw.swap_bytes();
                s as i64
            } else {
                chunk_size_raw
            };
            let data_pos = io.avio_tell();
            let tag4 = &tagb;
            if tag4 == b"fmt " {
                if !got_fmt {
                    self.parse_fmt(io, &mut ctx.streams[st_idx].codecpar, chunk_size, self.state.rifx)?;
                    got_fmt = true;
                } else {
                    Self::skip(io, chunk_size)?;
                }
            } else if tag4 == b"data" {
                if !got_fmt {
                    // non-seekable streams error here in C; seekable memory
                    // sources can still proceed after a later fmt — but
                    // upstream requires fmt first regardless when streaming.
                    // Our MemoryIo is seekable; keep upstream order rule for
                    // data-before-fmt only when file is a pipe (unknown here):
                    // record position and continue scanning for fmt.
                }
                data_ofs = data_pos;
                data_size = if rf64_or_bw64 && chunk_size_raw as u32 == 0xFFFF_FFFF {
                    data_size_ds64
                } else {
                    chunk_size
                };
                // scan continues after data in C only for trailing chunks;
                // for audio playback we stop header scan at data (upstream
                // continues loop but breaks via EOF/next_tag EOF checks).
                io.avio_seek(data_pos, 0)?;
                break;
            } else {
                // skip unknown chunk (+pad byte)
                let skip_amt = chunk_size + (chunk_size & 1);
                io.avio_seek(data_pos + skip_amt, 0)?;
                if io.avio_eof() {
                    break;
                }
                let _ = start;
            }
            if io.avio_tell() >= filesize && filesize > 0 {
                break;
            }
        }
        if !got_fmt {
            return Err(AVERROR_INVALIDDATA);
        }
        if data_ofs < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // time_base = 1/sample_rate (avpriv_set_pts_info 64-bit ts)
        let sr = ctx.streams[st_idx].codecpar.sample_rate;
        ctx.streams[st_idx].time_base = AVRational::new(1, sr);
        ctx.streams[st_idx].duration = sample_count_ds64;
        ctx.streams[st_idx].start_time = 0;
        self.state.data_ofs = data_ofs;
        self.state.data_end = if data_size < 0 {
            filesize
        } else {
            data_ofs + data_size
        };
        if self.state.data_end > filesize && filesize > 0 {
            self.state.data_end = filesize;
        }
        io.avio_seek(data_ofs, 0)?;
        self.state.started = true;
        ctx.format_name = "wav".to_string();
        ctx.format_long_name = "WAV / WAVE (Waveform Audio)".to_string();
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        let st = &ctx.streams[0];
        let pos = io.avio_tell();
        let mut left = self.state.data_end - pos;
        if left <= 0 {
            return Err(AVERROR_EOF);
        }
        let ba = st.codecpar.block_align;
        let max_size = default_packet_size(&st.codecpar);
        let mut size = max_size.min(MAX_PACKET).min(left);
        if ba > 1 {
            if size < ba as i64 {
                size = ba as i64;
            }
            size = (size / ba as i64) * ba as i64;
            if size == 0 {
                size = ba as i64;
            }
        }
        size = size.min(left);
        let mut buf = vec![0u8; size.max(0) as usize];
        let n = io.avio_read(&mut buf)?;
        if n == 0 {
            return Err(AVERROR_EOF);
        }
        buf.truncate(n);
        let mut pkt = AVPacket::new(&buf);
        pkt.stream_index = 0;
        pkt.pos = pos;
        pkt.pts = self.state.pts_accum;
        pkt.dts = self.state.pts_accum;
        pkt.duration = if ba > 0 {
            (n as i64 / ba as i64) * (ba as i64 / st.codecpar.ch_layout.nb_channels.max(1) as i64)
        } else {
            0
        };
        // duration in samples: bytes / block_align * frames... block_align = bytes/sample-frame
        if ba > 0 {
            pkt.duration = n as i64 / ba as i64;
        }
        pkt.time_base = st.time_base;
        pkt.flags = rustmpeg_util::pkt_flag::KEY;
        self.state.pts_accum += pkt.duration;
        Ok(pkt)
    }

    fn read_seek(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead, ts: i64, by_bytes: bool) -> Result<(), i32> {
        // ff_pcm_read_seek analogue: align to block boundary from data start.
        let st = &ctx.streams[0];
        let ba = st.codecpar.block_align.max(1) as i64;
        let byte_pos = if by_bytes {
            ts
        } else {
            ts.saturating_mul(ba)
        };
        let aligned = byte_pos / ba * ba;
        let target = self.state.data_ofs + aligned;
        if target < self.state.data_ofs || target > self.state.data_end {
            return Err(-22);
        }
        io.avio_seek(target, 0)?;
        self.state.pts_accum = aligned / ba;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AV_SAMPLE_FMT_S16;

    fn test_wav_bytes() -> Vec<u8> {
        // RIFF/WAVE fmt(16) PCM s16le mono 8000Hz + fact? (no: PCM tag 1 -> no fact) + data 8 samples
        let mut v = Vec::new();
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&u32::MAX.to_le_bytes()); // patched size (reader ignores)
        v.extend_from_slice(b"WAVE");
        v.extend_from_slice(b"fmt ");
        v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes()); // PCM
        v.extend_from_slice(&1u16.to_le_bytes()); // mono
        v.extend_from_slice(&8000u32.to_le_bytes());
        v.extend_from_slice(&16000u32.to_le_bytes()); // byte rate
        v.extend_from_slice(&2u16.to_le_bytes()); // block align
        v.extend_from_slice(&16u16.to_le_bytes()); // bits
        v.extend_from_slice(b"data");
        let samples: [i16; 8] = [0, 1000, -1000, 32767, -32768, 12345, -2222, 0];
        let mut data = Vec::new();
        for s in samples {
            data.extend_from_slice(&s.to_le_bytes());
        }
        v.extend_from_slice(&(data.len() as u32).to_le_bytes());
        v.extend_from_slice(&data);
        v
    }

    #[test]
    fn probe_scores() {
        let wav = test_wav_bytes();
        assert_eq!(WavDemuxer::probe_bytes(&wav), 99);
        assert_eq!(WavDemuxer::probe_bytes(b"not a wav file at all........."), 0);
        assert_eq!(WavDemuxer::probe_bytes(&wav[..10]), 0);
    }

    #[test]
    fn header_and_packets() {
        let wav = test_wav_bytes();
        let mut demux = WavDemuxer::new();
        let mut ctx = AVFormatContext::new("test.wav");
        let mut io = MemoryIo::from_slice(&wav);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams.len(), 1);
        let par = &ctx.streams[0].codecpar;
        assert_eq!(par.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(par.sample_rate, 8000);
        assert_eq!(par.ch_layout.nb_channels, 1);
        assert_eq!(par.format, AV_SAMPLE_FMT_S16);
        assert_eq!(par.block_align, 2);
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.pts, 0);
        assert_eq!(p1.duration, 8);
        assert_eq!(p1.data().len(), 16);
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn seek_packet() {
        let wav = test_wav_bytes();
        let mut demux = WavDemuxer::new();
        let mut ctx = AVFormatContext::new("test.wav");
        let mut io = MemoryIo::from_slice(&wav);
        demux.read_header(&mut ctx, &mut io).unwrap();
        demux.read_packet(&mut ctx, &mut io).unwrap(); // drain (8 samples, one packet)
        demux.read_seek(&mut ctx, &mut io, 4, false).unwrap();
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 4);
        assert_eq!(p.duration, 4);
    }

    #[test]
    fn tags_and_pcm_ids() {
        assert_eq!(ff_wav_codec_get_id_full(0x0001, 16), AV_CODEC_ID_PCM_S16LE);
        // C passes sflags=~1, so 8-bit (bps-byte=1) misses the signed mask -> NONE.
        assert_eq!(ff_wav_codec_get_id_full(0x0001, 8), AV_CODEC_ID_NONE);
        assert_eq!(ff_wav_codec_get_id_full(0x0001, 24), AV_CODEC_ID_PCM_S24LE);
        assert_eq!(ff_wav_codec_get_id_full(0x0003, 32), AV_CODEC_ID_PCM_F32LE);
        assert_eq!(ff_wav_codec_get_id_full(0x0055, 0), AV_CODEC_ID_MP3);
        assert_eq!(ff_get_pcm_codec_id(0, false, false, !1), AV_CODEC_ID_NONE);
        assert_eq!(ff_get_pcm_codec_id(32, true, true, 0), AV_CODEC_ID_PCM_F32BE);
    }
}
