//! Yamaha SMAF (MMF) demuxer & muxer - port of `libavformat/mmf.c`
//! (`mmf_probe`, `mmf_read_header`, `mmf_read_packet`, `mmf_write_header`,
//! `put_varlength`, `mmf_write_trailer`).
//!
//! Scope notes:
//! - The demuxer recognises the `MMMD` magic followed by a `CNTI` chunk at
//!   offset 8 (probe score 100). It skips `CNTI`/`OPDA` chunks, parses the
//!   `ATR` track chunk (`(channel << 7) | (format << 4) | rate`), skips
//!   `Atsq`/`AspI` sequence chunks, and treats the following `Awa` chunk as the
//!   wave-data extent. Packets are whole reads of at most `MAX_SIZE` (4096)
//!   bytes, exactly like upstream's `av_get_packet` loop.
//! - Only the sample-rate field is interpreted: upstream 9.1 `mmf.c` always
//!   reports `AV_CODEC_ID_ADPCM_YAMAHA` and never looks at the `format` nibble,
//!   so the SMAF "MA-1/MA-2/MA-3/MA-5/MA-7" voice tags are *not* distinguished
//!   here (there are no `AV_CODEC_ID_ADPCM_MA_*` ids in this port, and the
//!   reference demuxer does not map them either). `codec_tag` stays 0.
//! - `CNTI`/`OPDA` contents (title/artist/...) are skipped, not exposed as
//!   metadata, matching upstream (`mmf_read_header` only reads their sizes).
//! - `ATR`-declared sample rate code must be one of the five SMAF rates
//!   (4000/8000/11025/22050/44100), else `AVERROR_INVALIDDATA`.
//! - Upstream has no `read_seek` (only the generic index seek in
//!   `av_seek_frame`), so this port leaves the trait's no-seek default.
//! - The muxer is the `mmf` muxer: `MMMD` + `CNTI` + `OPDA` (version string) +
//!   `ATR` + `Atsq` + `Awa` chunks, then raw ADPCM-Yamaha packets. It accepts
//!   only an audio ADPCM-Yamaha stream (the `ONLY_DEFAULT_CODECS` rule the
//!   shared muxer core applies upstream). Sample rate must be one of the five
//!   SMAF rates and stereo is gated behind
//!   `strict_std_compliance <= FF_COMPLIANCE_EXPERIMENTAL` (`-strict -2`),
//!   mirroring `mmf_write_header`.
//! - `AVIOContext` here is forward-only (`AvioWrite` has no seek), so the
//!   trailer's seek-back length patches are applied by [`MmfMuxer::patch`] on
//!   the finished buffer (same pattern as the AU muxer's `patch_sizes`).
//!   `write_trailer` itself only flushes.
//! - `AVFormatContext` has no `strict_std_compliance`; [`MmfMuxer`] carries it
//!   as a public field (default 0 = `FF_COMPLIANCE_NORMAL`).

#![forbid(unsafe_code)]
// C-width casts are intentional in this literal port: AVIO offsets are
// int64_t and chunk fields truncate to uint8_t/uint32_t exactly like upstream.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_YAMAHA};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{flags, AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::intreadwrite::{av_rb32, av_rl32, av_wb32};
use rustmpeg_util::{
    pkt_flag, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// `mmf_rates[]` (SMAF sample-rate table).
pub const MMF_RATES: [i32; 5] = [4000, 8000, 11025, 22050, 44100];

/// `MAX_SIZE` in `mmf.c`: maximum bytes per demuxed packet.
pub const MAX_SIZE: i64 = 4096;

/// `LIBAVFORMAT_IDENT`: the version string written to `OPDA` when not
/// `AVFMT_FLAG_BITEXACT` (`"Lavf" LIBAVFORMAT_VERSION`), matching the
/// reference `FFmpeg` 9.1 build.
pub const LIBAVFORMAT_IDENT: &str = "Lavf63.16.100";

/// `FF_COMPLIANCE_EXPERIMENTAL` (libavcodec/defs.h): `-strict -2`.
pub const FF_COMPLIANCE_EXPERIMENTAL: i32 = -2;

/// `FourCC`s as `MKTAG` values (little-endian packed, the demuxer reads
/// `avio_rl32`).
pub mod tags {
    pub const MMMD: u32 = u32::from_le_bytes(*b"MMMD");
    pub const CNTI: u32 = u32::from_le_bytes(*b"CNTI");
    pub const OPDA: u32 = u32::from_le_bytes(*b"OPDA");
    /// `ATR` + track number; upstream masks with `0xffffff`.
    pub const ATR0: u32 = u32::from_le_bytes([b'A', b'T', b'R', 0]);
    /// `MTR` + track number; upstream masks with `0xffffff`.
    pub const MTR0: u32 = u32::from_le_bytes([b'M', b'T', b'R', 0]);
    pub const ATSQ: u32 = u32::from_le_bytes(*b"Atsq");
    pub const ASPI: u32 = u32::from_le_bytes(*b"AspI");
    /// `Awa` + wave number; upstream masks with `0xffffff`.
    pub const AWA0: u32 = u32::from_le_bytes([b'A', b'w', b'a', 0]);
}

/// Channel-layout masks used by `av_channel_layout_default` for the only
/// channel counts SMAF can signal (`params >> 7` + 1 = 1 or 2).
pub mod layout_masks {
    /// `AV_CH_LAYOUT_MONO` (`AV_CH_FRONT_CENTER`).
    pub const MONO: u64 = 0x4;
    /// `AV_CH_LAYOUT_STEREO` (`AV_CH_FRONT_LEFT | AV_CH_FRONT_RIGHT`).
    pub const STEREO: u64 = 0x3;
}

/// `mmf_rate`: rate code (0..=4) to sample rate, or -1 when out of range.
#[must_use]
pub fn mmf_rate(code: i32) -> i32 {
    usize::try_from(code)
        .ok()
        .and_then(|i| MMF_RATES.get(i).copied())
        .unwrap_or(-1)
}

/// `mmf_rate_code`: sample rate to rate code, or -1 when unsupported.
#[must_use]
pub fn mmf_rate_code(rate: i32) -> i32 {
    MMF_RATES
        .iter()
        .position(|&r| r == rate)
        .and_then(|i| i32::try_from(i).ok())
        .unwrap_or(-1)
}

/// `av_channel_layout_default` for the SMAF-signalled counts (1 or 2).
#[must_use]
fn default_channel_layout(nb_channels: i32) -> ChannelLayout {
    match nb_channels {
        1 => ChannelLayout {
            mask: layout_masks::MONO,
            nb_channels: 1,
        },
        2 => ChannelLayout {
            mask: layout_masks::STEREO,
            nb_channels: 2,
        },
        n => ChannelLayout {
            mask: 0,
            nb_channels: n,
        },
    }
}

/// `av_get_audio_frame_duration2` for the ADPCM-Yamaha stream MMF creates:
/// the generic exact-bits path `frame_bytes * 8 / (bits_per_coded_sample *
/// channels)` (verified against ffprobe: 1024 mono bytes -> 2048 ticks,
/// 1024 stereo bytes -> 1024 ticks).
#[must_use]
pub fn audio_frame_duration(par: &AVCodecParameters, frame_bytes: usize) -> i64 {
    let ch = par.ch_layout.nb_channels;
    let bps = par.bits_per_coded_sample;
    if bps > 0 && ch > 0 && frame_bytes > 0 {
        return frame_bytes as i64 * 8 / (i64::from(bps) * i64::from(ch));
    }
    0
}

/// One `AVIO` read into `buf`; short at EOF, rest stays zero. This mirrors
/// `avio_read` + the `avio_r*` helpers whose return value is 0 at EOF.
fn read_lenient(io: &mut dyn AvioRead, buf: &mut [u8]) {
    let mut off = 0usize;
    while off < buf.len() {
        match io.avio_read(&mut buf[off..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => off += n,
        }
    }
}

/// `avio_r8` (0 at EOF).
fn read_u8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    read_lenient(io, &mut b);
    b[0]
}

/// `avio_rl32`.
fn read_rl32(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 4];
    read_lenient(io, &mut b);
    av_rl32(&b)
}

/// `avio_rb32`.
fn read_rb32(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 4];
    read_lenient(io, &mut b);
    av_rb32(&b)
}

/// `avio_skip` (seek relative; failures are ignored like upstream callers).
fn skip(io: &mut dyn AvioRead, n: i64) {
    if n > 0 {
        let pos = io.avio_tell();
        let _ = io.avio_seek(pos.saturating_add(n), 0);
    }
}

/// Yamaha SMAF demuxer state (`MMFContext` read side).
#[derive(Debug, Default)]
pub struct MmfDemuxer {
    data_end: i64,
    pts: i64,
}

impl MmfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `mmf_probe`: `MMMD` magic with a `CNTI` chunk right after the size.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() >= 12
            && &data[0..4] == b"MMMD"
            && &data[8..12] == b"CNTI"
        {
            AVPROBE_SCORE_MAX
        } else {
            0
        }
    }
}

impl InputFormat for MmfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mmf"
    }

    fn long_name(&self) -> &'static str {
        "Yamaha SMAF"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let tag = read_rl32(io);
        if tag != tags::MMMD {
            return Err(AVERROR_INVALIDDATA);
        }
        skip(io, 4); // file_size

        // Skip some unused chunks that may or may not be present.
        let mut size: i64;
        let tag = loop {
            let t = read_rl32(io);
            size = i64::from(read_rb32(io));
            if t == tags::CNTI || t == tags::OPDA {
                skip(io, size);
                continue;
            }
            break t;
        };

        // Tag = "ATRx", where "x" = track number.
        if (tag & 0x00ff_ffff) == (tags::MTR0 & 0x00ff_ffff) {
            return Err(AVERROR_PATCHWELCOME); // MIDI like format
        }
        if (tag & 0x00ff_ffff) != (tags::ATR0 & 0x00ff_ffff) {
            return Err(AVERROR_PATCHWELCOME);
        }

        let _format_type = read_u8(io);
        let _sequence_type = read_u8(io);
        let params = i32::from(read_u8(io)); // (channel << 7) | (format << 4) | rate
        let rate = mmf_rate(params & 0x0f);
        if rate < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let _wave_base_bit = read_u8(io);
        let _time_base_d = read_u8(io);
        let _time_base_g = read_u8(io);

        // Skip some unused chunks that may or may not be present.
        let tag = loop {
            let t = read_rl32(io);
            size = i64::from(read_rb32(io));
            if t == tags::ATSQ || t == tags::ASPI {
                skip(io, size);
                continue;
            }
            break t;
        };

        // Make sure it's followed by an Awa chunk, aka wave data.
        if (tag & 0x00ff_ffff) != (tags::AWA0 & 0x00ff_ffff) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.data_end = io.avio_tell() + size;
        self.pts = 0;

        ctx.new_stream();
        let st = &mut ctx.streams[0];
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_YAMAHA);
        st.codecpar.sample_rate = rate;
        st.codecpar.ch_layout = default_channel_layout((params >> 7) + 1);
        st.codecpar.bits_per_coded_sample = 4;
        st.codecpar.bit_rate = i64::from(rate) * 4;
        st.time_base = AVRational::new(1, rate);
        ctx.format_name = "mmf".to_string();
        ctx.format_long_name = "Yamaha SMAF".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let left = self.data_end - io.avio_tell();
        let size = left.min(MAX_SIZE);
        if io.avio_eof() || size <= 0 {
            return Err(AVERROR_EOF);
        }
        let pos = io.avio_tell();
        let mut buf = vec![0u8; size as usize];
        let mut n = 0usize;
        while n < buf.len() {
            match io.avio_read(&mut buf[n..]) {
                Ok(0) | Err(_) => break,
                Ok(k) => n += k,
            }
        }
        if n == 0 {
            return Err(AVERROR_EOF);
        }
        buf.truncate(n);

        let par = &ctx.streams[0].codecpar;
        let mut pkt = AVPacket::new(&buf);
        pkt.stream_index = 0;
        pkt.pos = pos;
        pkt.pts = self.pts;
        pkt.dts = self.pts;
        pkt.duration = audio_frame_duration(par, n);
        pkt.time_base = ctx.streams[0].time_base;
        // ffprobe reports every MMF audio packet with AV_PKT_FLAG_KEY.
        pkt.flags = pkt_flag::KEY;
        self.pts += pkt.duration;
        Ok(pkt)
    }
}

/// `put_varlength`: SMAF variable-length symbol.
pub fn put_varlength(out: &mut Vec<u8>, val: i32) {
    if val < 128 {
        out.push(val as u8);
    } else {
        let val = val - 128;
        out.push((0x80 | (val >> 7)) as u8);
        out.push((0x7f & val) as u8);
    }
}

fn write_be32_at(buf: &mut [u8], off: usize, v: u32) {
    let Some(end) = off.checked_add(4) else {
        return;
    };
    if let Some(dst) = buf.get_mut(off..end) {
        av_wb32(dst, v);
    }
}

fn wb32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    let mut b = [0u8; 4];
    av_wb32(&mut b, v);
    io.avio_write(&b).map(|_| ())
}

/// Yamaha SMAF muxer state (`MMFContext` write side + positions for the
/// trailer's seek-back patches).
#[derive(Debug, Default)]
pub struct MmfMuxer {
    atrpos: i64,
    atsqpos: i64,
    awapos: i64,
    stereo: i32,
    sample_rate: i32,
    /// `AVFormatContext.strict_std_compliance` has no home in the shared
    /// context; 0 = `FF_COMPLIANCE_NORMAL`, -2 = experimental (stereo).
    pub strict_std_compliance: i32,
}

impl MmfMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `mmf_write_trailer` seek-back updates, applied to the finished output
    /// buffer: `Awa` size, `ATR` size (upstream patches it to
    /// `file_end - atrpos`, not the track-chunk length!), `MMMD` file size and
    /// the `Atsq` "play wav / nop / end of sequence" bytes.
    pub fn patch(&self, buf: &mut [u8]) {
        let pos = buf.len() as i64;
        if self.awapos >= 4 && self.awapos <= pos {
            write_be32_at(buf, (self.awapos - 4) as usize, (pos - self.awapos) as u32);
        }
        if self.atrpos >= 4 && self.atrpos <= pos {
            write_be32_at(buf, (self.atrpos - 4) as usize, (pos - self.atrpos) as u32);
        }
        if pos >= 8 {
            write_be32_at(buf, 4, (pos - 8) as u32);
        }
        if self.sample_rate > 0 && self.atsqpos >= 0 {
            let size = pos - self.awapos;
            let gatetime = (size * 500 / i64::from(self.sample_rate)) as i32;
            let mut seq = Vec::with_capacity(12);
            seq.push(0); // start time
            seq.push(((self.stereo << 6) | 1) as u8); // (channel << 6) | wavenum
            put_varlength(&mut seq, gatetime); // duration
            put_varlength(&mut seq, gatetime); // nop start time
            seq.extend_from_slice(&[0xff, 0x00]); // nop
            seq.extend_from_slice(&[0, 0, 0, 0]); // end of sequence
            let off = self.atsqpos as usize;
            if let Some(dst) = buf.get_mut(off..off + seq.len()) {
                dst.copy_from_slice(&seq);
            }
        }
    }
}

impl OutputFormat for MmfMuxer {
    fn name(&self) -> &'static str {
        "mmf"
    }

    fn long_name(&self) -> &'static str {
        "Yamaha SMAF"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        let par = &ctx.streams[0].codecpar;
        // `FF_OFMT_FLAG_ONLY_DEFAULT_CODECS` check from init_muxer (the shared
        // muxer core is outside this crate): mmf only carries ADPCM Yamaha.
        if par.codec_type != AVMEDIA_TYPE_AUDIO || par.codec_id != AV_CODEC_ID_ADPCM_YAMAHA {
            return Err(-22);
        }
        let rate = mmf_rate_code(par.sample_rate);
        if rate < 0 {
            return Err(-22); // AVERROR(EINVAL): unsupported sample rate
        }
        self.stereo = i32::from(par.ch_layout.nb_channels > 1);
        if self.stereo != 0 && self.strict_std_compliance > FF_COMPLIANCE_EXPERIMENTAL {
            return Err(-22); // stereo is experimental
        }
        self.sample_rate = par.sample_rate;
        let version = if ctx.flags & flags::BITEXACT != 0 {
            "VN:Lavf,".to_string()
        } else {
            format!("VN:{LIBAVFORMAT_IDENT},")
        };

        io.avio_write(b"MMMD")?;
        wb32(io, 0)?; // file size, patched by `patch`

        // ff_start_tag("CNTI") ... end_tag_be: sizes are known up front, so
        // they are written directly (AvioWrite cannot seek back).
        io.avio_write(b"CNTI")?;
        wb32(io, 5)?;
        io.avio_write(&[0, 1, 1, 0, 0])?; // class/type/code type/status/counts

        io.avio_write(b"OPDA")?;
        wb32(io, version.len() as u32)?;
        io.avio_write(version.as_bytes())?;

        io.avio_write(b"ATR\x00")?;
        wb32(io, 0)?; // patched by `patch`
        self.atrpos = io.avio_tell();
        io.avio_write(&[0, 0])?; // format type, sequence type
        // (channel << 7) | (format << 4) | rate
        io.avio_write(&[((self.stereo << 7) | (1 << 4) | rate) as u8])?;
        io.avio_write(&[0, 2, 2])?; // wave base bit, time base d, time base g

        io.avio_write(b"Atsq")?;
        wb32(io, 16)?;
        self.atsqpos = io.avio_tell();
        io.avio_write(&[0u8; 16])?; // filled by `patch`

        io.avio_write(b"Awa\x01")?;
        wb32(io, 0)?; // patched by `patch`
        self.awapos = io.avio_tell();

        ctx.streams[0].time_base = AVRational::new(1, par.sample_rate);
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
        io.avio_flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_S16LE;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AV_NOPTS_VALUE;

    fn wb32v(v: u32) -> [u8; 4] {
        v.to_be_bytes()
    }

    /// Minimal valid MMF: MMMD + CNTI + OPDA + two tracked chunks + payload.
    fn build_mmf_chunks(
        first_tag: [u8; 4],
        first_payload: &[u8],
        second_tag: [u8; 4],
        audio: &[u8],
    ) -> Vec<u8> {
        let mut f = Vec::new();
        f.extend_from_slice(b"MMMD");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(b"CNTI");
        f.extend_from_slice(&wb32v(5));
        f.extend_from_slice(&[0, 1, 1, 0, 0]);
        f.extend_from_slice(b"OPDA");
        f.extend_from_slice(&wb32v(4));
        f.extend_from_slice(b"VN:x");
        f.extend_from_slice(&first_tag);
        f.extend_from_slice(&wb32v(first_payload.len() as u32));
        f.extend_from_slice(first_payload);
        f.extend_from_slice(&second_tag);
        f.extend_from_slice(&wb32v(audio.len() as u32));
        f.extend_from_slice(audio);
        f
    }

    /// ATR track chunk followed by `chunk` wave payload `audio`.
    fn build_mmf(params: u8, chunk: [u8; 4], audio: &[u8]) -> Vec<u8> {
        build_mmf_chunks(*b"ATR\x00", &[0, 0, params, 0, 2, 2], chunk, audio)
    }

    #[test]
    fn rates_table() {
        for (code, rate) in MMF_RATES.iter().enumerate() {
            assert_eq!(mmf_rate(code as i32), *rate);
            assert_eq!(mmf_rate_code(*rate), code as i32);
        }
        assert_eq!(mmf_rate(-1), -1);
        assert_eq!(mmf_rate(5), -1);
        assert_eq!(mmf_rate_code(48000), -1);
    }

    #[test]
    fn varlength_symbols() {
        let mut v = Vec::new();
        put_varlength(&mut v, 64);
        assert_eq!(v, [0x40]);
        v.clear();
        put_varlength(&mut v, 127);
        assert_eq!(v, [0x7f]);
        v.clear();
        put_varlength(&mut v, 128);
        assert_eq!(v, [0x80, 0x00]);
        v.clear();
        put_varlength(&mut v, 625);
        assert_eq!(v, [0x83, 0x71]);
    }

    #[test]
    fn probe_scores() {
        let f = build_mmf(0x11, *b"Awa\x01", &[1, 2, 3, 4]);
        assert_eq!(MmfDemuxer::probe_bytes(&f), 100);
        assert_eq!(MmfDemuxer::probe_bytes(b"MMMD"), 0);
        let mut bad = f.clone();
        bad[8..12].copy_from_slice(b"OPDA");
        assert_eq!(MmfDemuxer::probe_bytes(&bad), 0);
    }

    #[test]
    fn header_and_packets() {
        let audio = vec![0x5au8; 5000];
        let f = build_mmf(0x11, *b"Awa\x01", &audio);
        let mut d = MmfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.mmf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ADPCM_YAMAHA);
        assert_eq!(st.codecpar.codec_tag, 0);
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.codecpar.ch_layout.mask, layout_masks::MONO);
        assert_eq!(st.codecpar.bits_per_coded_sample, 4);
        assert_eq!(st.codecpar.block_align, 0);
        assert_eq!(st.codecpar.bit_rate, 32000);
        assert_eq!(st.time_base, AVRational::new(1, 8000));
        assert_eq!(st.start_time, AV_NOPTS_VALUE);
        assert_eq!(st.duration, AV_NOPTS_VALUE);
        assert_eq!(st.metadata.len(), 0);
        // MAX_SIZE packetization.
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data().len(), 4096);
        assert_eq!(p.pts, 0);
        assert_eq!(p.duration, 8192);
        assert_eq!(p.pos, AvioRead::avio_tell(&mut io) - 4096);
        assert_eq!(p.flags, pkt_flag::KEY);
        let p2 = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p2.data().len(), 904);
        assert_eq!(p2.pts, 8192);
        assert_eq!(p2.duration, 1808);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
        // No native seek in upstream mmf.c: the trait's no-seek default.
        assert_eq!(d.read_seek(&mut ctx, &mut io, 0, false).unwrap_err(), -22);
    }

    #[test]
    fn all_rate_codes_in_header() {
        // The two raw fixtures cover rate codes 1, 2 and 4; the table itself is
        // exercised for every SMAF rate here.
        for (code, rate) in MMF_RATES.iter().enumerate() {
            let code = u8::try_from(code).unwrap();
            let f = build_mmf(0x10 | code, *b"Awa\x01", &[0u8; 8]);
            let mut d = MmfDemuxer::new();
            let mut ctx = AVFormatContext::new("t.mmf");
            let mut io = MemoryIo::from_slice(&f);
            d.read_header(&mut ctx, &mut io).unwrap();
            assert_eq!(ctx.streams[0].codecpar.sample_rate, *rate);
            assert_eq!(ctx.streams[0].time_base, AVRational::new(1, *rate));
            assert_eq!(ctx.streams[0].codecpar.bit_rate, i64::from(*rate) * 4);
        }
    }

    #[test]
    fn stereo_header() {
        let f = build_mmf(0x91, *b"Awa\x01", &[0u8; 8]);
        let mut d = MmfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.mmf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.ch_layout.nb_channels, 2);
        assert_eq!(st.codecpar.ch_layout.mask, layout_masks::STEREO);
        assert_eq!(st.codecpar.bit_rate, 32000); // sample_rate * 4, not * channels
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.duration, 8); // 8 bytes * 8 / (4 bits * 2 ch)
    }

    #[test]
    fn header_errors() {
        // MIDI-like MTR chunk where ATR is expected.
        let f = build_mmf_chunks(*b"MTR\x00", &[], *b"Awa\x01", &[]);
        let mut d = MmfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.mmf");
        let mut io = MemoryIo::from_slice(&f);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_PATCHWELCOME);

        // Unknown chunk where ATR is expected.
        let f = build_mmf_chunks(*b"XXXX", &[], *b"Awa\x01", &[]);
        let mut io = MemoryIo::from_slice(&f);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_PATCHWELCOME);

        // Invalid rate code (5).
        let f = build_mmf(0x15, *b"Awa\x01", &[]);
        let mut io = MemoryIo::from_slice(&f);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);

        // Awa missing after ATR.
        let f = build_mmf(0x11, *b"BLAH", &[]);
        let mut io = MemoryIo::from_slice(&f);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);

        // Wrong magic.
        let mut io = MemoryIo::from_slice(b"XXXX\0\0\0\0CNTI");
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn skipped_chunks_and_partial_tail() {
        // Atsq + AspI are skipped before Awa; data_end exceeds the real data
        // so the final packet is short.
        let mut f = Vec::new();
        f.extend_from_slice(b"MMMD");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(b"CNTI");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(b"OPDA");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(b"ATR\x00");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(&[0, 0, 0x11, 0, 2, 2]);
        f.extend_from_slice(b"Atsq");
        f.extend_from_slice(&wb32v(16));
        f.extend_from_slice(&[0u8; 16]);
        f.extend_from_slice(b"AspI");
        f.extend_from_slice(&wb32v(3));
        f.extend_from_slice(&[9, 9, 9]);
        f.extend_from_slice(b"Awa\x01");
        f.extend_from_slice(&wb32v(100)); // claims 100 bytes
        f.extend_from_slice(&[7u8; 10]); // only 10 present
        let mut d = MmfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.mmf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[7u8; 10]);
        assert_eq!(p.duration, 20);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    fn mux_ctx(codec_id: i32, rate: i32, channels: i32) -> AVFormatContext {
        let mut ctx = AVFormatContext::new("o.mmf");
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, codec_id);
        st.codecpar.sample_rate = rate;
        st.codecpar.ch_layout = default_channel_layout(channels);
        ctx
    }

    #[test]
    fn mux_header_layout_and_patch() {
        let mut mux = MmfMuxer::new();
        let mut ctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, 8000, 1);
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 8000));
        let audio = vec![0x11u8; 1024];
        mux.write_packet(&mut ctx, &mut io, &AVPacket::new(&audio)).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        mux.patch(&mut bytes);
        assert_eq!(&bytes[0..4], b"MMMD");
        assert_eq!(u32::from_be_bytes(bytes[4..8].try_into().unwrap()), bytes.len() as u32 - 8);
        assert_eq!(&bytes[8..12], b"CNTI");
        assert_eq!(u32::from_be_bytes(bytes[12..16].try_into().unwrap()), 5);
        assert_eq!(&bytes[16..21], &[0, 1, 1, 0, 0]);
        assert_eq!(&bytes[21..25], b"OPDA");
        assert_eq!(&bytes[25..29], &wb32v(17));
        assert_eq!(&bytes[29..46], b"VN:Lavf63.16.100,");
        assert_eq!(&bytes[46..50], b"ATR\0");
        // ATR size patched to file_end - atrpos (upstream quirk).
        let atrpos = 54;
        assert_eq!(
            u32::from_be_bytes(bytes[50..54].try_into().unwrap()) as usize,
            bytes.len() - atrpos
        );
        assert_eq!(&bytes[54..60], &[0, 0, 0x11, 0, 2, 2]);
        assert_eq!(&bytes[60..64], b"Atsq");
        assert_eq!(&bytes[64..68], &wb32v(16));
        // Atsq: start 0, wavenum 1, gatetime = 1024*500/8000 = 64 twice, nop,
        // end of sequence, then zero padding.
        assert_eq!(&bytes[68..78], &[0, 1, 64, 64, 0xff, 0x00, 0, 0, 0, 0]);
        assert_eq!(&bytes[78..84], &[0u8; 6]);
        assert_eq!(&bytes[84..88], b"Awa\x01");
        assert_eq!(u32::from_be_bytes(bytes[88..92].try_into().unwrap()), 1024);
        assert_eq!(&bytes[92..], &audio);
    }

    #[test]
    fn mux_rate_and_stereo_checks() {
        let mut io = MemoryIo::new_writable();
        // Unsupported codec.
        let mut mux = MmfMuxer::new();
        let mut ctx = mux_ctx(AV_CODEC_ID_PCM_S16LE, 8000, 1);
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);
        // Unsupported rate.
        let mut ctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, 16000, 1);
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);
        // Stereo is experimental.
        let mut ctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, 8000, 2);
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);
        mux.strict_std_compliance = FF_COMPLIANCE_EXPERIMENTAL;
        mux.write_header(&mut ctx, &mut io).unwrap();
        // The channel bit is set in the ATR params byte.
        let bytes = io.into_bytes();
        assert_eq!(bytes[54 + 2], 0x91);
    }

    #[test]
    fn mux_bitexact_version() {
        let mut mux = MmfMuxer::new();
        let mut ctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, 8000, 1);
        ctx.flags |= flags::BITEXACT;
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let bytes = io.into_bytes();
        assert_eq!(&bytes[21..25], b"OPDA");
        assert_eq!(&bytes[25..29], &wb32v(8));
        assert_eq!(&bytes[29..37], b"VN:Lavf,");
    }

    #[test]
    fn patch_empty_buffer_is_safe() {
        let mux = MmfMuxer::new();
        let mut empty: [u8; 0] = [];
        mux.patch(&mut empty);
        let mut tiny = [0u8; 3];
        mux.patch(&mut tiny);
    }
}
