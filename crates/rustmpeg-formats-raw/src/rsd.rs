//! GameCube RSD demuxer - port of `libavformat/rsd.c` (`ff_rsd_demuxer`,
//! FFmpeg release/9.1).
//!
//! Header layout (little-endian):
//!
//! ```text
//! [0..3)   "RSD"
//! [3]      version digit '2'..'6'
//! [4..8)   codec tag ("VAG ", "GADP", "WADP", "RADP", "XADP", "PCMB",
//!          "PCM ", "XMA ")
//! [8..12)  channels
//! [12..16) bit depth (skipped)
//! [16..20) sample rate
//! [20..24) unknown (skipped)
//! [24..)   codec-specific fields
//! ```
//!
//! Codec-specific handling: ADPCM-THP skips to 0x1A4 and reads one 32-byte
//! coefficient table per channel (8 bytes skipped between tables); GADP takes
//! a data offset and 32 bytes of extradata; XADP (version 2), PCM (version !=
//! 4) and GADP read a data offset; XMA2 has a 2048-byte block and a duration
//! field at the data offset.
//!
//! There is no RSD muxer in FFmpeg 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, probe_score};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, av_reduce, mktag,
};

use crate::pcm::{av_get_packet, exact_bits_per_sample};

/// `AVERROR(ENOMEM)` is never hit for the small extradata sizes here.
const AVPROBE_SCORE_MAX_DIV_8: i32 = probe_score::MAX / 8;

/// `ff_codec_get_id` (libavformat/utils.c): exact tag match, then a
/// case-insensitive second pass.
#[must_use]
pub fn codec_get_id(tags: &[(u32, i32)], tag: u32) -> i32 {
    for &(t, id) in tags {
        if tag == t {
            return id;
        }
    }
    let upper = |v: u32| {
        let mut out = 0u32;
        for i in 0..4 {
            let c = ((v >> (8 * i)) & 0xFF) as u8;
            out |= u32::from(c.to_ascii_uppercase()) << (8 * i);
        }
        out
    };
    for &(t, id) in tags {
        if upper(tag) == upper(t) {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// RSD codec tag table (`rsd_tags`).
pub const RSD_TAGS: &[(u32, i32)] = &[
    (mktag(b'V', b'A', b'G', b' ') as u32, AV_CODEC_ID_ADPCM_PSX),
    (
        mktag(b'G', b'A', b'D', b'P') as u32,
        AV_CODEC_ID_ADPCM_THP_LE,
    ),
    (mktag(b'W', b'A', b'D', b'P') as u32, AV_CODEC_ID_ADPCM_THP),
    (
        mktag(b'R', b'A', b'D', b'P') as u32,
        AV_CODEC_ID_ADPCM_IMA_RAD,
    ),
    (
        mktag(b'X', b'A', b'D', b'P') as u32,
        AV_CODEC_ID_ADPCM_IMA_WAV,
    ),
    (mktag(b'P', b'C', b'M', b'B') as u32, AV_CODEC_ID_PCM_S16BE),
    (mktag(b'P', b'C', b'M', b' ') as u32, AV_CODEC_ID_PCM_S16LE),
    (mktag(b'X', b'M', b'A', b' ') as u32, AV_CODEC_ID_XMA2),
];

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let b0 = avio_r8(io);
    let b1 = avio_r8(io);
    let b2 = avio_r8(io);
    let b3 = avio_r8(io);
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let b0 = avio_r8(io);
    let b1 = avio_r8(io);
    let b2 = avio_r8(io);
    let b3 = avio_r8(io);
    (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
}

/// `avio_skip`: seek when possible, otherwise read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

/// `ffio_read_size`: full read or AVERROR_INVALIDDATA (EOF is masked).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => return Err(e),
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `ff_get_extradata`: allocate then read exactly `size` bytes.
fn get_extradata(io: &mut dyn AvioRead, size: usize) -> Result<Vec<u8>, i32> {
    let mut data = vec![0u8; size];
    ffio_read_size(io, &mut data)?;
    Ok(data)
}

/// `avpriv_set_pts_info(st, wrap, num, den)` with a 64-bit wrap.
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `AVIOContext` wrapper reproducing C's sticky `eof_reached` flag (the
/// local `MemoryIo::avio_eof` is a position test and would report EOF one
/// iteration early). A successful seek clears it.
struct EofTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
}

impl AvioRead for EofTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read(buf);
        if matches!(ret, Ok(n) if n < buf.len()) {
            *self.eof = true;
        }
        ret
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read_line(buf);
        if matches!(ret, Ok(0)) {
            *self.eof = true;
        }
        ret
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let ret = self.io.avio_seek(offset, whence);
        if ret.is_ok() {
            *self.eof = false;
        }
        ret
    }

    fn avio_tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    fn avio_size(&self) -> i64 {
        self.io.avio_size()
    }

    fn avio_eof(&self) -> bool {
        *self.eof
    }
}

/// `rsd_probe`: "RSD" + version digit 2..6, with two sanity checks that only
/// lower the score.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| {
        u32::from(b(off))
            | (u32::from(b(off + 1)) << 8)
            | (u32::from(b(off + 2)) << 16)
            | (u32::from(b(off + 3)) << 24)
    };
    if b(0) != b'R' || b(1) != b'S' || b(2) != b'D' || !(b'2'..=b'6').contains(&b(3)) {
        return 0;
    }
    if rl32(8) > 256 || rl32(8) == 0 {
        return AVPROBE_SCORE_MAX_DIV_8;
    }
    if rl32(16) > 8 * 48000 || rl32(16) == 0 {
        return AVPROBE_SCORE_MAX_DIV_8;
    }
    probe_score::MAX
}

/// `av_get_audio_frame_duration2` subset reachable from RSD codecs.
fn audio_frame_duration2(
    par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
    frame_bytes: i32,
) -> i32 {
    let ch = par.ch_layout.nb_channels;
    let ba = par.block_align;
    let framecount = if ba > 0 && frame_bytes / ba > 0 {
        frame_bytes / ba
    } else {
        1
    };
    let mut bps = exact_bits_per_sample(par.codec_id);
    if bps > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps < 32768 {
        return ((i64::from(frame_bytes) * 8) / (i64::from(bps) * i64::from(ch))) as i32;
    }
    bps = par.bits_per_coded_sample;

    if frame_bytes > 0 && ch > 0 && ch < i32::MAX / 16 {
        match par.codec_id {
            AV_CODEC_ID_ADPCM_PSX | AV_CODEC_ID_ADPCM_DTK => {
                let fb = frame_bytes / (16 * ch);
                if fb > i32::MAX / 28 {
                    return 0;
                }
                return fb.wrapping_mul(28);
            }
            AV_CODEC_ID_ADPCM_THP | AV_CODEC_ID_ADPCM_THP_LE => {
                if !par.extradata.is_empty() {
                    return (i64::from(frame_bytes) * 14 / (8 * i64::from(ch))) as i32;
                }
            }
            _ => {}
        }

        if ba > 0 {
            let blocks = frame_bytes / ba;
            let mut tmp: i64 = 0;
            match par.codec_id {
                AV_CODEC_ID_ADPCM_IMA_WAV => {
                    if bps < 2 || bps > 5 {
                        return 0;
                    }
                    tmp =
                        i64::from(blocks) * (1 + i64::from(ba - 4 * ch) / i64::from(bps * ch) * 8);
                }
                AV_CODEC_ID_ADPCM_IMA_RAD => {
                    tmp = i64::from(blocks) * (i64::from(ba - 4 * ch) * 2 / i64::from(ch));
                }
                _ => {}
            }
            if tmp != 0 {
                if tmp != i64::from(tmp as i32) {
                    return 0;
                }
                return tmp as i32;
            }
        }
        let _ = framecount;
    }

    if par.frame_size > 1 && frame_bytes != 0 {
        return par.frame_size;
    }
    0
}

/// RSD demuxer (`ff_rsd_demuxer`).
#[derive(Debug, Default)]
pub struct RsdDemuxer {
    codec_tag: u32,
    codec_id: i32,
    channels: i32,
    block_align: i32,
    time_base: AVRational,
    /// C `AVIOContext.eof_reached` state.
    eof: bool,
}

impl RsdDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for RsdDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "rsd"
    }

    fn long_name(&self) -> &'static str {
        "GameCube RSD"
    }

    #[allow(clippy::too_many_lines)] // mirrors the upstream codec switch
    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut tracked = EofTracked {
            io,
            eof: &mut self.eof,
        };
        let io = &mut tracked;

        let st = ctx.new_stream();

        avio_skip(io, 3); // "RSD"
        let version = avio_r8(io) as i32 - i32::from(b'0');

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_tag = avio_rl32(io);
        st.codecpar.codec_id = codec_get_id(RSD_TAGS, st.codecpar.codec_tag);
        if st.codecpar.codec_id == AV_CODEC_ID_NONE {
            if st.codecpar.codec_tag == mktag(b'O', b'G', b'G', b' ') as u32 {
                return Err(AVERROR_PATCHWELCOME);
            }
            return Err(AVERROR_INVALIDDATA);
        }
        let codec_id = st.codecpar.codec_id;
        let codec_tag = st.codecpar.codec_tag;

        st.codecpar.ch_layout.nb_channels = avio_rl32(io) as i32;
        if st.codecpar.ch_layout.nb_channels <= 0
            || st.codecpar.ch_layout.nb_channels > i32::MAX / 36
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let channels = st.codecpar.ch_layout.nb_channels;

        avio_skip(io, 4); // Bit depth
        st.codecpar.sample_rate = avio_rl32(io) as i32;
        if st.codecpar.sample_rate == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let sample_rate = st.codecpar.sample_rate;

        avio_skip(io, 4); // Unknown

        let mut start: i32 = 0x800;
        match codec_id {
            AV_CODEC_ID_XMA2 => {
                st.codecpar.block_align = 2048;
                st.codecpar.extradata = vec![0u8; 34];
            }
            AV_CODEC_ID_ADPCM_PSX => {
                st.codecpar.block_align = 16 * channels;
            }
            AV_CODEC_ID_ADPCM_IMA_RAD => {
                st.codecpar.block_align = 20 * channels;
            }
            AV_CODEC_ID_ADPCM_IMA_WAV => {
                if version == 2 {
                    start = avio_rl32(io) as i32;
                }
                st.codecpar.bits_per_coded_sample = 4;
                st.codecpar.block_align = 36 * channels;
            }
            AV_CODEC_ID_ADPCM_THP_LE => {
                start = avio_rl32(io) as i32;
                st.codecpar.extradata = get_extradata(io, 32)?;
            }
            AV_CODEC_ID_ADPCM_THP => {
                st.codecpar.block_align = 8 * channels;
                let pos = io.avio_tell();
                avio_skip(io, 0x1A4 - pos);
                let mut extradata = vec![0u8; 32 * channels as usize];
                for i in 0..channels as usize {
                    ffio_read_size(io, &mut extradata[i * 32..i * 32 + 32])?;
                    avio_skip(io, 8);
                }
                st.codecpar.extradata = extradata;
            }
            AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE => {
                if version != 4 {
                    start = avio_rl32(io) as i32;
                }
            }
            _ => {}
        }
        if start < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if io.avio_size() >= 0 {
            let remaining = io.avio_size();
            if remaining >= i64::from(start) && remaining - i64::from(start) <= i64::from(i32::MAX)
            {
                let frame_bytes = (remaining - i64::from(start)) as i32;
                match codec_id {
                    AV_CODEC_ID_ADPCM_PSX
                    | AV_CODEC_ID_ADPCM_IMA_RAD
                    | AV_CODEC_ID_ADPCM_IMA_WAV
                    | AV_CODEC_ID_ADPCM_THP_LE => {
                        st.duration = i64::from(audio_frame_duration2(&st.codecpar, frame_bytes));
                    }
                    AV_CODEC_ID_ADPCM_THP => {
                        st.duration = (remaining - i64::from(start)) / i64::from(8 * channels) * 14;
                    }
                    AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE => {
                        st.duration = (remaining - i64::from(start)) / 2 / i64::from(channels);
                    }
                    _ => {}
                }
            }
        }

        let pos = io.avio_tell();
        avio_skip(io, i64::from(start) - pos);
        if codec_id == AV_CODEC_ID_XMA2 {
            let a = avio_rb32(io);
            let b = avio_rb32(io);
            avio_skip(io, i64::from(a.wrapping_add(b)));
            st.duration = i64::from(avio_rb32(io));
        }

        st.time_base = set_pts_info(1, i64::from(sample_rate));

        self.codec_tag = codec_tag;
        self.codec_id = codec_id;
        self.channels = channels;
        self.block_align = st.codecpar.block_align;
        self.time_base = st.time_base;

        ctx.format_name = "rsd".to_string();
        ctx.format_long_name = "GameCube RSD".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut tracked = EofTracked {
            io,
            eof: &mut self.eof,
        };
        let io = &mut tracked;

        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }

        let pos = io.avio_tell();
        let mut pkt = if self.codec_id == AV_CODEC_ID_ADPCM_IMA_RAD
            || self.codec_id == AV_CODEC_ID_ADPCM_PSX
            || self.codec_id == AV_CODEC_ID_ADPCM_IMA_WAV
            || self.codec_id == AV_CODEC_ID_XMA2
        {
            av_get_packet(io, self.block_align)?
        } else if self.codec_tag == mktag(b'W', b'A', b'D', b'P') as u32 && self.channels > 1 {
            let mut data = vec![0u8; self.block_align as usize];
            for i in 0..4 {
                for ch in 0..self.channels {
                    data[ch as usize * 8 + i * 2] = avio_r8(io) as u8;
                    data[ch as usize * 8 + i * 2 + 1] = avio_r8(io) as u8;
                }
            }
            AVPacket::new(&data)
        } else {
            av_get_packet(io, 1024)?
        };

        if self.codec_id == AV_CODEC_ID_XMA2 && pkt.size() >= 1 {
            pkt.duration = i64::from(pkt.data()[0] >> 2) * 512;
        }
        pkt.pos = pos;
        pkt.stream_index = 0;
        pkt.time_base = self.time_base;
        Ok(pkt)
    }
}
