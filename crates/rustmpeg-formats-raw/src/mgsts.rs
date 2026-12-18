//! Metal Gear Solid: The Twin Snakes demuxer - port of
//! `libavformat/mgsts.c` (`ff_mgsts_demuxer`, FFmpeg release/9.1).
//!
//! Header (big-endian u32 fields):
//!
//! ```text
//! 0    u32 0x000E       \
//! 4    u32 chunk size   >  must be 0x0050 and 0x0034 at +12 to probe
//! 8    u32 unknown      /
//! 12   u32 0x0034
//! 16   12 bytes unknown
//! 28   u32 frame count (stream nb_frames and duration)
//! 32   u32 fps as IEEE-754 f32 bits
//! 36   u32 width
//! 40   u32 height
//! 44   12 bytes unknown
//! 56   u32 codec tag (read big-endian, then looked up in `ff_codec_bmp_tags`)
//! 60   20 bytes unknown
//! ```
//!
//! Packets are chunks of `[4 zero][u32 chunk_size][4 zero][u32 payload_size]`
//! followed by the payload; the demuxer reports the payload with
//! `pos = chunk start` and `duration = 1`.
//!
//! Traps documented from the C source:
//! * the codec tag is read with `avio_rb32` while `ff_codec_bmp_tags` keys are
//!   little-endian `MKTAG`s, so a Cinepak file stores `"divc"` to resolve to
//!   `AV_CODEC_ID_CINEPAK` (the case-insensitive fallback in
//!   `ff_codec_get_id` can only match the byte-reversed spelling);
//! * `payload_size` and `chunk_size` are unsigned, so the size check and the
//!   trailing skip wrap modulo 2^32 exactly like C;
//! * `need_parsing = AVSTREAM_PARSE_HEADERS` is a `demux.c` consumer concern
//!   that the local `InputFormat` trait does not model.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_d2q, av_reduce, mktag,
};

use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `av_int2float` (intfloat.h): reinterpret the bits as an IEEE-754 float.
fn int2float(v: u32) -> f64 {
    f64::from(f32::from_bits(v))
}

/// `avpriv_set_pts_info(st, wrap, num, den)`: the reduced time base, or the
/// stream default when the reduction is not a valid rational.
///
/// `num`/`den` come from `unsigned int` arguments in C, so negative
/// `AVRational` fields are zero-extended before the call.
fn set_pts_info(current: AVRational, num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        current
    }
}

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

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
}

/// `avio_skip`: seek forward when possible, else read and discard.
///
/// C's `avio_seek(SEEK_CUR)` cannot move past EOF: the buffered seek fills to
/// EOF, sets `eof_reached` and fails. The local `AvioRead` seek is unbounded,
/// so when the target is past the end the read-and-discard path is used
/// instead, which reproduces the C outcome (position at EOF + sticky flag).
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    let size = io.avio_size();
    let seek_ok = offset <= 0 || size < 0 || io.avio_tell().saturating_add(offset) <= size;
    if seek_ok && io.avio_seek(offset, 1).is_ok() {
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

/// `AVIOContext` wrapper reproducing C's `eof_reached` semantics: `avio_feof`
/// is false until a read actually returns EOF (the local
/// `MemoryIo::avio_eof` instead reports `pos >= size`, which would return EOF
/// one iteration early at an exact end of file). The flag persists across
/// `read_packet` calls like the `AVIOContext` field, and a successful seek
/// clears it, like `avio_seek`.
struct EofTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
}

impl AvioRead for EofTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read(buf);
        // C's fill_buffer sets eof_reached on a short read as well.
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
        // `avio_feof()`: C's sticky eof_reached flag.
        *self.eof
    }
}

/// `ff_toupper4`: uppercase each FourCC byte (ASCII tolower/toupper range).
fn toupper4(tag: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..4 {
        let c = ((tag >> (8 * i)) & 0xFF) as u8;
        let up = c.to_ascii_uppercase();
        out |= u32::from(up) << (8 * i);
    }
    out
}

/// The `ff_codec_bmp_tags` subset relevant to this demuxer (riff.c). The full
/// upstream table has ~400 entries; unknown tags stay `AV_CODEC_ID_NONE`,
/// exactly like `ff_codec_get_id` for tags outside this subset.
pub const BMP_TAGS: &[(u32, i32)] = &[
    (mktag(b'H', b'2', b'6', b'4') as u32, AV_CODEC_ID_H264),
    (mktag(b'H', b'2', b'6', b'3') as u32, AV_CODEC_ID_H263),
    (mktag(b'M', b'J', b'P', b'G') as u32, AV_CODEC_ID_MJPEG),
    (mktag(b'm', b'j', b'p', b'g') as u32, AV_CODEC_ID_MJPEG),
    (mktag(b'j', b'p', b'e', b'g') as u32, AV_CODEC_ID_MJPEG),
    (mktag(b'D', b'I', b'V', b'X') as u32, AV_CODEC_ID_MPEG4),
    (mktag(b'X', b'V', b'I', b'D') as u32, AV_CODEC_ID_MPEG4),
    (mktag(b'm', b'p', b'4', b'v') as u32, AV_CODEC_ID_MPEG4),
    (mktag(b'D', b'I', b'V', b'1') as u32, AV_CODEC_ID_MPEG4),
    (mktag(b'F', b'M', b'P', b'4') as u32, AV_CODEC_ID_MPEG4),
    (mktag(b'M', b'P', b'4', b'S') as u32, AV_CODEC_ID_MPEG4),
    (mktag(b'M', b'4', b'S', b'2') as u32, AV_CODEC_ID_MPEG4),
    (mktag(b'Z', b'M', b'P', b'4') as u32, AV_CODEC_ID_MPEG4),
    (mktag(b'U', b'M', b'P', b'4') as u32, AV_CODEC_ID_MPEG4),
    (mktag(b'c', b'v', b'i', b'd') as u32, AV_CODEC_ID_CINEPAK),
    (mktag(b'M', b'S', b'V', b'C') as u32, AV_CODEC_ID_MSVIDEO1),
    (mktag(b'm', b's', b'v', b'c') as u32, AV_CODEC_ID_MSVIDEO1),
    (mktag(b'V', b'P', b'8', b'0') as u32, AV_CODEC_ID_VP8),
    (mktag(b'M', b'P', b'E', b'G') as u32, AV_CODEC_ID_MPEG1VIDEO),
    (mktag(b'm', b'p', b'g', b'1') as u32, AV_CODEC_ID_MPEG1VIDEO),
    (mktag(b'm', b'p', b'g', b'2') as u32, AV_CODEC_ID_MPEG2VIDEO),
    (mktag(b'P', b'I', b'M', b'1') as u32, AV_CODEC_ID_MPEG1VIDEO),
    (mktag(b'P', b'I', b'M', b'2') as u32, AV_CODEC_ID_MPEG2VIDEO),
    (mktag(b'D', b'V', b'S', b'D') as u32, AV_CODEC_ID_DVVIDEO),
    (mktag(b'd', b'v', b's', b'd') as u32, AV_CODEC_ID_DVVIDEO),
    (mktag(b'H', b'F', b'Y', b'U') as u32, AV_CODEC_ID_HUFFYUV),
    (mktag(b'F', b'L', b'V', b'1') as u32, AV_CODEC_ID_FLV1),
    (mktag(b'r', b'a', b'w', b' ') as u32, AV_CODEC_ID_RAWVIDEO),
];

/// `ff_codec_get_id(ff_codec_bmp_tags, tag)`: exact match first, then a
/// case-insensitive pass; `AV_CODEC_ID_NONE` when absent.
#[must_use]
pub fn codec_get_id(tags: &[(u32, i32)], tag: u32) -> i32 {
    for &(t, id) in tags {
        if t == tag {
            return id;
        }
    }
    let up = toupper4(tag);
    for &(t, id) in tags {
        if toupper4(t) == up {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `read_probe` (mgsts.c). The C probe buffer is zero-padded, so reads past
/// `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb32 = |off: usize| {
        (u32::from(b(off)) << 24)
            | (u32::from(b(off + 1)) << 16)
            | (u32::from(b(off + 2)) << 8)
            | u32::from(b(off + 3))
    };
    if rb32(0) != 0x000E || rb32(4) != 0x0050 || rb32(12) != 0x0034 {
        return 0;
    }
    AVPROBE_SCORE_MAX
}

/// MGSTS demuxer (`ff_mgsts_demuxer`).
#[derive(Debug, Default)]
pub struct MgstsDemuxer {
    started: bool,
    /// `AVIOContext.eof_reached` (sticky until a successful seek).
    eof: bool,
}

impl MgstsDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for MgstsDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mgsts"
    }

    fn long_name(&self) -> &'static str {
        "Metal Gear Solid: The Twin Snakes"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 4);
        let chunk_size = avio_rb32(io);
        if chunk_size != 80 {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 20);

        let st = ctx.new_stream();
        // avformat_new_stream installs the MPEG-like default for inputs.
        st.time_base = AVRational::new(1, 90000);
        st.start_time = 0;
        let frames = i64::from(avio_rb32(io));
        st.nb_frames = frames;
        st.duration = frames;
        let fps = av_d2q(int2float(avio_rb32(io)), i32::MAX);
        st.codecpar.width = avio_rb32(io) as i32;
        st.codecpar.height = avio_rb32(io) as i32;
        avio_skip(io, 12);
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_tag = avio_rb32(io);
        st.codecpar.codec_id = codec_get_id(BMP_TAGS, st.codecpar.codec_tag);
        // unsigned int arguments: negative rational fields zero-extend.
        st.time_base = set_pts_info(
            st.time_base,
            i64::from(fps.den as u32),
            i64::from(fps.num as u32),
        );
        avio_skip(io, 20);

        ctx.format_name = "mgsts".to_string();
        ctx.format_long_name = "Metal Gear Solid: The Twin Snakes".to_string();
        self.started = true;
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if !self.started || self.eof {
            return Err(AVERROR_EOF);
        }
        let mut tracked = EofTracked {
            io,
            eof: &mut self.eof,
        };

        avio_skip(&mut tracked, 4);
        let chunk_size = avio_rb32(&mut tracked);
        avio_skip(&mut tracked, 4);
        let payload_size = avio_rb32(&mut tracked);

        // u32 arithmetic wraps in C.
        if chunk_size < payload_size.wrapping_add(16) {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut pkt = av_get_packet(&mut tracked, payload_size as i32)?;
        pkt.pos -= 16;
        pkt.duration = 1;
        let ret = pkt.size() as u32;
        avio_skip(
            &mut tracked,
            i64::from(chunk_size.wrapping_sub(ret.wrapping_add(16))),
        );
        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
