//! Megalux Frame demuxer - port of `libavformat/frmdec.c` (`ff_frm_demuxer`),
//! `FFmpeg` release/9.1.
//!
//! Header:
//!
//! ```text
//! [0..3)   "FRM"
//! [3]      pixel format tag + 1 (1 RGB555, 2 RGB0, 3 RGB24, 4 BGR0, 5 BGRA)
//! [4..6)   width (LE16)
//! [6..8)   height (LE16)
//! ```
//!
//! Exactly one packet is emitted: `av_image_get_buffer_size(format, w, h, 1)`
//! bytes. For BGRA the alpha byte of every pixel is complemented in place.
//! There is no FRM muxer in `FFmpeg` 9.1: fixtures are crafted from the header
//! logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_RAWVIDEO, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::imgutils::av_image_get_buffer_size;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_BGRA, AV_PIX_FMT_RGB24, AV_PIX_FMT_RGB555};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket};

/// `AV_PIX_FMT_RGB0` (pixfmt.h; not re-exported by `rustmpeg-util`).
const AV_PIX_FMT_RGB0: i32 = 119;
/// `AV_PIX_FMT_BGR0` (pixfmt.h).
const AV_PIX_FMT_BGR0: i32 = 121;

/// `frm_pix_fmt_tags[]` (libavformat/frmdec.c).
const FRM_PIX_FMT_TAGS: [i32; 5] = [
    AV_PIX_FMT_RGB555,
    AV_PIX_FMT_RGB0,
    AV_PIX_FMT_RGB24,
    AV_PIX_FMT_BGR0,
    AV_PIX_FMT_BGRA,
];

/// `AVPROBE_SCORE_MAX / 4`.
const AVPROBE_SCORE_FRM: i32 = 100 / 4;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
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

/// `frm_read_probe`: "FRM" plus non-zero dimensions (needs > 8 bytes).
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if data.len() > 8
        && b(0) == b'F'
        && b(1) == b'R'
        && b(2) == b'M'
        && u16::from_le_bytes([b(4), b(5)]) != 0
        && u16::from_le_bytes([b(6), b(7)]) != 0
    {
        return AVPROBE_SCORE_FRM;
    }
    0
}

/// Megalux Frame demuxer (`ff_frm_demuxer`).
#[derive(Debug, Default)]
pub struct FrmDemuxer {
    count: i32,
}

impl FrmDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for FrmDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "frm"
    }

    fn long_name(&self) -> &'static str {
        "Megalux Frame"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
        avio_skip(io, 3);

        let idx = avio_r8(io).wrapping_sub(1) as usize;
        if idx >= FRM_PIX_FMT_TAGS.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.format = FRM_PIX_FMT_TAGS[idx];

        st.codecpar.codec_tag = 0;
        st.codecpar.width = avio_rl16(io) as i32;
        st.codecpar.height = avio_rl16(io) as i32;

        ctx.format_name = "frm".to_string();
        ctx.format_long_name = "Megalux Frame".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.count != 0 {
            return Err(AVERROR_EOF);
        }
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let format = st.codecpar.format;
        // C keeps the result in an int: cast back after the i64 helper.
        let packet_size = av_image_get_buffer_size(format, st.codecpar.width, st.codecpar.height, 1)
            .map_err(|e| e.code())? as i32;
        if packet_size < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut pkt = crate::pcm::av_get_packet(io, packet_size)?;

        if format == AV_PIX_FMT_BGRA {
            let data = pkt.make_writable();
            let mut i = 3;
            while i < data.len() {
                // C: i + 1 <= pkt->size
                data[i] = 0xFF - data[i];
                i += 4;
            }
        }

        pkt.stream_index = 0;
        self.count += 1;
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn file(idx: u8, w: u16, h: u16, payload: &[u8]) -> Vec<u8> {
        let mut v = b"FRM".to_vec();
        v.push(idx);
        v.extend_from_slice(&w.to_le_bytes());
        v.extend_from_slice(&h.to_le_bytes());
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn probe_heuristics() {
        assert_eq!(probe_bytes(&file(1, 16, 8, &[0; 512])), 25);
        assert_eq!(probe_bytes(&file(1, 0, 8, &[0; 8])), 0);
        assert_eq!(probe_bytes(&file(1, 16, 0, &[0; 8])), 0);
        assert_eq!(probe_bytes(b"FRM\x01\x10\x00\x08\x00"), 0); // exactly 8 bytes
        assert_eq!(probe_bytes(b"FRN\x01\x10\x00\x08\x00\x00"), 0);
        assert_eq!(probe_bytes(&[]), 0);
    }

    #[test]
    fn bgra_alpha_is_complemented() {
        let payload = [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80];
        let mut demux = FrmDemuxer::new();
        let mut ctx = AVFormatContext::new("frm_bgra");
        let mut io = MemoryIo::from_slice(&file(5, 2, 1, &payload));
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].codecpar.format, AV_PIX_FMT_BGRA);
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(
            pkt.data(),
            &[0x10, 0x20, 0x30, 0xBF, 0x50, 0x60, 0x70, 0x7F]
        );
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }

    #[test]
    fn bad_pixel_tag() {
        let mut demux = FrmDemuxer::new();
        let mut ctx = AVFormatContext::new("frm_bad");
        let mut io = MemoryIo::from_slice(&file(0, 2, 2, &[0; 16]));
        assert_eq!(
            demux.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        let mut demux = FrmDemuxer::new();
        let mut ctx = AVFormatContext::new("frm_bad");
        let mut io = MemoryIo::from_slice(&file(6, 2, 2, &[0; 16]));
        assert_eq!(
            demux.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }
}
