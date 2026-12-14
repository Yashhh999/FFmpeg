//! AVI muxer — port of `avi_write_header` / `avi_write_packet` /
//! `avi_write_trailer` / `avi_write_idx1` (avienc.c) plus the core
//! paths of `ff_put_bmp_header` and `ff_put_wav_header` (riffenc.c)
//! for rawvideo (BI_RGB `BITMAPINFOHEADER`) and PCM-family audio.
//!
//! The `AvioWrite` trait has no seek, so the header is rendered into a
//! scratch buffer, packets/`idx1` are streamed linearly, and the
//! placeholder sizes/counters are patched into the finished buffer by
//! [`finish_buffer`] (the same pattern as the MP4 muxer in this
//! codebase; upstream patches them by seeking). `movi` list and
//! `idx1` offsets are relative to the `movi` fourcc, as upstream.

use crate::demux::{bmp_codec_get_id, bmp_codec_get_tag, wav_codec_get_tag};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, OutputFormat};
use rustmpeg_util::{AVPacket, av_gcd, pkt_flag};
use std::borrow::Cow;

const AVIF_HASINDEX: u32 = 0x10;
const AVIF_ISINTERLEAVED: u32 = 0x100;
const AVIF_TRUSTCKTYPE: u32 = 0x800;

fn w16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn w32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn patch_u32(buf: &mut [u8], pos: i64, v: u32) {
    if pos > 0 {
        let p = pos as usize;
        if p + 4 <= buf.len() {
            buf[p..p + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// `avi_stream2fourcc` (avienc.c).
pub fn stream2fourcc(index: usize, codec_type: i32) -> [u8; 4] {
    let mut tag = [0u8; 4];
    tag[0] = b'0' + ((index / 10) % 10) as u8;
    tag[1] = b'0' + (index % 10) as u8;
    match codec_type {
        AVMEDIA_TYPE_VIDEO => {
            tag[2] = b'd';
            tag[3] = b'c';
        }
        AVMEDIA_TYPE_SUBTITLE => {
            tag[2] = b's';
            tag[3] = b'b';
        }
        _ => {
            tag[2] = b'w';
            tag[3] = b'b';
        }
    }
    tag
}

fn is_pcm_codec(codec_id: i32) -> bool {
    matches!(
        codec_id,
        AV_CODEC_ID_PCM_S16LE
            | AV_CODEC_ID_PCM_S16BE
            | AV_CODEC_ID_PCM_U16LE
            | AV_CODEC_ID_PCM_U16BE
            | AV_CODEC_ID_PCM_S8
            | AV_CODEC_ID_PCM_U8
            | AV_CODEC_ID_PCM_MULAW
            | AV_CODEC_ID_PCM_ALAW
            | AV_CODEC_ID_PCM_S32LE
            | AV_CODEC_ID_PCM_S32BE
            | AV_CODEC_ID_PCM_U32LE
            | AV_CODEC_ID_PCM_U32BE
            | AV_CODEC_ID_PCM_S24LE
            | AV_CODEC_ID_PCM_S24BE
            | AV_CODEC_ID_PCM_U24LE
            | AV_CODEC_ID_PCM_U24BE
            | AV_CODEC_ID_PCM_F32LE
            | AV_CODEC_ID_PCM_F32BE
            | AV_CODEC_ID_PCM_F64LE
            | AV_CODEC_ID_PCM_F64BE
            | AV_CODEC_ID_PCM_S64LE
            | AV_CODEC_ID_PCM_S64BE
    )
}

/// `av_get_bits_per_sample(codec_id)` subset (PCM codecs; else 0).
pub fn bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_PCM_U8 | AV_CODEC_ID_PCM_S8 | AV_CODEC_ID_PCM_MULAW | AV_CODEC_ID_PCM_ALAW => 8,
        AV_CODEC_ID_PCM_S16LE
        | AV_CODEC_ID_PCM_S16BE
        | AV_CODEC_ID_PCM_U16LE
        | AV_CODEC_ID_PCM_U16BE => 16,
        AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S24BE
        | AV_CODEC_ID_PCM_U24LE
        | AV_CODEC_ID_PCM_U24BE => 24,
        AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_U32LE
        | AV_CODEC_ID_PCM_U32BE
        | AV_CODEC_ID_PCM_F32LE
        | AV_CODEC_ID_PCM_F32BE => 32,
        AV_CODEC_ID_PCM_S64LE
        | AV_CODEC_ID_PCM_S64BE
        | AV_CODEC_ID_PCM_F64LE
        | AV_CODEC_ID_PCM_F64BE => 64,
        _ => 0,
    }
}

fn bits_for_pix_fmt(format: i32) -> i32 {
    use rustmpeg_util::pixfmt::*;
    match format {
        AV_PIX_FMT_RGB24 | AV_PIX_FMT_BGR24 => 24,
        AV_PIX_FMT_BGRA | AV_PIX_FMT_RGBA | AV_PIX_FMT_ARGB | AV_PIX_FMT_ABGR => 32,
        AV_PIX_FMT_PAL8 => 8,
        39 => 16, // AV_PIX_FMT_RGB555LE
        52 => 12, // AV_PIX_FMT_RGB444LE
        37 => 16, // AV_PIX_FMT_RGB565LE
        41 => 16, // AV_PIX_FMT_BGR565LE
        AV_PIX_FMT_YUV420P => 12,
        _ => 0,
    }
}

/// `ff_parse_specific_params` simplified for video/audio streams.
/// Returns `(scale, rate, sample_size)`.
fn parse_specific_params(st: &AVStream, par: &AVCodecParameters) -> (i64, i64, i64) {
    let sample_size = i64::from(par.block_align);
    if par.codec_id == AV_CODEC_ID_XSUB {
        return (0, 0, sample_size);
    }
    let (mut scale, mut rate): (i64, i64) = if par.codec_type == AVMEDIA_TYPE_AUDIO {
        if par.frame_size > 0 && par.sample_rate > 0 {
            (i64::from(par.frame_size), i64::from(par.sample_rate))
        } else if is_pcm_codec(par.codec_id) {
            // Upstream derives (1, sample_rate) here via block_align
            // scaling + gcd whenever the bit rate is consistent.
            (1, i64::from(par.sample_rate))
        } else {
            let s = if par.block_align != 0 {
                i64::from(par.block_align) * 8
            } else {
                8
            };
            let r = if par.bit_rate != 0 {
                par.bit_rate
            } else {
                8 * i64::from(par.sample_rate)
            };
            (s, r)
        }
    } else if par.codec_type == AVMEDIA_TYPE_VIDEO
        || par.codec_type == AVMEDIA_TYPE_DATA
        || par.codec_type == AVMEDIA_TYPE_SUBTITLE
    {
        if st.time_base.num > 0 && st.time_base.den > 0 {
            (i64::from(st.time_base.num), i64::from(st.time_base.den))
        } else if par.framerate.num > 0 && par.framerate.den > 0 {
            (i64::from(par.framerate.den), i64::from(par.framerate.num))
        } else {
            (1, 25)
        }
    } else {
        (1, 25)
    };
    if scale <= 0 {
        scale = 1;
    }
    if rate <= 0 {
        rate = 25;
    }
    let g = av_gcd(scale, rate);
    if g > 0 {
        scale /= g;
        rate /= g;
    }
    (scale, rate, sample_size)
}

/// `ff_put_bmp_header` core (BITMAPINFOHEADER + extradata/palette).
pub fn put_bmp_header(par: &AVCodecParameters, flipped_raw_rgb: bool) -> Vec<u8> {
    use rustmpeg_util::pixfmt::*;
    let flipped_extradata =
        par.extradata.len() >= 9 && &par.extradata[par.extradata.len() - 9..] == b"BottomUp";
    let keep_height = flipped_extradata || flipped_raw_rgb;
    let extra_core: &[u8] = if flipped_extradata {
        &par.extradata[..par.extradata.len() - 9]
    } else {
        &par.extradata[..]
    };
    let pal_avi = par.format == AV_PIX_FMT_PAL8
        || par.format == AV_PIX_FMT_MONOWHITE
        || par.format == AV_PIX_FMT_MONOBLACK;
    let bpp = if par.bits_per_coded_sample != 0 {
        par.bits_per_coded_sample
    } else {
        let b = bits_for_pix_fmt(par.format);
        if b != 0 { b } else { 24 }
    };
    let height_signed = if par.codec_tag != 0 || keep_height {
        par.height
    } else {
        -par.height
    };
    let mut out = Vec::new();
    w32(
        &mut out,
        40 + if pal_avi { 0 } else { extra_core.len() as u32 },
    );
    w32(&mut out, par.width as u32);
    w32(&mut out, height_signed as u32);
    w16(&mut out, 1);
    w16(&mut out, bpp as u16);
    w32(
        &mut out,
        if par.codec_id == AV_CODEC_ID_MSRLE {
            1
        } else {
            par.codec_tag
        },
    );
    let img = (i64::from(par.width) * i64::from(par.height).abs() * i64::from(bpp) + 7) / 8;
    w32(&mut out, img as u32);
    w32(&mut out, 0);
    w32(&mut out, 0);
    let clr_used = if pal_avi && par.codec_id != AV_CODEC_ID_MSRLE && bpp >= 0 && bpp < 31 {
        1u32 << bpp
    } else {
        0
    };
    w32(&mut out, clr_used);
    w32(&mut out, 0);
    if !extra_core.is_empty() {
        out.extend_from_slice(extra_core);
        if extra_core.len() & 1 != 0 {
            out.push(0);
        }
    } else if pal_avi && bpp >= 0 && bpp <= 8 {
        for i in 0..(1u32 << bpp) {
            let v: u32 = if (i == 0 && par.format == AV_PIX_FMT_MONOWHITE)
                || (i == 1 && par.format == AV_PIX_FMT_MONOBLACK)
            {
                0x00FF_FFFF
            } else {
                0
            };
            w32(&mut out, v);
        }
    }
    out
}

/// `ff_put_wav_header` core for PCM-family audio (WAVEFORMATEX).
/// Returns the payload (without the `strf` chunk tag/size).
pub fn put_wave_header(par: &AVCodecParameters) -> Result<Vec<u8>, i32> {
    let channels = par.ch_layout.nb_channels;
    let sample_rate = par.sample_rate;
    if sample_rate <= 0 || channels <= 0 {
        return Err(-22);
    }
    let mut tag = par.codec_tag;
    if tag == 0 || tag > 0xFFFF {
        tag = wav_codec_get_tag(par.codec_id);
    }
    if tag == 0 {
        return Err(-22);
    }
    let mut bps = bits_per_sample(par.codec_id);
    if matches!(
        par.codec_id,
        AV_CODEC_ID_MP2 | AV_CODEC_ID_MP3 | AV_CODEC_ID_G723_1
    ) {
        bps = 0;
    } else if bps == 0 {
        bps = if par.bits_per_coded_sample != 0 {
            par.bits_per_coded_sample
        } else {
            16
        };
    }
    let block_align: i32 = if par.block_align != 0 {
        par.block_align
    } else if bps > 0 {
        bps * channels / 8
    } else {
        1
    };
    let bytes_per_sec: i32 = if is_pcm_codec(par.codec_id) {
        sample_rate.saturating_mul(block_align)
    } else if par.bit_rate != 0 {
        (par.bit_rate / 8) as i32
    } else {
        sample_rate.saturating_mul(block_align)
    };
    let mut extra: Vec<u8> = Vec::new();
    if par.codec_id == AV_CODEC_ID_MP3 {
        extra.extend_from_slice(&1u16.to_le_bytes());
        extra.extend_from_slice(&2u32.to_le_bytes());
        extra.extend_from_slice(&1152u16.to_le_bytes());
        extra.extend_from_slice(&1u16.to_le_bytes());
        extra.extend_from_slice(&1393u16.to_le_bytes());
    } else if par.codec_id == AV_CODEC_ID_MP2 {
        extra.extend_from_slice(&2u16.to_le_bytes());
        extra.extend_from_slice(&(par.bit_rate as i32).to_le_bytes());
        extra.extend_from_slice(&(if channels == 2 { 1 } else { 8 } as u16).to_le_bytes());
        extra.extend_from_slice(&0u16.to_le_bytes());
        extra.extend_from_slice(&1u16.to_le_bytes());
        extra.extend_from_slice(&16u16.to_le_bytes());
        extra.extend_from_slice(&0u32.to_le_bytes());
        extra.extend_from_slice(&0u32.to_le_bytes());
    } else if !par.extradata.is_empty() {
        extra = par.extradata.clone();
    }
    let is_mono_or_stereo = channels == 1 || channels == 2;
    let extensible = sample_rate > 48000
        || (par.ch_layout.mask != 0 && !is_mono_or_stereo)
        || (bps > 16
            && tag != 0x0003
            && par.codec_id != AV_CODEC_ID_PCM_F32LE
            && par.codec_id != AV_CODEC_ID_PCM_F64LE);
    let mut out = Vec::new();
    w16(&mut out, if extensible { 0xFFFE } else { tag as u16 });
    w16(&mut out, channels as u16);
    w32(&mut out, sample_rate as u32);
    w32(&mut out, bytes_per_sec as u32);
    w16(&mut out, block_align as u16);
    w16(&mut out, bps as u16);
    if extensible {
        w16(&mut out, (extra.len() + 22) as u16);
        w16(&mut out, bps as u16);
        w32(&mut out, par.ch_layout.mask as u32);
        w32(&mut out, tag);
        w32(&mut out, 0x0010_0000);
        w32(&mut out, 0xAA00_0080);
        w32(&mut out, 0x719B_3800);
    } else if tag != 0x0001 || !extra.is_empty() {
        w16(&mut out, extra.len() as u16);
    }
    out.extend_from_slice(&extra);
    Ok(out)
}

/// `ff_reshuffle_raw_rgb` core: pad/truncate each row to the expected
/// 4-byte-aligned stride. Returns the input unchanged when the size
/// does not divide into whole rows (upstream returns 0 = no reshuffle).
fn reshuffle_raw_rgb(par: &AVCodecParameters, data: &[u8]) -> Vec<u8> {
    let bpc: i64 = if par.bits_per_coded_sample != 15 {
        i64::from(par.bits_per_coded_sample)
    } else {
        16
    };
    if par.height <= 0 || bpc <= 0 || par.width <= 0 {
        return data.to_vec();
    }
    let expected_stride = ((i64::from(par.width) * bpc + 31) >> 5) * 4;
    if expected_stride <= 0 {
        return data.to_vec();
    }
    let h = par.height as usize;
    if data.len() == expected_stride as usize * h {
        return data.to_vec();
    }
    if data.len() % h != 0 {
        return data.to_vec();
    }
    let stride = data.len() / h;
    let mut out = vec![0u8; expected_stride as usize * h];
    for y in 0..h {
        let src = &data[y * stride..(y + 1) * stride];
        let dst = &mut out[y * expected_stride as usize..(y + 1) * expected_stride as usize];
        let n = src.len().min(dst.len());
        dst[..n].copy_from_slice(&src[..n]);
    }
    out
}

/// One `idx1` record.
#[derive(Debug, Clone)]
pub struct AviIdxEntry {
    pub tag: [u8; 4],
    pub flags: u32,
    pub pos: u32,
    pub len: u32,
}

/// `AVIContext`/`AVIStream` mux state subset.
#[derive(Debug, Default)]
pub struct AviMuxState {
    pub riff_size_pos: i64,
    pub hdrl_size_pos: i64,
    pub movi_chunk_pos: i64,
    pub movi_size_pos: i64,
    pub movi_type_pos: i64,
    /// Set at trailer time to the `idx1` chunk position (end of movi).
    pub movi_end: i64,
    pub avih_total_frames_pos: i64,
    pub strl_size_pos: Vec<i64>,
    pub strl_end_pos: Vec<i64>,
    pub strh_length_pos: Vec<i64>,
    pub strh_sample_size: Vec<i64>,
    pub packet_counts: Vec<i64>,
    pub audio_strm_length: Vec<i64>,
    pub max_chunk: Vec<i64>,
    pub index: Vec<AviIdxEntry>,
    pub started: bool,
    pub trailer_written: bool,
}

/// AVI muxer.
#[derive(Debug, Default)]
pub struct AviMuxer {
    pub state: AviMuxState,
    /// Upstream `flipped_raw_rgb` option (default false): raw RGB
    /// bitmaps are stored bottom-up (positive BIH height).
    pub flipped_raw_rgb: bool,
}

impl AviMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl OutputFormat for AviMuxer {
    fn name(&self) -> &'static str {
        "avi"
    }

    fn long_name(&self) -> &'static str {
        "AVI (Audio Video Interleaved)"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() || ctx.streams.len() > 99 {
            return Err(-22);
        }
        let n = ctx.streams.len();
        let base = io.avio_tell();
        self.state = AviMuxState {
            strl_size_pos: vec![0; n],
            strl_end_pos: vec![0; n],
            strh_length_pos: vec![0; n],
            strh_sample_size: vec![0; n],
            packet_counts: vec![0; n],
            audio_strm_length: vec![0; n],
            max_chunk: vec![0; n],
            ..AviMuxState::default()
        };
        let st = &mut self.state;

        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"RIFF");
        st.riff_size_pos = base + out.len() as i64;
        w32(&mut out, 0);
        out.extend_from_slice(b"AVI ");
        out.extend_from_slice(b"LIST");
        st.hdrl_size_pos = base + out.len() as i64;
        w32(&mut out, 0);
        out.extend_from_slice(b"hdrl");
        out.extend_from_slice(b"avih");
        w32(&mut out, 56);

        let mut bitrate: i64 = 0;
        let mut video_idx: Option<usize> = None;
        for (i, s) in ctx.streams.iter().enumerate() {
            bitrate = (bitrate + s.codecpar.bit_rate.max(0)).min(i64::from(i32::MAX));
            if s.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                video_idx = Some(i);
            }
        }
        let micro_per_frame: u32 = match video_idx {
            Some(vi) => {
                let tb = ctx.streams[vi].time_base;
                if tb.num > 0 && tb.den > 0 {
                    (1_000_000i64 * i64::from(tb.num) / i64::from(tb.den)) as u32
                } else {
                    0
                }
            }
            None => 0,
        };
        w32(&mut out, micro_per_frame);
        w32(&mut out, (bitrate / 8) as u32);
        w32(&mut out, 0);
        w32(
            &mut out,
            AVIF_TRUSTCKTYPE | AVIF_HASINDEX | AVIF_ISINTERLEAVED,
        );
        st.avih_total_frames_pos = base + out.len() as i64;
        w32(&mut out, 0);
        w32(&mut out, 0);
        w32(&mut out, n as u32);
        w32(&mut out, 1024 * 1024);
        match video_idx {
            Some(vi) => {
                w32(&mut out, ctx.streams[vi].codecpar.width.max(0) as u32);
                w32(&mut out, ctx.streams[vi].codecpar.height.max(0) as u32);
            }
            None => {
                w32(&mut out, 0);
                w32(&mut out, 0);
            }
        }
        for _ in 0..4 {
            w32(&mut out, 0);
        }

        for si in 0..n {
            let mut par = ctx.streams[si].codecpar.clone();
            if par.codec_type == AVMEDIA_TYPE_VIDEO {
                if par.width > 65535 || par.height > 65535 {
                    return Err(-22);
                }
                if par.codec_id == AV_CODEC_ID_RAWVIDEO {
                    if par.codec_tag != 0 && bmp_codec_get_id(par.codec_tag) != AV_CODEC_ID_RAWVIDEO
                    {
                        par.codec_tag = 0;
                    }
                } else if par.codec_tag == 0 {
                    par.codec_tag = bmp_codec_get_tag(par.codec_id);
                }
                ctx.streams[si].codecpar.codec_tag = par.codec_tag;
            }
            out.extend_from_slice(b"LIST");
            st.strl_size_pos[si] = base + out.len() as i64;
            w32(&mut out, 0);
            out.extend_from_slice(b"strl");
            out.extend_from_slice(b"strh");
            w32(&mut out, 56);
            let fcc: &[u8; 4] = match par.codec_type {
                AVMEDIA_TYPE_VIDEO | AVMEDIA_TYPE_SUBTITLE => b"vids",
                AVMEDIA_TYPE_AUDIO => b"auds",
                _ => b"dats",
            };
            out.extend_from_slice(fcc);
            let handler =
                if par.codec_type == AVMEDIA_TYPE_VIDEO || par.codec_id == AV_CODEC_ID_XSUB {
                    par.codec_tag
                } else {
                    1
                };
            w32(&mut out, handler);
            w32(&mut out, 0);
            w16(&mut out, 0);
            w16(&mut out, 0);
            w32(&mut out, 0);
            let (scale, rate, ssize) = parse_specific_params(&ctx.streams[si], &par);
            st.strh_sample_size[si] = ssize;
            w32(&mut out, scale as u32);
            w32(&mut out, rate as u32);
            w32(&mut out, 0);
            st.strh_length_pos[si] = base + out.len() as i64;
            w32(&mut out, 0);
            let sugg: u32 = if par.codec_type == AVMEDIA_TYPE_VIDEO {
                1024 * 1024
            } else if par.codec_type == AVMEDIA_TYPE_AUDIO {
                12 * 1024
            } else {
                0
            };
            w32(&mut out, sugg);
            w32(&mut out, u32::MAX);
            w32(&mut out, ssize as u32);
            w32(&mut out, 0);
            w16(&mut out, par.width as u16);
            w16(&mut out, par.height as u16);

            if par.codec_type != AVMEDIA_TYPE_DATA {
                if par.codec_type == AVMEDIA_TYPE_SUBTITLE && par.codec_id != AV_CODEC_ID_XSUB {
                    return Err(-22);
                }
                let payload = match par.codec_type {
                    AVMEDIA_TYPE_AUDIO => put_wave_header(&par)?,
                    AVMEDIA_TYPE_VIDEO | AVMEDIA_TYPE_SUBTITLE => {
                        put_bmp_header(&par, self.flipped_raw_rgb)
                    }
                    _ => return Err(-22),
                };
                out.extend_from_slice(b"strf");
                w32(&mut out, payload.len() as u32);
                out.extend_from_slice(&payload);
                if payload.len() & 1 != 0 {
                    out.push(0);
                }
            }
            // strl LIST size: bytes after the size field, from `strl`.
            let size_off = (st.strl_size_pos[si] - base) as usize;
            let content_len = (out.len() - (size_off + 4)) as u32;
            patch_u32(&mut out, st.strl_size_pos[si] - base, content_len);
            st.strl_end_pos[si] = base + out.len() as i64;
        }
        // hdrl LIST size (movi follows immediately).
        let hdrl_off = (st.hdrl_size_pos - base) as usize;
        let hdrl_len = (out.len() - (hdrl_off + 4)) as u32;
        patch_u32(&mut out, st.hdrl_size_pos - base, hdrl_len);

        st.movi_chunk_pos = base + out.len() as i64;
        out.extend_from_slice(b"LIST");
        st.movi_size_pos = base + out.len() as i64;
        w32(&mut out, 0);
        st.movi_type_pos = base + out.len() as i64;
        out.extend_from_slice(b"movi");

        io.avio_write(&out)?;
        st.started = true;
        ctx.format_name = "avi".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if !self.state.started {
            return Err(-22);
        }
        if pkt.stream_index < 0 || (pkt.stream_index as usize) >= ctx.streams.len() {
            return Err(-22);
        }
        let si = pkt.stream_index as usize;
        let par = &ctx.streams[si].codecpar;
        let payload: Cow<'_, [u8]> = if par.codec_id == AV_CODEC_ID_RAWVIDEO && par.codec_tag == 0 {
            Cow::Owned(reshuffle_raw_rgb(par, pkt.data()))
        } else {
            Cow::Borrowed(pkt.data())
        };
        let tag = stream2fourcc(si, par.codec_type);
        let flags = if pkt.flags & pkt_flag::KEY != 0 {
            0x10
        } else {
            0
        };
        let chunk_pos = io.avio_tell();
        let rel = chunk_pos - self.state.movi_type_pos;
        self.state.index.push(AviIdxEntry {
            tag,
            flags,
            pos: rel as u32,
            len: payload.len() as u32,
        });
        io.avio_write(&tag)?;
        let mut sz = [0u8; 4];
        sz.copy_from_slice(&(payload.len() as u32).to_le_bytes());
        io.avio_write(&sz)?;
        io.avio_write(&payload)?;
        if payload.len() & 1 != 0 {
            io.avio_write(&[0u8])?;
        }
        self.state.packet_counts[si] += 1;
        if par.codec_type == AVMEDIA_TYPE_AUDIO {
            self.state.audio_strm_length[si] += payload.len() as i64;
        }
        if (payload.len() as i64) > self.state.max_chunk[si] {
            self.state.max_chunk[si] = payload.len() as i64;
        }
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if !self.state.started || self.state.trailer_written {
            io.avio_flush()?;
            return Ok(());
        }
        self.state.movi_end = io.avio_tell();
        io.avio_write(b"idx1")?;
        let mut sz = [0u8; 4];
        sz.copy_from_slice(&((self.state.index.len() * 16) as u32).to_le_bytes());
        io.avio_write(&sz)?;
        // Clone the index out to satisfy the borrow checker while writing.
        let index = self.state.index.clone();
        for e in &index {
            io.avio_write(&e.tag)?;
            let mut b = [0u8; 12];
            b[0..4].copy_from_slice(&e.flags.to_le_bytes());
            b[4..8].copy_from_slice(&e.pos.to_le_bytes());
            b[8..12].copy_from_slice(&e.len.to_le_bytes());
            io.avio_write(&b)?;
        }
        self.state.trailer_written = true;
        io.avio_flush()
    }
}

/// Patch placeholder sizes/counters in a finished AVI buffer produced
/// through a linear `AvioWrite` (upstream does this by seeking).
/// Must be called after `write_trailer` (which appends `idx1` and
/// records `movi_end`).
pub fn finish_buffer(buf: &mut Vec<u8>, ctx: &AVFormatContext, mux: &AviMuxer) {
    let st = &mux.state;
    if buf.len() >= 8 {
        let riff_size = (buf.len() - 8) as u32;
        patch_u32(buf, st.riff_size_pos, riff_size);
    }
    if st.hdrl_size_pos > 0 && st.movi_chunk_pos > 0 {
        let v = (st.movi_chunk_pos - (st.hdrl_size_pos + 4)).max(0) as u32;
        patch_u32(buf, st.hdrl_size_pos, v);
    }
    for si in 0..st.strl_size_pos.len() {
        let sp = st.strl_size_pos[si];
        let ep = st.strl_end_pos[si];
        if sp > 0 && ep > sp {
            patch_u32(buf, sp, (ep - (sp + 4)).max(0) as u32);
        }
    }
    if st.movi_size_pos > 0 && st.movi_end > 0 {
        patch_u32(
            buf,
            st.movi_size_pos,
            (st.movi_end - (st.movi_size_pos + 4)).max(0) as u32,
        );
    }
    // avih dwTotalFrames: max video packet count (upstream riff_id 1).
    let mut nb_frames: i64 = 0;
    for (si, s) in ctx.streams.iter().enumerate() {
        if s.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
            if let Some(c) = st.packet_counts.get(si) {
                nb_frames = nb_frames.max(*c);
            }
        }
    }
    patch_u32(buf, st.avih_total_frames_pos, nb_frames as u32);
    for si in 0..ctx.streams.len() {
        let Some(&lp) = st.strh_length_pos.get(si) else {
            continue;
        };
        if lp <= 0 {
            continue;
        }
        let ssize = st.strh_sample_size.get(si).copied().unwrap_or(0);
        let length: i64 = if ctx.streams[si].codecpar.codec_type == AVMEDIA_TYPE_VIDEO || ssize == 0
        {
            st.packet_counts.get(si).copied().unwrap_or(0)
        } else {
            st.audio_strm_length.get(si).copied().unwrap_or(0) / ssize
        };
        patch_u32(buf, lp, length as u32);
        patch_u32(
            buf,
            lp + 4,
            st.max_chunk.get(si).copied().unwrap_or(0) as u32,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::AviDemuxer;
    use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
    use rustmpeg_util::{AVERROR_EOF, AVRational};

    pub(crate) fn demo_ctx() -> (AVFormatContext, Vec<u8>, Vec<Vec<u8>>) {
        // Deterministic BGR24 frame 32x24 + second frame, PCM s16 mono.
        let mk_frame = |seed: u8| -> Vec<u8> {
            let mut v = Vec::new();
            for y in 0..24u32 {
                for x in 0..32u32 {
                    v.push((x * 7 + u32::from(seed)) as u8); // B
                    v.push((y * 11 + u32::from(seed)) as u8); // G
                    v.push(((x + y) as u8) ^ seed); // R
                }
            }
            v
        };
        let frames = vec![mk_frame(0), mk_frame(5)];
        let mk_audio = |start: i32, n: i32| -> Vec<u8> {
            let mut v = Vec::new();
            for i in 0..n {
                let s = ((start + i) * 37 % 2000 - 1000) as i16;
                v.extend_from_slice(&s.to_le_bytes());
            }
            v
        };
        let audios = vec![mk_audio(0, 1024), mk_audio(1024, 576)];
        let mut ctx = AVFormatContext::new("out.avi");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
            st.codecpar.codec_tag = 0;
            st.codecpar.width = 32;
            st.codecpar.height = 24;
            st.codecpar.bits_per_coded_sample = 24;
            st.codecpar.format = rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24;
            st.time_base = AVRational::new(1, 10);
            st.avg_frame_rate = AVRational::new(10, 1);
        }
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
            st.codecpar.codec_tag = 1;
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout = ChannelLayout {
                mask: 0x4,
                nb_channels: 1,
            };
            st.codecpar.block_align = 2;
            st.codecpar.bits_per_coded_sample = 16;
            st.codecpar.bit_rate = 128000;
            st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
            st.time_base = AVRational::new(1, 8000);
        }
        (ctx, audios.concat(), frames)
    }

    #[test]
    fn bmp_header_bytes() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
        par.codec_tag = 0;
        par.width = 32;
        par.height = 24;
        par.bits_per_coded_sample = 24;
        par.format = rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24;
        let b = put_bmp_header(&par, false);
        assert_eq!(b.len(), 40);
        assert_eq!(av_rl32_at(&b, 0), 40);
        assert_eq!(av_rl32_at(&b, 8), (-24i32) as u32); // top-down
        assert_eq!(u16::from_le_bytes([b[14], b[15]]), 24);
        assert_eq!(av_rl32_at(&b, 16), 0); // BI_RGB
        assert_eq!(av_rl32_at(&b, 20), 2304);
        // flipped variant keeps positive height
        let b2 = put_bmp_header(&par, true);
        assert_eq!(av_rl32_at(&b2, 8), 24);
    }

    fn av_rl32_at(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    }

    #[test]
    fn wave_header_pcm_bytes() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.codec_tag = 1;
        par.sample_rate = 8000;
        par.ch_layout = ChannelLayout {
            mask: 0x4,
            nb_channels: 1,
        };
        par.block_align = 2;
        par.bits_per_coded_sample = 16;
        par.bit_rate = 128000;
        let b = put_wave_header(&par).unwrap();
        assert_eq!(b.len(), 16);
        assert_eq!(u16::from_le_bytes([b[0], b[1]]), 1);
        assert_eq!(u16::from_le_bytes([b[2], b[3]]), 1);
        assert_eq!(av_rl32_at(&b, 4), 8000);
        assert_eq!(av_rl32_at(&b, 8), 16000);
        assert_eq!(u16::from_le_bytes([b[12], b[13]]), 2);
        assert_eq!(u16::from_le_bytes([b[14], b[15]]), 16);
    }

    #[test]
    fn reshuffle_pads_stride() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
        par.width = 30;
        par.height = 2;
        par.bits_per_coded_sample = 24;
        let data = vec![7u8; 90 * 2];
        let out = reshuffle_raw_rgb(&par, &data);
        // expected stride = align4(90) = 92
        assert_eq!(out.len(), 92 * 2);
        assert_eq!(out[90], 0);
        assert_eq!(out[92 + 91], 0);
        assert_eq!(out[0], 7);
    }

    #[test]
    fn mux_demux_roundtrip() {
        let (mut ctx, audio_all, frames) = demo_ctx();
        let audio0 = &audio_all[..2048];
        let audio1 = &audio_all[2048..];
        let mut mux = AviMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let mk = |si: i32, data: &[u8], pts: i64, dur: i64| {
            let mut p = AVPacket::new(data);
            p.stream_index = si;
            p.pts = pts;
            p.dts = pts;
            p.duration = dur;
            p.flags = pkt_flag::KEY;
            p
        };
        mux.write_packet(&mut ctx, &mut io, &mk(0, &frames[0], 0, 1))
            .unwrap();
        mux.write_packet(&mut ctx, &mut io, &mk(1, audio0, 0, 1024))
            .unwrap();
        mux.write_packet(&mut ctx, &mut io, &mk(0, &frames[1], 1, 1))
            .unwrap();
        mux.write_packet(&mut ctx, &mut io, &mk(1, audio1, 1024, 576))
            .unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        finish_buffer(&mut bytes, &ctx, &mux);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(AviDemuxer::probe_bytes(&bytes), 100);

        let mut demux = AviDemuxer::new();
        let mut dctx = AVFormatContext::new("out.avi");
        let mut rio = MemoryIo::from_slice(&bytes);
        demux.read_header(&mut dctx, &mut rio).unwrap();
        assert_eq!(dctx.streams.len(), 2);
        assert_eq!(dctx.streams[0].codecpar.codec_id, AV_CODEC_ID_RAWVIDEO);
        assert_eq!(
            (
                dctx.streams[0].codecpar.width,
                dctx.streams[0].codecpar.height
            ),
            (32, 24)
        );
        assert_eq!(
            dctx.streams[0].codecpar.format,
            rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24
        );
        assert_eq!(dctx.streams[0].duration, 2);
        assert_eq!(dctx.streams[0].nb_frames, 2);
        assert_eq!(dctx.streams[1].codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(dctx.streams[1].codecpar.sample_rate, 8000);
        assert_eq!(dctx.streams[1].codecpar.ch_layout.nb_channels, 1);
        assert_eq!(dctx.streams[1].duration, 1600);
        assert_eq!(dctx.streams[1].nb_frames, 1600);

        let mut got: Vec<(i32, i64, i64, Vec<u8>)> = Vec::new();
        loop {
            match demux.read_packet(&mut dctx, &mut rio) {
                Ok(p) => got.push((p.stream_index, p.pts, p.duration, p.data().to_vec())),
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF);
                    break;
                }
            }
        }
        assert_eq!(
            got.len(),
            4,
            "packets: {:?}",
            got.iter().map(|g| (g.0, g.1)).collect::<Vec<_>>()
        );
        assert_eq!(got[0], (0, 0, 1, frames[0].clone()));
        assert_eq!(got[1].0, 1);
        assert_eq!(got[1].1, 0);
        assert_eq!(got[1].2, 1024);
        assert_eq!(got[1].3, audio0);
        assert_eq!(got[2], (0, 1, 1, frames[1].clone()));
        assert_eq!(got[3].0, 1);
        assert_eq!(got[3].1, 1024);
        assert_eq!(got[3].3, audio1);
    }

    #[test]
    fn seek_to_second_video_frame() {
        let (mut ctx, audio_all, frames) = demo_ctx();
        let mut mux = AviMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let mk = |si: i32, data: &[u8], pts: i64, dur: i64| {
            let mut p = AVPacket::new(data);
            p.stream_index = si;
            p.pts = pts;
            p.dts = pts;
            p.duration = dur;
            p.flags = pkt_flag::KEY;
            p
        };
        mux.write_packet(&mut ctx, &mut io, &mk(0, &frames[0], 0, 1))
            .unwrap();
        mux.write_packet(&mut ctx, &mut io, &mk(1, &audio_all[..2048], 0, 1024))
            .unwrap();
        mux.write_packet(&mut ctx, &mut io, &mk(0, &frames[1], 1, 1))
            .unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        finish_buffer(&mut bytes, &ctx, &mux);

        let mut demux = AviDemuxer::new();
        let mut dctx = AVFormatContext::new("out.avi");
        let mut rio = MemoryIo::from_slice(&bytes);
        demux.read_header(&mut dctx, &mut rio).unwrap();
        // stream-0 time_base is 1/10; seek to tick 1.
        demux.read_seek(&mut dctx, &mut rio, 1, false).unwrap();
        let p = demux.read_packet(&mut dctx, &mut rio).unwrap();
        assert_eq!(p.stream_index, 0);
        assert_eq!(p.pts, 1);
        assert_eq!(p.data(), frames[1].as_slice());
    }
}
