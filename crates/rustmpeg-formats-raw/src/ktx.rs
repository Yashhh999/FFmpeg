//! KTX 1.0 (Khronos Texture) for ASTC - port of `libavformat/ktxdec.c`
//! (`ff_ktx_demuxer`) and `libavformat/ktxenc.c` (`ff_ktx_muxer`), FFmpeg
//! release/9.1.
//!
//! The 64-byte header carries the endianness tag, GL type/format fields, the
//! internal format enum (which fixes the ASTC block size), the texture
//! geometry and the key/value block size. The demuxer validates the ASTC-only
//! layout, synthesizes the 16-byte `.astc`-style extradata for the decoder and
//! emits the single image packet. The muxer writes the header plus the
//! `KTXorientation` key/value entry from the encoder extradata and the single
//! image packet.
//!
//! Documented limits: upstream stores `KTXorientation` flips as
//! `AV_PKT_DATA_DISPLAYMATRIX` coded side data; the local
//! `AVCodecParameters` has no coded side data, so the demuxer exposes the
//! parsed flips as [`KtxOrientation`] and the muxer consumes them from
//! [`KtxMuxer::orientation`]. The muxer `srgb` option is a plain field
//! ([`KtxMuxer::srgb`]) instead of an AVOption.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::profiles::{
    AV_PROFILE_ASTC_HDR, AV_PROFILE_ASTC_HDR_RGB_LDR_A, AV_PROFILE_ASTC_LDR,
    AV_PROFILE_ASTC_LDR_SRGB, AV_PROFILE_ASTC_LINEAR_ANY,
};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce,
    pkt_flag, pixfmt::AV_PIX_FMT_RGBA,
};

/// `AV_PIX_FMT_RGBAF16` (native endian: RGBAF16LE on little-endian hosts).
#[cfg(target_endian = "little")]
const AV_PIX_FMT_RGBAF16: i32 = 207;
/// `AV_PIX_FMT_RGBAF16` on big-endian hosts.
#[cfg(target_endian = "big")]
const AV_PIX_FMT_RGBAF16: i32 = 206;

use crate::pcm::av_get_packet;

/// `ASTC_HEADER_SIZE`.
const ASTC_HEADER_SIZE: usize = 16;
/// `.astc` magic.
const ASTC_MAGIC: [u8; 4] = [0x13, 0xAB, 0xA1, 0x5C];
/// KTX 1.0 file identifier.
const KTX_MAGIC: [u8; 12] = [
    0xAB, b'K', b'T', b'X', b' ', b'1', b'1', 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];
/// ASTC GL internal format enums (2D), linear base 0x93B0, sRGB = +0x20.
const ASTC_GL_LINEAR: [u32; 14] = [
    0x93B0, 0x93B1, 0x93B2, 0x93B3, 0x93B4, 0x93B5, 0x93B6, 0x93B7, 0x93B8, 0x93B9,
    0x93BA, 0x93BB, 0x93BC, 0x93BD,
];
const ASTC_GL_SRGB: [u32; 14] = [
    0x93D0, 0x93D1, 0x93D2, 0x93D3, 0x93D4, 0x93D5, 0x93D6, 0x93D7, 0x93D8, 0x93D9,
    0x93DA, 0x93DB, 0x93DC, 0x93DD,
];
const ASTC_BX: [i32; 14] = [4, 5, 5, 6, 6, 8, 8, 8, 10, 10, 10, 10, 12, 12];
const ASTC_BY: [i32; 14] = [4, 4, 5, 5, 6, 5, 6, 8, 5, 6, 8, 10, 10, 12];

const EINVAL: i32 = -22;

/// Little-endian 32-bit read from a byte slice.
fn rl32(data: &[u8], off: usize) -> u32 {
    let b = |i: usize| u32::from(data.get(i).copied().unwrap_or(0));
    b(off) | (b(off + 1) << 8) | (b(off + 2) << 16) | (b(off + 3) << 24)
}

/// Little-endian 24-bit read.
fn rl24(data: &[u8], off: usize) -> u32 {
    let b = |i: usize| u32::from(data.get(i).copied().unwrap_or(0));
    b(off) | (b(off + 1) << 8) | (b(off + 2) << 16)
}

/// Little-endian 24-bit write.
fn wl24(dst: &mut [u8], v: u32) {
    dst[0] = v as u8;
    dst[1] = (v >> 8) as u8;
    dst[2] = (v >> 16) as u8;
}

/// Little-endian 32-bit write.
fn wl32(dst: &mut [u8], v: u32) {
    dst[0] = v as u8;
    dst[1] = (v >> 8) as u8;
    dst[2] = (v >> 16) as u8;
    dst[3] = (v >> 24) as u8;
}

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `ffio_read_size`: full read or `AVERROR(EIO)`.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    match io.avio_read(buf) {
        Ok(n) if n == buf.len() => Ok(()),
        Ok(_) => Err(-5),
        Err(e) => Err(e),
    }
}

/// `avio_skip` with its return value checked: seek when possible, otherwise
/// read and discard; a short discard is an error.
fn avio_skip_checked(io: &mut dyn AvioRead, offset: i64) -> Result<(), i32> {
    if io.avio_seek(offset, 1).is_ok() {
        return Ok(());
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
    if left > 0 { Err(-5) } else { Ok(()) }
}

fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    if io.avio_write(data)? == data.len() {
        Ok(())
    } else {
        Err(-5)
    }
}

/// Map a GL internal format enum to a 2D ASTC block size.
fn gl_enum_to_block(e: u32) -> Option<(i32, i32)> {
    let base = if (0x93D0..=0x93DD).contains(&e) { e - 0x20 } else { e };
    for i in 0..14 {
        if ASTC_GL_LINEAR[i] == base {
            return Some((ASTC_BX[i], ASTC_BY[i]));
        }
    }
    None
}

/// `ktx_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 32 || data[..12] != KTX_MAGIC {
        return 0;
    }
    if gl_enum_to_block(rl32(data, 28)).is_none() {
        return 0;
    }
    // AVPROBE_SCORE_MAX - 1: this is a KTX file, but only the ASTC subset of
    // the container is implemented here.
    99
}

/// `ktx_orientation_flips`: "S=r,T=d" style value -> axis flips.
fn orientation_flips(value: &[u8], hflip: &mut bool, vflip: &mut bool) {
    let mut i = 0;
    while i < value.len() && value[i] != 0 {
        let p = &value[i..];
        if p.len() >= 3 && p[0] == b'S' && p[1] == b'=' && p[2] != 0 {
            *hflip = p[2] == b'l';
        } else if p.len() >= 3 && p[0] == b'T' && p[1] == b'=' && p[2] != 0 {
            *vflip = p[2] == b'u';
        }
        // p = strchr(p, ','): the search stops at the NUL terminator.
        let seg_end = p.iter().position(|&b| b == 0).unwrap_or(p.len());
        match p[..seg_end].iter().position(|&b| b == b',') {
            Some(off) => i += off + 1,
            None => break,
        }
    }
}

/// `ktx_read_orientation`: walk the key/value block, picking up
/// KTXorientation. Unknown or oversized entries are skipped.
fn read_orientation(io: &mut dyn AvioRead, kvdata: u32) -> Result<(bool, bool), i32> {
    let mut hflip = false;
    let mut vflip = false;
    let mut left = kvdata;

    while left >= 4 {
        let entry = avio_rl32(io);
        let padded = entry.wrapping_add(3) & !3u32;

        left -= 4;
        if entry == 0 || entry > left || padded > left {
            return Err(AVERROR_INVALIDDATA);
        }

        if entry >= 256 {
            avio_skip_checked(io, i64::from(padded))?;
        } else {
            let mut buf = [0u8; 256];
            let entry = entry as usize;
            ffio_read_size(io, &mut buf[..entry]).map_err(|_| AVERROR_INVALIDDATA)?;
            buf[entry] = 0;

            // key = buf, value = key + strlen(key) + 1.
            let key_len = buf[..entry].iter().position(|&b| b == 0).unwrap_or(entry);
            let value_start = key_len + 1;
            if value_start < entry {
                let key = &buf[..key_len];
                if key == b"KTXorientation" {
                    orientation_flips(&buf[value_start..entry], &mut hflip, &mut vflip);
                }
            }
            avio_skip_checked(io, (padded as usize - entry) as i64)?;
        }
        left -= padded;
    }

    if left != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok((hflip, vflip))
}

/// KTXorientation flips recovered by the demuxer. Upstream stores these as
/// `AV_PKT_DATA_DISPLAYMATRIX` coded side data; the local
/// `AVCodecParameters` has no coded side data, so the demuxer exposes the
/// parsed value here instead (documented local extension).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct KtxOrientation {
    pub hflip: bool,
    pub vflip: bool,
}

/// KTX demuxer (`ff_ktx_demuxer`).
#[derive(Debug, Default)]
pub struct KtxDemuxer {
    image_size: u32,
    truncated: bool,
    /// Orientation of the last accepted header (see [`KtxOrientation`]).
    pub orientation: KtxOrientation,
}

impl KtxDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for KtxDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ktx"
    }

    fn long_name(&self) -> &'static str {
        "KTX 1.0 (Khronos Texture) for ASTC"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut hdr = [0u8; 64];
        ffio_read_size(io, &mut hdr).map_err(|_| AVERROR_INVALIDDATA)?;
        if hdr[..12] != KTX_MAGIC {
            return Err(AVERROR_INVALIDDATA);
        }

        let endian = rl32(&hdr, 12);
        let gl_type = rl32(&hdr, 16);
        let gl_type_size = rl32(&hdr, 20);
        let gl_format = rl32(&hdr, 24);
        let gl_internal = rl32(&hdr, 28);
        let gl_base_internal = rl32(&hdr, 32);
        let w = rl32(&hdr, 36);
        let h = rl32(&hdr, 40);
        let depth = rl32(&hdr, 44);
        let array = rl32(&hdr, 48);
        let faces = rl32(&hdr, 52);
        let mips = rl32(&hdr, 56);
        let kvdata = rl32(&hdr, 60);

        if endian != 0x0403_0201 {
            return Err(AVERROR_INVALIDDATA);
        }
        if gl_type != 0
            || gl_type_size != 1
            || gl_format != 0
            || gl_base_internal != 0x1908
            || w == 0
            || h == 0
            || w > 0x00FF_FFFF
            || h > 0x00FF_FFFF
            || depth != 0
            || array != 0
            || faces != 1
            || mips != 1
        {
            return Err(AVERROR_INVALIDDATA);
        }

        let Some((bx, by)) = gl_enum_to_block(gl_internal) else {
            return Err(AVERROR_INVALIDDATA);
        };

        // Upstream converts the flips into coded side data; the local
        // codecpar has no coded side data, so they are kept on the demuxer.
        let (hflip, vflip) = read_orientation(io, kvdata)?;
        self.orientation = KtxOrientation { hflip, vflip };

        let mut image_size_buf = [0u8; 4];
        ffio_read_size(io, &mut image_size_buf).map_err(|_| AVERROR_INVALIDDATA)?;
        let image_size = rl32(&image_size_buf, 0);
        if image_size == 0 || image_size > i32::MAX as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let expected = (u64::from(w).div_ceil(bx as u64))
            * (u64::from(h).div_ceil(by as u64))
            * 16;
        if u64::from(image_size) != expected {
            return Err(AVERROR_INVALIDDATA);
        }
        self.image_size = image_size;

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_ASTC;
        st.codecpar.width = w as i32;
        st.codecpar.height = h as i32;
        st.codecpar.profile = if (0x93D0..=0x93DD).contains(&gl_internal) {
            AV_PROFILE_ASTC_LDR_SRGB
        } else {
            AV_PROFILE_ASTC_LINEAR_ANY
        };
        st.codecpar.format = if st.codecpar.profile == AV_PROFILE_ASTC_LDR_SRGB {
            AV_PIX_FMT_RGBA
        } else {
            AV_PIX_FMT_RGBAF16
        };

        // .astc-style extradata: magic, block dims, image geometry (dim_z 1).
        let mut extra = [0u8; ASTC_HEADER_SIZE];
        extra[..4].copy_from_slice(&ASTC_MAGIC);
        extra[4] = bx as u8;
        extra[5] = by as u8;
        extra[6] = 1;
        wl24(&mut extra[7..], w);
        wl24(&mut extra[10..], h);
        extra[13] = 1;
        st.codecpar.extradata = extra.to_vec();

        st.time_base = set_pts_info(1, 1);

        ctx.format_name = "ktx".to_string();
        ctx.format_long_name = "KTX 1.0 (Khronos Texture) for ASTC".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.truncated {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.image_size == 0 {
            return Err(AVERROR_EOF);
        }

        let mut pkt = match av_get_packet(io, self.image_size as i32) {
            Ok(pkt) => pkt,
            Err(AVERROR_EOF) => {
                self.truncated = true;
                return Err(AVERROR_INVALIDDATA);
            }
            Err(e) => return Err(e),
        };
        if pkt.size() as u32 != self.image_size {
            self.truncated = true;
            return Err(AVERROR_INVALIDDATA);
        }
        pkt.stream_index = 0;
        pkt.flags |= pkt_flag::KEY;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        self.image_size = 0; // single mip
        Ok(pkt)
    }
}

/// KTX muxer (`ff_ktx_muxer`).
#[derive(Debug)]
pub struct KtxMuxer {
    /// `srgb` option: -1 = auto (follow the encoder profile), 0 = linear,
    /// 1 = sRGB.
    pub srgb: i32,
    /// Stored row order. Upstream reads it from `AV_PKT_DATA_DISPLAYMATRIX`
    /// coded side data; the local parameters have none, so it is a field
    /// (default: no flips).
    pub orientation: KtxOrientation,
    wrote_image: bool,
}

impl Default for KtxMuxer {
    fn default() -> Self {
        Self {
            srgb: -1,
            orientation: KtxOrientation::default(),
            wrote_image: false,
        }
    }
}

impl KtxMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_srgb(srgb: i32) -> Self {
        Self {
            srgb,
            ..Self::default()
        }
    }
}

impl OutputFormat for KtxMuxer {
    fn name(&self) -> &'static str {
        "ktx"
    }

    fn long_name(&self) -> &'static str {
        "KTX 1.0 (Khronos Texture) for ASTC"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(EINVAL);
        };
        let ed = st.codecpar.extradata.clone();
        let width = st.codecpar.width;
        let height = st.codecpar.height;
        let profile = st.codecpar.profile;

        if ed.len() < ASTC_HEADER_SIZE {
            return Err(EINVAL);
        }
        if width <= 0 || height <= 0 || width > 0x00FF_FFFF || height > 0x00FF_FFFF {
            return Err(EINVAL);
        }
        if ed[..4] != ASTC_MAGIC
            || rl24(&ed, 7) != width as u32
            || rl24(&ed, 10) != height as u32
            || rl24(&ed, 13) != 1
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let bx = i32::from(ed[4]);
        let by = i32::from(ed[5]);

        if profile == AV_PROFILE_ASTC_HDR_RGB_LDR_A || profile == AV_PROFILE_ASTC_HDR {
            return Err(EINVAL);
        }
        let profile_srgb = match profile {
            AV_PROFILE_ASTC_LDR_SRGB => 1,
            AV_PROFILE_ASTC_LDR | AV_PROFILE_ASTC_LINEAR_ANY => 0,
            _ => -1,
        };
        // Auto keeps the encoder colour space; unknown falls back to sRGB.
        let srgb = if self.srgb >= 0 {
            self.srgb
        } else if profile_srgb >= 0 {
            profile_srgb
        } else {
            1
        };
        if self.srgb >= 0 && profile_srgb >= 0 && profile_srgb != self.srgb {
            return Err(EINVAL);
        }

        // 3D ASTC blocks are not supported by the KTX 1.0 muxer.
        if ed[6] != 1 {
            return Err(EINVAL);
        }

        let mut glfmt = 0u32;
        for i in 0..14 {
            if ASTC_BX[i] == bx && ASTC_BY[i] == by {
                glfmt = if srgb != 0 {
                    ASTC_GL_SRGB[i]
                } else {
                    ASTC_GL_LINEAR[i]
                };
                break;
            }
        }
        if glfmt == 0 {
            return Err(EINVAL);
        }

        // The stored rows are passed through unchanged; describe them as
        // they are. Upstream derives this from the display matrix side data.
        let key = b"KTXorientation\0";
        let mut orientation = *b"S=r,T=d\0";
        orientation[2] = if self.orientation.hflip { b'l' } else { b'r' };
        orientation[6] = if self.orientation.vflip { b'u' } else { b'd' };
        let kv_size = key.len() + orientation.len();
        let kv_padded = (kv_size + 3) & !3;

        let mut hdr = [0u8; 64];
        hdr[..12].copy_from_slice(&KTX_MAGIC);
        wl32(&mut hdr[12..], 0x0403_0201); // endianness
        wl32(&mut hdr[20..], 1); // gl_type_size
        wl32(&mut hdr[28..], glfmt); // gl_internal_format
        wl32(&mut hdr[32..], 0x1908); // gl_base_internal_format = GL_RGBA
        wl32(&mut hdr[36..], width as u32);
        wl32(&mut hdr[40..], height as u32);
        wl32(&mut hdr[52..], 1); // number_of_faces
        wl32(&mut hdr[56..], 1); // number_of_mipmap_levels
        wl32(&mut hdr[60..], (4 + kv_padded) as u32); // bytes_of_key_value_data

        write_all(io, &hdr)?;
        let mut size_buf = [0u8; 4];
        wl32(&mut size_buf, kv_size as u32);
        write_all(io, &size_buf)?;
        write_all(io, key)?;
        write_all(io, &orientation)?;
        for _ in kv_size..kv_padded {
            write_all(io, &[0])?;
        }
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if self.wrote_image {
            return Err(EINVAL);
        }
        self.wrote_image = true;
        let mut size_buf = [0u8; 4];
        wl32(&mut size_buf, pkt.size() as u32);
        write_all(io, &size_buf)?;
        write_all(io, pkt.data())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}

// `avio_rl32` over the local AVIO trait.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 4];
    match io.avio_read(&mut b) {
        Ok(4) => u32::from_le_bytes(b),
        _ => 0,
    }
}
