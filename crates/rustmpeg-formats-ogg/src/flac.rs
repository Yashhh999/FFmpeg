//! FLAC-in-Ogg parsing (`libavformat/oggparseflac.c`).
//!
//! The demuxer-side FLAC parser (`AVSTREAM_PARSE_HEADERS` in the reference
//! CLI) is folded into [`flac_packet`]: frame-header block sizes give packet
//! durations, and a running sample counter fills the PTS the generic
//! timestamp layer would otherwise interpolate.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_FLAC};
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::{AVRational, AVERROR_INVALIDDATA};

use crate::demux::OggDemuxer;
use crate::vorbis;

/// `OGG_FLAC_METADATA_TYPE_STREAMINFO`.
const OGG_FLAC_METADATA_TYPE_STREAMINFO: u8 = 0x7F;
/// `OGG_FLAC_MAGIC` (`"\177FLAC"`).
const OGG_FLAC_MAGIC: &[u8] = b"\x7fFLAC";
/// `FLAC_STREAMINFO_SIZE`.
const FLAC_STREAMINFO_SIZE: usize = 34;
/// `FLAC_METADATA_TYPE_VORBIS_COMMENT`.
const FLAC_METADATA_TYPE_VORBIS_COMMENT: u8 = 4;

fn read_be24(b: &[u8]) -> u32 {
    (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2])
}

fn read_be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// `flac_header` (`ogg_codec.header`).
pub fn flac_header(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    let os = &mut d.streams[idx];
    let st = &mut ctx.streams[idx];
    let pkt = os.buf[os.pstart..os.pstart + os.psize].to_vec();

    if pkt.is_empty() {
        return Ok(0);
    }
    if pkt[0] == 0xff {
        return Ok(0);
    }
    let mdt = pkt[0] & 0x7F;
    if mdt == OGG_FLAC_METADATA_TYPE_STREAMINFO {
        if pkt.len() < 1 + 4 + 1 + 1 + 2 + 4 + 4 + FLAC_STREAMINFO_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        // 4 "FLAC", major version, minor version + header count, 4 "fLaC"
        if pkt[5] != 1 {
            return Err(-1); // unsupported major version
        }
        if &pkt[9..13] != b"fLaC" {
            return Err(-1);
        }
        if read_be32(&pkt[13..]) != FLAC_STREAMINFO_SIZE as u32 {
            return Err(-1);
        }
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_FLAC;
        let extra = &pkt[17..17 + FLAC_STREAMINFO_SIZE];
        let samplerate = read_be24(&extra[10..]) >> 4;
        if samplerate == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // The reference CLI takes these from the FLAC parser (frame headers);
        // STREAMINFO carries the same values up front.
        st.codecpar.sample_rate = samplerate as i32;
        st.codecpar.ch_layout.nb_channels = i32::from(((extra[12] >> 1) & 0x7) + 1);
        st.codecpar.extradata = extra.to_vec();
        st.time_base = AVRational::new(1, samplerate as i32);
    } else if mdt == FLAC_METADATA_TYPE_VORBIS_COMMENT {
        let comments = &pkt[4..];
        vorbis::stream_comment(st, comments);
    }
    Ok(1)
}

/// `flac_packet` (`ogg_codec.packet`) plus the FLAC parser's frame-header
/// block-size scan.
pub fn flac_packet(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    let os = &mut d.streams[idx];
    if os.psize > OGG_FLAC_MAGIC.len()
        && &os.buf[os.pstart..os.pstart + OGG_FLAC_MAGIC.len()] == OGG_FLAC_MAGIC
    {
        return Ok(1);
    }
    if os.psize > 0 && (os.buf[os.pstart] & 0x7F) == FLAC_METADATA_TYPE_VORBIS_COMMENT {
        // Metadata update; the comment payload starts after the block header.
        let (start, size) = (os.pstart + 4, os.psize - 4);
        let st_meta = &mut ctx.streams[idx];
        let ret = vorbis::update_metadata_range(os, st_meta, start, size);
        if ret < 0 {
            return Err(ret);
        }
        return Ok(1);
    }

    // FLAC frame: derive duration from the frame header block size (what the
    // AVSTREAM_PARSE_HEADERS FLAC parser contributes in the reference CLI).
    let frame = &os.buf[os.pstart..os.pstart + os.psize];
    let blocksize = parse_frame_blocksize(frame).unwrap_or(0);
    if blocksize > 0 {
        os.pduration = blocksize;
    }
    Ok(0)
}

/// MSB-first bit reader over a byte slice.
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> u32 {
        let v = if self.pos < self.data.len() * 8 {
            u32::from((self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1)
        } else {
            0
        };
        self.pos += 1;
        v
    }

    fn bits(&mut self, n: u32) -> u32 {
        let mut v = 0;
        for _ in 0..n {
            v = (v << 1) | self.bit();
        }
        v
    }
}

/// Parse a FLAC frame header far enough to obtain the block size
/// (`ff_flac_decode_frame_header` in libavcodec/flac.c).
fn parse_frame_blocksize(frame: &[u8]) -> Option<i32> {
    if frame.len() < 5 {
        return None;
    }
    let mut b = Bits { data: frame, pos: 0 };
    if b.bits(14) != 0x3FFE {
        return None;
    }
    b.bit(); // reserved
    b.bit(); // blocking strategy
    let bs_code = b.bits(4);
    let sr_code = b.bits(4);
    b.bits(4); // channel assignment
    b.bits(3); // sample size
    b.bit(); // reserved
    // UTF-8 coded frame/sample number.
    let first = b.bits(8);
    let extra = if first & 0x80 == 0 {
        0
    } else if first & 0xE0 == 0xC0 {
        1
    } else if first & 0xF0 == 0xE0 {
        2
    } else if first & 0xF8 == 0xF0 {
        3
    } else if first & 0xFC == 0xF8 {
        4
    } else if first & 0xFE == 0xFC {
        5
    } else if first & 0xFF == 0xFE {
        6
    } else {
        return None;
    };
    for _ in 0..extra {
        b.bits(8);
    }
    let blocksize = match bs_code {
        0 => return None,
        1 => 192,
        2..=5 => 576 << (bs_code - 2),
        6 => b.bits(8) + 1,
        7 => b.bits(16) + 1,
        _ => 256 << (bs_code - 8),
    };
    match sr_code {
        12 => {
            b.bits(8);
        }
        13 | 14 => {
            b.bits(16);
        }
        _ => {}
    }
    Some(blocksize as i32)
}
