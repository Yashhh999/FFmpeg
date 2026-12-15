//! Opus-in-Ogg parsing (`libavformat/oggparseopus.c`).

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_OPUS};
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::{av_rescale, AVRational, AVERROR_INVALIDDATA, AV_NOPTS_VALUE};

use crate::codecs::CodecPrivate;
use crate::demux::{OggDemuxer, OGG_FLAG_BOS, OGG_FLAG_EOS};
use crate::vorbis;

/// `OPUS_HEAD_SIZE`.
const OPUS_HEAD_SIZE: usize = 19;
/// `OPUS_SEEK_PREROLL_MS`.
const OPUS_SEEK_PREROLL_MS: i32 = 80;

/// `struct oggopus_private`.
#[derive(Debug, Clone, Default)]
pub struct OpusPrivate {
    pub need_comments: i32,
    pub pre_skip: u32,
    pub cur_dts: i64,
}

fn read_le16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

/// `parse_opus_header`.
fn parse_opus_header(
    st: &mut rustmpeg_format_core::context::AVStream,
    pdata: &mut OpusPrivate,
    packet: &[u8],
) -> Result<i32, i32> {
    if packet.len() < OPUS_HEAD_SIZE || (packet[8] & 0xF0) != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_OPUS;

    let channels = i32::from(packet[9]);
    if st.codecpar.ch_layout.nb_channels != 0 && channels != st.codecpar.ch_layout.nb_channels {
        return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
    }
    st.codecpar.ch_layout.nb_channels = channels;

    pdata.pre_skip = u32::from(read_le16(&packet[10..]));
    st.codecpar.initial_padding = pdata.pre_skip as i32;

    st.codecpar.extradata = packet.to_vec();
    st.codecpar.sample_rate = 48000;
    st.codecpar.seek_preroll = av_rescale(
        i64::from(OPUS_SEEK_PREROLL_MS),
        i64::from(st.codecpar.sample_rate),
        1000,
    ) as i32;
    st.time_base = AVRational::new(1, 48000);
    pdata.need_comments = 1;
    Ok(1)
}

/// `opus_duration`.
fn opus_duration(src: &[u8]) -> i32 {
    if src.is_empty() {
        return AVERROR_INVALIDDATA;
    }
    let toc = u32::from(src[0]);
    let toc_config = toc >> 3;
    let toc_count = toc & 3;
    let frame_size = if toc_config < 12 {
        480.max(960 * (toc_config & 3))
    } else if toc_config < 16 {
        480 << (toc_config & 1)
    } else {
        120 << (toc_config & 3)
    };
    let mut nb_frames = 1u32;
    if toc_count == 3 {
        if src.len() < 2 {
            return AVERROR_INVALIDDATA;
        }
        nb_frames = u32::from(src[1] & 0x3F);
    } else if toc_count != 0 {
        nb_frames = 2;
    }
    (frame_size * nb_frames) as i32
}

/// `opus_header` (`ogg_codec.header`).
pub fn opus_header(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    let os = &mut d.streams[idx];
    let st = &mut ctx.streams[idx];
    if os.private.is_none() {
        os.private = Some(CodecPrivate::Opus(OpusPrivate::default()));
    }
    let CodecPrivate::Opus(pdata) = os.private.as_mut().unwrap() else {
        return Err(AVERROR_INVALIDDATA);
    };

    if os.flags & OGG_FLAG_BOS != 0 {
        let packet = os.buf[os.pstart..os.pstart + os.psize].to_vec();
        let ret = parse_opus_header(st, pdata, &packet)?;
        os.start_trimming = pdata.pre_skip as i32;
        return Ok(ret);
    }
    if pdata.need_comments != 0 {
        let packet = &os.buf[os.pstart..os.pstart + os.psize];
        if packet.len() < 8 || &packet[..8] != b"OpusTags" {
            return Err(AVERROR_INVALIDDATA);
        }
        let comments = packet[8..].to_vec();
        vorbis::stream_comment(st, &comments);
        pdata.need_comments -= 1;
        return Ok(1);
    }
    Ok(0)
}

/// `opus_packet` (`ogg_codec.packet`).
pub fn opus_packet(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    if d.streams[idx].psize == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    if d.streams[idx].granule > (1u64 << 62) {
        return Err(AVERROR_INVALIDDATA);
    }

    // OpusHead / OpusTags can appear in-band (chained streams).
    let (is_head, is_tags) = {
        let os = &d.streams[idx];
        (
            os.psize > 8 && &os.buf[os.pstart..os.pstart + 8] == b"OpusHead",
            os.psize > 8 && &os.buf[os.pstart..os.pstart + 8] == b"OpusTags",
        )
    };
    if is_head {
        let os = &mut d.streams[idx];
        let st = &mut ctx.streams[idx];
        let packet = os.buf[os.pstart..os.pstart + os.psize].to_vec();
        let CodecPrivate::Opus(pdata) = os.private.as_mut().unwrap() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let ret = parse_opus_header(st, pdata, &packet)?;
        os.start_trimming = pdata.pre_skip as i32;
        return Ok(ret);
    }
    if is_tags {
        let os = &mut d.streams[idx];
        let st = &mut ctx.streams[idx];
        let (start, size) = (os.pstart + 8, os.psize - 8);
        let ret = crate::vorbis::update_metadata_range(os, st, start, size);
        if ret < 0 {
            return Err(ret);
        }
        let CodecPrivate::Opus(pdata) = os.private.as_mut().unwrap() else {
            return Err(AVERROR_INVALIDDATA);
        };
        pdata.need_comments = 0;
        return Ok(1);
    }

    let os = &mut d.streams[idx];
    let st = &mut ctx.streams[idx];
    let CodecPrivate::Opus(pdata) = os.private.as_mut().unwrap() else {
        return Err(AVERROR_INVALIDDATA);
    };

    if (os.lastpts == 0 || os.lastpts == AV_NOPTS_VALUE) && os.flags & OGG_FLAG_EOS == 0 {
        let mut duration = 0i32;
        let mut last_pkt = os.pstart;
        let mut next_pkt = last_pkt;
        let mut seg = os.segp;
        let d0 = opus_duration(&os.buf[last_pkt..last_pkt + os.psize]);
        if d0 < 0 {
            os.pflags |= rustmpeg_util::pkt_flag::CORRUPT;
            return Ok(0);
        }
        duration += d0;
        last_pkt = os.psize + next_pkt;
        next_pkt = last_pkt;
        while seg < os.nsegs {
            next_pkt += os.segments[seg as usize] as usize;
            if os.segments[seg as usize] < 255 && next_pkt != last_pkt {
                let d0 = opus_duration(&os.buf[last_pkt..next_pkt]);
                if d0 > 0 {
                    duration += d0;
                }
                last_pkt = next_pkt;
            }
            seg += 1;
        }
        os.lastpts = os.granule.wrapping_sub(u64::from(duration as u32)) as i64;
        os.lastdts = os.lastpts;
    }

    let ret = opus_duration(&os.buf[os.pstart..os.pstart + os.psize]);
    if ret < 0 {
        return Err(ret);
    }
    os.pduration = ret;
    if os.lastpts != AV_NOPTS_VALUE {
        if st.start_time == AV_NOPTS_VALUE {
            st.start_time = os.lastpts;
        }
        pdata.cur_dts = os.lastpts - i64::from(pdata.pre_skip);
        os.lastdts = pdata.cur_dts;
        os.lastpts = pdata.cur_dts;
    }

    pdata.cur_dts += i64::from(os.pduration);
    if os.flags & OGG_FLAG_EOS != 0 {
        // C computes cur_dts (int64) - granule (uint64) + pre_skip (int) in
        // unsigned arithmetic and stores the result in int64_t.
        let mut skip = (pdata.cur_dts as u64)
            .wrapping_sub(os.granule)
            .wrapping_add(u64::from(pdata.pre_skip)) as i64;
        skip = skip.min(i64::from(os.pduration));
        if skip > 0 {
            os.pduration = if skip < i64::from(os.pduration) {
                os.pduration - skip as i32
            } else {
                1
            };
            os.end_trimming = skip as i32;
        }
    }
    Ok(0)
}
