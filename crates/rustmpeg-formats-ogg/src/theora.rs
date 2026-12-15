//! Theora-in-Ogg parsing (`libavformat/oggparsetheora.c`).

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_THEORA};
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::{av_sat_sub64, pkt_flag, AVERROR_INVALIDDATA, AV_NOPTS_VALUE};

use crate::codecs::CodecPrivate;
use crate::demux::{OggDemuxer, OGG_FLAG_EOS};

/// `TheoraParams`.
#[derive(Debug, Clone, Default)]
pub struct TheoraParams {
    pub gpshift: i32,
    pub gpmask: u32,
    pub version: u32,
}

/// MSB-first bit reader.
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

    fn skip(&mut self, n: u32) {
        self.pos += n as usize;
    }
}

/// `theora_header` (`ogg_codec.header`).
pub fn theora_header(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    let os = &mut d.streams[idx];
    let st = &mut ctx.streams[idx];

    let first = os.buf[os.pstart];
    if first & 0x80 == 0 {
        return Ok(0);
    }
    if os.private.is_none() {
        os.private = Some(CodecPrivate::Theora(TheoraParams::default()));
    }
    let CodecPrivate::Theora(thp) = os.private.as_mut().unwrap() else {
        return Err(AVERROR_INVALIDDATA);
    };

    match first {
        0x80 => {
            let pkt = os.buf[os.pstart..os.pstart + os.psize].to_vec();
            let mut gb = Bits {
                data: &pkt,
                pos: 0,
            };
            gb.skip(7 * 8);
            thp.version = gb.bits(24);
            if thp.version < 0x030100 {
                return Err(-38); // AVERROR(ENOSYS)
            }
            st.codecpar.width = (gb.bits(16) << 4) as i32;
            st.codecpar.height = (gb.bits(16) << 4) as i32;
            if thp.version >= 0x030400 {
                gb.skip(100);
            }
            if thp.version >= 0x030200 {
                let width = gb.bits(24) as i32;
                let height = gb.bits(24) as i32;
                if width <= st.codecpar.width
                    && width > st.codecpar.width - 16
                    && height <= st.codecpar.height
                    && height > st.codecpar.height - 16
                {
                    st.codecpar.width = width;
                    st.codecpar.height = height;
                }
                gb.skip(16);
            }
            let mut tb_den = gb.bits(32) as i32;
            let mut tb_num = gb.bits(32) as i32;
            if tb_num <= 0 || tb_den <= 0 {
                tb_num = 1;
                tb_den = 25;
            }
            st.time_base = rustmpeg_util::AVRational::new(tb_num, tb_den);
            st.sample_aspect_ratio.num = gb.bits(24) as i32;
            st.sample_aspect_ratio.den = gb.bits(24) as i32;
            if thp.version >= 0x030200 {
                gb.skip(38);
            }
            if thp.version >= 0x304000 {
                gb.skip(2);
            }
            thp.gpshift = gb.bits(5) as i32;
            thp.gpmask = (1u32 << thp.gpshift) - 1;
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_THEORA;
        }
        0x81 => {
            let comments = os.buf[os.pstart + 7..os.pstart + os.psize].to_vec();
            crate::vorbis::stream_comment(st, &comments);
            if thp.version == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        0x82 => {
            if thp.version == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        _ => {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    let pkt = os.buf[os.pstart..os.pstart + os.psize].to_vec();
    st.codecpar
        .extradata
        .extend_from_slice(&(os.psize as u16).to_be_bytes());
    st.codecpar.extradata.extend_from_slice(&pkt);
    Ok(1)
}

/// `theora_gptopts`.
pub fn theora_gptopts(
    d: &mut OggDemuxer,
    _ctx: &mut AVFormatContext,
    idx: usize,
    gp: u64,
    dts: Option<&mut i64>,
) -> u64 {
    let os = &mut d.streams[idx];
    let Some(CodecPrivate::Theora(thp)) = &os.private else {
        return AV_NOPTS_VALUE as u64;
    };
    let mut iframe = gp >> thp.gpshift;
    let pframe = gp & u64::from(thp.gpmask);
    if thp.version < 0x030201 {
        iframe += 1;
    }
    if pframe == 0 {
        os.pflags |= pkt_flag::KEY;
    }
    if let Some(d) = dts {
        *d = (iframe + pframe) as i64;
    }
    iframe + pframe
}

/// `theora_packet` (`ogg_codec.packet`).
pub fn theora_packet(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    let (lastpts, flags, segp, nsegs, segments, granule) = {
        let os = &d.streams[idx];
        (
            os.lastpts,
            os.flags,
            os.segp,
            os.nsegs,
            os.segments,
            os.granule,
        )
    };

    if (lastpts == 0 || lastpts == AV_NOPTS_VALUE) && flags & OGG_FLAG_EOS == 0 {
        let mut duration = 1i64;
        for seg in segp..nsegs {
            if segments[seg as usize] < 255 {
                duration += 1;
            }
        }
        let mut pts = theora_gptopts(d, ctx, idx, granule, None);
        if pts != AV_NOPTS_VALUE as u64 {
            pts = av_sat_sub64(pts as i64, duration) as u64;
        }
        let os = &mut d.streams[idx];
        os.lastpts = pts as i64;
        os.lastdts = pts as i64;
        let st = &mut ctx.streams[idx];
        if st.start_time == AV_NOPTS_VALUE && os.lastpts != AV_NOPTS_VALUE {
            st.start_time = os.lastpts;
            if st.duration > 0 {
                st.duration = av_sat_sub64(st.duration, st.start_time);
            }
        }
    }

    if d.streams[idx].psize > 0 {
        d.streams[idx].pduration = 1;
    }
    Ok(0)
}
