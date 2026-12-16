//! Speex-in-Ogg mapping: the demuxer side (`libavformat/oggparsespeex.c`)
//! and the Speex parts of the Ogg muxer (`libavformat/oggenc.c`).
//!
//! Demuxer (`ff_speex_codec`, magic `"Speex   "`, `nb_header = 2`):
//! - The first header packet is the 80-byte Speex identification header.
//!   [`SpeexHeader::parse`] decodes all of its fields; like upstream, the
//!   mapping only consumes `rate` (offset 36), `nb_channels` (48),
//!   `frame_size` (56) and `frames_per_packet` (64): the stream time base is
//!   `1/rate`, the channel layout is the default layout for the channel
//!   count, the per-packet duration is `frame_size * frames_per_packet`, and
//!   the whole identification packet becomes the codec extradata. `mode`,
//!   `bitrate` and `vbr` are parsed for callers/tests but, exactly like in
//!   C, do not influence the demuxed packets.
//! - The second header packet is a Vorbis comment block (vendor string and
//!   `key=value` entries) parsed into the stream metadata.
//! - `SpeexPrivate::seq` counts the header packets; the third call returns 0
//!   so the first audio packet is handed back as data.
//! - Speex has no `gptopts` callback: the page granule is a plain sample
//!   count at `1/rate`, so `pts = dts = granule`.
//! - [`speex_packet`] reproduces the two upstream timestamp quirks: on the
//!   first audio packet the timestamp is reconstructed backwards from the
//!   page granule (`granule - packet_size * packets_on_page`, which is why
//!   Speex streams start at a negative PTS when the encoder primed a delay),
//!   and on the final page the last packet's duration is the remainder
//!   between the previous page granule and the EOS granule.
//!
//! Muxer: [`build_speex_headers`] emits the two header packets (the first 80
//! extradata bytes with `extra_headers` zeroed, then a Vorbis comment block
//! without a framing bit); data pages use the generic `granule = pts +
//! duration` rule and the shared Ogg page writer. The `spx` muxer upstream is
//! the same `oggenc.c` implementation as `ogg`, so no separate muxer object
//! exists here.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_SPEEX};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::context::{AVFormatContext, AVStream};
use rustmpeg_util::{av_reduce, AVRational, AVERROR_INVALIDDATA, AV_NOPTS_VALUE};

use crate::codecs::CodecPrivate;
use crate::demux::{OggDemuxer, OggStream, OGG_FLAG_EOS};
use crate::mux::OggStreamContext;
use crate::vorbis;

/// `SPEEX_HEADER_SIZE` (`oggenc.c`): the identification header length.
pub const SPEEX_HEADER_SIZE: usize = 80;

/// Smallest identification packet the demuxer accepts: upstream only reads
/// fields up to `frames_per_packet` (offset 64), so the check is
/// `os->psize < 68` and not the full 80 bytes.
pub const SPEEX_MIN_HEADER_SIZE: usize = 68;

/// `AV_CH_FRONT_CENTER` (`AV_CH_LAYOUT_MONO`).
const AV_CH_FRONT_CENTER: u64 = 0x4;
/// `AV_CH_FRONT_LEFT | AV_CH_FRONT_RIGHT` (`AV_CH_LAYOUT_STEREO`).
const AV_CH_LAYOUT_STEREO: u64 = 0x3;

/// `struct speex_params`: per-stream private state.
#[derive(Debug, Clone, Default)]
pub struct SpeexPrivate {
    /// Samples per packet (`frame_size * frames_per_packet`), 0 when the
    /// identification header was invalid.
    pub packet_size: i32,
    /// Duration of the last packet on the EOS page, computed from the page
    /// granule; 0 until the final page is seen.
    pub final_packet_duration: i32,
    /// Number of header packets processed (`spxp->seq`).
    pub seq: i32,
}

/// Fields of the Speex identification header (`SpeexHeader` in
/// `libspeex/speex_header.h`), all little-endian 32-bit words after the two
/// fixed strings:
///
/// | offset | field                    |
/// |--------|--------------------------|
/// | 0      | `speex_string[8]`        |
/// | 8      | `speex_version[20]`      |
/// | 28     | `speex_version_id`       |
/// | 32     | `header_size`            |
/// | 36     | `rate`                   |
/// | 40     | `mode`                   |
/// | 44     | `mode_bitstream_version` |
/// | 48     | `nb_channels`            |
/// | 52     | `bitrate`                |
/// | 56     | `frame_size`             |
/// | 60     | `vbr`                    |
/// | 64     | `frames_per_packet`      |
/// | 68     | `extra_headers`          |
/// | 72     | `reserved1`              |
/// | 76     | `reserved2`              |
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpeexHeader {
    /// `speex_version[20]`, NUL-terminated, decoded lossily.
    pub version: String,
    pub version_id: i32,
    pub header_size: i32,
    /// Sampling rate in Hz.
    pub rate: i32,
    /// 0 = narrowband, 1 = wideband, 2 = ultra-wideband.
    pub mode: i32,
    pub mode_bitstream_version: i32,
    /// 1 or 2 (Speex is mono or stereo).
    pub nb_channels: i32,
    /// Nominal bitrate (`-1` when VBR/unknown).
    pub bitrate: i32,
    /// Samples per frame per channel.
    pub frame_size: i32,
    /// Variable bitrate flag.
    pub vbr: i32,
    /// Frames packed in one Ogg packet.
    pub frames_per_packet: i32,
    pub extra_headers: i32,
}

fn read_le32(buf: &[u8]) -> u32 {
    u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])
}

impl SpeexHeader {
    /// Decode an identification packet. Returns `None` for a packet shorter
    /// than [`SPEEX_MIN_HEADER_SIZE`] (upstream's `os->psize < 68` check).
    ///
    /// The `"Speex   "` magic is matched by the Ogg codec registry
    /// (`ogg_find_codec`) before this is called, exactly like upstream, so it
    /// is not re-checked here.
    #[must_use]
    pub fn parse(packet: &[u8]) -> Option<Self> {
        if packet.len() < SPEEX_MIN_HEADER_SIZE {
            return None;
        }
        let raw = &packet[8..28];
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        Some(Self {
            version: String::from_utf8_lossy(&raw[..end]).into_owned(),
            version_id: read_le32(&packet[28..]) as i32,
            header_size: read_le32(&packet[32..]) as i32,
            rate: read_le32(&packet[36..]) as i32,
            mode: read_le32(&packet[40..]) as i32,
            mode_bitstream_version: read_le32(&packet[44..]) as i32,
            nb_channels: read_le32(&packet[48..]) as i32,
            bitrate: read_le32(&packet[52..]) as i32,
            frame_size: read_le32(&packet[56..]) as i32,
            vbr: read_le32(&packet[60..]) as i32,
            frames_per_packet: read_le32(&packet[64..]) as i32,
            // Upstream stops reading at frames_per_packet (offset 64), so a
            // 68-byte packet is valid and extra_headers may be absent.
            extra_headers: packet.get(68..72).map_or(0, |b| read_le32(b) as i32),
        })
    }
}

/// `av_channel_layout_default`: the standard native layout of a channel
/// count. Speex only allows 1 or 2 channels (checked before this is used);
/// other counts get an unspecified layout carrying just the count.
fn channel_layout_default(channels: i32) -> ChannelLayout {
    let mask = match channels {
        1 => AV_CH_FRONT_CENTER,
        2 => AV_CH_LAYOUT_STEREO,
        _ => 0,
    };
    ChannelLayout {
        mask,
        nb_channels: channels,
    }
}

/// `avpriv_set_pts_info(st, 64, pts_num, pts_den)`: reduce the time base
/// with `av_reduce(..., INT_MAX)` and ignore invalid (non-positive) values.
///
/// Same helper as the VP8 mapping (`vp8.rs`); kept local so each mapping
/// module stays self-contained.
fn set_pts_info(st: &mut AVStream, pts_num: u32, pts_den: u32) {
    let (num, den, _exact) = av_reduce(i64::from(pts_num), i64::from(pts_den), i64::from(i32::MAX));
    if num <= 0 || den <= 0 {
        return;
    }
    st.time_base = AVRational::new(num, den);
}

/// `ogg_page_packets`: number of packets completed on the current page, i.e.
/// segment-table entries below 255 (a packet ending exactly on a 255-byte
/// boundary contributes a trailing 0 entry and is counted once).
#[must_use]
pub fn ogg_page_packets(os: &OggStream) -> i32 {
    let nsegs = usize::try_from(os.nsegs).unwrap_or(0);
    os.segments[..nsegs].iter().filter(|&&s| s < 255).count() as i32
}

/// `speex_header` (`ogg_codec.header` for `"Speex   "`).
///
/// Returns 1 while a header packet was consumed, 0 once both headers are
/// done (so the packet is re-dispatched as data).
///
/// # Errors
///
/// `AVERROR_INVALIDDATA` for a truncated identification header, an invalid
/// sample rate, a channel count other than 1/2, or an invalid
/// `packet_size`/`frames_per_packet` product.
pub fn speex_header(d: &mut OggDemuxer, ctx: &mut AVFormatContext, idx: usize) -> Result<i32, i32> {
    let os = &mut d.streams[idx];
    let st = &mut ctx.streams[idx];

    if os.private.is_none() {
        os.private = Some(CodecPrivate::Speex(SpeexPrivate::default()));
    }
    let Some(CodecPrivate::Speex(spxp)) = os.private.as_mut() else {
        return Err(AVERROR_INVALIDDATA);
    };

    if spxp.seq > 1 {
        return Ok(0);
    }

    if spxp.seq == 0 {
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_SPEEX;

        let p = &os.buf[os.pstart..os.pstart + os.psize];
        let Some(header) = SpeexHeader::parse(p) else {
            // "speex packet too small"
            return Err(AVERROR_INVALIDDATA);
        };

        st.codecpar.sample_rate = header.rate;
        if st.codecpar.sample_rate <= 0 {
            // "Invalid sample rate"
            return Err(AVERROR_INVALIDDATA);
        }
        let channels = header.nb_channels;
        if channels < 1 || channels > 2 {
            // "invalid channel count. Speex must be mono or stereo."
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.ch_layout = channel_layout_default(channels);

        spxp.packet_size = header.frame_size;
        let frames_per_packet = header.frames_per_packet;
        if spxp.packet_size < 0
            || frames_per_packet < 0
            || i64::from(spxp.packet_size) * i64::from(frames_per_packet)
                > i64::from(i32::MAX / 256)
        {
            // "invalid packet_size, frames_per_packet"
            spxp.packet_size = 0;
            return Err(AVERROR_INVALIDDATA);
        }
        if frames_per_packet != 0 {
            // C int multiply; bounded by the check above.
            spxp.packet_size = spxp.packet_size.wrapping_mul(frames_per_packet);
        }

        // ff_alloc_extradata + memcpy: the whole identification packet.
        st.codecpar.extradata = p.to_vec();

        set_pts_info(st, 1, st.codecpar.sample_rate as u32);
    } else {
        // ff_vorbis_stream_comment(s, st, p, os->psize); the return value is
        // ignored upstream.
        let p = os.buf[os.pstart..os.pstart + os.psize].to_vec();
        vorbis::stream_comment(st, &p);
    }

    spxp.seq += 1;
    Ok(1)
}

/// `speex_packet` (`ogg_codec.packet` for `"Speex   "`).
///
/// Two quirks are reproduced exactly:
/// - when the very first audio packet starts (`lastpts == 0`) on a page with
///   a granule, its PTS/DTS are reconstructed from the *end* of the page:
///   `granule - packet_size * packets_on_page`;
/// - on the EOS page, the final packet's duration is the page granule minus
///   the previous page granule minus the nominal size of the other packets
///   on the page, so encoder-delay leftovers are trimmed exactly like C.
///
/// # Errors
///
/// `AVERROR_INVALIDDATA` if the stream has no Speex private state.
pub fn speex_packet(
    d: &mut OggDemuxer,
    _ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    let os = &mut d.streams[idx];
    let packets = ogg_page_packets(os);
    let Some(CodecPrivate::Speex(spxp)) = os.private.as_ref() else {
        return Err(AVERROR_INVALIDDATA);
    };
    let packet_size = spxp.packet_size;

    if os.flags & OGG_FLAG_EOS != 0 && os.lastpts != AV_NOPTS_VALUE && os.granule > 0 {
        // First packet of the final page: the next-to-last granule position
        // is only known here. C evaluates `granule - lastpts - packet_size *
        // (packets - 1)` in uint64_t and truncates the result into `int`.
        let duration =
            os.granule
                .wrapping_sub(os.lastpts as u64)
                .wrapping_sub(packet_size.wrapping_mul(packets - 1) as u64) as i32;
        if let Some(CodecPrivate::Speex(spxp)) = os.private.as_mut() {
            spxp.final_packet_duration = duration;
        }
    }

    if os.lastpts == 0 && os.granule > 0 {
        // First packet: walk back from the page granule.
        let pts = os
            .granule
            .wrapping_sub(packet_size.wrapping_mul(packets) as u64) as i64;
        os.lastpts = pts;
        os.lastdts = pts;
    }

    let final_packet_duration = match os.private.as_ref() {
        Some(CodecPrivate::Speex(spxp)) => spxp.final_packet_duration,
        _ => 0,
    };
    if os.flags & OGG_FLAG_EOS != 0 && os.segp == os.nsegs && final_packet_duration != 0 {
        os.pduration = final_packet_duration;
    } else {
        os.pduration = packet_size;
    }

    Ok(0)
}

/// `ogg_build_speex_headers`: identification header (extradata truncated to
/// 80 bytes with `extra_headers` zeroed) plus the Vorbis comment block.
///
/// # Errors
///
/// `AVERROR_INVALIDDATA` when the extradata is shorter than
/// [`SPEEX_HEADER_SIZE`].
pub fn build_speex_headers(
    par: &AVCodecParameters,
    oggstream: &mut OggStreamContext,
    bitexact: bool,
    meta: &[(String, String)],
) -> Result<(), i32> {
    if par.extradata.len() < SPEEX_HEADER_SIZE {
        return Err(AVERROR_INVALIDDATA);
    }

    // first packet: Speex header
    let mut h = par.extradata[..SPEEX_HEADER_SIZE].to_vec();
    // AV_WL32(&header[0][68], 0): set extra_headers to 0.
    h[68..72].copy_from_slice(&0u32.to_le_bytes());
    oggstream.header_len[0] = SPEEX_HEADER_SIZE;
    oggstream.header[0] = Some(h);

    // second packet: VorbisComment (offset 0, no framing bit)
    let p = crate::mux::write_vorbiscomment(0, bitexact, meta, false);
    oggstream.header_len[1] = p.len();
    oggstream.header[1] = Some(p);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::OggStream;
    use crate::mux::OggMuxer;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::OutputFormat;

    fn ident_packet(rate: i32, channels: i32, frame_size: i32, fpp: i32) -> Vec<u8> {
        let mut h = Vec::with_capacity(SPEEX_HEADER_SIZE);
        h.extend_from_slice(b"Speex   ");
        let mut version = [0u8; 20];
        version[..5].copy_from_slice(b"1.2.1");
        h.extend_from_slice(&version);
        for v in [
            1i32, 80, rate, 1, 4, channels, 27800, frame_size, 0, fpp, 0, 0, 0,
        ] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(h.len(), SPEEX_HEADER_SIZE);
        h
    }

    fn demux_with_packet(pkt: &[u8]) -> (OggDemuxer, AVFormatContext) {
        let mut d = OggDemuxer::new();
        let mut os = OggStream::new(0);
        os.buf = pkt.to_vec();
        os.buf.resize(pkt.len() + 64, 0); // AV_INPUT_BUFFER_PADDING_SIZE
        os.psize = pkt.len();
        d.streams.push(os);
        let mut ctx = AVFormatContext::new("t.ogg");
        ctx.new_stream();
        (d, ctx)
    }

    #[test]
    fn parse_header_reads_all_fields() {
        let h = SpeexHeader::parse(&ident_packet(16000, 2, 320, 1)).unwrap();
        assert_eq!(h.version, "1.2.1");
        assert_eq!(h.rate, 16000);
        assert_eq!(h.mode, 1);
        assert_eq!(h.nb_channels, 2);
        assert_eq!(h.bitrate, 27800);
        assert_eq!(h.frame_size, 320);
        assert_eq!(h.vbr, 0);
        assert_eq!(h.frames_per_packet, 1);
        assert_eq!(h.header_size, 80);
        // Upstream's check is psize < 68, not the full 80 bytes.
        assert!(SpeexHeader::parse(&ident_packet(16000, 1, 320, 1)[..67]).is_none());
        assert!(SpeexHeader::parse(&ident_packet(16000, 1, 320, 1)[..68]).is_some());
    }

    #[test]
    fn header_sets_codecpar_and_extradata() {
        let pkt = ident_packet(16000, 1, 320, 1);
        let (mut d, mut ctx) = demux_with_packet(&pkt);
        assert_eq!(speex_header(&mut d, &mut ctx, 0).unwrap(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_SPEEX);
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.sample_rate, 16000);
        assert_eq!(st.codecpar.ch_layout, ChannelLayout::from_mask(0x4));
        assert_eq!(st.time_base, AVRational::new(1, 16000));
        assert_eq!(st.codecpar.extradata, pkt);
        let os = &d.streams[0];
        let CodecPrivate::Speex(spxp) = os.private.as_ref().unwrap() else {
            panic!("speex private");
        };
        assert_eq!(spxp.packet_size, 320);
        assert_eq!(spxp.seq, 1);
    }

    #[test]
    fn header_rejects_invalid_identification() {
        let (mut d, mut ctx) = demux_with_packet(&ident_packet(0, 1, 320, 1));
        assert_eq!(
            speex_header(&mut d, &mut ctx, 0).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        let (mut d, mut ctx) = demux_with_packet(&ident_packet(16000, 3, 320, 1));
        assert_eq!(
            speex_header(&mut d, &mut ctx, 0).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        let (mut d, mut ctx) = demux_with_packet(&ident_packet(16000, 1, -1, 1));
        assert_eq!(
            speex_header(&mut d, &mut ctx, 0).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // packet_size * frames_per_packet > INT32_MAX / 256
        let (mut d, mut ctx) = demux_with_packet(&ident_packet(16000, 1, 1 << 20, 8));
        assert_eq!(
            speex_header(&mut d, &mut ctx, 0).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn frames_per_packet_scales_packet_size() {
        let (mut d, mut ctx) = demux_with_packet(&ident_packet(16000, 1, 320, 2));
        assert_eq!(speex_header(&mut d, &mut ctx, 0).unwrap(), 1);
        let CodecPrivate::Speex(spxp) = d.streams[0].private.as_ref().unwrap() else {
            panic!("speex private");
        };
        assert_eq!(spxp.packet_size, 640);
    }

    #[test]
    fn comment_header_parses_metadata_then_ends_headers() {
        let pkt = ident_packet(16000, 1, 320, 1);
        let (mut d, mut ctx) = demux_with_packet(&pkt);
        assert_eq!(speex_header(&mut d, &mut ctx, 0).unwrap(), 1);

        let mut comment = Vec::new();
        crate::vorbiscomment::write_comment(
            &mut comment,
            &[("artist".to_string(), "oracle".to_string())],
            "Encoded with Speex 1.2.1",
        );
        {
            let os = &mut d.streams[0];
            os.pstart = 0;
            os.psize = comment.len();
            os.buf = comment;
            os.buf.resize(os.psize + 64, 0);
        }
        assert_eq!(speex_header(&mut d, &mut ctx, 0).unwrap(), 1);
        assert_eq!(
            ctx.streams[0].metadata,
            vec![("artist".to_string(), "oracle".to_string())]
        );

        // Third header call: seq > 1, the packet becomes data.
        assert_eq!(speex_header(&mut d, &mut ctx, 0).unwrap(), 0);
    }

    /// A demuxer stream whose current page holds `segments` and whose packet
    /// sizes are one byte each.
    fn demux_with_page(segments: &[u8], granule: u64) -> (OggDemuxer, AVFormatContext) {
        let mut d = OggDemuxer::new();
        let mut os = OggStream::new(0);
        os.buf = vec![0u8; segments.len() + 64];
        os.nsegs = segments.len() as i32;
        os.segments[..segments.len()].copy_from_slice(segments);
        os.granule = granule;
        os.private = Some(CodecPrivate::Speex(SpeexPrivate {
            packet_size: 320,
            ..Default::default()
        }));
        d.streams.push(os);
        let mut ctx = AVFormatContext::new("t.ogg");
        ctx.new_stream();
        (d, ctx)
    }

    #[test]
    fn page_packets_counts_terminated_segments() {
        let mut os = OggStream::new(0);
        os.nsegs = 4;
        os.segments[..4].copy_from_slice(&[255, 255, 0, 10]);
        // 255,255,0 is one packet (exact 510-byte boundary), 10 is another.
        assert_eq!(ogg_page_packets(&os), 2);
    }

    #[test]
    fn first_packet_pts_is_reconstructed_from_the_page_granule() {
        // One page, two complete packets: the page granule is the end of the
        // second packet, so the first pts is 497 - 320*2 = -143.
        let (mut d, mut ctx) = demux_with_page(&[1, 1], 497);
        d.streams[0].lastpts = 0;
        speex_packet(&mut d, &mut ctx, 0).unwrap();
        assert_eq!(d.streams[0].lastpts, -143);
        assert_eq!(d.streams[0].lastdts, -143);
        assert_eq!(d.streams[0].pduration, 320);
    }

    #[test]
    fn eos_page_trims_the_final_packet_duration() {
        // Two pages: a regular page whose granule is 7680 and the EOS page
        // holding one packet, granule 7857 => final duration 177.
        let (mut d, mut ctx) = demux_with_page(&[1], 7857);
        d.streams[0].flags = OGG_FLAG_EOS;
        d.streams[0].lastpts = 7680;
        d.streams[0].segp = 1; // the packet consumed the only segment
        speex_packet(&mut d, &mut ctx, 0).unwrap();
        assert_eq!(d.streams[0].pduration, 177);
    }

    #[test]
    fn non_eos_packet_duration_is_packet_size() {
        let (mut d, mut ctx) = demux_with_page(&[1], 497);
        d.streams[0].lastpts = -143;
        speex_packet(&mut d, &mut ctx, 0).unwrap();
        assert_eq!(d.streams[0].pduration, 320);
        assert_eq!(d.streams[0].lastpts, -143);
    }

    fn mux_ctx(extradata: Vec<u8>, meta: &[(&str, &str)]) -> AVFormatContext {
        let mut ctx = AVFormatContext::new("t.spx");
        ctx.flags = rustmpeg_format_core::context::flags::BITEXACT;
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_SPEEX;
        st.codecpar.sample_rate = 16000;
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
        st.codecpar.extradata = extradata;
        st.time_base = AVRational::new(1, 16000);
        st.metadata = meta
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        ctx
    }

    fn mux_all(ctx: &mut AVFormatContext, packets: &[(i64, i64, Vec<u8>)]) -> Vec<u8> {
        let mut muxer = OggMuxer::new();
        muxer.set_serial_offset(0);
        let mut out = MemoryIo::new_writable();
        muxer.write_header(ctx, &mut out).unwrap();
        for (pts, duration, data) in packets {
            let mut pkt = rustmpeg_util::AVPacket::new(data);
            pkt.pts = *pts;
            pkt.dts = *pts;
            pkt.duration = *duration;
            pkt.stream_index = 0;
            muxer.write_packet(ctx, &mut out, &pkt).unwrap();
        }
        muxer.write_trailer(ctx, &mut out).unwrap();
        out.into_bytes()
    }

    fn pages(data: &[u8]) -> Vec<(u8, i64, Vec<u8>)> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < data.len() {
            assert_eq!(&data[pos..pos + 4], b"OggS");
            let flags = data[pos + 5];
            let granule = i64::from_le_bytes(data[pos + 6..pos + 14].try_into().unwrap());
            let nsegs = data[pos + 26] as usize;
            let size: usize = data[pos + 27..pos + 27 + nsegs]
                .iter()
                .map(|&s| s as usize)
                .sum();
            let start = pos + 27 + nsegs;
            out.push((flags, granule, data[start..start + size].to_vec()));
            pos = start + size;
        }
        out
    }

    #[test]
    fn build_headers_zeroes_extra_headers_and_writes_comment() {
        let mut ident = ident_packet(16000, 1, 320, 1);
        ident[68..72].copy_from_slice(&3u32.to_le_bytes());
        let mut ctx = mux_ctx(ident.clone(), &[("title", "t")]);
        let bytes = mux_all(&mut ctx, &[]);
        let p = pages(&bytes);
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].0 & 2, 2, "BOS on the identification page");
        assert_eq!(p[0].2.len(), SPEEX_HEADER_SIZE);
        assert_eq!(&p[0].2[68..72], &0u32.to_le_bytes());
        // The rest of the identification header is copied verbatim.
        assert_eq!(&p[0].2[..68], &ident[..68]);
        assert_eq!(&p[0].2[72..], &ident[72..]);
        // Comment packet: vendor "ffmpeg" and the metadata, no magic and no
        // framing bit.
        let mut expected = Vec::new();
        crate::vorbiscomment::write_comment(
            &mut expected,
            &[("title".to_string(), "t".to_string())],
            "ffmpeg",
        );
        assert_eq!(p[1].2, expected);
    }

    #[test]
    fn build_headers_rejects_short_extradata() {
        let mut oggstream = OggStreamContext::new(0);
        let par = AVCodecParameters {
            extradata: vec![0u8; SPEEX_HEADER_SIZE - 1],
            ..Default::default()
        };
        assert_eq!(
            build_speex_headers(&par, &mut oggstream, true, &[]).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn data_page_granule_is_pts_plus_duration() {
        let mut ctx = mux_ctx(ident_packet(16000, 1, 320, 1), &[]);
        let bytes = mux_all(
            &mut ctx,
            &[(-143, 320, vec![1u8; 70]), (177, 320, vec![2u8; 70])],
        );
        let p = pages(&bytes);
        assert_eq!(p.len(), 3);
        assert_eq!(p[2].1, 497, "granule = pts + duration");
        assert_eq!(p[2].0 & 4, 4, "EOS on the last page");
    }
}
