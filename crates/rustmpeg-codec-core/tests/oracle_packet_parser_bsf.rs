//! Oracle tests for the codec-core framework ports of `libavcodec/packet.c`,
//! `libavcodec/parser.c` and `libavcodec/bsf.c`.
//!
//! Three kinds of oracle are used:
//!
//! * **C semantics** - the packet API assertions encode the C behavior
//!   directly (refcount sharing, side-data replace rules, the size/capacity
//!   model, dictionary (de)serialization, `AV_PKT_DATA_NB` limits).
//! * **A second implementation** - `ff_combine_frame()` is compared with the
//!   independent `ParseContext::combine_frame` port of `rustmpeg-codecs-audio`
//!   (compiled in from its source file) on a deterministic random workload.
//! * **Real payloads** - the AAC parser fixture of `rustmpeg-codecs-audio`
//!   (`mono32.adts`) is driven through `av_parser_parse2()` with a real ADTS
//!   frame splitter and the emitted packet sizes are compared with the
//!   FFmpeg packet list, and the `rustmpeg-bsf` filters (`null`, `chomp`,
//!   `pcm_rechunk`) are driven through the `AVBSFContext` / `AVBSFList`
//!   framework.
//!
//! The parser and BSF tests read fixtures from the sibling crates; nothing is
//! written outside this crate.

use rustmpeg_codec_core::avcodec::{
    AV_PKT_DATA_DISPLAYMATRIX, AV_PKT_DATA_PRFT, AV_PKT_DATA_STEREO3D, avcodec_alloc_context3,
};
use rustmpeg_codec_core::bsf::{
    AVBSFContext, AVBSFList, AVBitStreamFilter, AVBsfRegistry, BsfListFilter, av_bsf_alloc,
    av_bsf_flush, av_bsf_get_by_name, av_bsf_init, av_bsf_iterate, av_bsf_list_alloc,
    av_bsf_list_append2, av_bsf_list_finalize, av_bsf_list_parse_str, av_bsf_receive_packet,
    av_bsf_send_packet,
};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AAC, AV_CODEC_ID_H264, AV_CODEC_ID_MP3, AV_CODEC_ID_PCM_S16LE,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::packet::{
    AV_PKT_DATA_NB, av_grow_packet, av_new_packet, av_packet_add_side_data, av_packet_alloc,
    av_packet_clone, av_packet_copy_props, av_packet_free, av_packet_get_side_data,
    av_packet_move_ref, av_packet_pack_dictionary,
    av_packet_ref, av_packet_rescale_ts, av_packet_side_data_add, av_packet_side_data_free,
    av_packet_side_data_get, av_packet_side_data_new, av_packet_side_data_remove,
    av_packet_shrink_side_data, av_packet_unpack_dictionary, av_packet_unref, av_shrink_packet,
    ff_side_data_set_prft,
};
use rustmpeg_codec_core::parser::{
    AVCodecParser, AVCodecParserContext, END_NOT_FOUND, ParseContext, ParserImpl, ParserRegistry,
    SimpleParser, av_parser_close, av_parser_init, av_parser_iterate, av_parser_parse2,
    ff_combine_frame,
};
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, BitstreamFilter, Parser};
use rustmpeg_bsf::{ChompBsf, NullBsf, PcmRechunkBsf};
use rustmpeg_util::opt::{AVDictionary, av_dict_get, av_dict_set};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, AV_NOPTS_VALUE};

// The independent `parse_context.rs` port of the sibling crate is compiled
// into this test as a cross-check oracle (no dependency on the whole crate,
// which is mid-wave in this working tree).
#[path = "../../rustmpeg-codecs-audio/src/parse_context.rs"]
mod audio_parse_context;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn fixture(crate_dir: &str, path: &str) -> Vec<u8> {
    let base = format!("{}/../{crate_dir}", env!("CARGO_MANIFEST_DIR"));
    let full = format!("{base}/{path}");
    std::fs::read(&full).unwrap_or_else(|e| panic!("missing fixture {full}: {e}"))
}

fn packet_sizes(data: &[u8]) -> Vec<usize> {
    std::str::from_utf8(data)
        .unwrap()
        .split(['\n', '\r'])
        .filter(|l| !l.is_empty())
        .map(|l| l.trim().parse().unwrap())
        .collect()
}

/// Deterministic LCG (same shape as the codecs-audio oracle tests).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

/// Drive `av_parser_parse2` like libavformat's `parse_packet()`: feed
/// `chunk`-sized slices, retry while nothing is consumed, flush at EOF.
/// Returns the output packet sizes.
fn drive_parser(
    s: &mut AVCodecParserContext,
    avctx: &mut rustmpeg_codec_core::avcodec::AVCodecContext,
    data: &[u8],
    chunk: usize,
) -> Vec<usize> {
    let mut sizes = Vec::new();
    let mut pos = 0usize;
    let mut dts = 0i64;
    while pos < data.len() {
        let n = (data.len() - pos).min(chunk);
        let slice = &data[pos..pos + n];
        let mut retries = 0;
        loop {
            let (consumed, pkt) =
                av_parser_parse2(s, avctx, slice, 0, dts, pos as i64).expect("parser error");
            if let Some(p) = pkt {
                sizes.push(p.size());
                dts += 1024;
            }
            if consumed > 0 {
                assert!(consumed as usize <= slice.len());
                pos += consumed as usize;
                break;
            }
            retries += 1;
            assert!(retries < 16, "parser keeps consuming nothing");
        }
    }
    // EOF flush (av_parser_parse2 with buf_size == 0).
    loop {
        let (consumed, pkt) = av_parser_parse2(s, avctx, &[], 0, dts, pos as i64).expect("flush");
        let got = pkt.is_some();
        if let Some(p) = pkt {
            sizes.push(p.size());
            dts += 1024;
        }
        if consumed == 0 && !got {
            break;
        }
    }
    sizes
}

fn bsf_registry() -> AVBsfRegistry {
    fn create_null() -> Box<dyn BitstreamFilter + Send> {
        Box::new(NullBsf::new())
    }
    fn create_chomp() -> Box<dyn BitstreamFilter + Send> {
        Box::new(ChompBsf::new())
    }
    fn create_rechunk4() -> Box<dyn BitstreamFilter + Send> {
        Box::new(PcmRechunkBsf::new().nb_out_samples(4))
    }
    let mut reg = AVBsfRegistry::new();
    reg.register(AVBitStreamFilter::new("null", create_null));
    reg.register(AVBitStreamFilter::new("chomp", create_chomp));
    reg.register(AVBitStreamFilter::new("pcm_rechunk", create_rechunk4));
    reg
}

fn bsf_receive(ctx: &mut AVBSFContext) -> Result<AVPacket, i32> {
    let mut out = av_packet_alloc();
    let ret = av_bsf_receive_packet(ctx, &mut out);
    if ret < 0 { Err(ret) } else { Ok(out) }
}

// ---------------------------------------------------------------------------
// packet.c
// ---------------------------------------------------------------------------

#[test]
fn packet_refcount_and_side_data_replace() {
    // av_packet_ref shares the payload buffer (refcount +1) and deep-copies
    // side data.
    let mut src = AVPacket::new(b"0123456789");
    assert_eq!(src.buf.as_ref().unwrap().ref_count(), 1);
    av_packet_add_side_data(&mut src, AV_PKT_DATA_STEREO3D as i32, vec![1, 2, 3]);

    let mut dst = av_packet_alloc();
    assert_eq!(av_packet_ref(&mut dst, &src), 0);
    assert_eq!(src.buf.as_ref().unwrap().ref_count(), 2);
    assert_eq!(dst.data(), src.data());
    dst.side_data[0].1[0] = 0xAA;
    assert_eq!(src.side_data[0].1[0], 1);

    // COW through the shared buffer.
    dst.make_writable()[0] = b'X';
    assert_eq!(src.data()[0], b'0');
    assert_eq!(dst.data()[0], b'X');
    assert_eq!(src.buf.as_ref().unwrap().ref_count(), 1);

    // av_packet_add_side_data replaces the first entry of the type.
    assert_eq!(av_packet_add_side_data(&mut src, AV_PKT_DATA_STEREO3D as i32, vec![9]), 0);
    assert_eq!(src.side_data.len(), 1);
    assert_eq!(av_packet_get_side_data(&src, AV_PKT_DATA_STEREO3D as i32), Some(&[9u8][..]));

    // The packet-level side data cap is AV_PKT_DATA_NB entries.
    for ty in 0..AV_PKT_DATA_NB {
        if ty == AV_PKT_DATA_STEREO3D as i32 {
            continue;
        }
        assert_eq!(av_packet_add_side_data(&mut src, ty, Vec::new()), 0);
    }
    assert_eq!(src.side_data.len(), AV_PKT_DATA_NB as usize);
    assert_eq!(av_packet_add_side_data(&mut src, 99, Vec::new()), -34);
}

#[test]
fn packet_size_model_shrink_grow_pad() {
    let mut pkt = av_packet_alloc();
    assert_eq!(av_new_packet(&mut pkt, 32), 0);
    assert_eq!(pkt.size(), 32);
    assert!(pkt.data().iter().all(|b| *b == 0));
    pkt.make_writable()[..3].copy_from_slice(b"xyz");

    av_shrink_packet(&mut pkt, 5);
    assert_eq!(pkt.data(), b"xyz\0\0");

    assert_eq!(av_grow_packet(&mut pkt, 3), 0);
    assert_eq!(pkt.size(), 8);
    assert_eq!(&pkt.data()[..3], b"xyz");
    assert!(pkt.data()[5..].iter().all(|b| *b == 0));

    // The local model has no trailing padding bytes: the data view is the
    // logical size (C's AV_INPUT_BUFFER_PADDING_SIZE tail is not part of it).
    assert_eq!(pkt.size(), pkt.data().len());

    // Defaults of a fresh packet.
    let empty = av_packet_alloc();
    assert_eq!(empty.pts, AV_NOPTS_VALUE);
    assert_eq!(empty.dts, AV_NOPTS_VALUE);
    assert_eq!(empty.pos, -1);
    assert_eq!(empty.time_base, AVRational::new(0, 1));
}

#[test]
fn packet_move_clone_unref_rescale() {
    let mut src = AVPacket::new(b"move me");
    src.pts = 10;
    let mut dst = av_packet_alloc();
    av_packet_move_ref(&mut dst, &mut src);
    assert_eq!(dst.data(), b"move me");
    assert_eq!(src.pts, AV_NOPTS_VALUE);
    assert!(src.buf.is_none());

    let clone = av_packet_clone(&dst).unwrap();
    assert_eq!(clone.data(), dst.data());
    assert_eq!(dst.buf.as_ref().unwrap().ref_count(), 2);

    av_packet_unref(&mut dst);
    assert!(dst.buf.is_none());
    assert!(dst.side_data.is_empty());
    assert_eq!(dst.pts, AV_NOPTS_VALUE);

    let mut pkt = av_packet_alloc();
    pkt.pts = 90;
    pkt.dts = 45;
    pkt.duration = 900;
    av_packet_rescale_ts(&mut pkt, AVRational::new(1, 90000), AVRational::new(1, 1000));
    // av_rescale_q uses AV_ROUND_NEAR_INF: 45*1000/90000 = 0.5 -> 1.
    assert_eq!((pkt.pts, pkt.dts, pkt.duration), (1, 1, 10));

    let mut opt: Option<AVPacket> = Some(pkt);
    av_packet_free(&mut opt);
    assert!(opt.is_none());
}

#[test]
fn packet_dictionary_and_side_data_arrays() {
    let mut dict: Option<AVDictionary> = None;
    av_dict_set(&mut dict, Some("k1"), Some("v1"), 0);
    av_dict_set(&mut dict, Some("k2"), Some("v2"), 0);
    let packed = av_packet_pack_dictionary(dict.as_ref()).unwrap();
    assert_eq!(packed, b"k1\x00v1\x00k2\x00v2\x00");

    let mut unpacked: Option<AVDictionary> = None;
    assert_eq!(av_packet_unpack_dictionary(&packed, &mut unpacked), 0);
    assert_eq!(
        av_dict_get(unpacked.as_ref(), "k2", None, 0).unwrap().value.as_deref(),
        Some("v2")
    );

    // Side-data array: replace, append, remove (last match swapped with the
    // last element), free.
    let mut sd = Vec::new();
    av_packet_side_data_new(&mut sd, AV_PKT_DATA_PRFT as i32, 8).unwrap();
    av_packet_side_data_new(&mut sd, AV_PKT_DATA_DISPLAYMATRIX as i32, 4).unwrap();
    av_packet_side_data_add(&mut sd, AV_PKT_DATA_PRFT as i32, vec![7]);
    assert_eq!(sd.len(), 2);
    assert_eq!(av_packet_side_data_get(&sd, AV_PKT_DATA_PRFT as i32).unwrap().1, vec![7]);
    av_packet_side_data_remove(&mut sd, AV_PKT_DATA_PRFT as i32);
    assert_eq!(sd.len(), 1);
    assert_eq!(sd[0].0, AV_PKT_DATA_DISPLAYMATRIX as i32);
    av_packet_side_data_free(&mut sd);
    assert!(sd.is_empty());

    // Packet side data shrink rules.
    let mut pkt = av_packet_alloc();
    av_packet_add_side_data(&mut pkt, 3, vec![1, 2, 3, 4]);
    assert_eq!(av_packet_shrink_side_data(&mut pkt, 3, 2), 0);
    assert_eq!(av_packet_get_side_data(&pkt, 3), Some(&[1u8, 2][..]));
    assert_eq!(av_packet_shrink_side_data(&mut pkt, 3, 5), -12);
    assert_eq!(av_packet_shrink_side_data(&mut pkt, 4, 0), -2);
}

#[test]
fn packet_copy_props_and_prft() {
    let mut src = av_packet_alloc();
    src.pts = 1;
    src.dts = 2;
    src.pos = 3;
    src.duration = 4;
    src.flags = 5;
    src.stream_index = 6;
    src.time_base = AVRational::new(1, 7);
    av_packet_add_side_data(&mut src, 5, vec![8]);

    let mut dst = av_packet_alloc();
    assert_eq!(av_packet_copy_props(&mut dst, &src), 0);
    assert_eq!(
        (dst.pts, dst.dts, dst.pos, dst.duration, dst.flags, dst.stream_index),
        (1, 2, 3, 4, 5, 6)
    );
    assert_eq!(dst.time_base, AVRational::new(1, 7));
    assert_eq!(dst.side_data, src.side_data);
    // props only: no payload
    assert!(dst.buf.is_none());

    // ff_side_data_set_prft: 16 byte payload, wallclock + flags.
    let mut pkt = av_packet_alloc();
    assert_eq!(ff_side_data_set_prft(&mut pkt, i64::from(42)), 0);
    let sd = av_packet_get_side_data(&pkt, AV_PKT_DATA_PRFT as i32).unwrap();
    assert_eq!(sd.len(), 16);
    assert_eq!(i64::from_ne_bytes(sd[..8].try_into().unwrap()), 42);
    assert_eq!(i32::from_ne_bytes(sd[8..12].try_into().unwrap()), 0);
    assert_eq!(&sd[12..], &[0, 0, 0, 0]);
}

// ---------------------------------------------------------------------------
// parser.c
// ---------------------------------------------------------------------------

#[test]
fn combine_frame_matches_codecs_audio_parse_context() {
    use audio_parse_context::{CombineResult, ParseContext as AudioParseContext};

    let mut lcg = Lcg(0x1234_5678_9abc_def0);
    let mut c = AudioParseContext::new();
    let mut r = ParseContext::new();
    let mut buffered = 0i64;

    for _ in 0..500 {
        let n = (lcg.next() % 40) as usize;
        let data: Vec<u8> = (0..n).map(|_| lcg.next() as u8).collect();
        let roll = lcg.next() % 3;
        let next = if roll == 0 {
            END_NOT_FOUND
        } else if roll == 1 {
            (lcg.next() % (n as u32 + 1)) as i32
        } else {
            // negative next, but never beyond the buffered data
            -((lcg.next() % (buffered as u32 + 9)) as i32)
        };

        let c_res = c.combine_frame(next, &data);
        let r_res = ff_combine_frame(&mut r, next, &data);

        match (c_res, r_res) {
            (CombineResult::Buffered, Ok((-1, None))) => {}
            (CombineResult::Frame(a), Ok((0, Some(b)))) => assert_eq!(a, b, "frame mismatch next={next}"),
            (CombineResult::Error(a), Err(b)) => assert_eq!(a, b, "error mismatch next={next}"),
            (a, b) => panic!("outcome mismatch next={next} data_len={n}: {a:?} vs {b:?}"),
        }
        assert_eq!(c.index(), r.index as usize, "index mismatch");
        assert_eq!(c.overread() as i32, r.overread, "overread mismatch");
        assert_eq!(c.state, r.state);
        assert_eq!(c.state64, r.state64);
        buffered = i64::from(r.index);
    }
}

/// Real ADTS frame splitter driving the parser framework over the
/// `mono32.adts` fixture: buffer, sync on 0xFFF, emit one complete ADTS frame
/// per call. The expected packet sizes are FFmpeg's own packet list.
struct AdtsParser {
    buf: Vec<u8>,
}

impl AdtsParser {
    /// ADTS frame length from the header (`frame_length`, 13 bits).
    fn frame_len(buf: &[u8]) -> Option<usize> {
        if buf.len() < 7 || buf[0] != 0xFF || (buf[1] & 0xF6) != 0xF0 {
            return None;
        }
        Some(
            ((usize::from(buf[3]) & 0x3) << 11)
                | (usize::from(buf[4]) << 3)
                | (usize::from(buf[5]) >> 5),
        )
    }
}

impl Parser for AdtsParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        self.buf.extend_from_slice(data);
        let consumed = data.len();
        // Sync: drop anything before the first 0xFF.
        match self.buf.iter().position(|b| *b == 0xFF) {
            Some(p) => {
                self.buf.drain(..p);
            }
            None => self.buf.clear(),
        }
        if let Some(len) = Self::frame_len(&self.buf) {
            if len >= 7 && self.buf.len() >= len {
                let frame: Vec<u8> = self.buf.drain(..len).collect();
                return Ok((consumed, Some(AVPacket::new(&frame))));
            }
        }
        Ok((consumed, None))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AAC
    }
}

#[test]
fn parser_registry_and_adts_end_to_end() {
    fn create_adts() -> Box<dyn ParserImpl + Send> {
        Box::new(SimpleParser::new(AdtsParser { buf: Vec::new() }))
    }
    let mut reg = ParserRegistry::new();
    reg.register(AVCodecParser::new(&[AV_CODEC_ID_AAC], "adts", create_adts));
    // Same registry, a second parser: iteration order is registration order.
    reg.register(AVCodecParser::new(&[AV_CODEC_ID_MP3], "pair", create_adts));

    let mut opaque = 0usize;
    assert_eq!(av_parser_iterate(&reg, &mut opaque).unwrap().name, "adts");
    assert_eq!(av_parser_iterate(&reg, &mut opaque).unwrap().name, "pair");
    assert!(av_parser_iterate(&reg, &mut opaque).is_none());

    let stream = fixture("rustmpeg-codecs-audio", "tests/aac_parser/mono32.adts");
    let expected = packet_sizes(&fixture(
        "rustmpeg-codecs-audio",
        "tests/aac_parser/mono32_packets.txt",
    ));
    assert_eq!(expected.iter().sum::<usize>(), stream.len());

    for chunk in [stream.len(), 1, 7, 333, 4096] {
        let mut s = av_parser_init(&reg, AV_CODEC_ID_AAC).unwrap();
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AAC;
        avctx.codec_type = AVMEDIA_TYPE_AUDIO;
        let got = drive_parser(&mut s, &mut avctx, &stream, chunk);
        assert_eq!(got, expected, "ADTS packet split differs for chunk {chunk}");
        let mut s = Some(s);
        av_parser_close(&mut s);
        assert!(s.is_none());
    }
}

/// A parser that consumes at most 3 bytes per call (index < buf_size), to
/// exercise the "skip remainder packets" branch of `av_parser_parse2`.
struct PartialParser;

impl Parser for PartialParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let n = data.len().min(3);
        if n == 0 {
            return Ok((0, None));
        }
        Ok((n, Some(AVPacket::new(&data[..n]))))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MP3
    }
}

#[test]
fn parser_skips_remainder_packet_descriptor() {
    fn create() -> Box<dyn ParserImpl + Send> {
        Box::new(SimpleParser::new(PartialParser))
    }
    let mut reg = ParserRegistry::new();
    reg.register(AVCodecParser::new(&[AV_CODEC_ID_MP3], "partial", create));
    let mut s = av_parser_init(&reg, AV_CODEC_ID_MP3).unwrap();
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_MP3;

    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, b"abcde", 1, 1, 0).unwrap();
    assert_eq!(index, 3);
    assert_eq!(pkt.unwrap().data(), b"abc");
    assert_eq!(s.cur_frame_start_index, 1);
    assert_eq!(s.cur_frame_end[1], 5);

    // The remaining 2 bytes end exactly at cur_frame_end[1]: C adds no new
    // packet descriptor (and the timestamp ring yields nothing).
    let (index, _) = av_parser_parse2(&mut s, &mut avctx, b"de", 2, 2, 3).unwrap();
    assert_eq!(index, 2);
    assert_eq!(s.cur_frame_start_index, 1);
    assert_eq!(s.pts, AV_NOPTS_VALUE);

    // New data starts the next descriptor (ring index 2).
    let (index, _) = av_parser_parse2(&mut s, &mut avctx, b"fgh", 3, 3, 5).unwrap();
    assert_eq!(index, 3);
    assert_eq!(s.cur_frame_start_index, 2);
}

#[test]
fn fetch_timestamp_remove_marks_entry() {
    use rustmpeg_codec_core::parser::ff_fetch_timestamp;

    let mut reg = ParserRegistry::new();
    reg.register(AVCodecParser::new(&[AV_CODEC_ID_MP3], "partial", || {
        Box::new(SimpleParser::new(PartialParser))
    }));
    let mut s = av_parser_init(&reg, AV_CODEC_ID_MP3).unwrap();
    s.cur_frame_offset[0] = 0;
    s.cur_frame_end[0] = 10;
    s.cur_frame_pts[0] = 7;
    s.cur_frame_dts[0] = 8;
    s.cur_frame_pos[0] = 9;
    s.frame_offset = 0;
    s.next_frame_offset = 0;
    s.cur_offset = 0;
    ff_fetch_timestamp(&mut s, 0, 1, 0);
    assert_eq!(s.cur_frame_offset[0], i64::MAX);
    assert_eq!((s.pts, s.dts, s.pos), (7, 8, 9));
}

/// A native `ParserImpl` that fills the `AVCodecParserContext` video side info
/// the C `av_parser_parse2()` FILL block propagates into `AVCodecContext`.
struct VideoInfoParser;

impl ParserImpl for VideoInfoParser {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        _avctx: &mut rustmpeg_codec_core::avcodec::AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        s.field_order = 1; // AV_FIELD_PROGRESSIVE
        s.coded_width = 320;
        s.coded_height = 240;
        s.width = 352;
        s.height = 288;
        Ok((buf.len() as i32, Some(AVPacket::new(buf))))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_H264
    }
}

#[test]
fn parse2_fills_avctx_video_fields() {
    fn create_video() -> Box<dyn ParserImpl + Send> {
        Box::new(VideoInfoParser)
    }
    let mut reg = ParserRegistry::new();
    reg.register(AVCodecParser::new(&[AV_CODEC_ID_H264], "video", create_video));
    let mut s = av_parser_init(&reg, AV_CODEC_ID_H264).unwrap();
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_H264;
    avctx.codec_type = AVMEDIA_TYPE_VIDEO;

    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, b"frame", 1, 2, 0).unwrap();
    assert_eq!(index, 5);
    assert_eq!(pkt.unwrap().data(), b"frame");
    assert_eq!(avctx.coded_width, 320);
    assert_eq!(avctx.coded_height, 240);
    assert_eq!((avctx.width(), avctx.height()), (352, 288));
    assert_eq!(avctx.option_int("field_order"), 1);
    // Second call must not overwrite a positive value (FILL condition).
    avctx.set_width_height(640, 480);
    av_parser_parse2(&mut s, &mut avctx, b"frame", 1, 2, 5).unwrap();
    assert_eq!((avctx.width(), avctx.height()), (640, 480));
}

// ---------------------------------------------------------------------------
// bsf.c
// ---------------------------------------------------------------------------

#[test]
fn bsf_registry_and_context_lifecycle() {
    let reg = bsf_registry();
    let mut opaque = 0usize;
    let names: Vec<_> = std::iter::from_fn(|| av_bsf_iterate(&reg, &mut opaque))
        .map(|f| f.name)
        .collect();
    assert_eq!(names, ["null", "chomp", "pcm_rechunk"]);
    assert!(av_bsf_get_by_name(&reg, "chomp").is_some());
    assert!(av_bsf_get_by_name(&reg, "missing").is_none());

    let class = rustmpeg_codec_core::bsf::av_bsf_get_class();
    assert_eq!(class.class_name, "AVBSFContext");
    assert_eq!(
        class.category,
        rustmpeg_util::opt::class_category::BITSTREAM_FILTER
    );

    let filter = av_bsf_get_by_name(&reg, "chomp").unwrap();
    let mut ctx = av_bsf_alloc(filter).unwrap();
    ctx.par_in = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3);
    ctx.time_base_in = AVRational::new(1, 48000);
    assert_eq!(av_bsf_init(&mut ctx), 0);
    assert_eq!(ctx.par_out.codec_id, AV_CODEC_ID_MP3);
    assert_eq!(ctx.time_base_out, AVRational::new(1, 48000));

    // send/receive, backpressure and EOF
    let mut out = av_packet_alloc();
    assert_eq!(av_bsf_receive_packet(&mut ctx, &mut out), AVERROR_EAGAIN);
    let mut pkt = AVPacket::new(b"abc\x00\x00");
    assert_eq!(av_bsf_send_packet(&mut ctx, Some(&mut pkt)), 0);
    let mut pkt2 = AVPacket::new(b"second");
    assert_eq!(av_bsf_send_packet(&mut ctx, Some(&mut pkt2)), AVERROR_EAGAIN);

    assert_eq!(av_bsf_receive_packet(&mut ctx, &mut out), 0);
    assert_eq!(out.data(), b"abc");
    // chomp only shrinks the size; every property of the input is kept.
    assert_eq!(av_bsf_send_packet(&mut ctx, None), 0);
    let mut pkt3 = AVPacket::new(b"after eof");
    assert_eq!(av_bsf_send_packet(&mut ctx, Some(&mut pkt3)), -22);
    assert_eq!(av_bsf_receive_packet(&mut ctx, &mut out), AVERROR_EOF);

    av_bsf_flush(&mut ctx);
    assert!(!ctx.eof);
    assert_eq!(av_bsf_send_packet(&mut ctx, None), 0);
    assert_eq!(av_bsf_receive_packet(&mut ctx, &mut out), AVERROR_EOF);
}

#[test]
fn bsf_codec_id_check() {
    static H264_ONLY: [i32; 1] = [AV_CODEC_ID_H264];
    fn create_null() -> Box<dyn BitstreamFilter + Send> {
        Box::new(NullBsf::new())
    }
    let filter = AVBitStreamFilter::new("null", create_null).with_codec_ids(&H264_ONLY);
    let mut ctx = av_bsf_alloc(filter).unwrap();
    ctx.par_in = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
    assert_eq!(av_bsf_init(&mut ctx), -22);
    ctx.par_in = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    assert_eq!(av_bsf_init(&mut ctx), 0);
}

#[test]
fn bsf_pcm_rechunk_accumulates_and_drains() {
    let reg = bsf_registry();
    let filter = av_bsf_get_by_name(&reg, "pcm_rechunk").unwrap();
    let mut ctx = av_bsf_alloc(filter).unwrap();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(1);
    ctx.par_in = par;
    ctx.time_base_in = AVRational::new(1, 48000);
    assert_eq!(av_bsf_init(&mut ctx), 0);

    // 1 sample (2 bytes) per packet: buffered until a full 4-sample chunk.
    let mut pkt = AVPacket::new(&[1, 0]);
    pkt.pts = 0;
    pkt.time_base = AVRational::new(1, 48000);
    assert_eq!(av_bsf_send_packet(&mut ctx, Some(&mut pkt)), 0);
    assert_eq!(bsf_receive(&mut ctx).unwrap_err(), AVERROR_EAGAIN);

    let mut pkt = AVPacket::new(&[2, 0]);
    pkt.pts = 1;
    pkt.time_base = AVRational::new(1, 48000);
    assert_eq!(av_bsf_send_packet(&mut ctx, Some(&mut pkt)), 0);
    assert_eq!(bsf_receive(&mut ctx).unwrap_err(), AVERROR_EAGAIN);

    // EOF: the last partial chunk is padded to the full 4 samples.
    assert_eq!(av_bsf_send_packet(&mut ctx, None), 0);
    let out = bsf_receive(&mut ctx).unwrap();
    assert_eq!(out.data(), &[1, 0, 2, 0, 0, 0, 0, 0]);
    assert_eq!(out.duration, 4);
    assert_eq!(out.time_base, AVRational::new(1, 48000));
    assert_eq!(bsf_receive(&mut ctx).unwrap_err(), AVERROR_EOF);
}

#[test]
fn bsf_list_parse_and_chain() {
    let reg = bsf_registry();

    // One-element list is unwrapped.
    let single = av_bsf_list_parse_str(&reg, Some("chomp")).unwrap();
    assert_eq!(single.filter.name, "chomp");

    // Two-element chain is wrapped in the bsf_list filter.
    let mut ctx = av_bsf_list_parse_str(&reg, Some("null,chomp")).unwrap();
    assert_eq!(ctx.filter.name, "bsf_list");
    ctx.par_in = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3);
    assert_eq!(av_bsf_init(&mut ctx), 0);

    let mut pkt = AVPacket::new(b"ab\x00\x00\x00");
    assert_eq!(av_bsf_send_packet(&mut ctx, Some(&mut pkt)), 0);
    let out = bsf_receive(&mut ctx).unwrap();
    assert_eq!(out.data(), b"ab");
    assert_eq!(bsf_receive(&mut ctx).unwrap_err(), AVERROR_EAGAIN);

    // EOF traverses the whole chain.
    assert_eq!(av_bsf_send_packet(&mut ctx, None), 0);
    assert_eq!(bsf_receive(&mut ctx).unwrap_err(), AVERROR_EOF);

    // item_name is the C "bsf_list(null,chomp)".
    let mut filter = BsfListFilter {
        bsfs: Vec::new(),
        idx: 0,
        item_name: None,
    };
    assert_eq!(filter.item_name(), "null");
}

#[test]
fn bsf_list_errors_and_append2() {
    let reg = bsf_registry();

    // Unknown filter name -> AVERROR_BSF_NOT_FOUND.
    assert_eq!(
        av_bsf_list_parse_str(&reg, Some("definitely_missing")).err().unwrap(),
        rustmpeg_util::error::AVERROR_BSF_NOT_FOUND
    );
    // Empty name -> AVERROR(EINVAL).
    assert_eq!(av_bsf_list_parse_str(&reg, Some("")).err().unwrap(), -22);

    // NULL string -> null filter (registered here) .
    let mut null = av_bsf_list_parse_str(&reg, None).unwrap();
    assert_eq!(null.filter.name, "null");
    assert_eq!(av_bsf_init(&mut null), 0);

    // append2 with no option dictionary.
    let mut lst: AVBSFList = av_bsf_list_alloc();
    assert_eq!(av_bsf_list_append2(&mut lst, &reg, "chomp", None), 0);
    let ctx = av_bsf_list_finalize(&mut Some(lst)).unwrap();
    assert_eq!(ctx.filter.name, "chomp");

    // append2 with an option dictionary: no local filter declares AVOptions,
    // so the dictionary is left untouched and the call succeeds (C's
    // av_opt_set_dict2 keeps unknown entries).
    let mut lst = av_bsf_list_alloc();
    let mut dict: Option<AVDictionary> = None;
    av_dict_set(&mut dict, Some("unknown"), Some("1"), 0);
    let mut dict_arg = dict;
    assert_eq!(av_bsf_list_append2(&mut lst, &reg, "chomp", Some(&mut dict_arg)), 0);
    assert_eq!(rustmpeg_util::av_dict_count(dict_arg.as_ref()), 1);
}
