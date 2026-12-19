//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the
//! Delphine Software International CIN demuxer ported from release/9.1
//! (`libavformat/dsicin.c`, `ff_dsicin_demuxer`).
//!
//! Fixture bytes are embedded as hex under `tests/dsicin/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output (`ffprobe -f dsicin
//! -show_format -show_streams -show_packets`) captured by `gen_fixtures.py`.
//! DSICIN has no muxer in FFmpeg 9.1, so the files are crafted from the C
//! header logic.
//!
//! Unlike most demuxers, dsicin.c sets packet `pts`/`duration` itself, so
//! those are compared against the reference; `dts` is still interpolated by
//! demux.c and must stay AV_NOPTS_VALUE in the demuxer output.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_DSICINAUDIO, AV_CODEC_ID_DSICINVIDEO, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::DsicinDemuxer;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational, pkt_flag};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

#[derive(Debug, Default, Clone)]
struct RefPacket {
    stream_index: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    pos: Option<i64>,
    flags: String,
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

fn parse_reference(path: &str) -> Reference {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut r = Reference::default();
    #[derive(PartialEq)]
    enum Mode {
        None,
        Packet,
        Stream,
        Format,
    }
    let mut mode = Mode::None;
    let mut pkt = RefPacket::default();
    let mut stream: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        match line {
            "[PACKET]" => {
                pkt = RefPacket::default();
                mode = Mode::Packet;
            }
            "[/PACKET]" => {
                r.packets.push(std::mem::take(&mut pkt));
                mode = Mode::None;
            }
            "[STREAM]" => {
                stream.clear();
                mode = Mode::Stream;
            }
            "[/STREAM]" => {
                r.streams.push(std::mem::take(&mut stream));
                mode = Mode::None;
            }
            "[FORMAT]" => mode = Mode::Format,
            "[/FORMAT]" | "[stderr]" => mode = Mode::None,
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "stream_index" => pkt.stream_index = v.parse().unwrap(),
                            "pts" => pkt.pts = parse_num(v),
                            "dts" => pkt.dts = parse_num(v),
                            "duration" => pkt.duration = parse_num(v),
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" => pkt.pos = parse_num(v),
                            "flags" => pkt.flags = v.to_string(),
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
                        Mode::None => {}
                    }
                }
            }
        }
    }
    r
}

impl Reference {
    fn stream_field(&self, idx: usize, key: &str) -> Option<&str> {
        self.streams
            .get(idx)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn time_base(&self, idx: usize) -> AVRational {
        let tb = self.stream_field(idx, "time_base").unwrap();
        let (n, d) = tb.split_once('/').unwrap();
        AVRational::new(n.parse().unwrap(), d.parse().unwrap())
    }
}

struct DsicinFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    width: i32,
    height: i32,
}

const FIXTURES: &[DsicinFixture] = &[
    DsicinFixture {
        name: "dsicin_basic",
        input: "tests/dsicin/dsicin_basic.cin.hex",
        reference: "tests/dsicin/dsicin_basic.cin.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 200,
    },
    DsicinFixture {
        name: "dsicin_palette",
        input: "tests/dsicin/dsicin_palette.cin.hex",
        reference: "tests/dsicin/dsicin_palette.cin.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 200,
    },
    DsicinFixture {
        name: "dsicin_multi",
        input: "tests/dsicin/dsicin_multi.cin.hex",
        reference: "tests/dsicin/dsicin_multi.cin.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 200,
    },
    DsicinFixture {
        name: "dsicin_video_short",
        input: "tests/dsicin/dsicin_video_short.cin.hex",
        reference: "tests/dsicin/dsicin_video_short.cin.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 200,
    },
    DsicinFixture {
        name: "dsicin_audio_short",
        input: "tests/dsicin/dsicin_audio_short.cin.hex",
        reference: "tests/dsicin/dsicin_audio_short.cin.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 200,
    },
    DsicinFixture {
        name: "dsicin_audio_missing",
        input: "tests/dsicin/dsicin_audio_missing.cin.hex",
        reference: "tests/dsicin/dsicin_audio_missing.cin.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 200,
    },
    DsicinFixture {
        name: "dsicin_bad_marker",
        input: "tests/dsicin/dsicin_bad_marker.cin.hex",
        reference: "tests/dsicin/dsicin_bad_marker.cin.ffprobe.txt",
        probe: 100,
        header_error: None,
        width: 320,
        height: 200,
    },
    DsicinFixture {
        name: "dsicin_bad_rate",
        input: "tests/dsicin/dsicin_bad_rate.cin.hex",
        reference: "tests/dsicin/dsicin_bad_rate.cin.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        width: 0,
        height: 0,
    },
    DsicinFixture {
        name: "dsicin_bad_bits",
        input: "tests/dsicin/dsicin_bad_bits.cin.hex",
        reference: "tests/dsicin/dsicin_bad_bits.cin.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        width: 0,
        height: 0,
    },
    DsicinFixture {
        name: "dsicin_stereo",
        input: "tests/dsicin/dsicin_stereo.cin.hex",
        reference: "tests/dsicin/dsicin_stereo.cin.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        width: 0,
        height: 0,
    },
    DsicinFixture {
        name: "dsicin_short",
        input: "tests/dsicin/dsicin_short.cin.hex",
        reference: "tests/dsicin/dsicin_short.cin.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        width: 0,
        height: 0,
    },
    DsicinFixture {
        name: "dsicin_empty",
        input: "tests/dsicin/dsicin_empty.cin.hex",
        reference: "tests/dsicin/dsicin_empty.cin.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        width: 0,
        height: 0,
    },
];

#[derive(Debug)]
struct ExpectedPacket {
    stream: i32,
    pts: i64,
    duration: i64,
    pos: i64,
    corrupt: bool,
    data: Vec<u8>,
}

fn rl16(d: &[u8], i: usize) -> u32 {
    let b = |j: usize| d.get(j).copied().unwrap_or(0);
    u32::from(b(i)) | (u32::from(b(i + 1)) << 8)
}

fn rl32(d: &[u8], i: usize) -> u32 {
    u32::from(rl16(d, i)) | (u32::from(rl16(d, i + 2)) << 16)
}

/// Independent re-implementation of dsicin.c's packet loop, returning the
/// expected packets and the error that ends the file.
fn expected_packets(data: &[u8]) -> (Vec<ExpectedPacket>, i32) {
    if data.len() < 20
        || rl32(data, 0) != 0x55AA_0000
        || rl32(data, 12) != 22050
        || data[16] != 16
        || data[17] != 0
    {
        return (Vec::new(), AVERROR_INVALIDDATA);
    }
    let mut pos = 20usize;
    let mut out = Vec::new();
    let mut video_pts = 0i64;
    let mut audio_pts = 0i64;
    let mut audio_buf = 0i32;
    loop {
        if audio_buf == 0 {
            // frame header + marker
            if pos + 16 > data.len() {
                return (out, AVERROR_INVALIDDATA);
            }
            let video_type = data[pos];
            let _audio_type = data[pos + 1];
            let mut pal = rl16(data, pos + 2) as i32;
            let video_size = rl32(data, pos + 4) as i32;
            let audio_size = rl32(data, pos + 8) as i32;
            if rl32(data, pos + 12) != 0xAA55_AA55 || video_size < 0 || audio_size < 0 {
                return (out, AVERROR_INVALIDDATA);
            }
            pos += 16;
            let palette_type = if (pal as u16 as i16) < 0 {
                pal = -i32::from(pal as u16 as i16);
                1i64
            } else {
                0i64
            };
            let mut pkt_size = (palette_type + 3) * i64::from(pal) + i64::from(video_size);
            assert!(pkt_size + 4 <= i64::from(i32::MAX));
            // ffio_limit: never read past EOF.
            let remaining = (data.len() - pos) as i64;
            pkt_size = pkt_size.min(remaining);
            let n = pkt_size as usize;
            let mut p = vec![
                palette_type as u8,
                (pal & 0xff) as u8,
                ((pal >> 8) & 0xff) as u8,
                video_type,
            ];
            p.extend_from_slice(&data[pos..pos + n]);
            out.push(ExpectedPacket {
                stream: 0,
                pts: video_pts,
                duration: 0,
                pos: -1,
                corrupt: false,
                data: p,
            });
            video_pts += 1;
            pos += n;
            audio_buf = audio_size;
        } else {
            let want = audio_buf as usize;
            let n = want.min(data.len() - pos);
            if n == 0 {
                return (out, AVERROR_EOF);
            }
            let duration = i64::from(audio_buf) - i64::from(audio_pts == 0);
            out.push(ExpectedPacket {
                stream: 1,
                pts: audio_pts,
                duration,
                pos: pos as i64,
                corrupt: n < want,
                data: data[pos..pos + n].to_vec(),
            });
            audio_pts += duration;
            pos += n;
            audio_buf = 0;
        }
    }
}

#[test]
fn oracle_dsicin_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = DsicinDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );
        assert_eq!(ctx.format_name, "dsicin", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Delphine Software International CIN",
            "{}: long name",
            f.name
        );
        assert_eq!(
            r.format_field("format_name").unwrap(),
            "dsicin",
            "{}: oracle format name",
            f.name
        );
        assert_eq!(ctx.streams.len(), 2, "{}: stream count", f.name);

        let v = &ctx.streams[0];
        assert_eq!(
            v.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
            "{}: video type",
            f.name
        );
        assert_eq!(
            v.codecpar.codec_id, AV_CODEC_ID_DSICINVIDEO,
            "{}: video codec",
            f.name
        );
        assert_eq!(v.codecpar.codec_tag, 0, "{}: video tag", f.name);
        assert_eq!(v.codecpar.width, f.width, "{}: width", f.name);
        assert_eq!(v.codecpar.height, f.height, "{}: height", f.name);
        assert_eq!(v.time_base, AVRational::new(1, 12), "{}: video tb", f.name);
        assert_eq!(v.time_base, r.time_base(0), "{}: oracle video tb", f.name);
        assert_eq!(
            r.stream_field(0, "codec_name").unwrap(),
            "dsicinvideo",
            "{}: oracle video codec",
            f.name
        );

        let a = &ctx.streams[1];
        assert_eq!(
            a.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: audio type",
            f.name
        );
        assert_eq!(
            a.codecpar.codec_id, AV_CODEC_ID_DSICINAUDIO,
            "{}: audio codec",
            f.name
        );
        assert_eq!(a.codecpar.codec_tag, 0, "{}: audio tag", f.name);
        assert_eq!(
            a.codecpar.ch_layout.nb_channels, 1,
            "{}: audio channels",
            f.name
        );
        assert_eq!(a.codecpar.ch_layout.mask, 0x4, "{}: audio layout", f.name);
        assert_eq!(a.codecpar.sample_rate, 22050, "{}: audio rate", f.name);
        assert_eq!(a.codecpar.bits_per_coded_sample, 8, "{}: audio bps", f.name);
        assert_eq!(a.codecpar.bit_rate, 176_400, "{}: audio bit rate", f.name);
        assert_eq!(
            a.time_base,
            AVRational::new(1, 22050),
            "{}: audio tb",
            f.name
        );
        assert_eq!(a.time_base, r.time_base(1), "{}: oracle audio tb", f.name);
        assert_eq!(
            r.stream_field(1, "codec_name").unwrap(),
            "dsicinaudio",
            "{}: oracle audio codec",
            f.name
        );
        assert_eq!(
            r.stream_field(1, "sample_rate").unwrap(),
            "22050",
            "{}: oracle audio rate",
            f.name
        );

        let (expected, end) = expected_packets(&data);
        assert_eq!(
            expected.len(),
            r.packets.len(),
            "{}: oracle packet count",
            f.name
        );

        for (idx, exp) in expected.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            let rp = &r.packets[idx];
            assert_eq!(p.stream_index, exp.stream, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.data(), &exp.data[..], "{}: pkt {idx} payload", f.name);
            assert_eq!(p.pts, exp.pts, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.duration, exp.duration, "{}: pkt {idx} duration", f.name);
            assert_eq!(p.pos, exp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                exp.corrupt,
                "{}: pkt {idx} corrupt",
                f.name
            );
            assert_eq!(
                p.dts, AV_NOPTS_VALUE,
                "{}: pkt {idx} dts left to demux.c",
                f.name
            );
            assert_eq!(
                p.time_base, ctx.streams[p.stream_index as usize].time_base,
                "{}: pkt {idx} time base",
                f.name
            );

            // Cross-check the demuxer-owned fields ffprobe prints.
            assert_eq!(
                rp.stream_index, exp.stream,
                "{}: oracle pkt {idx} stream",
                f.name
            );
            assert_eq!(rp.size, exp.data.len(), "{}: oracle pkt {idx} size", f.name);
            assert_eq!(rp.pts, Some(exp.pts), "{}: oracle pkt {idx} pts", f.name);
            assert_eq!(
                rp.pos,
                if exp.pos < 0 { None } else { Some(exp.pos) },
                "{}: oracle pkt {idx} pos",
                f.name
            );
            assert_eq!(
                rp.flags.contains('C'),
                exp.corrupt,
                "{}: oracle pkt {idx} corrupt",
                f.name
            );
            if exp.stream == 1 {
                assert_eq!(
                    rp.duration,
                    Some(exp.duration),
                    "{}: oracle pkt {idx} audio duration",
                    f.name
                );
            }
        }

        let err = demux
            .read_packet(&mut ctx, &mut io)
            .err()
            .unwrap_or_else(|| panic!("{}: expected end error {end}, got a packet", f.name));
        assert_eq!(err, end, "{}: end error", f.name);
    }
}

#[test]
fn dsicin_probe_heuristics() {
    let mut hdr = vec![0u8; 20];
    hdr[..4].copy_from_slice(&0x55AA_0000u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&22050u32.to_le_bytes());
    hdr[16] = 16;
    assert_eq!(DsicinDemuxer::new().probe(&hdr), 100);

    let mut bad = hdr.clone();
    bad[0] ^= 1;
    assert_eq!(DsicinDemuxer::new().probe(&bad), 0);

    let mut bad = hdr.clone();
    bad[16] = 8;
    assert_eq!(DsicinDemuxer::new().probe(&bad), 0);

    let mut bad = hdr.clone();
    bad[17] = 1;
    assert_eq!(DsicinDemuxer::new().probe(&bad), 0);

    assert_eq!(DsicinDemuxer::new().probe(&[]), 0);
}
