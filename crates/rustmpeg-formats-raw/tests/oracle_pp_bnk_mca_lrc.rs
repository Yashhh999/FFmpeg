//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for the
//! Pro Pinball Series Soundbank demuxer ported from release/9.1
//! (`libavformat/pp_bnk.c`).
//!
//! Fixture bytes are embedded as hex under `tests/pp_bnk/`; the matching
//! `*.ffprobe.txt` files are the real ffprobe 9.1 output captured at dev time
//! (`ffprobe -show_format -show_streams -show_packets -show_data_hash md5
//! -f pp_bnk`). Packet expectations (stream index, size, position, duration,
//! payload MD5, flags) are read back from those references field by field.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * ffprobe packet `pts`/`dts` come from `compute_pkt_fields()` in
//!   libavformat/demux.c, not from pp_bnk.c, so the tests require the
//!   demuxer to leave them at AV_NOPTS_VALUE.
//! * pp_bnk.c *does* set `pkt->duration = 2 * bytes` and clears the CORRUPT
//!   flag, so those fields are compared against the reference.
//! * `st->duration = data_size * 2` is unsigned 32-bit arithmetic upstream.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_IMA_CUNNING, AV_CODEC_ID_ADPCM_THP_LE, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{McaDemuxer, PpBnkDemuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVRational, pkt_flag,
};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

// ---------------------------------------------------------------------------
// ffprobe reference parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct RefPacket {
    stream_index: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    pos: Option<i64>,
    flags: String,
    data_hash: Option<String>,
}

impl RefPacket {
    fn corrupt(&self) -> bool {
        self.flags.contains('C')
    }
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    stderr: String,
    rc: i32,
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
        Stderr,
    }
    let mut mode = Mode::None;
    let mut pkt = RefPacket::default();
    let mut stream: Vec<(String, String)> = Vec::new();
    let mut format: Vec<(String, String)> = Vec::new();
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
            "[FORMAT]" => {
                format.clear();
                mode = Mode::Format;
            }
            "[/FORMAT]" => {
                r.format = std::mem::take(&mut format);
                mode = Mode::None;
            }
            "[stderr]" => mode = Mode::Stderr,
            _ if line.starts_with("[rc=") => {
                r.rc = line[4..line.len() - 1].parse().unwrap();
            }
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
                            "data_hash" => pkt.data_hash = Some(v.to_string()),
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => format.push((k.to_string(), v.to_string())),
                        _ => {}
                    }
                } else if mode == Mode::Stderr {
                    r.stderr.push_str(line);
                    r.stderr.push('\n');
                }
            }
        }
    }
    r
}

// ---------------------------------------------------------------------------
// pp_bnk
// ---------------------------------------------------------------------------

struct StreamExpect {
    codec_id: i32,
    sample_rate: i32,
    channels: i32,
    mask: u64,
    block_align: i32,
    bits: i32,
    bit_rate: i64,
    time_base: (i32, i32),
    duration: i64,
}

struct PpBnkFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    streams: &'static [StreamExpect],
    end: i32,
}

const MONO: StreamExpect = StreamExpect {
    codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
    sample_rate: 22050,
    channels: 1,
    mask: 0x4,
    block_align: 1,
    bits: 4,
    bit_rate: 88200,
    time_base: (1, 22050),
    duration: 128,
};

const PP_BNK_FIXTURES: &[PpBnkFixture] = &[
    PpBnkFixture {
        name: "two_tracks",
        input: "tests/pp_bnk/two_tracks.pp_bnk.hex",
        reference: "tests/pp_bnk/two_tracks.pp_bnk.ffprobe.txt",
        probe: 26,
        header_error: None,
        streams: &[
            StreamExpect {
                codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
                sample_rate: 22050,
                channels: 1,
                mask: 0x4,
                block_align: 1,
                bits: 4,
                bit_rate: 88200,
                time_base: (1, 22050),
                duration: 128,
            },
            StreamExpect {
                codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
                sample_rate: 22050,
                channels: 1,
                mask: 0x4,
                block_align: 1,
                bits: 4,
                bit_rate: 88200,
                time_base: (1, 22050),
                duration: 200,
            },
        ],
        end: AVERROR_EOF,
    },
    PpBnkFixture {
        name: "music",
        input: "tests/pp_bnk/music.pp_bnk.hex",
        reference: "tests/pp_bnk/music.pp_bnk.ffprobe.txt",
        probe: 26,
        header_error: None,
        streams: &[StreamExpect {
            codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
            sample_rate: 44100,
            channels: 2,
            mask: 0x3,
            block_align: 1,
            bits: 4,
            bit_rate: 352800,
            time_base: (1, 44100),
            duration: 80,
        }],
        end: AVERROR_EOF,
    },
    PpBnkFixture {
        name: "four_tracks",
        input: "tests/pp_bnk/four_tracks.pp_bnk.hex",
        reference: "tests/pp_bnk/four_tracks.pp_bnk.ffprobe.txt",
        probe: 26,
        header_error: None,
        streams: &[
            StreamExpect {
                codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
                sample_rate: 11025,
                channels: 1,
                mask: 0x4,
                block_align: 1,
                bits: 4,
                bit_rate: 44100,
                time_base: (1, 11025),
                duration: 20,
            },
            StreamExpect {
                codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
                sample_rate: 11025,
                channels: 1,
                mask: 0x4,
                block_align: 1,
                bits: 4,
                bit_rate: 44100,
                time_base: (1, 11025),
                duration: 40,
            },
            StreamExpect {
                codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
                sample_rate: 11025,
                channels: 1,
                mask: 0x4,
                block_align: 1,
                bits: 4,
                bit_rate: 44100,
                time_base: (1, 11025),
                duration: 60,
            },
            StreamExpect {
                codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
                sample_rate: 11025,
                channels: 1,
                mask: 0x4,
                block_align: 1,
                bits: 4,
                bit_rate: 44100,
                time_base: (1, 11025),
                duration: 80,
            },
        ],
        end: AVERROR_EOF,
    },
    PpBnkFixture {
        // Track data larger than PP_BNK_MAX_READ_SIZE: packets come out
        // round-robin, 4096 bytes at a time, until each track is drained.
        name: "long_tracks",
        input: "tests/pp_bnk/long_tracks.pp_bnk.hex",
        reference: "tests/pp_bnk/long_tracks.pp_bnk.ffprobe.txt",
        probe: 26,
        header_error: None,
        streams: &[
            StreamExpect {
                codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
                sample_rate: 44100,
                channels: 1,
                mask: 0x4,
                block_align: 1,
                bits: 4,
                bit_rate: 176400,
                time_base: (1, 44100),
                duration: 20000,
            },
            StreamExpect {
                codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
                sample_rate: 44100,
                channels: 1,
                mask: 0x4,
                block_align: 1,
                bits: 4,
                bit_rate: 176400,
                time_base: (1, 44100),
                duration: 18000,
            },
        ],
        end: AVERROR_EOF,
    },
    PpBnkFixture {
        // Music bank longer than PP_BNK_MAX_READ_SIZE: one stereo packet per
        // 2*4096-byte round, then a final 2*904-byte packet.
        name: "music_long",
        input: "tests/pp_bnk/music_long.pp_bnk.hex",
        reference: "tests/pp_bnk/music_long.pp_bnk.ffprobe.txt",
        probe: 26,
        header_error: None,
        streams: &[StreamExpect {
            codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
            sample_rate: 22050,
            channels: 2,
            mask: 0x3,
            block_align: 1,
            bits: 4,
            bit_rate: 176400,
            time_base: (1, 22050),
            duration: 10000,
        }],
        end: AVERROR_EOF,
    },
    PpBnkFixture {
        // Music bank with a short second half: the stereo read fails with
        // EOF and no packet is returned.
        name: "music_partial",
        input: "tests/pp_bnk/music_partial.pp_bnk.hex",
        reference: "tests/pp_bnk/music_partial.pp_bnk.ffprobe.txt",
        probe: 26,
        header_error: None,
        streams: &[StreamExpect {
            codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
            sample_rate: 22050,
            channels: 2,
            mask: 0x3,
            block_align: 1,
            bits: 4,
            bit_rate: 176400,
            time_base: (1, 22050),
            duration: 80,
        }],
        end: AVERROR_EOF,
    },
    PpBnkFixture {
        // Zero-length tracks: the header still creates both streams.
        name: "zero_tracks",
        input: "tests/pp_bnk/zero_tracks.pp_bnk.hex",
        reference: "tests/pp_bnk/zero_tracks.pp_bnk.ffprobe.txt",
        probe: 26,
        header_error: None,
        streams: &[
            StreamExpect {
                codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
                sample_rate: 11025,
                channels: 1,
                mask: 0x4,
                block_align: 1,
                bits: 4,
                bit_rate: 44100,
                time_base: (1, 11025),
                duration: 0,
            },
            StreamExpect {
                codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
                sample_rate: 11025,
                channels: 1,
                mask: 0x4,
                block_align: 1,
                bits: 4,
                bit_rate: 44100,
                time_base: (1, 11025),
                duration: 0,
            },
        ],
        end: AVERROR_EOF,
    },
    PpBnkFixture {
        // Claimed 500 bytes, only 100 present: the track is kept (truncated
        // data is only noticed at the next header read) and the short
        // av_get_packet read has its CORRUPT flag cleared by pp_bnk.c.
        name: "trunc_data",
        input: "tests/pp_bnk/trunc_data.pp_bnk.hex",
        reference: "tests/pp_bnk/trunc_data.pp_bnk.ffprobe.txt",
        probe: 26,
        header_error: None,
        streams: &[StreamExpect {
            codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
            sample_rate: 5512,
            channels: 1,
            mask: 0x4,
            block_align: 1,
            bits: 4,
            bit_rate: 22048,
            time_base: (1, 5512),
            duration: 1000,
        }],
        end: AVERROR_EOF,
    },
    PpBnkFixture {
        // Second track header cut short: "File truncated at 1/2 track(s)".
        name: "trunc_hdr",
        input: "tests/pp_bnk/trunc_hdr.pp_bnk.hex",
        reference: "tests/pp_bnk/trunc_hdr.pp_bnk.ffprobe.txt",
        probe: 26,
        header_error: None,
        streams: &[StreamExpect {
            codec_id: AV_CODEC_ID_ADPCM_IMA_CUNNING,
            sample_rate: 5512,
            channels: 1,
            mask: 0x4,
            block_align: 1,
            bits: 4,
            bit_rate: 22048,
            time_base: (1, 5512),
            duration: 20,
        }],
        end: AVERROR_EOF,
    },
    PpBnkFixture {
        name: "hdr_only",
        input: "tests/pp_bnk/hdr_only.pp_bnk.hex",
        reference: "tests/pp_bnk/hdr_only.pp_bnk.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        streams: &[],
        end: 0,
    },
    PpBnkFixture {
        name: "nonone_header",
        input: "tests/pp_bnk/nonone_header.pp_bnk.hex",
        reference: "tests/pp_bnk/nonone_header.pp_bnk.ffprobe.txt",
        probe: 26,
        header_error: Some(AVERROR_PATCHWELCOME),
        streams: &[],
        end: 0,
    },
    PpBnkFixture {
        name: "nonone_track",
        input: "tests/pp_bnk/nonone_track.pp_bnk.hex",
        reference: "tests/pp_bnk/nonone_track.pp_bnk.ffprobe.txt",
        probe: 26,
        header_error: Some(AVERROR_PATCHWELCOME),
        streams: &[],
        end: 0,
    },
    PpBnkFixture {
        name: "track_rate_mismatch",
        input: "tests/pp_bnk/track_rate_mismatch.pp_bnk.hex",
        reference: "tests/pp_bnk/track_rate_mismatch.pp_bnk.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        streams: &[],
        end: 0,
    },
    PpBnkFixture {
        name: "rate0",
        input: "tests/pp_bnk/rate0.pp_bnk.hex",
        reference: "tests/pp_bnk/rate0.pp_bnk.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        streams: &[],
        end: 0,
    },
    PpBnkFixture {
        name: "count0",
        input: "tests/pp_bnk/count0.pp_bnk.hex",
        reference: "tests/pp_bnk/count0.pp_bnk.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        streams: &[],
        end: 0,
    },
    PpBnkFixture {
        name: "empty",
        input: "tests/pp_bnk/empty.pp_bnk.hex",
        reference: "tests/pp_bnk/empty.pp_bnk.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        streams: &[],
        end: 0,
    },
];

#[test]
fn oracle_pp_bnk_demux() {
    for f in PP_BNK_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = PpBnkDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Ok(()) => assert_eq!(
                f.header_error, None,
                "{}: unexpected header success",
                f.name
            ),
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                continue;
            }
        }

        assert_eq!(ctx.format_name, "pp_bnk", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Pro Pinball Series Soundbank",
            "{}: long name",
            f.name
        );
        assert_eq!(
            ctx.streams.len(),
            f.streams.len(),
            "{}: stream count",
            f.name
        );
        for (i, (st, exp)) in ctx.streams.iter().zip(f.streams).enumerate() {
            assert_eq!(
                st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
                "{}[{i}]: codec type",
                f.name
            );
            assert_eq!(
                st.codecpar.codec_id, exp.codec_id,
                "{}[{i}]: codec id",
                f.name
            );
            assert_eq!(st.codecpar.codec_tag, 0, "{}[{i}]: codec tag", f.name);
            assert_eq!(st.codecpar.format, 6, "{}[{i}]: sample fmt s16p", f.name);
            assert_eq!(
                st.codecpar.sample_rate, exp.sample_rate,
                "{}[{i}]: rate",
                f.name
            );
            assert_eq!(
                st.codecpar.ch_layout.nb_channels, exp.channels,
                "{}[{i}]: channels",
                f.name
            );
            assert_eq!(
                st.codecpar.ch_layout.mask, exp.mask,
                "{}[{i}]: mask",
                f.name
            );
            assert_eq!(
                st.codecpar.block_align, exp.block_align,
                "{}[{i}]: block align",
                f.name
            );
            assert_eq!(
                st.codecpar.bits_per_coded_sample, exp.bits,
                "{}[{i}]: bits per coded sample",
                f.name
            );
            assert_eq!(
                st.codecpar.bit_rate, exp.bit_rate,
                "{}[{i}]: bit rate",
                f.name
            );
            assert_eq!(
                st.time_base,
                AVRational::new(exp.time_base.0, exp.time_base.1),
                "{}[{i}]: time base",
                f.name
            );
            assert_eq!(st.start_time, 0, "{}[{i}]: start time", f.name);
            assert_eq!(st.duration, exp.duration, "{}[{i}]: duration", f.name);
        }

        let r = parse_reference(f.reference);
        for (idx, rp) in r.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            match rp.pos {
                Some(pos) => assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name),
                None => assert_eq!(p.pos, -1, "{}: pkt {idx} pos (N/A)", f.name),
            }
            assert_eq!(
                Some(p.duration),
                rp.duration,
                "{}: pkt {idx} duration",
                f.name
            );
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt (ffprobe {})",
                f.name,
                rp.flags
            );
            assert_eq!(
                p.pts, AV_NOPTS_VALUE,
                "{}: pkt {idx} pts left to demux.c",
                f.name
            );
            assert_eq!(
                p.dts, AV_NOPTS_VALUE,
                "{}: pkt {idx} dts left to demux.c",
                f.name
            );
            if let Some(h) = &rp.data_hash {
                let md5 = AvMd5::digest(p.data());
                let hex: String = md5.iter().map(|b| format!("{b:02x}")).collect();
                assert_eq!(format!("MD5:{hex}"), *h, "{}: pkt {idx} payload", f.name);
            }
        }
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            f.end,
            "{}: end",
            f.name
        );
    }
}

#[test]
fn pp_bnk_probe_heuristics() {
    let hdr = |rate: u32, count: u32, flags: u32, track_rate: u32| {
        let mut b = vec![0u8; 40];
        b[4..8].copy_from_slice(&rate.to_le_bytes());
        b[12..16].copy_from_slice(&count.to_le_bytes());
        b[16..20].copy_from_slice(&flags.to_le_bytes());
        b[28..32].copy_from_slice(&track_rate.to_le_bytes());
        b
    };
    let p = |d: &[u8]| PpBnkDemuxer::new().probe(d);
    assert_eq!(p(&hdr(44100, 1, 0, 44100)), 26);
    assert_eq!(p(&hdr(5512, 3, 3, 5512)), 26);
    // track_count 0, bad header rate, mismatched first track rate, bad flags.
    assert_eq!(p(&hdr(44100, 0, 0, 44100)), 0);
    assert_eq!(p(&hdr(48000, 1, 0, 48000)), 0);
    assert_eq!(p(&hdr(44100, 1, 0, 22050)), 0);
    assert_eq!(p(&hdr(44100, 1, 4, 44100)), 0);
    // The probe buffer is zero padded upstream: short input reads zeros.
    assert_eq!(p(&[]), 0);
    assert_eq!(p(b"\0\0\0\0\x44\xac\0\0"), 0);
}

#[test]
fn pp_bnk_track_limit() {
    // Track data is served in PP_BNK_MAX_READ_SIZE chunks; a single track of
    // exactly 8192 bytes yields two 4096-byte packets.
    let mut data = Vec::new();
    data.extend_from_slice(&[0u8; 4]);
    data.extend_from_slice(&8000u32.to_le_bytes());
    data.extend_from_slice(&1u32.to_le_bytes());
    data.extend_from_slice(&1u32.to_le_bytes());
    data.extend_from_slice(&0u32.to_le_bytes());
    data.extend_from_slice(&1u32.to_le_bytes());
    data.extend_from_slice(&8192u32.to_le_bytes());
    data.extend_from_slice(&8000u32.to_le_bytes());
    data.extend_from_slice(&1u32.to_le_bytes());
    data.extend_from_slice(&1u32.to_le_bytes());
    data.extend_from_slice(&vec![0x55u8; 8192]);

    let mut demux = PpBnkDemuxer::new();
    let mut ctx = AVFormatContext::new("limit.pp_bnk");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p1.size(), 4096);
    assert_eq!(p1.duration, 8192);
    let p2 = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p2.size(), 4096);
    assert_eq!(p2.duration, 8192);
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF
    );
}

#[test]
fn pp_bnk_seek_to_start() {
    let data = load_hex("tests/pp_bnk/two_tracks.pp_bnk.hex");
    let mut demux = PpBnkDemuxer::new();
    let mut ctx = AVFormatContext::new("seek.pp_bnk");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let first = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(first.stream_index, 0);
    // pp_bnk_seek only accepts pts 0 and rewinds the per-track read counters;
    // it does not reset current_track, so the next packet is still track 1.
    demux.read_seek(&mut ctx, &mut io, 0, false).unwrap();
    let again = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(again.stream_index, 1);
    assert_eq!(again.data(), &(100u8..200).collect::<Vec<_>>()[..]);
    assert_eq!(
        demux.read_seek(&mut ctx, &mut io, 1, false).unwrap_err(),
        -22
    );
}

// ---------------------------------------------------------------------------
// MCA
// ---------------------------------------------------------------------------

fn stream_field<'a>(stream: &'a [(String, String)], key: &str) -> Option<&'a str> {
    stream
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

fn format_field<'a>(format: &'a [(String, String)], key: &str) -> Option<&'a str> {
    format
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

struct McaFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    end: i32,
}

const MCA_FIXTURES: &[McaFixture] = &[
    McaFixture {
        name: "v5_basic",
        input: "tests/mca/v5_basic.mca.hex",
        reference: "tests/mca/v5_basic.mca.ffprobe.txt",
        probe: 66,
        header_error: None,
        end: AVERROR_EOF,
    },
    McaFixture {
        name: "v3_basic",
        input: "tests/mca/v3_basic.mca.hex",
        reference: "tests/mca/v3_basic.mca.ffprobe.txt",
        probe: 66,
        header_error: None,
        end: AVERROR_EOF,
    },
    McaFixture {
        name: "v4_basic",
        input: "tests/mca/v4_basic.mca.hex",
        reference: "tests/mca/v4_basic.mca.ffprobe.txt",
        probe: 66,
        header_error: None,
        end: AVERROR_EOF,
    },
    McaFixture {
        name: "v5_stereo",
        input: "tests/mca/v5_stereo.mca.hex",
        reference: "tests/mca/v5_stereo.mca.ffprobe.txt",
        probe: 66,
        header_error: None,
        end: AVERROR_EOF,
    },
    McaFixture {
        name: "v5_meta",
        input: "tests/mca/v5_meta.mca.hex",
        reference: "tests/mca/v5_meta.mca.ffprobe.txt",
        probe: 66,
        header_error: None,
        end: AVERROR_EOF,
    },
    McaFixture {
        name: "v5_recover",
        input: "tests/mca/v5_recover.mca.hex",
        reference: "tests/mca/v5_recover.mca.ffprobe.txt",
        probe: 66,
        header_error: None,
        end: AVERROR_EOF,
    },
    McaFixture {
        name: "v5_partial_block",
        input: "tests/mca/v5_partial_block.mca.hex",
        reference: "tests/mca/v5_partial_block.mca.ffprobe.txt",
        probe: 66,
        header_error: None,
        end: AVERROR_EOF,
    },
    McaFixture {
        name: "v5_no_data",
        input: "tests/mca/v5_no_data.mca.hex",
        reference: "tests/mca/v5_no_data.mca.ffprobe.txt",
        probe: 66,
        header_error: None,
        end: AVERROR_EOF,
    },
    McaFixture {
        name: "v5_extra_data",
        input: "tests/mca/v5_extra_data.mca.hex",
        reference: "tests/mca/v5_extra_data.mca.ffprobe.txt",
        probe: 66,
        header_error: None,
        end: AVERROR_EOF,
    },
    McaFixture {
        name: "v5_block0",
        input: "tests/mca/v5_block0.mca.hex",
        reference: "tests/mca/v5_block0.mca.ffprobe.txt",
        probe: 66,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    McaFixture {
        name: "v5_ch0",
        input: "tests/mca/v5_ch0.mca.hex",
        reference: "tests/mca/v5_ch0.mca.ffprobe.txt",
        probe: 66,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    McaFixture {
        name: "v5_rate0",
        input: "tests/mca/v5_rate0.mca.hex",
        reference: "tests/mca/v5_rate0.mca.ffprobe.txt",
        probe: 66,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    McaFixture {
        name: "v5_loop_bad",
        input: "tests/mca/v5_loop_bad.mca.hex",
        reference: "tests/mca/v5_loop_bad.mca.ffprobe.txt",
        probe: 66,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    McaFixture {
        name: "v5_samples_small",
        input: "tests/mca/v5_samples_small.mca.hex",
        reference: "tests/mca/v5_samples_small.mca.ffprobe.txt",
        probe: 66,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    McaFixture {
        name: "v6_version",
        input: "tests/mca/v6_version.mca.hex",
        reference: "tests/mca/v6_version.mca.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_PATCHWELCOME),
        end: 0,
    },
    McaFixture {
        name: "v5_hdr_small",
        input: "tests/mca/v5_hdr_small.mca.hex",
        reference: "tests/mca/v5_hdr_small.mca.ffprobe.txt",
        probe: 66,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    McaFixture {
        name: "v5_coef_bad",
        input: "tests/mca/v5_coef_bad.mca.hex",
        reference: "tests/mca/v5_coef_bad.mca.ffprobe.txt",
        probe: 66,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    McaFixture {
        name: "v5_unrecoverable",
        input: "tests/mca/v5_unrecoverable.mca.hex",
        reference: "tests/mca/v5_unrecoverable.mca.ffprobe.txt",
        probe: 66,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    McaFixture {
        name: "empty",
        input: "tests/mca/empty.mca.hex",
        reference: "tests/mca/empty.mca.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
];

fn md5_hex(data: &[u8]) -> String {
    let md5 = AvMd5::digest(data);
    format!(
        "MD5:{}",
        md5.iter().map(|b| format!("{b:02x}")).collect::<String>()
    )
}

#[test]
fn oracle_mca_demux() {
    for f in MCA_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = McaDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Ok(()) => assert_eq!(
                f.header_error, None,
                "{}: unexpected header success",
                f.name
            ),
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                continue;
            }
        }

        assert_eq!(ctx.format_name, "mca", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "MCA Audio Format",
            "{}: long name",
            f.name
        );
        let r = parse_reference(f.reference);
        let rs = &r.streams[0];
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_ADPCM_THP_LE,
            "{}: codec id",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(
            st.codecpar.sample_rate.to_string(),
            stream_field(rs, "sample_rate").unwrap(),
            "{}: rate",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.nb_channels.to_string(),
            stream_field(rs, "channels").unwrap(),
            "{}: channels",
            f.name
        );
        assert_eq!(st.codecpar.block_align, 0, "{}: block align", f.name);
        assert_eq!(st.codecpar.bits_per_coded_sample, 0, "{}: bits", f.name);
        let tb = stream_field(rs, "time_base").unwrap();
        let (tn, td) = tb.split_once('/').unwrap();
        assert_eq!(
            st.time_base,
            AVRational::new(tn.parse().unwrap(), td.parse().unwrap()),
            "{}: time base",
            f.name
        );
        assert_eq!(st.start_time, 0, "{}: start time", f.name);
        assert_eq!(
            st.duration.to_string(),
            stream_field(rs, "duration_ts").unwrap(),
            "{}: duration",
            f.name
        );
        if let Some(h) = stream_field(rs, "extradata_hash") {
            assert_eq!(md5_hex(&st.codecpar.extradata), h, "{}: extradata", f.name);
        }
        if let Some(v) = format_field(&r.format, "TAG:loop_start") {
            assert_eq!(demux.loop_start().to_string(), v, "{}: loop_start", f.name);
        }
        if let Some(v) = format_field(&r.format, "TAG:loop_end") {
            assert_eq!(demux.loop_end().to_string(), v, "{}: loop_end", f.name);
        }
        for (idx, rp) in r.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            match rp.pos {
                Some(pos) => assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name),
                None => assert_eq!(p.pos, -1, "{}: pkt {idx} pos (N/A)", f.name),
            }
            assert_eq!(
                Some(p.duration),
                rp.duration,
                "{}: pkt {idx} duration",
                f.name
            );
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt (ffprobe {})",
                f.name,
                rp.flags
            );
            assert_eq!(
                p.pts, AV_NOPTS_VALUE,
                "{}: pkt {idx} pts left to demux.c",
                f.name
            );
            assert_eq!(
                p.dts, AV_NOPTS_VALUE,
                "{}: pkt {idx} dts left to demux.c",
                f.name
            );
            if let Some(h) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *h, "{}: pkt {idx} payload", f.name);
            }
        }
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            f.end,
            "{}: end",
            f.name
        );
    }
}

#[test]
fn mca_probe_heuristics() {
    let p = |d: &[u8]| McaDemuxer::new().probe(d);
    assert_eq!(p(b"MADP\0\0"), 66);
    assert_eq!(p(b"MADP\x05\0"), 66);
    assert_eq!(p(b"MADP\x06\0"), 0);
    assert_eq!(p(b"MADQ\0\0"), 0);
    // zero-padded probe buffer
    assert_eq!(p(b"MAD"), 0);
    assert_eq!(p(&[]), 0);
}

#[test]
fn mca_seek_resets_current_block() {
    let data = load_hex("tests/mca/v5_basic.mca.hex");
    let mut demux = McaDemuxer::new();
    let mut ctx = AVFormatContext::new("seek.mca");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let _ = demux.read_packet(&mut ctx, &mut io).unwrap();
    // read_seek clamps into [0, block_count-1] and rewinds current_block.
    demux.read_seek(&mut ctx, &mut io, 100, false).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pos, 528);
    // current_block is now block_count: the next read hits EOF.
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF
    );
    demux.read_seek(&mut ctx, &mut io, -5, false).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pos, 512);
}

// ---------------------------------------------------------------------------
// LRC
// ---------------------------------------------------------------------------

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_EIA_608, AV_CODEC_ID_SUBRIP, AV_CODEC_ID_TEXT, AVMEDIA_TYPE_SUBTITLE,
};
use rustmpeg_format_core::context::flags as fmt_flags;
use rustmpeg_formats_raw::{LrcDemuxer, LrcMuxer};

struct LrcFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
}

const LRC_FIXTURES: &[LrcFixture] = &[
    LrcFixture {
        name: "basic",
        input: "tests/lrc/basic.lrc.hex",
        reference: "tests/lrc/basic.lrc.ffprobe.txt",
        probe: 40,
    },
    LrcFixture {
        name: "no_newline",
        input: "tests/lrc/no_newline.lrc.hex",
        reference: "tests/lrc/no_newline.lrc.ffprobe.txt",
        probe: 50,
    },
    LrcFixture {
        name: "multi_ts",
        input: "tests/lrc/multi_ts.lrc.hex",
        reference: "tests/lrc/multi_ts.lrc.ffprobe.txt",
        probe: 50,
    },
    LrcFixture {
        name: "dup_events",
        input: "tests/lrc/dup_events.lrc.hex",
        reference: "tests/lrc/dup_events.lrc.ffprobe.txt",
        probe: 50,
    },
    LrcFixture {
        name: "spaced_ts",
        input: "tests/lrc/spaced_ts.lrc.hex",
        reference: "tests/lrc/spaced_ts.lrc.ffprobe.txt",
        probe: 0,
    },
    LrcFixture {
        name: "offset_meta",
        input: "tests/lrc/offset_meta.lrc.hex",
        reference: "tests/lrc/offset_meta.lrc.ffprobe.txt",
        probe: 40,
    },
    LrcFixture {
        name: "meta_dup",
        input: "tests/lrc/meta_dup.lrc.hex",
        reference: "tests/lrc/meta_dup.lrc.ffprobe.txt",
        probe: 40,
    },
    LrcFixture {
        name: "leading_space_meta",
        input: "tests/lrc/leading_space_meta.lrc.hex",
        reference: "tests/lrc/leading_space_meta.lrc.ffprobe.txt",
        probe: 0,
    },
    LrcFixture {
        name: "bracket_lt_comma",
        input: "tests/lrc/bracket_lt_comma.lrc.hex",
        reference: "tests/lrc/bracket_lt_comma.lrc.ffprobe.txt",
        probe: 50,
    },
    LrcFixture {
        name: "empty",
        input: "tests/lrc/empty.lrc.hex",
        reference: "tests/lrc/empty.lrc.ffprobe.txt",
        probe: 0,
    },
    LrcFixture {
        name: "hdr_only",
        input: "tests/lrc/hdr_only.lrc.hex",
        reference: "tests/lrc/hdr_only.lrc.ffprobe.txt",
        probe: 40,
    },
    LrcFixture {
        name: "crlf",
        input: "tests/lrc/crlf.lrc.hex",
        reference: "tests/lrc/crlf.lrc.ffprobe.txt",
        probe: 40,
    },
    LrcFixture {
        name: "ts_edge",
        input: "tests/lrc/ts_edge.lrc.hex",
        reference: "tests/lrc/ts_edge.lrc.ffprobe.txt",
        probe: 5,
    },
    LrcFixture {
        name: "ts_wrap",
        input: "tests/lrc/ts_wrap.lrc.hex",
        reference: "tests/lrc/ts_wrap.lrc.ffprobe.txt",
        probe: 50,
    },
    LrcFixture {
        name: "bom",
        input: "tests/lrc/bom.lrc.hex",
        reference: "tests/lrc/bom.lrc.ffprobe.txt",
        probe: 40,
    },
    LrcFixture {
        name: "sort_same_pts",
        input: "tests/lrc/sort_same_pts.lrc.hex",
        reference: "tests/lrc/sort_same_pts.lrc.ffprobe.txt",
        probe: 50,
    },
    LrcFixture {
        name: "offset_only",
        input: "tests/lrc/offset_only.lrc.hex",
        reference: "tests/lrc/offset_only.lrc.ffprobe.txt",
        probe: 40,
    },
    LrcFixture {
        name: "probe5",
        input: "tests/lrc/probe5.lrc.hex",
        reference: "tests/lrc/probe5.lrc.ffprobe.txt",
        probe: 5,
    },
    LrcFixture {
        name: "muxed",
        input: "tests/lrc/muxed.lrc.hex",
        reference: "tests/lrc/muxed.lrc.ffprobe.txt",
        probe: 40,
    },
    LrcFixture {
        name: "offset_spaces",
        input: "tests/lrc/offset_spaces.lrc.hex",
        reference: "tests/lrc/offset_spaces.lrc.ffprobe.txt",
        probe: 40,
    },
    LrcFixture {
        name: "empty_title",
        input: "tests/lrc/empty_title.lrc.hex",
        reference: "tests/lrc/empty_title.lrc.ffprobe.txt",
        probe: 40,
    },
    LrcFixture {
        name: "cr_only",
        input: "tests/lrc/cr_only.lrc.hex",
        reference: "tests/lrc/cr_only.lrc.ffprobe.txt",
        probe: 40,
    },
];

fn format_tags(format: &[(String, String)]) -> Vec<(String, String)> {
    format
        .iter()
        .filter_map(|(k, v)| k.strip_prefix("TAG:").map(|k| (k.to_string(), v.clone())))
        .collect()
}

#[test]
fn oracle_lrc_demux() {
    for f in LRC_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = LrcDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: header error {e}", f.name));

        assert_eq!(ctx.format_name, "lrc", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "LRC lyrics", "{}: long name", f.name);
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE,
            "{}: codec type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_TEXT,
            "{}: codec id",
            f.name
        );
        assert_eq!(
            st.time_base,
            AVRational::new(1, 1_000_000),
            "{}: time base",
            f.name
        );
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time", f.name);
        assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: duration", f.name);

        let r = parse_reference(f.reference);
        assert_eq!(
            demux.metadata(),
            format_tags(&r.format),
            "{}: metadata",
            f.name
        );

        assert_eq!(demux.queued(), r.packets.len(), "{}: queued count", f.name);
        for (idx, rp) in r.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(p.stream_index, 0, "{}: pkt {idx} stream", f.name);
            assert_eq!(Some(p.pts), rp.pts, "{}: pkt {idx} pts", f.name);
            assert_eq!(Some(p.dts), rp.dts, "{}: pkt {idx} dts", f.name);
            // ffprobe prints N/A for a zero duration.
            let want_duration = rp.duration.unwrap_or(0);
            assert_eq!(p.duration, want_duration, "{}: pkt {idx} duration", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(p.flags, pkt_flag::KEY, "{}: pkt {idx} flags", f.name);
            if let Some(h) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *h, "{}: pkt {idx} payload", f.name);
            }
        }
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF,
            "{}: end",
            f.name
        );
    }
}

struct MuxCase {
    name: &'static str,
    golden: &'static str,
    bitexact: bool,
    precision: i32,
    metadata: &'static [(&'static str, &'static str)],
    packets: &'static [(i64, &'static str)],
}

const LRC_MUX_CASES: &[MuxCase] = &[
    MuxCase {
        name: "mux_basic",
        golden: "tests/lrc/mux_basic.mux.lrc.hex",
        bitexact: false,
        precision: 2,
        metadata: &[("encoder", "Lavf63.16.100")],
        packets: &[(1_000_000, "hello world"), (3_250_000, "second line")],
    },
    MuxCase {
        name: "mux_bitexact",
        golden: "tests/lrc/mux_bitexact.mux.lrc.hex",
        bitexact: true,
        precision: 2,
        metadata: &[],
        packets: &[(1_000_000, "hello world"), (3_250_000, "second line")],
    },
    MuxCase {
        name: "mux_meta",
        golden: "tests/lrc/mux_meta.mux.lrc.hex",
        bitexact: false,
        precision: 2,
        metadata: &[
            ("ti", "Title"),
            ("ar", "Artist"),
            ("custom", "value"),
            ("encoder", "Lavf63.16.100"),
        ],
        packets: &[(1_000_000, "hello world"), (3_250_000, "second line")],
    },
    MuxCase {
        name: "mux_meta_bitexact",
        golden: "tests/lrc/mux_meta_bitexact.mux.lrc.hex",
        bitexact: true,
        precision: 2,
        metadata: &[("ti", "Title"), ("encoder_version", "EV")],
        packets: &[(1_000_000, "hello world"), (3_250_000, "second line")],
    },
    MuxCase {
        name: "mux_multiline",
        golden: "tests/lrc/mux_multiline.mux.lrc.hex",
        bitexact: false,
        precision: 4,
        metadata: &[("encoder", "Lavf63.16.100")],
        packets: &[(1_000_000, "hello world"), (3_250_000, "second line")],
    },
    MuxCase {
        name: "mux_multiline_text",
        golden: "tests/lrc/mux_multiline_text.mux.lrc.hex",
        bitexact: false,
        precision: 2,
        metadata: &[("encoder", "Lavf63.16.100")],
        packets: &[(5_000_000, "line one\nline two")],
    },
];

#[test]
fn lrc_muxer_is_byte_exact_with_ffmpeg() {
    for c in LRC_MUX_CASES {
        let golden = load_hex(c.golden);
        let mut ctx = AVFormatContext::new("out.lrc");
        if c.bitexact {
            ctx.flags |= fmt_flags::BITEXACT;
        }
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
            st.codecpar.codec_id = AV_CODEC_ID_TEXT;
        }
        let mut mux = LrcMuxer::new();
        mux.set_precision(c.precision).unwrap();
        let meta: Vec<(String, String)> = c
            .metadata
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        mux.set_metadata(&meta);
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        for (pts, text) in c.packets {
            let mut pkt = rustmpeg_util::AVPacket::new(text.as_bytes());
            pkt.pts = *pts;
            mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        }
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        assert_eq!(io.into_bytes(), golden, "{}: byte exact", c.name);
    }
}

#[test]
fn lrc_muxer_edge_cases() {
    let mut ctx = AVFormatContext::new("out.lrc");
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        st.codecpar.codec_id = AV_CODEC_ID_TEXT;
    }
    // Bitexact: no metadata, one blank line then the entries.
    ctx.flags |= fmt_flags::BITEXACT;
    let mut run = |mux: &mut LrcMuxer, packets: &[(i64, &[u8])]| {
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        for (pts, text) in packets {
            let mut pkt = rustmpeg_util::AVPacket::new(text);
            pkt.pts = *pts;
            mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        }
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        io.into_bytes()
    };
    let mut mux = LrcMuxer::new();
    // Negative timestamps keep the sign in the prefix.
    let out = run(&mut mux, &[(-500_000, b"neg")]);
    assert_eq!(out, b"\n[-00:00.50]neg\n");
    // All-newline payload: the muxer still emits one (empty) entry.
    let out = run(&mut mux, &[(1_000_000, b"\n\r\n")]);
    assert_eq!(out, b"\n[00:01.00]\n");
    // Embedded CRLF is split into two entries.
    let out = run(&mut mux, &[(2_000_000, b"abc\r\ndef\r\n")]);
    assert_eq!(out, b"\n[00:02.00]abc\n[00:02.00]def\n");
    // AV_NOPTS_VALUE packets are skipped entirely.
    let out = run(&mut mux, &[(AV_NOPTS_VALUE, b"skip")]);
    assert_eq!(out, b"\n");
    // Precision range is 1..=6.
    assert_eq!(mux.set_precision(0).unwrap_err(), -22);
    assert_eq!(mux.set_precision(7).unwrap_err(), -22);
    assert!(mux.set_precision(6).is_ok());
    let out = run(&mut mux, &[(1_234_567, b"p")]);
    assert_eq!(out, b"\n[00:01.234567]p\n");

    // Unsupported codec and missing stream.
    ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_EIA_608;
    let mut io = MemoryIo::new_writable();
    let mut mux2 = LrcMuxer::new();
    assert_eq!(mux2.write_header(&mut ctx, &mut io).unwrap_err(), -22);
    let mut empty = AVFormatContext::new("e.lrc");
    assert_eq!(
        mux2.write_header(&mut empty, &mut io).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn lrc_muxer_creation_time_standardized() {
    let mut ctx = AVFormatContext::new("out.lrc");
    ctx.flags |= fmt_flags::BITEXACT;
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        st.codecpar.codec_id = AV_CODEC_ID_SUBRIP;
    }
    let mut mux = LrcMuxer::new();
    mux.set_metadata(&[(
        "creation_time".to_string(),
        "2020-01-02 03:04:05".to_string(),
    )]);
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    assert_eq!(io.into_bytes(), b"[creation_time:2020-01-02T03:04:05Z]\n\n");
}
