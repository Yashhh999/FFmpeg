//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the DXA
//! demuxer ported from release/9.1 (`libavformat/dxa.c`, `ff_dxa_demuxer`).
//!
//! Fixture bytes are embedded as hex under `tests/dxa/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output
//! (`ffprobe -show_format -show_streams -show_packets`) captured by
//! `gen_fixtures.py`. DXA has no muxer in FFmpeg 9.1.
//!
//! Demuxer-owned packet fields are compared against an independent
//! re-simulation of dxa.c (payload bytes, stream index, size, pos, flags).
//! Timestamps/durations are filled in by demux.c (not the demuxer), so our
//! packets must keep `pts`/`dts` at AV_NOPTS_VALUE and `duration` at 0; the
//! ffprobe reference values are only cross-checked for the demuxer-owned
//! fields.

mod common;

use common::{Reference, load_hex};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::DxaDemuxer;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational, pkt_flag};

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    /// Expected end-of-stream error after the last packet (successful headers).
    end: Option<i32>,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "dxa_nosound",
        input: "tests/dxa/dxa_nosound.dxa.hex",
        reference: "tests/dxa/dxa_nosound.dxa.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
    },
    Fixture {
        name: "dxa_cmap",
        input: "tests/dxa/dxa_cmap.dxa.hex",
        reference: "tests/dxa/dxa_cmap.dxa.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
    },
    Fixture {
        name: "dxa_sound_pcm",
        input: "tests/dxa/dxa_sound_pcm.dxa.hex",
        reference: "tests/dxa/dxa_sound_pcm.dxa.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
    },
    Fixture {
        name: "dxa_flags",
        input: "tests/dxa/dxa_flags.dxa.hex",
        reference: "tests/dxa/dxa_flags.dxa.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
    },
    Fixture {
        name: "dxa_sound_rate_override",
        input: "tests/dxa/dxa_sound_rate_override.dxa.hex",
        reference: "tests/dxa/dxa_sound_rate_override.dxa.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
    },
    Fixture {
        name: "dxa_sound_extensible",
        input: "tests/dxa/dxa_sound_extensible.dxa.hex",
        reference: "tests/dxa/dxa_sound_extensible.dxa.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
    },
    Fixture {
        name: "dxa_bad_tag",
        input: "tests/dxa/dxa_bad_tag.dxa.hex",
        reference: "tests/dxa/dxa_bad_tag.dxa.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: Some(AVERROR_INVALIDDATA),
    },
    Fixture {
        name: "dxa_trunc",
        input: "tests/dxa/dxa_trunc.dxa.hex",
        reference: "tests/dxa/dxa_trunc.dxa.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: Some(AVERROR_INVALIDDATA),
    },
    Fixture {
        name: "dxa_noframes",
        input: "tests/dxa/dxa_noframes.dxa.hex",
        reference: "tests/dxa/dxa_noframes.dxa.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: None,
    },
    Fixture {
        name: "dxa_badmagic",
        input: "tests/dxa/dxa_badmagic.dxa.hex",
        reference: "tests/dxa/dxa_badmagic.dxa.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: None,
    },
    Fixture {
        name: "dxa_short",
        input: "tests/dxa/dxa_short.dxa.hex",
        reference: "tests/dxa/dxa_short.dxa.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: None,
    },
];

fn codec_id_for_name(name: &str) -> i32 {
    match name {
        "dxa" => AV_CODEC_ID_DXA,
        "pcm_s16le" => AV_CODEC_ID_PCM_S16LE,
        "pcm_u8" => AV_CODEC_ID_PCM_U8,
        "pcm_f32le" => AV_CODEC_ID_PCM_F32LE,
        "pcm_alaw" => AV_CODEC_ID_PCM_ALAW,
        "pcm_mulaw" => AV_CODEC_ID_PCM_MULAW,
        other => panic!("unmapped oracle codec name {other}"),
    }
}

fn channel_mask_for_name(name: &str) -> Option<u64> {
    match name {
        "unknown" => Some(0),
        "mono" => Some(0x4),
        "stereo" => Some(0x3),
        other => panic!("unmapped oracle channel layout {other}"),
    }
}

fn tag_from_ref(v: &str) -> u32 {
    u32::from_str_radix(v.trim_start_matches("0x"), 16).unwrap()
}

// ---------------------------------------------------------------- simulation

/// Independent re-implementation of `dxa_read_header` + `dxa_read_packet`.
struct Sim {
    data: Vec<u8>,
    frames: i32,
    has_sound: bool,
    bpc: i32,
    bytes_left: u32,
    wavpos: i64,
    vidpos: i64,
    readvid: bool,
}

fn rb16(d: &[u8], i: usize) -> u32 {
    let b = |j: usize| u32::from(d.get(j).copied().unwrap_or(0));
    (b(i) << 8) | b(i + 1)
}

fn rb32(d: &[u8], i: usize) -> u32 {
    (rb16(d, i) << 16) | rb16(d, i + 2)
}

fn rl32(d: &[u8], i: usize) -> u32 {
    let b = |j: usize| u32::from(d.get(j).copied().unwrap_or(0));
    b(i) | (b(i + 1) << 8) | (b(i + 2) << 16) | (b(i + 3) << 24)
}

impl Sim {
    fn header(data: &[u8]) -> Result<Self, i32> {
        if rl32(data, 0) != u32::from_le_bytes(*b"DEXA") {
            return Err(AVERROR_INVALIDDATA);
        }
        let frames = rb16(data, 5) as i32;
        if frames == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut s = Sim {
            data: data.to_vec(),
            frames,
            has_sound: false,
            bpc: 0,
            bytes_left: 0,
            wavpos: 0,
            vidpos: 19,
            readvid: true,
        };
        if rl32(data, 15) == u32::from_le_bytes(*b"WAVE") {
            s.has_sound = true;
            let size = rb32(data, 19);
            s.vidpos = 23 + i64::from(size);
            let fsize = rl32(data, 39) as usize;
            let mut pos = 43 + fsize;
            let mut data_size;
            loop {
                let tag = rl32(data, pos);
                data_size = rl32(data, pos + 4);
                pos += 8;
                if tag == u32::from_le_bytes(*b"data") {
                    break;
                }
                pos += data_size as usize;
            }
            let block_align = u16::from_le_bytes([
                data.get(55).copied().unwrap_or(0),
                data.get(56).copied().unwrap_or(0),
            ]) as i32;
            let mut bpc = (i64::from(data_size) + i64::from(frames) - 1) / i64::from(frames);
            if block_align != 0 {
                bpc = ((bpc - 1 + i64::from(block_align)) / i64::from(block_align))
                    * i64::from(block_align);
            }
            s.bpc = bpc as i32;
            s.bytes_left = data_size;
            s.wavpos = pos as i64;
            s.readvid = false;
        }
        Ok(s)
    }

    fn next(&mut self) -> Result<(i32, Vec<u8>), i32> {
        if !self.readvid && self.has_sound && self.bytes_left != 0 {
            self.readvid = true;
            let size = self.bytes_left.min(self.bpc as u32) as usize;
            let start = self.wavpos as usize;
            if start + size > self.data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let out = self.data[start..start + size].to_vec();
            self.bytes_left -= size as u32;
            self.wavpos += size as i64;
            return Ok((1, out));
        }
        let mut pal: Vec<u8> = Vec::new();
        loop {
            let pos = self.vidpos as usize;
            if self.frames == 0 || pos >= self.data.len() {
                return Err(AVERROR_EOF);
            }
            if pos + 4 > self.data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let tag = rl32(&self.data, pos);
            match tag {
                x if x == u32::from_le_bytes(*b"NULL") => {
                    let mut out = pal.clone();
                    out.extend_from_slice(b"NULL");
                    self.frames -= 1;
                    self.vidpos += 4;
                    self.readvid = false;
                    return Ok((0, out));
                }
                x if x == u32::from_le_bytes(*b"CMAP") => {
                    if pos + 772 > self.data.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    pal = self.data[pos..pos + 772].to_vec();
                    self.vidpos += 772;
                }
                x if x == u32::from_le_bytes(*b"FRAM") => {
                    if pos + 9 > self.data.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let hdr = &self.data[pos..pos + 9];
                    let size = rb32(hdr, 5) as usize;
                    if size > 0xFFFFFF {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if pos + 9 + size > self.data.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut out = pal.clone();
                    out.extend_from_slice(hdr);
                    out.extend_from_slice(&self.data[pos + 9..pos + 9 + size]);
                    self.frames -= 1;
                    self.vidpos += (9 + size) as i64;
                    self.readvid = false;
                    return Ok((0, out));
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }
        }
    }
}

#[test]
fn oracle_dxa_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = DxaDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        // ---- format-level fields owned by the demuxer
        assert_eq!(ctx.format_name, "dxa", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "DXA", "{}: long name", f.name);
        assert_eq!(ctx.format_name, r.format_field("format_name").unwrap());
        assert_eq!(
            ctx.format_long_name,
            r.format_field("format_long_name").unwrap()
        );
        if let Some(v) = r.format_field("start_time") {
            assert_eq!(
                ctx.start_time,
                Reference::seconds_to_us(v),
                "{}: start_time",
                f.name
            );
        }
        if let Some(v) = r.format_field("duration") {
            assert_eq!(
                ctx.duration,
                Reference::seconds_to_us(v),
                "{}: duration",
                f.name
            );
        }
        assert_eq!(ctx.streams.len(), r.streams.len(), "{}: stream count", f.name);

        // ---- per-stream codecpar/timebase fields owned by the demuxer
        for (i, st) in ctx.streams.iter().enumerate() {
            let name = r.stream_field(i, "codec_name").unwrap();
            assert_eq!(
                st.codecpar.codec_id,
                codec_id_for_name(name),
                "{}: stream {i} codec id",
                f.name
            );
            assert_eq!(st.time_base, r.time_base(i), "{}: stream {i} tb", f.name);
            let tag = r.stream_field(i, "codec_tag").unwrap();
            assert_eq!(
                st.codecpar.codec_tag,
                tag_from_ref(tag),
                "{}: stream {i} codec tag",
                f.name
            );
            if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                assert_eq!(
                    st.codecpar.width.to_string(),
                    r.stream_field(i, "width").unwrap(),
                    "{}: stream {i} width",
                    f.name
                );
                assert_eq!(
                    st.codecpar.height.to_string(),
                    r.stream_field(i, "height").unwrap(),
                    "{}: stream {i} height",
                    f.name
                );
            } else {
                assert_eq!(
                    st.codecpar.sample_rate.to_string(),
                    r.stream_field(i, "sample_rate").unwrap(),
                    "{}: stream {i} sample rate",
                    f.name
                );
                assert_eq!(
                    st.codecpar.ch_layout.nb_channels.to_string(),
                    r.stream_field(i, "channels").unwrap(),
                    "{}: stream {i} channels",
                    f.name
                );
                assert_eq!(
                    Some(st.codecpar.ch_layout.mask),
                    channel_mask_for_name(r.stream_field(i, "channel_layout").unwrap()),
                    "{}: stream {i} channel layout",
                    f.name
                );
                assert_eq!(
                    st.codecpar.bits_per_coded_sample.to_string(),
                    r.stream_field(i, "bits_per_sample").unwrap(),
                    "{}: stream {i} bits",
                    f.name
                );
                if let Some(br) = r.stream_field(i, "bit_rate") {
                    if br != "N/A" {
                        assert_eq!(
                            st.codecpar.bit_rate.to_string(),
                            br,
                            "{}: stream {i} bit rate",
                            f.name
                        );
                    }
                }
            }
        }

        // ---- packets: demuxer-owned fields vs ffprobe + the simulation
        let mut sim = Sim::header(&data).expect("header simulation");
        for (idx, rp) in r.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            let (stream, expected) = sim.next().expect("simulated packet");
            assert_eq!(p.stream_index, stream, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} ref stream", f.name);
            assert_eq!(p.data(), &expected[..], "{}: pkt {idx} payload", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} ref size", f.name);
            assert_eq!(p.pos, rp.pos.unwrap_or(-1), "{}: pkt {idx} pos", f.name);
            // av_get_packet does not set the key flag; demux.c marks audio
            // packets as key frames.
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt flag",
                f.name
            );
            // dxa.c sets none of these; demux.c does.
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(
                p.time_base,
                ctx.streams[p.stream_index as usize].time_base,
                "{}: pkt {idx} time base",
                f.name
            );
        }
        if let Some(end) = f.end {
            let err = demux
                .read_packet(&mut ctx, &mut io)
                .err()
                .unwrap_or_else(|| panic!("{}: expected end error {end}", f.name));
            assert_eq!(err, end, "{}: end error", f.name);
        }
    }
}

#[test]
fn dxa_probe_heuristics() {
    let mut hdr = vec![0u8; 19];
    hdr[..4].copy_from_slice(b"DEXA");
    hdr[11..13].copy_from_slice(&320u16.to_be_bytes());
    hdr[13..15].copy_from_slice(&200u16.to_be_bytes());
    assert_eq!(DxaDemuxer::new().probe(&hdr), 100);

    let mut bad = hdr.clone();
    bad[0] = b'X';
    assert_eq!(DxaDemuxer::new().probe(&bad), 0);

    let mut bad = hdr.clone();
    bad[11..13].copy_from_slice(&0u16.to_be_bytes());
    assert_eq!(DxaDemuxer::new().probe(&bad), 0);

    let mut bad = hdr.clone();
    bad[13..15].copy_from_slice(&2049u16.to_be_bytes());
    assert_eq!(DxaDemuxer::new().probe(&bad), 0);

    assert_eq!(DxaDemuxer::new().probe(&hdr[..14]), 0);
}

#[test]
fn dxa_time_base_reduction() {
    // fps field 40 -> 1000/40 reduced to 25/1, swapped into tb = 1/25.
    let data = load_hex("tests/dxa/dxa_nosound.dxa.hex");
    let mut demux = DxaDemuxer::new();
    let mut ctx = AVFormatContext::new("tb");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 25));
    assert_eq!(ctx.duration, 120_000); // 3 frames at 40 ms
    assert_eq!(ctx.start_time, 0);
}
