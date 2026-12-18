//! Byte-exact oracle test for the CRC testing muxer (`crcenc.c`).
//!
//! The raw YUV420P input is embedded as hex under `tests/crc/`; the matching
//! `*.crc.txt` files are the exact stdout of ffmpeg 9.1:
//!
//! ```text
//! ffmpeg -v error -f rawvideo -pix_fmt yuv420p -s 16x8 -i in.yuv -c copy -f crc -
//! ```
//!
//! Packets come from the crate's rawvideo demuxer, are written with
//! [`CrcMuxer`], and the muxer output must be byte-identical to the reference
//! (CRC testing has no demuxer, so ffprobe is not involved).

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{CrcMuxer, RawvideoDemuxer};
use rustmpeg_util::{AV_PIX_FMT_YUV420P, AVERROR_EOF, AVRational};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    /// Number of rawvideo packets the demuxer produces.
    packets: usize,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "crc_frames",
        input: "tests/crc/crc_frames.yuv.hex",
        reference: "tests/crc/crc_frames.crc.txt",
        packets: 3,
    },
    Fixture {
        name: "crc_trunc",
        input: "tests/crc/crc_trunc.yuv.hex",
        reference: "tests/crc/crc_trunc.crc.txt",
        packets: 1,
    },
];

#[test]
fn oracle_crc_mux_byte_identical() {
    for f in FIXTURES {
        let data = load_hex(f.input);

        // Demux the same packets ffmpeg's rawvideo demuxer hands to the muxer.
        let mut demux = RawvideoDemuxer::new(AV_PIX_FMT_YUV420P, 16, 8, AVRational::new(25, 1));
        let mut ictx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ictx, &mut io).unwrap();
        let mut packets = Vec::new();
        loop {
            match demux.read_packet(&mut ictx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF, "{}: end of stream", f.name);
                    break;
                }
            }
        }
        assert_eq!(packets.len(), f.packets, "{}: packet count", f.name);

        let mut mux = CrcMuxer::new();
        let mut octx = AVFormatContext::new(f.name);
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut octx, &mut out).unwrap();
        for p in &packets {
            mux.write_packet(&mut octx, &mut out, p).unwrap();
        }
        mux.write_trailer(&mut octx, &mut out).unwrap();

        let expected =
            std::fs::read(f.reference).unwrap_or_else(|e| panic!("{}: {e}", f.reference));
        assert_eq!(out.into_bytes(), expected, "{}: mux output", f.name);
    }
}
