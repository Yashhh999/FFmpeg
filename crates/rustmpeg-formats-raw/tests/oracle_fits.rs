//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the FITS
//! demuxer and muxer ported from release/9.1 (`libavformat/fitsdec.c`,
//! `libavformat/fitsenc.c`, header parser from `libavcodec/fits.c`).
//!
//! Fixtures and references live under `tests/fits/` and are produced by
//! `gen_fixtures.py`: demux inputs are hex dumps with real ffprobe 9.1 output
//! (`-f fits -show_format -show_streams -show_packets`), the mux references
//! are the exact bytes written by the system ffmpeg 9.1 FITS encoder/muxer
//! together with the encoder packets fed to it, so the muxer port must be
//! byte identical.

mod common;

use common::{Reference, load_hex};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_FITS, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{FitsDemuxer, FitsMuxer};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVPacket, pkt_flag};

struct DemuxFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    /// Error returned by read_packet after the last reference packet.
    end: i32,
}

const DEMUX: &[DemuxFixture] = &[
    DemuxFixture {
        name: "fits_gray",
        input: "tests/fits/fits_gray.fits.hex",
        reference: "tests/fits/fits_gray.fits.ffprobe.txt",
        probe: 99,
        end: AVERROR_EOF,
    },
    DemuxFixture {
        name: "fits_gray16be",
        input: "tests/fits/fits_gray16be.fits.hex",
        reference: "tests/fits/fits_gray16be.fits.ffprobe.txt",
        probe: 99,
        end: AVERROR_EOF,
    },
    DemuxFixture {
        name: "fits_gbrp",
        input: "tests/fits/fits_gbrp.fits.hex",
        reference: "tests/fits/fits_gbrp.fits.ffprobe.txt",
        probe: 99,
        end: AVERROR_EOF,
    },
    DemuxFixture {
        name: "fits_two_images",
        input: "tests/fits/fits_two_images.fits.hex",
        reference: "tests/fits/fits_two_images.fits.ffprobe.txt",
        probe: 99,
        end: AVERROR_EOF,
    },
    DemuxFixture {
        name: "fits_naxis0",
        input: "tests/fits/fits_naxis0.fits.hex",
        reference: "tests/fits/fits_naxis0.fits.ffprobe.txt",
        probe: 99,
        end: AVERROR_EOF,
    },
    DemuxFixture {
        name: "fits_ext_mix",
        input: "tests/fits/fits_ext_mix.fits.hex",
        reference: "tests/fits/fits_ext_mix.fits.ffprobe.txt",
        probe: 99,
        end: AVERROR_EOF,
    },
    DemuxFixture {
        name: "fits_groups",
        input: "tests/fits/fits_groups.fits.hex",
        reference: "tests/fits/fits_groups.fits.ffprobe.txt",
        probe: 99,
        end: AVERROR_EOF,
    },
    DemuxFixture {
        name: "fits_pcount",
        input: "tests/fits/fits_pcount.fits.hex",
        reference: "tests/fits/fits_pcount.fits.ffprobe.txt",
        probe: 99,
        end: AVERROR_EOF,
    },
    DemuxFixture {
        name: "fits_naxis_unknown",
        input: "tests/fits/fits_naxis_unknown.fits.hex",
        reference: "tests/fits/fits_naxis_unknown.fits.ffprobe.txt",
        probe: 99,
        end: AVERROR_EOF,
    },
    DemuxFixture {
        name: "fits_short_data",
        input: "tests/fits/fits_short_data.fits.hex",
        reference: "tests/fits/fits_short_data.fits.ffprobe.txt",
        probe: 99,
        end: AVERROR_EOF,
    },
    DemuxFixture {
        name: "fits_bad_bitpix",
        input: "tests/fits/fits_bad_bitpix.fits.hex",
        reference: "tests/fits/fits_bad_bitpix.fits.ffprobe.txt",
        probe: 99,
        end: AVERROR_INVALIDDATA,
    },
    DemuxFixture {
        name: "fits_missing_bitpix",
        input: "tests/fits/fits_missing_bitpix.fits.hex",
        reference: "tests/fits/fits_missing_bitpix.fits.ffprobe.txt",
        probe: 99,
        end: AVERROR_INVALIDDATA,
    },
    DemuxFixture {
        name: "fits_no_end",
        input: "tests/fits/fits_no_end.fits.hex",
        reference: "tests/fits/fits_no_end.fits.ffprobe.txt",
        probe: 99,
        end: AVERROR_EOF,
    },
    DemuxFixture {
        name: "fits_bad_simple",
        input: "tests/fits/fits_bad_simple.fits.hex",
        reference: "tests/fits/fits_bad_simple.fits.ffprobe.txt",
        probe: 0,
        end: AVERROR_INVALIDDATA,
    },
    DemuxFixture {
        name: "fits_bscale_bad",
        input: "tests/fits/fits_bscale_bad.fits.hex",
        reference: "tests/fits/fits_bscale_bad.fits.ffprobe.txt",
        probe: 99,
        end: AVERROR_INVALIDDATA,
    },
    DemuxFixture {
        name: "fits_short_probe",
        input: "tests/fits/fits_short_probe.fits.hex",
        reference: "tests/fits/fits_short_probe.fits.ffprobe.txt",
        probe: 0,
        end: AVERROR_INVALIDDATA,
    },
    DemuxFixture {
        name: "fits_empty",
        input: "tests/fits/fits_empty.fits.hex",
        reference: "tests/fits/fits_empty.fits.ffprobe.txt",
        probe: 0,
        end: AVERROR_EOF,
    },
];

struct MuxFixture {
    name: &'static str,
    expected: &'static str,
    packets: &'static str,
    /// AVCodecParameters.format (AVPixelFormat).
    format: i32,
    width: i32,
    height: i32,
}

const MUX: &[MuxFixture] = &[
    MuxFixture {
        name: "fits_mux_gray",
        expected: "tests/fits/fits_mux_gray.fits.hex",
        packets: "tests/fits/fits_mux_gray.pkt.hex",
        format: 8, // AV_PIX_FMT_GRAY8
        width: 8,
        height: 6,
    },
    MuxFixture {
        name: "fits_mux_gray16be",
        expected: "tests/fits/fits_mux_gray16be.fits.hex",
        packets: "tests/fits/fits_mux_gray16be.pkt.hex",
        format: 29, // AV_PIX_FMT_GRAY16BE
        width: 8,
        height: 6,
    },
    MuxFixture {
        name: "fits_mux_gbrp",
        expected: "tests/fits/fits_mux_gbrp.fits.hex",
        packets: "tests/fits/fits_mux_gbrp.pkt.hex",
        format: 71, // AV_PIX_FMT_GBRP
        width: 8,
        height: 6,
    },
    MuxFixture {
        name: "fits_mux_gbrap",
        expected: "tests/fits/fits_mux_gbrap.fits.hex",
        packets: "tests/fits/fits_mux_gbrap.pkt.hex",
        format: 111, // AV_PIX_FMT_GBRAP
        width: 8,
        height: 6,
    },
    MuxFixture {
        name: "fits_mux_gbrp16be",
        expected: "tests/fits/fits_mux_gbrp16be.fits.hex",
        packets: "tests/fits/fits_mux_gbrp16be.pkt.hex",
        format: 76, // AV_PIX_FMT_GBRP16BE
        width: 8,
        height: 6,
    },
    MuxFixture {
        name: "fits_mux_gbrap16be",
        expected: "tests/fits/fits_mux_gbrap16be.fits.hex",
        packets: "tests/fits/fits_mux_gbrap16be.pkt.hex",
        format: 112, // AV_PIX_FMT_GBRAP16BE
        width: 8,
        height: 6,
    },
    MuxFixture {
        name: "fits_mux_gray_two",
        expected: "tests/fits/fits_mux_gray_two.fits.hex",
        packets: "tests/fits/fits_mux_gray_two.pkt.hex",
        format: 8,
        width: 8,
        height: 6,
    },
];

#[test]
fn oracle_fits_demux() {
    for f in DEMUX {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = FitsDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: header error {e}", f.name));

        assert_eq!(ctx.format_name, "fits", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Flexible Image Transport System",
            "{}: long name",
            f.name
        );
        assert_eq!(
            ctx.format_name,
            r.format_field("format_name").unwrap(),
            "{}: ref format name",
            f.name
        );
        assert_eq!(
            ctx.format_long_name,
            r.format_field("format_long_name").unwrap(),
            "{}: ref long name",
            f.name
        );
        // fitsdec.c never sets AVFormatContext start_time/duration.
        assert_eq!(ctx.start_time, AV_NOPTS_VALUE, "{}: start", f.name);
        assert_eq!(ctx.duration, AV_NOPTS_VALUE, "{}: duration", f.name);
        assert_eq!(r.format_field("start_time"), Some("N/A"), "{}: ref start", f.name);
        assert_eq!(r.format_field("duration"), Some("N/A"), "{}: ref duration", f.name);
        assert_eq!(ctx.streams.len(), r.streams.len(), "{}: streams", f.name);

        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{}: type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_FITS, "{}: codec", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: tag", f.name);
        assert_eq!(st.time_base, r.time_base(0), "{}: tb", f.name);
        assert_eq!(
            r.stream_field(0, "codec_name").unwrap(),
            "fits",
            "{}: ref codec",
            f.name
        );

        for (idx, rp) in r.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(p.pos, rp.pos.unwrap_or(-1), "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.flags & pkt_flag::KEY != 0,
                rp.flags.contains('K'),
                "{}: pkt {idx} key",
                f.name
            );
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt",
                f.name
            );
            // fitsdec.c sets duration=1 and the key flag only; pts/dts are
            // filled by demux.c.
            assert_eq!(p.duration, 1, "{}: pkt {idx} duration", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(
                p.time_base,
                ctx.streams[0].time_base,
                "{}: pkt {idx} time base",
                f.name
            );
            // Packet = header minus its first 80-byte line + padded data, i.e.
            // the file from pos+80 to the end of the packet.
            let start = rp.pos.unwrap() as usize + 80;
            assert_eq!(
                p.data(),
                &data[start..start + p.size()],
                "{}: pkt {idx} payload",
                f.name
            );
        }

        let err = demux
            .read_packet(&mut ctx, &mut io)
            .err()
            .unwrap_or_else(|| panic!("{}: expected end error {}", f.name, f.end));
        assert_eq!(err, f.end, "{}: end error", f.name);
    }
}

#[test]
fn oracle_fits_mux_byte_identical() {
    for f in MUX {
        let expected = load_hex(f.expected);
        let packets = load_hex(f.packets);

        let mut ctx = AVFormatContext::new(f.name);
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_FITS;
            st.codecpar.format = f.format;
            st.codecpar.width = f.width;
            st.codecpar.height = f.height;
        }
        let mut mux = FitsMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: header error {e}", f.name));
        for (i, chunk) in packets.chunks(2880).enumerate() {
            let pkt = AVPacket::new(chunk);
            mux.write_packet(&mut ctx, &mut io, &pkt)
                .unwrap_or_else(|e| panic!("{}: packet {i} error {e}", f.name));
        }
        mux.write_trailer(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: trailer error {e}", f.name));

        let out = io.into_bytes();
        assert_eq!(out.len(), expected.len(), "{}: output size", f.name);
        assert_eq!(out, expected, "{}: output bytes", f.name);
    }
}

#[test]
fn fits_mux_parameter_errors() {
    // Unsupported pixel format: EINVAL before anything is written.
    let mut ctx = AVFormatContext::new("badfmt");
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_FITS;
        st.codecpar.format = 0; // AV_PIX_FMT_YUV420P
        st.codecpar.width = 8;
        st.codecpar.height = 6;
    }
    let mut io = MemoryIo::new_writable();
    let mut mux = FitsMuxer::new();
    assert_eq!(mux.write_header(&mut ctx, &mut io), Ok(()));
    assert_eq!(
        mux.write_packet(&mut ctx, &mut io, &AVPacket::new(&[0u8; 16])),
        Err(-22)
    );
    assert!(io.as_bytes().is_empty(), "error path writes nothing");

    // No streams: the C code would dereference streams[0]; the port rejects.
    let mut ctx = AVFormatContext::new("empty");
    let mut io = MemoryIo::new_writable();
    assert_eq!(
        FitsMuxer::new().write_packet(&mut ctx, &mut io, &AVPacket::new(&[0u8; 16])),
        Err(-22)
    );
}
