//! `mjpegadump` bitstream filter
//! (`libavcodec/bsf/mjpega_dump_header.c`, release/9.1).
//!
//! Rewrites an MJPEG-A packet (as produced by the AVID/Media 100 style
//! encoders) into the QuickTime "mjpg" format: a 46-byte `APP1` header
//! carrying the offsets of the `DQT`, `DHT`, `SOF0`, `SOS` and scan data
//! segments is prepended, followed by the input payload without its `SOI`.
//!
//! If the input already carries the `mjpg` `APP1` marker the packet is
//! passed through unchanged.  A packet without an `SOS` marker is dropped
//! with `AVERROR_INVALIDDATA`, exactly like C.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MJPEG;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{error::averror, error::AVERROR_INVALIDDATA, AVPacket};

use crate::{rb16, rl32, ByteWriter};

// JPEG marker codes (`libavcodec/mjpeg.h`).
const SOF0: u8 = 0xc0;
const DHT: u8 = 0xc4;
const SOI: u8 = 0xd8;
const SOS: u8 = 0xda;
const DQT: u8 = 0xdb;
const APP1: u8 = 0xe1;

/// The `mjpegadump` bitstream filter.
#[derive(Debug, Default, Clone, Copy)]
pub struct MjpegaDumpHeaderBsf;

impl MjpegaDumpHeaderBsf {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl BitstreamFilter for MjpegaDumpHeaderBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // codec_ids = { AV_CODEC_ID_MJPEG, AV_CODEC_ID_NONE }
        if par.codec_id != AV_CODEC_ID_MJPEG {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let in_data = packet.data();
        let in_size = in_data.len();

        let mut dqt: u32 = 0;
        let mut dht: u32 = 0;
        let mut sof0: u32 = 0;

        // av_new_packet(out, in->size + 44)
        let mut out = ByteWriter::new(in_size + 44);

        out.put_byte(0xff);
        out.put_byte(SOI);
        out.put_byte(0xff);
        out.put_byte(APP1);
        out.put_be16(42); // size
        out.put_be32(0);
        out.put_buffer(b"mjpg");
        out.put_be32((in_size + 44) as u32); // field size
        out.put_be32((in_size + 44) as u32); // pad field size
        out.put_be32(0); // next ptr

        // for (i = 0; i < in->size - 1; i++), int arithmetic: no loop when
        // in->size is 0 or 1.
        for i in 0..in_size.saturating_sub(1) {
            if in_data[i] != 0xff {
                continue;
            }
            match in_data[i + 1] {
                DQT => dqt = (i + 46) as u32,
                DHT => dht = (i + 46) as u32,
                SOF0 => sof0 = (i + 46) as u32,
                SOS => {
                    out.put_be32(dqt); // quant off
                    out.put_be32(dht); // huff off
                    out.put_be32(sof0); // image off
                    out.put_be32((i + 46) as u32); // scan off
                    out.put_be32((i + 46 + rb16(&in_data[i + 2..]) as usize) as u32); // data off
                    out.put_buffer(&in_data[2..]); // skip already written SOI
                    return Ok(Some(crate::packet_with_data(
                        packet,
                        out.written().to_vec(),
                    )));
                }
                APP1 => {
                    if i + 8 < in_size && rl32(&in_data[i + 8..]) == rl32(b"mjpg") {
                        // "bitstream already formatted": move the input ref
                        // to the output unchanged.
                        return Ok(Some(packet.clone()));
                    }
                }
                _ => {}
            }
        }

        // "could not find SOS marker in bitstream"
        Err(AVERROR_INVALIDDATA)
    }

    fn name(&self) -> &'static str {
        "mjpegadump"
    }
}
