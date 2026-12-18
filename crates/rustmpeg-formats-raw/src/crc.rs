//! CRC testing muxer - port of `libavformat/crcenc.c` (`ff_crc_muxer`,
//! FFmpeg release/9.1).
//!
//! The muxer keeps a running Adler-32 over every packet payload (seeded with
//! 1 by `crc_init`) and writes a single line in `write_trailer`:
//!
//! ```text
//! CRC=0x<8 hex digits>\n
//! ```
//!
//! It is a deterministic, self-contained muxer, so its output is checked
//! byte-for-byte against `ffmpeg -f crc` for the same packets.

use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_util::{AVPacket, av_adler32_update};

/// CRC testing muxer (`CRCState` + `ff_crc_muxer`).
#[derive(Debug)]
pub struct CrcMuxer {
    /// `CRCState.crcval` (`uint32_t`, initialized to 1 by `crc_init`).
    crcval: u32,
}

impl Default for CrcMuxer {
    fn default() -> Self {
        Self { crcval: 1 }
    }
}

impl CrcMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Running checksum (observable after `write_packet`).
    #[must_use]
    pub fn crcval(&self) -> u32 {
        self.crcval
    }
}

impl OutputFormat for CrcMuxer {
    fn name(&self) -> &'static str {
        "crc"
    }

    fn long_name(&self) -> &'static str {
        "CRC testing"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // crc_init(): the muxer has no write_header upstream; init runs when
        // the format context is created.
        self.crcval = 1;
        ctx.format_name = "crc".to_string();
        ctx.format_long_name = "CRC testing".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // crc->crcval = av_adler32_update(crc->crcval, pkt->data, pkt->size);
        self.crcval = av_adler32_update(self.crcval, pkt.data());
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let line = format!("CRC=0x{:08x}\n", self.crcval);
        io.avio_write(line.as_bytes())?;
        io.avio_flush()
    }
}
