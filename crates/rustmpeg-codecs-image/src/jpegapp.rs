//! JPEG APP-segment injector — port of `libavcodec/bsf/jpegapp.c`.
//!
//! Sidecar format (big-endian), one record per encoded JPEG packet:
//!
//! ```text
//! u32be length
//! u8    payload[length]
//! ```
//!
//! The payload is zero or more complete JPEG APP segments (APP0..APP15),
//! each `FF En` + 16-bit length (length includes those two bytes). A zero
//! length leaves the packet unchanged.
//!
//! After SOI the payload is inserted. If it starts with APP0 and the two
//! bytes immediately after SOI are an APP0 marker, that segment is dropped
//! so the sidecar can replace it. An APP0 preceded by fill bytes or another
//! segment is retained. An APP1-only payload keeps the encoder APP0:
//! SOI, APP1, APP0, DQT, ...
//!
//! A sidecar read or validation error stops further record consumption for
//! this filter context. Flushing does not clear that error.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, averror};

/// `JPEGAPP_MAX_RECORD` (16 MiB).
pub const JPEGAPP_MAX_RECORD: u32 = 16 * 1024 * 1024;

const APP0: u8 = 0xE0;
const APP15: u8 = 0xEF;

/// `AVERROR(EINVAL)` (no dedicated constant in `rustmpeg-util`).
pub const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ERANGE)`.
pub const AVERROR_ERANGE: i32 = averror(34);

/// `jpeg_app_segment_len()`: total segment length (marker + length field +
/// payload) or `AVERROR_INVALIDDATA`.
fn jpeg_app_segment_len(data: &[u8]) -> Result<usize, i32> {
    if data.len() < 4 || data[0] != 0xFF || data[1] < APP0 || data[1] > APP15 {
        return Err(AVERROR_INVALIDDATA);
    }
    let len = u16::from_be_bytes([data[2], data[3]]) as usize;
    if len < 2 || len > data.len() - 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(2 + len)
}

/// `jpegapp_validate_payload()`.
fn jpegapp_validate_payload(data: &[u8]) -> Result<(), i32> {
    let mut pos = 0usize;
    while pos < data.len() {
        let n = jpeg_app_segment_len(&data[pos..])?;
        pos += n;
    }
    Ok(())
}

/// Port of the `jpegapp` bitstream filter (`jpegapp_filter()` state).
#[derive(Debug, Clone)]
pub struct JpegAppFilter {
    sidecar: Vec<u8>,
    /// `GetByteContext gb` position in `sidecar` (bytes consumed).
    pos: usize,
    /// Sticky sidecar error (`s->read_error`).
    read_error: i32,
    /// `s->packet_index`.
    packet_index: i64,
    /// Start of the current record's payload (`s->gb.buffer`).
    payload: usize,
}

impl JpegAppFilter {
    #[must_use]
    pub fn new(sidecar: Vec<u8>) -> Self {
        Self {
            sidecar,
            pos: 0,
            read_error: 0,
            packet_index: 0,
            payload: 0,
        }
    }

    /// Sidecar bytes consumed so far (tests / diagnostics).
    #[must_use]
    pub const fn sidecar_pos(&self) -> usize {
        self.pos
    }

    /// Sticky read error, if any.
    #[must_use]
    pub const fn read_error(&self) -> i32 {
        self.read_error
    }

    /// `jpegapp_read_record()`: reads the length prefix, validates the
    /// payload and leaves `gb.buffer` pointing at it. Returns the record
    /// payload size.
    fn read_record(&mut self) -> Result<usize, i32> {
        let left = self.sidecar.len() - self.pos;
        if left == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if left < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let n = u32::from_be_bytes([
            self.sidecar[self.pos],
            self.sidecar[self.pos + 1],
            self.sidecar[self.pos + 2],
            self.sidecar[self.pos + 3],
        ]);
        self.pos += 4;
        if n > JPEGAPP_MAX_RECORD {
            return Err(AVERROR_INVALIDDATA);
        }
        if n != 0 {
            let left = self.sidecar.len() - self.pos;
            if n as usize > left {
                return Err(AVERROR_INVALIDDATA);
            }
            jpegapp_validate_payload(&self.sidecar[self.pos..self.pos + n as usize])?;
        }
        self.payload = self.pos;
        Ok(n as usize)
    }

    /// Core of `jpegapp_filter()`: one packet in, one filtered packet out.
    /// Errors are sticky for sidecar failures, exactly like `s->read_error`.
    ///
    /// # Errors
    /// Returns `AVERROR_INVALIDDATA` for a malformed sidecar record, a
    /// non-JPEG packet or an invalid existing APP0 segment;
    /// `AVERROR(ERANGE)` when the output size overflows `INT_MAX`.
    pub fn filter_packet(&mut self, packet: &[u8]) -> Result<Vec<u8>, i32> {
        let mut rec_size = 0usize;
        let mut ret = self.read_error;
        if ret == 0 {
            match self.read_record() {
                Ok(n) => rec_size = n,
                Err(e) => ret = e,
            }
        }
        self.packet_index += 1;
        if ret < 0 {
            self.read_error = ret;
            return Err(ret);
        }

        if packet.len() < 2 || u16::from_be_bytes([packet[0], packet[1]]) != 0xFFD8 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut src_off = 2usize;
        if rec_size >= 2
            && self.sidecar[self.payload] == 0xFF
            && self.sidecar[self.payload + 1] == APP0
            && packet.len() >= 4
            && packet[2] == 0xFF
            && packet[3] == APP0
        {
            let skip = jpeg_app_segment_len(&packet[2..])?;
            src_off = 2 + skip;
        }

        if rec_size == 0 {
            return Ok(packet.to_vec());
        }

        if packet.len() - src_off > i32::MAX as usize - 2 - rec_size {
            return Err(AVERROR_ERANGE);
        }
        let mut out = Vec::with_capacity(2 + rec_size + (packet.len() - src_off));
        out.extend_from_slice(&packet[..2]);
        out.extend_from_slice(&self.sidecar[self.payload..self.payload + rec_size]);
        out.extend_from_slice(&packet[src_off..]);
        self.pos += rec_size;
        Ok(out)
    }

    fn filter_avpacket(&mut self, packet: &AVPacket) -> Result<AVPacket, i32> {
        let data = self.filter_packet(packet.data())?;
        // av_packet_copy_props() / av_packet_ref() analogues.
        let mut out = AVPacket::new(&data);
        out.pts = packet.pts;
        out.dts = packet.dts;
        out.duration = packet.duration;
        out.stream_index = packet.stream_index;
        out.flags = packet.flags;
        out.pos = packet.pos;
        out.time_base = packet.time_base;
        out.side_data.clone_from(&packet.side_data);
        Ok(out)
    }
}

impl BitstreamFilter for JpegAppFilter {
    fn init(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        if self.sidecar.is_empty() {
            return Err(AVERROR_EINVAL);
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        self.filter_avpacket(packet).map(Some)
    }

    fn name(&self) -> &'static str {
        "jpegapp"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app_seg(marker: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![0xFF, marker];
        v.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        v.extend_from_slice(payload);
        v
    }

    fn record(payload: &[u8]) -> Vec<u8> {
        let mut v = (payload.len() as u32).to_be_bytes().to_vec();
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn inject_app1_after_soi() {
        let app1 = app_seg(0xE1, b"TEST!!");
        let mut f = JpegAppFilter::new(record(&app1));
        f.init(&AVCodecParameters::new(0, 0)).unwrap();
        let jpg = [0xFF, 0xD8, 0xFF, 0xDB, 1, 2, 3, 4];
        let out = f.filter_packet(&jpg).unwrap();
        let mut want = vec![0xFF, 0xD8];
        want.extend_from_slice(&app1);
        want.extend_from_slice(&[0xFF, 0xDB, 1, 2, 3, 4]);
        assert_eq!(out, want);
    }

    #[test]
    fn replace_existing_app0() {
        let new_app0 = app_seg(0xE0, b"ABCD");
        let mut f = JpegAppFilter::new(record(&new_app0));
        let old_app0 = app_seg(0xE0, b"JFIF\0\x01\x02");
        let mut jpg = vec![0xFF, 0xD8];
        jpg.extend_from_slice(&old_app0);
        jpg.extend_from_slice(&[0xFF, 0xFE, 0, 2]);
        let out = f.filter_packet(&jpg).unwrap();
        let mut want = vec![0xFF, 0xD8];
        want.extend_from_slice(&new_app0);
        want.extend_from_slice(&[0xFF, 0xFE, 0, 2]);
        assert_eq!(out, want);
    }

    #[test]
    fn app1_payload_keeps_app0() {
        let app1 = app_seg(0xE1, b"X");
        let mut f = JpegAppFilter::new(record(&app1));
        let old_app0 = app_seg(0xE0, b"JFIF\0");
        let mut jpg = vec![0xFF, 0xD8];
        jpg.extend_from_slice(&old_app0);
        jpg.extend_from_slice(&[0xFF, 0xDB, 0, 2]);
        let out = f.filter_packet(&jpg).unwrap();
        let mut want = vec![0xFF, 0xD8];
        want.extend_from_slice(&app1);
        want.extend_from_slice(&old_app0);
        want.extend_from_slice(&[0xFF, 0xDB, 0, 2]);
        assert_eq!(out, want);
    }

    #[test]
    fn zero_length_is_passthrough() {
        let mut f = JpegAppFilter::new(record(&[]));
        let jpg = [0xFF, 0xD8, 0xFF, 0xE0, 0, 2];
        assert_eq!(f.filter_packet(&jpg).unwrap(), jpg.to_vec());
    }

    #[test]
    fn truncated_and_invalid_inputs_never_panic() {
        // Invalid APP segment length in the sidecar payload.
        let mut f = JpegAppFilter::new(record(&[0xFF, 0xE1, 0x00, 0x09, 0]));
        assert_eq!(
            f.filter_packet(&[0xFF, 0xD8]).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // Sticky error: next packet fails identically even with a good sidecar
        // tail (no further record is consumed).
        assert_eq!(
            f.filter_packet(&[0xFF, 0xD8]).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // Truncated length prefix.
        let mut f = JpegAppFilter::new(vec![0, 0]);
        assert_eq!(
            f.filter_packet(&[0xFF, 0xD8]).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // Record longer than the sidecar.
        let mut f = JpegAppFilter::new(vec![0, 0, 0, 4, 0xFF]);
        assert_eq!(
            f.filter_packet(&[0xFF, 0xD8]).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // Not a JPEG packet.
        let mut f = JpegAppFilter::new(record(&[]));
        assert_eq!(f.filter_packet(&[0xFF]).unwrap_err(), AVERROR_INVALIDDATA);
        // Existing APP0 truncated inside the packet.
        let mut f = JpegAppFilter::new(record(&[0xFF, 0xE0, 0, 2]));
        assert_eq!(
            f.filter_packet(&[0xFF, 0xD8, 0xFF, 0xE0, 0, 9, 1])
                .unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn empty_sidecar_fails_init() {
        let mut f = JpegAppFilter::new(Vec::new());
        assert_eq!(
            f.init(&AVCodecParameters::new(0, 0)).unwrap_err(),
            AVERROR_EINVAL
        );
    }
}
