//! MPEG-PS/VOB demuxer — port of `libavformat/mpeg.c` (release/9.1).
//!
//! Scope (`mpegps_*` half of mpeg.c + `mpeg.h`):
//! - `mpegps_probe` heuristic (`check_pes` / `check_pack_header`)
//! - `mpegps_read_header` (`IMKH` CCTV / `Sofdec` sniffing)
//! - start-code scanner with persistent `header_state`
//! - `mpegps_read_pes_header`: MPEG-1 and MPEG-2 PES headers, stuffing,
//!   buffer scale/size, 33-bit PTS/DTS, PES extension (private data,
//!   packet sequence counter, P-STD buffer, extension 2 stream id),
//!   pack/system-header/padding/private_stream_2 skipping, DVD-NAV PCI/DSI
//!   detection (132-byte sectors), `PROGRAM_STREAM_MAP` parsing,
//!   `PRIVATE_STREAM_1` substream id classification (DVD AC-3/LPCM/MLP/DTS,
//!   raw AC-3 sync) and Dolby `Sofdec` detection.
//! - `mpegps_read_packet`: PSM elementary-stream type mapping, stream
//!   creation with `id = start_code`, codec id/type assignment, LPCM/MLP
//!   substream-header skipping, MPEG-1/2 video CAVS detection.
//!
//! The demuxer emits one packet per PES payload chunk, exactly like
//! upstream `mpegps_read_packet` (FFmpeg then feeds those chunks to the
//! per-stream parsers). `AVFMT_SHOW_IDS | AVFMT_TS_DISCONT` flags and the
//! `read_timestamp` index hook are the only upstream pieces not modelled.

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket};

use crate::elementary;
use crate::parsers::{ElementarySplitter, SplitOutput};

// mpeg.h
pub const PACK_START_CODE: i32 = 0x0000_01ba;
pub const SYSTEM_HEADER_START_CODE: i32 = 0x0000_01bb;
pub const SEQUENCE_END_CODE: i32 = 0x0000_01b7;
pub const PACKET_START_CODE_PREFIX: i32 = 0x0000_0100;
pub const ISO_11172_END_CODE: i32 = 0x0000_01b9;

pub const PROGRAM_STREAM_MAP: i32 = 0x1bc;
pub const PRIVATE_STREAM_1: i32 = 0x1bd;
pub const PADDING_STREAM: i32 = 0x1be;
pub const PRIVATE_STREAM_2: i32 = 0x1bf;

pub const AUDIO_ID: i32 = 0xc0;
pub const VIDEO_ID: i32 = 0xe0;
pub const H264_ID: i32 = 0xe2;
pub const AC3_ID: i32 = 0x80;
pub const DTS_ID: i32 = 0x88;
pub const LPCM_ID: i32 = 0xa0;
pub const SUB_ID: i32 = 0x20;

pub const STREAM_TYPE_VIDEO_MPEG1: u8 = 0x01;
pub const STREAM_TYPE_VIDEO_MPEG2: u8 = 0x02;
pub const STREAM_TYPE_AUDIO_MPEG1: u8 = 0x03;
pub const STREAM_TYPE_AUDIO_MPEG2: u8 = 0x04;
pub const STREAM_TYPE_PRIVATE_SECTION: u8 = 0x05;
pub const STREAM_TYPE_PRIVATE_DATA: u8 = 0x06;
pub const STREAM_TYPE_AUDIO_AAC: u8 = 0x0f;
pub const STREAM_TYPE_VIDEO_MPEG4: u8 = 0x10;
pub const STREAM_TYPE_VIDEO_H264: u8 = 0x1b;
pub const STREAM_TYPE_VIDEO_HEVC: u8 = 0x24;
pub const STREAM_TYPE_VIDEO_VVC: u8 = 0x33;
pub const STREAM_TYPE_VIDEO_CAVS: u8 = 0x42;
pub const STREAM_TYPE_AUDIO_AC3: u8 = 0x81;

pub const MAX_SYNC_SIZE: i32 = 100_000;

/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
pub const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `FFERROR_REDO`: internal "restart header scan" sentinel.
const FFERROR_REDO: i32 = -0x4f44_4552; // FFERRTAG('R','E','D','O')

/// `AV_PKT_DATA_MPEGTS_STREAM_ID`-style side data is not emitted by mpegps.
const _: () = ();

/// `MpegDemuxContext`.
#[derive(Clone)]
pub struct MpegDemuxContext {
    pub header_state: i32,
    pub psm_es_type: [u8; 256],
    pub sofdec: i32,
    pub dvd: i32,
    pub imkh_cctv: i32,
    pub raw_ac3: i32,
}

impl Default for MpegDemuxContext {
    fn default() -> Self {
        Self {
            header_state: 0,
            psm_es_type: [0; 256],
            sofdec: 0,
            dvd: 0,
            imkh_cctv: 0,
            raw_ac3: 0,
        }
    }
}

/// MPEG-PS/VOB demuxer state.
pub struct MpegPsDemuxer {
    m: MpegDemuxContext,
    /// Packets produced but not yet returned (`parse_queue` analogue).
    queue: VecDeque<AVPacket>,
    /// Per-stream elementary packetizers mirroring FFmpeg's default
    /// `AVSTREAM_PARSE_FULL` parsers.
    splitters: Vec<Option<ElementarySplitter>>,
    /// Whether elementary packetization is applied (upstream
    /// `AVSTREAM_PARSE_FULL` is always set; tests can disable it to observe
    /// raw PES chunks like `-fflags +noparse`).
    parsing: bool,
    /// Sticky EOF from the byte scanner (AvioRead implementations may not
    /// report EOF, e.g. file-backed IO).
    io_eof: bool,
    eof: bool,
}

impl Default for MpegPsDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MpegPsDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            m: MpegDemuxContext::default(),
            queue: VecDeque::new(),
            splitters: Vec::new(),
            parsing: true,
            io_eof: false,
            eof: false,
        }
    }

    /// Enable/disable the elementary packetization stage (parser mirror).
    /// Disabled output matches `ffprobe -fflags +noparse+nofillin`.
    pub fn set_parsing(&mut self, enabled: bool) {
        self.parsing = enabled;
    }

    /// Expose the internal `MpegDemuxContext` for tests/tools.
    #[must_use]
    pub fn context(&self) -> &MpegDemuxContext {
        &self.m
    }

    // ----- low level AVIO helpers (avio_r8/rb16/... semantics) -----

    fn r8(io: &mut dyn AvioRead) -> u8 {
        let mut b = [0u8; 1];
        match io.avio_read(&mut b) {
            Ok(1) => b[0],
            _ => 0,
        }
    }

    fn rb16(io: &mut dyn AvioRead) -> u16 {
        (u16::from(Self::r8(io)) << 8) | u16::from(Self::r8(io))
    }

    fn rb32(io: &mut dyn AvioRead) -> u32 {
        (u32::from(Self::rb16(io)) << 16) | u32::from(Self::rb16(io))
    }

    fn skip(io: &mut dyn AvioRead, n: i64) -> i64 {
        match io.avio_seek(n, 1) {
            Ok(p) => p,
            Err(_) => -1,
        }
    }

    fn seek(io: &mut dyn AvioRead, pos: i64) -> i64 {
        match io.avio_seek(pos, 0) {
            Ok(p) => p,
            Err(_) => -1,
        }
    }

    // ----- probe -----

    /// Port of `mpegps_probe`.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let byte_at = |i: usize| -> u8 { data.get(i).copied().unwrap_or(0) };
        let mut code: u32 = u32::MAX;
        let mut sys = 0i32;
        let mut pspack = 0i32;
        let mut priv1 = 0i32;
        let mut vid = 0i32;
        let mut audio = 0i32;
        let mut invalid = 0i32;
        let mut score = 0i32;
        let mut endpes: i32 = 0;
        let mut i: i32 = 0;
        while (i as usize) < data.len() {
            code = (code << 8).wrapping_add(u32::from(byte_at(i as usize)));
            if (code & 0xffff_ff00) == 0x100 {
                let len =
                    i32::from(byte_at(i as usize + 1)) << 8 | i32::from(byte_at(i as usize + 2));
                let pes = endpes <= i && check_pes(&data[(i as usize).min(data.len())..], data);
                let pack = check_pack_header(&data[(i as usize).min(data.len())..]);

                if len > i32::MAX - i {
                    break;
                }
                if code == PACK_START_CODE as u32 {
                    if pack {
                        pspack += 1;
                    }
                } else if code == SYSTEM_HEADER_START_CODE as u32 {
                    sys += 1;
                } else if (code & 0xf0) == VIDEO_ID as u32 && pes {
                    endpes = i + len;
                    vid += 1;
                } else if (code & 0xe0) == AUDIO_ID as u32 && pes {
                    audio += 1;
                    i += len;
                } else if code == PRIVATE_STREAM_1 as u32 && pes {
                    priv1 += 1;
                    i += len;
                } else if code == 0x1fd && pes {
                    vid += 1;
                } else if (code & 0xf0) == VIDEO_ID as u32 && !pes {
                    invalid += 1;
                } else if (code & 0xe0) == AUDIO_ID as u32 && !pes {
                    invalid += 1;
                } else if code == PRIVATE_STREAM_1 as u32 && !pes {
                    invalid += 1;
                }
            }
            i += 1;
        }

        if vid + audio > invalid + 1 {
            score = AVPROBE_SCORE_EXTENSION / 2;
        }
        if sys > invalid && sys * 9 <= pspack * 10 {
            return if audio > 12 || vid > 3 || pspack > 2 {
                AVPROBE_SCORE_EXTENSION + 2
            } else {
                AVPROBE_SCORE_EXTENSION / 2 + i32::from(audio + vid + pspack > 1)
            };
        }
        if pspack > invalid && (priv1 + vid + audio) * 10 >= pspack * 9 {
            return if pspack > 2 {
                AVPROBE_SCORE_EXTENSION + 2
            } else {
                AVPROBE_SCORE_EXTENSION / 2
            };
        }
        if (vid != 0) != (audio != 0)
            && (audio > 4 || vid > 1)
            && sys == 0
            && pspack == 0
            && data.len() > 2048
            && vid + audio > invalid
        {
            return if audio > 12 || vid > 6 + 2 * invalid {
                AVPROBE_SCORE_EXTENSION + 1
            } else {
                AVPROBE_SCORE_EXTENSION / 2
            };
        }
        score
    }

    // ----- start code scanner -----

    /// Port of `find_next_start_code`.
    fn find_next_start_code(&mut self, io: &mut dyn AvioRead, size: &mut i32) -> i32 {
        let mut state = self.m.header_state as u32;
        let mut n = *size;
        let val: i32;
        loop {
            if n <= 0 {
                val = -1;
                break;
            }
            if io.avio_eof() {
                val = -1;
                break;
            }
            let mut b = [0u8; 1];
            let read = io.avio_read(&mut b).unwrap_or(0);
            if read == 0 {
                self.io_eof = true;
                val = -1;
                break;
            }
            let v = b[0];
            n -= 1;
            if state == 0x0000_0001 {
                state = ((state << 8) | u32::from(v)) & 0xff_ffff;
                val = state as i32;
                break;
            }
            state = ((state << 8) | u32::from(v)) & 0xff_ffff;
        }
        self.m.header_state = state as i32;
        *size = n;
        val
    }

    // ----- PSM -----

    /// Port of `mpegps_psm_parse`; returns bytes occupied by the PSM
    /// (`2 + psm_length`), matching upstream's unused return value.
    fn psm_parse(&mut self, io: &mut dyn AvioRead) -> i64 {
        let psm_length = i32::from(Self::rb16(io));
        let _ = Self::r8(io);
        let _ = Self::r8(io);
        let ps_info_length = i32::from(Self::rb16(io));

        let _ = Self::skip(io, i64::from(ps_info_length));
        let _ = Self::rb16(io);
        let mut es_map_length = psm_length.wrapping_sub(ps_info_length).wrapping_sub(10);

        while es_map_length >= 4 {
            let stream_type = Self::r8(io);
            let es_id = Self::r8(io);
            let es_info_length = i32::from(Self::rb16(io));
            self.m.psm_es_type[usize::from(es_id)] = stream_type;
            let _ = Self::skip(io, i64::from(es_info_length));
            es_map_length -= 4 + es_info_length;
        }
        let _ = Self::rb32(io);
        i64::from(2 + psm_length)
    }

    // ----- PES header -----

    fn get_pts(io: &mut dyn AvioRead, c: i32) -> i64 {
        let mut buf = [0u8; 5];
        buf[0] = if c < 0 { Self::r8(io) } else { c as u8 };
        let mut ret = 0usize;
        while ret < 4 {
            let n = match io.avio_read(&mut buf[1 + ret..]) {
                Ok(n) => n,
                Err(_) => 0,
            };
            if n == 0 {
                break;
            }
            ret += n;
        }
        if ret < 4 {
            return AV_NOPTS_VALUE;
        }
        parse_pes_pts(&buf)
    }

    /// Port of `mpegps_read_pes_header`. Returns the packet payload length
    /// together with start code, PTS/DTS and start-code position.
    fn read_pes_header(&mut self, io: &mut dyn AvioRead) -> Result<PesHeader, i32> {
        let mut last_sync;
        loop {
            // `redo:` label
            self.m.header_state = 0xff;
            let mut size = MAX_SYNC_SIZE;
            let startcode = self.find_next_start_code(io, &mut size);
            last_sync = io.avio_tell();
            if startcode < 0 {
                if self.io_eof || io.avio_eof() {
                    return Err(AVERROR_EOF);
                }
                // FIXME we should remember header_state (upstream returns
                // FFERROR_REDO; the caller simply retries from here).
                continue;
            }

            let mut redo = false;
            let mut error_redo = false;

            if startcode == PACK_START_CODE || startcode == SYSTEM_HEADER_START_CODE {
                redo = true;
            } else if startcode == PADDING_STREAM {
                let skip_len = Self::rb16(io);
                let _ = Self::skip(io, i64::from(skip_len));
                redo = true;
            } else if startcode == PRIVATE_STREAM_2 {
                if self.m.sofdec == 0 {
                    let len = i32::from(Self::rb16(io));
                    let mut ps2buf = vec![0u8; len.max(0) as usize];
                    let mut bytesread = 0usize;
                    while bytesread < ps2buf.len() {
                        match io.avio_read(&mut ps2buf[bytesread..]) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => bytesread += n,
                        }
                    }
                    if bytesread != ps2buf.len() {
                        let _ = Self::skip(io, (ps2buf.len() - bytesread) as i64);
                    } else {
                        let mut p: Option<usize> = None;
                        if len >= 6 {
                            p = ps2buf[..(len as usize - 5).min(ps2buf.len())]
                                .iter()
                                .position(|&b| b == b'S');
                        }
                        if let Some(p) = p {
                            self.m.sofdec = i32::from(
                                p + 5 < ps2buf.len() && &ps2buf[p + 1..p + 6] == b"ofdec",
                            );
                        }
                        self.m.sofdec -= i32::from(self.m.sofdec == 0);

                        if self.m.sofdec < 0 {
                            if len == 980 && ps2buf[0] == 0 {
                                // PCI structure?
                                let startpts = u32::from_be_bytes([
                                    ps2buf[0x0d],
                                    ps2buf[0x0e],
                                    ps2buf[0x0f],
                                    ps2buf[0x10],
                                ]);
                                let endpts = u32::from_be_bytes([
                                    ps2buf[0x11],
                                    ps2buf[0x12],
                                    ps2buf[0x13],
                                    ps2buf[0x14],
                                ]);
                                let hours = (ps2buf[0x19] >> 4) * 10 + (ps2buf[0x19] & 0x0f);
                                let mins = (ps2buf[0x1a] >> 4) * 10 + (ps2buf[0x1a] & 0x0f);
                                let secs = (ps2buf[0x1b] >> 4) * 10 + (ps2buf[0x1b] & 0x0f);
                                self.m.dvd = i32::from(
                                    hours <= 23
                                        && mins <= 59
                                        && secs <= 59
                                        && (ps2buf[0x19] & 0x0f) < 10
                                        && (ps2buf[0x1a] & 0x0f) < 10
                                        && (ps2buf[0x1b] & 0x0f) < 10
                                        && endpts >= startpts,
                                );
                            } else if len == 1018 && ps2buf[0] == 1 {
                                // DSI structure?
                                let hours = (ps2buf[0x1d] >> 4) * 10 + (ps2buf[0x1d] & 0x0f);
                                let mins = (ps2buf[0x1e] >> 4) * 10 + (ps2buf[0x1e] & 0x0f);
                                let secs = (ps2buf[0x1f] >> 4) * 10 + (ps2buf[0x1f] & 0x0f);
                                self.m.dvd = i32::from(
                                    hours <= 23
                                        && mins <= 59
                                        && secs <= 59
                                        && (ps2buf[0x1d] & 0x0f) < 10
                                        && (ps2buf[0x1e] & 0x0f) < 10
                                        && (ps2buf[0x1f] & 0x0f) < 10,
                                );
                            }
                        }
                    }
                    // If this isn't a DVD packet, just ignore it. If it is,
                    // move back to the start of the packet (plus length field).
                    if self.m.dvd == 0 || Self::skip(io, -((len + 2) as i64)) < 0 {
                        redo = true;
                    }
                } else if self.m.dvd == 0 {
                    let len = Self::rb16(io);
                    let _ = Self::skip(io, i64::from(len));
                    redo = true;
                }
            }

            if !redo && startcode == PROGRAM_STREAM_MAP {
                let _ = self.psm_parse(io);
                redo = true;
            }

            if !redo {
                let is_stream = (0x1c0..=0x1df).contains(&startcode)
                    || (0x1e0..=0x1ef).contains(&startcode)
                    || startcode == PRIVATE_STREAM_1
                    || startcode == PRIVATE_STREAM_2
                    || startcode == 0x1fd;
                if !is_stream {
                    redo = true;
                }
            }

            if redo {
                continue;
            }

            let pos = io.avio_tell() - 4;
            let mut len = i32::from(Self::rb16(io));
            // PES_packet_length 0: unbounded video packet. Upstream's strict
            // length accounting rejects it; parse the header with an
            // unlimited budget and measure the payload by scanning for the
            // next program-stream level start code (>= 0xb9).
            let unbounded = len == 0 && (0x1e0..=0x1ef).contains(&startcode);
            if unbounded {
                len = i32::MAX / 4;
            }
            let mut startcode = startcode;
            let mut pts = AV_NOPTS_VALUE;
            let mut dts = AV_NOPTS_VALUE;

            if startcode != PRIVATE_STREAM_2 {
                // stuffing
                let mut c: u8 = 0;
                loop {
                    if len < 1 {
                        error_redo = true;
                        break;
                    }
                    c = Self::r8(io);
                    len -= 1;
                    // XXX: for MPEG-1, should test only bit 7
                    if c != 0xff {
                        break;
                    }
                }
                if error_redo {
                    // fall through to the seek-back/restart below
                } else if (c & 0xc0) == 0x40 {
                    // buffer scale & size
                    let _ = Self::r8(io);
                    c = Self::r8(io);
                    len -= 2;
                    // Re-run the PTS branch with the new c: upstream does this
                    // by falling through the same if-chain.
                    if (c & 0xe0) == 0x20 {
                        dts = Self::get_pts(io, i32::from(c));
                        pts = dts;
                        len -= 4;
                        if c & 0x10 != 0 {
                            dts = Self::get_pts(io, -1);
                            len -= 5;
                        }
                    } else if (c & 0xc0) == 0x80 {
                        let (nlen, nsc, npts, ndts, bad) =
                            self.mpeg2_pes_header(io, len, startcode);
                        len = nlen;
                        startcode = nsc;
                        pts = npts;
                        dts = ndts;
                        error_redo = bad;
                    } else if c != 0xf {
                        redo = true;
                    }
                } else if (c & 0xe0) == 0x20 {
                    // MPEG-1 PTS/DTS
                    dts = Self::get_pts(io, i32::from(c));
                    pts = dts;
                    len -= 4;
                    if c & 0x10 != 0 {
                        dts = Self::get_pts(io, -1);
                        len -= 5;
                    }
                } else if (c & 0xc0) == 0x80 {
                    // MPEG-2 PES
                    let (nlen, nsc, npts, ndts, bad) = self.mpeg2_pes_header(io, len, startcode);
                    len = nlen;
                    startcode = nsc;
                    pts = npts;
                    dts = ndts;
                    error_redo = bad;
                } else if c != 0xf {
                    redo = true;
                }
            }

            if redo {
                continue;
            }

            if startcode == PRIVATE_STREAM_1 {
                startcode = i32::from(Self::r8(io));
                self.m.raw_ac3 = 0;
                if startcode == 0x0b {
                    if Self::r8(io) == 0x77 {
                        startcode = 0x80;
                        self.m.raw_ac3 = 1;
                        let _ = Self::skip(io, -2);
                    } else {
                        let _ = Self::skip(io, -1);
                    }
                } else {
                    len -= 1;
                }
            }

            if error_redo || len < 0 {
                let _ = Self::seek(io, last_sync);
                continue;
            }

            if unbounded {
                len = Self::measure_unbounded_payload(io)?;
            }

            return Ok(PesHeader {
                startcode,
                pts,
                dts,
                len,
                pos,
            });
        }
    }

    /// Payload length of an unbounded (length 0) video PES: scan forward for
    /// the next program-stream start code (0xb9..0xff) and restore position.
    fn measure_unbounded_payload(io: &mut dyn AvioRead) -> Result<i32, i32> {
        let payload_start = io.avio_tell();
        let limit = io.avio_size();
        let mut state = 0u32;
        let mut end: Option<i64> = None;
        loop {
            let mut b = [0u8; 1];
            match io.avio_read(&mut b) {
                Ok(1) => {}
                _ => break,
            }
            state = (state << 8) | u32::from(b[0]);
            if (state & 0xffff_ff00) == 0x100 && (state & 0xff) >= 0xb9 {
                end = Some(io.avio_tell() - 4);
                break;
            }
        }
        let end = match end {
            Some(e) => e,
            None => {
                if limit > payload_start {
                    limit
                } else {
                    payload_start + i64::from(i32::MAX / 4)
                }
            }
        };
        io.avio_seek(payload_start, 0)?;
        Ok((end - payload_start).clamp(0, i64::from(i32::MAX / 4)) as i32)
    }

    /// Shared MPEG-2 PES header body (flags, header length, PTS/DTS, PES
    /// extension). Returns `(len, startcode, pts, dts, error_redo)`.
    fn mpeg2_pes_header(
        &mut self,
        io: &mut dyn AvioRead,
        mut len: i32,
        mut startcode: i32,
    ) -> (i32, i32, i64, i64, bool) {
        let mut pts = AV_NOPTS_VALUE;
        let mut dts = AV_NOPTS_VALUE;
        let mut flags = Self::r8(io);
        let mut header_len = i32::from(Self::r8(io));
        len -= 2;
        if header_len > len {
            return (len, startcode, pts, dts, true);
        }
        len -= header_len;
        if flags & 0x80 != 0 {
            dts = Self::get_pts(io, -1);
            pts = dts;
            header_len -= 5;
            if flags & 0x40 != 0 {
                dts = Self::get_pts(io, -1);
                header_len -= 5;
            }
        }
        if flags & 0x3f != 0 && header_len == 0 {
            flags &= 0xc0;
        }
        if flags & 0x01 != 0 {
            // PES extension
            let pes_ext = Self::r8(io);
            header_len -= 1;
            // Skip PES private data, program packet sequence counter and
            // P-STD buffer.
            let mut skip = i32::from((pes_ext >> 4) & 0xb);
            skip += skip & 0x9;
            let mut pes_ext = pes_ext;
            let mut skip = skip;
            if pes_ext & 0x40 != 0 || skip > header_len {
                pes_ext = 0;
                skip = 0;
            }
            let _ = Self::skip(io, i64::from(skip));
            header_len -= skip;

            if pes_ext & 0x01 != 0 {
                // PES extension 2
                let ext2_len = Self::r8(io);
                header_len -= 1;
                if (ext2_len & 0x7f) > 0 {
                    let id_ext = Self::r8(io);
                    if id_ext & 0x80 == 0 {
                        startcode = ((startcode & 0xff) << 8) | i32::from(id_ext);
                    }
                    header_len -= 1;
                }
            }
        }
        if header_len < 0 {
            return (len, startcode, pts, dts, true);
        }
        let _ = Self::skip(io, i64::from(header_len));
        (len, startcode, pts, dts, false)
    }

    // ----- packet reading -----

    /// Port of `mpegps_read_packet`. One PES payload chunk per call.
    fn read_raw_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        loop {
            let h = match self.read_pes_header(io) {
                Ok(h) => h,
                Err(e) if e == FFERROR_REDO => continue,
                Err(e) => return Err(e),
            };
            let startcode = h.startcode;
            let mut len = h.len;
            let pts = h.pts;
            let dts = h.dts;
            let mut pcm_dvd = false;
            let mut pcm_dvda = false;
            let mut skip = false;

            if (0x80..=0xcf).contains(&startcode) {
                if len < 4 {
                    skip = true;
                } else if self.m.raw_ac3 == 0 {
                    if (0xa0..=0xaf).contains(&startcode) {
                        // Classify the LPCM/MLP substream here; its header is
                        // skipped at "found" below, once codec is known.
                        if len < 6 {
                            skip = true;
                        } else {
                            let mut header = [0u8; 6];
                            let mut got = 0usize;
                            while got < 6 {
                                match io.avio_read(&mut header[got..]) {
                                    Ok(0) | Err(_) => break,
                                    Ok(n) => got += n,
                                }
                            }
                            if got != 6 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            let _ = Self::skip(io, -6);
                            // DVD-Video LPCM has the dynamic range control byte
                            // here, DVD-Audio LPCM and MLP do not.
                            pcm_dvd = header[5] == 0x80;
                            pcm_dvda = startcode == 0xa0 && !pcm_dvd;
                        }
                    } else {
                        // audio: skip header
                        let _ = Self::skip(io, 3);
                        len -= 3;
                        if (0xb0..=0xbf).contains(&startcode) {
                            // MLP/TrueHD audio has a 4-byte header
                            let _ = Self::r8(io);
                            len -= 1;
                        }
                    }
                }
            }

            // now find stream
            let mut stream_index = ctx.streams.iter().position(|s| s.id == startcode);

            if stream_index.is_none() && !skip {
                let es_type = self.m.psm_es_type[usize::from((startcode & 0xff) as u8)];
                let mut codec_id = AV_CODEC_ID_NONE;
                let mut media_type = AVMEDIA_TYPE_UNKNOWN;
                let mut have_type = true;
                if es_type == STREAM_TYPE_VIDEO_MPEG1 || es_type == STREAM_TYPE_VIDEO_MPEG2 {
                    codec_id = AV_CODEC_ID_MPEG2VIDEO;
                    media_type = AVMEDIA_TYPE_VIDEO;
                } else if es_type == STREAM_TYPE_AUDIO_MPEG1 || es_type == STREAM_TYPE_AUDIO_MPEG2 {
                    codec_id = AV_CODEC_ID_MP3;
                    media_type = AVMEDIA_TYPE_AUDIO;
                } else if es_type == STREAM_TYPE_AUDIO_AAC {
                    codec_id = AV_CODEC_ID_AAC;
                    media_type = AVMEDIA_TYPE_AUDIO;
                } else if es_type == STREAM_TYPE_VIDEO_MPEG4 {
                    codec_id = AV_CODEC_ID_MPEG4;
                    media_type = AVMEDIA_TYPE_VIDEO;
                } else if es_type == STREAM_TYPE_VIDEO_H264 {
                    codec_id = AV_CODEC_ID_H264;
                    media_type = AVMEDIA_TYPE_VIDEO;
                } else if es_type == STREAM_TYPE_VIDEO_HEVC {
                    codec_id = AV_CODEC_ID_HEVC;
                    media_type = AVMEDIA_TYPE_VIDEO;
                } else if es_type == STREAM_TYPE_VIDEO_VVC {
                    codec_id = AV_CODEC_ID_VVC;
                    media_type = AVMEDIA_TYPE_VIDEO;
                } else if es_type == STREAM_TYPE_AUDIO_AC3 {
                    codec_id = AV_CODEC_ID_AC3;
                    media_type = AVMEDIA_TYPE_AUDIO;
                } else if es_type == 0x90 {
                    codec_id = AV_CODEC_ID_PCM_ALAW;
                    media_type = AVMEDIA_TYPE_AUDIO;
                } else if self.m.imkh_cctv != 0 && es_type == 0x91 {
                    codec_id = AV_CODEC_ID_PCM_MULAW;
                    media_type = AVMEDIA_TYPE_AUDIO;
                } else if (0x1e0..=0x1ef).contains(&startcode) {
                    let mut buf = [0u8; 8];
                    let mut got = 0usize;
                    while got < 8 {
                        match io.avio_read(&mut buf[got..]) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => got += n,
                        }
                    }
                    if got != 8 {
                        return Err(AVERROR_EOF);
                    }
                    let _ = Self::skip(io, -8);
                    if buf[..4] == [0, 0, 1, 0xb0] && (buf[6] != 0 || buf[7] != 1) {
                        codec_id = AV_CODEC_ID_CAVS;
                    }
                    // else request_probe = 1 (codec determined by payload probe)
                    media_type = AVMEDIA_TYPE_VIDEO;
                } else if startcode == PRIVATE_STREAM_2 {
                    media_type = AVMEDIA_TYPE_DATA;
                    codec_id = AV_CODEC_ID_DVD_NAV;
                } else if (0x1c0..=0x1df).contains(&startcode) {
                    media_type = AVMEDIA_TYPE_AUDIO;
                    if self.m.sofdec > 0 {
                        codec_id = AV_CODEC_ID_ADPCM_ADX;
                        // Auto-detect AC-3 (request_probe = 50)
                    } else if self.m.imkh_cctv != 0 && startcode == 0x1c0 && len > 80 {
                        codec_id = AV_CODEC_ID_PCM_ALAW;
                    } else {
                        codec_id = AV_CODEC_ID_MP2;
                    }
                } else if (0x80..=0x87).contains(&startcode) {
                    media_type = AVMEDIA_TYPE_AUDIO;
                    codec_id = AV_CODEC_ID_AC3;
                } else if (0x88..=0x8f).contains(&startcode) || (0x98..=0x9f).contains(&startcode) {
                    // 0x90 - 0x97 is reserved for SDDS in DVD specs
                    media_type = AVMEDIA_TYPE_AUDIO;
                    codec_id = AV_CODEC_ID_DTS;
                } else if (0xa0..=0xaf).contains(&startcode) {
                    media_type = AVMEDIA_TYPE_AUDIO;
                    if pcm_dvda {
                        codec_id = AV_CODEC_ID_PCM_DVDA;
                    } else if !pcm_dvd {
                        codec_id = AV_CODEC_ID_MLP;
                    } else {
                        codec_id = AV_CODEC_ID_PCM_DVD;
                    }
                } else if (0xb0..=0xbf).contains(&startcode) {
                    media_type = AVMEDIA_TYPE_AUDIO;
                    codec_id = AV_CODEC_ID_TRUEHD;
                } else if (0xc0..=0xcf).contains(&startcode) {
                    // Used for both AC-3 and E-AC-3 in EVOB files
                    media_type = AVMEDIA_TYPE_AUDIO;
                    codec_id = AV_CODEC_ID_AC3;
                } else if (0x20..=0x3f).contains(&startcode) {
                    media_type = AVMEDIA_TYPE_SUBTITLE;
                    codec_id = AV_CODEC_ID_DVD_SUBTITLE;
                } else if (0xfd55..=0xfd5f).contains(&startcode) {
                    media_type = AVMEDIA_TYPE_VIDEO;
                    codec_id = AV_CODEC_ID_VC1;
                } else if startcode == 0x69 || startcode == 0x49 {
                    media_type = AVMEDIA_TYPE_SUBTITLE;
                    codec_id = AV_CODEC_ID_IVTV_VBI;
                } else {
                    have_type = false;
                }

                if have_type {
                    let idx = ctx.streams.len();
                    let st = ctx.new_stream();
                    st.id = startcode;
                    st.time_base = rustmpeg_util::AVRational::new(1, 90000);
                    st.codecpar.codec_type = media_type;
                    st.codecpar.codec_id = codec_id;
                    if codec_id == AV_CODEC_ID_PCM_MULAW || codec_id == AV_CODEC_ID_PCM_ALAW {
                        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4); // mono
                        st.codecpar.sample_rate = 8000;
                    }
                    stream_index = Some(idx);
                } else {
                    skip = true;
                }
            }

            if skip {
                let _ = Self::skip(io, i64::from(len));
                continue;
            }

            let Some(si) = stream_index else {
                let _ = Self::skip(io, i64::from(len));
                continue;
            };

            if (0xa0..=0xaf).contains(&startcode) && self.m.raw_ac3 == 0 {
                let mut header_len = 0i32;
                // Skip the substream headers of codecs whose decoders do not
                // expect them. PCM_DVDA parses the header from the packet.
                let codec_id = ctx.streams[si].codecpar.codec_id;
                if codec_id == AV_CODEC_ID_MLP {
                    // 3-byte substream header + 6-byte MLP header
                    header_len = 9;
                } else if codec_id == AV_CODEC_ID_PCM_DVD {
                    header_len = 3;
                }
                if len <= header_len {
                    let _ = Self::skip(io, i64::from(len));
                    continue;
                }
                let _ = Self::skip(io, i64::from(header_len));
                len -= header_len;
            } else if (0xa0..=0xaf).contains(&startcode)
                && ctx.streams[si].codecpar.codec_id == AV_CODEC_ID_MLP
            {
                if len < 6 {
                    let _ = Self::skip(io, i64::from(len));
                    continue;
                }
                let _ = Self::skip(io, 6);
                len -= 6;
            }

            // av_get_packet
            let data = if len <= 0 {
                Vec::new()
            } else {
                let mut data = vec![0u8; len as usize];
                let mut total = 0usize;
                while total < data.len() {
                    match io.avio_read(&mut data[total..]) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => total += n,
                    }
                }
                data.truncate(total);
                if total == 0 {
                    return Err(AVERROR_EOF);
                }
                data
            };

            let mut pkt = AVPacket::new(&data);
            pkt.pts = pts;
            pkt.dts = dts;
            pkt.pos = h.pos;
            pkt.stream_index = si as i32;
            pkt.time_base = rustmpeg_util::AVRational::new(1, 90000);

            // First payload of a stream: probe elementary headers to fill
            // codecpar like FFmpeg's find_stream_info parsers would.
            if !data.is_empty() {
                elementary::probe_stream_params(&mut ctx.streams[si], &data);
            }
            return Ok(pkt);
        }
    }

    /// Feed a raw PES chunk through the per-stream elementary splitter.
    fn process_raw_packet(&mut self, ctx: &mut AVFormatContext, raw: AVPacket) {
        if !self.parsing {
            self.queue.push_back(raw);
            return;
        }
        let si = raw.stream_index as usize;
        if self.splitters.len() <= si {
            self.splitters.resize_with(si + 1, || None);
        }
        let codec_id = ctx
            .streams
            .get(si)
            .map(|s| s.codecpar.codec_id)
            .unwrap_or(0);
        let codec_type = ctx
            .streams
            .get(si)
            .map(|s| s.codecpar.codec_type)
            .unwrap_or(0);
        if self.splitters[si].is_none() {
            self.splitters[si] = ElementarySplitter::for_codec(codec_id, codec_type);
        }
        let Some(splitter) = self.splitters[si].as_mut() else {
            self.queue.push_back(raw);
            return;
        };
        match splitter.push(&raw) {
            SplitOutput::Passthrough => self.queue.push_back(raw),
            SplitOutput::Packets(pkts) => self.queue.extend(pkts),
        }
    }

    fn flush_splitters(&mut self) {
        for splitter in self.splitters.iter_mut().flatten() {
            for pkt in splitter.flush() {
                self.queue.push_back(pkt);
            }
        }
        self.splitters.clear();
    }
}

/// Result of `mpegps_read_pes_header`.
#[derive(Debug, Clone, Copy)]
pub struct PesHeader {
    pub startcode: i32,
    pub pts: i64,
    pub dts: i64,
    pub len: i32,
    pub pos: i64,
}

impl InputFormat for MpegPsDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mpeg"
    }

    fn long_name(&self) -> &'static str {
        "MPEG-PS (MPEG-2 Program Stream)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.format_name = "mpeg".to_string();
        ctx.format_long_name = "MPEG-PS (MPEG-2 Program Stream)".to_string();
        let last_pos = io.avio_tell();
        self.m = MpegDemuxContext::default();
        self.m.header_state = 0xff;
        self.queue.clear();
        self.splitters.clear();
        self.eof = false;

        // avio_get_str(pb, 6, buffer, 7): read up to 6 bytes, stop at NUL.
        let mut buffer = [0u8; 6];
        let mut n = 0usize;
        while n < 6 {
            let mut b = [0u8; 1];
            match io.avio_read(&mut b) {
                Ok(1) => {
                    if b[0] == 0 {
                        break;
                    }
                    buffer[n] = b[0];
                    n += 1;
                }
                _ => break,
            }
        }
        if n >= 4 && &buffer[..4] == b"IMKH" {
            self.m.imkh_cctv = 1;
        } else if n >= 6 && &buffer[..6] == b"Sofdec" {
            self.m.sofdec = 1;
        } else {
            let _ = io.avio_seek(last_pos, 0);
        }
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        loop {
            if let Some(pkt) = self.queue.pop_front() {
                return Ok(pkt);
            }
            if self.eof {
                if self.splitters.iter().any(Option::is_some) {
                    self.flush_splitters();
                    continue;
                }
                return Err(AVERROR_EOF);
            }
            match self.read_raw_packet(ctx, io) {
                Ok(raw) => self.process_raw_packet(ctx, raw),
                Err(e) if e == FFERROR_REDO => {}
                Err(e) if e == AVERROR_EOF => {
                    self.eof = true;
                }
                Err(e) => return Err(e),
            }
        }
    }
}

/// `check_pes` (mpeg.c probe helper).
fn check_pes(data: &[u8], _full: &[u8]) -> bool {
    let at = |i: usize| -> u8 { data.get(i).copied().unwrap_or(0) };
    let pes2 = (at(3) & 0xc0) == 0x80
        && (at(4) & 0xc0) != 0x40
        && ((at(4) & 0xc0) == 0x00 || (at(4) & 0xc0) >> 2 == (at(6) & 0xf0));

    let mut i = 3usize;
    while at(i) == 0xff {
        i += 1;
    }
    if (at(i) & 0xc0) == 0x40 {
        i += 2;
    }
    let pes1 = if (at(i) & 0xf0) == 0x20 {
        at(i) & at(i + 2) & at(i + 4) & 1 != 0
    } else if (at(i) & 0xf0) == 0x30 {
        at(i) & at(i + 2) & at(i + 4) & at(i + 5) & at(i + 7) & at(i + 9) & 1 != 0
    } else {
        at(i) == 0x0f
    };
    pes1 || pes2
}

/// `check_pack_header` (mpeg.c probe helper).
fn check_pack_header(buf: &[u8]) -> bool {
    let b1 = buf.get(1).copied().unwrap_or(0);
    (b1 & 0xc0) == 0x40 || (b1 & 0xf0) == 0x20
}

/// `ff_parse_pes_pts` (mpeg.h).
#[must_use]
pub fn parse_pes_pts(buf: &[u8]) -> i64 {
    let b0 = i64::from(buf[0]);
    let b1 = i64::from(buf[1]);
    let b2 = i64::from(buf[2]);
    let b3 = i64::from(buf[3]);
    let b4 = i64::from(buf[4]);
    ((b0 & 0x0e) << 29) | (b1 << 22) | ((b2 & 0xfe) << 14) | (b3 << 7) | ((b4 & 0xfe) >> 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AVERROR_EOF;

    fn pts_bytes(prefix: u8, pts: i64) -> [u8; 5] {
        let mut b = [0u8; 5];
        b[0] = prefix | ((((pts >> 30) & 7) as u8) << 1) | 1;
        b[1] = ((pts >> 22) & 0xff) as u8;
        b[2] = ((((pts >> 15) & 0x7f) as u8) << 1) | 1;
        b[3] = ((pts >> 7) & 0xff) as u8;
        b[4] = (((pts & 0x7f) as u8) << 1) | 1;
        b
    }

    fn pack_mpeg1() -> Vec<u8> {
        vec![
            0x00, 0x00, 0x01, 0xba, 0x21, 0x00, 0x01, 0x00, 0x01, 0xa1, 0x9c, 0x6d,
        ]
    }

    fn pack_mpeg2(stuffing: usize) -> Vec<u8> {
        let mut v = vec![
            0x00, 0x00, 0x01, 0xba, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x43, 0x38, 0xdb,
        ];
        v.push(0xf8 | (stuffing as u8 & 7));
        v.extend(std::iter::repeat_n(0xffu8, stuffing));
        v
    }

    fn padding(len: usize) -> Vec<u8> {
        let mut v = vec![0x00, 0x00, 0x01, 0xbe];
        v.extend_from_slice(&(len as u16).to_be_bytes());
        v.extend(std::iter::repeat_n(0u8, len));
        v
    }

    fn pes(
        stream_id: u8,
        mpeg2: bool,
        pts: Option<i64>,
        dts: Option<i64>,
        payload: &[u8],
    ) -> Vec<u8> {
        let mut body = Vec::new();
        if mpeg2 {
            let flags = if pts.is_some() {
                if dts.is_some() { 0xc0 } else { 0x80 }
            } else {
                0
            };
            let mut hdr = Vec::new();
            if let Some(p) = pts {
                hdr.extend_from_slice(&pts_bytes(0x20, p));
            }
            if let Some(d) = dts {
                hdr.extend_from_slice(&pts_bytes(0x10, d));
            }
            body.push(0x80);
            body.push(flags);
            body.push(hdr.len() as u8);
            body.extend_from_slice(&hdr);
        } else {
            match (pts, dts) {
                (Some(p), Some(d)) => {
                    body.extend_from_slice(&pts_bytes(0x30, p));
                    body.extend_from_slice(&pts_bytes(0x10, d));
                }
                (Some(p), None) => body.extend_from_slice(&pts_bytes(0x20, p)),
                _ => body.push(0x0f),
            }
        }
        body.extend_from_slice(payload);
        let mut out = vec![0x00, 0x00, 0x01, stream_id];
        out.extend_from_slice(&(body.len() as u16).to_be_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn read_all(data: &[u8]) -> (MpegPsDemuxer, AVFormatContext, Vec<AVPacket>) {
        let mut d = MpegPsDemuxer::new();
        d.set_parsing(false);
        let mut ctx = AVFormatContext::new("t.mpg");
        let mut io = MemoryIo::from_slice(data);
        d.read_header(&mut ctx, &mut io).unwrap();
        let mut out = Vec::new();
        loop {
            match d.read_packet(&mut ctx, &mut io) {
                Ok(p) => out.push(p),
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF);
                    break;
                }
            }
        }
        (d, ctx, out)
    }

    #[test]
    fn parse_pes_pts_bits() {
        let pts: i64 = 0x1_2345_6789;
        let b = pts_bytes(0x20, pts);
        assert_eq!(parse_pes_pts(&b), pts);
    }

    #[test]
    fn mpeg1_and_mpeg2_pack_headers_skipped() {
        let mp2: Vec<u8> = [0xffu8, 0xfd, 0x84, 0x00]
            .into_iter()
            .chain(std::iter::repeat_n(0u8, 380))
            .collect();
        let mut data = pack_mpeg1();
        data.extend_from_slice(&pes(0xc0, false, Some(9000), None, &mp2));
        data.extend_from_slice(&pack_mpeg2(3));
        data.extend_from_slice(&pes(0xc0, false, Some(9000 + 2160), None, &mp2));
        let (_d, ctx, pkts) = read_all(&data);
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_MP2);
        assert_eq!(ctx.streams[0].codecpar.sample_rate, 48000);
        assert_eq!(pkts.len(), 2);
        assert_eq!(pkts[0].pts, 9000);
        assert_eq!(pkts[0].size(), 384);
        assert_eq!(pkts[1].pts, 11160);
    }

    #[test]
    fn padding_stream_skipped() {
        let mp2: Vec<u8> = [0xffu8, 0xfd, 0x84, 0x00]
            .into_iter()
            .chain(std::iter::repeat_n(0u8, 380))
            .collect();
        let mut data = pack_mpeg1();
        data.extend_from_slice(&padding(700));
        data.extend_from_slice(&pes(0xc0, false, Some(1234), None, &mp2));
        let (_d, ctx, pkts) = read_all(&data);
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(pkts.len(), 1);
        assert_eq!(pkts[0].pts, 1234);
    }

    #[test]
    fn psm_maps_stream_type() {
        // PSM mapping es_id 0xE0 -> MPEG-2 video.
        let mut psm = vec![0x00, 0x00, 0x01, 0xbc];
        let mut body = Vec::new();
        body.push(0x80); // current_next + version
        body.push(0xff); // marker
        body.extend_from_slice(&0u16.to_be_bytes()); // ps_info_length
        body.extend_from_slice(&5u16.to_be_bytes()); // es_map_length
        body.push(STREAM_TYPE_VIDEO_MPEG2);
        body.push(0xe0);
        body.extend_from_slice(&0u16.to_be_bytes());
        body.extend_from_slice(&0u32.to_be_bytes()); // crc
        let psm_len = body.len() as u16;
        psm.extend_from_slice(&psm_len.to_be_bytes());
        psm.extend_from_slice(&body);

        let video = pes(
            0xe0,
            false,
            Some(3000),
            Some(2000),
            &[0x11, 0x22, 0x33, 0x44],
        );
        let mut data = pack_mpeg1();
        data.extend_from_slice(&psm);
        data.extend_from_slice(&video);
        let (_d, ctx, pkts) = read_all(&data);
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_MPEG2VIDEO);
        assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(pkts.len(), 1);
        assert_eq!(pkts[0].pts, 3000);
        assert_eq!(pkts[0].dts, 2000);
        assert_eq!(pkts[0].data(), &[0x11, 0x22, 0x33, 0x44]);
    }

    #[test]
    fn private_stream_1_ac3_substream() {
        // substream id 0x80 + 3-byte DVD header + AC-3 sync.
        let ac3_frame = [0x0bu8, 0x77, 0x00, 0x00, 0x10, 0x40, 0x11];
        let mut payload = vec![0x80u8, 0x04, 0x00, 0x01];
        payload.extend_from_slice(&ac3_frame);
        payload.extend(std::iter::repeat_n(0u8, 505));
        let mut data = pack_mpeg1();
        data.extend_from_slice(&pes(0xbd, false, Some(7000), None, &payload));
        let (_d, ctx, pkts) = read_all(&data);
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].id, 0x80);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_AC3);
        assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(pkts.len(), 1);
        assert_eq!(pkts[0].size(), 512);
        assert_eq!(&pkts[0].data()[..7], &ac3_frame[..]);
    }

    #[test]
    fn raw_ac3_in_private_stream_1() {
        // Direct AC-3 sync (0x0b77) is kept in the payload.
        let ac3_frame = [0x0bu8, 0x77, 0x00, 0x00, 0x10, 0x40, 0x11];
        let mut payload = ac3_frame.to_vec();
        payload.extend(std::iter::repeat_n(0u8, 505));
        let mut data = pack_mpeg1();
        data.extend_from_slice(&pes(0xbd, false, Some(4000), None, &payload));
        let (_d, ctx, pkts) = read_all(&data);
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].id, 0x80);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_AC3);
        assert_eq!(pkts[0].data()[..2], [0x0b, 0x77]);
    }

    #[test]
    fn dvd_nav_private_stream_2() {
        // 980-byte PCI packet: byte 0 = 0, plausible time codes, end >= start.
        let mut pci = vec![0u8; 980];
        pci[0x0d..0x11].copy_from_slice(&100u32.to_be_bytes());
        pci[0x11..0x15].copy_from_slice(&200u32.to_be_bytes());
        pci[0x19] = 0x01;
        pci[0x1a] = 0x02;
        pci[0x1b] = 0x03;
        let mut data = pack_mpeg1();
        data.extend_from_slice(&[0x00, 0x00, 0x01, 0xbf]);
        data.extend_from_slice(&980u16.to_be_bytes());
        data.extend_from_slice(&pci);
        data.extend_from_slice(&padding(64));
        let (d, ctx, pkts) = read_all(&data);
        assert_eq!(d.context().dvd, 1);
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].id, 0x1bf);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_DVD_NAV);
        assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_DATA);
        assert_eq!(pkts.len(), 1);
        assert_eq!(pkts[0].size(), 980);
        assert_eq!(pkts[0].data(), &pci[..]);
    }

    #[test]
    fn probe_accepts_synthetic_ps() {
        let m2v = [0x00u8, 0x00, 0x01, 0xb3, 0x04, 0x03, 0x02, 0x24];
        let mut data = pack_mpeg1();
        data.extend_from_slice(&pes(0xe0, false, Some(0), Some(0), &m2v));
        data.extend_from_slice(&pes(0xe0, false, Some(3000), Some(2000), &m2v));
        data.extend_from_slice(&pes(0xe0, false, Some(6000), Some(4000), &m2v));
        let score = MpegPsDemuxer::probe_bytes(&data);
        assert!(score >= 25, "score {score}");
        assert_eq!(MpegPsDemuxer::probe_bytes(&[0u8; 4096]), 0);
    }

    #[test]
    fn unbounded_video_pes_length_zero() {
        let seq = [0x00u8, 0x00, 0x01, 0xb3, 0x04, 0x00, 0x30, 0x24];
        let slice = [0x00u8, 0x00, 0x01, 0x01, 0xde, 0xad, 0xbe, 0xef];
        let mut payload = Vec::new();
        payload.extend_from_slice(&seq);
        payload.extend_from_slice(&slice);
        payload.extend_from_slice(&[0x00, 0x00, 0x01, 0x00, 0x11, 0x22]);

        // PES_packet_length = 0, MPEG-2 style header with PTS.
        let mut body = vec![0x80u8, 0x80, 0x05];
        body.extend_from_slice(&pts_bytes(0x20, 12345));
        body.extend_from_slice(&payload);
        let mut data = pack_mpeg1();
        data.extend_from_slice(&[0x00, 0x00, 0x01, 0xe0, 0x00, 0x00]);
        data.extend_from_slice(&body);
        data.extend_from_slice(&pack_mpeg1());
        data.extend_from_slice(&pes(
            0xc0,
            false,
            Some(9999),
            None,
            &[0xff, 0xfd, 0x84, 0x00],
        ));

        let (_d, ctx, pkts) = read_all(&data);
        assert_eq!(ctx.streams.len(), 2);
        assert_eq!(pkts.len(), 2);
        assert_eq!(pkts[0].pts, 12345);
        assert_eq!(pkts[0].size(), payload.len());
        assert_eq!(pkts[0].data(), &payload[..]);
        assert_eq!(pkts[1].pts, 9999);
    }

    #[test]
    fn header_sniffs_imkh_and_sofdec() {
        let mut d = MpegPsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.mpg");
        let mut io = MemoryIo::from_slice(b"IMKH__rest");
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.context().imkh_cctv, 1);

        let mut d = MpegPsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.mpg");
        let mut io = MemoryIo::from_slice(b"Sofdec__rest");
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.context().sofdec, 1);

        // Non-magic prefix: header read rewinds to the start.
        let mut d = MpegPsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.mpg");
        let mut io = MemoryIo::from_slice(b"XXXXXXrest");
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.context().imkh_cctv, 0);
        assert_eq!(d.context().sofdec, 0);
        assert_eq!(rustmpeg_format_core::avio::AvioRead::avio_tell(&mut io), 0);
    }

    #[test]
    fn private_stream_1_lpcm_classification() {
        // DVD-Video LPCM: 6-byte probe header with header[5] == 0x80.
        let mut payload = vec![0xa0u8, 0x00, 0x00, 0x00, 0x11, 0x00, 0x80];
        payload.extend(std::iter::repeat_n(0u8, 100));
        let mut data = pack_mpeg1();
        data.extend_from_slice(&pes(0xbd, false, Some(100), None, &payload));
        let (_d, ctx, pkts) = read_all(&data);
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].id, 0xa0);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_DVD);
        assert_eq!(pkts.len(), 1);
        // 3-byte substream header skipped: 1+6+100 bytes minus substream id
        // and the 3-byte header.
        assert_eq!(pkts[0].size(), 103);

        // MLP when header[5] != 0x80: 9-byte header skipped.
        let mut payload = vec![0xa1u8, 0x00, 0x00, 0x00, 0x11, 0x00, 0x00];
        payload.extend(std::iter::repeat_n(0u8, 100));
        let mut data = pack_mpeg1();
        data.extend_from_slice(&pes(0xbd, false, Some(100), None, &payload));
        let (_d, ctx, pkts) = read_all(&data);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_MLP);
        assert_eq!(pkts[0].size(), 97);
    }

    #[test]
    fn demuxer_is_send_for_registry() {
        fn assert_send<T: Send>() {}
        assert_send::<MpegPsDemuxer>();
    }

    #[test]
    fn empty_stream_eof() {
        let mut d = MpegPsDemuxer::new();
        let mut ctx = AVFormatContext::new("empty.mpg");
        let mut io = MemoryIo::from_slice(&[]);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }
}
