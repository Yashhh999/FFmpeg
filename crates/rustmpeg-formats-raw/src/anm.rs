//! Deluxe Paint Animation (ANM) demuxer - port of `libavformat/anm.c`
//! (`ff_anm_demuxer`, `FFmpeg` release/9.1).
//!
//! The file is `"LPF "` followed by a page/record table and per-page record
//! payloads:
//!
//! ```text
//! [0..4)    "LPF "
//! [4..6)    u16le MAX_PAGES (must be 256)
//! [6..8)    u16le nb_pages
//! [8..12)   u32le nb_records
//! [12..14)  u16le max records per page (skipped)
//! [14..16)  u16le page table offset
//! [16..20)  "ANIM"
//! [20..22)  u16le width
//! [22..24)  u16le height
//! [24..64)  header flags (checked by the demuxer)
//! [64..68)  u32le nb_frames
//! [68..70)  u16le frame rate  -> avpriv_set_pts_info(1, fps)
//! [70..128) skipped
//! [128..)   1152 bytes of palette extradata
//! page_table_offset: 256 * { u16le base_record, u16le nb_records, u16le size }
//! page_table_offset + 256*6 + (page<<16):
//!           8-byte page header, u16le record sizes[nb_records], records
//! ```
//!
//! `read_packet` walks the record table, seeking back and forth between the
//! size table and the payload area. The first record of page 0 is flagged
//! KEY. No `FFmpeg` muxer writes ANM, so fixtures are crafted from these
//! header rules and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    av_reduce, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational,
    pkt_flag,
};

/// `MAX_PAGES`.
pub const MAX_PAGES: usize = 256;

/// `LPF_TAG` / `ANIM_TAG`.
const LPF_TAG: u32 = u32::from_le_bytes(*b"LPF ");
const ANIM_TAG: u32 = u32::from_le_bytes(*b"ANIM");

/// `Page`.
#[derive(Debug, Default, Clone, Copy)]
struct Page {
    /// `int base_record` (assigned from u16).
    base_record: i32,
    /// `unsigned int nb_records`.
    nb_records: u32,
    /// `int size`.
    #[allow(dead_code)] // part of the upstream Page struct; not used by anm.c
    size: i32,
}

/// `probe`: verify the tags and that width/height are non-zero.
///
/// The C probe buffer is zero padded, so short inputs read 0 past the end.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let rl16 = |off: usize| {
        let b = |i: usize| u32::from(data.get(i).copied().unwrap_or(0));
        b(off) | (b(off + 1) << 8)
    };
    let rl32 = |off: usize| {
        let b = |i: usize| u32::from(data.get(i).copied().unwrap_or(0));
        b(off) | (b(off + 1) << 8) | (b(off + 2) << 16) | (b(off + 3) << 24)
    };
    if rl32(0) == LPF_TAG && rl32(16) == ANIM_TAG && rl16(20) != 0 && rl16(22) != 0 {
        100 // AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
}

/// `avio_skip`: seek when possible, otherwise read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

/// `avpriv_set_pts_info(st, 64, 1, fps)` with `av_reduce` bounded by INT_MAX;
/// an invalid result (fps == 0) leaves the 1/90000 default time base.
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, fps: u32) {
    let (tb_num, tb_den, _exact) = av_reduce(1, i64::from(fps), i64::from(i32::MAX));
    if tb_num <= 0 || tb_den <= 0 {
        return;
    }
    st.time_base = AVRational::new(tb_num, tb_den);
}

/// Deluxe Paint Animation demuxer (`ff_anm_demuxer`).
#[derive(Debug)]
pub struct AnmDemuxer {
    /// `AnmDemuxContext.nb_records` (`unsigned int`).
    nb_records: u32,
    /// `AnmDemuxContext.page_table_offset`.
    page_table_offset: i32,
    /// `AnmDemuxContext.pt[MAX_PAGES]`.
    pt: [Page; MAX_PAGES],
    /// `AnmDemuxContext.page`: current page or a negative AVERROR code.
    page: i32,
    /// `AnmDemuxContext.record`: current record within the page (-1 = none).
    record: i32,
}

impl Default for AnmDemuxer {
    fn default() -> Self {
        Self {
            nb_records: 0,
            page_table_offset: 0,
            pt: [Page::default(); MAX_PAGES],
            page: 0,
            record: -1,
        }
    }
}

impl AnmDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `find_record`: page containing `record`, or a negative AVERROR code.
    ///
    /// C compares the signed `record` against the unsigned `nb_records` and
    /// the unsigned `base_record + nb_records`, so both comparisons are done
    /// with C's usual conversions.
    fn find_record(&self, record: i32) -> i32 {
        if record as u32 >= self.nb_records {
            return AVERROR_EOF;
        }
        for (i, p) in self.pt.iter().enumerate() {
            if p.nb_records > 0
                && record >= p.base_record
                && (record as u32) < (p.base_record as u32).wrapping_add(p.nb_records)
            {
                return i as i32;
            }
        }
        AVERROR_INVALIDDATA
    }
}

impl InputFormat for AnmDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "anm"
    }

    fn long_name(&self) -> &'static str {
        "Deluxe Paint Animation"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.time_base = AVRational::new(1, 90000);

        avio_skip(io, 4); // magic number
        if avio_rl16(io) != MAX_PAGES as u32 {
            return Err(AVERROR_PATCHWELCOME);
        }
        // anm->nb_pages (unused) = avio_rl16(io)
        let _nb_pages = avio_rl16(io);
        self.nb_records = avio_rl32(io);
        avio_skip(io, 2); // max records per page
        self.page_table_offset = avio_rl16(io) as i32;
        if avio_rl32(io) != ANIM_TAG {
            return Err(AVERROR_INVALIDDATA);
        }

        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_ANM;
        st.codecpar.codec_tag = 0; // no fourcc
        st.codecpar.width = avio_rl16(io) as i32;
        st.codecpar.height = avio_rl16(io) as i32;

        let mut invalid = avio_r8(io) != 0;
        avio_skip(io, 1); // frame rate multiplier info
        // ignore last delta record (used for looping)
        // FFMAX(nb_records - 1, 0) on an unsigned int: 0 wraps to UINT_MAX.
        if avio_r8(io) != 0 {
            #[allow(clippy::unnecessary_min_or_max)] // literal FFMAX on unsigned
            let wrapped = self.nb_records.wrapping_sub(1).max(0);
            self.nb_records = wrapped;
        }

        avio_skip(io, 1); // last_delta_valid
        invalid |= avio_r8(io) != 0;
        invalid |= avio_r8(io) != 1;
        avio_skip(io, 1); // other recs per frame
        invalid |= avio_r8(io) != 1;
        if invalid {
            return Err(AVERROR_PATCHWELCOME);
        }

        avio_skip(io, 32); // record_types
        st.nb_frames = i64::from(avio_rl32(io));
        let fps = avio_rl16(io);
        set_pts_info(st, fps);
        avio_skip(io, 58);

        // color cycling and palette data: ff_get_extradata(16*8 + 4*256)
        let mut extradata = vec![0u8; 16 * 8 + 4 * 256];
        let mut filled = 0usize;
        while filled < extradata.len() {
            match io.avio_read(&mut extradata[filled..]) {
                Ok(0) | Err(AVERROR_EOF) => return Err(AVERROR_INVALIDDATA),
                Ok(n) => filled += n,
                Err(e) => return Err(e),
            }
        }
        st.codecpar.extradata = extradata;

        // read page table
        io.avio_seek(i64::from(self.page_table_offset), 0)?;
        for i in 0..MAX_PAGES {
            self.pt[i] = Page {
                base_record: avio_rl16(io) as i32,
                nb_records: avio_rl16(io),
                size: avio_rl16(io) as i32,
            };
        }

        // find page of first frame
        self.page = self.find_record(0);
        if self.page < 0 {
            return Err(self.page);
        }
        self.record = -1;

        ctx.format_name = "anm".to_string();
        ctx.format_long_name = "Deluxe Paint Animation".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        if self.page < 0 {
            return Err(self.page);
        }
        loop {
            let p = self.pt[self.page as usize];

            // parse page header
            if self.record < 0 {
                io.avio_seek(
                    i64::from(self.page_table_offset)
                        + MAX_PAGES as i64 * 6
                        + (i64::from(self.page) << 16),
                    0,
                )?;
                avio_skip(io, 8 + 2 * i64::from(p.nb_records));
                self.record = 0;
            }

            // if we have fetched all records in this page, find the next page
            if self.record as u32 >= p.nb_records {
                self.page = self.find_record(p.base_record.wrapping_add(p.nb_records as i32));
                if self.page < 0 {
                    return Err(self.page);
                }
                self.record = -1;
                continue;
            }

            // fetch record size
            let tmp = io.avio_tell();
            io.avio_seek(
                i64::from(self.page_table_offset)
                    + MAX_PAGES as i64 * 6
                    + (i64::from(self.page) << 16)
                    + 8
                    + i64::from(self.record) * 2,
                0,
            )?;
            let record_size = avio_rl16(io) as i32;
            io.avio_seek(tmp, 0)?;

            // fetch record
            let mut pkt = crate::pcm::av_get_packet(io, record_size)?;
            if p.base_record.wrapping_add(self.record) == 0 {
                pkt.flags |= pkt_flag::KEY;
            }
            self.record += 1;
            return Ok(pkt);
        }
    }
}
