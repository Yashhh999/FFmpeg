//! Ogg container demuxer core (`libavformat/oggdec.c`).
//!
//! Faithful port of the release/9.1 state machine: page reader with CRC
//! validation, per-serial stream table, segment-table packet assembly,
//! codec header/data dispatch, granule based PTS calculation and the
//! seek/save/restore duration probe.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{flags, InputFormat, AVFormatContext};
use rustmpeg_util::crc::{av_crc_with, AvCrcId};
use rustmpeg_util::{
    av_add_stable, av_mul_q, pkt_flag, AVPacket, AVRational, AVERROR_BUG, AVERROR_EOF,
    AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AV_NOPTS_VALUE,
};

use crate::codecs::{self, CodecKind, CodecPrivate};

/// `MAX_PAGE_SIZE` (oggdec.c): largest Ogg page including header+segments.
pub const MAX_PAGE_SIZE: usize = 65307;

/// `OGG_FLAG_*` page header flags.
pub const OGG_FLAG_CONT: i32 = 1;
pub const OGG_FLAG_BOS: i32 = 2;
pub const OGG_FLAG_EOS: i32 = 4;

/// `OGG_NOGRANULE_VALUE` (`-1ull`).
pub const OGG_NOGRANULE_VALUE: u64 = u64::MAX;

/// `AV_INPUT_BUFFER_PADDING_SIZE`.
const PADDING: usize = 64;

/// `AV_PKT_DATA_NEW_EXTRADATA`.
pub const AV_PKT_DATA_NEW_EXTRADATA: i32 = 1;
/// `AV_PKT_DATA_SKIP_SAMPLES`.
pub const AV_PKT_DATA_SKIP_SAMPLES: i32 = 11;
/// `AV_PKT_DATA_STRINGS_METADATA`.
pub const AV_PKT_DATA_STRINGS_METADATA: i32 = 13;

/// Per-serial Ogg stream state (`struct ogg_stream`).
#[derive(Debug, Clone)]
pub struct OggStream {
    pub buf: Vec<u8>,
    pub bufpos: usize,
    pub pstart: usize,
    pub psize: usize,
    pub pflags: i32,
    pub pduration: i32,
    pub serial: u32,
    pub granule: u64,
    pub start_granule: u64,
    pub lastpts: i64,
    pub lastdts: i64,
    /// File offset of the first page needed to reconstruct the packet.
    pub sync_pos: i64,
    /// File offset of the current page.
    pub page_pos: i64,
    pub flags: i32,
    pub codec: Option<CodecKind>,
    pub header: i32,
    pub nsegs: i32,
    pub segp: i32,
    pub segments: [u8; 255],
    pub incomplete: i32,
    pub page_start: i32,
    pub page_end: i32,
    pub keyframe_seek: i32,
    pub got_start: i32,
    pub got_data: i32,
    pub nb_header: i32,
    pub start_trimming: i32,
    pub end_trimming: i32,
    pub replace: i32,
    pub new_metadata: Option<Vec<u8>>,
    pub new_metadata_size: usize,
    pub new_extradata: Option<Vec<u8>>,
    pub new_extradata_size: usize,
    pub private: Option<CodecPrivate>,
    /// Generic timestamp layer state (`FFStream.cur_dts`/`first_dts`),
    /// used to interpolate PTS for packets the container leaves untimed.
    pub cur_dts: i64,
    pub first_dts: i64,
}

/// `RELATIVE_TS_BASE` (libavformat/avformat_internal.h).
pub const RELATIVE_TS_BASE: i64 = i64::MAX - (1i64 << 48);

/// `is_relative`.
#[must_use]
pub fn is_relative(ts: i64) -> bool {
    ts > RELATIVE_TS_BASE - (1i64 << 48)
}

impl Default for OggStream {
    fn default() -> Self {
        Self {
            buf: Vec::new(),
            bufpos: 0,
            pstart: 0,
            psize: 0,
            pflags: 0,
            pduration: 0,
            serial: 0,
            granule: 0,
            start_granule: 0,
            lastpts: 0,
            lastdts: 0,
            sync_pos: 0,
            page_pos: 0,
            flags: 0,
            codec: None,
            header: 0,
            nsegs: 0,
            segp: 0,
            segments: [0; 255],
            incomplete: 0,
            page_start: 0,
            page_end: 0,
            keyframe_seek: 0,
            got_start: 0,
            got_data: 0,
            nb_header: 0,
            start_trimming: 0,
            end_trimming: 0,
            replace: 0,
            new_metadata: None,
            new_metadata_size: 0,
            new_extradata: None,
            new_extradata_size: 0,
            private: None,
            cur_dts: RELATIVE_TS_BASE,
            first_dts: AV_NOPTS_VALUE,
        }
    }
}

impl OggStream {
    /// `ogg_new_stream`: `memset(os, 0, ...)` then the explicit fields.
    #[must_use]
    pub fn new(serial: u32) -> Self {
        Self {
            start_granule: OGG_NOGRANULE_VALUE,
            header: -1,
            serial,
            ..Default::default()
        }
    }
}

/// Saved demuxer state (`struct ogg_state`) for the duration probe.
#[derive(Debug)]
struct OggState {
    pos: i64,
    curidx: i32,
    next: Option<Box<OggState>>,
    streams: Vec<OggStream>,
}

/// Ogg demuxer state (`struct ogg`).
#[derive(Debug)]
pub struct OggDemuxer {
    pub streams: Vec<OggStream>,
    headers: i32,
    curidx: i32,
    page_pos: i64,
    data_offset: i64,
    state: Option<Box<OggState>>,
}

impl Default for OggDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl OggDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            streams: Vec::new(),
            headers: 0,
            curidx: -1,
            page_pos: -1,
            data_offset: 0,
            state: None,
        }
    }

    /// `data_offset` (start of the first non-header page), as computed by
    /// `ogg_packet`/`ogg_get_length`.
    #[must_use]
    pub fn data_offset(&self) -> i64 {
        self.data_offset
    }

    /// `ogg_probe` on a leading probe buffer.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        // !memcmp("OggS", p->buf, 5) -- the C string literal is 5 bytes
        // including its NUL, so byte 4 (the version) must be 0 -- and
        // p->buf[5] (header flags) <= 0x7.
        if data.len() >= 6 && &data[0..4] == b"OggS" && data[4] == 0 && data[5] <= 0x7 {
            100 // AVPROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn find_stream_by_serial(&self, serial: u32) -> i32 {
        self.streams
            .iter()
            .position(|s| s.serial == serial)
            .map_or(-1, |i| i as i32)
    }

    fn data_packets_seen(&self) -> bool {
        self.streams.iter().any(|s| s.got_data != 0)
    }

    fn ensure_buf(os: &mut OggStream, size: usize) {
        let need = os.bufpos + size + PADDING;
        if os.buf.len() < need {
            os.buf.resize(need, 0);
        }
    }

    /// `ogg_new_stream`.
    fn new_stream(&mut self, ctx: &mut AVFormatContext, serial: u32) -> Result<i32, i32> {
        if self.state.is_some() {
            return Err(AVERROR_BUG);
        }
        let idx = self.streams.len() as i32;
        self.streams.push(OggStream::new(serial));
        let st = ctx.new_stream();
        st.id = idx;
        st.time_base = AVRational::new(1, 1_000_000);
        Ok(idx)
    }

    /// `ogg_replace_stream` (webradio-style serial change on the sole stream).
    fn replace_stream(
        &mut self,
        serial: u32,
        data: &[u8],
        probing: bool,
    ) -> Result<i32, i32> {
        if self.streams.len() != 1 {
            return Err(AVERROR_PATCHWELCOME);
        }
        let codec = codecs::find_codec(data);
        if codec.is_none() && !probing {
            return Err(AVERROR_INVALIDDATA);
        }
        let os = &mut self.streams[0];
        if os.codec != codec {
            return Err(-22);
        }
        os.serial = serial;
        os.lastpts = 0;
        os.lastdts = 0;
        os.flags = 0;
        os.start_trimming = 0;
        os.end_trimming = 0;
        os.replace = 1;
        Ok(0)
    }

    /// `ogg_save`.
    fn save(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        let pos = io.avio_tell();
        let streams = self.streams.clone();
        self.state = Some(Box::new(OggState {
            pos,
            curidx: self.curidx,
            next: self.state.take(),
            streams,
        }));
        for os in &mut self.streams {
            os.new_metadata = None;
            os.new_metadata_size = 0;
            os.new_extradata = None;
            os.new_extradata_size = 0;
        }
        Ok(())
    }

    /// `ogg_restore`.
    fn restore(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        let Some(ost) = self.state.take() else {
            return Ok(());
        };
        self.state = ost.next;
        self.streams = ost.streams;
        io.avio_seek(ost.pos, 0)?;
        self.page_pos = -1;
        self.curidx = ost.curidx;
        Ok(())
    }

    /// `ogg_reset`.
    fn reset(&mut self, io: &mut dyn AvioRead) {
        let start_pos = io.avio_tell();
        let data_offset = self.data_offset;
        for os in &mut self.streams {
            os.bufpos = 0;
            os.pstart = 0;
            os.psize = 0;
            os.granule = OGG_NOGRANULE_VALUE;
            os.lastpts = AV_NOPTS_VALUE;
            os.lastdts = AV_NOPTS_VALUE;
            os.sync_pos = -1;
            os.page_pos = 0;
            os.nsegs = 0;
            os.segp = 0;
            os.incomplete = 0;
            os.got_data = 0;
            if start_pos <= data_offset {
                os.lastpts = 0;
            }
            os.start_trimming = 0;
            os.end_trimming = 0;
            os.new_metadata = None;
            os.new_metadata_size = 0;
            os.new_extradata = None;
            os.new_extradata_size = 0;
        }
        self.page_pos = -1;
        self.curidx = -1;
    }

    fn read_u8(io: &mut dyn AvioRead) -> Result<u8, i32> {
        let mut b = [0u8; 1];
        let n = io.avio_read(&mut b)?;
        if n == 0 {
            Err(AVERROR_EOF)
        } else {
            Ok(b[0])
        }
    }

    fn read_exact(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
        let mut got = 0usize;
        while got < buf.len() {
            let n = io.avio_read(&mut buf[got..])?;
            if n == 0 {
                return Err(AVERROR_EOF);
            }
            got += n;
        }
        Ok(())
    }

    /// `ogg_read_page`.
    fn read_page(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        sid: &mut i32,
        probing: bool,
    ) -> Result<(), i32> {
        let mut sync = [0u8; 4];
        Self::read_exact(io, &mut sync)?;

        let mut sp = 4usize;
        let mut i = 0i64;
        loop {
            if sync[sp & 3] == b'O'
                && sync[(sp + 1) & 3] == b'g'
                && sync[(sp + 2) & 3] == b'g'
                && sync[(sp + 3) & 3] == b'S'
            {
                break;
            }
            if i == 0 && self.page_pos > 0 {
                let _ = io.avio_seek(self.page_pos + 4, 0);
                self.page_pos = -1;
                sync = [0u8; 4];
            }
            let c = Self::read_u8(io)?;
            sync[sp & 3] = c;
            sp += 1;
            i += 1;
            if i >= MAX_PAGE_SIZE as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        let start_pos = io.avio_tell();

        let mut h = [0u8; 18];
        Self::read_exact(io, &mut h)?;
        let version = h[0];
        let flags = i32::from(h[1]);
        let gp = u64::from_le_bytes(h[2..10].try_into().unwrap());
        let serial = u32::from_le_bytes(h[10..14].try_into().unwrap());

        let mut crc_bytes = [0u8; 4];
        Self::read_exact(io, &mut crc_bytes)?;
        let crc = u32::from_be_bytes(crc_bytes);

        let nsegs = Self::read_u8(io)?;
        let page_pos = io.avio_tell() - 27;

        let mut segments = [0u8; 255];
        Self::read_exact(io, &mut segments[..nsegs as usize])?;

        let mut size = 0usize;
        for &s in &segments[..nsegs as usize] {
            size += s as usize;
        }

        let mut data = vec![0u8; size];
        Self::read_exact(io, &mut data)?;

        // ffio_init_checksum(bc, ff_crc04C11DB7_update, 0x4fa9b05f)
        let mut crc_tmp = 0x4fa9_b05fu32;
        crc_tmp = av_crc_with(AvCrcId::Crc32Ieee, crc_tmp, &h);
        crc_tmp = av_crc_with(AvCrcId::Crc32Ieee, crc_tmp, &[0, 0, 0, 0]);
        crc_tmp = av_crc_with(AvCrcId::Crc32Ieee, crc_tmp, &[nsegs]);
        crc_tmp = av_crc_with(AvCrcId::Crc32Ieee, crc_tmp, &segments[..nsegs as usize]);
        crc_tmp = av_crc_with(AvCrcId::Crc32Ieee, crc_tmp, &data);

        if crc != crc_tmp {
            io.avio_seek(start_pos, 0)?;
            *sid = -1;
            return Ok(());
        }

        if version != 0 {
            io.avio_seek(start_pos, 0)?;
            *sid = -1;
            return Ok(());
        }

        let mut idx = self.find_stream_by_serial(serial);
        if idx < 0 {
            if self.data_packets_seen() {
                idx = self.replace_stream(serial, &data, probing)?;
            } else {
                idx = self.new_stream(ctx, serial)?;
            }
        }

        let idx = idx as usize;
        {
            let os = &mut self.streams[idx];
            Self::ensure_buf(os, size);
            let end = os.bufpos + size;
            os.buf[end - size..end].copy_from_slice(&data);
            for b in &mut os.buf[end..end + PADDING] {
                *b = 0;
            }
            os.page_pos = page_pos;
            os.nsegs = nsegs as i32;
            os.segp = 0;
            os.got_data = i32::from(flags & OGG_FLAG_BOS == 0);
            os.bufpos += size;
            os.granule = gp;
            os.flags = flags;
            os.segments[..nsegs as usize].copy_from_slice(&segments[..nsegs as usize]);
        }

        let os = &mut self.streams[idx];
        if flags & OGG_FLAG_CONT != 0 || os.incomplete != 0 {
            if os.psize == 0 {
                // Started playback in the middle of a continuation packet:
                // discard it since its start was missed.
                while os.segp < os.nsegs {
                    let seg = os.segments[os.segp as usize];
                    os.segp += 1;
                    os.pstart += seg as usize;
                    if seg < 255 {
                        break;
                    }
                }
                os.sync_pos = os.page_pos;
            }
        } else {
            os.psize = 0;
            os.sync_pos = os.page_pos;
        }

        *sid = idx as i32;
        Ok(())
    }

    /// `ogg_packet`: assemble the next complete packet.
    #[allow(clippy::too_many_arguments)]
    fn packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        sid: &mut i32,
        dstart: &mut i32,
        dsize: &mut i32,
        fpos: &mut i64,
    ) -> Result<(), i32> {
        *sid = -1;
        let mut segp;
        let mut psize;
        loop {
            let mut idx = self.curidx;
            while idx < 0 {
                self.read_page(ctx, io, &mut idx, false)?;
            }
            let idx = idx as usize;

            if self.streams[idx].codec.is_none() {
                if self.streams[idx].header < 0 {
                    let codec = codecs::find_codec(&self.streams[idx].buf[..self.streams[idx].bufpos]);
                    self.streams[idx].codec = codec;
                    if codec.is_none() {
                        self.streams[idx].header = 0;
                        // Deviation from oggdec.c: upstream keeps curidx on
                        // the unknown stream and spins forever when no other
                        // stream can make progress. Move on instead; EOF (or
                        // another stream's headers) ends the scan.
                        self.curidx = -1;
                        return Ok(());
                    }
                } else {
                    self.curidx = -1;
                    return Ok(());
                }
            }

            segp = self.streams[idx].segp;
            psize = self.streams[idx].psize;
            let mut complete = false;
            {
                let os = &mut self.streams[idx];
                while os.segp < os.nsegs {
                    let ss = os.segments[os.segp as usize];
                    os.segp += 1;
                    os.psize += ss as usize;
                    if ss < 255 {
                        complete = true;
                        break;
                    }
                }
            }
            if !complete && self.streams[idx].segp == self.streams[idx].nsegs {
                self.curidx = -1;
                // Do not set incomplete for empty packets (infinite loop).
                let ps = self.streams[idx].psize;
                self.streams[idx].incomplete = i32::from(ps != 0);
            }
            if complete {
                self.curidx = idx as i32;
                break;
            }
        }

        let idx = self.curidx as usize;
        self.streams[idx].incomplete = 0;
        self.streams[idx].page_start = i32::from(segp == 0);

        if self.streams[idx].header != 0 {
            let kind = self.streams[idx].codec.expect("codec set above");
            let ret = codecs::header(self, ctx, kind, idx)?;
            self.streams[idx].header = ret;
            if ret == 0 {
                self.streams[idx].segp = segp;
                self.streams[idx].psize = psize;
                self.headers = 1;
                let sync_pos = self.streams[idx].sync_pos;
                if self.data_offset == 0 {
                    self.data_offset = sync_pos;
                }
                for i in 0..self.streams.len() {
                    if self.streams[i].incomplete != 0 {
                        self.data_offset = self.data_offset.min(self.streams[i].sync_pos);
                    }
                }
            } else {
                let os = &mut self.streams[idx];
                os.nb_header += 1;
                os.pstart += os.psize;
                os.psize = 0;
            }
        } else {
            let kind = self.streams[idx].codec;
            self.streams[idx].pflags = 0;
            self.streams[idx].pduration = 0;
            let mut ret = 0;
            if let Some(kind) = kind {
                ret = codecs::packet(self, ctx, kind, idx)?;
            }
            if ret == 0 {
                let os = &self.streams[idx];
                *sid = idx as i32;
                *dstart = os.pstart as i32;
                *dsize = os.psize as i32;
                *fpos = os.sync_pos;
            }
            let os = &mut self.streams[idx];
            os.pstart += os.psize;
            os.psize = 0;
            if os.pstart == os.bufpos {
                os.bufpos = 0;
                os.pstart = 0;
            }
            os.sync_pos = os.page_pos;
        }

        // Determine whether there are more complete packets in this page.
        self.streams[idx].page_end = 1;
        for i in self.streams[idx].segp..self.streams[idx].nsegs {
            if self.streams[idx].segments[i as usize] < 255 {
                self.streams[idx].page_end = 0;
                break;
            }
        }
        if self.streams[idx].segp == self.streams[idx].nsegs {
            self.curidx = -1;
        }
        Ok(())
    }

    /// `ogg_gptopts` with the `> INT64_MAX` guard.
    fn gptopts(
        &mut self,
        ctx: &mut AVFormatContext,
        idx: usize,
        gp: u64,
        dts: Option<&mut i64>,
    ) -> i64 {
        let kind = self.streams[idx].codec;
        let pts_u = match kind {
            Some(kind) => codecs::gptopts(self, ctx, kind, idx, gp, dts),
            None => {
                if let Some(d) = dts {
                    *d = gp as i64;
                }
                gp
            }
        };
        let mut pts = pts_u as i64;
        if pts_u > i64::MAX as u64 && pts_u != AV_NOPTS_VALUE as u64 {
            pts = AV_NOPTS_VALUE;
        }
        pts
    }

    /// `ogg_calc_pts`.
    fn calc_pts(
        &mut self,
        ctx: &mut AVFormatContext,
        idx: usize,
        mut dts: Option<&mut i64>,
    ) -> i64 {
        if let Some(d) = dts.as_deref_mut() {
            *d = AV_NOPTS_VALUE;
        }
        let mut pts = AV_NOPTS_VALUE;

        {
            let os = &mut self.streams[idx];
            if os.lastpts != AV_NOPTS_VALUE {
                pts = os.lastpts;
                os.lastpts = AV_NOPTS_VALUE;
            }
            if os.lastdts != AV_NOPTS_VALUE {
                if let Some(d) = dts.as_deref_mut() {
                    *d = os.lastdts;
                }
                os.lastdts = AV_NOPTS_VALUE;
            }
        }

        let page_end = self.streams[idx].page_end;
        let granule = self.streams[idx].granule;
        if page_end != 0 && granule != OGG_NOGRANULE_VALUE {
            let kind = self.streams[idx].codec;
            if kind.is_some_and(CodecKind::granule_is_start) {
                // C passes the caller's dts pointer straight through: a
                // codec gptopts that does not write it keeps the lastdts
                // value read above (e.g. the initial 0 of a new stream).
                pts = self.gptopts(ctx, idx, granule, dts.as_deref_mut());
            } else {
                let mut ld = AV_NOPTS_VALUE;
                let p = self.gptopts(ctx, idx, granule, Some(&mut ld));
                self.streams[idx].lastpts = p;
                self.streams[idx].lastdts = ld;
            }
            self.streams[idx].granule = OGG_NOGRANULE_VALUE;
        }
        pts
    }

    /// `ogg_validate_keyframe` (Theora/VP8 only).
    fn validate_keyframe(
        &mut self,
        ctx: &AVFormatContext,
        idx: usize,
        pstart: usize,
        psize: usize,
    ) {
        if psize == 0 {
            return;
        }
        let invalid = match ctx.streams[idx].codecpar.codec_id {
            AV_CODEC_ID_THEORA => {
                let os = &self.streams[idx];
                (os.pflags & pkt_flag::KEY != 0) != (os.buf[pstart] & 0x40 == 0)
            }
            AV_CODEC_ID_VP8 => {
                let os = &self.streams[idx];
                // VP8 key frames have bit 0 of the frame tag clear.
                (os.pflags & pkt_flag::KEY != 0) != (os.buf[pstart] & 1 == 0)
            }
            _ => false,
        };
        if invalid {
            self.streams[idx].pflags ^= pkt_flag::KEY;
        }
    }

    /// Simplified `compute_pkt_fields` for one-in-one-out streams: fill a
    /// missing PTS from the running decode timestamp and advance it by the
    /// packet duration. Mirrors libavformat/demux.c for delay==0.
    fn fill_timestamp(
        &mut self,
        ctx: &mut AVFormatContext,
        idx: usize,
        pts_in: i64,
        dts_in: i64,
        duration: i32,
    ) -> (i64, i64) {
        let mut pts = pts_in;
        let mut dts = dts_in;
        if duration <= 0 {
            return (pts, dts);
        }
        if pts == AV_NOPTS_VALUE {
            pts = dts;
        }
        let tb = ctx.streams[idx].time_base;
        let os = &mut self.streams[idx];
        if os.first_dts == AV_NOPTS_VALUE && pts != AV_NOPTS_VALUE && !is_relative(pts) {
            os.first_dts = pts - (os.cur_dts - RELATIVE_TS_BASE);
            os.cur_dts = pts;
            if ctx.streams[idx].start_time == AV_NOPTS_VALUE {
                // skip_samples is 0; audio start_time = pts.
                ctx.streams[idx].start_time = pts;
            }
        }
        if pts == AV_NOPTS_VALUE {
            pts = os.cur_dts;
        }
        dts = pts;
        if pts != AV_NOPTS_VALUE {
            let dur_q = av_mul_q(AVRational::new(duration, 1), tb);
            os.cur_dts = av_add_stable(tb, pts, dur_q, 1);
        }
        (pts, dts)
    }

    /// `ogg_get_length`: duration probe at the end of the file.
    fn get_length(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        if ctx.duration != AV_NOPTS_VALUE {
            return Ok(());
        }
        let size = io.avio_size();
        if size < 0 {
            return Ok(());
        }
        let end = if size > MAX_PAGE_SIZE as i64 {
            size - MAX_PAGE_SIZE as i64
        } else {
            0
        };

        self.save(io)?;
        io.avio_seek(end, 0)?;
        self.page_pos = -1;

        let mut streams_left = 0i32;
        loop {
            let mut i = -1i32;
            match self.read_page(ctx, io, &mut i, true) {
                Ok(()) => {}
                Err(_) => break,
            }
            if i >= 0 {
                let idx = i as usize;
                let os = &self.streams[idx];
                if os.granule != OGG_NOGRANULE_VALUE && os.granule != 0 && os.codec.is_some() {
                    let gp = os.granule;
                    let dur = self.gptopts(ctx, idx, gp, None);
                    ctx.streams[idx].duration = dur;
                    if ctx.streams[idx].start_time != AV_NOPTS_VALUE {
                        ctx.streams[idx].duration -= ctx.streams[idx].start_time;
                        if self.streams[idx].got_start == -1 {
                            streams_left -= 1;
                        }
                        self.streams[idx].got_start = 1;
                    } else if self.streams[idx].got_start == 0 {
                        self.streams[idx].got_start = -1;
                        streams_left += 1;
                    }
                }
            }
        }

        self.restore(io)?;

        self.save(io)?;
        io.avio_seek(self.data_offset, 0)?;
        self.reset(io);

        while streams_left > 0 {
            let mut i = -1i32;
            let (mut a, mut b, mut c) = (0i32, 0i32, 0i64);
            if self.packet(ctx, io, &mut i, &mut a, &mut b, &mut c).is_err() {
                break;
            }
            if i < 0 {
                continue;
            }
            let idx = i as usize;
            let pts = self.calc_pts(ctx, idx, None);
            if ctx.streams[idx].duration == AV_NOPTS_VALUE {
                continue;
            }
            if pts != AV_NOPTS_VALUE
                && ctx.streams[idx].start_time == AV_NOPTS_VALUE
                && self.streams[idx].got_start == 0
            {
                ctx.streams[idx].duration -= pts;
                self.streams[idx].got_start = 1;
                streams_left -= 1;
            } else if ctx.streams[idx].start_time != AV_NOPTS_VALUE
                && self.streams[idx].got_start == 0
            {
                self.streams[idx].got_start = 1;
                streams_left -= 1;
            }
        }

        self.restore(io)?;
        Ok(())
    }
}

impl InputFormat for OggDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ogg"
    }

    fn long_name(&self) -> &'static str {
        "Ogg"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        ctx.format_name = "ogg".to_string();
        ctx.format_long_name = "Ogg".to_string();
        self.curidx = -1;
        loop {
            let (mut a, mut b, mut c) = (0i32, 0i32, 0i64);
            let mut sid = -1i32;
            self.packet(ctx, io, &mut sid, &mut a, &mut b, &mut c)?;
            if self.headers != 0 {
                break;
            }
        }
        for i in 0..self.streams.len() {
            if self.streams[i].header < 0 {
                self.streams[i].codec = None;
                self.streams[i].private = None;
            }
            if self.streams[i].start_granule != OGG_NOGRANULE_VALUE {
                let gp = self.streams[i].start_granule;
                let pts = self.gptopts(ctx, i, gp, None);
                self.streams[i].lastpts = pts;
                ctx.streams[i].start_time = pts;
            }
        }
        self.get_length(ctx, io)?;
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        loop {
            let mut idx = -1i32;
            let (mut pstart, mut psize, mut fpos) = (0i32, 0i32, 0i64);
            loop {
                self.packet(ctx, io, &mut idx, &mut pstart, &mut psize, &mut fpos)?;
                if idx >= 0 && (idx as usize) < ctx.streams.len() {
                    break;
                }
            }
            let idx = idx as usize;
            let mut dts = AV_NOPTS_VALUE;
            let pts = self.calc_pts(ctx, idx, Some(&mut dts));
            self.validate_keyframe(ctx, idx, pstart as usize, psize as usize);
            if self.streams[idx].keyframe_seek != 0 && self.streams[idx].pflags & pkt_flag::KEY == 0 {
                continue;
            }
            self.streams[idx].keyframe_seek = 0;

            let pduration = self.streams[idx].pduration;
            // compute_pkt_fields filling is skipped under AVFMT_FLAG_NOFILLIN.
            let (pts, dts) = if ctx.flags & flags::NOFILLIN != 0 {
                (pts, dts)
            } else {
                self.fill_timestamp(ctx, idx, pts, dts, pduration)
            };

            let (pflags, pduration, replace, start_trimming, end_trimming) = {
                let os = &self.streams[idx];
                (
                    os.pflags,
                    os.pduration,
                    os.replace,
                    os.start_trimming,
                    os.end_trimming,
                )
            };
            let data: Vec<u8> =
                self.streams[idx].buf[pstart as usize..(pstart + psize) as usize].to_vec();
            let mut pkt = AVPacket::new(&data);
            pkt.stream_index = idx as i32;
            pkt.pts = pts;
            pkt.dts = dts;
            pkt.flags = pflags;
            pkt.duration = i64::from(pduration);
            pkt.pos = fpos;
            pkt.time_base = ctx.streams[idx].time_base;

            if start_trimming != 0 || end_trimming != 0 {
                let mut sd = Vec::with_capacity(10);
                sd.extend_from_slice(&(start_trimming as u32).to_le_bytes());
                sd.extend_from_slice(&(end_trimming as u32).to_le_bytes());
                sd.extend_from_slice(&[0u8; 2]); // discard padding
                pkt.side_data.push((AV_PKT_DATA_SKIP_SAMPLES, sd));
                self.streams[idx].start_trimming = 0;
                self.streams[idx].end_trimming = 0;
            }

            if replace != 0 {
                self.streams[idx].replace = 0;
                pkt.dts = AV_NOPTS_VALUE;
                pkt.pts = AV_NOPTS_VALUE;
            }

            if let Some(meta) = self.streams[idx].new_metadata.take() {
                self.streams[idx].new_metadata_size = 0;
                pkt.side_data.push((AV_PKT_DATA_STRINGS_METADATA, meta));
            }
            if let Some(ext) = self.streams[idx].new_extradata.take() {
                self.streams[idx].new_extradata_size = 0;
                pkt.side_data.push((AV_PKT_DATA_NEW_EXTRADATA, ext));
            }

            return Ok(pkt);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_accepts_ogg() {
        assert_eq!(OggDemuxer::probe_bytes(b"OggS\x00\x02rest"), 100);
        assert_eq!(OggDemuxer::probe_bytes(b"OggS\x00\x08rest"), 0);
        assert_eq!(OggDemuxer::probe_bytes(b"OggS\x01\x02rest"), 0);
        assert_eq!(OggDemuxer::probe_bytes(b"RIFF"), 0);
    }

    #[test]
    fn crc_of_empty_page_header_prefix() {
        // 0x4fa9b05f = av_crc(AV_CRC_32_IEEE, 0, "OggS", 4)
        assert_eq!(av_crc_with(AvCrcId::Crc32Ieee, 0, b"OggS"), 0x4fa9_b05f);
    }

    fn build_page(
        version: u8,
        flags: i32,
        granule: u64,
        serial: u32,
        seq: u32,
        segments: &[u8],
        data: &[u8],
    ) -> Vec<u8> {
        let mut page = Vec::new();
        page.extend_from_slice(b"OggS");
        page.push(version);
        page.push(flags as u8);
        page.extend_from_slice(&granule.to_le_bytes());
        page.extend_from_slice(&serial.to_le_bytes());
        page.extend_from_slice(&seq.to_le_bytes());
        page.extend_from_slice(&[0, 0, 0, 0]); // CRC placeholder
        page.push(segments.len() as u8);
        page.extend_from_slice(segments);
        page.extend_from_slice(data);
        let crc = av_crc_with(AvCrcId::Crc32Ieee, 0, &page);
        page[22..26].copy_from_slice(&crc.to_be_bytes());
        page
    }

    #[test]
    fn page_crc_accepts_valid_page() {
        let page = build_page(0, OGG_FLAG_BOS, 0, 0x1234, 0, &[5], b"hello");
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&page);
        let mut ctx = AVFormatContext::new("t.ogg");
        let mut d = OggDemuxer::new();
        let mut sid = -1;
        d.read_page(&mut ctx, &mut io, &mut sid, false).unwrap();
        assert_eq!(sid, 0);
        assert_eq!(d.streams.len(), 1);
        assert_eq!(d.streams[0].serial, 0x1234);
        assert_eq!(&d.streams[0].buf[..5], b"hello");
        assert_eq!(d.streams[0].nsegs, 1);
        assert_eq!(d.streams[0].got_data, 0); // BOS
    }

    #[test]
    fn page_crc_rejects_corrupt_payload() {
        let mut page = build_page(0, 0, 0, 1, 0, &[5], b"hello");
        let n = page.len();
        page[n - 1] ^= 0xff;
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&page);
        let mut ctx = AVFormatContext::new("t.ogg");
        let mut d = OggDemuxer::new();
        let mut sid = -1;
        d.read_page(&mut ctx, &mut io, &mut sid, false).unwrap();
        assert_eq!(sid, -1);
        assert!(d.streams.is_empty());
    }

    #[test]
    fn page_version_must_be_zero() {
        let page = build_page(1, OGG_FLAG_BOS, 0, 1, 0, &[5], b"hello");
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&page);
        let mut ctx = AVFormatContext::new("t.ogg");
        let mut d = OggDemuxer::new();
        let mut sid = -1;
        d.read_page(&mut ctx, &mut io, &mut sid, false).unwrap();
        assert_eq!(sid, -1);
    }

    #[test]
    fn unsupported_codec_ends_at_eof() {
        // An unknown stream magic is not registered: the scan must move on
        // and terminate at EOF instead of spinning on the unknown stream.
        let page = build_page(0, OGG_FLAG_BOS, 0, 9, 0, &[8], b"UNKNOWN\0");
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&page);
        let mut ctx = AVFormatContext::new("t.ogg");
        let mut d = OggDemuxer::new();
        let err = d.read_header(&mut ctx, &mut io).unwrap_err();
        assert_eq!(err, AVERROR_EOF);
    }

    #[test]
    fn packet_spans_pages() {
        // 260-byte OpusHead packet split as 255 bytes + 5 bytes across two
        // pages (second one a continuation).
        let mut payload = vec![0u8; 260];
        payload[..19].copy_from_slice(
            b"OpusHead\x01\x01\x38\x01\x80\xbb\x00\x00\x00\x00\x00",
        );
        let page1 = build_page(0, OGG_FLAG_BOS, 0, 7, 0, &[255], &payload[..255]);
        // The BOS flag of the completing page drives the header callback.
        let page2 = build_page(
            0,
            OGG_FLAG_CONT | OGG_FLAG_BOS,
            0,
            7,
            1,
            &[5],
            &payload[255..],
        );
        let mut data = page1;
        data.extend_from_slice(&page2);
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data);
        let mut ctx = AVFormatContext::new("t.ogg");
        let mut d = OggDemuxer::new();
        let (mut a, mut b, mut c) = (0i32, 0i32, 0i64);
        let mut sid = -1;
        d.packet(&mut ctx, &mut io, &mut sid, &mut a, &mut b, &mut c)
            .unwrap();
        assert_eq!(sid, -1); // header packet is consumed, not returned
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].codecpar.sample_rate, 48000);
        assert_eq!(ctx.streams[0].codecpar.extradata.len(), 260);
        assert_eq!(d.streams[0].bufpos, 260);
        assert_eq!(d.streams[0].pstart, 260);
    }
}
