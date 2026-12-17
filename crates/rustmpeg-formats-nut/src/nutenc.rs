//! NUT muxer - literal port of `libavformat/nutenc.c` (FFmpeg release/9.1).
//!
//! The C muxer writes through an `AVIOContext`; here [`NutWriter`] wraps the
//! workspace's `AvioWrite` and reproduces the AVIO checksum bookkeeping
//! (`ffio_init_checksum` / `ffio_get_checksum`) so NUT's CRC32-protected
//! packets come out byte-identical.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_H264, AV_CODEC_ID_MP2, AV_CODEC_ID_MP3, AV_CODEC_ID_MPEG1VIDEO,
    AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_MPEG4, AV_CODEC_ID_VORBIS, AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_SUBTITLE, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, AVStream};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVPacket, AVRational, AvCrcId, av_compare_ts, av_crc_with, av_log2,
    av_rescale_q,
};

use crate::codec_utils::{
    MPA_BITRATE_TAB, MPA_FREQ_TAB, av_get_audio_frame_duration2, ff_parse_specific_params,
};
use crate::nut::side_data as sd;
use crate::nut::{
    AVINDEX_KEYFRAME, FrameCode, ID_STRING, INDEX_STARTCODE, INFO_STARTCODE, MAIN_STARTCODE,
    MAX_DISTANCE, NUT_BROADCAST, NUT_METADATA_CONV, NUT_PIPE, NUT_STABLE_VERSION, NutContext,
    STREAM_STARTCODE, SYNCPOINT_STARTCODE, flag, get_v_length, metadata_conv, put_s, put_str,
    put_tt, put_v, set_pts_info,
};
use crate::nutdec::{AVERROR_EINVAL, NutChapter};

/// `FF_COMPLIANCE_NORMAL`.
pub const FF_COMPLIANCE_NORMAL: i32 = 0;
/// `FF_COMPLIANCE_EXPERIMENTAL`.
pub const FF_COMPLIANCE_EXPERIMENTAL: i32 = -2;

// ---------------------------------------------------------------------------
// Write-side AVIO with checksum
// ---------------------------------------------------------------------------

/// Write-side `AVIOContext` analogue: tracks the running CRC32 (IEEE, 0x04C11DB7)
/// exactly like `ffio_init_checksum`/`ffio_get_checksum`.
pub struct NutWriter<'a> {
    io: &'a mut dyn AvioWrite,
    checksum: Option<u32>,
}

impl<'a> NutWriter<'a> {
    pub fn new(io: &'a mut dyn AvioWrite) -> Self {
        Self { io, checksum: None }
    }

    fn update(&mut self, data: &[u8]) {
        if let Some(crc) = self.checksum {
            self.checksum = Some(av_crc_with(AvCrcId::Crc32Ieee, crc, data));
        }
    }

    pub fn init_checksum(&mut self, seed: Option<u32>) {
        self.checksum = seed;
    }

    pub fn get_checksum(&mut self) -> u32 {
        self.checksum.take().unwrap_or(0)
    }

    pub fn tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    pub fn write(&mut self, data: &[u8]) -> Result<(), i32> {
        self.io.avio_write(data)?;
        self.update(data);
        Ok(())
    }

    pub fn w8(&mut self, b: u8) -> Result<(), i32> {
        self.write(&[b])
    }

    pub fn wl32(&mut self, v: u32) -> Result<(), i32> {
        self.write(&v.to_le_bytes())
    }

    pub fn wb64(&mut self, v: u64) -> Result<(), i32> {
        self.write(&v.to_be_bytes())
    }

    /// `put_v`.
    pub fn v(&mut self, val: u64) -> Result<(), i32> {
        let mut i = get_v_length(val);
        while {
            i -= 1;
            i > 0
        } {
            self.w8(0x80 | ((val >> (7 * i)) as u8))?;
        }
        self.w8((val & 127) as u8)
    }

    /// `put_s`.
    pub fn s(&mut self, val: i64) -> Result<(), i32> {
        self.v(2u64
            .wrapping_mul(val.unsigned_abs())
            .wrapping_sub(u64::from(val > 0)))
    }

    pub fn flush(&mut self) -> Result<(), i32> {
        self.io.avio_flush()
    }
}

/// `put_packet`: wraps a payload with start code, size and CRC32, then
/// resets the dynamic buffer (`ffio_reset_dyn_buf`).
fn put_packet(w: &mut NutWriter, dyn_buf: &mut Vec<u8>, startcode: u64) -> Result<(), i32> {
    let forw_ptr = dyn_buf.len() + 4;
    if forw_ptr > 4096 {
        w.init_checksum(Some(0));
    }
    w.wb64(startcode)?;
    w.v(forw_ptr as u64)?;
    if forw_ptr > 4096 {
        let c = w.get_checksum();
        w.wl32(c)?;
    }

    w.init_checksum(Some(0));
    w.write(dyn_buf)?;
    let c = w.get_checksum();
    w.wl32(c)?;
    dyn_buf.clear();
    Ok(())
}

// ---------------------------------------------------------------------------
// Contexts
// ---------------------------------------------------------------------------

/// Muxer options (`AVOption` table of nutenc: `syncpoints`, `write_index`).
#[derive(Debug, Clone)]
pub struct NutMuxerOptions {
    /// `syncpoints` flag: 0 = default, `NUT_PIPE` = none, `NUT_BROADCAST` = timestamped.
    pub flags: i32,
    /// `write_index` (default 1).
    pub write_index: bool,
    /// `AVFormatContext.strict_std_compliance` (default normal).
    pub strict_std_compliance: i32,
}

impl Default for NutMuxerOptions {
    fn default() -> Self {
        Self {
            flags: 0,
            write_index: true,
            strict_std_compliance: FF_COMPLIANCE_NORMAL,
        }
    }
}

/// NUT muxer (`ff_nut_muxer`).
#[derive(Debug)]
pub struct NutMuxer {
    /// `NUTContext`.
    pub nut: NutContext,
    /// `AVFormatContext.metadata` analogue (global metadata dictionary).
    pub metadata: Vec<(String, String)>,
    /// `AVFormatContext.chapters` analogue.
    pub chapters: Vec<NutChapter>,
    /// Muxer options.
    pub options: NutMuxerOptions,
    started: bool,
}

impl Default for NutMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl NutMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            nut: NutContext::new(),
            metadata: Vec::new(),
            chapters: Vec::new(),
            options: NutMuxerOptions::default(),
            started: false,
        }
    }

    /// Set the global metadata dictionary (`AVFormatContext.metadata`).
    pub fn set_metadata(&mut self, metadata: Vec<(String, String)>) {
        self.metadata = metadata;
    }

    /// Muxer `syncpoints` option.
    pub fn set_flags(&mut self, flags: i32) {
        self.options.flags = flags;
    }

    /// Muxer `write_index` option.
    pub fn set_write_index(&mut self, write_index: bool) {
        self.options.write_index = write_index;
    }

    /// `AVFormatContext.strict_std_compliance`.
    pub fn set_strict_std_compliance(&mut self, v: i32) {
        self.options.strict_std_compliance = v;
    }

    /// Append a chapter (the `AVFormatContext.chapters` analogue).
    pub fn add_chapter(&mut self, chapter: NutChapter) {
        self.chapters.push(chapter);
    }

    /// Time-base table index of `tb` (pointer-difference analogue).
    fn tb_index(&self, tb: AVRational) -> usize {
        self.nut
            .time_base
            .iter()
            .position(|&x| x == tb)
            .unwrap_or(0)
    }

    // -- header writing ----------------------------------------------------

    /// `choose_timebase`.
    fn choose_timebase(q_in: AVRational, min_precision: i32) -> AVRational {
        let mut q = q_in;
        if q.num <= 0 {
            // C divides by q.num here; guarded to never panic.
            return q;
        }
        let mut j: i32 = 2;
        while j < 14 {
            while q.den / q.num < min_precision && q.num % j == 0 {
                q.num /= j;
            }
            j += 1 + i32::from(j > 2);
        }
        while q.den / q.num < min_precision && q.den < (1 << 24) {
            q.den <<= 1;
        }
        q
    }

    /// `build_elision_headers`.
    fn build_elision_headers(&mut self) {
        const HEADERS: [&[u8]; 6] = [
            &[0x00, 0x00, 0x01],
            &[0x00, 0x00, 0x01, 0xB6],
            &[0xFF, 0xFA],
            &[0xFF, 0xFB],
            &[0xFF, 0xFC],
            &[0xFF, 0xFD],
        ];
        self.nut.header_count = 7;
        for i in 1..7usize {
            self.nut.header_len[i] = HEADERS[i - 1].len() as u8;
            self.nut.header[i] = HEADERS[i - 1].to_vec();
        }
    }

    /// `find_expected_header`.
    fn find_expected_header(
        par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
        size: i32,
        key_frame: bool,
    ) -> Vec<u8> {
        let mut out = vec![0u8; 64];
        let sample_rate_in = par.sample_rate;
        if size > 4096 {
            return Vec::new();
        }
        out[0] = 0;
        out[1] = 0;
        out[2] = 1; // AV_WB24(out, 1)

        if par.codec_id == AV_CODEC_ID_MPEG4 {
            if key_frame {
                out.truncate(3);
                return out;
            }
            out[3] = 0xB6;
            out.truncate(4);
            return out;
        } else if par.codec_id == AV_CODEC_ID_MPEG1VIDEO || par.codec_id == AV_CODEC_ID_MPEG2VIDEO {
            out.truncate(3);
            return out;
        } else if par.codec_id == AV_CODEC_ID_H264 {
            out.truncate(3);
            return out;
        } else if par.codec_id == AV_CODEC_ID_MP3 || par.codec_id == AV_CODEC_ID_MP2 {
            let layer = if par.codec_id == AV_CODEC_ID_MP3 {
                3
            } else {
                2
            };
            let mut header: u32 = 0xFFF0_0000;
            let mut sample_rate = sample_rate_in;

            let lsf = i32::from(sample_rate < (24000 + 32000) / 2);
            let mpeg25 = i32::from(sample_rate < (12000 + 16000) / 2);
            sample_rate <<= lsf + mpeg25;
            let sample_rate_index = if sample_rate < (32000 + 44100) / 2 {
                2
            } else if sample_rate < (44100 + 48000) / 2 {
                0
            } else {
                1
            };
            sample_rate = i32::from(MPA_FREQ_TAB[sample_rate_index as usize]) >> (lsf + mpeg25);

            let mut bitrate_index = 2;
            while bitrate_index < 30 {
                let mut frame_size = i32::from(
                    MPA_BITRATE_TAB[lsf as usize][(layer - 1) as usize]
                        [(bitrate_index >> 1) as usize],
                );
                frame_size = (frame_size * 144_000) / (sample_rate << lsf) + (bitrate_index & 1);
                if frame_size == size {
                    break;
                }
                bitrate_index += 1;
            }

            header |= u32::from(lsf == 0) << 19;
            header |= (4 - layer as u32) << 17;
            header |= 1 << 16; // no crc
            out[..4].copy_from_slice(&header.to_be_bytes());
            if size <= 0 {
                out.truncate(2);
                return out; // we guess there is no crc
            }
            if bitrate_index == 30 {
                return Vec::new();
            }

            header |= ((bitrate_index as u32) >> 1) << 12;
            header |= (sample_rate_index as u32) << 10;
            header |= ((bitrate_index as u32) & 1) << 9;
            out[..4].copy_from_slice(&header.to_be_bytes());
            out.truncate(2);
            return out;
        }
        Vec::new()
    }

    /// `find_header_idx`.
    fn find_header_idx(
        &self,
        par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
        size: i32,
        frame_type: bool,
    ) -> u8 {
        let out = Self::find_expected_header(par, size, frame_type);
        for i in 1..self.nut.header_count as usize {
            let len = self.nut.header_len[i] as usize;
            if out.len() == len && i < self.nut.header.len() && out[..] == self.nut.header[i][..] {
                return i as u8;
            }
        }
        0
    }

    /// `build_frame_code`.
    fn build_frame_code(&mut self, ctx: &AVFormatContext) {
        let mut start = 1usize;
        let end = 254usize;
        let keyframe_0_esc = ctx.streams.len() > 2;
        let mut pred_table = [0i32; 10];

        self.nut.frame_code[start].flags = flag::CODED as u16;
        self.nut.frame_code[start].size_mul = 1;
        self.nut.frame_code[start].pts_delta = 1;
        start += 1;

        if keyframe_0_esc {
            let ft = &mut self.nut.frame_code[start];
            ft.flags = (flag::STREAM_ID | flag::SIZE_MSB | flag::CODED_PTS) as u16;
            ft.size_mul = 1;
            start += 1;
        }

        let nb_frame_code_streams = ctx.streams.len().min((end - start) / 6);
        for stream_id in 0..nb_frame_code_streams {
            let start2 = start + (end - start) * stream_id / nb_frame_code_streams;
            let end2 = start + (end - start) * (stream_id + 1) / nb_frame_code_streams;
            let par = &ctx.streams[stream_id].codecpar;
            let is_audio = par.codec_type == AVMEDIA_TYPE_AUDIO;
            let intra_only = is_audio;
            let mut frame_size: i32 = 0;

            if par.codec_type == AVMEDIA_TYPE_AUDIO {
                frame_size = av_get_audio_frame_duration2(par, 0);
                if par.codec_id == AV_CODEC_ID_VORBIS && frame_size == 0 {
                    frame_size = 64;
                }
            } else {
                let f = AVRational::inv_q(ctx.streams[stream_id].avg_frame_rate)
                    .div_q(self.nut.stream[stream_id].time_base);
                if f.den == 1 && f.num > 0 {
                    frame_size = f.num;
                }
            }
            if frame_size == 0 {
                frame_size = 1;
            }

            let mut start2 = start2;
            for key_frame in 0..2 {
                if !intra_only || !keyframe_0_esc || key_frame != 0 {
                    let hidx = if is_audio {
                        self.find_header_idx(par, -1, key_frame != 0)
                    } else {
                        0
                    };
                    let ft = &mut self.nut.frame_code[start2];
                    ft.flags = (flag::KEY * key_frame as u32) as u16;
                    ft.flags |= (flag::SIZE_MSB | flag::CODED_PTS) as u16;
                    ft.stream_id = stream_id as i32;
                    ft.size_mul = 1;
                    ft.header_idx = hidx;
                    start2 += 1;
                }
            }

            let key_frame = i32::from(intra_only);
            if is_audio {
                let frame_bytes: i32 = if par.block_align > 0 {
                    par.block_align
                } else if par.sample_rate != 0 {
                    let fs = av_get_audio_frame_duration2(par, 0);
                    ((fs as i64) * par.bit_rate / (8 * i64::from(par.sample_rate))) as i32
                } else {
                    // C divides by zero here; there is no defined value.
                    0
                };

                for pts in 0..2 {
                    for pred in 0..2 {
                        let hidx = self.find_header_idx(par, frame_bytes + pred, key_frame != 0);
                        let ft = &mut self.nut.frame_code[start2];
                        ft.flags = (flag::KEY * key_frame as u32) as u16;
                        ft.stream_id = stream_id as i32;
                        ft.size_mul = (frame_bytes + 2) as u16;
                        ft.size_lsb = (frame_bytes + pred) as u16;
                        ft.pts_delta = (pts * frame_size) as i16;
                        ft.header_idx = hidx;
                        start2 += 1;
                    }
                }
            } else {
                let ft = &mut self.nut.frame_code[start2];
                ft.flags = (flag::KEY | flag::SIZE_MSB) as u16;
                ft.stream_id = stream_id as i32;
                ft.size_mul = 1;
                ft.pts_delta = frame_size as i16;
                start2 += 1;
            }

            let pred_count: usize;
            if par.video_delay != 0 {
                pred_count = 5;
                pred_table[0] = -2;
                pred_table[1] = -1;
                pred_table[2] = 1;
                pred_table[3] = 3;
                pred_table[4] = 4;
            } else if par.codec_id == AV_CODEC_ID_VORBIS {
                pred_count = 3;
                pred_table[0] = 2;
                pred_table[1] = 9;
                pred_table[2] = 16;
            } else {
                pred_count = 1;
                pred_table[0] = 1;
            }

            for pred in 0..pred_count {
                let start3 = start2 + (end2 - start2) * pred / pred_count;
                let end3 = start2 + (end2 - start2) * (pred + 1) / pred_count;
                pred_table[pred] *= frame_size;
                let hidx = if is_audio {
                    self.find_header_idx(par, -1, key_frame != 0)
                } else {
                    0
                };
                for index in start3..end3 {
                    let ft = &mut self.nut.frame_code[index];
                    ft.flags = (flag::KEY * key_frame as u32) as u16;
                    ft.flags |= flag::SIZE_MSB as u16;
                    ft.stream_id = stream_id as i32;
                    ft.size_mul = (end3 - start3) as u16;
                    ft.size_lsb = (index - start3) as u16;
                    ft.pts_delta = pred_table[pred] as i16;
                    ft.header_idx = hidx;
                }
            }
        }

        // memmove(&frame_code['N' + 1], &frame_code['N'], sizeof(FrameCode) * (255 - 'N'));
        let n = b'N' as usize;
        for i in (n..255).rev() {
            self.nut.frame_code[i + 1] = self.nut.frame_code[i];
        }
        self.nut.frame_code[0].flags = flag::INVALID as u16;
        self.nut.frame_code[255].flags = flag::INVALID as u16;
        self.nut.frame_code[n].flags = flag::INVALID as u16;
    }

    /// `write_mainheader`.
    fn write_mainheader(&mut self, out: &mut Vec<u8>, nb_streams: usize) {
        put_v(out, self.nut.version as u64);
        if self.nut.version > 3 {
            self.nut.minor_version = 1;
            put_v(out, 1);
        }
        put_v(out, nb_streams as u64);
        put_v(out, self.nut.max_distance as u64);
        put_v(out, self.nut.time_base_count as u64);
        for i in 0..self.nut.time_base_count as usize {
            put_v(out, self.nut.time_base[i].num as i64 as u64);
            put_v(out, self.nut.time_base[i].den as i64 as u64);
        }

        let mut tmp_pts: i32 = 0;
        let mut tmp_mul: i32 = 1;
        let mut tmp_stream: i32 = 0;
        let tmp_match: i64 = 1 - (1i64 << 62);
        let mut tmp_head_idx: i32 = 0;
        let mut i = 0usize;
        while i < 256 {
            let mut tmp_fields: i32 = 0;
            let mut tmp_size: i32 = 0;
            if tmp_pts != i32::from(self.nut.frame_code[i].pts_delta) {
                tmp_fields = 1;
            }
            if tmp_mul != i32::from(self.nut.frame_code[i].size_mul) {
                tmp_fields = 2;
            }
            if tmp_stream != self.nut.frame_code[i].stream_id {
                tmp_fields = 3;
            }
            if tmp_size != i32::from(self.nut.frame_code[i].size_lsb) {
                tmp_fields = 4;
            }
            if tmp_head_idx != i32::from(self.nut.frame_code[i].header_idx) {
                tmp_fields = 8;
            }

            tmp_pts = i32::from(self.nut.frame_code[i].pts_delta);
            let tmp_flags = i32::from(self.nut.frame_code[i].flags);
            tmp_stream = self.nut.frame_code[i].stream_id;
            tmp_mul = i32::from(self.nut.frame_code[i].size_mul);
            tmp_size = i32::from(self.nut.frame_code[i].size_lsb);
            tmp_head_idx = i32::from(self.nut.frame_code[i].header_idx);

            let mut j: i32 = 0;
            loop {
                if i >= 256 {
                    break;
                }
                if i == b'N' as usize {
                    i += 1;
                    continue;
                }
                let fc = self.nut.frame_code[i];
                if i32::from(fc.pts_delta) != tmp_pts
                    || i32::from(fc.flags) != tmp_flags
                    || fc.stream_id != tmp_stream
                    || i32::from(fc.size_mul) != tmp_mul
                    || i32::from(fc.size_lsb) != tmp_size + j
                    || i32::from(fc.header_idx) != tmp_head_idx
                {
                    break;
                }
                i += 1;
                j += 1;
            }
            if j != tmp_mul - tmp_size {
                tmp_fields = 6;
            }

            put_v(out, tmp_flags as i64 as u64);
            put_v(out, tmp_fields as i64 as u64);
            if tmp_fields > 0 {
                put_s(out, i64::from(tmp_pts));
            }
            if tmp_fields > 1 {
                put_v(out, tmp_mul as i64 as u64);
            }
            if tmp_fields > 2 {
                put_v(out, tmp_stream as i64 as u64);
            }
            if tmp_fields > 3 {
                put_v(out, tmp_size as i64 as u64);
            }
            if tmp_fields > 4 {
                put_v(out, 0);
            }
            if tmp_fields > 5 {
                put_v(out, j as i64 as u64);
            }
            if tmp_fields > 6 {
                put_v(out, tmp_match as u64);
            }
            if tmp_fields > 7 {
                put_v(out, tmp_head_idx as i64 as u64);
            }
        }
        put_v(out, (self.nut.header_count - 1) as i64 as u64);
        for i in 1..self.nut.header_count as usize {
            put_v(out, u64::from(self.nut.header_len[i]));
            out.extend_from_slice(&self.nut.header[i]);
        }
        // flags had been effectively introduced in version 4
        if self.nut.version > 3 {
            put_v(out, self.nut.flags as i64 as u64);
        }
    }

    /// `write_streamheader`.
    fn write_streamheader(
        &mut self,
        out: &mut Vec<u8>,
        st: &AVStream,
        i: usize,
    ) -> Result<(), i32> {
        let par = &st.codecpar;
        put_v(out, i as u64);
        match par.codec_type {
            AVMEDIA_TYPE_VIDEO => put_v(out, 0),
            AVMEDIA_TYPE_AUDIO => put_v(out, 1),
            AVMEDIA_TYPE_SUBTITLE => put_v(out, 2),
            _ => put_v(out, 3),
        }
        put_v(out, 4);
        if par.codec_tag != 0 {
            out.extend_from_slice(&par.codec_tag.to_le_bytes());
        } else {
            return Err(AVERROR_EINVAL);
        }

        put_v(out, self.nut.stream[i].time_base_id as u64);
        put_v(out, self.nut.stream[i].msb_pts_shift as i64 as u64);
        put_v(out, self.nut.stream[i].max_pts_distance as i64 as u64);
        put_v(out, par.video_delay as i64 as u64);
        out.push(0); // flags

        put_v(out, par.extradata.len() as u64);
        out.extend_from_slice(&par.extradata);

        match par.codec_type {
            AVMEDIA_TYPE_AUDIO => {
                put_v(out, par.sample_rate as i64 as u64);
                put_v(out, 1);
                put_v(out, par.ch_layout.nb_channels as i64 as u64);
            }
            AVMEDIA_TYPE_VIDEO => {
                put_v(out, par.width as i64 as u64);
                put_v(out, par.height as i64 as u64);
                if st.sample_aspect_ratio.num <= 0 || st.sample_aspect_ratio.den <= 0 {
                    put_v(out, 0);
                    put_v(out, 0);
                } else {
                    put_v(out, st.sample_aspect_ratio.num as i64 as u64);
                    put_v(out, st.sample_aspect_ratio.den as i64 as u64);
                }
                put_v(out, 0); // csp type -- unknown
            }
            _ => {}
        }
        Ok(())
    }

    /// `add_info`.
    fn add_info(out: &mut Vec<u8>, key: &str, value: &str) {
        put_str(out, key);
        put_s(out, -1);
        put_str(out, value);
    }

    /// `write_globalinfo`.
    fn write_globalinfo(&mut self, out: &mut Vec<u8>) {
        // ff_standardize_creation_time(s) only re-serializes an existing
        // "creation_time" entry; the string dictionary here keeps its
        // original formatting (documented limit).
        let mut dyn_buf = Vec::new();
        let mut count = 0u64;
        for (k, v) in &self.metadata {
            Self::add_info(&mut dyn_buf, k, v);
            count += 1;
        }
        put_v(out, 0); // stream_if_plus1
        put_v(out, 0); // chapter_id
        put_v(out, 0); // timestamp_start
        put_v(out, 0); // length
        put_v(out, count);
        out.extend_from_slice(&dyn_buf);
    }

    /// `write_streaminfo` - returns the number of written entries.
    fn write_streaminfo(&mut self, out: &mut Vec<u8>, st: &AVStream, stream_id: usize) -> i32 {
        let mut dyn_buf = Vec::new();
        let mut count = 0i32;
        for (k, v) in &st.metadata {
            Self::add_info(&mut dyn_buf, k, v);
            count += 1;
        }
        for &(s, f) in crate::nut::NUT_DISPOSITIONS {
            if st.disposition & f != 0 {
                Self::add_info(&mut dyn_buf, "Disposition", s);
                count += 1;
            }
        }
        if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
            let buf = if st.r_frame_rate.num > 0 && st.r_frame_rate.den > 0 {
                format!("{}/{}", st.r_frame_rate.num, st.r_frame_rate.den)
            } else {
                format!("{}/{}", st.avg_frame_rate.num, st.avg_frame_rate.den)
            };
            Self::add_info(&mut dyn_buf, "r_frame_rate", &buf);
            count += 1;
        }

        if count != 0 {
            put_v(out, (stream_id + 1) as u64);
            put_v(out, 0);
            put_v(out, 0);
            put_v(out, 0);
            put_v(out, count as u64);
            out.extend_from_slice(&dyn_buf);
        }
        count
    }

    /// `write_chapter`.
    fn write_chapter(&mut self, out: &mut Vec<u8>, id: usize) -> Result<(), i32> {
        let ch = self.chapters[id].clone();
        let tb_idx = self.tb_index(ch.time_base);
        put_v(out, 0); // stream_id_plus1
        put_s(out, id as i64 + 1); // chapter_id
        put_tt(out, self.nut.time_base_count, tb_idx, ch.start);
        put_v(out, (ch.end - ch.start) as u64);

        let mut dyn_buf = Vec::new();
        let mut count = 0u64;
        for (k, v) in &ch.metadata {
            Self::add_info(&mut dyn_buf, k, v);
            count += 1;
        }
        put_v(out, count);
        out.extend_from_slice(&dyn_buf);
        Ok(())
    }

    /// `write_index`.
    fn write_index(&mut self, out: &mut Vec<u8>) {
        let startpos = out.len();
        let max_pts_tb_idx = self
            .nut
            .max_pts_tb
            .and_then(|tb| self.nut.time_base.iter().position(|&x| x == tb))
            .unwrap_or(0);
        put_tt(
            out,
            self.nut.time_base_count,
            max_pts_tb_idx,
            self.nut.max_pts,
        );
        put_v(out, self.nut.sp_count as u64);

        let mut dummy_pos: u64 = 0;
        for _ in 0..self.nut.sp_count {
            let (_, upper) = self.nut.sp_neighbors_pos(dummy_pos);
            if let Some(sp) = upper {
                put_v(out, (sp.pos >> 4).wrapping_sub(dummy_pos >> 4));
                dummy_pos = sp.pos;
            } else {
                // C dereferences NULL here; only reachable on an
                // inconsistent tree.
                put_v(out, 0);
            }
        }

        let sp_count = self.nut.sp_count as usize;
        for i in 0..self.nut.stream.len() {
            let mut last_pts: i64 = -1;
            let mut j: usize = 0;
            while j < sp_count {
                let mut n: i32 = 0;
                if j > 0 && self.kp(i, j) == self.kp(i, j - 1) {
                    self.set_kp(i, j, AV_NOPTS_VALUE);
                }
                let flag =
                    i32::from(self.kp(i, j) != AV_NOPTS_VALUE) ^ i32::from(j + 1 == sp_count);
                while j < sp_count && i32::from(self.kp(i, j) != AV_NOPTS_VALUE) == flag {
                    n += 1;
                    j += 1;
                }
                put_v(out, (1 + 2 * flag + 4 * n) as i64 as u64);
                let mut k = (j as i64 - i64::from(n)).max(0) as usize;
                while k <= j && k < sp_count {
                    if self.kp(i, k) == AV_NOPTS_VALUE {
                        k += 1;
                        continue;
                    }
                    put_v(out, self.kp(i, k).wrapping_sub(last_pts) as u64);
                    last_pts = self.kp(i, k);
                    k += 1;
                }
                j += 1;
            }
        }

        let payload_size = (out.len() - startpos) as i64 + 8 + 4;
        let val = 8
            + payload_size
            + i64::from(av_log2(payload_size as u32) / 7)
            + 1
            + 4 * i64::from(payload_size > 4096);
        out.extend_from_slice(&(val as u64).to_be_bytes());
    }

    fn kp(&self, stream: usize, idx: usize) -> i64 {
        self.nut.stream[stream]
            .keyframe_pts
            .get(idx)
            .copied()
            .unwrap_or(AV_NOPTS_VALUE)
    }

    fn set_kp(&mut self, stream: usize, idx: usize, v: i64) {
        if let Some(x) = self.nut.stream[stream].keyframe_pts.get_mut(idx) {
            *x = v;
        }
    }

    /// `write_headers`.
    fn write_headers(&mut self, ctx: &mut AVFormatContext, w: &mut NutWriter) -> Result<(), i32> {
        metadata_conv(&mut self.metadata, Some(NUT_METADATA_CONV), None);
        for st in &mut ctx.streams {
            metadata_conv(&mut st.metadata, Some(NUT_METADATA_CONV), None);
        }
        for ch in &mut self.chapters {
            metadata_conv(&mut ch.metadata, Some(NUT_METADATA_CONV), None);
        }

        let mut dyn_buf = Vec::new();
        self.write_mainheader(&mut dyn_buf, ctx.streams.len());
        put_packet(w, &mut dyn_buf, MAIN_STARTCODE)?;

        for i in 0..ctx.streams.len() {
            let st = &ctx.streams[i];
            self.write_streamheader(&mut dyn_buf, st, i)?;
            put_packet(w, &mut dyn_buf, STREAM_STARTCODE)?;
        }

        self.write_globalinfo(&mut dyn_buf);
        put_packet(w, &mut dyn_buf, INFO_STARTCODE)?;

        for i in 0..ctx.streams.len() {
            let ret = self.write_streaminfo(&mut dyn_buf, &ctx.streams[i], i);
            if ret > 0 {
                put_packet(w, &mut dyn_buf, INFO_STARTCODE)?;
            } else if ret < 0 {
                return Err(ret);
            }
        }

        for i in 0..self.chapters.len() {
            self.write_chapter(&mut dyn_buf, i)?;
            put_packet(w, &mut dyn_buf, INFO_STARTCODE)?;
        }

        self.nut.last_syncpoint_pos = i64::from(i32::MIN);
        self.nut.header_count += 1;
        Ok(())
    }

    // -- packet writing ----------------------------------------------------

    /// `get_needed_flags`.
    fn get_needed_flags(
        &self,
        nus: &crate::nut::StreamContext,
        fc: FrameCode,
        pkt: &AVPacket,
    ) -> u32 {
        let mut flags: u32 = 0;
        if pkt.flags & rustmpeg_util::pkt_flag::KEY != 0 {
            flags |= flag::KEY;
        }
        if pkt.stream_index != fc.stream_id {
            flags |= flag::STREAM_ID;
        }
        if fc.size_mul != 0 && pkt.size() as i32 / i32::from(fc.size_mul) != 0 {
            flags |= flag::SIZE_MSB;
        }
        if pkt.pts.wrapping_sub(nus.last_pts) != i64::from(fc.pts_delta) {
            flags |= flag::CODED_PTS;
        }
        if !pkt.side_data.is_empty() && self.nut.version > 3 {
            flags |= flag::SM_DATA;
        }
        if pkt.size() as i32 > 2 * self.nut.max_distance as i32 {
            flags |= flag::CHECKSUM;
        }
        if pkt.pts.wrapping_sub(nus.last_pts).wrapping_abs() > i64::from(nus.max_pts_distance) {
            flags |= flag::CHECKSUM;
        }
        if fc.header_idx != 0 {
            let hi = fc.header_idx as usize;
            let hlen = self.nut.header_len[hi] as usize;
            if pkt.size() < hlen
                || pkt.size() > 4096
                || self.nut.header[hi].len() < hlen
                || pkt.data()[..hlen] != self.nut.header[hi][..hlen]
            {
                flags |= flag::HEADER_IDX;
            }
        }
        flags | (u32::from(fc.flags) & flag::CODED)
    }

    /// `find_best_header_idx`.
    fn find_best_header_idx(&self, pkt: &AVPacket) -> u8 {
        let mut best_i = 0u8;
        let mut best_len = 0usize;
        if pkt.size() > 4096 {
            return 0;
        }
        for i in 1..self.nut.header_count as usize {
            let hlen = self.nut.header_len[i] as usize;
            if pkt.size() >= hlen
                && hlen > best_len
                && i < self.nut.header.len()
                && self.nut.header[i].len() >= hlen
                && pkt.data()[..hlen] == self.nut.header[i][..hlen]
            {
                best_i = i as u8;
                best_len = hlen;
            }
        }
        best_i
    }

    /// `write_sm_data` - side/metadata stored in the frame header (NUT v4).
    fn write_sm_data(&self, out: &mut Vec<u8>, pkt: &AVPacket, is_meta: bool) -> Result<(), i32> {
        let mut count = 0u64;
        for (type_, data) in &pkt.side_data {
            if is_meta {
                if *type_ == sd::METADATA_UPDATE || *type_ == sd::STRINGS_METADATA {
                    if data.is_empty() || *data.last().unwrap() != 0 {
                        return Err(AVERROR_EINVAL);
                    }
                    let mut d = 0usize;
                    while d < data.len() {
                        let key_end = data[d..].iter().position(|&b| b == 0).map(|p| d + p);
                        let Some(key_end) = key_end else { break };
                        let key = String::from_utf8_lossy(&data[d..key_end]).into_owned();
                        let val_start = key_end + 1;
                        if val_start >= data.len() {
                            return Err(AVERROR_EINVAL);
                        }
                        let val_end = data[val_start..]
                            .iter()
                            .position(|&b| b == 0)
                            .map(|p| val_start + p)
                            .unwrap_or(data.len());
                        let val = String::from_utf8_lossy(&data[val_start..val_end]).into_owned();
                        put_str(out, &key);
                        put_s(out, -1);
                        put_str(out, &val);
                        d = val_end + 1;
                        count += 1;
                    }
                }
            } else {
                match *type_ {
                    t if t == sd::PALETTE
                        || t == sd::NEW_EXTRADATA
                        || t == sd::MATROSKA_BLOCKADDITIONAL =>
                    {
                        if *type_ == sd::PALETTE {
                            put_str(out, "Palette");
                        } else if *type_ == sd::NEW_EXTRADATA {
                            put_str(out, "Extradata");
                        } else {
                            let v64 = if data.len() >= 8 {
                                i64::from_be_bytes([
                                    data[0], data[1], data[2], data[3], data[4], data[5], data[6],
                                    data[7],
                                ])
                            } else {
                                0
                            };
                            put_str(out, &format!("CodecSpecificSide{v64}"));
                        }
                        put_s(out, -2);
                        put_str(out, "bin");
                        let payload = if *type_ == sd::MATROSKA_BLOCKADDITIONAL && data.len() >= 8 {
                            &data[8..]
                        } else {
                            &data[..]
                        };
                        put_v(out, payload.len() as u64);
                        out.extend_from_slice(payload);
                        count += 1;
                    }
                    t if t == sd::PARAM_CHANGE => {
                        let mut d = 0usize;
                        let mut get_le32 = || -> u32 {
                            if d + 4 <= data.len() {
                                let v = u32::from_le_bytes([
                                    data[d],
                                    data[d + 1],
                                    data[d + 2],
                                    data[d + 3],
                                ]);
                                d += 4;
                                v
                            } else {
                                d = data.len();
                                0
                            }
                        };
                        let flags = get_le32();
                        if flags & sd::PARAM_CHANGE_SAMPLE_RATE != 0 {
                            put_str(out, "SampleRate");
                            put_s(out, i64::from(get_le32() as i32));
                            count += 1;
                        }
                        if flags & sd::PARAM_CHANGE_DIMENSIONS != 0 {
                            put_str(out, "Width");
                            put_s(out, i64::from(get_le32() as i32));
                            put_str(out, "Height");
                            put_s(out, i64::from(get_le32() as i32));
                            count += 2;
                        }
                    }
                    t if t == sd::SKIP_SAMPLES => {
                        let v0 = if data.len() >= 4 {
                            u32::from_le_bytes([data[0], data[1], data[2], data[3]])
                        } else {
                            0
                        };
                        let v1 = if data.len() >= 8 {
                            u32::from_le_bytes([data[4], data[5], data[6], data[7]])
                        } else {
                            0
                        };
                        if v0 != 0 {
                            put_str(out, "SkipStart");
                            put_s(out, i64::from(v0));
                            count += 1;
                        }
                        if v1 != 0 {
                            put_str(out, "SkipEnd");
                            put_s(out, i64::from(v1));
                            count += 1;
                        }
                    }
                    _ => {}
                }
            }
        }
        put_v(out, count);
        Ok(())
    }

    /// `nut_write_packet`.
    fn write_packet_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        w: &mut NutWriter,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let stream_index = pkt.stream_index;
        if stream_index < 0 || stream_index as usize >= self.nut.stream.len() {
            return Err(AVERROR_EINVAL);
        }
        if pkt.pts < 0 {
            return Err(AVERROR_EINVAL);
        }

        let mut data_size = pkt.size() as i32;
        let mut sm_buf: Option<Vec<u8>> = None;
        if !pkt.side_data.is_empty() && self.nut.version > 3 {
            let mut sm = Vec::new();
            self.write_sm_data(&mut sm, pkt, false)?;
            self.write_sm_data(&mut sm, pkt, true)?;
            data_size = data_size.wrapping_add(sm.len() as i32);
            sm_buf = Some(sm);
        }

        let rewrite_shift = 20 + 3 * self.nut.header_count;
        // C shifts by an unbounded amount here; for header_count >= 15 the
        // shift is undefined there, so it is treated as never reached.
        if rewrite_shift < 63 && (1i64 << rewrite_shift) <= w.tell() {
            self.write_headers(ctx, w)?;
        }

        let key_frame = pkt.flags & rustmpeg_util::pkt_flag::KEY != 0;
        let mut store_sp = false;
        if key_frame && self.nut.stream[stream_index as usize].last_flags & flag::KEY as i32 == 0 {
            store_sp = true;
        }
        if i64::from(data_size) + 30 + w.tell()
            >= self.nut.last_syncpoint_pos + i64::from(self.nut.max_distance)
        {
            store_sp = true;
        }

        if store_sp
            && (self.nut.flags & NUT_PIPE == 0
                || self.nut.last_syncpoint_pos == i64::from(i32::MIN))
        {
            self.write_syncpoint(ctx, w, pkt)?;
        }

        let nus_shift = self.nut.stream[stream_index as usize].msb_pts_shift;

        let mut coded_pts = pkt.pts & ((1i64 << nus_shift) - 1);
        {
            let stc = &self.nut.stream[stream_index as usize];
            if NutContext::lsb2full(stc, coded_pts) != pkt.pts {
                coded_pts = pkt.pts + (1i64 << nus_shift);
            }
        }

        let best_header_idx = self.find_best_header_idx(pkt);

        let mut best_length = i32::MAX;
        let mut frame_code: i32 = -1;
        for i in 0..256usize {
            let mut length: i32 = 0;
            let fc = self.nut.frame_code[i];
            let mut flags = u32::from(fc.flags);
            if flags & flag::INVALID != 0 {
                continue;
            }
            let needed_flags =
                self.get_needed_flags(&self.nut.stream[stream_index as usize], fc, pkt);

            if flags & flag::CODED != 0 {
                length += 1;
                flags = needed_flags;
            }
            if (flags & needed_flags) != needed_flags {
                continue;
            }
            if (flags ^ needed_flags) & flag::KEY != 0 {
                continue;
            }
            if flags & flag::STREAM_ID != 0 {
                length += get_v_length(pkt.stream_index as u64);
            }
            if fc.size_mul == 0 {
                // C divides by zero here; skip to stay panic-free.
                continue;
            }
            if data_size % i32::from(fc.size_mul) != i32::from(fc.size_lsb) {
                continue;
            }
            if flags & flag::SIZE_MSB != 0 {
                length += get_v_length((data_size / i32::from(fc.size_mul)) as u64);
            }
            if flags & flag::CHECKSUM != 0 {
                length += 4;
            }
            if flags & flag::CODED_PTS != 0 {
                length += get_v_length(coded_pts as u64);
            }
            if flags & flag::CODED != 0
                && self.nut.header_len[best_header_idx as usize]
                    > self.nut.header_len[fc.header_idx as usize] + 1
            {
                flags |= flag::HEADER_IDX;
            }
            if flags & flag::HEADER_IDX != 0 {
                length += 1 - i32::from(self.nut.header_len[best_header_idx as usize]);
            } else {
                length -= i32::from(self.nut.header_len[fc.header_idx as usize]);
            }
            length *= 4;
            length += i32::from(flags & flag::CODED_PTS == 0);
            length += i32::from(flags & flag::CHECKSUM == 0);
            if length < best_length {
                best_length = length;
                frame_code = i as i32;
            }
        }
        debug_assert!(frame_code != -1);
        if frame_code == -1 {
            return Err(AVERROR_EINVAL);
        }

        let fc = self.nut.frame_code[frame_code as usize];
        let needed_flags = self.get_needed_flags(&self.nut.stream[stream_index as usize], fc, pkt);
        let mut flags = u32::from(fc.flags);
        let mut header_idx = fc.header_idx;

        w.init_checksum(Some(0));
        w.w8(frame_code as u8)?;
        if flags & flag::CODED != 0 {
            w.v(u64::from((flags ^ needed_flags) & !flag::CODED))?;
            flags = needed_flags;
        }
        if flags & flag::STREAM_ID != 0 {
            w.v(stream_index as u64)?;
        }
        if flags & flag::CODED_PTS != 0 {
            w.v(coded_pts as u64)?;
        }
        if flags & flag::SIZE_MSB != 0 {
            w.v((data_size / i32::from(fc.size_mul)) as i64 as u64)?;
        }
        if flags & flag::HEADER_IDX != 0 {
            header_idx = best_header_idx;
            w.v(u64::from(header_idx))?;
        }
        if flags & flag::CHECKSUM != 0 {
            let c = w.get_checksum();
            w.wl32(c)?;
        } else {
            w.get_checksum();
        }
        if flags & flag::SM_DATA != 0 {
            if let Some(sm) = &sm_buf {
                w.write(sm)?;
            }
        }
        let hlen = self.nut.header_len[header_idx as usize] as usize;
        w.write(pkt.data().get(hlen..).unwrap_or(&[]))?;

        {
            let nus = &mut self.nut.stream[stream_index as usize];
            nus.last_flags = flags as i32;
            nus.last_pts = pkt.pts;
        }

        if flags & flag::KEY != 0 && self.nut.flags & NUT_PIPE == 0 {
            let entries = &mut self.nut.stream[stream_index as usize].index_entries;
            crate::nutdec::av_add_index_entry(
                entries,
                64,
                self.nut.last_syncpoint_pos,
                pkt.pts,
                0,
                0,
                AVINDEX_KEYFRAME,
            );
            let sp_count = self.nut.sp_count as usize;
            let kp = &mut self.nut.stream[stream_index as usize].keyframe_pts;
            if sp_count < kp.len() && kp[sp_count] == AV_NOPTS_VALUE {
                kp[sp_count] = pkt.pts;
            }
        }

        let nus_tb = self.nut.stream[stream_index as usize].time_base;
        let need = match self.nut.max_pts_tb {
            None => true,
            Some(tb) => av_compare_ts(self.nut.max_pts, tb, pkt.pts, nus_tb) < 0,
        };
        if need {
            self.nut.max_pts = pkt.pts;
            self.nut.max_pts_tb = Some(nus_tb);
        }

        Ok(())
    }

    /// Syncpoint emission (the `store_sp` block of `nut_write_packet`).
    fn write_syncpoint(
        &mut self,
        _ctx: &mut AVFormatContext,
        w: &mut NutWriter,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let stream_index = pkt.stream_index as usize;
        let nus_tb = self.nut.stream[stream_index].time_base;
        let mut sp_pos: i64 = i64::MAX;

        self.nut.reset_ts(nus_tb, pkt.dts);
        for i in 0..self.nut.stream.len() {
            let dts_tb = rustmpeg_util::av_rescale_rnd(
                pkt.dts,
                i64::from(nus_tb.num) * i64::from(self.nut.stream[i].time_base.den),
                i64::from(nus_tb.den) * i64::from(self.nut.stream[i].time_base.num),
                rustmpeg_util::AvRounding::Down,
            );
            let entries = &self.nut.stream[i].index_entries;
            let index = crate::nutdec::index_search_timestamp(
                entries,
                dts_tb,
                rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD,
            );
            if index >= 0 {
                sp_pos = sp_pos.min(entries[index as usize].pos);
            }
        }

        self.nut.last_syncpoint_pos = w.tell();
        let mut dyn_buf = Vec::new();
        let tb_idx = self.tb_index(nus_tb);
        put_tt(&mut dyn_buf, self.nut.time_base_count, tb_idx, pkt.dts);
        put_v(
            &mut dyn_buf,
            if sp_pos != i64::MAX {
                (self.nut.last_syncpoint_pos.wrapping_sub(sp_pos) >> 4) as u64
            } else {
                0
            },
        );
        if self.nut.flags & NUT_BROADCAST != 0 {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_micros() as i64)
                .unwrap_or(0);
            let val = av_rescale_q(now, rustmpeg_format_core::context::AV_TIME_BASE_Q, nus_tb);
            put_tt(&mut dyn_buf, self.nut.time_base_count, tb_idx, val);
        }
        put_packet(w, &mut dyn_buf, SYNCPOINT_STARTCODE)?;

        if self.nut.write_index {
            self.nut
                .add_sp(self.nut.last_syncpoint_pos as u64, 0, pkt.dts);
            let sp_count = self.nut.sp_count;
            if (1i64 << 60) % i64::from(sp_count) == 0 {
                for s in 0..self.nut.stream.len() {
                    let nus = &mut self.nut.stream[s];
                    nus.keyframe_pts
                        .resize(2 * sp_count as usize, AV_NOPTS_VALUE);
                    let start = if sp_count == 1 { 0 } else { sp_count as usize };
                    for j in start..2 * sp_count as usize {
                        nus.keyframe_pts[j] = AV_NOPTS_VALUE;
                    }
                }
            }
        }
        Ok(())
    }

    fn write_header_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        w: &mut NutWriter,
    ) -> Result<(), i32> {
        self.nut.version = NUT_STABLE_VERSION.max(3 + i32::from(self.options.flags != 0));
        if self.nut.version > 3 && self.options.strict_std_compliance > FF_COMPLIANCE_EXPERIMENTAL {
            return Err(rustmpeg_util::error::AVERROR_EXPERIMENTAL);
        }
        self.nut.flags = self.options.flags;
        self.nut.write_index = self.options.write_index;
        self.nut.stream = vec![crate::nut::StreamContext::new(); ctx.streams.len()];
        self.nut.time_base.clear();
        self.nut.time_base_count = 0;

        for i in 0..ctx.streams.len() {
            // Upstream parses a time base here and then overwrites it below;
            // the call is kept for parity.
            let _ = ff_parse_specific_params(&ctx.streams[i]);
            let time_base = if ctx.streams[i].codecpar.codec_type == AVMEDIA_TYPE_AUDIO
                && ctx.streams[i].codecpar.sample_rate != 0
            {
                AVRational::new(1, ctx.streams[i].codecpar.sample_rate)
            } else {
                Self::choose_timebase(ctx.streams[i].time_base, 48000)
            };
            if time_base.num <= 0 || time_base.den <= 0 {
                // C divides by time_base.num below (0/0 stream time base is
                // caller error); reported instead of crashing.
                return Err(AVERROR_EINVAL);
            }
            set_pts_info(&mut ctx.streams[i], 64, time_base.num, time_base.den);

            let mut j = 0usize;
            while j < self.nut.time_base.len() {
                if self.nut.time_base[j] == time_base {
                    break;
                }
                j += 1;
            }
            if j == self.nut.time_base.len() {
                self.nut.time_base.push(time_base);
            }
            self.nut.stream[i].time_base = time_base;
            self.nut.stream[i].time_base_id = j;
            if j as u32 == self.nut.time_base_count {
                self.nut.time_base_count += 1;
            }

            self.nut.stream[i].msb_pts_shift =
                if 1000i64 * i64::from(time_base.num) >= i64::from(time_base.den) {
                    7
                } else {
                    14
                };
            self.nut.stream[i].max_pts_distance = time_base.den.max(time_base.num) / time_base.num;
        }

        for i in 0..self.chapters.len() {
            let tb = self.chapters[i].time_base;
            let mut j = 0usize;
            while j < self.nut.time_base.len() {
                if self.nut.time_base[j] == tb {
                    break;
                }
                j += 1;
            }
            if j == self.nut.time_base.len() {
                self.nut.time_base.push(tb);
            }
            if j as u32 == self.nut.time_base_count {
                self.nut.time_base_count += 1;
            }
        }

        self.nut.max_distance = MAX_DISTANCE;
        self.build_elision_headers();
        self.build_frame_code(ctx);
        debug_assert_eq!(
            self.nut.frame_code[b'N' as usize].flags as u32,
            flag::INVALID
        );

        w.write(&ID_STRING[..ID_STRING.len() - 1])?; // strlen(ID_STRING)
        w.w8(0)?;
        self.write_headers(ctx, w)?;
        self.started = true;
        Ok(())
    }
}

impl rustmpeg_format_core::context::OutputFormat for NutMuxer {
    fn name(&self) -> &'static str {
        "nut"
    }

    fn long_name(&self) -> &'static str {
        "NUT"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let mut w = NutWriter::new(io);
        self.write_header_impl(ctx, &mut w)
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if !self.started {
            return Err(AVERROR_EINVAL);
        }
        let mut w = NutWriter::new(io);
        self.write_packet_impl(ctx, &mut w, pkt)
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if !self.started {
            return Err(AVERROR_EINVAL);
        }
        let mut w = NutWriter::new(io);
        while self.nut.header_count < 3 {
            self.write_headers(ctx, &mut w)?;
        }
        if self.nut.sp_count == 0 {
            return Ok(());
        }
        let mut dyn_buf = Vec::new();
        self.write_index(&mut dyn_buf);
        put_packet(&mut w, &mut dyn_buf, INDEX_STARTCODE)?;
        w.flush()
    }
}
