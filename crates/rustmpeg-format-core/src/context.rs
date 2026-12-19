//! `AVStream` / `AVFormatContext` / demuxer-muxer traits (libavformat core).

use crate::avio::{AvioRead, AvioWrite};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_util::{av_rescale_q, AVRational, AV_NOPTS_VALUE, AVPacket};

/// `AV_TIME_BASE` (microsecond timebase) + `AV_TIME_BASE_Q`.
pub const AV_TIME_BASE: i64 = 1_000_000;
pub const AV_TIME_BASE_Q: AVRational = AVRational { num: 1, den: 1_000_000 };

/// Stream dispositions (`AV_DISPOSITION_*`).
pub mod disposition {
    pub const DEFAULT: i32 = 0x0001;
    pub const DUB: i32 = 0x0002;
    pub const ORIGINAL: i32 = 0x0004;
    pub const COMMENT: i32 = 0x0008;
    pub const LYRICS: i32 = 0x0010;
    pub const KARAOKE: i32 = 0x0020;
    pub const FORCED: i32 = 0x0040;
    pub const HEARING_IMPAIRED: i32 = 0x0080;
    pub const VISUAL_IMPAIRED: i32 = 0x0100;
    pub const CLEAN_EFFECTS: i32 = 0x0200;
    pub const ATTACHED_PIC: i32 = 0x0400;
    pub const TIMED_THUMBNAILS: i32 = 0x0800;
    pub const CAPTIONS: i32 = 0x10000;
    pub const DESCRIPTIONS: i32 = 0x20000;
    pub const METADATA: i32 = 0x40000;
    pub const DEPENDENT: i32 = 0x80000;
    pub const STILL_IMAGE: i32 = 0x100000;
    pub const MULTILAYER: i32 = 0x200000;
    /// Historical alias for [`MULTILAYER`].
    pub const MULTIPLE: i32 = MULTILAYER;
}

/// `AVStream`.
#[derive(Debug, Clone)]
pub struct AVStream {
    pub index: i32,
    /// Format-specific stream id.
    pub id: i32,
    pub codecpar: AVCodecParameters,
    pub time_base: AVRational,
    pub start_time: i64,
    pub duration: i64,
    pub nb_frames: i64,
    pub disposition: i32,
    pub sample_aspect_ratio: AVRational,
    pub avg_frame_rate: AVRational,
    pub r_frame_rate: AVRational,
    /// Metadata key/value pairs (AVDictionary analogue).
    pub metadata: Vec<(String, String)>,
    priv_data: Vec<u8>,
}

impl AVStream {
    #[must_use]
    pub fn new(index: i32) -> Self {
        Self {
            index,
            id: index,
            codecpar: AVCodecParameters::default(),
            time_base: AVRational::new(0, 1),
            start_time: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            nb_frames: 0,
            disposition: 0,
            sample_aspect_ratio: AVRational::new(0, 1),
            avg_frame_rate: AVRational::new(0, 1),
            r_frame_rate: AVRational::new(0, 1),
            metadata: Vec::new(),
            priv_data: Vec::new(),
        }
    }

    /// Stream duration in AV_TIME_BASE units (NOPTS if unknown).
    pub fn duration_timebase(&self) -> i64 {
        if self.duration == AV_NOPTS_VALUE {
            AV_NOPTS_VALUE
        } else {
            av_rescale_q(self.duration, self.time_base, AV_TIME_BASE_Q)
        }
    }

    /// Start time in AV_TIME_BASE units.
    pub fn start_time_timebase(&self) -> i64 {
        if self.start_time == AV_NOPTS_VALUE {
            AV_NOPTS_VALUE
        } else {
            av_rescale_q(self.start_time, self.time_base, AV_TIME_BASE_Q)
        }
    }
}

/// `AVFormatContext` (demux side view + mux fields).
#[derive(Debug)]
pub struct AVFormatContext {
    pub url: String,
    pub streams: Vec<AVStream>,
    /// In AV_TIME_BASE units (deduced; AV_NOPTS_VALUE unknown).
    pub start_time: i64,
    pub duration: i64,
    pub bit_rate: i64,
    pub flags: i32,
    /// Format name (upstream `iformat->name` / `oformat->name`).
    pub format_name: String,
    /// Long name (upstream `iformat->long_name`).
    pub format_long_name: String,
}

/// `AVFMT_FLAG_*`.
pub mod flags {
    pub const GENPTS: i32 = 0x0001;
    pub const IGNIDX: i32 = 0x0002;
    pub const NONBLOCK: i32 = 0x0004;
    pub const IGNDTS: i32 = 0x0008;
    pub const NOFILLIN: i32 = 0x0010;
    pub const NOPARSE: i32 = 0x0020;
    pub const NOBUFFER: i32 = 0x0040;
    pub const CUSTOM_IO: i32 = 0x0080;
    pub const DISCARD_CORRUPT: i32 = 0x0100;
    pub const FLUSH_PACKETS: i32 = 0x0200;
    pub const BITEXACT: i32 = 0x0400;
    pub const SORT_DTS: i32 = 0x10000;
    pub const FAST_SEEK: i32 = 0x80000;
    pub const AUTO_BSF: i32 = 0x200000;
    /// Historical alias for [`GENPTS`] (was wrongly `0x0080` = `CUSTOM_IO`).
    pub const AUTOGENPTS: i32 = GENPTS;
}

impl AVFormatContext {
    #[must_use]
    pub fn new(url: &str) -> Self {
        Self {
            url: url.to_string(),
            streams: Vec::new(),
            start_time: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            bit_rate: 0,
            flags: 0,
            format_name: String::new(),
            format_long_name: String::new(),
        }
    }

    pub fn new_stream(&mut self) -> &mut AVStream {
        let idx = self.streams.len() as i32;
        self.streams.push(AVStream::new(idx));
        self.streams.last_mut().unwrap()
    }

    /// `avformat_find_stream_info` deduction analogue for start/duration:
    /// min stream start, max end (when stream data present).
    pub fn deduce_timing(&mut self) {
        let mut start: Option<i64> = None;
        let mut end: Option<i64> = None;
        for st in &self.streams {
            if st.start_time != AV_NOPTS_VALUE {
                let t = st.start_time_timebase();
                start = Some(start.map_or(t, |s: i64| s.min(t)));
            }
            if st.duration != AV_NOPTS_VALUE && st.start_time != AV_NOPTS_VALUE {
                let e = st.start_time_timebase() + st.duration_timebase();
                end = Some(end.map_or(e, |v: i64| v.max(e)));
            }
        }
        self.start_time = start.unwrap_or(AV_NOPTS_VALUE);
        self.duration = match (start, end) {
            (Some(s), Some(e)) => e - s,
            _ => AV_NOPTS_VALUE,
        };
    }
}

/// Demuxer trait (input format).
pub trait InputFormat {
    /// Probe score for leading bytes (0..=100-ish; >= AVPROBE_SCORE_MAX/2 wins, mirroring upstream heuristics).
    fn probe(&self, data: &[u8]) -> i32;
    fn name(&self) -> &'static str;
    fn long_name(&self) -> &'static str;
    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32>;
    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32>;
    fn read_seek(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioRead, _ts: i64, _by_bytes: bool) -> Result<(), i32> {
        Err(-22)
    }
    fn read_trailer(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        Ok(())
    }
}

/// Muxer trait (output format).
pub trait OutputFormat {
    fn name(&self) -> &'static str;
    fn long_name(&self) -> &'static str;
    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32>;
    fn write_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32>;
    fn write_trailer(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32>;
}

/// Probe scores (avformat.h).
pub mod probe_score {
    pub const MAX: i32 = 100;
    pub const DEFAULT: i32 = 50;
    pub const MIN: i32 = 0;
}

/// Demuxer registry (first winning probe â‰¥ threshold wins; upstream sorts
/// by score desc then registration order).
pub struct DemuxerRegistry {
    formats: Vec<Box<dyn InputFormat + Send>>,
}

impl DemuxerRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self { formats: Vec::new() }
    }

    pub fn register(&mut self, fmt: Box<dyn InputFormat + Send>) {
        self.formats.push(fmt);
    }

    /// `avformat_find_demuxer` by name.
    pub fn find_by_name(&self, name: &str) -> Option<usize> {
        self.formats.iter().position(|f| f.name() == name)
    }

    /// Probe all formats; returns (index, score) of the best match, or None.
    pub fn probe(&self, data: &[u8]) -> Option<(usize, i32)> {
        let mut best: Option<(usize, i32)> = None;
        for (i, f) in self.formats.iter().enumerate() {
            let s = f.probe(data);
            if best.map_or(true, |(_, bs)| s > bs) {
                best = Some((i, s));
            }
        }
        best.filter(|&(_, s)| s > 0)
    }

    pub fn format_mut<'a>(&'a mut self, idx: usize) -> Option<&'a mut (dyn InputFormat + Send + 'a)> {
        match self.formats.get_mut(idx) {
            Some(b) => Some(&mut **b),
            None => None,
        }
    }
}

impl Default for DemuxerRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::*;
    use rustmpeg_util::AVRational;

    #[test]
    fn timing_deduction() {
        let mut ctx = AVFormatContext::new("test.wav");
        {
            let st = ctx.new_stream();
            st.time_base = AVRational::new(1, 48000);
            st.start_time = 0;
            st.duration = 48000; // 1s
            st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
        }
        {
            let st = ctx.new_stream();
            st.time_base = AVRational::new(1, 90000);
            st.start_time = 45000; // 0.5s
            st.duration = 90000; // 1s -> ends 1.5s
        }
        ctx.deduce_timing();
        assert_eq!(ctx.start_time, 0);
        assert_eq!(ctx.duration, 1_500_000);
    }

    #[test]
    fn timebase_constants() {
        assert_eq!(AV_TIME_BASE, 1_000_000);
        assert_eq!(AV_TIME_BASE_Q, AVRational::new(1, 1_000_000));
    }
}
