//! WebM Chunk muxer - literal port of `libavformat/webm_chunk.c`
//! (FFmpeg release/9.1).
//!
//! Writes a WebM header file (`-header`) followed by one file per chunk
//! (`<url template with %d>`): a header chunk, then data chunks where each
//! chunk is a DASH segment (one Cluster for video, `chunk_duration`-limited
//! Clusters for audio).
//!
//! Ported: `WebMChunkContext` and its AVOptions (`chunk_start_index`,
//! `header`, `audio_chunk_duration`, `method`, all with upstream defaults),
//! `webm_chunk_init`, `get_chunk_filename`, `webm_chunk_write_header`,
//! `chunk_start`, `chunk_end`, `webm_chunk_write_packet`,
//! `webm_chunk_write_trailer`, `webm_chunk_deinit`.
//!
//! Mapping notes:
//! * The inner `ff_webm_muxer` is the crate's [`MatroskaMuxer`] configured
//!   like upstream's `avformat_init_output` options `dash=1`,
//!   `cluster_time_limit=chunk_duration`, `live=1` (WebM DocType, live
//!   header without SeekHead/Duration, buffered Clusters with a final size,
//!   audio packet cache and DASH cluster splitting). Its EBML layout is not
//!   a full `matroskaenc.c` port, so chunk *bytes* are not byte-identical to
//!   the oracle (the chunking semantics are; see the oracle test).
//! * `AVFormatContext::io_open` is the [`ChunkIo`] callback: the muxer opens
//!   every header/chunk file through it. `AVIO_FLAG_WRITE` is implied.
//! * `avio_open_dyn_buf`/`avio_close_dyn_buf` is a [`MemoryIo`] buffer.
//! * `avpriv_set_pts_info(ost, ...)` / `lowest_ts_allowed` /
//!   `avoid_negative_ts` bookkeeping has no counterpart in the local
//!   context model; packet time bases are used as they arrive.

use crate::mux::MatroskaMuxer;
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::{AvioWrite, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, OutputFormat};
use rustmpeg_format_core::utils::ff_bprint_get_frame_filename;
use rustmpeg_util::bprint::{AV_BPRINT_SIZE_UNLIMITED, AVBPrint};
use rustmpeg_util::error::averror;
use rustmpeg_util::{AV_NOPTS_VALUE, AVPacket, AVRational, av_rescale_q};

const EINVAL: i32 = 22;

/// `AVDictionary *options` handed to `io_open` by the chunk muxer: only the
/// HTTP `method` can be set upstream.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ChunkIoOptions {
    /// `method` option value.
    pub method: Option<String>,
}

/// `AVFormatContext::io_open()` for the chunk muxer: open `url` for writing
/// and return an [`AvioWrite`] for it.
pub trait ChunkIo {
    /// Open `url` (`AVIO_FLAG_WRITE`).
    fn open(&mut self, url: &str, options: &ChunkIoOptions) -> Result<Box<dyn AvioWrite>, i32>;
}

/// File-backed [`ChunkIo`]: creates/truncates the path in `url`.
#[derive(Debug, Default)]
pub struct FileChunkIo;

impl ChunkIo for FileChunkIo {
    fn open(&mut self, url: &str, _options: &ChunkIoOptions) -> Result<Box<dyn AvioWrite>, i32> {
        let file =
            std::fs::File::create(url).map_err(|e| averror(e.raw_os_error().unwrap_or(5)))?;
        Ok(Box::new(FileWriter { file }))
    }
}

struct FileWriter {
    file: std::fs::File,
}

impl AvioWrite for FileWriter {
    fn avio_write(&mut self, data: &[u8]) -> Result<usize, i32> {
        use std::io::Write as _;
        self.file.write_all(data).map_err(|_| -5)?;
        Ok(data.len())
    }

    fn avio_flush(&mut self) -> Result<(), i32> {
        use std::io::Write as _;
        self.file.flush().map_err(|_| -5)
    }

    fn avio_tell(&mut self) -> i64 {
        use std::io::Seek as _;
        self.file.stream_position().map(|p| p as i64).unwrap_or(-1)
    }
}

/// In-memory [`ChunkIo`] for tests: every opened URL is captured and can be
/// read back with [`MemoryChunkIo::get`].
#[derive(Debug, Default, Clone)]
pub struct MemoryChunkIo {
    files: std::rc::Rc<std::cell::RefCell<std::collections::BTreeMap<String, Vec<u8>>>>,
}

impl MemoryChunkIo {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Contents of an opened file, if it was written.
    #[must_use]
    pub fn get(&self, url: &str) -> Option<Vec<u8>> {
        self.files.borrow().get(url).cloned()
    }

    /// Names in insertion order (BTreeMap = lexicographic).
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.files.borrow().keys().cloned().collect()
    }
}

impl ChunkIo for MemoryChunkIo {
    fn open(&mut self, url: &str, _options: &ChunkIoOptions) -> Result<Box<dyn AvioWrite>, i32> {
        self.files.borrow_mut().entry(url.to_string()).or_default();
        Ok(Box::new(MemoryChunkWriter {
            files: self.files.clone(),
            url: url.to_string(),
            buf: Vec::new(),
        }))
    }
}

struct MemoryChunkWriter {
    files: std::rc::Rc<std::cell::RefCell<std::collections::BTreeMap<String, Vec<u8>>>>,
    url: String,
    buf: Vec<u8>,
}

impl MemoryChunkWriter {
    fn commit(&mut self) {
        if self.buf.is_empty() {
            return;
        }
        if let Some(entry) = self.files.borrow_mut().get_mut(&self.url) {
            entry.extend_from_slice(&self.buf);
        }
        self.buf.clear();
    }
}

impl AvioWrite for MemoryChunkWriter {
    fn avio_write(&mut self, data: &[u8]) -> Result<usize, i32> {
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn avio_flush(&mut self) -> Result<(), i32> {
        self.commit();
        Ok(())
    }

    fn avio_tell(&mut self) -> i64 {
        (self.buf.len() + self.files.borrow().get(&self.url).map_or(0, Vec::len)) as i64
    }
}

impl Drop for MemoryChunkWriter {
    fn drop(&mut self) {
        self.commit();
    }
}

/// WebM Chunk muxer (`WebMChunkContext` + inner WebM muxer).
pub struct WebmChunkMuxer {
    /// `header` option: filename of the initialization chunk.
    pub header_filename: Option<String>,
    /// `audio_chunk_duration` option (milliseconds, default 5000).
    pub chunk_duration: i32,
    /// `chunk_start_index` option (default 0).
    pub chunk_index: i32,
    /// `method` option: HTTP method passed to `io_open`.
    pub http_method: Option<String>,
    /// `s->io_open` callback.
    pub io: Box<dyn ChunkIo>,
    duration_written: u64,
    prev_pts: i64,
    header_written: bool,
    inner: MatroskaMuxer,
    inner_ctx: AVFormatContext,
    chunk_buf: Option<MemoryIo>,
    initialized: bool,
}

impl std::fmt::Debug for WebmChunkMuxer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WebmChunkMuxer")
            .field("header_filename", &self.header_filename)
            .field("chunk_duration", &self.chunk_duration)
            .field("chunk_index", &self.chunk_index)
            .field("http_method", &self.http_method)
            .field("duration_written", &self.duration_written)
            .field("prev_pts", &self.prev_pts)
            .field("header_written", &self.header_written)
            .finish_non_exhaustive()
    }
}

impl WebmChunkMuxer {
    #[must_use]
    pub fn new(io: Box<dyn ChunkIo>) -> Self {
        Self {
            header_filename: None,
            chunk_duration: 5000,
            chunk_index: 0,
            http_method: None,
            io,
            duration_written: 0,
            prev_pts: AV_NOPTS_VALUE,
            header_written: false,
            inner: MatroskaMuxer::new(),
            inner_ctx: AVFormatContext::new(""),
            chunk_buf: None,
            initialized: false,
        }
    }

    fn io_options(&self) -> ChunkIoOptions {
        ChunkIoOptions {
            method: self.http_method.clone(),
        }
    }

    /// `webm_chunk_init()`: validate, open the header chunk and initialize the
    /// inner WebM muxer (`dash`, `cluster_time_limit`, `live`).
    fn init(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        // DASH Streams can only have one track per file.
        if ctx.streams.len() != 1 {
            return Err(averror(EINVAL));
        }
        let Some(header_filename) = self.header_filename.take() else {
            return Err(averror(EINVAL));
        };
        self.prev_pts = AV_NOPTS_VALUE;

        self.inner = MatroskaMuxer::new();
        self.inner.set_webm(true);
        self.inner.set_dash(true);
        self.inner.set_live(true);
        self.inner
            .set_cluster_time_limit(i64::from(self.chunk_duration));

        // ff_stream_clone(oc, ost): the inner context gets one stream.
        self.inner_ctx = AVFormatContext::new(&header_filename);
        let ost = &ctx.streams[0];
        let mut st = AVStream::new(0);
        st.id = ost.id;
        st.codecpar = ost.codecpar.clone();
        st.time_base = ost.time_base;
        st.metadata.clone_from(&ost.metadata);
        self.inner_ctx.streams.push(st);

        let options = self.io_options();
        let mut pb = self.io.open(&header_filename, &options)?;
        self.inner.write_header(&mut self.inner_ctx, &mut *pb)?;
        pb.avio_flush()?;
        drop(pb);
        self.initialized = true;
        Ok(())
    }

    /// `get_chunk_filename()`: expand the `%d` of the muxer URL with
    /// `chunk_index - 1`.
    fn get_chunk_filename(&self, ctx: &AVFormatContext) -> Result<String, i32> {
        let mut bp = AVBPrint::default();
        bp.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
        let ret =
            ff_bprint_get_frame_filename(&mut bp, &ctx.url, i64::from(self.chunk_index - 1), 0);
        if ret < 0 {
            return Err(ret);
        }
        Ok(String::from_utf8_lossy(bp.as_bytes()).into_owned())
    }

    /// `chunk_start()`: `avio_open_dyn_buf` + index increment.
    fn chunk_start(&mut self) {
        self.chunk_buf = Some(MemoryIo::new_writable());
        self.chunk_index += 1;
    }

    /// `chunk_end()`: optionally flush the inner cluster, close the dynamic
    /// buffer and write it to the expanded chunk filename.
    fn chunk_end(&mut self, ctx: &AVFormatContext, flush: bool) -> Result<(), i32> {
        let Some(mut buf) = self.chunk_buf.take() else {
            return Ok(());
        };
        if flush {
            // Flush the cluster in the WebM muxer.
            self.inner.flush_cluster(&mut buf)?;
        }
        let buffer = buf.into_bytes();
        let filename = self.get_chunk_filename(ctx)?;
        let options = self.io_options();
        let mut pb = self.io.open(&filename, &options)?;
        pb.avio_write(&buffer)?;
        pb.avio_flush()?;
        drop(pb);
        Ok(())
    }

    fn write_packet_inner(&mut self, ctx: &AVFormatContext, pkt: &AVPacket) -> Result<(), i32> {
        let st = &ctx.streams[pkt.stream_index.max(0) as usize];
        let codec_type = st.codecpar.codec_type;
        if codec_type == AVMEDIA_TYPE_AUDIO {
            if self.prev_pts != AV_NOPTS_VALUE {
                let d = av_rescale_q(
                    pkt.pts - self.prev_pts,
                    st.time_base,
                    AVRational::new(1, 1000),
                );
                self.duration_written = self.duration_written.wrapping_add(d as u64);
            }
            self.prev_pts = pkt.pts;
        }

        // New chunk on every video keyframe, on audio chunk duration, or when
        // no chunk is open.
        if self.chunk_buf.is_none()
            || (codec_type == AVMEDIA_TYPE_VIDEO && pkt.flags & rustmpeg_util::pkt_flag::KEY != 0)
            || (codec_type == AVMEDIA_TYPE_AUDIO
                && self.duration_written >= self.chunk_duration as u64)
        {
            self.duration_written = 0;
            self.chunk_end(ctx, true)?;
            self.chunk_start();
        }

        let buf = self.chunk_buf.as_mut().expect("chunk opened above");
        self.inner.write_packet(&mut self.inner_ctx, buf, pkt)
    }
}

impl OutputFormat for WebmChunkMuxer {
    fn name(&self) -> &'static str {
        "webm_chunk"
    }

    fn long_name(&self) -> &'static str {
        "WebM Chunk Muxer"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // webm_chunk_init() runs before write_header upstream; both happen
        // here because the Rust muxer is constructed before the context.
        if !self.initialized {
            self.init(ctx)?;
        }
        // Copy the timing info back to the original stream so the packet
        // timestamps are directly usable: our inner muxer keeps the caller's
        // time base, so the assignment is the identity.
        ctx.streams[0].time_base = self.inner_ctx.streams[0].time_base;
        self.header_written = true;
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if !self.initialized {
            return Err(averror(EINVAL));
        }
        self.write_packet_inner(ctx, pkt)
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if self.chunk_buf.is_none() {
            self.chunk_start();
        }
        let mut buf = self.chunk_buf.take().expect("chunk started");
        self.inner.write_trailer(&mut self.inner_ctx, &mut buf)?;
        self.chunk_buf = Some(buf);
        self.chunk_end(ctx, false)
    }
}

impl WebmChunkMuxer {
    /// `webm_chunk_deinit()`: release the inner context / dynamic buffer.
    /// Rust drops the fields; this keeps the explicit upstream call shape.
    pub fn deinit(&mut self) {
        self.chunk_buf = None;
        self.inner_ctx.streams.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_filename_expansion_uses_index_minus_one() {
        let mut m = WebmChunkMuxer::new(Box::new(MemoryChunkIo::new()));
        m.chunk_index = 1;
        let ctx = AVFormatContext::new("chunk_%03d.chk");
        assert_eq!(m.get_chunk_filename(&ctx), Ok("chunk_000.chk".to_string()));
        m.chunk_index = 4;
        assert_eq!(m.get_chunk_filename(&ctx), Ok("chunk_003.chk".to_string()));
    }

    #[test]
    fn chunk_filename_without_percent_d_fails() {
        let m = WebmChunkMuxer::new(Box::new(MemoryChunkIo::new()));
        let ctx = AVFormatContext::new("plain.chk");
        assert_eq!(m.get_chunk_filename(&ctx), Err(averror(EINVAL)));
    }
}
