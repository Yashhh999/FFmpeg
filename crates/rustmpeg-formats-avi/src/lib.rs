//! AVI demuxer & muxer — ports of `libavformat/avidec.c`, `avienc.c`,
//! `riffdec.c` (`ff_get_bmp_header` / `ff_get_wav_header` core paths) and
//! `riffenc.c` (`ff_put_bmp_header` / `ff_put_wav_header` core paths).
//!
//! Scope: single-RIFF `RIFF`/`AVI ` files (plus the other probe headers
//! upstream accepts), `hdrl` (`avih` + per-stream `strl`/`strh`/`strf`),
//! `movi` chunks (`00dc`/`00db` video, `01wb` audio, `rec ` lists),
//! `idx1` index (with a sequential `movi` scan fallback when absent),
//! video fourcc -> codec mapping via a BMP tag table subset, and audio
//! WAVEFORMATEX parsing via a WAV tag subset. The muxer writes
//! `hdrl`+`movi`+`idx1` for rawvideo (BI_RGB BITMAPINFOHEADER) and
//! PCM-family audio; because `AvioWrite` has no seek, final sizes and
//! counters are patched into the finished buffer by
//! [`mux::finish_buffer`] (same pattern as the MP4 muxer).

#![forbid(unsafe_code)]

pub mod demux;
pub mod mux;

pub use demux::AviDemuxer;
pub use mux::{AviMuxer, finish_buffer};
