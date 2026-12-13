//! WAV demuxer & muxer — ports of `libavformat/wavdec.c`, `wavenc.c`,
//! `riffdec.c` (`ff_get_wav_header`), `riffenc.c` (`ff_put_wav_header`).
//!
//! Scope: RIFF/RIFX/RF64(input ds64)/BW64 headers, fmt / fmt-extensible /
//! fact / data chunks, PCM + ADPCM-tag mapping via the verbatim tag table.
//! bext/peak/SMV/XMA2 decode paths are recognized-but-skipped streaming
//! chunks (matches upstream's skip behavior for unknown chunks).

#![forbid(unsafe_code)]

pub mod demux;
pub mod mux;
pub mod wav_tags;

pub use demux::WavDemuxer;
pub use mux::WavMuxer;
