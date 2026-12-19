//! `rustmpeg-cli` library surface (parser + WAV transcode used by the
//! `ffmpeg` binary; `ffprobe` lands with formats wave).

pub mod opts;
pub mod cmdutils;
pub mod ffmpeg_opt;
pub mod opt_common;
pub mod transcode;
pub mod mediatrans;
pub mod videotrans;
pub mod ffmpeg_enc;
pub mod ffmpeg_filter;
pub mod ffmpeg_demux;
pub mod ffmpeg_mux_init;
pub mod ffmpeg_mux;
pub mod ffmpeg;

pub use opts::{parse_commandline, ParseOutcome, ParsedCommand, parse_duration_us};

pub use rustmpeg_filter as filter_graph;
