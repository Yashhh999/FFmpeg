//! `rustmpeg-format-core` â€” libavformat core: contexts, AVIO, and the
//! demuxer/muxer trait + registry surface. Concrete containers live in
//! the sharded `rustmpeg-formats-*` crates.

#![forbid(unsafe_code)]

pub mod avio;
pub mod context;

pub use avio::{AvioRead, AvioWrite, FileIo, MemoryIo, AVSEEK_FLAG_ANY, AVSEEK_FLAG_BACKWARD, AVSEEK_FLAG_BYTE};
pub use context::{
    disposition, flags, probe_score, AVFormatContext, AVStream, AV_TIME_BASE, AV_TIME_BASE_Q,
    DemuxerRegistry, InputFormat, OutputFormat,
};
