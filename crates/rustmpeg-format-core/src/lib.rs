//! `rustmpeg-format-core` â€” libavformat core: contexts, AVIO, and the
//! demuxer/muxer trait + registry surface. Concrete containers live in
//! the sharded `rustmpeg-formats-*` crates.

#![forbid(unsafe_code)]

pub mod avio;
pub mod aviobuf;
pub mod avlanguage;
pub mod context;
pub mod demux;
mod errno;
pub mod format;
pub mod metadata;
pub mod mux;
pub mod options;
pub mod protocols;
pub mod replaygain;
pub mod seek;
pub mod urldecode;
pub mod url;
pub mod utils;

pub use avio::{
    AVIO_FLAG_DIRECT, AVIO_FLAG_NONBLOCK, AVIO_FLAG_READ, AVIO_FLAG_READ_WRITE, AVIO_FLAG_WRITE,
    AVIO_SEEKABLE_NORMAL, AVIO_SEEKABLE_TIME, AVSEEK_FLAG_ANY, AVSEEK_FLAG_BACKWARD,
    AVSEEK_FLAG_BYTE, AVSEEK_FLAG_FRAME, AVSEEK_FORCE, AVSEEK_SIZE, AvioRead, AvioWrite, FileIo,
    MemoryIo, URL_PROTOCOL_FLAG_NESTED_SCHEME, URL_PROTOCOL_FLAG_NETWORK,
};
pub use aviobuf::{
    AV_INPUT_BUFFER_PADDING_SIZE, AVIOContext, AVIODataMarkerType, DynBuffer, IO_BUFFER_SIZE,
    NETWORK_IO_BUFFER_SIZE, ReadPacketFn, SHORT_SEEK_THRESHOLD, SeekFn, UpdateChecksumFn,
    WriteDataTypeFn, WritePacketFn, avio_close_dyn_buf, avio_context_free, avio_get_dyn_buf,
    avio_open_dyn_buf, ff_crc04C11DB7_update, ff_crcA001_update, ff_crcEDB88320_update,
    ffio_close_null_buf, ffio_free_dyn_buf, ffio_open_dyn_packet_buf, ffio_open_null_buf,
    ffio_reset_dyn_buf,
};
pub use context::{
    AV_TIME_BASE, AV_TIME_BASE_Q, AVFormatContext, AVStream, DemuxerRegistry, InputFormat,
    OutputFormat, disposition, flags, probe_score,
};
pub use url::{
    AVIOInterruptCB, FILE_PROTOCOL, MEM_PROTOCOL, URLContext, URLPrivData, URLProtocol,
    UrlProtocolRegistry, avio_check, avio_close, avio_closep, avio_find_protocol_name, avio_open,
    avio_open2, ffio_fdopen, ffio_open_whitelist, ffurl_alloc, ffurl_close, ffurl_closep,
    ffurl_connect, ffurl_get_short_seek, ffurl_open_whitelist, ffurl_read_complete, ffurl_read2,
    ffurl_seek2, ffurl_size, ffurl_write2,
};
