//! FLAC container — port of `libavformat/flacdec.c` (demux),
//! `libavformat/flacenc.c` + `flacenc_header.c` (mux) and
//! `libavformat/flac_picture.c` (METADATA_BLOCK_PICTURE).
//!
//! * [`demux`]: `fLaC` marker, metadata blocks, frame walking.
//! * [`mux`]: STREAMINFO/VORBIS_COMMENT/PADDING/PICTURE header emission,
//!   packet queueing for attached pictures, trailer STREAMINFO rewrite.
//! * [`picture`]: picture-block parser into an attached-pic stream.

#![forbid(unsafe_code)]

mod dict;

pub mod demux;
pub mod mux;
pub mod picture;

pub use demux::{frame_len, parse_streaminfo_body, FlacDemuxer, FlacStreamInfo};
pub use mux::{
    flac_is_native_layout, streaminfo_body, write_streaminfo, AvioWriteSeek, FlacMuxer, SeekPoint,
    AV_PKT_DATA_NEW_EXTRADATA, FLAC_STREAMINFO_SIZE, LIBAVFORMAT_IDENT,
};
pub use picture::{
    parse_picture, parse_picture_payload, parse_picture_with_options, FlacPicture,
    PictureParseOptions, ID3V2_MIME_TAGS, ID3V2_PICTURE_TYPES, PNGSIG,
};

#[cfg(test)]
mod tests {
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::OutputFormat;

    use super::*;

    #[test]
    fn mux_header_roundtrip_probe() {
        let mut ctx = rustmpeg_format_core::context::AVFormatContext::new("t.flac");
        let st = ctx.new_stream();
        st.codecpar.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_FLAC;
        st.codecpar.codec_type = rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO;
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 2;
        st.codecpar.bits_per_raw_sample = 16;
        st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_S16P;
        let mut mux = FlacMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let b = io.as_bytes();
        assert_eq!(&b[0..4], b"fLaC");
        assert_eq!(FlacDemuxer::probe_bytes(b), 100);
        let info = parse_streaminfo_body(&b[8..42]).unwrap();
        assert_eq!((info.sample_rate, info.channels, info.bps), (44100, 2, 16));
    }
}
