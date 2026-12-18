//! `libavformat/mov_esds.c` (FFmpeg release/9.1) literal port: MPEG-4
//! elementary stream descriptor (`esds`) parsing for MOV/MP4.
//!
//! Workspace mapping: `AVFormatContext *fc` + `AVStream *` is represented by
//! the target `&mut AVCodecParameters` (the C function only uses
//! `fc->streams[fc->nb_streams-1]->codecpar`; the `nb_streams < 1` guard is
//! the caller's responsibility).

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::aviobuf::AVIOContext;

use crate::isom::{
    ff_mp4_parse_es_descr, ff_mp4_read_dec_config_descr, ff_mp4_read_descr, MP4DecConfigDescrTag,
    MP4ESDescrTag,
};

/// `ff_mov_read_esds(AVFormatContext *fc, AVIOContext *pb)`.
pub fn ff_mov_read_esds(pb: &mut AVIOContext, st: &mut AVCodecParameters) -> i32 {
    let mut tag = 0i32;
    let mut ret = 0i32;

    pb.avio_rb32(); /* version + flags */
    ff_mp4_read_descr(pb, &mut tag);
    if tag == MP4ESDescrTag {
        ff_mp4_parse_es_descr(pb, None);
    } else {
        pb.avio_rb16(); /* ID */
    }

    ff_mp4_read_descr(pb, &mut tag);
    if tag == MP4DecConfigDescrTag {
        ret = ff_mp4_read_dec_config_descr(pb, st);
    }

    ret
}
