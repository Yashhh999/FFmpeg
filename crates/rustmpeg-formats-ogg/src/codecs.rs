//! Ogg codec registry and per-codec dispatch (`struct ogg_codec`).

use rustmpeg_format_core::context::AVFormatContext;

use crate::demux::OggDemuxer;
use crate::opus::OpusPrivate;
use crate::speex::SpeexPrivate;
use crate::theora::TheoraParams;
use crate::vorbis::VorbisPrivate;

/// Identifies one of the codecs mapped by the Ogg demuxer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecKind {
    Speex,
    Vorbis,
    Opus,
    Flac,
    Theora,
    Vp8,
}

impl CodecKind {
    /// `granule_is_start` of the upstream `ogg_codec`.
    #[must_use]
    pub fn granule_is_start(self) -> bool {
        false
    }

    /// `nb_header` of the upstream `ogg_codec`.
    #[must_use]
    pub fn nb_header(self) -> i32 {
        match self {
            CodecKind::Speex => 2,
            CodecKind::Vorbis | CodecKind::Theora => 3,
            CodecKind::Opus => 1,
            CodecKind::Flac => 2,
            CodecKind::Vp8 => 1,
        }
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            CodecKind::Speex => "Speex",
            CodecKind::Vorbis => "Vorbis",
            CodecKind::Opus => "Opus",
            CodecKind::Flac => "FLAC",
            CodecKind::Theora => "Theora",
            CodecKind::Vp8 => "VP8",
        }
    }

}

/// Codec private data (`void *private` in `struct ogg_stream`).
#[derive(Debug, Clone)]
pub enum CodecPrivate {
    Speex(SpeexPrivate),
    Vorbis(VorbisPrivate),
    Opus(OpusPrivate),
    Theora(TheoraParams),
}

/// `struct ogg_codec` (only the fields this port needs).
pub struct CodecDef {
    pub kind: CodecKind,
    pub magic: &'static [u8],
}

/// `ogg_codecs[]` restricted to the codecs this crate implements, in the
/// upstream matching order (Skeleton, Dirac and the OGM/old codecs are not
/// registered).
pub const CODECS: &[CodecDef] = &[
    CodecDef {
        kind: CodecKind::Speex,
        magic: b"Speex   ",
    },
    CodecDef {
        kind: CodecKind::Vorbis,
        magic: b"\x01vorbis",
    },
    CodecDef {
        kind: CodecKind::Theora,
        magic: b"\x80theora",
    },
    CodecDef {
        kind: CodecKind::Flac,
        magic: b"\x7fFLAC",
    },
    CodecDef {
        kind: CodecKind::Opus,
        magic: b"OpusHead",
    },
    CodecDef {
        kind: CodecKind::Vp8,
        magic: b"OVP80",
    },
];

/// `ogg_find_codec`.
#[must_use]
pub fn find_codec(buf: &[u8]) -> Option<CodecKind> {
    CODECS
        .iter()
        .find(|c| buf.len() >= c.magic.len() && &buf[..c.magic.len()] == c.magic)
        .map(|c| c.kind)
}

/// Dispatch to the codec header callback (`ogg_codec.header`).
pub fn header(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    kind: CodecKind,
    idx: usize,
) -> Result<i32, i32> {
    match kind {
        CodecKind::Speex => crate::speex::speex_header(d, ctx, idx),
        CodecKind::Vorbis => crate::vorbis::vorbis_header(d, ctx, idx),
        CodecKind::Opus => crate::opus::opus_header(d, ctx, idx),
        CodecKind::Flac => crate::flac::flac_header(d, ctx, idx),
        CodecKind::Theora => crate::theora::theora_header(d, ctx, idx),
        CodecKind::Vp8 => crate::vp8::vp8_header(d, ctx, idx),
    }
}

/// Dispatch to the codec packet callback (`ogg_codec.packet`).
pub fn packet(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    kind: CodecKind,
    idx: usize,
) -> Result<i32, i32> {
    match kind {
        CodecKind::Speex => crate::speex::speex_packet(d, ctx, idx),
        CodecKind::Vorbis => crate::vorbis::vorbis_packet(d, ctx, idx),
        CodecKind::Opus => crate::opus::opus_packet(d, ctx, idx),
        CodecKind::Flac => crate::flac::flac_packet(d, ctx, idx),
        CodecKind::Theora => crate::theora::theora_packet(d, ctx, idx),
        CodecKind::Vp8 => crate::vp8::vp8_packet(d, ctx, idx),
    }
}

/// Dispatch to the codec granule→timestamp callback (`ogg_codec.gptopts`).
pub fn gptopts(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    kind: CodecKind,
    idx: usize,
    gp: u64,
    dts: Option<&mut i64>,
) -> u64 {
    match kind {
        CodecKind::Theora => crate::theora::theora_gptopts(d, ctx, idx, gp, dts),
        CodecKind::Vp8 => crate::vp8::vp8_gptopts(d, idx, gp, dts),
        _ => {
            if let Some(d) = dts {
                *d = gp as i64;
            }
            gp
        }
    }
}
