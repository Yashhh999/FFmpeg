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
    Skeleton,
    Dirac,
    Speex,
    Vorbis,
    Opus,
    Flac,
    Theora,
    Vp8,
    OldDirac,
    OgmVideo,
    OgmAudio,
    OgmText,
    OgmOld,
}

impl CodecKind {
    /// `granule_is_start` of the upstream `ogg_codec`.
    #[must_use]
    pub fn granule_is_start(self) -> bool {
        matches!(
            self,
            CodecKind::Dirac
                | CodecKind::OldDirac
                | CodecKind::OgmVideo
                | CodecKind::OgmAudio
                | CodecKind::OgmText
                | CodecKind::OgmOld
        )
    }

    /// `nb_header` of the upstream `ogg_codec`.
    #[must_use]
    pub fn nb_header(self) -> i32 {
        match self {
            CodecKind::Skeleton => 0,
            CodecKind::Speex | CodecKind::Flac => 2,
            CodecKind::Vorbis | CodecKind::Theora => 3,
            CodecKind::Opus | CodecKind::Vp8 => 1,
            CodecKind::Dirac | CodecKind::OldDirac | CodecKind::OgmOld => 1,
            CodecKind::OgmVideo | CodecKind::OgmAudio | CodecKind::OgmText => 2,
        }
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            CodecKind::Skeleton => "Skeleton",
            CodecKind::Dirac => "Dirac",
            CodecKind::Speex => "Speex",
            CodecKind::Vorbis => "Vorbis",
            CodecKind::Opus => "Opus",
            CodecKind::Flac => "FLAC",
            CodecKind::Theora => "Theora",
            CodecKind::Vp8 => "VP8",
            CodecKind::OldDirac => "Dirac (old)",
            CodecKind::OgmVideo => "OGM video",
            CodecKind::OgmAudio => "OGM audio",
            CodecKind::OgmText => "OGM text",
            CodecKind::OgmOld => "OGM (DirectShow)",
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

/// `ogg_codecs[]`, in the upstream matching order. `ff_old_flac_codec` is
/// not implemented by this crate and is omitted.
pub const CODECS: &[CodecDef] = &[
    CodecDef {
        kind: CodecKind::Skeleton,
        magic: b"fishead",
    },
    CodecDef {
        kind: CodecKind::Dirac,
        magic: b"BBCD\0",
    },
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
    CodecDef {
        kind: CodecKind::OldDirac,
        magic: b"KW-DIRAC",
    },
    CodecDef {
        kind: CodecKind::OgmVideo,
        magic: b"\x01video",
    },
    CodecDef {
        kind: CodecKind::OgmAudio,
        magic: b"\x01audio",
    },
    CodecDef {
        kind: CodecKind::OgmText,
        magic: b"\x01text",
    },
    CodecDef {
        kind: CodecKind::OgmOld,
        magic: crate::ogm::OGM_OLD_MAGIC,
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
///
/// # Errors
///
/// Propagates the mapping's own error (e.g. `AVERROR_INVALIDDATA` for a
/// malformed identification header).
pub fn header(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    kind: CodecKind,
    idx: usize,
) -> Result<i32, i32> {
    match kind {
        CodecKind::Skeleton => crate::skeleton::skeleton_header(d, ctx, idx),
        CodecKind::Dirac => crate::dirac::dirac_header(d, ctx, idx),
        CodecKind::Speex => crate::speex::speex_header(d, ctx, idx),
        CodecKind::Vorbis => crate::vorbis::vorbis_header(d, ctx, idx),
        CodecKind::Opus => crate::opus::opus_header(d, ctx, idx),
        CodecKind::Flac => crate::flac::flac_header(d, ctx, idx),
        CodecKind::Theora => crate::theora::theora_header(d, ctx, idx),
        CodecKind::Vp8 => crate::vp8::vp8_header(d, ctx, idx),
        CodecKind::OldDirac => crate::dirac::old_dirac_header(d, ctx, idx),
        CodecKind::OgmVideo | CodecKind::OgmAudio | CodecKind::OgmText => {
            crate::ogm::ogm_header(d, ctx, idx)
        }
        CodecKind::OgmOld => crate::ogm::ogm_dshow_header(d, ctx, idx),
    }
}

/// Dispatch to the codec packet callback (`ogg_codec.packet`). Codecs
/// without one (Skeleton, Dirac) are a no-op.
///
/// # Errors
///
/// Propagates the mapping's own error (e.g. `AVERROR_INVALIDDATA` when the
/// OGM packet header is truncated).
pub fn packet(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    kind: CodecKind,
    idx: usize,
) -> Result<i32, i32> {
    match kind {
        CodecKind::Skeleton | CodecKind::Dirac | CodecKind::OldDirac => Ok(0),
        CodecKind::Speex => crate::speex::speex_packet(d, ctx, idx),
        CodecKind::Vorbis => crate::vorbis::vorbis_packet(d, ctx, idx),
        CodecKind::Opus => crate::opus::opus_packet(d, ctx, idx),
        CodecKind::Flac => crate::flac::flac_packet(d, ctx, idx),
        CodecKind::Theora => crate::theora::theora_packet(d, ctx, idx),
        CodecKind::Vp8 => crate::vp8::vp8_packet(d, ctx, idx),
        CodecKind::OgmVideo | CodecKind::OgmAudio | CodecKind::OgmText | CodecKind::OgmOld => {
            crate::ogm::ogm_packet(d, ctx, idx)
        }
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
        CodecKind::Dirac => crate::dirac::dirac_gptopts(d, ctx, idx, gp, dts),
        CodecKind::OldDirac => crate::dirac::old_dirac_gptopts(d, ctx, idx, gp, dts),
        _ => {
            if let Some(d) = dts {
                *d = gp as i64;
            }
            gp
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_matches_upstream_order_and_magics() {
        assert_eq!(find_codec(b"fishead\0rest"), Some(CodecKind::Skeleton));
        assert_eq!(find_codec(b"BBCD\0rest"), Some(CodecKind::Dirac));
        assert_eq!(find_codec(b"Speex   rest"), Some(CodecKind::Speex));
        assert_eq!(find_codec(b"KW-DIRACrest"), Some(CodecKind::OldDirac));
        assert_eq!(find_codec(b"\x01video rest"), Some(CodecKind::OgmVideo));
        assert_eq!(find_codec(b"\x01audio rest"), Some(CodecKind::OgmAudio));
        assert_eq!(find_codec(b"\x01text rest"), Some(CodecKind::OgmText));
        // The old OGM magic compares only 35 bytes: the 36th may be anything.
        assert_eq!(
            find_codec(b"\x01Direct Show Samples embedded in OgX"),
            Some(CodecKind::OgmOld)
        );
        assert_eq!(find_codec(b"fishea"), None);
        assert_eq!(find_codec(b"UNKNOWN\0"), None);
    }

    #[test]
    fn codec_table_flags_match_upstream() {
        assert_eq!(CodecKind::Skeleton.nb_header(), 0);
        assert!(!CodecKind::Skeleton.granule_is_start());
        for kind in [CodecKind::Dirac, CodecKind::OldDirac] {
            assert_eq!(kind.nb_header(), 1);
            assert!(kind.granule_is_start());
        }
        for kind in [CodecKind::OgmVideo, CodecKind::OgmAudio, CodecKind::OgmText] {
            assert_eq!(kind.nb_header(), 2);
            assert!(kind.granule_is_start());
        }
        assert_eq!(CodecKind::OgmOld.nb_header(), 1);
        assert!(CodecKind::OgmOld.granule_is_start());
    }
}
