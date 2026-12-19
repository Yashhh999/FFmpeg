//! `libavformat/metadata.c` -- metadata tag conversion (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`ff_metadata_conv`]
//! - [`AVMetadataConv`]
//!
//! # Documented skips
//!
//! * `ff_metadata_conv_ctx()` is not ported: the local [`crate::context::
//!   AVFormatContext`] has no chapters or programs and its stream metadata is
//!   a `Vec<(String, String)>` rather than an [`AVDictionary`]. The core
//!   per-dictionary conversion it applies is [`ff_metadata_conv`].
//!
//! The C conversion tables are NULL-terminated arrays; here they are slices
//! containing the entries before the terminator.

use rustmpeg_util::opt::{
    AV_DICT_DEDUP, AV_DICT_MULTIKEY, AVDictionary, av_dict_free, av_dict_iterate, av_dict_set,
    av_strcasecmp,
};

/// `AVMetadataConv`: one `native` <-> `generic` tag-name pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AVMetadataConv {
    /// Format-specific tag name.
    pub native: &'static str,
    /// Generic tag name.
    pub generic: &'static str,
}

/// C pointer equality of the two conversion tables (`d_conv == s_conv`).
fn conv_ptr_eq(a: Option<&[AVMetadataConv]>, b: Option<&[AVMetadataConv]>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => a.len() == b.len() && std::ptr::eq(a.as_ptr(), b.as_ptr()),
        _ => false,
    }
}

/// `ff_metadata_conv()`: rebuild `pm`, mapping keys from `s_conv`'s native
/// names to generic names and then from `d_conv`'s generic names to native
/// names, deduplicating equal key/value pairs.
pub fn ff_metadata_conv(
    pm: &mut Option<AVDictionary>,
    d_conv: Option<&[AVMetadataConv]>,
    s_conv: Option<&[AVMetadataConv]>,
) {
    if conv_ptr_eq(d_conv, s_conv) || pm.is_none() {
        return;
    }

    let mut dst: Option<AVDictionary> = None;
    {
        let mut prev = None;
        while let Some(mtag) = av_dict_iterate(pm.as_ref(), prev) {
            prev = Some(mtag);
            let mut key = mtag.key.as_str();
            if let Some(s_conv) = s_conv {
                for sc in s_conv {
                    if av_strcasecmp(key, sc.native) == 0 {
                        key = sc.generic;
                        break;
                    }
                }
            }
            if let Some(d_conv) = d_conv {
                for dc in d_conv {
                    if av_strcasecmp(key, dc.generic) == 0 {
                        key = dc.native;
                        break;
                    }
                }
            }
            av_dict_set(
                &mut dst,
                Some(key),
                mtag.value.as_deref(),
                AV_DICT_MULTIKEY | AV_DICT_DEDUP,
            );
        }
    }
    av_dict_free(pm);
    *pm = dst;
}
