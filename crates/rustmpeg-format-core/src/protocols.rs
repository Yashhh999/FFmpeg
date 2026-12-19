//! `libavformat/protocols.c` -- protocol list enumeration and filtering
//! (`FFmpeg` release/9.1).
//!
//! Ported literally:
//! - [`avio_enum_protocols`]
//! - [`ffurl_get_protocols`]
//!
//! # Rust model
//!
//! The C global `url_protocols[]` array (generated from `protocol_list.c`)
//! is the explicit [`UrlProtocolRegistry`] of `url.rs` (documented there: no
//! hidden global state). The C `void **opaque` iterator is
//! `&mut Option<usize>`: `None` is the C NULL pointer (iteration start and
//! end), `Some(i)` is the next protocol index.
//!
//! # Documented skips
//!
//! * `ff_urlcontext_child_class_iterate()` and `avio_protocol_get_class()`:
//!   they return `URLProtocol.priv_data_class`, and `url.rs` documents that
//!   AVClass/AVOption-based protocol private options are not ported
//!   (`URLProtocol` has no such field).
//! * `protocol_list.c`: the registry is constructed by the caller (see
//!   [`UrlProtocolRegistry::with_default_protocols`]).
//!
//! # Trap kept from C
//!
//! `avio_enum_protocols()` only advances `*opaque` when it returns a
//! protocol; protocols filtered out by the read/write test are skipped in
//! the same call. When the list is exhausted `*opaque` is set to NULL, so a
//! following call starts over.

use rustmpeg_util::opt::av_match_name;

use crate::url::{URLProtocol, UrlProtocolRegistry};

/// `avio_enum_protocols()`: iterate protocol names usable for reading
/// (`output == false`) or writing (`output == true`).
pub fn avio_enum_protocols(
    opaque: &mut Option<usize>,
    output: bool,
    registry: &UrlProtocolRegistry,
) -> Option<&'static str> {
    let protocols = registry.protocols();
    let mut i = opaque.unwrap_or(0);
    while i < protocols.len() {
        let p = protocols[i];
        if (output && p.url_write.is_some()) || (!output && p.url_read.is_some()) {
            *opaque = Some(i + 1);
            return Some(p.name);
        }
        i += 1;
    }
    *opaque = None;
    None
}

/// `ffurl_get_protocols()`: the protocols allowed by
/// `whitelist`/`blacklist` (comma-separated names, `NULL` or empty = no
/// filtering), in registry order.
///
/// C returns a `NULL`-terminated allocated array; the `Vec` ends after the
/// last entry (its length is the C terminator's index).
#[must_use]
pub fn ffurl_get_protocols(
    whitelist: Option<&str>,
    blacklist: Option<&str>,
    registry: &UrlProtocolRegistry,
) -> Vec<&'static URLProtocol> {
    let mut ret = Vec::new();

    for up in registry.protocols() {
        if let Some(w) = whitelist {
            if !w.is_empty() && !av_match_name(up.name, w) {
                continue;
            }
        }
        if let Some(b) = blacklist {
            if !b.is_empty() && av_match_name(up.name, b) {
                continue;
            }
        }
        ret.push(*up);
    }

    ret
}
