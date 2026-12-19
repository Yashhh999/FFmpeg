//! `libavcodec/bsf.c` - literal port of the `AVBSFContext` framework and the
//! `AVBSFList` helpers of FFmpeg release/9.1, on top of the local
//! [`crate::traits::BitstreamFilter`] trait.
//!
//! # Mapping onto the local filter model
//!
//! In C `AVBitStreamFilter` is a static callback table and `priv_data` is the
//! filter state allocated by `av_bsf_alloc()`. In this workspace every filter
//! is already a `BitstreamFilter` implementation holding its own state, so
//! [`AVBitStreamFilter`] keeps the metadata (`name`, `codec_ids`, the first
//! option name) plus a factory, and `AVBSFContext::priv_data` is the trait
//! object itself. `av_bsf_get_by_name()` / `av_bsf_iterate()` operate on an
//! explicit [`AVBsfRegistry`] (C uses the global `bsf_list[]`).
//!
//! # Documented limits
//!
//! * There is no `AVOption` class behind `priv_data` (filters take their
//!   options as constructor arguments), so `av_opt_set_from_string()` and
//!   `av_opt_set_dict2()` have no option table to apply to. Option strings are
//!   parsed into `AVBSFContext::priv_opts` for the filter factory to consume,
//!   and `av_bsf_list_append2` leaves the dictionary unchanged (C's
//!   `av_opt_set_dict2` returns 0 and keeps unknown entries).
//! * `AVBSFContext.par_out` / `time_base_out` are the input copies after
//!   `av_bsf_init()`: a filter's own output parameters (`pcm_rechunk`'s time
//!   base, the mp4toannexb extradata) are exposed by the concrete filter
//!   structs, not through the shared trait. For the same reason `bsf_list`
//!   cannot propagate its children's `time_base_in/out` - `BitstreamFilter::init`
//!   only receives the codec parameters.
//! * `av_bsf_free()` drops the filter object instead of calling
//!   `filter->close()` (the local trait has no close callback).
//! * `av_bsf_alloc()` takes the descriptor by value (all fields are Copy);
//!   C takes a `const AVBitStreamFilter *`.
//! * The `AVClass` returned by `av_bsf_get_class()` has the C class name and
//!   category, but not the C `item_name` / `child_next` callbacks: the local
//!   `AVClass::item_name` takes an `OptObject`, which cannot reach an
//!   `AVBSFContext`'s filter name or private data.
//!
//! # Traps
//!
//! * `av_bsf_send_packet(ctx, NULL)` (and an *empty* packet) sets EOF and
//!   returns 0; a further non-NULL packet is then `AVERROR(EINVAL)`, and a
//!   second buffered packet is `AVERROR(EAGAIN)`.
//! * At EOF the local filter is called with an empty packet, the convention
//!   `pcm_rechunk` documents for C's `AVERROR_EOF` branch. A zero-size,
//!   side-data-less output from that drain call is mapped to `AVERROR_EOF`
//!   (pass-through filters would otherwise return an endless empty packet).
//! * `bsf_list`'s filter state machine (`idx`, `eof`) is the C one; one
//!   `filter()` call may loop over the whole chain.
//! * `av_bsf_list_finalize()` returns the single filter itself when the list
//!   has exactly one element (no wrapper).

// Casts mirror the C implicit conversions of the original code.
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use rustmpeg_util::error::{AVERROR_BSF_NOT_FOUND, AVERROR_EOF, AVERROR_OPTION_NOT_FOUND};
use rustmpeg_util::opt::{
    AV_OPT_FLAG_IMPLICIT_KEY, AVClass, AVDictionary, av_dict_set, av_opt_get_key_value,
    class_category,
};
use rustmpeg_util::avstring::av_strtok;
use rustmpeg_util::{AVPacket, AVRational, averror};

use crate::codec_par::AVCodecParameters;
use crate::traits::{AVERROR_EAGAIN, BitstreamFilter};

/// Errors of the bsf framework (`AVERROR(ENOTSUP)` for a filter without a
/// filter callback).
pub const AVERROR_ENOTSUP: i32 = -95;

// ===========================================================================
// AVBitStreamFilter / AVBSFContext
// ===========================================================================

/// `AVBitStreamFilter` (`bsf.h`).
#[derive(Clone, Copy)]
pub struct AVBitStreamFilter {
    /// Filter name.
    pub name: &'static str,
    /// Codec IDs supported (`None` = any codec, C's NULL list).
    pub codec_ids: Option<&'static [i32]>,
    /// First private option name (C's `priv_class->option[0].name`) used as
    /// the positional shorthand of `av_opt_set_from_string()`.
    pub default_option: Option<&'static str>,
    /// Creates the filter state (C: `priv_data_size` + the filter callbacks).
    /// `None` models a descriptor without a filter callback.
    pub create: Option<fn() -> Box<dyn BitstreamFilter + Send>>,
}

impl AVBitStreamFilter {
    /// A descriptor for a filter factory with no codec restriction.
    #[must_use]
    pub fn new(
        name: &'static str,
        create: fn() -> Box<dyn BitstreamFilter + Send>,
    ) -> Self {
        Self {
            name,
            codec_ids: None,
            default_option: None,
            create: Some(create),
        }
    }

    /// Restrict the filter to a codec list.
    #[must_use]
    pub fn with_codec_ids(mut self, codec_ids: &'static [i32]) -> Self {
        self.codec_ids = Some(codec_ids);
        self
    }
}

/// `AVBSFContext` (`bsf.h`) plus the `FFBSFContext` extension fields
/// (`buffer_pkt`, `eof`).
pub struct AVBSFContext {
    /// The filter descriptor this context is an instance of.
    pub filter: AVBitStreamFilter,
    /// Filter-specific state (C: `priv_data`).
    pub priv_data: Box<dyn BitstreamFilter + Send>,
    /// Input stream parameters, filled by the caller before
    /// [`av_bsf_init`].
    pub par_in: AVCodecParameters,
    /// Output stream parameters, set by [`av_bsf_init`].
    pub par_out: AVCodecParameters,
    /// Input time base, set by the caller before [`av_bsf_init`].
    pub time_base_in: AVRational,
    /// Output time base, set by [`av_bsf_init`].
    pub time_base_out: AVRational,
    /// Private options parsed by the list helpers (see the module docs).
    pub priv_opts: Option<AVDictionary>,
    /// `FFBSFContext.buffer_pkt`: packet waiting for the filter.
    pub buffer_pkt: AVPacket,
    /// `FFBSFContext.eof`: a NULL packet was sent.
    pub eof: bool,
}

/// `av_bsf_get_class()`.
#[must_use]
pub fn av_bsf_get_class() -> AVClass {
    let mut class = AVClass::new("AVBSFContext");
    class.category = class_category::BITSTREAM_FILTER;
    class
}

/// `av_bsf_alloc()`.
///
/// # Errors
///
/// `AVERROR(ENOTSUP)` when the descriptor has no filter callback.
pub fn av_bsf_alloc(filter: AVBitStreamFilter) -> Result<AVBSFContext, i32> {
    let create = filter.create.ok_or(AVERROR_ENOTSUP)?;
    let priv_data = create();
    Ok(AVBSFContext {
        filter,
        priv_data,
        par_in: AVCodecParameters::default(),
        par_out: AVCodecParameters::default(),
        time_base_in: AVRational::new(0, 1),
        time_base_out: AVRational::new(0, 1),
        priv_opts: None,
        buffer_pkt: crate::packet::av_packet_alloc(),
        eof: false,
    })
}

/// `av_bsf_init()`: check the codec id, copy the parameters and initialize
/// the filter.
pub fn av_bsf_init(ctx: &mut AVBSFContext) -> i32 {
    if let Some(codec_ids) = ctx.filter.codec_ids {
        if !codec_ids.contains(&ctx.par_in.codec_id) {
            return averror(22); // AVERROR(EINVAL)
        }
    }
    // Initialize output parameters to be the same as input; init might
    // overwrite that (not visible through the local trait, see module docs).
    ctx.par_out = ctx.par_in.clone();
    ctx.time_base_out = ctx.time_base_in;

    match ctx.priv_data.init(&ctx.par_in) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// `av_bsf_flush()`.
pub fn av_bsf_flush(ctx: &mut AVBSFContext) {
    ctx.eof = false;
    crate::packet::av_packet_unref(&mut ctx.buffer_pkt);
    ctx.priv_data.flush();
}

/// `av_bsf_send_packet()`.
///
/// A `None` (or empty) packet is the EOF signal: it is unref'ed and
/// `eof` is set. Otherwise the packet is made refcounted and moved into the
/// internal buffer.
pub fn av_bsf_send_packet(ctx: &mut AVBSFContext, pkt: Option<&mut AVPacket>) -> i32 {
    match pkt {
        Some(p) if !crate::decode::avpacket_is_empty(p) => {
            if ctx.eof {
                // C logs "A non-NULL packet sent after an EOF." and fails.
                return averror(22);
            }
            if !crate::decode::avpacket_is_empty(&ctx.buffer_pkt) {
                return AVERROR_EAGAIN;
            }
            let ret = crate::packet::av_packet_make_refcounted(p);
            if ret < 0 {
                return ret;
            }
            crate::packet::av_packet_move_ref(&mut ctx.buffer_pkt, p);
            0
        }
        Some(p) => {
            crate::packet::av_packet_unref(p);
            ctx.eof = true;
            0
        }
        None => {
            ctx.eof = true;
            0
        }
    }
}

/// `av_bsf_receive_packet()`.
///
/// Calls the filter with the buffered packet (C: `ff_bsf(ctx->filter)->filter`).
/// At EOF the filter is called with an empty packet to drain it; when it
/// produces nothing the result is `AVERROR_EOF`.
pub fn av_bsf_receive_packet(ctx: &mut AVBSFContext, pkt: &mut AVPacket) -> i32 {
    let input = std::mem::replace(&mut ctx.buffer_pkt, crate::packet::av_packet_alloc());
    let draining = crate::decode::avpacket_is_empty(&input) && ctx.eof;

    let ret = if !crate::decode::avpacket_is_empty(&input) {
        ctx.priv_data.filter(&input)
    } else if draining {
        // Local convention for C's ff_bsf_get_packet_ref() == AVERROR_EOF:
        // filters that buffer (pcm_rechunk) drain on an empty packet.
        ctx.priv_data.filter(&crate::packet::av_packet_alloc())
    } else {
        ctx.buffer_pkt = input;
        return AVERROR_EAGAIN;
    };

    match ret {
        Ok(Some(out)) => {
            if draining && out.size() == 0 && out.side_data.is_empty() {
                // The drain call of a pass-through filter: C would have
                // returned AVERROR_EOF from ff_bsf_get_packet_ref().
                AVERROR_EOF
            } else {
                *pkt = out;
                0
            }
        }
        Ok(None) => {
            if draining {
                AVERROR_EOF
            } else {
                AVERROR_EAGAIN
            }
        }
        Err(e) => e,
    }
}

/// `ff_bsf_get_packet()`: take the buffered packet.
pub fn ff_bsf_get_packet(ctx: &mut AVBSFContext) -> Result<AVPacket, i32> {
    if ctx.eof {
        return Err(AVERROR_EOF);
    }
    if crate::decode::avpacket_is_empty(&ctx.buffer_pkt) {
        return Err(AVERROR_EAGAIN);
    }
    Ok(std::mem::replace(
        &mut ctx.buffer_pkt,
        crate::packet::av_packet_alloc(),
    ))
}

/// `ff_bsf_get_packet_ref()`: move the buffered packet into `pkt`.
pub fn ff_bsf_get_packet_ref(ctx: &mut AVBSFContext, pkt: &mut AVPacket) -> i32 {
    if ctx.eof {
        return AVERROR_EOF;
    }
    if crate::decode::avpacket_is_empty(&ctx.buffer_pkt) {
        return AVERROR_EAGAIN;
    }
    crate::packet::av_packet_move_ref(pkt, &mut ctx.buffer_pkt);
    0
}

/// `av_bsf_free()`.
pub fn av_bsf_free(ctx: &mut Option<AVBSFContext>) {
    // C calls filter->close() and frees priv_data, the packets and the
    // parameter blocks; dropping the Rust value releases all of them.
    *ctx = None;
}

// ===========================================================================
// Filter registry (C's bsf_list[] / av_bsf_iterate / av_bsf_get_by_name)
// ===========================================================================

/// The registered bitstream filters (C's global `bsf_list[]`).
#[derive(Clone, Default)]
pub struct AVBsfRegistry {
    filters: Vec<AVBitStreamFilter>,
}

impl AVBsfRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a filter descriptor.
    pub fn register(&mut self, filter: AVBitStreamFilter) {
        self.filters.push(filter);
    }

    /// The registered descriptors in registration order.
    #[must_use]
    pub fn filters(&self) -> &[AVBitStreamFilter] {
        &self.filters
    }
}

/// `av_bsf_get_by_name()`.
#[must_use]
pub fn av_bsf_get_by_name(registry: &AVBsfRegistry, name: &str) -> Option<AVBitStreamFilter> {
    registry.filters.iter().copied().find(|f| f.name == name)
}

/// `av_bsf_iterate()`: iterate over the registered filters.
///
/// `opaque` is the C `void **opaque` iteration state (start at 0).
#[must_use]
pub fn av_bsf_iterate(registry: &AVBsfRegistry, opaque: &mut usize) -> Option<AVBitStreamFilter> {
    let filter = registry.filters.get(*opaque).copied();
    if filter.is_some() {
        *opaque += 1;
    }
    filter
}

// ===========================================================================
// AVBSFList
// ===========================================================================

/// `AVBSFList` (`bsf.h`).
#[derive(Default)]
pub struct AVBSFList {
    /// The chained filters.
    pub bsfs: Vec<AVBSFContext>,
}

/// `av_bsf_list_alloc()`.
#[must_use]
pub fn av_bsf_list_alloc() -> AVBSFList {
    AVBSFList { bsfs: Vec::new() }
}

/// `av_bsf_list_free()`.
pub fn av_bsf_list_free(lst: &mut Option<AVBSFList>) {
    *lst = None;
}

/// `av_bsf_list_append()`: `av_dynarray_add_nofree` (always 0 in Rust,
/// allocation failure aborts).
pub fn av_bsf_list_append(lst: &mut AVBSFList, bsf: AVBSFContext) -> i32 {
    lst.bsfs.push(bsf);
    0
}

/// `bsf_list_append_internal()`.
fn bsf_list_append_internal(
    lst: &mut AVBSFList,
    registry: &AVBsfRegistry,
    bsf_name: &str,
    options: Option<&str>,
    options_dict: Option<&mut Option<AVDictionary>>,
) -> i32 {
    let Some(filter) = av_bsf_get_by_name(registry, bsf_name) else {
        return AVERROR_BSF_NOT_FOUND;
    };

    let mut bsf = match av_bsf_alloc(filter) {
        Ok(bsf) => bsf,
        Err(e) => return e,
    };

    if let Some(options) = options {
        // C: if (options && filter->priv_class) av_opt_set_from_string(...).
        // The local filter has no AVOption table; the pairs are recorded on
        // the context (see module docs).
        let ret = opt_set_from_string(&mut bsf.priv_opts, filter.default_option, options);
        if ret < 0 {
            return ret;
        }
    }

    if let Some(_options_dict) = options_dict {
        // av_opt_set_dict2(bsf, options_dict, AV_OPT_SEARCH_CHILDREN):
        // no AVOption class -> every entry is unknown, the dictionary is
        // returned unchanged and the call succeeds, exactly like C.
    }

    av_bsf_list_append(lst, bsf)
}

/// `av_opt_set_from_string()` writing into a plain option dictionary.
fn opt_set_from_string(
    dict: &mut Option<AVDictionary>,
    shorthand: Option<&str>,
    opts: &str,
) -> i32 {
    let mut pos = 0usize;
    let mut first = true;
    while pos < opts.len() {
        let mut key: Option<String> = None;
        let mut value = String::new();
        let implicit = first && shorthand.is_some();
        let ret = av_opt_get_key_value(
            opts,
            &mut pos,
            "=",
            ":",
            if implicit { AV_OPT_FLAG_IMPLICIT_KEY } else { 0 },
            &mut key,
            &mut value,
        );
        if ret < 0 {
            return ret;
        }
        if pos < opts.len() {
            pos += 1;
        }
        let key = match key {
            Some(key) => key,
            None => match shorthand {
                Some(sh) if first => sh.to_string(),
                _ => return AVERROR_OPTION_NOT_FOUND,
            },
        };
        first = false;
        let ret = av_dict_set(dict, Some(&key), Some(&value), 0);
        if ret < 0 {
            return ret;
        }
    }
    0
}

/// `av_bsf_list_append2()`.
pub fn av_bsf_list_append2(
    lst: &mut AVBSFList,
    registry: &AVBsfRegistry,
    bsf_name: &str,
    options: Option<&mut Option<AVDictionary>>,
) -> i32 {
    bsf_list_append_internal(lst, registry, bsf_name, None, options)
}

/// `bsf_list` filter state (`BSFListContext`).
pub struct BsfListFilter {
    /// Chained filters.
    pub bsfs: Vec<AVBSFContext>,
    /// Index of the currently processed filter.
    pub idx: usize,
    /// Cached `bsf_list_item_name()`.
    pub item_name: Option<String>,
}

impl BsfListFilter {
    /// `bsf_list_item_name()`.
    pub fn item_name(&mut self) -> &str {
        if self.bsfs.is_empty() {
            return "null";
        }
        if self.item_name.is_none() {
            let mut name = String::from("bsf_list(");
            for (i, bsf) in self.bsfs.iter().enumerate() {
                if i > 0 {
                    name.push(',');
                }
                name.push_str(bsf.filter.name);
            }
            name.push(')');
            self.item_name = Some(name);
        }
        self.item_name.as_deref().unwrap_or("null")
    }
}

fn create_list_bsf() -> Box<dyn BitstreamFilter + Send> {
    Box::new(BsfListFilter {
        bsfs: Vec::new(),
        idx: 0,
        item_name: None,
    })
}

static LIST_BSF: AVBitStreamFilter = AVBitStreamFilter {
    name: "bsf_list",
    codec_ids: None,
    default_option: None,
    create: Some(create_list_bsf),
};

impl BitstreamFilter for BsfListFilter {
    /// `bsf_list_init()`: forward the parameters through the chain.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let mut cod_par = par.clone();
        for bsf in &mut self.bsfs {
            bsf.par_in = cod_par.clone();
            let ret = av_bsf_init(bsf);
            if ret < 0 {
                return Err(ret);
            }
            cod_par = bsf.par_out.clone();
        }
        Ok(())
    }

    /// `bsf_list_filter()`.
    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        if self.bsfs.is_empty() {
            return Ok(Some(packet.clone()));
        }
        let mut out = crate::packet::av_packet_alloc();
        let input_eof = crate::decode::avpacket_is_empty(packet);
        let mut input = Some(packet.clone());
        let mut eof = false;
        loop {
            // Get a packet from the previous filter up the chain.
            let ret = if self.idx > 0 {
                av_bsf_receive_packet(&mut self.bsfs[self.idx - 1], &mut out)
            } else {
                match input.take() {
                    Some(p) if !crate::decode::avpacket_is_empty(&p) => {
                        out = p;
                        0
                    }
                    // The list's own buffer is empty: EOF only after the EOF
                    // signal, otherwise EAGAIN (C's ff_bsf_get_packet_ref).
                    _ => {
                        if input_eof {
                            AVERROR_EOF
                        } else {
                            AVERROR_EAGAIN
                        }
                    }
                }
            };
            if ret == AVERROR_EAGAIN {
                if self.idx == 0 {
                    return Err(ret);
                }
                self.idx -= 1;
                continue;
            } else if ret == AVERROR_EOF {
                eof = true;
            } else if ret < 0 {
                return Err(ret);
            }

            // Send it to the next filter down the chain.
            if self.idx < self.bsfs.len() {
                let ret = av_bsf_send_packet(
                    &mut self.bsfs[self.idx],
                    if eof { None } else { Some(&mut out) },
                );
                debug_assert!(ret != AVERROR_EAGAIN);
                if ret < 0 {
                    return Err(ret);
                }
                self.idx += 1;
                eof = false;
            } else if eof {
                return Err(AVERROR_EOF);
            } else {
                return Ok(Some(out));
            }
        }
    }

    /// `bsf_list_flush()`.
    fn flush(&mut self) {
        for bsf in &mut self.bsfs {
            av_bsf_flush(bsf);
        }
        self.idx = 0;
    }

    fn name(&self) -> &'static str {
        "bsf_list"
    }
}

/// `av_bsf_list_finalize()`: unwrap a one-element list, otherwise build a
/// `bsf_list` context around the chain.
pub fn av_bsf_list_finalize(lst: &mut Option<AVBSFList>) -> Result<AVBSFContext, i32> {
    let mut list = lst.take().ok_or_else(|| averror(22))?;
    if list.bsfs.len() == 1 {
        return Ok(list.bsfs.remove(0));
    }
    let children = std::mem::take(&mut list.bsfs);
    // C: av_bsf_alloc(&list_bsf.p, bsf); ctx = (*bsf)->priv_data;
    //    ctx->bsfs = ...; ctx->nb_bsfs = ...
    let mut ctx = av_bsf_alloc(LIST_BSF)?;
    ctx.priv_data = Box::new(BsfListFilter {
        bsfs: children,
        idx: 0,
        item_name: None,
    });
    Ok(ctx)
}

/// `bsf_parse_single()`: `name[=options]`.
fn bsf_parse_single(registry: &AVBsfRegistry, s: &str, lst: &mut AVBSFList) -> i32 {
    let bytes = s.as_bytes();
    let mut save: Option<&[u8]> = None;
    let Some(name) = av_strtok(Some(bytes), b"=", &mut save) else {
        return averror(22); // AVERROR(EINVAL)
    };
    let name = String::from_utf8_lossy(name);
    let options = save.map(|o| String::from_utf8_lossy(o).into_owned());
    bsf_list_append_internal(lst, registry, &name, options.as_deref(), None)
}

/// `av_bsf_list_parse_str()`: parse a comma separated filter chain
/// (`"null,chomp"`), NULL meaning the null filter.
pub fn av_bsf_list_parse_str(
    registry: &AVBsfRegistry,
    s: Option<&str>,
) -> Result<AVBSFContext, i32> {
    let Some(s) = s else {
        return av_bsf_get_null_filter(registry);
    };
    let mut lst = av_bsf_list_alloc();
    let mut pos = 0usize;
    loop {
        let bsf_str = rustmpeg_util::opt::av_get_token(s, &mut pos, ",");
        let ret = bsf_parse_single(registry, &bsf_str, &mut lst);
        if ret < 0 {
            return Err(ret);
        }
        // C: } while (*str && *++str);
        if pos >= s.len() {
            break;
        }
        pos += 1;
        if pos >= s.len() {
            break;
        }
    }
    av_bsf_list_finalize(&mut Some(lst))
}

/// `av_bsf_get_null_filter()`: the `null` filter when registered, else an
/// empty `bsf_list`.
pub fn av_bsf_get_null_filter(registry: &AVBsfRegistry) -> Result<AVBSFContext, i32> {
    if let Some(filter) = av_bsf_get_by_name(registry, "null") {
        return av_bsf_alloc(filter);
    }
    let mut ctx = av_bsf_alloc(LIST_BSF)?;
    ctx.priv_data = Box::new(BsfListFilter {
        bsfs: Vec::new(),
        idx: 0,
        item_name: None,
    });
    Ok(ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec_id::{
        AV_CODEC_ID_AAC, AV_CODEC_ID_H264, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
    };

    struct UpperBsf;
    impl BitstreamFilter for UpperBsf {
        fn init(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
            Ok(())
        }
        fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
            let mut out = packet.clone();
            out.buf = Some(rustmpeg_util::AVBuffer::from_bytes(
                &packet.data().to_ascii_uppercase(),
            ));
            out.offset = 0;
            Ok(Some(out))
        }
        fn name(&self) -> &'static str {
            "upper"
        }
    }

    fn create_upper() -> Box<dyn BitstreamFilter + Send> {
        Box::new(UpperBsf)
    }

    fn registry() -> AVBsfRegistry {
        let mut reg = AVBsfRegistry::new();
        reg.register(AVBitStreamFilter::new("upper", create_upper));
        reg
    }

    #[test]
    fn registry_iterate_and_get_by_name() {
        let reg = registry();
        let mut opaque = 0usize;
        assert_eq!(av_bsf_iterate(&reg, &mut opaque).unwrap().name, "upper");
        assert!(av_bsf_iterate(&reg, &mut opaque).is_none());
        assert!(av_bsf_get_by_name(&reg, "upper").is_some());
        assert!(av_bsf_get_by_name(&reg, "nope").is_none());
    }

    #[test]
    fn alloc_init_send_receive() {
        let filter = av_bsf_get_by_name(&registry(), "upper").unwrap();
        let mut ctx = av_bsf_alloc(filter).unwrap();
        ctx.par_in = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
        ctx.time_base_in = AVRational::new(1, 48000);
        assert_eq!(av_bsf_init(&mut ctx), 0);
        assert_eq!(ctx.par_out.codec_id, AV_CODEC_ID_AAC);
        assert_eq!(ctx.time_base_out, AVRational::new(1, 48000));

        // no packet buffered -> EAGAIN
        let mut out = crate::packet::av_packet_alloc();
        assert_eq!(av_bsf_receive_packet(&mut ctx, &mut out), AVERROR_EAGAIN);

        let mut pkt = AVPacket::new(b"hello");
        assert_eq!(av_bsf_send_packet(&mut ctx, Some(&mut pkt)), 0);
        // a second packet while one is buffered -> EAGAIN
        let mut pkt2 = AVPacket::new(b"x");
        assert_eq!(av_bsf_send_packet(&mut ctx, Some(&mut pkt2)), AVERROR_EAGAIN);
        assert_eq!(av_bsf_receive_packet(&mut ctx, &mut out), 0);
        assert_eq!(out.data(), b"HELLO");

        // EOF
        assert_eq!(av_bsf_send_packet(&mut ctx, None), 0);
        let mut pkt3 = AVPacket::new(b"x");
        assert_eq!(av_bsf_send_packet(&mut ctx, Some(&mut pkt3)), averror(22));
        assert_eq!(av_bsf_receive_packet(&mut ctx, &mut out), AVERROR_EOF);
        // flush resets EOF
        av_bsf_flush(&mut ctx);
        assert!(!ctx.eof);
    }

    #[test]
    fn codec_id_check() {
        static IDS: [i32; 2] = [AV_CODEC_ID_H264, 0];
        let filter = AVBitStreamFilter::new("upper", create_upper).with_codec_ids(&IDS[..1]);
        let mut ctx = av_bsf_alloc(filter).unwrap();
        ctx.par_in = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
        assert_eq!(av_bsf_init(&mut ctx), averror(22));
        ctx.par_in = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
        assert_eq!(av_bsf_init(&mut ctx), 0);
    }

    #[test]
    fn descriptor_without_filter_is_enotsup() {
        let filter = AVBitStreamFilter {
            name: "empty",
            codec_ids: None,
            default_option: None,
            create: None,
        };
        assert_eq!(av_bsf_alloc(filter).err().unwrap(), AVERROR_ENOTSUP);
    }

    #[test]
    fn list_single_filter_is_unwrapped() {
        let filter = av_bsf_get_by_name(&registry(), "upper").unwrap();
        let bsf = av_bsf_alloc(filter).unwrap();
        let mut lst = Some(av_bsf_list_alloc());
        assert_eq!(av_bsf_list_append(lst.as_mut().unwrap(), bsf), 0);
        let ctx = av_bsf_list_finalize(&mut lst).unwrap();
        assert_eq!(ctx.filter.name, "upper");
        assert!(lst.is_none());
    }

    #[test]
    fn list_chain_filters_in_order() {
        let reg = registry();
        let mut ctx = av_bsf_list_parse_str(&reg, Some("upper,upper")).unwrap();
        assert_eq!(ctx.filter.name, "bsf_list");
        ctx.par_in = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
        assert_eq!(av_bsf_init(&mut ctx), 0);

        let mut pkt = AVPacket::new(b"abc");
        assert_eq!(av_bsf_send_packet(&mut ctx, Some(&mut pkt)), 0);
        let mut out = crate::packet::av_packet_alloc();
        assert_eq!(av_bsf_receive_packet(&mut ctx, &mut out), 0);
        assert_eq!(out.data(), b"ABC");
        assert_eq!(av_bsf_receive_packet(&mut ctx, &mut out), AVERROR_EAGAIN);

        assert_eq!(av_bsf_send_packet(&mut ctx, None), 0);
        assert_eq!(av_bsf_receive_packet(&mut ctx, &mut out), AVERROR_EOF);
    }

    #[test]
    fn list_parse_str_errors() {
        let reg = registry();
        assert_eq!(
            av_bsf_list_parse_str(&reg, Some("no_such_filter")).err().unwrap(),
            AVERROR_BSF_NOT_FOUND
        );
        assert_eq!(
            av_bsf_list_parse_str(&reg, Some("")).err().unwrap(),
            averror(22)
        );
    }

    #[test]
    fn null_filter_fallback() {
        let reg = AVBsfRegistry::new();
        let mut ctx = av_bsf_list_parse_str(&reg, None).unwrap();
        assert_eq!(ctx.filter.name, "bsf_list");
        assert_eq!(av_bsf_init(&mut ctx), 0);
        let mut pkt = AVPacket::new(b"pass");
        assert_eq!(av_bsf_send_packet(&mut ctx, Some(&mut pkt)), 0);
        let mut out = crate::packet::av_packet_alloc();
        assert_eq!(av_bsf_receive_packet(&mut ctx, &mut out), 0);
        assert_eq!(out.data(), b"pass");
    }

    #[test]
    fn list_options_are_recorded() {
        let reg = registry();
        let mut lst = av_bsf_list_alloc();
        assert_eq!(
            av_bsf_list_append2(&mut lst, &reg, "upper", None),
            0
        );
        let ctx = av_bsf_list_finalize(&mut Some(lst)).unwrap();
        assert_eq!(ctx.filter.name, "upper");
        // An option string is stored on the context, not applied to the filter.
        let mut lst = av_bsf_list_alloc();
        assert_eq!(bsf_parse_single(&reg, "upper=a=b", &mut lst), 0);
        let ctx = lst.bsfs.pop().unwrap();
        let opts = ctx.priv_opts.unwrap();
        assert_eq!(opts.get("a", None, 0).unwrap().value.as_deref(), Some("b"));
        // A second token without '=' has no shorthand left -> EINVAL from
        // av_opt_get_key_value, exactly like C.
        let mut lst = av_bsf_list_alloc();
        assert_eq!(bsf_parse_single(&reg, "upper=a=b:c", &mut lst), averror(22));
    }
}
