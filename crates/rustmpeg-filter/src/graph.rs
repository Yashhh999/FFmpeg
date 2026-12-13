//! Filter graph core — `AVFilterGraph`/`AVFilterLink` negotiation
//! semantics from `libavfilter/avfiltergraph.c` (`pick_format`).
//!
//! Model: linear chains and simple splits/merges via explicit links.
//! `config()` runs upstream-order negotiation: for each filter, reduce
//! format lists (intersection), pick best vs reference link using
//! `av_find_best_pix_fmt_of_2` / `find_best_sample_fmt_of_2`, then
//! propagate. Auto-insertion of `scale`/`aresample` between mismatched
//! links is done by the CLI layer (ffmpeg_opt `configure_filtergraph`
//! analog) — graph core reports mismatches as config errors like C.

use rustmpeg_util::pixscore::{
    av_find_best_pix_fmt_of_2, find_best_sample_fmt_of_2, get_pix_fmt_score,
};
use rustmpeg_util::{AVFrame, AVRational};
use std::collections::VecDeque;

/// Media types (`AVMEDIA_TYPE_*` values duplicated to avoid codec-core dep cycle in tests).
pub const MEDIA_VIDEO: i32 = 0;
pub const MEDIA_AUDIO: i32 = 1;

/// A filter pad (input or output endpoint of a filter).
#[derive(Debug, Clone)]
pub struct FilterPad {
    pub name: String,
    pub media_type: i32,
    /// Supported formats (empty = any).
    pub formats: Vec<i32>,
    /// Audio: supported sample rates (empty = any).
    pub sample_rates: Vec<i32>,
    /// Audio: supported channel counts (empty = any).
    pub channel_counts: Vec<i32>,
}

impl FilterPad {
    pub fn new(name: &str, media_type: i32) -> Self {
        Self {
            name: name.to_string(),
            media_type,
            formats: Vec::new(),
            sample_rates: Vec::new(),
            channel_counts: Vec::new(),
        }
    }

    pub fn with_formats(name: &str, media_type: i32, formats: &[i32]) -> Self {
        let mut p = Self::new(name, media_type);
        p.formats = formats.to_vec();
        p
    }
}

/// Negotiated link parameters.
#[derive(Debug, Clone, Default)]
pub struct Link {
    pub media_type: i32,
    pub format: i32,
    /// video
    pub w: i32,
    pub h: i32,
    pub time_base: AVRational,
    /// audio
    pub sample_rate: i32,
    pub channels: i32,
    pub channel_layout: u64,
    // upstream bookkeeping
    pub incfg_formats: Vec<i32>,
    pub outcfg_formats: Vec<i32>,
}

impl Link {
    pub fn new(media_type: i32) -> Self {
        Self {
            media_type,
            format: -1,
            ..Default::default()
        }
    }
}

/// Filter instance trait (activate/pull model simplified to push chain:
/// `filter_frame` transforms one frame; graph runner pulls sequentially).
pub trait FilterInstance {
    fn name(&self) -> &str;
    fn inputs(&self) -> &[FilterPad];
    fn outputs(&self) -> &[FilterPad];
    /// Negotiate output format given input link (default: passthrough first format).
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        Vec::new()
    }
    fn configure(&mut self, _in_link: &Link) -> Result<(), i32> {
        Ok(())
    }
    fn filter_frame(&mut self, in_link: &Link, frame: AVFrame) -> Result<AVFrame, i32>;
    fn uninit(&mut self) {}
}

/// Graph node (filter instance + links).
pub struct Node {
    pub filter: Box<dyn FilterInstance>,
    pub in_link: Option<Link>,
    pub out_link: Option<Link>,
    pub instance_name: String,
    /// upstream labels for split/merge wiring (graphparser [label] support subset)
    pub output_label: Option<String>,
    pub input_label: Option<String>,
}

/// Filter graph: ordered linear chain (wave-3 scope: chains. Split/merge
/// labels parse but execution is linear-through; documented limitation).
pub struct FilterGraph {
    pub nodes: Vec<Node>,
    /// auto-inserted conversion filters (recorded for log parity)
    pub inserted: Vec<String>,
    threads: usize,
}

impl FilterGraph {
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            inserted: Vec::new(),
            threads: 1,
        }
    }

    pub fn set_threads(&mut self, n: usize) {
        self.threads = n.max(1);
    }

    pub fn add(&mut self, filter: Box<dyn FilterInstance>, instance_name: &str) {
        self.nodes.push(Node {
            filter,
            in_link: None,
            out_link: None,
            instance_name: instance_name.to_string(),
            output_label: None,
            input_label: None,
        });
    }

    /// Fetch-or-insert a conversion between two adjacent links when formats
    /// disagree (CLI configure_filtergraph behavior: insert scale / aresample).
    /// Returns true if inserted. Log lines mirror upstream wording shape.
    pub fn maybe_insert_conversion(
        &mut self,
        upstream_fmt: i32,
        downstream_pads: &[i32],
        media_type: i32,
        log: &mut Vec<String>,
    ) -> bool {
        if downstream_pads.contains(&upstream_fmt) || downstream_pads.is_empty() {
            return false;
        }
        if media_type == MEDIA_VIDEO {
            log.push(format!(
                "[auto_scaler] auto-inserting scale filter at index {}",
                self.nodes.len()
            ));
            self.inserted.push("scale".to_string());
            true
        } else {
            log.push(format!(
                "[auto_aresample] auto-inserting aresample filter at index {}",
                self.nodes.len()
            ));
            self.inserted.push("aresample".to_string());
            true
        }
    }

    /// `avfilter_graph_config` subset for a linear chain:
    /// seed first input link from buffersrc params, then for each filter:
    /// reduce formats (intersection of outcfg/incfg), pick best vs ref.
    pub fn config(
        &mut self,
        mut link: Link,
    ) -> Result<(), i32> {
        // link carries source formats in incfg_formats (buffersrc params)
        for node in self.nodes.iter_mut() {
            // reduce: link format must be in filter input formats if specified
            let in_pads = node.filter.inputs();
            if !in_pads.is_empty() && !in_pads[0].formats.is_empty() && !in_pads[0].formats.contains(&link.format) {
                if link.media_type == MEDIA_VIDEO {
                    // upstream would auto-insert scale in ffmpeg_opt layer; graph config alone errors later at pick.
                    // Here: pick best supported vs current (acts as inserted scale for format dimension).
                    let mut best = -1i32;
                    for &f in &in_pads[0].formats {
                        best = av_find_best_pix_fmt_of_2(best, f, link.format, false);
                    }
                    link.format = best;
                    self.inserted.push("scale".to_string());
                } else {
                    let mut best = -1i32;
                    for &f in &in_pads[0].formats {
                        best = find_best_sample_fmt_of_2(best, f, link.format);
                    }
                    if best < 0 {
                        best = in_pads[0].formats[0];
                    }
                    link.format = best;
                    self.inserted.push("aresample".to_string());
                }
            }
            node.in_link = Some(link.clone());
            node.filter.configure(&link)?;
            // output format negotiation
            let out_fmts = node.filter.query_formats(link.format);
            let mut out_link = link.clone();
            if !out_fmts.is_empty() {
                let best = if link.media_type == MEDIA_VIDEO {
                    let mut b = -1i32;
                    for &f in &out_fmts {
                        b = av_find_best_pix_fmt_of_2(b, f, link.format, false);
                    }
                    b
                } else {
                    let mut b = -1i32;
                    for &f in &out_fmts {
                        b = find_best_sample_fmt_of_2(b, f, link.format);
                    }
                    if b < 0 { out_fmts[0] } else { b }
                };
                out_link.format = best;
            }
            // dimensions propagate (scale filter updates via configure-side query: handled by concrete filter writing back through query_formats? For scale, dimensions come from its own params - stored on node via configure return in link.w/h already updated by filter's internal state exposed via out_link override below.)
            node.out_link = Some(out_link.clone());
            link = out_link;
        }
        let _ = get_pix_fmt_score; // (scoring exercised via find_best helpers)
        Ok(())
    }

    /// Push one frame through the chain (buffersink pulls; here push-forward).
    pub fn push_frame(&mut self, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut cur = frame;
        let mut cur_link = self.nodes.first().and_then(|n| n.in_link.clone()).unwrap_or_default();
        for node in self.nodes.iter_mut() {
            if let Some(il) = &node.in_link {
                cur_link = il.clone();
            }
            cur = node.filter.filter_frame(&cur_link, cur)?;
            if let Some(ol) = &node.out_link {
                cur_link = ol.clone();
            }
        }
        Ok(cur)
    }

    /// Drain-friendly: process all frames in order.
    pub fn process(&mut self, frames: VecDeque<AVFrame>) -> Result<Vec<AVFrame>, i32> {
        let mut out = Vec::new();
        for f in frames {
            out.push(self.push_frame(f)?);
        }
        Ok(out)
    }

    pub fn threads(&self) -> usize {
        self.threads
    }
}

impl Default for FilterGraph {
    fn default() -> Self {
        Self::new()
    }
}

/// Shared scoring helper for concrete filters (format lists).
pub fn best_video_format(candidates: &[i32], src: i32) -> i32 {
    let mut best = -1i32;
    for &f in candidates {
        best = av_find_best_pix_fmt_of_2(best, f, src, false);
    }
    best
}

pub fn best_audio_format(candidates: &[i32], src: i32) -> i32 {
    let mut best = -1i32;
    for &f in candidates {
        best = find_best_sample_fmt_of_2(best, f, src);
    }
    if best < 0 && !candidates.is_empty() {
        candidates[0]
    } else {
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::pixfmt::*;

    struct IdentityV;
    impl FilterInstance for IdentityV {
        fn name(&self) -> &str { "null" }
        fn inputs(&self) -> &[FilterPad] { &[] }
        fn outputs(&self) -> &[FilterPad] { &[] }
        fn filter_frame(&mut self, _l: &Link, f: AVFrame) -> Result<AVFrame, i32> { Ok(f) }
    }

    #[test]
    fn chain_identity() {
        let mut g = FilterGraph::new();
        g.add(Box::new(IdentityV), "null");
        let mut link = Link::new(MEDIA_VIDEO);
        link.format = AV_PIX_FMT_YUV420P;
        link.w = 64;
        link.h = 48;
        g.config(link).unwrap();
        let f = AVFrame::new();
        let out = g.push_frame(f).unwrap();
        assert_eq!(out.format, -1);
    }
}
