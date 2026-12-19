//! `rustmpeg-filter` — libavfilter core: graph/negotiation plus
//! null/format/scale/aresample filters. Graph parsing (graphparser.c)
//! for filter_complex chains lands incrementally; `parse_chain` handles
//! comma-separated linear chains with labels stripped (wave-3 subset).

#![forbid(unsafe_code)]

pub mod filters;
pub mod filters2;
pub mod filters3;
pub mod filters4;
pub mod filters5;
pub mod filters6;
pub mod filters7;
pub mod filters8;
pub mod filters9;
pub mod filters10;
pub mod filters11;
pub mod filters12;
pub mod filters13;
pub mod filters14;
pub mod filters15;
pub mod filters16;
pub mod filters17;
pub mod filters18;
pub mod filters19;
pub mod filters20;
pub mod filters21;
pub mod filters22;
pub mod filters23;
pub mod filters24;
pub mod filters25;
pub mod filters26;
pub mod filters27;
pub mod filters28;
pub mod filters29;
pub mod filters30;
pub mod filters31;
pub mod filters32;
pub mod filters33;
pub mod filters34;
pub mod filters35;
pub mod filters36;
pub mod filters37;
pub mod filters38;
pub mod filters39;
pub mod filters40;
pub mod filters41;
pub mod filters42;
pub mod filters43;
pub mod filters44;
pub mod filters45;
pub mod filters46;
pub mod filters47;
pub mod filters48;
pub mod filters49;
pub mod filters50;
pub mod filters51;
pub mod filters52;
pub mod filters53;
pub mod filters54;
pub mod filters55;
pub mod filters56;
pub mod filters57;
pub mod filters58;
pub mod graph;

pub use filters::{create_filter, AresampleFilter, FormatFilter, NullFilter, ScaleFilter};
pub use filters2::{
    parse_color, parse_volume_factor, CropFilter, HFlipFilter, PadFilter, TransposeFilter,
    VFlipFilter, VolumeFilter,
};
pub use graph::{best_audio_format, best_video_format, FilterGraph, FilterInstance, FilterPad, Link};

/// Parse a linear filter chain string (`a=...,b=...` with `[label]` prefixes
/// ignored for execution) into a configured graph. Input link seeds formats.
pub fn parse_chain(spec: &str, seed: crate::graph::Link) -> Result<FilterGraph, i32> {
    let mut graph = FilterGraph::new();
    for part in split_chain(spec) {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        // strip [label] prefix/suffix
        let p = p.trim_start_matches(|c: char| c == '[');
        let p = match p.find(']') {
            Some(i) => &p[i + 1..],
            None => p,
        };
        let p = match p.find('[') {
            Some(i) => &p[..i],
            None => p,
        };
        if p.is_empty() {
            continue;
        }
        let (nm, _) = p.split_once('=').map(|(n, a)| (n, Some(a))).unwrap_or((p, None));
        graph.add(create_filter(p)?, nm.trim());
    }
    graph.config(seed)?;
    Ok(graph)
}

fn split_chain(spec: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut esc = false;
    for c in spec.chars() {
        if esc {
            cur.push(c);
            esc = false;
            continue;
        }
        match c {
            '\\' => esc = true,
            '[' => { depth += 1; cur.push(c); }
            ']' => { depth -= 1; cur.push(c); }
            ',' if depth <= 0 => { out.push(std::mem::take(&mut cur)); }
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::pixfmt::*;

    #[test]
    fn parse_linear_chain() {
        let mut seed = crate::graph::Link::new(crate::graph::MEDIA_VIDEO);
        seed.format = AV_PIX_FMT_YUV420P;
        seed.w = 64;
        seed.h = 48;
        let g = parse_chain("scale=32:24,format=pix_fmts=rgb24", seed).unwrap();
        assert_eq!(g.nodes.len(), 2);
    }
}
