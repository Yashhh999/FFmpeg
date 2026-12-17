//! Minimal `AVChannelLayout` port of `libavutil/channel_layout.c` pieces
//! needed by libswresample: native-mask and custom layouts, subset,
//! index<->channel mapping, comparison, validation and the standard
//! default layout table.
//!
//! Channel ids follow `enum AVChannel` (channel_layout.h); masks are
//! `1 << id` in `u64`.

/// `enum AVChannel` values used by swresample.
pub const AV_CHAN_NONE: i32 = -1;
pub const AV_CHAN_FRONT_LEFT: i32 = 0;
pub const AV_CHAN_FRONT_RIGHT: i32 = 1;
pub const AV_CHAN_FRONT_CENTER: i32 = 2;
pub const AV_CHAN_LOW_FREQUENCY: i32 = 3;
pub const AV_CHAN_BACK_LEFT: i32 = 4;
pub const AV_CHAN_BACK_RIGHT: i32 = 5;
pub const AV_CHAN_FRONT_LEFT_OF_CENTER: i32 = 6;
pub const AV_CHAN_FRONT_RIGHT_OF_CENTER: i32 = 7;
pub const AV_CHAN_BACK_CENTER: i32 = 8;
pub const AV_CHAN_SIDE_LEFT: i32 = 9;
pub const AV_CHAN_SIDE_RIGHT: i32 = 10;
pub const AV_CHAN_TOP_CENTER: i32 = 11;
pub const AV_CHAN_TOP_FRONT_LEFT: i32 = 12;
pub const AV_CHAN_TOP_FRONT_CENTER: i32 = 13;
pub const AV_CHAN_TOP_FRONT_RIGHT: i32 = 14;
pub const AV_CHAN_TOP_BACK_LEFT: i32 = 15;
pub const AV_CHAN_TOP_BACK_CENTER: i32 = 16;
pub const AV_CHAN_TOP_BACK_RIGHT: i32 = 17;
pub const AV_CHAN_STEREO_LEFT: i32 = 29;
pub const AV_CHAN_STEREO_RIGHT: i32 = 30;
pub const AV_CHAN_WIDE_LEFT: i32 = 31;
pub const AV_CHAN_WIDE_RIGHT: i32 = 32;
pub const AV_CHAN_SURROUND_DIRECT_LEFT: i32 = 33;
pub const AV_CHAN_SURROUND_DIRECT_RIGHT: i32 = 34;
pub const AV_CHAN_LOW_FREQUENCY_2: i32 = 35;
pub const AV_CHAN_TOP_SIDE_LEFT: i32 = 36;
pub const AV_CHAN_TOP_SIDE_RIGHT: i32 = 37;
pub const AV_CHAN_BOTTOM_FRONT_CENTER: i32 = 38;
pub const AV_CHAN_BOTTOM_FRONT_LEFT: i32 = 39;
pub const AV_CHAN_BOTTOM_FRONT_RIGHT: i32 = 40;
pub const AV_CHAN_UNUSED: i32 = 0x200;
pub const AV_CHAN_UNKNOWN: i32 = 0x300;

/// Native channel masks (channel_layout.h `AV_CH_*`).
pub const AV_CH_FRONT_LEFT: u64 = 1 << AV_CHAN_FRONT_LEFT;
pub const AV_CH_FRONT_RIGHT: u64 = 1 << AV_CHAN_FRONT_RIGHT;
pub const AV_CH_FRONT_CENTER: u64 = 1 << AV_CHAN_FRONT_CENTER;
pub const AV_CH_LOW_FREQUENCY: u64 = 1 << AV_CHAN_LOW_FREQUENCY;
pub const AV_CH_BACK_LEFT: u64 = 1 << AV_CHAN_BACK_LEFT;
pub const AV_CH_BACK_RIGHT: u64 = 1 << AV_CHAN_BACK_RIGHT;
pub const AV_CH_FRONT_LEFT_OF_CENTER: u64 = 1 << AV_CHAN_FRONT_LEFT_OF_CENTER;
pub const AV_CH_FRONT_RIGHT_OF_CENTER: u64 = 1 << AV_CHAN_FRONT_RIGHT_OF_CENTER;
pub const AV_CH_BACK_CENTER: u64 = 1 << AV_CHAN_BACK_CENTER;
pub const AV_CH_SIDE_LEFT: u64 = 1 << AV_CHAN_SIDE_LEFT;
pub const AV_CH_SIDE_RIGHT: u64 = 1 << AV_CHAN_SIDE_RIGHT;
pub const AV_CH_TOP_CENTER: u64 = 1 << AV_CHAN_TOP_CENTER;
pub const AV_CH_TOP_FRONT_LEFT: u64 = 1 << AV_CHAN_TOP_FRONT_LEFT;
pub const AV_CH_TOP_FRONT_CENTER: u64 = 1 << AV_CHAN_TOP_FRONT_CENTER;
pub const AV_CH_TOP_FRONT_RIGHT: u64 = 1 << AV_CHAN_TOP_FRONT_RIGHT;
pub const AV_CH_TOP_BACK_LEFT: u64 = 1 << AV_CHAN_TOP_BACK_LEFT;
pub const AV_CH_TOP_BACK_CENTER: u64 = 1 << AV_CHAN_TOP_BACK_CENTER;
pub const AV_CH_TOP_BACK_RIGHT: u64 = 1 << AV_CHAN_TOP_BACK_RIGHT;
pub const AV_CH_STEREO_LEFT: u64 = 1 << AV_CHAN_STEREO_LEFT;
pub const AV_CH_STEREO_RIGHT: u64 = 1 << AV_CHAN_STEREO_RIGHT;
pub const AV_CH_WIDE_LEFT: u64 = 1 << AV_CHAN_WIDE_LEFT;
pub const AV_CH_WIDE_RIGHT: u64 = 1 << AV_CHAN_WIDE_RIGHT;
pub const AV_CH_LOW_FREQUENCY_2: u64 = 1 << AV_CHAN_LOW_FREQUENCY_2;
pub const AV_CH_TOP_SIDE_LEFT: u64 = 1 << AV_CHAN_TOP_SIDE_LEFT;
pub const AV_CH_TOP_SIDE_RIGHT: u64 = 1 << AV_CHAN_TOP_SIDE_RIGHT;
pub const AV_CH_BOTTOM_FRONT_CENTER: u64 = 1 << AV_CHAN_BOTTOM_FRONT_CENTER;
pub const AV_CH_BOTTOM_FRONT_LEFT: u64 = 1 << AV_CHAN_BOTTOM_FRONT_LEFT;
pub const AV_CH_BOTTOM_FRONT_RIGHT: u64 = 1 << AV_CHAN_BOTTOM_FRONT_RIGHT;

pub const AV_CH_LAYOUT_MONO: u64 = AV_CH_FRONT_CENTER;
pub const AV_CH_LAYOUT_STEREO: u64 = AV_CH_FRONT_LEFT | AV_CH_FRONT_RIGHT;
pub const AV_CH_LAYOUT_2POINT1: u64 = AV_CH_LAYOUT_STEREO | AV_CH_LOW_FREQUENCY;
pub const AV_CH_LAYOUT_2_1: u64 = AV_CH_LAYOUT_STEREO | AV_CH_BACK_CENTER;
pub const AV_CH_LAYOUT_SURROUND: u64 = AV_CH_LAYOUT_STEREO | AV_CH_FRONT_CENTER;
pub const AV_CH_LAYOUT_3POINT1: u64 = AV_CH_LAYOUT_SURROUND | AV_CH_LOW_FREQUENCY;
pub const AV_CH_LAYOUT_4POINT0: u64 = AV_CH_LAYOUT_SURROUND | AV_CH_BACK_CENTER;
pub const AV_CH_LAYOUT_4POINT1: u64 = AV_CH_LAYOUT_4POINT0 | AV_CH_LOW_FREQUENCY;
pub const AV_CH_LAYOUT_2_2: u64 = AV_CH_LAYOUT_STEREO | AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT;
pub const AV_CH_LAYOUT_QUAD: u64 = AV_CH_LAYOUT_STEREO | AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT;
pub const AV_CH_LAYOUT_5POINT0: u64 = AV_CH_LAYOUT_SURROUND | AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT;
pub const AV_CH_LAYOUT_5POINT1: u64 = AV_CH_LAYOUT_5POINT0 | AV_CH_LOW_FREQUENCY;
pub const AV_CH_LAYOUT_5POINT0_BACK: u64 = AV_CH_LAYOUT_SURROUND | AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT;
pub const AV_CH_LAYOUT_5POINT1_BACK: u64 = AV_CH_LAYOUT_5POINT0_BACK | AV_CH_LOW_FREQUENCY;
pub const AV_CH_LAYOUT_6POINT0: u64 = AV_CH_LAYOUT_5POINT0 | AV_CH_BACK_CENTER;
pub const AV_CH_LAYOUT_6POINT0_FRONT: u64 = AV_CH_LAYOUT_2_2
    | AV_CH_FRONT_LEFT_OF_CENTER
    | AV_CH_FRONT_RIGHT_OF_CENTER;
pub const AV_CH_LAYOUT_HEXAGONAL: u64 = AV_CH_LAYOUT_5POINT0_BACK | AV_CH_BACK_CENTER;
pub const AV_CH_LAYOUT_3POINT1POINT2: u64 =
    AV_CH_LAYOUT_3POINT1 | AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT;
pub const AV_CH_LAYOUT_6POINT1: u64 = AV_CH_LAYOUT_5POINT1 | AV_CH_BACK_CENTER;
pub const AV_CH_LAYOUT_6POINT1_BACK: u64 = AV_CH_LAYOUT_5POINT1_BACK | AV_CH_BACK_CENTER;
pub const AV_CH_LAYOUT_6POINT1_FRONT: u64 = AV_CH_LAYOUT_6POINT0_FRONT | AV_CH_LOW_FREQUENCY;
pub const AV_CH_LAYOUT_7POINT0: u64 = AV_CH_LAYOUT_5POINT0 | AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT;
pub const AV_CH_LAYOUT_7POINT0_FRONT: u64 = AV_CH_LAYOUT_5POINT0
    | AV_CH_FRONT_LEFT_OF_CENTER
    | AV_CH_FRONT_RIGHT_OF_CENTER;
pub const AV_CH_LAYOUT_7POINT1: u64 = AV_CH_LAYOUT_5POINT1 | AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT;
pub const AV_CH_LAYOUT_7POINT1_WIDE: u64 = AV_CH_LAYOUT_5POINT1
    | AV_CH_FRONT_LEFT_OF_CENTER
    | AV_CH_FRONT_RIGHT_OF_CENTER;
pub const AV_CH_LAYOUT_7POINT1_WIDE_BACK: u64 = AV_CH_LAYOUT_5POINT1_BACK
    | AV_CH_FRONT_LEFT_OF_CENTER
    | AV_CH_FRONT_RIGHT_OF_CENTER;
pub const AV_CH_LAYOUT_5POINT1POINT2: u64 =
    AV_CH_LAYOUT_5POINT1 | AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT;
pub const AV_CH_LAYOUT_5POINT1POINT2_BACK: u64 =
    AV_CH_LAYOUT_5POINT1_BACK | AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT;
pub const AV_CH_LAYOUT_OCTAGONAL: u64 =
    AV_CH_LAYOUT_5POINT0 | AV_CH_BACK_LEFT | AV_CH_BACK_CENTER | AV_CH_BACK_RIGHT;
pub const AV_CH_LAYOUT_CUBE: u64 = AV_CH_LAYOUT_QUAD
    | AV_CH_TOP_FRONT_LEFT
    | AV_CH_TOP_FRONT_RIGHT
    | AV_CH_TOP_BACK_LEFT
    | AV_CH_TOP_BACK_RIGHT;
pub const AV_CH_LAYOUT_5POINT1POINT4: u64 =
    AV_CH_LAYOUT_5POINT1POINT2 | AV_CH_TOP_BACK_LEFT | AV_CH_TOP_BACK_RIGHT;
pub const AV_CH_LAYOUT_5POINT1POINT6: u64 =
    AV_CH_LAYOUT_5POINT1POINT4 | AV_CH_TOP_FRONT_CENTER | AV_CH_TOP_CENTER;
pub const AV_CH_LAYOUT_7POINT1POINT2: u64 =
    AV_CH_LAYOUT_7POINT1 | AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT;
pub const AV_CH_LAYOUT_7POINT1POINT4: u64 =
    AV_CH_LAYOUT_7POINT1POINT2 | AV_CH_TOP_BACK_LEFT | AV_CH_TOP_BACK_RIGHT;
pub const AV_CH_LAYOUT_7POINT1POINT6: u64 =
    AV_CH_LAYOUT_7POINT1POINT4 | AV_CH_TOP_FRONT_CENTER | AV_CH_TOP_CENTER;
pub const AV_CH_LAYOUT_7POINT2POINT3: u64 =
    AV_CH_LAYOUT_7POINT1POINT2 | AV_CH_TOP_BACK_CENTER | AV_CH_LOW_FREQUENCY_2;
pub const AV_CH_LAYOUT_9POINT1POINT4: u64 = AV_CH_LAYOUT_7POINT1POINT4
    | AV_CH_FRONT_LEFT_OF_CENTER
    | AV_CH_FRONT_RIGHT_OF_CENTER;
pub const AV_CH_LAYOUT_9POINT1POINT6: u64 =
    AV_CH_LAYOUT_9POINT1POINT4 | AV_CH_TOP_SIDE_LEFT | AV_CH_TOP_SIDE_RIGHT;
pub const AV_CH_LAYOUT_HEXADECAGONAL: u64 = AV_CH_LAYOUT_OCTAGONAL
    | AV_CH_WIDE_LEFT
    | AV_CH_WIDE_RIGHT
    | AV_CH_TOP_BACK_LEFT
    | AV_CH_TOP_BACK_RIGHT
    | AV_CH_TOP_BACK_CENTER
    | AV_CH_TOP_FRONT_CENTER
    | AV_CH_TOP_FRONT_LEFT
    | AV_CH_TOP_FRONT_RIGHT;
pub const AV_CH_LAYOUT_BINAURAL: u64 = 1 << 61 | 1 << 62;
pub const AV_CH_LAYOUT_STEREO_DOWNMIX: u64 = AV_CH_STEREO_LEFT | AV_CH_STEREO_RIGHT;
pub const AV_CH_LAYOUT_22POINT2: u64 = AV_CH_LAYOUT_9POINT1POINT6
    | AV_CH_BACK_CENTER
    | AV_CH_LOW_FREQUENCY_2
    | AV_CH_TOP_FRONT_CENTER
    | AV_CH_TOP_CENTER
    | AV_CH_TOP_BACK_CENTER
    | AV_CH_BOTTOM_FRONT_CENTER
    | AV_CH_BOTTOM_FRONT_LEFT
    | AV_CH_BOTTOM_FRONT_RIGHT;

/// `enum AVChannelOrder`.
pub const AV_CHANNEL_ORDER_UNSPEC: i32 = 0;
pub const AV_CHANNEL_ORDER_NATIVE: i32 = 1;
pub const AV_CHANNEL_ORDER_CUSTOM: i32 = 2;
pub const AV_CHANNEL_ORDER_AMBISONIC: i32 = 3;

/// `AVChannelLayout`: mask-based (NATIVE/AMBISONIC), UNSPEC or CUSTOM map.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct AVChannelLayout {
    pub order: i32,
    pub nb_channels: i32,
    pub mask: u64,
    pub map: Vec<i32>,
}

impl AVChannelLayout {
    #[inline]
    pub fn unspecified() -> Self {
        Self {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels: 0,
            mask: 0,
            map: Vec::new(),
        }
    }

    /// `AV_CHANNEL_LAYOUT_MASK(nb, mask)`.
    #[inline]
    pub fn from_mask(nb_channels: i32, mask: u64) -> Self {
        Self {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels,
            mask,
            map: Vec::new(),
        }
    }

    /// `av_channel_layout_from_mask` (0 for empty mask → error).
    pub fn from_mask_checked(mask: u64) -> Option<Self> {
        if mask == 0 {
            return None;
        }
        Some(Self::from_mask(mask.count_ones() as i32, mask))
    }

    pub fn mono() -> Self {
        Self::from_mask(1, AV_CH_LAYOUT_MONO)
    }

    pub fn stereo() -> Self {
        Self::from_mask(2, AV_CH_LAYOUT_STEREO)
    }

    pub fn is_unspec(&self) -> bool {
        self.order == AV_CHANNEL_ORDER_UNSPEC
    }
}

/// `av_channel_layout_check`.
pub fn av_channel_layout_check(l: &AVChannelLayout) -> bool {
    if l.nb_channels <= 0 {
        return false;
    }
    match l.order {
        AV_CHANNEL_ORDER_NATIVE => l.mask.count_ones() as i32 == l.nb_channels,
        AV_CHANNEL_ORDER_CUSTOM => {
            !l.map.is_empty() && l.map.iter().all(|&id| id != AV_CHAN_NONE)
        }
        AV_CHANNEL_ORDER_AMBISONIC => (l.mask.count_ones() as i32) < l.nb_channels,
        AV_CHANNEL_ORDER_UNSPEC => true,
        _ => false,
    }
}

/// `av_channel_layout_channel_from_index`; AV_CHAN_NONE when out of range.
pub fn av_channel_layout_channel_from_index(l: &AVChannelLayout, idx: u32) -> i32 {
    if idx >= l.nb_channels as u32 {
        return AV_CHAN_NONE;
    }
    match l.order {
        AV_CHANNEL_ORDER_CUSTOM => l.map.get(idx as usize).copied().unwrap_or(AV_CHAN_NONE),
        AV_CHANNEL_ORDER_AMBISONIC | AV_CHANNEL_ORDER_NATIVE => {
            let mut i = idx;
            for bit in 0..64 {
                if (1u64 << bit) & l.mask != 0 {
                    if i == 0 {
                        return bit;
                    }
                    i -= 1;
                }
            }
            AV_CHAN_NONE
        }
        _ => AV_CHAN_NONE,
    }
}

/// `av_channel_layout_index_from_channel`; -1 (EINVAL) when absent.
pub fn av_channel_layout_index_from_channel(l: &AVChannelLayout, channel: i32) -> i32 {
    if channel == AV_CHAN_NONE {
        return -1;
    }
    match l.order {
        AV_CHANNEL_ORDER_CUSTOM => l
            .map
            .iter()
            .position(|&id| id == channel)
            .map(|p| p as i32)
            .unwrap_or(-1),
        AV_CHANNEL_ORDER_AMBISONIC | AV_CHANNEL_ORDER_NATIVE => {
            if !(0..64).contains(&channel) || l.mask & (1u64 << channel) == 0 {
                return -1;
            }
            let lower = l.mask & ((1u64 << channel) - 1);
            lower.count_ones() as i32
        }
        _ => -1,
    }
}

/// `av_channel_layout_subset`.
pub fn av_channel_layout_subset(l: &AVChannelLayout, mask: u64) -> u64 {
    match l.order {
        AV_CHANNEL_ORDER_NATIVE | AV_CHANNEL_ORDER_AMBISONIC => l.mask & mask,
        AV_CHANNEL_ORDER_CUSTOM => {
            let mut ret = 0u64;
            for i in 0..64 {
                if mask & (1u64 << i) != 0 && av_channel_layout_index_from_channel(l, i) >= 0 {
                    ret |= 1u64 << i;
                }
            }
            ret
        }
        _ => 0,
    }
}

/// `av_channel_layout_compare` (0 = equal, 1 = different).
pub fn av_channel_layout_compare(a: &AVChannelLayout, b: &AVChannelLayout) -> i32 {
    if a.nb_channels != b.nb_channels {
        return 1;
    }
    if (a.order == AV_CHANNEL_ORDER_UNSPEC) != (b.order == AV_CHANNEL_ORDER_UNSPEC) {
        return 1;
    } else if a.order == AV_CHANNEL_ORDER_UNSPEC {
        return 0;
    }
    if (a.order == AV_CHANNEL_ORDER_NATIVE || a.order == AV_CHANNEL_ORDER_AMBISONIC)
        && a.order == b.order
    {
        return (a.mask != b.mask) as i32;
    }
    for i in 0..a.nb_channels {
        if av_channel_layout_channel_from_index(a, i as u32)
            != av_channel_layout_channel_from_index(b, i as u32)
        {
            return 1;
        }
    }
    0
}

/// Standard default layout table (channel_layout_map order matters: the
/// first entry with a matching channel count wins).
const DEFAULT_TABLE: &[(i32, u64)] = &[
    (1, AV_CH_LAYOUT_MONO),
    (2, AV_CH_LAYOUT_STEREO),
    (3, AV_CH_LAYOUT_2POINT1),
    (3, AV_CH_LAYOUT_SURROUND),
    (3, AV_CH_LAYOUT_2_1),
    (4, AV_CH_LAYOUT_4POINT0),
    (4, AV_CH_LAYOUT_QUAD),
    (4, AV_CH_LAYOUT_2_2),
    (4, AV_CH_LAYOUT_3POINT1),
    (5, AV_CH_LAYOUT_5POINT0_BACK),
    (5, AV_CH_LAYOUT_5POINT0),
    (5, AV_CH_LAYOUT_4POINT1),
    (6, AV_CH_LAYOUT_5POINT1_BACK),
    (6, AV_CH_LAYOUT_5POINT1),
    (6, AV_CH_LAYOUT_6POINT0),
    (6, AV_CH_LAYOUT_6POINT0_FRONT),
    (6, AV_CH_LAYOUT_3POINT1POINT2),
    (6, AV_CH_LAYOUT_HEXAGONAL),
    (7, AV_CH_LAYOUT_6POINT1),
    (7, AV_CH_LAYOUT_6POINT1_BACK),
    (7, AV_CH_LAYOUT_6POINT1_FRONT),
    (7, AV_CH_LAYOUT_7POINT0),
    (7, AV_CH_LAYOUT_7POINT0_FRONT),
    (8, AV_CH_LAYOUT_7POINT1),
    (8, AV_CH_LAYOUT_7POINT1_WIDE_BACK),
    (8, AV_CH_LAYOUT_7POINT1_WIDE),
    (8, AV_CH_LAYOUT_5POINT1POINT2),
    (8, AV_CH_LAYOUT_5POINT1POINT2_BACK),
    (8, AV_CH_LAYOUT_OCTAGONAL),
    (8, AV_CH_LAYOUT_CUBE),
    (10, AV_CH_LAYOUT_5POINT1POINT4),
    (12, AV_CH_LAYOUT_5POINT1POINT6),
    (10, AV_CH_LAYOUT_7POINT1POINT2),
    (12, AV_CH_LAYOUT_7POINT1POINT4),
    (14, AV_CH_LAYOUT_7POINT1POINT6),
    (12, AV_CH_LAYOUT_7POINT2POINT3),
    (14, AV_CH_LAYOUT_9POINT1POINT4),
    (16, AV_CH_LAYOUT_9POINT1POINT6),
    (16, AV_CH_LAYOUT_HEXADECAGONAL),
    (2, AV_CH_LAYOUT_BINAURAL),
    (2, AV_CH_LAYOUT_STEREO_DOWNMIX),
    (24, AV_CH_LAYOUT_22POINT2),
];

/// `av_channel_layout_default`.
pub fn av_channel_layout_default(nb_channels: i32) -> AVChannelLayout {
    for &(n, mask) in DEFAULT_TABLE {
        if n == nb_channels {
            return AVChannelLayout::from_mask(nb_channels, mask);
        }
    }
    AVChannelLayout {
        order: AV_CHANNEL_ORDER_UNSPEC,
        nb_channels,
        ..Default::default()
    }
}

/// `av_channel_layout_describe` subset (debug/log strings only).
pub fn av_channel_layout_describe(l: &AVChannelLayout) -> String {
    match l.order {
        AV_CHANNEL_ORDER_UNSPEC => format!("{} channels", l.nb_channels),
        AV_CHANNEL_ORDER_NATIVE | AV_CHANNEL_ORDER_AMBISONIC => {
            for &(n, mask) in DEFAULT_TABLE {
                if n == l.nb_channels && mask == l.mask {
                    return format!("{} channels ({})", l.nb_channels, layout_name(mask));
                }
            }
            format!("{} channels (0x{:x})", l.nb_channels, l.mask)
        }
        AV_CHANNEL_ORDER_CUSTOM => {
            let names: Vec<String> = l.map.iter().map(|&c| channel_name(c).to_string()).collect();
            format!("{} channels ({})", l.nb_channels, names.join("+"))
        }
        _ => "invalid".to_string(),
    }
}

fn layout_name(mask: u64) -> &'static str {
    match mask {
        AV_CH_LAYOUT_MONO => "mono",
        AV_CH_LAYOUT_STEREO => "stereo",
        AV_CH_LAYOUT_2POINT1 => "2.1",
        AV_CH_LAYOUT_SURROUND => "3.0",
        AV_CH_LAYOUT_2_1 => "3.0(back)",
        AV_CH_LAYOUT_4POINT0 => "4.0",
        AV_CH_LAYOUT_QUAD => "quad",
        AV_CH_LAYOUT_2_2 => "quad(side)",
        AV_CH_LAYOUT_3POINT1 => "3.1",
        AV_CH_LAYOUT_5POINT0_BACK => "5.0",
        AV_CH_LAYOUT_5POINT0 => "5.0(side)",
        AV_CH_LAYOUT_4POINT1 => "4.1",
        AV_CH_LAYOUT_5POINT1_BACK => "5.1",
        AV_CH_LAYOUT_5POINT1 => "5.1(side)",
        _ => "unknown",
    }
}

fn channel_name(id: i32) -> &'static str {
    match id {
        AV_CHAN_FRONT_LEFT => "FL",
        AV_CHAN_FRONT_RIGHT => "FR",
        AV_CHAN_FRONT_CENTER => "FC",
        AV_CHAN_LOW_FREQUENCY => "LFE",
        AV_CHAN_BACK_LEFT => "BL",
        AV_CHAN_BACK_RIGHT => "BR",
        AV_CHAN_FRONT_LEFT_OF_CENTER => "FLC",
        AV_CHAN_FRONT_RIGHT_OF_CENTER => "FRC",
        AV_CHAN_BACK_CENTER => "BC",
        AV_CHAN_SIDE_LEFT => "SL",
        AV_CHAN_SIDE_RIGHT => "SR",
        AV_CHAN_TOP_CENTER => "TC",
        AV_CHAN_TOP_FRONT_LEFT => "TFL",
        AV_CHAN_TOP_FRONT_CENTER => "TFC",
        AV_CHAN_TOP_FRONT_RIGHT => "TFR",
        AV_CHAN_TOP_BACK_LEFT => "TBL",
        AV_CHAN_TOP_BACK_CENTER => "TBC",
        AV_CHAN_TOP_BACK_RIGHT => "TBR",
        AV_CHAN_LOW_FREQUENCY_2 => "LFE2",
        _ => "?",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_and_indices() {
        let st = AVChannelLayout::stereo();
        assert!(av_channel_layout_check(&st));
        assert_eq!(av_channel_layout_subset(&st, u64::MAX), AV_CH_LAYOUT_STEREO);
        assert_eq!(av_channel_layout_index_from_channel(&st, 0), 0);
        assert_eq!(av_channel_layout_index_from_channel(&st, 1), 1);
        assert_eq!(av_channel_layout_index_from_channel(&st, 2), -1);
        assert_eq!(av_channel_layout_channel_from_index(&st, 1), 1);
        assert_eq!(av_channel_layout_compare(&st, &AVChannelLayout::stereo()), 0);
        assert_eq!(av_channel_layout_compare(&st, &AVChannelLayout::mono()), 1);
        assert_eq!(av_channel_layout_default(3).mask, AV_CH_LAYOUT_2POINT1);
        assert_eq!(av_channel_layout_default(8).mask, AV_CH_LAYOUT_7POINT1);
        let custom = AVChannelLayout {
            order: AV_CHANNEL_ORDER_CUSTOM,
            nb_channels: 2,
            mask: 0,
            map: vec![AV_CHAN_FRONT_LEFT, AV_CHAN_FRONT_CENTER],
        };
        assert!(av_channel_layout_check(&custom));
        assert_eq!(av_channel_layout_subset(&custom, u64::MAX), 0b101);
    }
}
