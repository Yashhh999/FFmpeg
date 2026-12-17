//! AAC scalefactor band offset tables - verbatim from libavcodec/aactab.c @ 6f15ff6 (generated).

pub fn swb_offset_table(name: &str) -> Option<&'static [u16]> {
    Some(match name {
        "swb_offset_1024_16" => &[0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 100, 112, 124, 136, 148, 160, 172, 184, 196, 212, 228, 244, 260, 280, 300, 320, 344, 368, 396, 424, 456, 492, 532, 572, 616, 664, 716, 772, 832, 896, 960, 1024],
        "swb_offset_1024_24" => &[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 52, 60, 68, 76, 84, 92, 100, 108, 116, 124, 136, 148, 160, 172, 188, 204, 220, 240, 260, 284, 308, 336, 364, 396, 432, 468, 508, 552, 600, 652, 704, 768, 832, 896, 960, 1024],
        "swb_offset_1024_32" => &[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160, 176, 196, 216, 240, 264, 292, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896, 928, 960, 992, 1024],
        "swb_offset_1024_48" => &[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160, 176, 196, 216, 240, 264, 292, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896, 928, 1024],
        "swb_offset_1024_64" => &[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 100, 112, 124, 140, 156, 172, 192, 216, 240, 268, 304, 344, 384, 424, 464, 504, 544, 584, 624, 664, 704, 744, 784, 824, 864, 904, 944, 984, 1024],
        "swb_offset_1024_8" => &[0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132, 144, 156, 172, 188, 204, 220, 236, 252, 268, 288, 308, 328, 348, 372, 396, 420, 448, 476, 508, 544, 580, 620, 664, 712, 764, 820, 880, 944, 1024],
        "swb_offset_1024_96" => &[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 156, 172, 188, 212, 240, 276, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024],
        "swb_offset_128_16" => &[0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 60, 72, 88, 108, 128],
        "swb_offset_128_24" => &[0, 4, 8, 12, 16, 20, 24, 28, 36, 44, 52, 64, 76, 92, 108, 128],
        "swb_offset_128_48" => &[0, 4, 8, 12, 16, 20, 28, 36, 44, 56, 68, 80, 96, 112, 128],
        "swb_offset_128_8" => &[0, 4, 8, 12, 16, 20, 24, 28, 36, 44, 52, 60, 72, 88, 108, 128],
        "swb_offset_128_96" => &[0, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 92, 128],
        "swb_offset_480_24" => &[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 52, 60, 68, 80, 92, 104, 120, 140, 164, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480],
        "swb_offset_480_32" => &[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96, 104, 112, 124, 136, 148, 164, 180, 200, 224, 256, 288, 320, 352, 384, 416, 448, 480],
        "swb_offset_480_48" => &[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 156, 172, 188, 212, 240, 272, 304, 336, 368, 400, 432, 480],
        "swb_offset_512_24" => &[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 52, 60, 68, 80, 92, 104, 120, 140, 164, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512],
        "swb_offset_512_32" => &[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160, 176, 192, 212, 236, 260, 288, 320, 352, 384, 416, 448, 480, 512],
        "swb_offset_512_48" => &[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 68, 76, 84, 92, 100, 112, 124, 136, 148, 164, 184, 208, 236, 268, 300, 332, 364, 396, 428, 460, 512],
        _ => return None,
    })
}

pub const SWB_OFFSET_1024: &[&str] = &[
    "swb_offset_1024_96",
    "swb_offset_1024_96",
    "swb_offset_1024_64",
    "swb_offset_1024_48",
    "swb_offset_1024_48",
    "swb_offset_1024_32",
    "swb_offset_1024_24",
    "swb_offset_1024_24",
    "swb_offset_1024_16",
    "swb_offset_1024_16",
    "swb_offset_1024_16",
    "swb_offset_1024_8",
    "swb_offset_1024_8",
];
pub const SWB_OFFSET_960: &[&str] = &[
    "swb_offset_960_96",
    "swb_offset_960_96",
    "swb_offset_960_64",
    "swb_offset_960_48",
    "swb_offset_960_48",
    "swb_offset_960_32",
    "swb_offset_960_24",
    "swb_offset_960_24",
    "swb_offset_960_16",
    "swb_offset_960_16",
    "swb_offset_960_16",
    "swb_offset_960_8",
    "swb_offset_960_8",
];
pub const SWB_OFFSET_768: &[&str] = &[
    "swb_offset_768_96",
    "swb_offset_768_96",
    "swb_offset_768_64",
    "swb_offset_768_48",
    "swb_offset_768_48",
    "swb_offset_768_32",
    "swb_offset_768_24",
    "swb_offset_768_24",
    "swb_offset_768_16",
    "swb_offset_768_16",
    "swb_offset_768_16",
    "swb_offset_768_8",
    "swb_offset_768_8",
];
pub const SWB_OFFSET_512: &[&str] = &[
    "NULL",
    "NULL",
    "NULL",
    "swb_offset_512_48",
    "swb_offset_512_48",
    "swb_offset_512_32",
    "swb_offset_512_24",
    "swb_offset_512_24",
    "NULL",
    "NULL",
    "NULL",
    "NULL",
    "NULL",
];
pub const SWB_OFFSET_480: &[&str] = &[
    "NULL",
    "NULL",
    "NULL",
    "swb_offset_480_48",
    "swb_offset_480_48",
    "swb_offset_480_32",
    "swb_offset_480_24",
    "swb_offset_480_24",
    "NULL",
    "NULL",
    "NULL",
    "NULL",
    "NULL",
];
pub const SWB_OFFSET_128: &[&str] = &[
    // Same layout as libavcodec/aactab.c: 96000/88200/64000 use the 96 kHz
    // table, 48000/44100/32000 the 48 kHz one, and so on down to 8000/7350.
    "swb_offset_128_96",
    "swb_offset_128_96",
    "swb_offset_128_96",
    "swb_offset_128_48",
    "swb_offset_128_48",
    "swb_offset_128_48",
    "swb_offset_128_24",
    "swb_offset_128_24",
    "swb_offset_128_16",
    "swb_offset_128_16",
    "swb_offset_128_16",
    "swb_offset_128_8",
    "swb_offset_128_8",
];
pub const SWB_OFFSET_120: &[&str] = &[
    "swb_offset_120_96",
    "swb_offset_120_96",
    "swb_offset_120_96",
    "swb_offset_120_48",
    "swb_offset_120_48",
    "swb_offset_120_48",
    "swb_offset_120_24",
    "swb_offset_120_24",
    "swb_offset_120_16",
    "swb_offset_120_16",
    "swb_offset_120_16",
    "swb_offset_120_8",
    "swb_offset_120_8",
];
pub const SWB_OFFSET_96: &[&str] = &[
    "swb_offset_96_96",
    "swb_offset_96_96",
    "swb_offset_96_96",
    "swb_offset_96_48",
    "swb_offset_96_48",
    "swb_offset_96_48",
    "swb_offset_96_24",
    "swb_offset_96_24",
    "swb_offset_96_16",
    "swb_offset_96_16",
    "swb_offset_96_16",
    "swb_offset_96_8",
    "swb_offset_96_8",
];

/// Resolve (window_size_key, samplerate_index) -> offsets slice.
pub fn swb_offsets(window: i32, sr_index: i32) -> Option<&'static [u16]> {
    let names: &[&str] = match window {
        1024 => SWB_OFFSET_1024,
        960 => SWB_OFFSET_960,
        768 => SWB_OFFSET_768,
        512 => SWB_OFFSET_512,
        480 => SWB_OFFSET_480,
        128 => SWB_OFFSET_128,
        120 => SWB_OFFSET_120,
        96 => SWB_OFFSET_96,
        _ => return None,
    };
    let name = names.get(sr_index as usize)?;
    if *name == "NULL" { return None; }
    swb_offset_table(name)
}
