//! Oracle differential for the filters7 filters
//! (adelay / apad / areverse / atrim / asetrate).
//!
//! Fixtures under `tests/fixtures/` (`f7_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w57d_filters7`:
//!
//! * inputs: deterministic multitone + LCG-noise PCM, mono/stereo, s16 and
//!   f32, at 44100/48000/32000 Hz (`f7_in_<name>.hex`, packed little endian);
//! * per case: `-cpuflags 0 -f <fmt> -ar <rate> -ac <ch> -i in.raw -af
//!   "aformat=?,asetnsamples=n=<F>:p=0,<filter>,ashowinfo" -f <fmt> out.raw`.
//!   `asetnsamples` makes the input framing explicit, `ashowinfo` records the
//!   frame sizes/pts asserted here, and the raw output is the byte reference.
//!
//! Every comparison is byte-exact; no ffmpeg is needed at test time.

use rustmpeg_filter::filters7::{
    AdelayFilter, ApadFilter, AreverseFilter, AsetrateFilter, AtrimFilter, StreamFilter, run_stream,
};
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_AUDIO};
use rustmpeg_util::mathematics::av_rescale_q;
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational};

fn unhex(s: &str) -> Vec<u8> {
    let t = s.trim();
    let b = t.as_bytes();
    assert!(b.len() % 2 == 0, "hex length");
    let val = |c: u8| -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => panic!("bad hex digit"),
        }
    };
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i < b.len() {
        out.push((val(b[i]) << 4) | val(b[i + 1]));
        i += 2;
    }
    out
}

// ---------------------------------------------------------------- inputs

struct InputDef {
    hex: &'static str,
    rate: i32,
    channels: i32,
}

fn input_def(key: &str) -> InputDef {
    match key {
        "mono16" => InputDef {
            hex: include_str!("fixtures/f7_in_mono16.hex"),
            rate: 44100,
            channels: 1,
        },
        "stereo16" => InputDef {
            hex: include_str!("fixtures/f7_in_stereo16.hex"),
            rate: 48000,
            channels: 2,
        },
        "stereo32" => InputDef {
            hex: include_str!("fixtures/f7_in_stereo32.hex"),
            rate: 44100,
            channels: 2,
        },
        "mono32" => InputDef {
            hex: include_str!("fixtures/f7_in_mono32.hex"),
            rate: 32000,
            channels: 1,
        },
        "mono8" => InputDef {
            hex: include_str!("fixtures/f7_in_mono8.hex"),
            rate: 44100,
            channels: 1,
        },
        "mono64" => InputDef {
            hex: include_str!("fixtures/f7_in_mono64.hex"),
            rate: 32000,
            channels: 1,
        },
        _ => panic!("unknown input {key}"),
    }
}

// ---------------------------------------------------------------- cases

struct Case {
    name: &'static str,
    input: &'static str,
    fmt: i32,
    frame_size: usize,
    spec: &'static str,
    tb: (i32, i32),
    pts_off: i64,
    out: &'static str,
    out_frames: &'static [(i32, i64)],
}

const CASES: &[Case] = &[
    // CASES_BEGIN
    Case {
        name: "adelay_default",
        input: "stereo16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "adelay",
        tb: (1, 48000),
        pts_off: 0,
        out: include_str!("fixtures/f7_adelay_default_out.hex"),
        out_frames: &[
            (1024, 0),
            (1024, 1024),
            (1024, 2048),
            (1024, 3072),
            (904, 4096),
        ],
    },
    Case {
        name: "adelay_perchannel",
        input: "stereo16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "adelay=delays=10|30",
        tb: (1, 48000),
        pts_off: 0,
        out: include_str!("fixtures/f7_adelay_perchannel_out.hex"),
        out_frames: &[
            (480, 0),
            (1024, 480),
            (1024, 1504),
            (1024, 2528),
            (1024, 3552),
            (904, 4576),
            (960, 5480),
        ],
    },
    Case {
        name: "adelay_all",
        input: "stereo16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "adelay=delays=5:all=1",
        tb: (1, 48000),
        pts_off: 0,
        out: include_str!("fixtures/f7_adelay_all_out.hex"),
        out_frames: &[
            (240, 0),
            (1024, 240),
            (1024, 1264),
            (1024, 2288),
            (1024, 3312),
            (904, 4336),
        ],
    },
    Case {
        name: "adelay_samples_suffix",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "adelay=delays=100S",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_adelay_samples_suffix_out.hex"),
        out_frames: &[
            (100, 0),
            (1024, 100),
            (1024, 1124),
            (1024, 2148),
            (1024, 3172),
            (904, 4196),
        ],
    },
    Case {
        name: "adelay_seconds_suffix",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 777,
        spec: "adelay=delays=0.05s",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_adelay_seconds_suffix_out.hex"),
        out_frames: &[
            (2048, 0),
            (157, 2048),
            (777, 2205),
            (777, 2982),
            (777, 3759),
            (777, 4536),
            (777, 5313),
            (777, 6090),
            (338, 6867),
        ],
    },
    Case {
        name: "adelay_ms_fractional",
        input: "stereo16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "adelay=delays=7.5",
        tb: (1, 48000),
        pts_off: 0,
        out: include_str!("fixtures/f7_adelay_ms_fractional_out.hex"),
        out_frames: &[
            (1024, 0),
            (1024, 1024),
            (1024, 2048),
            (1024, 3072),
            (904, 4096),
            (360, 5000),
        ],
    },
    Case {
        name: "adelay_fltp",
        input: "stereo32",
        fmt: AV_SAMPLE_FMT_FLTP,
        frame_size: 1024,
        spec: "adelay=delays=10|30",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_adelay_fltp_out.hex"),
        out_frames: &[
            (441, 0),
            (1024, 441),
            (1024, 1465),
            (952, 2489),
            (882, 3441),
        ],
    },
    Case {
        name: "apad_pad_len",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "apad=pad_len=1000",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_apad_pad_len_out.hex"),
        out_frames: &[
            (1024, 0),
            (1024, 1024),
            (1024, 2048),
            (1024, 3072),
            (904, 4096),
            (1000, 5000),
        ],
    },
    Case {
        name: "apad_pad_dur",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "apad=pad_dur=0.05",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_apad_pad_dur_out.hex"),
        out_frames: &[
            (1024, 0),
            (1024, 1024),
            (1024, 2048),
            (1024, 3072),
            (904, 4096),
            (2205, 5000),
        ],
    },
    Case {
        name: "apad_whole_len",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "apad=whole_len=6000",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_apad_whole_len_out.hex"),
        out_frames: &[
            (1024, 0),
            (1024, 1024),
            (1024, 2048),
            (1024, 3072),
            (904, 4096),
            (1000, 5000),
        ],
    },
    Case {
        name: "apad_packet",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "apad=packet_size=700:pad_len=2000",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_apad_packet_out.hex"),
        out_frames: &[
            (1024, 0),
            (1024, 1024),
            (1024, 2048),
            (1024, 3072),
            (904, 4096),
            (700, 5000),
            (700, 5700),
            (600, 6400),
        ],
    },
    Case {
        name: "apad_whole_dur",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "apad=whole_dur=0.12",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_apad_whole_dur_out.hex"),
        out_frames: &[
            (1024, 0),
            (1024, 1024),
            (1024, 2048),
            (1024, 3072),
            (904, 4096),
            (292, 5000),
        ],
    },
    Case {
        name: "apad_pad_len_zero",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "apad=pad_len=0",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_apad_pad_len_zero_out.hex"),
        out_frames: &[
            (1024, 0),
            (1024, 1024),
            (1024, 2048),
            (1024, 3072),
            (904, 4096),
        ],
    },
    Case {
        name: "apad_fltp",
        input: "stereo32",
        fmt: AV_SAMPLE_FMT_FLTP,
        frame_size: 1024,
        spec: "apad=pad_len=700",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_apad_fltp_out.hex"),
        out_frames: &[(1024, 0), (1024, 1024), (952, 2048), (700, 3000)],
    },
    Case {
        name: "apad_packed_float",
        input: "stereo32",
        fmt: AV_SAMPLE_FMT_FLT,
        frame_size: 1024,
        spec: "apad=pad_len=500",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_apad_packed_float_out.hex"),
        out_frames: &[(1024, 0), (1024, 1024), (952, 2048), (500, 3000)],
    },
    Case {
        name: "apad_packet_zero",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "apad=packet_size=0:pad_len=1000",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_apad_packet_zero_out.hex"),
        out_frames: &[
            (1024, 0),
            (1024, 1024),
            (1024, 2048),
            (1024, 3072),
            (904, 4096),
        ],
    },
    Case {
        name: "areverse_mono",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "areverse",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_areverse_mono_out.hex"),
        out_frames: &[
            (904, 0),
            (1024, 904),
            (1024, 1928),
            (1024, 2952),
            (1024, 3976),
        ],
    },
    Case {
        name: "areverse_stereo_odd",
        input: "stereo16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 777,
        spec: "areverse",
        tb: (1, 48000),
        pts_off: 0,
        out: include_str!("fixtures/f7_areverse_stereo_odd_out.hex"),
        out_frames: &[
            (338, 0),
            (777, 338),
            (777, 1115),
            (777, 1892),
            (777, 2669),
            (777, 3446),
            (777, 4223),
        ],
    },
    Case {
        name: "areverse_fltp",
        input: "stereo32",
        fmt: AV_SAMPLE_FMT_FLTP,
        frame_size: 1024,
        spec: "areverse",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_areverse_fltp_out.hex"),
        out_frames: &[(952, 0), (1024, 952), (1024, 1976)],
    },
    Case {
        name: "areverse_single_frame",
        input: "mono32",
        fmt: AV_SAMPLE_FMT_FLTP,
        frame_size: 8192,
        spec: "areverse",
        tb: (1, 32000),
        pts_off: 0,
        out: include_str!("fixtures/f7_areverse_single_frame_out.hex"),
        out_frames: &[(2500, 0)],
    },
    Case {
        name: "areverse_big_frames",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 4096,
        spec: "areverse",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_areverse_big_frames_out.hex"),
        out_frames: &[(904, 0), (4096, 904)],
    },
    Case {
        name: "areverse_pts_offset",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "areverse",
        tb: (1, 44100),
        pts_off: 5000,
        out: include_str!("fixtures/f7_areverse_pts_offset_out.hex"),
        out_frames: &[
            (904, 5000),
            (1024, 5904),
            (1024, 6928),
            (1024, 7952),
            (1024, 8976),
        ],
    },
    Case {
        name: "atrim_start",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "atrim=start=0.02",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_atrim_start_out.hex"),
        out_frames: &[
            (142, 882),
            (1024, 1024),
            (1024, 2048),
            (1024, 3072),
            (904, 4096),
        ],
    },
    Case {
        name: "atrim_end",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "atrim=end=0.05",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_atrim_end_out.hex"),
        out_frames: &[(1024, 0), (1024, 1024), (157, 2048)],
    },
    Case {
        name: "atrim_start_end",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 777,
        spec: "atrim=start=0.01:end=0.06",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_atrim_start_end_out.hex"),
        out_frames: &[(336, 441), (777, 777), (777, 1554), (315, 2331)],
    },
    Case {
        name: "atrim_samples",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "atrim=start_sample=1000:end_sample=4000",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_atrim_samples_out.hex"),
        out_frames: &[(24, 1000), (1024, 1024), (1024, 2048), (928, 3072)],
    },
    Case {
        name: "atrim_duration",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "atrim=duration=0.03",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_atrim_duration_out.hex"),
        out_frames: &[(1024, 0), (299, 1024)],
    },
    Case {
        name: "atrim_pts",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "atrim=start_pts=1500:end_pts=4500",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_atrim_pts_out.hex"),
        out_frames: &[(548, 1500), (1024, 2048), (1024, 3072), (404, 4096)],
    },
    Case {
        name: "atrim_fltp",
        input: "stereo32",
        fmt: AV_SAMPLE_FMT_FLTP,
        frame_size: 1024,
        spec: "atrim=start=0.01:end=0.04",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_atrim_fltp_out.hex"),
        out_frames: &[(583, 441), (740, 1024)],
    },
    Case {
        name: "atrim_ms_suffix",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "atrim=start=10ms:end=50ms",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_atrim_ms_suffix_out.hex"),
        out_frames: &[(583, 441), (1024, 1024), (157, 2048)],
    },
    Case {
        name: "atrim_default",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "atrim",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_atrim_default_out.hex"),
        out_frames: &[
            (1024, 0),
            (1024, 1024),
            (1024, 2048),
            (1024, 3072),
            (904, 4096),
        ],
    },
    Case {
        name: "asetrate_48k",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "asetrate=48000",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_asetrate_48k_out.hex"),
        out_frames: &[
            (1024, 0),
            (1024, 1024),
            (1024, 2048),
            (1024, 3072),
            (904, 4096),
        ],
    },
    Case {
        name: "asetrate_fltp",
        input: "stereo32",
        fmt: AV_SAMPLE_FMT_FLTP,
        frame_size: 1024,
        spec: "asetrate=32000",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_asetrate_fltp_out.hex"),
        out_frames: &[(1024, 0), (1024, 1024), (952, 2048)],
    },
    Case {
        name: "asetrate_alias",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 777,
        spec: "asetrate=r=8000",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_asetrate_alias_out.hex"),
        out_frames: &[
            (777, 0),
            (777, 777),
            (777, 1554),
            (777, 2331),
            (777, 3108),
            (777, 3885),
            (338, 4662),
        ],
    },
    Case {
        name: "asetrate_rescale_pts",
        input: "mono16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "asetrate=48000",
        tb: (1, 1000),
        pts_off: 0,
        out: include_str!("fixtures/f7_asetrate_rescale_pts_out.hex"),
        out_frames: &[(1024, 0), (1024, 21), (1024, 42), (1024, 64), (904, 85)],
    },
    Case {
        name: "asetrate_default",
        input: "stereo16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "asetrate",
        tb: (1, 48000),
        pts_off: 0,
        out: include_str!("fixtures/f7_asetrate_default_out.hex"),
        out_frames: &[
            (1024, 0),
            (1024, 1024),
            (1024, 2048),
            (1024, 3072),
            (904, 4096),
        ],
    },
    Case {
        name: "asetrate_same",
        input: "stereo16",
        fmt: AV_SAMPLE_FMT_S16,
        frame_size: 1024,
        spec: "asetrate=48000",
        tb: (1, 48000),
        pts_off: 0,
        out: include_str!("fixtures/f7_asetrate_same_out.hex"),
        out_frames: &[
            (1024, 0),
            (1024, 1024),
            (1024, 2048),
            (1024, 3072),
            (904, 4096),
        ],
    },
    Case {
        name: "adelay_u8",
        input: "mono8",
        fmt: AV_SAMPLE_FMT_U8,
        frame_size: 512,
        spec: "adelay=delays=3",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_adelay_u8_out.hex"),
        out_frames: &[(132, 0), (512, 132), (512, 644), (476, 1156)],
    },
    Case {
        name: "apad_u8",
        input: "mono8",
        fmt: AV_SAMPLE_FMT_U8,
        frame_size: 512,
        spec: "apad=pad_len=300",
        tb: (1, 44100),
        pts_off: 0,
        out: include_str!("fixtures/f7_apad_u8_out.hex"),
        out_frames: &[(512, 0), (512, 512), (476, 1024), (300, 1500)],
    },
    Case {
        name: "adelay_dblp",
        input: "mono64",
        fmt: AV_SAMPLE_FMT_DBLP,
        frame_size: 512,
        spec: "adelay=delays=10",
        tb: (1, 32000),
        pts_off: 0,
        out: include_str!("fixtures/f7_adelay_dblp_out.hex"),
        out_frames: &[(320, 0), (512, 320), (512, 832), (176, 1344)],
    },
    Case {
        name: "areverse_dblp",
        input: "mono64",
        fmt: AV_SAMPLE_FMT_DBLP,
        frame_size: 512,
        spec: "areverse",
        tb: (1, 32000),
        pts_off: 0,
        out: include_str!("fixtures/f7_areverse_dblp_out.hex"),
        out_frames: &[(176, 0), (512, 176), (512, 688)],
    },
    // CASES_END
];

// ---------------------------------------------------------------- plumbing

fn bps(fmt: i32) -> usize {
    av_get_bytes_per_sample(fmt).max(0) as usize
}

/// Build the input frames of a case: split the packed fixture into
/// `frame_size` chunks (last partial), convert to the case sample format,
/// and give every frame the pts `asettb`/`asetpts`-equivalent of the oracle.
fn input_frames(c: &Case, raw: &[u8], channels: usize) -> Vec<AVFrame> {
    let fmt = c.fmt;
    let bps = bps(fmt);
    let planar = av_sample_fmt_is_planar(fmt);
    let tb = AVRational::new(c.tb.0, c.tb.1);
    let rate = input_def(c.input).rate;
    let total = raw.len() / (channels * bps);
    let mut frames = Vec::new();
    let mut pos = 0usize;
    while pos < total {
        let n = (total - pos).min(c.frame_size);
        let mut f = AVFrame::new();
        f.format = fmt;
        f.channels = channels as i32;
        f.channel_layout = if channels >= 64 {
            u64::MAX
        } else {
            (1u64 << channels) - 1
        };
        f.sample_rate = rate;
        f.nb_samples = n as i32;
        f.time_base = tb;
        f.pts = av_rescale_q(pos as i64, AVRational::new(1, rate), tb) + c.pts_off;
        f.pkt_duration = n as i64;
        if planar {
            for ch in 0..channels {
                let mut plane = Vec::with_capacity(n * bps);
                for i in 0..n {
                    let off = ((pos + i) * channels + ch) * bps;
                    plane.extend_from_slice(&raw[off..off + bps]);
                }
                f.linesize[ch] = plane.len() as i32;
                f.buf[ch] = Some(AVBuffer::from_bytes(&plane));
            }
        } else {
            let off = pos * channels * bps;
            let data = &raw[off..off + n * channels * bps];
            f.linesize[0] = data.len() as i32;
            f.buf[0] = Some(AVBuffer::from_bytes(data));
        }
        frames.push(f);
        pos += n;
    }
    frames
}

/// Interleave/decode a filter output frame back to packed little endian.
fn frame_to_packed(f: &AVFrame, channels: usize) -> Vec<u8> {
    let fmt = f.format;
    let bps = bps(fmt);
    let n = f.nb_samples.max(0) as usize;
    if av_sample_fmt_is_planar(fmt) {
        let mut out = Vec::with_capacity(n * channels * bps);
        for i in 0..n {
            for ch in 0..channels {
                let data = f.plane(ch);
                let off = i * bps;
                out.extend_from_slice(&data[off..off + bps]);
            }
        }
        out
    } else {
        let data = f.plane(0);
        data[..n * channels * bps].to_vec()
    }
}

fn frame_info(frames: &[AVFrame]) -> Vec<(i32, i64)> {
    frames.iter().map(|f| (f.nb_samples, f.pts)).collect()
}

fn make_filter(spec: &str) -> Box<dyn StreamFilter> {
    let (name, args) = match spec.split_once('=') {
        Some((n, a)) => (n, a),
        None => (spec, ""),
    };
    match name {
        "adelay" => AdelayFilter::parse(args).unwrap(),
        "apad" => ApadFilter::parse(args).unwrap(),
        "areverse" => AreverseFilter::parse(args).unwrap(),
        "atrim" => AtrimFilter::parse(args).unwrap(),
        "asetrate" => AsetrateFilter::parse(args).unwrap(),
        _ => panic!("unknown filter {name}"),
    }
}

fn link_for(c: &Case) -> Link {
    let mut link = Link::new(MEDIA_AUDIO);
    link.format = c.fmt;
    link.sample_rate = input_def(c.input).rate;
    link.channels = input_def(c.input).channels;
    link.time_base = AVRational::new(c.tb.0, c.tb.1);
    link
}

fn run_case(c: &Case) {
    let inp = input_def(c.input);
    let raw = unhex(inp.hex);
    let channels = inp.channels as usize;
    let link = link_for(c);
    let frames = input_frames(c, &raw, channels);
    let mut f = make_filter(c.spec);
    let out = run_stream(&mut *f, &link, frames, usize::MAX)
        .unwrap_or_else(|e| panic!("{}: filter error {e}", c.name));

    assert_eq!(
        frame_info(&out),
        c.out_frames,
        "{}: frame sizes/pts",
        c.name
    );
    let mut got = Vec::new();
    for fr in &out {
        got.extend(frame_to_packed(fr, channels));
    }
    assert_eq!(got, unhex(c.out), "{}: sample bytes", c.name);
    eprintln!(
        "{}: {} bytes/channel byte-exact, {} output frames exact",
        c.name,
        got.len() / channels,
        out.len()
    );
}

fn run_group(group: &str) {
    let mut n = 0;
    for c in CASES.iter().filter(|c| c.name.starts_with(group)) {
        // the public factory must know every case too
        assert!(
            rustmpeg_filter::filters7::create_filter(c.spec).is_ok(),
            "{}: create_filter",
            c.name
        );
        run_case(c);
        n += 1;
    }
    assert!(n >= 3, "{group}: expected at least 3 oracle cases, got {n}");
}

// ---------------------------------------------------------------- tests

#[test]
fn oracle_adelay() {
    run_group("adelay_");
}

#[test]
fn oracle_apad() {
    run_group("apad_");
}

#[test]
fn oracle_areverse() {
    run_group("areverse_");
}

#[test]
fn oracle_atrim() {
    run_group("atrim_");
}

#[test]
fn oracle_asetrate() {
    run_group("asetrate_");
}

// ------------------------------------------------- non-oracle behaviour

fn mono_link(rate: i32, fmt: i32) -> Link {
    let mut link = Link::new(MEDIA_AUDIO);
    link.format = fmt;
    link.sample_rate = rate;
    link.channels = 1;
    link.time_base = AVRational::new(1, rate);
    link
}

fn mono_frame(raw: &[u8], fmt: i32, rate: i32, pts: i64) -> AVFrame {
    let bps = bps(fmt);
    let mut f = AVFrame::new();
    f.format = fmt;
    f.channels = 1;
    f.channel_layout = 1;
    f.sample_rate = rate;
    f.nb_samples = (raw.len() / bps) as i32;
    f.pts = pts;
    f.time_base = AVRational::new(1, rate);
    f.linesize[0] = raw.len() as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(raw));
    f
}

#[test]
fn apad_default_pads_forever_with_packet_size() {
    // bare `apad` has no length limit: silence frames of packet_size, pts
    // continuing from the end of the input (C push_frame).
    let link = mono_link(44100, AV_SAMPLE_FMT_S16);
    let input = unhex(input_def("mono16").hex);
    let frames = input_frames(
        &Case {
            name: "x",
            input: "mono16",
            fmt: AV_SAMPLE_FMT_S16,
            frame_size: 1024,
            spec: "apad",
            tb: (1, 44100),
            pts_off: 0,
            out: "",
            out_frames: &[],
        },
        &input,
        1,
    );
    let mut f = ApadFilter::parse("").unwrap();
    let mut out = Vec::new();
    for fr in frames {
        out.extend(run_stream(&mut *f, &link, vec![fr], 0).unwrap());
    }
    let tail = f.flush(&link, 3).unwrap();
    out.extend(tail);
    let info: Vec<(i32, i64)> = out[out.len() - 3..]
        .iter()
        .map(|f| (f.nb_samples, f.pts))
        .collect();
    assert_eq!(info, vec![(4096, 5000), (4096, 9096), (4096, 13192)]);
    for f in &out[out.len() - 3..] {
        assert!(
            f.plane(0)[..f.nb_samples as usize * 2]
                .iter()
                .all(|&b| b == 0)
        );
    }
}

#[test]
fn apad_pad_and_whole_conflict() {
    assert!(ApadFilter::parse("pad_len=10:whole_len=20").is_err());
    // pad_dur is only folded into pad_len at config time, so this parses but
    // the whole length also being set is not an init error (C behavior).
    assert!(ApadFilter::parse("pad_len=10:whole_dur=0.1").is_ok());
}

#[test]
fn adelay_rejects_bad_delays() {
    let link = mono_link(44100, AV_SAMPLE_FMT_S16);
    for spec in ["delays=-5", "delays=abc", "delays=S"] {
        let mut f = AdelayFilter::parse(spec).unwrap();
        assert!(
            FilterInstance::configure(&mut *f, &link).is_err(),
            "{spec} should be rejected"
        );
    }
    // fractional milliseconds truncate toward zero: 7.5 ms @ 48000 = 360
    let mut f = AdelayFilter::parse("delays=7.5").unwrap();
    let mut link2 = link.clone();
    link2.sample_rate = 48000;
    link2.time_base = AVRational::new(1, 48000);
    FilterInstance::configure(&mut *f, &link2).unwrap();
}

#[test]
fn atrim_positional_matches_named() {
    // `atrim=0.01:0.05` == `atrim=start=0.01:end=0.05` (aliases are skipped by
    // the shorthand walker, as in ff_filter_opt_parse).
    let a = AtrimFilter::parse("0.01:0.05").unwrap();
    let b = AtrimFilter::parse("start=0.01:end=0.05").unwrap();
    assert_eq!(a.start_time, b.start_time);
    assert_eq!(a.end_time, b.end_time);
    // a named option stops further positional values
    assert!(AtrimFilter::parse("start=0.01:0.05").is_err());
}

#[test]
fn areverse_rejects_options() {
    assert!(AreverseFilter::parse("").is_ok());
    assert!(AreverseFilter::parse("foo=1").is_err());
}

#[test]
fn asetrate_keeps_samples_and_scales_pts() {
    // time base 1/rate: out tb becomes 1/new rate, pts untouched
    let link = mono_link(44100, AV_SAMPLE_FMT_S16);
    let raw = unhex(input_def("mono16").hex);
    let frames = input_frames(
        &Case {
            name: "x",
            input: "mono16",
            fmt: AV_SAMPLE_FMT_S16,
            frame_size: 1024,
            spec: "asetrate",
            tb: (1, 44100),
            pts_off: 0,
            out: "",
            out_frames: &[],
        },
        &raw,
        1,
    );
    let mut f = AsetrateFilter::parse("48000").unwrap();
    let out = run_stream(&mut *f, &link, frames, usize::MAX).unwrap();
    assert_eq!(out[0].sample_rate, 48000);
    assert_eq!(out[0].time_base, AVRational::new(1, 48000));
    assert_eq!(out[0].pts, 0);
    assert_eq!(out[1].pts, 1024);
    assert_eq!(out[0].plane(0), &raw[..1024 * 2]);
}

#[test]
fn adelay_trait_projection_concatenates_padding() {
    // The FilterInstance push projection returns padding + delayed frame as
    // one frame; its samples equal the oracle stream prefix.
    let link = mono_link(44100, AV_SAMPLE_FMT_S16);
    let raw = unhex(input_def("mono16").hex);
    let mut flt = rustmpeg_filter::filters7::create_filter("adelay=delays=100S").unwrap();
    FilterInstance::configure(&mut *flt, &link).unwrap();
    let f = mono_frame(&raw[..1024 * 2], AV_SAMPLE_FMT_S16, 44100, 0);
    let out = flt.filter_frame(&link, f).unwrap();
    assert_eq!(out.nb_samples, 100 + 1024);
    assert!(out.plane(0)[..100 * 2].iter().all(|&b| b == 0));
    assert_eq!(&out.plane(0)[100 * 2..], &raw[..1024 * 2]);
}

#[test]
fn stream_filter_object_is_usable() {
    let link = mono_link(44100, AV_SAMPLE_FMT_S16);
    let mut f = AreverseFilter::parse("").unwrap();
    let boxed: Box<dyn StreamFilter> = AreverseFilter::parse("").unwrap();
    drop(boxed);
    let raw = unhex(input_def("mono16").hex);
    let fr = mono_frame(&raw[..100 * 2], AV_SAMPLE_FMT_S16, 44100, 0);
    assert!(f.push_frame(&link, fr).unwrap().is_empty());
    let out = f.flush(&link, usize::MAX).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].nb_samples, 100);
}

#[test]
fn areverse_swaps_durations_with_frame_order() {
    // C stores duration[] in arrival order and assigns duration[flush_idx]
    // to frames emitted in reverse order (f_reverse.c).
    let link = mono_link(44100, AV_SAMPLE_FMT_S16);
    let mut f = AreverseFilter::parse("").unwrap();
    for (i, dur) in [11i64, 22, 33].into_iter().enumerate() {
        let mut fr = mono_frame(&[0u8; 8], AV_SAMPLE_FMT_S16, 44100, i as i64 * 4);
        fr.pkt_duration = dur;
        f.push_frame(&link, fr).unwrap();
    }
    let out = f.flush(&link, usize::MAX).unwrap();
    assert_eq!(
        out.iter().map(|f| f.pkt_duration).collect::<Vec<_>>(),
        vec![11, 22, 33]
    );
    // content order is reversed: the last pushed frame comes out first
    assert_eq!(out.iter().map(|f| f.pts).collect::<Vec<_>>(), vec![0, 4, 8]);
}

#[test]
fn apad_pad_dur_overrides_pad_len_at_config() {
    // config_output() overwrites pad_len from pad_dur when both are set.
    let link = mono_link(44100, AV_SAMPLE_FMT_S16);
    let raw = unhex(input_def("mono16").hex);
    let frames = input_frames(
        &Case {
            name: "x",
            input: "mono16",
            fmt: AV_SAMPLE_FMT_S16,
            frame_size: 1024,
            spec: "apad=pad_len=100:pad_dur=0.01",
            tb: (1, 44100),
            pts_off: 0,
            out: "",
            out_frames: &[],
        },
        &raw,
        1,
    );
    let mut f = ApadFilter::parse("pad_len=100:pad_dur=0.01").unwrap();
    let out = run_stream(&mut *f, &link, frames, usize::MAX).unwrap();
    assert_eq!(out.last().unwrap().nb_samples, 441); // 0.01 s * 44100
}

#[test]
fn atrim_start_past_eof_produces_nothing() {
    let link = mono_link(44100, AV_SAMPLE_FMT_S16);
    let raw = unhex(input_def("mono16").hex);
    let frames = input_frames(
        &Case {
            name: "x",
            input: "mono16",
            fmt: AV_SAMPLE_FMT_S16,
            frame_size: 1024,
            spec: "atrim=start=1.0",
            tb: (1, 44100),
            pts_off: 0,
            out: "",
            out_frames: &[],
        },
        &raw,
        1,
    );
    let mut f = AtrimFilter::parse("start=1.0").unwrap();
    let out = run_stream(&mut *f, &link, frames, usize::MAX).unwrap();
    assert!(out.is_empty());
}

#[test]
fn adelay_bool_and_suffix_parsing() {
    let f = AdelayFilter::parse("all=true:delays=10").unwrap();
    assert!(f.all);
    let f = AdelayFilter::parse("all=0:delays=10X").unwrap();
    assert!(!f.all);
    // sscanf("%lf") stops at the trailing junk: 10X is 10 ms
    assert_eq!(f.delays.as_deref(), Some("10X"));
    assert!(AdelayFilter::parse("all=2").is_err());
}
