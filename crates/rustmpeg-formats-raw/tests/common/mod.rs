//! Shared helpers for the ffprobe-reference oracle tests
//! (`oracle_dxa.rs`, `oracle_c93.rs`, `oracle_fits.rs`).
//!
//! The reference text files are real ffprobe 9.1 output captured at fixture
//! generation time: the default `-show_format -show_streams -show_packets`
//! stdout, optionally followed by `[stderr]` and always ending with
//! `[rc=N]` (see each `tests/<fmt>/gen_fixtures.py`).
#![allow(dead_code)]

/// Load a whitespace-separated hex dump.
pub fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

/// One `[PACKET]` section.
#[derive(Debug, Default, Clone)]
pub struct RefPacket {
    pub stream_index: i32,
    pub pts: Option<i64>,
    pub dts: Option<i64>,
    pub duration: Option<i64>,
    pub size: usize,
    pub pos: Option<i64>,
    pub flags: String,
    /// `data_hash=MD5:...` value (lowercase hex), when `-show_data_hash` was used.
    pub data_hash: Option<String>,
    /// `side_data_type` values of the packet's `[SIDE_DATA]` blocks.
    pub side_data: Vec<String>,
}

/// A parsed ffprobe reference file.
#[derive(Debug, Default)]
pub struct Reference {
    pub packets: Vec<RefPacket>,
    pub streams: Vec<Vec<(String, String)>>,
    pub format: Vec<(String, String)>,
    pub rc: i32,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

impl Reference {
    pub fn parse(path: &str) -> Self {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let mut r = Reference::default();
        #[derive(PartialEq)]
        enum Mode {
            None,
            Packet,
            Stream,
            Format,
            SideData,
        }
        let mut mode = Mode::None;
        let mut pkt = RefPacket::default();
        let mut stream: Vec<(String, String)> = Vec::new();
        for line in text.lines() {
            match line {
                "[PACKET]" => {
                    pkt = RefPacket::default();
                    mode = Mode::Packet;
                }
                "[/PACKET]" => {
                    r.packets.push(std::mem::take(&mut pkt));
                    mode = Mode::None;
                }
                "[STREAM]" => {
                    stream.clear();
                    mode = Mode::Stream;
                }
                "[/STREAM]" => {
                    r.streams.push(std::mem::take(&mut stream));
                    mode = Mode::None;
                }
                "[FORMAT]" => mode = Mode::Format,
                "[/FORMAT]" | "[stderr]" => mode = Mode::None,
                "[SIDE_DATA]" => mode = Mode::SideData,
                "[/SIDE_DATA]" => mode = Mode::Packet,
                _ => {
                    if let Some(v) = line.strip_prefix("[rc=") {
                        r.rc = v.trim_end_matches(']').parse().unwrap();
                        continue;
                    }
                    if let Some((k, v)) = line.split_once('=') {
                        match mode {
                            Mode::Packet => match k {
                                "stream_index" => pkt.stream_index = v.parse().unwrap(),
                                "pts" => pkt.pts = parse_num(v),
                                "dts" => pkt.dts = parse_num(v),
                                "duration" => pkt.duration = parse_num(v),
                                "size" => pkt.size = v.parse().unwrap(),
                                "pos" => pkt.pos = parse_num(v),
                                "flags" => pkt.flags = v.to_string(),
                                "data_hash" => {
                                    pkt.data_hash = v.strip_prefix("MD5:").map(str::to_string)
                                }
                                _ => {}
                            },
                            Mode::Stream => stream.push((k.to_string(), v.to_string())),
                            Mode::Format => r.format.push((k.to_string(), v.to_string())),
                            Mode::SideData => {
                                if k == "side_data_type" {
                                    pkt.side_data.push(v.to_string());
                                }
                            }
                            Mode::None => {}
                        }
                    }
                }
            }
        }
        r
    }

    pub fn stream_field(&self, idx: usize, key: &str) -> Option<&str> {
        self.streams
            .get(idx)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    pub fn stream_i64(&self, idx: usize, key: &str) -> Option<i64> {
        self.stream_field(idx, key).and_then(|v| {
            if v == "N/A" {
                None
            } else {
                Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
            }
        })
    }

    pub fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    pub fn time_base(&self, idx: usize) -> rustmpeg_util::AVRational {
        let tb = self.stream_field(idx, "time_base").unwrap();
        let (n, d) = tb.split_once('/').unwrap();
        rustmpeg_util::AVRational::new(n.parse().unwrap(), d.parse().unwrap())
    }

    /// `time_base` as an f64 (for stream fields that are not printed as a
    /// rational).
    pub fn seconds_to_us(v: &str) -> i64 {
        (v.parse::<f64>().unwrap() * 1_000_000.0).round() as i64
    }
}
