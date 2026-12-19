//! Oracle differential for the FLAC parser (`libavcodec/flac_parser.c`).
//!
//! The fixtures under `tests/flac_parser/` are real FLAC streams generated
//! with system ffmpeg 9.1; `*.ffprobe.txt` holds the oracle packet list
//! (`ffprobe -show_entries packet=size,pos`), i.e. what the demuxer+parser
//! pipeline produces. `concat.flac` is `stereo_44100` metadata + its frames
//! followed by the frames of `mono_22050` (a concatenated stream that forces
//! resync and a sample-rate change).
//!
//! The test feeds the frame region through [`FlacParser`] in many chunk
//! sizes, replaying `av_parser_parse2`'s offset bookkeeping
//! (`next_frame_offset`/`cur_offset`) and the demuxer's flush loop
//! (`while (size > 0 || (flush && got_output))`), then compares every
//! packet (size, pos) pair with the oracle.

use rustmpeg_codecs_audio::flac_parser::FlacParser;

struct Fixture {
    name: &'static str,
    flac: &'static [u8],
    ffprobe: &'static str,
    /// Whether the oracle packets tile the frame region exactly. `concat`
    /// deliberately joins two streams with different sample rates, where the
    /// C parser emits overlapping packets, so tiling does not hold there.
    tiles: bool,
}

const FIXTURES: [Fixture; 3] = [
    Fixture {
        name: "stereo_44100",
        flac: include_bytes!("flac_parser/stereo_44100.flac"),
        ffprobe: include_str!("flac_parser/stereo_44100.ffprobe.txt"),
        tiles: true,
    },
    Fixture {
        name: "mono_22050",
        flac: include_bytes!("flac_parser/mono_22050.flac"),
        ffprobe: include_str!("flac_parser/mono_22050.ffprobe.txt"),
        tiles: true,
    },
    Fixture {
        name: "concat_clean",
        flac: include_bytes!("flac_parser/concat_clean.flac"),
        ffprobe: include_str!("flac_parser/concat_clean.ffprobe.txt"),
        tiles: true,
    },
];

/// Streams only used for robustness (no boundary oracle): `concat.flac`
/// joins two streams with different sample rates. The C parser's output on
/// that input is chunking-dependent and contains overlapping junk packets
/// (its "best header" scoring goes backwards across the rate change), so it
/// is not a stable boundary oracle - see the module comment.
const ROBUSTNESS_STREAMS: [&[u8]; 1] = [include_bytes!("flac_parser/concat.flac")];

/// First audio frame offset: walk the metadata block headers from `fLaC`.
fn first_frame_offset(data: &[u8]) -> usize {
    assert_eq!(&data[..4], b"fLaC");
    let mut p = 4usize;
    loop {
        let h = data[p];
        let size = ((data[p + 1] as usize) << 16) | ((data[p + 2] as usize) << 8) | data[p + 3] as usize;
        p += 4 + size;
        if h & 0x80 != 0 {
            return p;
        }
    }
}

/// Parse the stored `size=..` / `pos=..` pairs (default writer order).
fn oracle_packets(text: &str) -> Vec<(usize, i64)> {
    let mut out = Vec::new();
    let (mut size, mut pos) = (None::<usize>, None::<i64>);
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("size=") {
            size = Some(v.trim().parse().unwrap());
        } else if let Some(v) = line.strip_prefix("pos=") {
            pos = Some(v.trim().parse().unwrap());
        }
        if let (Some(s), Some(p)) = (size, pos) {
            out.push((s, p));
            size = None;
            pos = None;
        }
    }
    out
}

struct Harness {
    parser: FlacParser,
    packets: Vec<(usize, i64)>,
    payload: Vec<u8>,
    cur_offset: i64,
    next_frame_offset: i64,
}

impl Harness {
    fn new() -> Self {
        Self {
            parser: FlacParser::new(),
            packets: Vec::new(),
            payload: Vec::new(),
            cur_offset: 0,
            next_frame_offset: 0,
        }
    }

    /// One `av_parser_parse2` call plus the demuxer bookkeeping.
    /// Returns (consumed, got_output).
    fn call(&mut self, data: &[u8]) -> (usize, bool) {
        let out = self.parser.parse_ex(data);
        let mut index = i64::from(out.index);
        let mut got_output = false;
        if let Some(pkt) = out.packet {
            if !pkt.is_empty() {
                self.packets.push((pkt.len(), self.next_frame_offset));
                self.payload.extend_from_slice(&pkt);
                got_output = true;
            }
            self.next_frame_offset = self.cur_offset + index;
        }
        // av_parser_parse2: if (index < 0) index = 0; s->cur_offset += index;
        if index < 0 {
            index = 0;
        }
        self.cur_offset += index;
        (index as usize, got_output)
    }

    /// The demuxer loop: feed the same data again until the parser consumes
    /// it (`data += len; size -= len;`), collecting every packet.
    /// Returns (any_output, stalled): `stalled` is set if the parser would
    /// spin forever on the same input (C's caller has no such bound).
    fn feed(&mut self, data: &[u8]) -> (bool, bool) {
        let mut pos = 0usize;
        let mut any = false;
        let mut guard = 0u64;
        while pos < data.len() {
            guard += 1;
            if guard > 1000 {
                return (any, true);
            }
            let (consumed, got) = self.call(&data[pos..]);
            any |= got;
            pos += consumed;
        }
        (any, false)
    }
}

/// One parser run over a stream chopped into `chunk`-byte pieces, with the
/// `av_parser_parse2` + demuxer bookkeeping. Returns (size, pos) packets and
/// the concatenated payload.
fn run_parser(frames: &[u8], chunk: usize) -> (Vec<(usize, i64)>, Vec<u8>, bool) {
    let mut h = Harness::new();
    let mut stalled = false;
    for part in frames.chunks(chunk) {
        let (_, s) = h.feed(part);
        stalled |= s;
    }
    // EOF flush: while (size > 0 || (flush && got_output)).
    let mut got_output = true;
    let mut guard = 0;
    while got_output && guard < 10_000 {
        guard += 1;
        got_output = h.call(&[]).1;
    }
    (h.packets, h.payload, stalled)
}

fn check_fixture(fx: &Fixture) {
    let frames_start = first_frame_offset(fx.flac);
    let frames = &fx.flac[frames_start..];
    let oracle = oracle_packets(fx.ffprobe);
    assert!(!oracle.is_empty(), "{}: empty oracle", fx.name);
    let base = oracle[0].1;
    let oracle_rel: Vec<(usize, i64)> = oracle.iter().map(|&(s, p)| (s, p - base)).collect();

    // Sanity: for clean streams the oracle packets cover the frame region.
    if fx.tiles {
        let total: usize = oracle.iter().map(|x| x.0).sum();
        assert_eq!(total, frames.len(), "{}: oracle sizes do not cover frames", fx.name);
    }

    for chunk in [1usize, 2, 3, 4, 5, 7, 8, 15, 16, 17, 63, 64, 255, 256, 1000, 4096, 8192, 65536, frames.len()] {
        let (packets, payload, stalled) = run_parser(frames, chunk);
        assert!(!stalled, "{}: parser stalled at chunk {chunk}", fx.name);
        assert_eq!(packets, oracle_rel, "{}: packet (size,pos) mismatch at chunk {chunk}", fx.name);
        if fx.tiles {
            assert_eq!(payload, frames, "{}: payload mismatch at chunk {chunk}", fx.name);
        }
    }
}

#[test]
fn parser_packet_boundaries_match_ffprobe() {
    for fx in &FIXTURES {
        check_fixture(fx);
    }
}

#[test]
fn parser_never_panics_on_truncated_and_garbage_input() {
    let streams: Vec<&[u8]> = FIXTURES
        .iter()
        .map(|f| f.flac)
        .chain(ROBUSTNESS_STREAMS.iter().copied())
        .collect();
    for stream in streams {
        let frames_start = first_frame_offset(stream);
        let frames = &stream[frames_start..];
        // Every prefix length (bounded to keep the test fast) through a fresh
        // parser, then a flush.
        for n in (0..frames.len().min(4096)).step_by(97) {
            let mut p = FlacParser::new();
            for part in frames[..n].chunks(113) {
                let _ = p.parse_ex(part);
            }
            let _ = p.parse_ex(&[]);
        }
        // Random garbage in random chunk sizes.
        let mut state = 0x9E37_79B9u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for _ in 0..10 {
            let mut p = FlacParser::new();
            for _ in 0..30 {
                let len = (next() % 300) as usize;
                let data: Vec<u8> = (0..len).map(|_| next() as u8).collect();
                let _ = p.parse_ex(&data);
            }
            let _ = p.parse_ex(&[]);
            let _ = p.parse_ex(&[]);
        }
    }
}
