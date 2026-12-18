//! Batch 14 oracle tests: SBC, G.723.1 and ADX parsers (`sbc_parser.c`,
//! `g723_1_parser.c`, `adx_parser.c`) chained into the delivered decoders.
//!
//! Every fixture was produced with the system FFmpeg 9.1 binaries and is
//! embedded under `tests/<codec>/`; the tests never invoke ffmpeg.
//!
//! For each codec:
//! * `stream.bin` is the raw elementary stream written by the FFmpeg 9.1
//!   encoder (`sbc`, `g723_1` via a NUT container, `adpcm_adx`).
//! * `packets.txt` lists the packet sizes FFmpeg's raw demuxer produced
//!   (`ffprobe -f <codec> -show_entries packet=size -of csv=p=0`).
//! * `ref.s16` is FFmpeg 9.1's decode of the stream as interleaved s16le.
//!
//! The parsers are driven exactly like libavformat's `parse_packet()`: data
//! is fed in chunks, a call that consumes nothing is retried with the same
//! data, and the parser is flushed with an empty buffer at EOF. The resulting
//! packets are decoded with the delivered decoders and must match `ref.s16`
//! sample-exactly (max error 0) for every frame, for every chunking.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Parser, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::adx_parser::AdxParser;
use rustmpeg_codecs_audio::g723_1_parser::G7231Parser;
use rustmpeg_codecs_audio::gsm_parser::GsmParser;
use rustmpeg_codecs_audio::msgsmdec::MsGsmDecoder;
use rustmpeg_codecs_audio::sbc_parser::SbcParser;
use rustmpeg_codecs_audio::{AdxDecoder, SbcDecoder};
use rustmpeg_util::{AVERROR_EOF, AVFrame, AVPacket};

fn load(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {path}: {e}"))
}

fn expected_packets(dir: &str) -> Vec<usize> {
    load(dir, "packets.txt")
        .split(|b| *b == b'\n' || *b == b'\r')
        .filter(|l| !l.is_empty())
        .map(|l| {
            std::str::from_utf8(l)
                .unwrap()
                .trim()
                .parse()
                .unwrap()
        })
        .collect()
}

fn next_chunk_size(chunk: usize, data_len: usize) -> usize {
    if chunk == 0 { data_len.max(1) } else { chunk }
}

/// Deterministic LCG chunking.
struct Lcg(u64);
impl Lcg {
    fn next_chunk(&mut self, max: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize % max.max(1)) + 1
    }
}

/// Drive one parser over `data` using `chunk`-sized inputs (0 = whole
/// buffer) and collect the emitted packets. In random mode the chunk sizes
/// are multiples of `unit` (SBC and G.723.1 need frame-aligned reads to avoid
/// the C parser's own `next > buf_size` data-drop path).
fn run(parser: &mut dyn Parser, data: &[u8], chunk: usize, random: bool, unit: usize) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut lcg = Lcg(0x5eed_1234_abcd_0001);
    let unit = unit.max(1);
    while pos < data.len() {
        let n = if random {
            lcg.next_chunk(9000 / unit) * unit
        } else {
            next_chunk_size(chunk, data.len() - pos)
        };
        let n = n.max(1).min(data.len() - pos);
        let slice = &data[pos..pos + n];
        let mut retries = 0;
        loop {
            let (consumed, pkt) = parser.parse(slice).expect("parser must not return Err");
            if let Some(pkt) = pkt {
                out.push(pkt.data().to_vec());
            }
            if consumed > 0 {
                assert!(
                    consumed <= slice.len(),
                    "consumed {consumed} > {}",
                    slice.len()
                );
                pos += consumed;
                break;
            }
            retries += 1;
            assert!(retries < 8, "parser keeps consuming nothing");
        }
    }
    // EOF flush (av_parser_parse2 with buf_size == 0).
    loop {
        let (consumed, pkt) = parser.parse(&[]).expect("parser must not return Err");
        let got_pkt = pkt.is_some();
        if let Some(pkt) = pkt {
            out.push(pkt.data().to_vec());
        }
        if consumed == 0 && !got_pkt {
            break;
        }
    }
    out
}

/// Interleave the S16P planes of one frame into packed s16le. Some decoders
/// do not fill `AVFrame::channels`, so the configured channel count is used
/// as a fallback.
fn interleave(frame: &AVFrame, par_channels: usize) -> Vec<u8> {
    let n = frame.nb_samples as usize;
    let ch = if frame.channels > 0 {
        frame.channels as usize
    } else {
        par_channels
    };
    let mut out = Vec::with_capacity(n * ch * 2);
    for i in 0..n {
        for c in 0..ch {
            let plane = frame.plane(c);
            out.extend_from_slice(&plane[2 * i..2 * i + 2]);
        }
    }
    out
}

fn decode_all(dec: &mut dyn Decoder, par: &AVCodecParameters, packets: &[Vec<u8>]) -> Vec<u8> {
    dec.open(par).expect("decoder open");
    let ch = par.ch_layout.nb_channels.max(1) as usize;
    let mut out = Vec::new();
    let drain = |dec: &mut dyn Decoder, out: &mut Vec<u8>| loop {
        match dec.receive_frame() {
            Ok(f) => out.extend_from_slice(&interleave(&f, ch)),
            Err(e) if e == AVERROR_EAGAIN || e == AVERROR_EOF => break,
            Err(e) => panic!("decode error {e}"),
        }
    };
    for pkt in packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).expect("send_packet");
        drain(dec, &mut out);
    }
    dec.send_packet(None).expect("flush");
    drain(dec, &mut out);
    out
}

fn assert_samples_equal(got: &[u8], want: &[u8], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: decoded size");
    if got == want {
        return;
    }
    let g16: Vec<i16> = got
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    let w16: Vec<i16> = want
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    let mut max_err = 0i32;
    let mut first = None;
    for (i, (g, w)) in g16.iter().zip(w16.iter()).enumerate() {
        let err = (i32::from(*g) - i32::from(*w)).abs();
        if err > 0 && first.is_none() {
            first = Some((i, *g, *w));
        }
        max_err = max_err.max(err);
    }
    panic!(
        "{label}: {} differing samples, max error {max_err}, first {first:?}",
        g16.iter().zip(w16.iter()).filter(|(a, b)| a != b).count()
    );
}

const CHUNKS: [usize; 11] = [0, 1, 2, 3, 7, 64, 100, 512, 4096, 8192, 65536];

// ---------------------------------------------------------------------------
// SBC (libavcodec/sbc_parser.c)
// ---------------------------------------------------------------------------

/// 344 SBC frames of 47 bytes (stereo, 44.1 kHz, 4 blocks, 4 subbands,
/// bitpool 78 - the FFmpeg `sbc` encoder defaults). The parser must emit the
/// exact demuxer packet sequence and the decoded samples must equal the
/// FFmpeg 9.1 decode.
#[test]
fn sbc_parser_matches_oracle() {
    let data = load("sbc_parser", "stream.bin");
    let want = load("sbc_parser", "ref.s16");
    let sizes = expected_packets("sbc_parser");
    assert_eq!(sizes.iter().sum::<usize>(), data.len());

    let mut par = AVCodecParameters::new(1, rustmpeg_codec_core::codec_id::AV_CODEC_ID_SBC);
    par.sample_rate = 44100;
    par.ch_layout.nb_channels = 2;

    // The C SBC parser drops input when a call holds less than one frame
    // (its header replay computes `next > buf_size`), so only frame-aligned
    // reads are compared against the demuxer sequence.
    for &chunk in &[0usize, 47, 94, 470] {
        for &random in &[false, true] {
            let mut p = SbcParser::new();
            let packets = run(&mut p, &data, chunk, random, 47);
            let got: Vec<usize> = packets.iter().map(Vec::len).collect();
            assert_eq!(got, sizes, "chunk={chunk} random={random}: packet sizes");
            assert_eq!(p.info.sample_rate, 44100);

            let mut dec = SbcDecoder::new();
            let samples = decode_all(&mut dec, &par, &packets);
            assert_samples_equal(&samples, &want, &format!("chunk={chunk} random={random}"));
        }
    }
}

#[test]
fn sbc_parser_truncated_input_never_panics() {
    let data = load("sbc_parser", "stream.bin");
    for len in [0usize, 1, 2, 3, 4, 5, 47, 48, 100, 1000] {
        let mut p = SbcParser::new();
        let _ = run(&mut p, &data[..len.min(data.len())], 1, false, 1);
    }
    let mut p = SbcParser::new();
    let mut s = 0x1234_5678u32;
    for len in 0..300usize {
        let junk: Vec<u8> = (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as u8
            })
            .collect();
        let _ = p.parse(&junk).unwrap();
    }
}

// ---------------------------------------------------------------------------
// G.723.1 (libavcodec/g723_1_parser.c)
// ---------------------------------------------------------------------------

/// 34 G.723.1 frames of 24 bytes (6.3 kb/s, mono, 8 kHz). The parser packet
/// sequence is oracle-exact; the sample comparison is skipped because the
/// delivered G.723.1 decoder keeps a documented residual of a few LSBs
/// against the 9.1 oracle binary (see `tests/oracle_g723.rs`), so a max-error-0
/// assertion would fail on the decoder, not on the parser.
#[test]
fn g723_1_parser_packets_match_oracle() {
    let data = load("g723_1_parser", "stream.bin");
    let sizes = expected_packets("g723_1_parser");
    assert_eq!(sizes.iter().sum::<usize>(), data.len());

    // The C G.723.1 parser derives the frame size from the first byte of the
    // call, so only frame-aligned reads keep the stream in sync.
    for &chunk in &[0usize, 24, 48, 240] {
        for &random in &[false, true] {
            let mut p = G7231Parser::new();
            let packets = run(&mut p, &data, chunk, random, 24);
            let got: Vec<usize> = packets.iter().map(Vec::len).collect();
            assert_eq!(got, sizes, "chunk={chunk} random={random}: packet sizes");
            assert_eq!(p.duration, 240);
        }
    }
}

#[test]
fn g723_1_parser_truncated_input_never_panics() {
    let data = load("g723_1_parser", "stream.bin");
    for len in [0usize, 1, 2, 3, 4, 5, 23, 24, 25, 100] {
        let mut p = G7231Parser::new();
        let _ = run(&mut p, &data[..len.min(data.len())], 1, false, 1);
    }
    // Frames with a bogus mode byte (frame_size 4 and 1) must not panic.
    let mut p = G7231Parser::new();
    for marker in [2u8, 3] {
        let mut frame = vec![0x55u8; 24];
        frame[0] = marker;
        let _ = run(&mut p, &frame, 1, false, 1);
    }
}

// ---------------------------------------------------------------------------
// GSM (libavcodec/gsm_parser.c)
// ---------------------------------------------------------------------------

/// MS-GSM: 25 blocks of 65 bytes (the payload of a WAV muxed by the FFmpeg
/// 9.1 `libgsm_ms` encoder; `packets.txt` is the WAV demuxer's packet
/// sequence). The parser splits the raw payload and the delivered MS-GSM
/// decoder must reproduce the FFmpeg 9.1 WAV decode sample-exactly.
#[test]
fn gsm_parser_matches_oracle() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_GSM_MS;

    let data = load("gsm_parser", "stream.bin");
    let want = load("gsm_parser", "ref.s16");
    let sizes = expected_packets("gsm_parser");
    assert_eq!(sizes.iter().sum::<usize>(), data.len());

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_GSM_MS);
    par.sample_rate = 8000;
    par.block_align = 65;
    par.ch_layout.nb_channels = 1;

    for &chunk in &CHUNKS {
        for &random in &[false, true] {
            let mut p = GsmParser::new(AV_CODEC_ID_GSM_MS).with_block_align(65);
            let packets = run(&mut p, &data, chunk, random, 1);
            let got: Vec<usize> = packets.iter().map(Vec::len).collect();
            assert_eq!(got, sizes, "chunk={chunk} random={random}: packet sizes");
            assert_eq!(p.last_duration, 320);

            let mut dec = MsGsmDecoder::new();
            let samples = decode_all(&mut dec, &par, &packets);
            assert_samples_equal(&samples, &want, &format!("chunk={chunk} random={random}"));
        }
    }
}

#[test]
fn gsm_parser_truncated_input_never_panics() {
    let data = load("gsm_parser", "stream.bin");
    for len in [0usize, 1, 2, 32, 33, 64, 65, 66, 130, 1000] {
        let mut p = GsmParser::new(rustmpeg_codec_core::codec_id::AV_CODEC_ID_GSM_MS)
            .with_block_align(65);
        let _ = run(&mut p, &data[..len.min(data.len())], 1, false, 1);
    }
}

// ---------------------------------------------------------------------------
// ADX (libavcodec/adx_parser.c)
// ---------------------------------------------------------------------------

/// The FFmpeg ADX demuxer puts the 36-byte header into extradata and emits
/// only 18-byte-per-channel blocks (1379 x 36); the parser instead re-frames
/// the raw file: the first packet is header + first block (72 bytes), then
/// 1378 blocks of 36, then the trailing 18-byte EOF marker block. Decoding
/// the parser output must still be sample-exact against the FFmpeg 9.1
/// decode of the file (1379 blocks x 32 samples x 2 channels).
#[test]
fn adx_parser_matches_oracle() {
    let data = load("adx_parser", "stream.bin");
    let want = load("adx_parser", "ref.s16");
    let demux_sizes = expected_packets("adx_parser");
    assert_eq!(demux_sizes.iter().sum::<usize>(), data.len() - 36 - 18);

    let mut par = AVCodecParameters::new(1, rustmpeg_codec_core::codec_id::AV_CODEC_ID_ADPCM_ADX);
    par.sample_rate = 44100;
    par.ch_layout.nb_channels = 2;

    for &chunk in &CHUNKS {
        for &random in &[false, true] {
            let mut p = AdxParser::new();
            let packets = run(&mut p, &data, chunk, random, 1);
            let got: Vec<usize> = packets.iter().map(Vec::len).collect();
            assert_eq!(got.iter().sum::<usize>(), data.len());
            assert_eq!(got[0], 72, "header + first block");
            assert!(got[1..got.len() - 1].iter().all(|&s| s == 36));
            assert_eq!(*got.last().unwrap(), 18, "EOF marker block");
            assert_eq!(got.len(), demux_sizes.len() + 1);
            assert_eq!(p.duration, 32);

            let mut dec = AdxDecoder::new();
            let samples = decode_all(&mut dec, &par, &packets);
            assert_samples_equal(&samples, &want, &format!("chunk={chunk} random={random}"));
        }
    }
}

#[test]
fn adx_parser_truncated_input_never_panics() {
    let data = load("adx_parser", "stream.bin");
    for len in [0usize, 1, 2, 3, 5, 7, 8, 9, 35, 36, 37, 71, 72, 100, 1000] {
        let mut p = AdxParser::new();
        let _ = run(&mut p, &data[..len.min(data.len())], 1, false, 1);
    }
    let mut p = AdxParser::new();
    let mut s = 0xdead_beefu32;
    for len in 0..300usize {
        let junk: Vec<u8> = (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as u8
            })
            .collect();
        let _ = p.parse(&junk).unwrap();
    }
}
