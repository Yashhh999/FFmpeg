//! Oracle tests for the `ffmpeg_opt` / `opt_common` port: option table
//! driven help text, listing options and the global-option plumbing.
//!
//! Comparison policy:
//! * `-h` basic help is compared byte-for-byte (after CRLF normalisation):
//!   both binaries render the same table with the same C `show_help_options`
//!   filters.
//! * Listing options (`-formats`, `-codecs`, `-filters`, ...) compare the
//!   header/legend block exactly and then check that every local registry
//!   entry appears in the oracle listing with the same long name. The local
//!   registries are subsets of the reference build's (see `opt_common`).
//! * `-progress` compares the key set of the progress script (values like
//!   `speed` are non-deterministic).
//!
//! System `ffmpeg` is located on PATH; when unavailable the tests print a
//! note and return without failing.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn oracle_ffmpeg() -> Option<PathBuf> {
    // cargo prepends this workspace's target directory to PATH when running
    // tests, so skip any candidate that is our own executable.
    let our = std::fs::canonicalize(our_ffmpeg()).ok();
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffmpeg.exe", "ffmpeg"] {
            let cand = dir.join(name);
            if !cand.is_file() {
                continue;
            }
            if std::fs::canonicalize(&cand).ok() == our {
                continue;
            }
            let Ok(out) = Command::new(&cand).arg("-version").output() else {
                continue;
            };
            if !out.status.success() {
                continue;
            }
            let text = String::from_utf8_lossy(&out.stdout);
            if text.contains("rustmpeg") {
                continue;
            }
            eprintln!("oracle: {}", text.lines().next().unwrap_or("ffmpeg"));
            return Some(cand);
        }
    }
    None
}

fn our_ffmpeg() -> &'static str {
    env!("CARGO_BIN_EXE_ffmpeg")
}

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rustmpeg-cli-opt-{}", std::process::id()));
    let dir = dir.join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(exe: &Path, args: &[&str]) -> Output {
    Command::new(exe)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", exe.display()))
}

fn norm(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace("\r\n", "\n")
}

fn stdout(o: &Output) -> String {
    norm(&o.stdout)
}

fn stderr(o: &Output) -> String {
    norm(&o.stderr)
}

/// Run the same informational command through both binaries.
fn pair(args: &[&str]) -> Option<(Output, Output)> {
    let oracle = oracle_ffmpeg()?;
    let ours = run(Path::new(our_ffmpeg()), args);
    let theirs = run(&oracle, args);
    Some((ours, theirs))
}

/// Minimal canonical PCM WAV writer (RIFF/WAVE, fmt 16 bytes, data).
fn write_wav(path: &Path, samples: &[i16], rate: u32, channels: u16) {
    let data_len = (samples.len() * 2) as u32;
    let block_align = channels * 2;
    let byte_rate = rate * u32::from(block_align);
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data_len).to_le_bytes());
    b.extend_from_slice(b"WAVE");
    b.extend_from_slice(b"fmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&channels.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&byte_rate.to_le_bytes());
    b.extend_from_slice(&block_align.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        b.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, b).unwrap();
}

fn wav_fixture(dir: &Path) -> String {
    let input = dir.join("in.wav");
    let samples: Vec<i16> = (0..800)
        .map(|i| (((i as f64) * 0.1).sin() * 12000.0) as i16)
        .collect();
    write_wav(&input, &samples, 8000, 1);
    input.to_str().unwrap().to_string()
}

#[derive(Debug, Clone)]
struct Chunk {
    tag: [u8; 4],
    payload: Vec<u8>,
}

fn parse_wav_chunks(data: &[u8]) -> Vec<Chunk> {
    assert_eq!(&data[0..4], b"RIFF");
    assert_eq!(&data[8..12], b"WAVE");
    let mut pos = 12usize;
    let mut out = Vec::new();
    while pos + 8 <= data.len() {
        let tag: [u8; 4] = data[pos..pos + 4].try_into().unwrap();
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let end = (pos + 8 + size).min(data.len());
        out.push(Chunk {
            tag,
            payload: data[pos + 8..end].to_vec(),
        });
        pos += 8 + size + (size & 1);
    }
    out
}

fn chunk<'a>(chunks: &'a [Chunk], tag: &[u8; 4]) -> Option<&'a Chunk> {
    chunks.iter().find(|c| &c.tag == tag)
}

// ------------------------------------------------------------------ help

#[test]
fn help_basic_matches_oracle_exactly() {
    let Some((ours, theirs)) = pair(&["-hide_banner", "-h"]) else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    assert!(ours.status.success());
    assert!(theirs.status.success());
    assert_eq!(stdout(&ours), stdout(&theirs), "basic -h text");
}

#[test]
fn help_basic_banner_matches_oracle_shape() {
    let Some((ours, theirs)) = pair(&["-h"]) else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    // Without -hide_banner the banner goes to stderr before the help text.
    assert!(stderr(&ours).starts_with("ffmpeg version"), "{}", stderr(&ours));
    assert!(stderr(&theirs).starts_with("ffmpeg version"), "{}", stderr(&theirs));
    assert_eq!(stdout(&ours), stdout(&theirs));
}

#[test]
fn help_long_lists_every_local_option() {
    let Some((ours, theirs)) = pair(&["-hide_banner", "-h", "long"]) else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let ours = stdout(&ours);
    let theirs = stdout(&theirs);
    assert!(ours.contains("Advanced global options:"));
    for line in ours.lines().filter(|l| l.starts_with('-')) {
        assert!(theirs.contains(line), "oracle long help lacks: {line}");
    }
    // Section titles are driven by the same flag filters, so the ordered
    // header list must match even though the option bodies may not.
    let headers = |s: &str| -> Vec<String> {
        s.lines()
            .filter(|l| l.ends_with(':') && !l.starts_with('-'))
            .map(str::to_string)
            .collect()
    };
    assert_eq!(headers(&ours), headers(&theirs));
}

#[test]
fn help_unknown_topic_matches_oracle() {
    let Some((ours, theirs)) = pair(&["-hide_banner", "-h", "foo"]) else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    // After show_help() installs log_callback_help the message goes to stdout.
    assert!(stdout(&ours).starts_with("Unknown help option 'foo'."));
    assert!(stdout(&theirs).starts_with("Unknown help option 'foo'."));
    assert!(stderr(&ours).is_empty(), "{}", stderr(&ours));
    assert_eq!(stdout(&ours), stdout(&theirs));
}

#[test]
fn help_type_topic_unknown_type_matches_oracle() {
    let Some((ours, theirs)) = pair(&["-hide_banner", "-h", "type=foo"]) else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    // `type` is not an AVOption class in either build -> unknown-topic path.
    assert_eq!(stdout(&ours), stdout(&theirs));
}

// ------------------------------------------------------------------ listings

#[test]
fn formats_listing_matches_oracle() {
    let Some((ours, theirs)) = pair(&["-hide_banner", "-formats"]) else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let ours = stdout(&ours);
    let theirs = stdout(&theirs);
    let header = "Formats:\n D.. = Demuxing supported\n .E. = Muxing supported\n ..d = Is a device\n ---\n";
    assert!(ours.starts_with(header), "{ours}");
    assert!(theirs.starts_with(header), "{theirs}");
    // Every local format that exists upstream must agree on the long name,
    // and our D/E columns must be a subset of the oracle's capabilities.
    for f in rustmpeg_cli::opt_common::FORMATS {
        if matches!(f.name, "png" | "ppm") {
            continue; // local image-pipe names (upstream: png_pipe/ppm_pipe)
        }
        // A format may appear on several lines (e.g. `matroska,webm` for the
        // demuxer and `matroska` for the muxer); union the capabilities of
        // every line whose name field contains ours.
        let mut found = false;
        let mut demux = false;
        let mut mux = false;
        for line in theirs.lines() {
            let flags: Vec<char> = line.chars().take(3).collect();
            if flags.len() < 3 {
                continue;
            }
            let Some(names) = line.split_whitespace().nth(1) else {
                continue;
            };
            if !names.split(',').any(|n| n == f.name) {
                continue;
            }
            found = true;
            demux |= flags[1] == 'D';
            mux |= flags[2] == 'E';
            if names == f.name {
                // C layout: " %c%c%s %-15s %s" -> long name starts at byte 21.
                let long = line.get(21..).unwrap_or("");
                assert_eq!(long, f.long_name, "long name mismatch for {}\nline: {line}", f.name);
            }
        }
        assert!(found, "oracle has no format {}", f.name);
        if f.demux {
            assert!(demux, "oracle cannot demux {}", f.name);
        }
        if f.mux {
            assert!(mux, "oracle cannot mux {}", f.name);
        }
    }
}

#[test]
fn listing_headers_match_oracle() {
    // (option, number of header lines compared exactly)
    let cases = [
        ("-codecs", 12usize),
        ("-decoders", 9),
        ("-encoders", 9),
        ("-filters", 8),
        ("-pix_fmts", 7),
        ("-layouts", 2),
        ("-sample_fmts", 1),
        ("-colors", 1),
        ("-protocols", 2),
        ("-dispositions", 1),
        ("-bsfs", 1),
        ("-hwaccels", 1),
        ("-muxers", 5),
        ("-demuxers", 5),
        ("-devices", 4),
    ];
    let oracle = oracle_ffmpeg();
    for (opt, n) in cases {
        let args = ["-hide_banner", opt];
        let ours = run(Path::new(our_ffmpeg()), &args);
        assert!(ours.status.success(), "{opt} failed");
        let ours = stdout(&ours);
        let Some(oracle) = &oracle else {
            continue;
        };
        let theirs = stdout(&run(oracle, &args));
        let oh: Vec<&str> = ours.lines().take(n).collect();
        let th: Vec<&str> = theirs.lines().take(n).collect();
        assert_eq!(oh, th, "header mismatch for {opt}");
    }
}

#[test]
fn codec_listing_entries_exist_in_oracle() {
    let Some((ours, theirs)) = pair(&["-hide_banner", "-codecs"]) else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let ours = stdout(&ours);
    let theirs = stdout(&theirs);
    let mut checked = 0;
    for line in ours.lines().skip(12) {
        let Some(name) = line.split_whitespace().nth(1) else {
            continue;
        };
        assert!(
            theirs.contains(&format!(" {name} ")),
            "oracle codec listing lacks {name}"
        );
        checked += 1;
    }
    assert!(checked > 3, "only {checked} local codecs listed");
}

#[test]
fn filter_listing_entries_exist_in_oracle() {
    let Some((ours, theirs)) = pair(&["-hide_banner", "-filters"]) else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let ours = stdout(&ours);
    let theirs = stdout(&theirs);
    for line in ours.lines().skip(8) {
        let name = line.split_whitespace().nth(1).unwrap_or("");
        assert!(theirs.contains(name), "oracle filter listing lacks {name}");
    }
}

#[test]
fn dispositions_listing_matches_oracle() {
    let Some((ours, theirs)) = pair(&["-hide_banner", "-dispositions"]) else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    assert_eq!(stdout(&ours), stdout(&theirs));
}

// ------------------------------------------------------------------ plumbing

#[test]
fn progress_keys_match_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("progress");
    let input = wav_fixture(&dir);
    let ours_prog = dir.join("ours_progress.txt");
    let oracle_prog = dir.join("oracle_progress.txt");
    let ours_wav = dir.join("ours.wav");
    let oracle_wav = dir.join("oracle.wav");

    let args = [
        "-y",
        "-hide_banner",
        "-nostats",
        "-i",
        &input,
        "-progress",
        ours_prog.to_str().unwrap(),
        "-c:a",
        "pcm_s16le",
        ours_wav.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(o.status.success(), "our ffmpeg failed: {}", stderr(&o));

    let mut oargs: Vec<&str> = args.to_vec();
    let n = oargs.len();
    oargs[n - 4] = oracle_prog.to_str().unwrap();
    oargs[n - 1] = oracle_wav.to_str().unwrap();
    let r = run(&oracle, &oargs);
    assert!(r.status.success(), "oracle ffmpeg failed: {}", stderr(&r));

    let keys = |p: &Path| -> Vec<String> {
        let text = std::fs::read_to_string(p).unwrap();
        let mut v: Vec<String> = text
            .lines()
            .filter_map(|l| l.split_once('=').map(|(k, _)| k.to_string()))
            .collect();
        v.dedup();
        v
    };
    let ours = keys(&ours_prog);
    let theirs = keys(&oracle_prog);
    assert_eq!(ours, theirs, "progress key sequence");
    let ours_text = std::fs::read_to_string(&ours_prog).unwrap();
    assert!(ours_text.contains("progress=end"), "{ours_text}");
}

#[test]
fn progress_pipe_writes_to_stdout() {
    let dir = scratch_dir("progress_pipe");
    let input = wav_fixture(&dir);
    let out = dir.join("o.wav");
    let args = [
        "-y",
        "-hide_banner",
        "-nostats",
        "-i",
        &input,
        "-progress",
        "pipe:",
        "-c:a",
        "pcm_s16le",
        out.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(o.status.success(), "our ffmpeg failed: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("progress=end"), "{out}");
    assert!(out.contains("total_size="), "{out}");
}

#[test]
fn benchmark_lines_match_oracle_shape() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("bench");
    let input = wav_fixture(&dir);
    let ours_wav = dir.join("ours.wav");
    let oracle_wav = dir.join("oracle.wav");
    let args = [
        "-y",
        "-hide_banner",
        "-benchmark",
        "-i",
        &input,
        "-c:a",
        "pcm_s16le",
        ours_wav.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(o.status.success(), "our ffmpeg failed: {}", stderr(&o));
    let mut oargs: Vec<&str> = args.to_vec();
    let n = oargs.len();
    oargs[n - 1] = oracle_wav.to_str().unwrap();
    let r = run(&oracle, &oargs);
    assert!(r.status.success(), "oracle ffmpeg failed: {}", stderr(&r));
    for text in [stderr(&o), stderr(&r)] {
        assert!(text.contains("bench: utime="), "{text}");
        assert!(text.contains("bench: maxrss="), "{text}");
        let line = text
            .lines()
            .find(|l| l.contains("bench: utime="))
            .unwrap();
        assert!(line.contains("stime=") && line.contains("rtime="), "{line}");
    }
}

#[test]
fn stats_period_message_matches_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("stats_period");
    let input = wav_fixture(&dir);
    let ours_wav = dir.join("ours.wav");
    let oracle_wav = dir.join("oracle.wav");
    let args = [
        "-y",
        "-hide_banner",
        "-stats_period",
        "0.1",
        "-i",
        &input,
        "-c:a",
        "pcm_s16le",
        ours_wav.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(o.status.success(), "our ffmpeg failed: {}", stderr(&o));
    let mut oargs: Vec<&str> = args.to_vec();
    let n = oargs.len();
    oargs[n - 1] = oracle_wav.to_str().unwrap();
    let r = run(&oracle, &oargs);
    assert!(r.status.success());
    let msg = "ffmpeg stats and -progress period set to 0.1.";
    assert!(stderr(&o).contains(msg), "{}", stderr(&o));
    assert!(stderr(&r).contains(msg), "{}", stderr(&r));

    // Invalid period: same diagnostic and exit code.
    let x_wav = dir.join("x.wav");
    let bad = ["-hide_banner", "-stats_period", "0", "-i", &input, x_wav.to_str().unwrap()];
    let o = run(Path::new(our_ffmpeg()), &bad);
    let r = run(&oracle, &bad);
    // Documented limit: upstream exits with the negative AVERROR value,
    // this CLI normalises option errors to exit code 1.
    assert!(!o.status.success());
    assert!(!r.status.success());
    assert!(stderr(&o).contains("stats_period 0 must be positive."), "{}", stderr(&o));
    assert!(stderr(&r).contains("stats_period 0 must be positive."), "{}", stderr(&r));
}

#[test]
fn shortest_output_matches_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("shortest");
    let input = wav_fixture(&dir);
    let ours_out = dir.join("ours.wav");
    let oracle_out = dir.join("oracle.wav");
    let args = [
        "-y",
        "-hide_banner",
        "-i",
        &input,
        "-shortest",
        "-c:a",
        "pcm_s16le",
        ours_out.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(o.status.success(), "our ffmpeg failed: {}", stderr(&o));
    let mut oargs: Vec<&str> = args.to_vec();
    let n = oargs.len();
    oargs[n - 1] = oracle_out.to_str().unwrap();
    let r = run(&oracle, &oargs);
    assert!(r.status.success(), "oracle ffmpeg failed: {}", stderr(&r));

    let ours = parse_wav_chunks(&std::fs::read(&ours_out).unwrap());
    let theirs = parse_wav_chunks(&std::fs::read(&oracle_out).unwrap());
    assert_eq!(
        chunk(&ours, b"data").unwrap().payload,
        chunk(&theirs, b"data").unwrap().payload
    );
}

#[test]
fn copyts_start_at_zero_accepted_and_payload_matches() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("copyts");
    let input = wav_fixture(&dir);
    let ours_out = dir.join("ours.wav");
    let oracle_out = dir.join("oracle.wav");
    let args = [
        "-y",
        "-hide_banner",
        "-copyts",
        "-start_at_zero",
        "-i",
        &input,
        "-c:a",
        "pcm_s16le",
        ours_out.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(o.status.success(), "our ffmpeg failed: {}", stderr(&o));
    let mut oargs: Vec<&str> = args.to_vec();
    let n = oargs.len();
    oargs[n - 1] = oracle_out.to_str().unwrap();
    let r = run(&oracle, &oargs);
    assert!(r.status.success(), "oracle ffmpeg failed: {}", stderr(&r));

    let ours = parse_wav_chunks(&std::fs::read(&ours_out).unwrap());
    let theirs = parse_wav_chunks(&std::fs::read(&oracle_out).unwrap());
    assert_eq!(
        chunk(&ours, b"data").unwrap().payload,
        chunk(&theirs, b"data").unwrap().payload
    );
}

#[test]
fn per_stream_specifier_options_match_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("per_stream");
    let input = wav_fixture(&dir);
    let ours_out = dir.join("ours.wav");
    let oracle_out = dir.join("oracle.wav");
    let args = [
        "-y",
        "-hide_banner",
        "-i",
        &input,
        "-c:a:0",
        "pcm_s16le",
        "-b:a:0",
        "64k",
        ours_out.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(o.status.success(), "our ffmpeg failed: {}", stderr(&o));
    let mut oargs: Vec<&str> = args.to_vec();
    let n = oargs.len();
    oargs[n - 1] = oracle_out.to_str().unwrap();
    let r = run(&oracle, &oargs);
    assert!(r.status.success(), "oracle ffmpeg failed: {}", stderr(&r));

    let ours = parse_wav_chunks(&std::fs::read(&ours_out).unwrap());
    let theirs = parse_wav_chunks(&std::fs::read(&oracle_out).unwrap());
    assert_eq!(
        chunk(&ours, b"data").unwrap().payload,
        chunk(&theirs, b"data").unwrap().payload
    );
}

#[test]
fn output_only_option_on_input_group_rejected_like_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("group_check");
    let input = wav_fixture(&dir);
    let args = [
        "-hide_banner",
        "-shortest",
        "-i",
        &input,
        "-f",
        "null",
        "-",
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    let r = run(&oracle, &args);
    assert!(!o.status.success());
    assert!(!r.status.success());
    assert_eq!(stderr(&o), stderr(&r), "group error text");
}

#[test]
fn input_only_option_on_output_group_rejected_like_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("group_check_out");
    let input = wav_fixture(&dir);
    let out = dir.join("o.wav");
    let args = ["-hide_banner", "-y", "-i", &input, "-sseof", "0.1", out.to_str().unwrap()];
    let o = run(Path::new(our_ffmpeg()), &args);
    let r = run(&oracle, &args);
    assert!(!o.status.success());
    assert!(!r.status.success());
    // The oracle opens the input first and logs it; compare the final three
    // lines (the parse/open error block).
    let tail = |s: &str| -> Vec<String> { s.lines().rev().take(3).map(str::to_string).collect::<Vec<_>>().into_iter().rev().collect() };
    assert_eq!(tail(&stderr(&o)), tail(&stderr(&r)), "output group error text");
}

#[test]
fn avoption_passthrough_accepted() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("avoption");
    let input = wav_fixture(&dir);
    let o_wav = dir.join("o.wav");
    let args = [
        "-y",
        "-hide_banner",
        "-probesize",
        "32",
        "-i",
        &input,
        "-c:a",
        "pcm_s16le",
        o_wav.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    let r = run(&oracle, &args);
    assert!(o.status.success(), "our ffmpeg failed: {}", stderr(&o));
    assert!(r.status.success(), "oracle ffmpeg failed: {}", stderr(&r));

    // An unknown option with a value is still rejected (opt_default finds no
    // AVOption class entry for it).
    let x_wav = dir.join("x.wav");
    let bad = ["-hide_banner", "-bogusoption123", "5", "-i", &input, x_wav.to_str().unwrap()];
    let o = run(Path::new(our_ffmpeg()), &bad);
    let r = run(&oracle, &bad);
    assert!(!o.status.success());
    assert!(!r.status.success());
    assert!(stderr(&o).contains("Unrecognized option 'bogusoption123'."), "{}", stderr(&o));
    assert!(stderr(&r).contains("Unrecognized option 'bogusoption123'."), "{}", stderr(&r));
}

#[test]
fn filter_specifier_form_matches_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("filter_spec");
    let input = dir.join("in.yuv");
    // Two 32x16 yuv420p frames with a deterministic pattern.
    let frame = 32 * 16 * 3 / 2;
    let data: Vec<u8> = (0..frame * 2).map(|i| (i % 251) as u8).collect();
    std::fs::write(&input, data).unwrap();
    let ours_out = dir.join("ours.yuv");
    let oracle_out = dir.join("oracle.yuv");
    let inp = input.to_str().unwrap();
    let args = [
        "-y",
        "-hide_banner",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        "32x16",
        "-r",
        "5",
        "-i",
        inp,
        // The specifier-preserving spelling of -vf.
        "-filter:v",
        "null",
        "-f",
        "rawvideo",
        ours_out.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(o.status.success(), "our ffmpeg failed: {}", stderr(&o));
    let mut oargs: Vec<&str> = args.to_vec();
    let n = oargs.len();
    oargs[n - 1] = oracle_out.to_str().unwrap();
    let r = run(&oracle, &oargs);
    assert!(r.status.success(), "oracle ffmpeg failed: {}", stderr(&r));
    assert_eq!(
        std::fs::read(&ours_out).unwrap(),
        std::fs::read(&oracle_out).unwrap()
    );
}

#[test]
fn dashdash_ends_option_parsing() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("dashdash");
    let input = wav_fixture(&dir);
    let ours_out = dir.join("ours.wav");
    let oracle_out = dir.join("oracle.wav");
    let args = [
        "-y",
        "-hide_banner",
        "-i",
        &input,
        "-c:a",
        "pcm_s16le",
        "--",
        ours_out.to_str().unwrap(),
    ];
    let o = run(Path::new(our_ffmpeg()), &args);
    assert!(o.status.success(), "our ffmpeg failed: {}", stderr(&o));
    let mut oargs: Vec<&str> = args.to_vec();
    let n = oargs.len();
    oargs[n - 1] = oracle_out.to_str().unwrap();
    let r = run(&oracle, &oargs);
    assert!(r.status.success(), "oracle ffmpeg failed: {}", stderr(&r));
}
