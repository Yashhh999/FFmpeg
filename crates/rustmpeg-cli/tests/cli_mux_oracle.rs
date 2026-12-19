//! End-to-end oracle tests for the `ffmpeg_mux` / `ffmpeg` port: run the
//! rustmpeg `ffmpeg` binary and the system FFmpeg 9.1 binary with the same
//! argv on the same generated WAV input, then compare the output.
//!
//! These commands all go through the ported Muxer object model
//! (`mux_check_init` → `muxer_thread`/`write_packet` → `of_write_trailer`):
//! remux (`-c:a copy`, exercising `of_streamcopy`), PCM re-encode, `-map`,
//! and `-ss`/`-t` trims.
//!
//! Comparison policy (same as the other CLI oracle tests): the local WAV
//! muxer does not write the oracle's `LIST/INFO` metadata chunk, so WAV
//! outputs are compared after stripping `LIST`; the sample payload must be
//! byte-identical. The final status line is checked for the upstream shape
//! (`size=...KiB time=... bitrate=... speed=...`) and the muxing-overhead
//! summary.
//!
//! Documented limit: `-ss`/`-t` combined with `-c:a copy` is not compared.
//! Upstream `of_streamcopy()` keeps whole packets inside the window, while
//! the local pipeline trims sample-accurately before the muxer (the
//! pre-existing trim model of this CLI), so the two outputs legitimately
//! differ in length. Re-encode trims are compared.
//!
//! System `ffmpeg` is located on PATH; when unavailable the tests print a
//! note and return without failing.

use std::path::{Path, PathBuf};
use std::process::Command;

fn oracle_ffmpeg() -> Option<PathBuf> {
    // cargo prepends this workspace's target directory to PATH when running
    // tests, so a plain `ffmpeg` lookup can resolve to the binary under test.
    // Walk PATH and skip any candidate that is our own executable.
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
    let dir = std::env::temp_dir().join(format!("rustmpeg-cli-mux-{}", std::process::id()));
    let dir = dir.join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(exe: &Path, args: &[&str]) -> std::process::Output {
    Command::new(exe)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", exe.display()))
}

fn replace_last<'a>(args: &[&'a str], new_last: &'a str) -> Vec<&'a str> {
    let mut v = args.to_vec();
    let n = v.len();
    v[n - 1] = new_last;
    v
}

/// Canonical PCM WAV fixture: `n` samples of a deterministic ramp.
fn write_wav(path: &Path, n: usize, rate: u32, channels: u16) {
    let mut b = Vec::new();
    let data_len = (n * 2 * channels as usize) as u32;
    let block_align = channels * 2;
    let byte_rate = rate * u32::from(block_align);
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
    for i in 0..n {
        let s = (((i as f64) * 0.13).sin() * 12000.0) as i16;
        for c in 0..channels {
            let v = s.wrapping_add((c as i16) * 7);
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, b).unwrap();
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

/// Rebuild a RIFF/WAVE file without LIST chunks (the oracle's INFO metadata).
fn strip_list(data: &[u8]) -> Vec<u8> {
    let chunks = parse_wav_chunks(data);
    let mut body = Vec::new();
    for c in &chunks {
        if &c.tag == b"LIST" {
            continue;
        }
        body.extend_from_slice(&c.tag);
        body.extend_from_slice(&(c.payload.len() as u32).to_le_bytes());
        body.extend_from_slice(&c.payload);
        if c.payload.len() % 2 == 1 {
            body.push(0);
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(&body);
    out
}

fn assert_bytes_eq(what: &str, ours: &[u8], oracle: &[u8]) {
    if let Some(i) = ours
        .iter()
        .zip(oracle.iter())
        .position(|(x, y)| x != y)
        .or_else(|| {
            if ours.len() != oracle.len() {
                Some(ours.len().min(oracle.len()))
            } else {
                None
            }
        })
    {
        panic!(
            "{what}: first difference at byte {i} (ours len {}, oracle len {})",
            ours.len(),
            oracle.len()
        );
    }
}

struct Pair {
    ours: Vec<u8>,
    oracle: Vec<u8>,
    stderr: String,
}

/// Run the same WAV command through both binaries and return the outputs.
fn transcode_pair(dir: &Path, oracle: &Path, extra: &[&str]) -> Pair {
    let input = dir.join("in.wav");
    if !input.exists() {
        write_wav(&input, 8000, 8000, 1);
    }
    let ours_out = dir.join("ours.wav");
    let oracle_out = dir.join("oracle.wav");
    let inp = input.to_str().unwrap();

    let mut full: Vec<&str> = vec!["-y", "-hide_banner"];
    if extra.contains(&"-i") {
        full.extend_from_slice(extra);
    } else {
        full.push("-i");
        full.push(inp);
        full.extend_from_slice(extra);
    }
    full.push(ours_out.to_str().unwrap());

    let o = run(Path::new(our_ffmpeg()), &full);
    assert!(
        o.status.success(),
        "our ffmpeg failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );

    let oargs = replace_last(&full, oracle_out.to_str().unwrap());
    let r = run(oracle, &oargs);
    assert!(
        r.status.success(),
        "oracle ffmpeg failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    Pair {
        ours: std::fs::read(&ours_out).unwrap(),
        oracle: std::fs::read(&oracle_out).unwrap(),
        stderr: String::from_utf8_lossy(&o.stderr).into_owned(),
    }
}

fn assert_upstream_status_shape(stderr: &str) {
    let last = stderr
        .lines()
        .rev()
        .find(|l| l.contains("size=") && l.contains("bitrate="))
        .unwrap_or_else(|| panic!("no status line in stderr:\n{stderr}"));
    assert!(last.contains(" time="), "status line: {last}");
    assert!(last.contains(" speed="), "status line: {last}");
    assert!(
        stderr.contains("muxing overhead:"),
        "no muxing overhead summary in stderr:\n{stderr}"
    );
}

#[test]
fn wav_remux_copy_matches_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("remux_copy");
    let p = transcode_pair(&dir, &oracle, &["-c:a", "copy"]);
    assert_bytes_eq("remux copy after LIST strip", &p.ours, &strip_list(&p.oracle));
    assert_upstream_status_shape(&p.stderr);
}

#[test]
fn wav_reencode_pcm_s16_matches_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("reenc_s16");
    let p = transcode_pair(&dir, &oracle, &["-c:a", "pcm_s16le"]);
    assert_bytes_eq("reencode s16 after LIST strip", &p.ours, &strip_list(&p.oracle));
    assert_upstream_status_shape(&p.stderr);
}

#[test]
fn wav_map_and_reencode_matches_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("map");
    let p = transcode_pair(&dir, &oracle, &["-map", "0:a", "-c:a", "pcm_s16le"]);
    assert_bytes_eq("map after LIST strip", &p.ours, &strip_list(&p.oracle));
}

#[test]
fn wav_trim_t_matches_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("trim_t");
    let p = transcode_pair(&dir, &oracle, &["-t", "0.5", "-c:a", "pcm_s16le"]);
    assert_bytes_eq("trim -t after LIST strip", &p.ours, &strip_list(&p.oracle));
}

#[test]
fn wav_trim_ss_t_matches_oracle() {
    let Some(oracle) = oracle_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("trim_ss_t");
    let p = transcode_pair(
        &dir,
        &oracle,
        &["-ss", "0.1", "-t", "0.25", "-c:a", "pcm_s16le"],
    );
    assert_bytes_eq("trim -ss/-t after LIST strip", &p.ours, &strip_list(&p.oracle));
}
