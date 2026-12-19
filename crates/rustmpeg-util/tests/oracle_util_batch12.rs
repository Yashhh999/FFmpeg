//! Oracle batch 12 for `libavutil/fifo.c`, `file.c`, `file_open.c` and
//! `fixed_dsp.c` (release/9.1).
//!
//! Oracle sources:
//! * `libavutil/tests/fifo.c` is ported literally: the deterministic first
//!   half asserts the exact stdout of the upstream program (captured from
//!   release/9.1 built with MSYS2 gcc), and the LFG-driven callback half runs
//!   the same invariant checks for a fixed seed (upstream returns 0 for every
//!   seed, so any seed is a valid oracle).
//! * `libavutil/tests/file.c` is ported literally, including the log-level
//!   offset checks through a captured log callback.
//! * `fixed_dsp.c` has no upstream unit test, so a C harness linked against
//!   the real release/9.1 libavutil printed every kernel result for
//!   deterministic LCG inputs; `tests/fixtures/fixed_dsp_oracle.txt` is that
//!   exact output and the Rust port must reproduce it line for line.
//! * `file_open.c` (and the shared mapping helpers of `file.c`) are checked
//!   against the same C harness observables: open modes, errno values,
//!   `fopen` mode-string parsing, temp-file properties and the final bytes of
//!   a shared mapping.

use std::fs;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::Mutex;

use rustmpeg_util::error::{av_err2str, averror, AVERROR_BUG};
use rustmpeg_util::fifo::{
    av_fifo_alloc2, av_fifo_auto_grow_limit, av_fifo_can_read, av_fifo_can_write, av_fifo_drain2,
    av_fifo_elem_size, av_fifo_freep2, av_fifo_grow2, av_fifo_peek, av_fifo_peek_to_cb,
    av_fifo_read, av_fifo_read_to_cb, av_fifo_reset2, av_fifo_write, av_fifo_write_from_cb,
    AV_FIFO_FLAG_AUTO_GROW, ENOSPC,
};
use rustmpeg_util::file::{av_file_map, av_file_map_shared, av_file_unmap, av_file_unmap_shared};
use rustmpeg_util::file_open::{
    avpriv_fopen_utf8, avpriv_open, avpriv_tempfile, EEXIST, EINVAL, ENOENT, O_APPEND, O_CREAT,
    O_EXCL, O_RDONLY, O_RDWR, O_TRUNC, O_WRONLY,
};
use rustmpeg_util::fixed_dsp::{
    avpriv_alloc_fixed_dsp, butterflies_fixed, fixed_sqrt, scalarproduct_fixed, AVFixedDSPContext,
};
use rustmpeg_util::lfg::{av_lfg_get, av_lfg_init, AVLFG};
use rustmpeg_util::log::{av_log_default_callback, av_log_set_callback, AV_LOG_ERROR};
use rustmpeg_util::opt::OptObject;

fn scratch_dir(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "rustmpeg_util_batch12_{}_{}",
        std::process::id(),
        name
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("scratch dir");
    p
}

fn read_i32(bytes: &[u8]) -> i32 {
    i32::from_ne_bytes(bytes[..4].try_into().unwrap())
}

// =========================================================================
// libavutil/fifo.c
// =========================================================================

/// Exact stdout of `libavutil/tests/fifo` (release/9.1) for the
/// deterministic half; the callback half prints nothing on success.
const FIFO_EXPECTED: &str = r#"0: 0
1: 1
2: 2
3: 3
4: 4
5: 5
6: 6
7: 7
8: 8
9: 9
10: 10
11: 11
12: 12

0: 0
1: 1
2: 2
3: 3
4: 4
5: 5
6: 6
7: 7
8: 8
9: 9
10: 10
11: 11
12: 12

0 1 2 3 4 5 6 7 8 9 10 11 12
0: 0
1: 1
2: 2
3: 3
4: 4
5: 5
6: 6
7: 7
8: 8
9: 9
10: 10
11: 11
12: 12

0: 0
1: 1
2: 2
3: 3
4: 4
5: 5
6: 6
7: 7
8: 8
9: 9
10: 10
11: 11
12: 12
13: 13
14: 14
15: 15
16: 16
17: 17
18: 18
19: 19
20: 20
21: 21
22: 22
23: 23
24: 24
25: 25
26: 26
27: 27
"#;

#[test]
fn fifo_matches_upstream_test() {
    let mut out = String::new();

    // create a FIFO buffer
    let mut fifo = av_fifo_alloc2(13, 4, 0).expect("AVFifo");

    // fill data
    let mut i: i32 = 0;
    while av_fifo_can_write(&fifo) > 0 {
        assert_eq!(av_fifo_write(&mut fifo, &i.to_ne_bytes(), 1), 0);
        i += 1;
    }

    // peek_at at FIFO
    let n = av_fifo_can_read(&fifo);
    for i in 0..n {
        let mut j = [0u8; 4];
        assert_eq!(av_fifo_peek(&fifo, &mut j, 1, i), 0);
        out.push_str(&format!("{i}: {}\n", read_i32(&j)));
    }
    out.push('\n');

    // generic peek at FIFO
    let n = av_fifo_can_read(&fifo);
    let mut p = vec![0u8; n * av_fifo_elem_size(&fifo)];
    assert_eq!(av_fifo_peek(&fifo, &mut p, n, 0), 0);

    // read data at p
    for i in 0..n {
        out.push_str(&format!("{i}: {}\n", read_i32(&p[i * 4..])));
    }
    out.push('\n');

    // read data
    let mut i = 0;
    while av_fifo_can_read(&fifo) > 0 {
        let mut j = [0u8; 4];
        assert_eq!(av_fifo_read(&mut fifo, &mut j, 1), 0);
        let j = read_i32(&j);
        out.push_str(&if i == 0 {
            format!("{j}")
        } else {
            format!(" {j}")
        });
        i += 1;
    }
    out.push('\n');

    // fill data
    let mut i: i32 = 0;
    while av_fifo_can_write(&fifo) > 0 {
        assert_eq!(av_fifo_write(&mut fifo, &i.to_ne_bytes(), 1), 0);
        i += 1;
    }

    // peek_at at FIFO
    let n = av_fifo_can_read(&fifo);
    for i in 0..n {
        let mut j = [0u8; 4];
        assert_eq!(av_fifo_peek(&fifo, &mut j, 1, i), 0);
        out.push_str(&format!("{i}: {}\n", read_i32(&j)));
    }
    out.push('\n');

    // test fifo_grow
    assert_eq!(av_fifo_grow2(&mut fifo, 15), 0);

    // fill data
    let n = av_fifo_can_read(&fifo);
    let mut i = n as i32;
    while av_fifo_can_write(&fifo) > 0 {
        assert_eq!(av_fifo_write(&mut fifo, &i.to_ne_bytes(), 1), 0);
        i += 1;
    }

    // peek_at at FIFO
    let n = av_fifo_can_read(&fifo);
    for i in 0..n {
        let mut j = [0u8; 4];
        assert_eq!(av_fifo_peek(&fifo, &mut j, 1, i), 0);
        out.push_str(&format!("{i}: {}\n", read_i32(&j)));
    }

    let mut fifo = Some(fifo);
    av_fifo_freep2(&mut fifo);
    assert!(fifo.is_none());

    assert_eq!(out, FIFO_EXPECTED);
}

#[derive(Default)]
struct CBState {
    read_idx: u32,
    write_idx: u32,
    to_process: u32,
    offset: u32,
}

fn read_cb(s: &mut CBState, buf: &mut [u8], nb_elems: &mut usize) -> i32 {
    *nb_elems = (*nb_elems).min(s.to_process as usize);

    for i in 0..*nb_elems {
        let b = u32::from_ne_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap());
        if b != s.read_idx.wrapping_add(s.offset).wrapping_add(i as u32) {
            return AVERROR_BUG;
        }
    }

    s.offset = s.offset.wrapping_add(*nb_elems as u32);
    s.to_process -= *nb_elems as u32;
    0
}

fn write_cb(s: &mut CBState, buf: &mut [u8], nb_elems: &mut usize) -> i32 {
    *nb_elems = (*nb_elems).min(s.to_process as usize);

    for i in 0..*nb_elems {
        let v = s.write_idx.wrapping_add(i as u32);
        buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    }

    s.write_idx = s.write_idx.wrapping_add(*nb_elems as u32);
    s.to_process -= *nb_elems as u32;
    0
}

/// The LFG-driven half of `libavutil/tests/fifo.c`. Upstream picks a random
/// seed and only fails on an invariant violation, so a fixed seed exercises
/// the same code path deterministically.
#[test]
fn fifo_callback_stress_matches_upstream_test() {
    let mut lfg = AVLFG::default();
    av_lfg_init(&mut lfg, 0x1234_5678);

    let mut fifo = av_fifo_alloc2(1, 4, AV_FIFO_FLAG_AUTO_GROW).expect("AVFifo");
    let mut s = CBState::default();

    for _ in 0..32 {
        let mut nb_elems: usize = 16;
        let mut to_process = (av_lfg_get(&mut lfg) as usize) % nb_elems;

        s.to_process = to_process as u32;

        let ret = av_fifo_write_from_cb(&mut fifo, write_cb, &mut s, &mut nb_elems);
        assert!(
            ret >= 0 && s.to_process == 0 && nb_elems == to_process,
            "FIFO write fail"
        );

        nb_elems = av_fifo_can_read(&fifo);
        if nb_elems > 1 {
            s.offset = (av_lfg_get(&mut lfg) as usize % (nb_elems - 1)) as u32;
            nb_elems -= s.offset as usize;

            s.to_process = (av_lfg_get(&mut lfg) as usize % nb_elems) as u32;
            to_process = s.to_process as usize;

            let offset = s.offset as usize;
            let ret = av_fifo_peek_to_cb(&fifo, read_cb, &mut s, &mut nb_elems, offset);
            assert!(
                ret >= 0 && s.to_process == 0 && nb_elems == to_process,
                "FIFO peek fail"
            );
        }

        nb_elems = av_fifo_can_read(&fifo);
        to_process = if nb_elems != 0 {
            (av_lfg_get(&mut lfg) as usize) % nb_elems
        } else {
            0
        };
        s.to_process = to_process as u32;
        s.offset = 0;

        let ret = av_fifo_read_to_cb(&mut fifo, read_cb, &mut s, &mut nb_elems);
        assert!(
            ret >= 0 && s.to_process == 0 && to_process == nb_elems,
            "FIFO read fail"
        );
        s.read_idx = s.read_idx.wrapping_add(s.offset);
    }
}

#[test]
fn fifo_edge_cases() {
    // elem_size 0 is rejected.
    assert!(av_fifo_alloc2(4, 0, 0).is_none());

    // No auto-grow: a full FIFO reports ENOSPC and writes nothing.
    let mut f = av_fifo_alloc2(2, 4, 0).expect("fifo");
    assert_eq!(av_fifo_write(&mut f, &[1u8; 8], 2), 0);
    assert_eq!(av_fifo_can_write(&f), 0);
    let mut nb = 1;
    let ret = av_fifo_write_from_cb(
        &mut f,
        |_: &mut (), buf: &mut [u8], n: &mut usize| {
            *n = (*n).min(1);
            buf[..4].copy_from_slice(&7u32.to_ne_bytes());
            0
        },
        &mut (),
        &mut nb,
    );
    assert_eq!(ret, averror(ENOSPC));
    assert_eq!(nb, 1); // untouched on failure

    // Auto-grow doubles the need when there is room, and the limit is exact.
    let mut f = av_fifo_alloc2(1, 4, AV_FIFO_FLAG_AUTO_GROW).expect("fifo");
    av_fifo_auto_grow_limit(&mut f, 3);
    let data: Vec<u8> = (0u32..3).flat_map(|v| v.to_ne_bytes()).collect();
    assert_eq!(av_fifo_write(&mut f, &data, 3), 0);
    assert_eq!(av_fifo_can_read(&f), 3);
    assert_eq!(av_fifo_can_write(&f), 0);
    // limit reached: no more growth.
    assert_eq!(av_fifo_write(&mut f, &[0u8; 4], 1), averror(ENOSPC));

    let mut out = vec![0u8; 12];
    assert_eq!(av_fifo_read(&mut f, &mut out, 3), 0);
    assert_eq!(out, data);
    assert_eq!(av_fifo_can_read(&f), 0);

    // Peek validates offset + count: EINVAL, and *nb_elems is zeroed.
    let mut f = av_fifo_alloc2(4, 1, 0).expect("fifo");
    assert_eq!(av_fifo_write(&mut f, b"abc", 3), 0);
    let mut dst = [0u8; 4];
    assert_eq!(av_fifo_peek(&f, &mut dst, 1, 4), averror(EINVAL));
    let mut nb = 2;
    assert_eq!(
        av_fifo_peek_to_cb(
            &f,
            |_: &mut (), _buf: &mut [u8], _n: &mut usize| 0,
            &mut (),
            &mut nb,
            2
        ),
        averror(EINVAL)
    );
    assert_eq!(nb, 0);

    // A partially consuming callback leaves the rest queued, and a callback
    // error is returned after the written part is kept.
    let ret = av_fifo_write_from_cb(
        &mut f,
        |_: &mut (), buf: &mut [u8], n: &mut usize| {
            *n = 1;
            buf[0] = b'Z';
            0
        },
        &mut (),
        &mut 1,
    );
    assert_eq!(ret, 0);
    assert_eq!(av_fifo_can_read(&f), 4);

    av_fifo_drain2(&mut f, 1);
    let ret = av_fifo_write_from_cb(
        &mut f,
        |_: &mut (), _buf: &mut [u8], _n: &mut usize| AVERROR_BUG,
        &mut (),
        &mut 1,
    );
    assert_eq!(ret, AVERROR_BUG);

    // reset2 empties it without touching the capacity.
    av_fifo_reset2(&mut f);
    assert_eq!(av_fifo_can_read(&f), 0);
    assert_eq!(av_fifo_can_write(&f), 4);
    assert_eq!(av_fifo_write(&mut f, b"wxyz", 4), 0);
}

#[test]
#[should_panic(expected = "av_fifo_drain2")]
fn fifo_drain_past_end_panics() {
    // av_assert0(cur_size >= size) in C.
    let mut f = av_fifo_alloc2(4, 1, 0).expect("fifo");
    assert_eq!(av_fifo_write(&mut f, b"ab", 2), 0);
    av_fifo_drain2(&mut f, 3);
}

// =========================================================================
// libavutil/file.c
// =========================================================================

static LOG_LOCK: Mutex<()> = Mutex::new(());
static CAPTURE: Mutex<Vec<(i32, String)>> = Mutex::new(Vec::new());

fn capture_callback(_avcl: Option<&OptObject>, level: i32, msg: &str) {
    CAPTURE.lock().unwrap().push((level, msg.to_string()));
}

/// Literal port of `libavutil/tests/file.c`.
#[test]
fn file_map_matches_upstream_test() {
    let _g = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = scratch_dir("file_map");
    let path = dir.join("file_map_input.txt");
    let content = b"libavutil file test\n";
    fs::write(&path, content).unwrap();

    CAPTURE.lock().unwrap().clear();
    av_log_set_callback(Some(capture_callback));

    // map an existing file and verify it is non-empty and readable
    let mut buf = av_file_map(path.to_str().unwrap(), 0).expect("av_file_map");
    assert!(!buf.is_empty());
    assert_eq!(buf, content);
    av_file_unmap(&mut buf, content.len());
    assert!(buf.is_empty());

    // for offset i, error must be logged at AV_LOG_ERROR + i
    for i in 0..2 {
        CAPTURE.lock().unwrap().clear();
        let err = av_file_map("no_such_file_xyz", i).expect_err("missing file");
        assert_eq!(err, averror(ENOENT));
        let capture = CAPTURE.lock().unwrap();
        assert_eq!(capture.len(), 1);
        assert_eq!(capture[0].0, AV_LOG_ERROR + i);
        assert_eq!(
            capture[0].1,
            format!("Cannot read file 'no_such_file_xyz': {}\n", av_err2str(err))
        );
    }

    av_log_set_callback(Some(av_log_default_callback));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn file_map_contents_and_zero_size() {
    let _g = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = scratch_dir("file_map2");

    // A binary file round-trips byte for byte.
    let path = dir.join("binary.bin");
    let mut data = Vec::new();
    for i in 0..1000u32 {
        data.extend_from_slice(&i.wrapping_mul(2654435761).to_le_bytes());
    }
    fs::write(&path, &data).unwrap();
    let buf = av_file_map(path.to_str().unwrap(), 0).expect("map");
    assert_eq!(buf, data);

    // Zero-size file: success with an empty buffer (C: NULL / size 0).
    let empty = dir.join("empty.bin");
    fs::write(&empty, b"").unwrap();
    let mut buf = av_file_map(empty.to_str().unwrap(), 0).expect("empty map");
    assert!(buf.is_empty());
    av_file_unmap(&mut buf, 0);
    assert!(buf.is_empty());

    // A missing file logs at AV_LOG_ERROR (offset 0) and returns ENOENT.
    CAPTURE.lock().unwrap().clear();
    av_log_set_callback(Some(capture_callback));
    let err = av_file_map(dir.join("nope").to_str().unwrap(), 0).unwrap_err();
    assert_eq!(err, averror(ENOENT));
    assert_eq!(CAPTURE.lock().unwrap()[0].0, AV_LOG_ERROR);
    av_log_set_callback(Some(av_log_default_callback));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn file_map_shared_roundtrip() {
    let dir = scratch_dir("shared");
    let path = dir.join("shared.tmp");
    fs::write(&path, b"abcd").unwrap();

    let mut f = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();

    // Mapping 8 bytes extends the 4-byte file, like the Windows mapping object.
    let mut buf = av_file_map_shared(&mut f, 8).expect("map shared");
    assert_eq!(buf.len(), 8);
    assert_eq!(&buf[..4], b"abcd");
    assert_eq!(&buf[4..], &[0, 0, 0, 0]);
    buf.copy_from_slice(b"WXYZ1234");
    av_file_unmap_shared(&mut f, &buf, 8).expect("unmap shared");

    // The C harness reads the file back as size=8 content=WXYZ1234.
    drop(f);
    assert_eq!(fs::read(&path).unwrap(), b"WXYZ1234");

    // Zero size is EINVAL before mapping (C checks it first).
    let mut f = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    assert_eq!(av_file_map_shared(&mut f, 0).unwrap_err(), averror(EINVAL));

    let _ = fs::remove_dir_all(&dir);
}

// =========================================================================
// libavutil/file_open.c
// =========================================================================

#[test]
fn file_open_semantics() {
    let dir = scratch_dir("file_open");
    let path = dir.join("open_test.tmp");
    let path_s = path.to_str().unwrap().to_string();

    // create + truncate, write through the handle.
    let mut f = avpriv_open(&path_s, O_RDWR | O_CREAT | O_TRUNC, 0o666).expect("create");
    f.write_all(b"hello file_open\n").unwrap();
    drop(f);
    assert!(path.exists());

    // reopen read-only.
    let mut f = avpriv_open(&path_s, O_RDONLY, 0).expect("reopen");
    let mut buf = [0u8; 64];
    let n = f.read(&mut buf).unwrap();
    assert_eq!(&buf[..n], b"hello file_open\n");
    drop(f);

    // append, then truncate (the C harness prints truncated size 0).
    let mut f = avpriv_open(&path_s, O_WRONLY | O_APPEND, 0).expect("append");
    f.write_all(b"appended\n").unwrap();
    drop(f);
    assert_eq!(fs::metadata(&path).unwrap().len(), 25);
    let f = avpriv_open(&path_s, O_WRONLY | O_TRUNC, 0).expect("trunc");
    drop(f);
    assert_eq!(fs::metadata(&path).unwrap().len(), 0);

    // missing file without O_CREAT.
    assert_eq!(
        avpriv_open("no_such_file_xyz", O_RDONLY, 0).unwrap_err(),
        averror(ENOENT)
    );

    // O_EXCL on an existing file.
    assert_eq!(
        avpriv_open(&path_s, O_WRONLY | O_CREAT | O_EXCL, 0o666).unwrap_err(),
        averror(EEXIST)
    );

    // O_RDONLY|O_CREAT is valid in C: create first, then reopen read-only.
    let created = dir.join("created_readonly.tmp");
    let created_s = created.to_str().unwrap().to_string();
    let f = avpriv_open(&created_s, O_RDONLY | O_CREAT, 0o666).expect("create read-only");
    assert!(created.exists());
    drop(f);

    // O_RDONLY|O_CREAT|O_EXCL on a fresh file also works.
    let created2 = dir.join("created_excl.tmp");
    let created2_s = created2.to_str().unwrap().to_string();
    drop(avpriv_open(&created2_s, O_RDONLY | O_CREAT | O_EXCL, 0o666).expect("excl"));
    assert_eq!(
        avpriv_open(&created2_s, O_RDONLY | O_CREAT | O_EXCL, 0o666).unwrap_err(),
        averror(EEXIST)
    );

    // O_ACCMODE == 3 is rejected like open() does.
    assert_eq!(avpriv_open(&path_s, 3, 0).unwrap_err(), averror(EINVAL));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fopen_utf8_mode_parsing() {
    let dir = scratch_dir("fopen");
    let path = dir.join("fopen.tmp");
    let path_s = path.to_str().unwrap().to_string();

    let mut f = avpriv_fopen_utf8(&path_s, "w+").expect("w+");
    f.write_all(b"fopen\n").unwrap();
    drop(f);
    assert!(avpriv_fopen_utf8(&path_s, "rb").is_ok());
    assert!(avpriv_fopen_utf8(&path_s, "r+b").is_ok());
    assert!(avpriv_fopen_utf8(&path_s, "a+").is_ok());
    assert!(avpriv_fopen_utf8(&path_s, "wb").is_ok());

    // The C switch accepts only r/w/a then '+'/'b'.
    for bad in ["x", "", "rz", "rw", "+"] {
        assert_eq!(
            avpriv_fopen_utf8(&path_s, bad).unwrap_err(),
            averror(EINVAL),
            "mode {bad:?}"
        );
    }
    // "r++" is accepted by the C loop (both '+' chars set O_RDWR).
    assert!(avpriv_fopen_utf8(&path_s, "r++").is_ok());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tempfile_properties() {
    let (file, name) = avpriv_tempfile("w190", 0).expect("tempfile");
    assert!(name.exists());
    assert!(name
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .starts_with("w190"));
    let (file2, name2) = avpriv_tempfile("w190", 0).expect("tempfile 2");
    assert_ne!(name, name2);
    assert!(file2.metadata().unwrap().is_file());
    drop(file);
    drop(file2);
    fs::remove_file(&name).unwrap();
    fs::remove_file(&name2).unwrap();
}

// =========================================================================
// libavutil/fixed_dsp.c
// =========================================================================

struct Lcg(u32);

impl Lcg {
    fn rnd(&mut self) -> i32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as i32
    }
}

fn print_i(out: &mut String, name: &str, v: &[i32], n: usize) {
    out.push_str(name);
    out.push(':');
    for &x in &v[..n] {
        out.push_str(&format!(" {x}"));
    }
    out.push('\n');
}

fn print_s16(out: &mut String, name: &str, v: &[i16], n: usize) {
    out.push_str(name);
    out.push(':');
    for &x in &v[..n] {
        out.push_str(&format!(" {x}"));
    }
    out.push('\n');
}

/// Rust replay of the C harness in the scratch dir; its output is asserted
/// against the captured release/9.1 libavutil output.
fn fixed_dsp_harness() -> String {
    let mut lcg = Lcg(0x1234_5678);
    let l = 32usize;
    let mut a = [0i32; 64];
    let mut b = [0i32; 64];
    let mut w = [0i32; 64];
    let mut c = [0i32; 64];
    let mut s0 = [0i32; 64];
    let mut s1 = [0i32; 64];
    let mut w32 = [0i32; 64];

    for i in 0..2 * l {
        a[i] = lcg.rnd() - 0x40_0000;
        b[i] = lcg.rnd() - 0x40_0000;
        w[i] = lcg.rnd() - 0x40_0000;
        c[i] = lcg.rnd() - 0x40_0000;
        s0[i] = lcg.rnd() - 0x40_0000;
        s1[i] = lcg.rnd() - 0x40_0000;
        w32[i] = lcg.rnd();
    }

    let ctx = avpriv_alloc_fixed_dsp(1);
    let mut out = String::new();
    out.push_str(&format!(
        "sizeof(AVFixedDSPContext)={}\n",
        std::mem::size_of::<AVFixedDSPContext>()
    ));

    let mut len = 4usize;
    while len <= l {
        out.push_str(&format!("len={len}\n"));

        let mut dst = [0i32; 64];
        (ctx.vector_fmul)(&mut dst, &a, &b, len);
        print_i(&mut out, "fmul", &dst, len);

        let mut dst = [0i32; 64];
        (ctx.vector_fmul_add)(&mut dst, &a, &b, &c, len);
        print_i(&mut out, "fmul_add", &dst, len);

        let mut dst = [0i32; 64];
        (ctx.vector_fmul_reverse)(&mut dst, &a, &b, len);
        print_i(&mut out, "fmul_reverse", &dst, len);

        out.push_str(&format!(
            "scalarproduct: {}\n",
            (ctx.scalarproduct_fixed)(&a, &b, len)
        ));

        let mut v1 = [0i32; 32];
        let mut v2 = [0i32; 32];
        v1[..len].copy_from_slice(&a[..len]);
        v2[..len].copy_from_slice(&b[..len]);
        (ctx.butterflies_fixed)(&mut v1, &mut v2, len);
        print_i(&mut out, "butterflies_v1", &v1, len);
        print_i(&mut out, "butterflies_v2", &v2, len);

        let mut dst32 = [0i32; 64];
        (ctx.vector_fmul_window)(&mut dst32, &s0, &s1, &w32, len);
        print_i(&mut out, "fmul_window", &dst32, 2 * len);

        let mut dst16 = [0i16; 64];
        (ctx.vector_fmul_window_scaled)(&mut dst16, &s0, &s1, &w32, len, 10);
        print_s16(&mut out, "fmul_window_scaled10", &dst16, 2 * len);
        (ctx.vector_fmul_window_scaled)(&mut dst16, &s0, &s1, &w32, len, 0);
        print_s16(&mut out, "fmul_window_scaled0", &dst16, 2 * len);

        len <<= 1;
    }

    let mut bits = 0;
    while bits <= 30 {
        out.push_str(&format!("fixed_sqrt bits={bits}:"));
        let mut x: u32 = 1;
        while x < (1 << 20) {
            out.push_str(&format!(" {}", fixed_sqrt(x as i32, bits)));
            x = x * 3 + 7;
        }
        out.push('\n');
        bits += 5;
    }

    out
}

#[test]
fn fixed_dsp_matches_c_harness() {
    let expected = include_str!("fixtures/fixed_dsp_oracle.txt");
    assert_eq!(fixed_dsp_harness(), expected);
}

#[test]
fn fixed_dsp_bits_exact_and_edge_values() {
    // Exact floor square root property of the internal helper, checked
    // through fixed_sqrt's bits == 15 path (shift1 = 15, shift2 = 0):
    // retval = ff_sqrt(x << 15) >> 0.
    for x in [1u32, 2, 3, 127, 128, 129, 1000, 65535] {
        let r = fixed_sqrt(x as i32, 15) as u32;
        let shifted = u64::from(x) << 15;
        assert!(u64::from(r) * u64::from(r) <= shifted, "x={x}");
        assert!(u64::from(r + 1) * u64::from(r + 1) > shifted, "x={x}");
    }

    // Kernel arithmetic wraps like the C unsigned/int math.
    let mut v1 = [i32::MAX, i32::MIN];
    let mut v2 = [1, -1];
    butterflies_fixed(&mut v1, &mut v2, 2);
    assert_eq!(v1, [i32::MIN, i32::MAX]);
    assert_eq!(v2, [i32::MAX - 1, i32::MIN + 1]);

    // scalarproduct rounds with the 0x40000000 bias.
    assert_eq!(scalarproduct_fixed(&[1], &[1], 1), 0);
    // p = 0x40000000 + 1*(1<<30) = 1<<31, >> 31 = 1.
    assert_eq!(scalarproduct_fixed(&[1], &[1 << 30], 1), 1);
}
