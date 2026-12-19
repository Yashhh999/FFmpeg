//! Oracle batch 10 for the `libavutil/audio_fifo.c`, `avsscanf.c`,
//! `container_fifo.c` and `csp.c` ports (release/9.1).
//!
//! Oracle sources (all generated on this machine from the release/9.1 tree):
//! * `audio_fifo_oracle.txt` — output of the upstream
//!   `libavutil/tests/audio_fifo.c` binary, built with the MSYS2 gcc against the
//!   release/9.1 tree. The Rust test below is a literal port of that test and
//!   must print the same bytes.
//! * `csp_dump_oracle.txt` — a C dump program linked against the release/9.1
//!   `libavutil.a`, printing every `csp.c` table entry and every TRC/EOTF
//!   function evaluated at fixed inputs (doubles as exact `%a` bit patterns).
//! * `avsscanf_dump_oracle.txt` — a C dump program calling `av_sscanf()` with
//!   105 format/input pairs (integers of every length modifier, floats,
//!   hex floats, inf/nan, scansets, `%n`, `%m`, positional and suppressed
//!   arguments, malformed formats) and printing destinations as hex.
//! * `container_fifo_dump_oracle.txt` — a C dump program exercising
//!   `av_container_fifo_alloc()` with a custom container (alloc/reset/free/
//!   transfer counters) plus the `av_container_fifo_alloc_avframe()`
//!   specialization.
//!
//! There is no ffmpeg CLI surface for these helpers, so the compiled C
//! reference is the oracle.

use std::cell::Cell;
use std::rc::Rc;

use rustmpeg_util::audio_fifo::{
    av_audio_fifo_alloc, av_audio_fifo_drain, av_audio_fifo_free, av_audio_fifo_peek,
    av_audio_fifo_peek_at, av_audio_fifo_read, av_audio_fifo_size, av_audio_fifo_write,
    AVAudioFifo,
};
use rustmpeg_util::avsscanf::{av_sscanf, SscanfDst};
use rustmpeg_util::container_fifo::{
    av_container_fifo_alloc_avframe, av_container_fifo_free, AVContainerFifo,
    AV_CONTAINER_FIFO_FLAG_REF, AV_CONTAINER_FIFO_FLAG_USER,
};
use rustmpeg_util::csp::*;
use rustmpeg_util::frame::{av_frame_alloc, av_frame_get_buffer};
use rustmpeg_util::pixfmt::AV_PIX_FMT_GRAY8;
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::{
    av_get_bytes_per_sample, av_sample_fmt_is_planar, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP,
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_U8P,
};

fn assert_same_text(name: &str, expected: &str, actual: &str) {
    let e: Vec<&str> = expected.lines().collect();
    let a: Vec<&str> = actual.lines().collect();
    for i in 0..e.len().min(a.len()) {
        assert_eq!(e[i], a[i], "{name}: first difference at line {}", i + 1);
    }
    assert_eq!(e.len(), a.len(), "{name}: line count");
}

// =========================================================================
// libavutil/csp.c
// =========================================================================

const CSP_ORACLE: &str = include_str!("fixtures/csp_dump_oracle.txt");

const XS: [f64; 17] = [
    -1.0, -0.5, -0.0045, -0.0001, 0.0, 0.001, 0.0031308, 0.01, 0.018, 0.01805, 0.1, 0.18, 0.5, 0.9,
    1.0, 2.0, 12.0,
];

fn qstr(q: AVRational) -> String {
    format!("{}/{}", q.num, q.den)
}

fn dump_pri(o: &mut String, prm: i32) {
    o.push_str(&format!("pri {prm}:"));
    let Some(d) = av_csp_primaries_desc_from_id(prm) else {
        o.push_str(" null\n");
        return;
    };
    o.push_str(&format!(
        " wp={},{} r={},{} g={},{} b={},{}\n",
        qstr(d.wp.x),
        qstr(d.wp.y),
        qstr(d.prim.r.x),
        qstr(d.prim.r.y),
        qstr(d.prim.g.x),
        qstr(d.prim.g.y),
        qstr(d.prim.b.x),
        qstr(d.prim.b.y),
    ));
    let back = av_csp_primaries_id_from_desc(d);
    o.push_str(&format!("  back={back}\n"));
}

fn csp_dump() -> String {
    let mut o = String::new();
    o.push_str("== luma ==\n");
    for i in 0..AVCOL_SPC_NB {
        o.push_str(&format!("spc {i}:"));
        match av_csp_luma_coeffs_from_avcsp(i) {
            Some(c) => o.push_str(&format!(
                " cr={} cg={} cb={}",
                qstr(c.cr),
                qstr(c.cg),
                qstr(c.cb)
            )),
            None => o.push_str(" null"),
        }
        o.push('\n');
    }
    o.push_str(&format!(
        "spc NB: {}\n",
        if av_csp_luma_coeffs_from_avcsp(AVCOL_SPC_NB).is_some() {
            "nonnull"
        } else {
            "null"
        }
    ));

    o.push_str("== primaries ==\n");
    for i in 0..AVCOL_PRI_NB {
        dump_pri(&mut o, i);
    }
    for i in AVCOL_PRI_EXT_BASE..AVCOL_PRI_EXT_NB {
        dump_pri(&mut o, i);
    }
    o.push_str(&format!(
        "pri NB: {}\n",
        if av_csp_primaries_desc_from_id(AVCOL_PRI_NB).is_some() {
            "nonnull"
        } else {
            "null"
        }
    ));

    o.push_str("== gamma ==\n");
    for i in 0..AVCOL_TRC_NB {
        o.push_str(&format!(
            "trc {i}: trc={:016x} eotf={:016x}\n",
            av_csp_approximate_trc_gamma(i).to_bits(),
            av_csp_approximate_eotf_gamma(i).to_bits()
        ));
    }
    for i in AVCOL_TRC_EXT_BASE..AVCOL_TRC_EXT_NB {
        o.push_str(&format!(
            "trc {i}: trc={:016x} eotf={:016x}\n",
            av_csp_approximate_trc_gamma(i).to_bits(),
            av_csp_approximate_eotf_gamma(i).to_bits()
        ));
    }
    o.push_str(&format!(
        "trc NB: trc={:016x} eotf={:016x}\n",
        av_csp_approximate_trc_gamma(AVCOL_TRC_NB).to_bits(),
        av_csp_approximate_eotf_gamma(AVCOL_TRC_NB).to_bits()
    ));

    o.push_str("== trc funcs ==\n");
    let dump_trc = |o: &mut String, i: i32, f: Option<CspTrcFn>, g: Option<CspTrcFn>| {
        o.push_str(&format!(
            "trc {i}: f={} g={}\n",
            f.is_some() as i32,
            g.is_some() as i32
        ));
        for x in XS {
            o.push_str(&format!(
                "  x={:016x} f={:016x} g={:016x}\n",
                x.to_bits(),
                f.map_or(0, |f| f(x).to_bits()),
                g.map_or(0, |g| g(x).to_bits())
            ));
        }
    };
    for i in 0..AVCOL_TRC_NB {
        dump_trc(
            &mut o,
            i,
            av_csp_trc_func_from_id(i),
            av_csp_trc_func_inv_from_id(i),
        );
    }
    for i in AVCOL_TRC_EXT_BASE..AVCOL_TRC_EXT_NB {
        dump_trc(
            &mut o,
            i,
            av_csp_trc_func_from_id(i),
            av_csp_trc_func_inv_from_id(i),
        );
    }
    o.push_str(&format!(
        "trc NB: f={} g={}\n",
        av_csp_trc_func_from_id(AVCOL_TRC_NB).is_some() as i32,
        av_csp_trc_func_inv_from_id(AVCOL_TRC_NB).is_some() as i32
    ));

    o.push_str("== eotf ==\n");
    const LWS: [f64; 2] = [100.0, 1000.0];
    const LBS: [f64; 2] = [0.1, 0.01];
    const ES: [f64; 5] = [0.0, 0.1, 0.5, 1.0, 2.0];
    for i in 0..AVCOL_TRC_NB {
        let f = av_csp_itu_eotf(i);
        let g = av_csp_itu_eotf_inv(i);
        o.push_str(&format!(
            "trc {i}: f={} g={}\n",
            f.is_some() as i32,
            g.is_some() as i32
        ));
        for lw in LWS {
            for lb in LBS {
                for e in ES {
                    o.push_str(&format!(
                        "  lw={:016x} lb={:016x} e={:016x}",
                        lw.to_bits(),
                        lb.to_bits(),
                        e.to_bits()
                    ));
                    if let Some(f) = f {
                        let mut w = [e, e * 0.5, e * 0.25];
                        f(lw, lb, &mut w);
                        o.push_str(&format!(
                            " f={:016x},{:016x},{:016x}",
                            w[0].to_bits(),
                            w[1].to_bits(),
                            w[2].to_bits()
                        ));
                    }
                    if let Some(g) = g {
                        let mut w = [e, e * 0.5, e * 0.25];
                        g(lw, lb, &mut w);
                        o.push_str(&format!(
                            " g={:016x},{:016x},{:016x}",
                            w[0].to_bits(),
                            w[1].to_bits(),
                            w[2].to_bits()
                        ));
                    }
                    o.push('\n');
                }
            }
        }
    }
    o.push_str(&format!(
        "trc NB: f={} g={}\n",
        av_csp_itu_eotf(AVCOL_TRC_NB).is_some() as i32,
        av_csp_itu_eotf_inv(AVCOL_TRC_NB).is_some() as i32
    ));

    o.push_str("== id_from_desc extras ==\n");
    let garbage = AVColorPrimariesDesc {
        wp: AVCIExy {
            x: AVRational::new(0, 1),
            y: AVRational::new(0, 1),
        },
        prim: AVPrimaryCoefficients {
            r: AVCIExy {
                x: AVRational::new(0, 1),
                y: AVRational::new(0, 1),
            },
            g: AVCIExy {
                x: AVRational::new(0, 1),
                y: AVRational::new(0, 1),
            },
            b: AVCIExy {
                x: AVRational::new(0, 1),
                y: AVRational::new(0, 1),
            },
        },
    };
    o.push_str(&format!(
        "garbage -> {}\n",
        av_csp_primaries_id_from_desc(&garbage)
    ));
    let mut near = *av_csp_primaries_desc_from_id(AVCOL_PRI_BT709).unwrap();
    near.prim.r.x.num += 1;
    o.push_str(&format!(
        "near bt709 +1/100000 r.x -> {}\n",
        av_csp_primaries_id_from_desc(&near)
    ));
    near = *av_csp_primaries_desc_from_id(AVCOL_PRI_BT709).unwrap();
    near.prim.r.x.den = 500; /* delta 0.0016 > 0.001 */
    o.push_str(&format!(
        "near bt709 r.x den 500 -> {}\n",
        av_csp_primaries_id_from_desc(&near)
    ));

    o
}

#[test]
fn csp_matches_release_9_1() {
    assert_same_text("csp", CSP_ORACLE, &csp_dump());
}

// =========================================================================
// libavutil/audio_fifo.c (upstream libavutil/tests/audio_fifo.c)
// =========================================================================

const AUDIO_FIFO_ORACLE: &str = include_str!("fixtures/audio_fifo_oracle.txt");

struct AudioTest {
    format: i32,
    nb_ch: i32,
    data_planes: Vec<Vec<u8>>,
    nb_samples_pch: i32,
}

fn u8_bytes(n: usize) -> Vec<u8> {
    (0..n as u8).collect()
}

fn s16_bytes(n: usize) -> Vec<u8> {
    (0..n as i16).flat_map(|v| v.to_le_bytes()).collect()
}

fn flt_bytes(n: usize) -> Vec<u8> {
    (0..n).flat_map(|v| (v as f32).to_le_bytes()).collect()
}

fn audio_test_structs() -> Vec<AudioTest> {
    let u8d = u8_bytes(12);
    let s16d = s16_bytes(12);
    let fltd = flt_bytes(12);

    let mut u8p0 = u8d.clone();
    u8p0.resize(12, 0);
    let mut u8p1 = u8d[6..].to_vec();
    u8p1.resize(12, 0);

    let mut s16p0 = s16d.clone();
    s16p0.resize(24, 0);
    let mut s16p1 = s16d[12..].to_vec();
    s16p1.resize(24, 0);

    let fltp0 = fltd.clone();
    let fltp1 = fltd[24..].to_vec();

    vec![
        AudioTest {
            format: AV_SAMPLE_FMT_U8,
            nb_ch: 1,
            data_planes: vec![u8d.clone()],
            nb_samples_pch: 12,
        },
        AudioTest {
            format: AV_SAMPLE_FMT_U8P,
            nb_ch: 2,
            data_planes: vec![u8p0, u8p1],
            nb_samples_pch: 6,
        },
        AudioTest {
            format: AV_SAMPLE_FMT_S16,
            nb_ch: 1,
            data_planes: vec![s16d.clone()],
            nb_samples_pch: 12,
        },
        AudioTest {
            format: AV_SAMPLE_FMT_S16P,
            nb_ch: 2,
            data_planes: vec![s16p0, s16p1],
            nb_samples_pch: 6,
        },
        AudioTest {
            format: AV_SAMPLE_FMT_FLT,
            nb_ch: 1,
            data_planes: vec![fltd.clone()],
            nb_samples_pch: 12,
        },
        AudioTest {
            format: AV_SAMPLE_FMT_FLTP,
            nb_ch: 2,
            data_planes: vec![fltp0, fltp1],
            nb_samples_pch: 6,
        },
    ]
}

fn print_audio_bytes(ts: &AudioTest, planes: &[Vec<u8>], nb_samples: i32, o: &mut String) {
    let byte_offset = av_get_bytes_per_sample(ts.format);
    let buffers = if av_sample_fmt_is_planar(ts.format) {
        ts.nb_ch
    } else {
        1
    };
    let line_size = if buffers > 1 {
        nb_samples * byte_offset
    } else {
        nb_samples * byte_offset * ts.nb_ch
    };
    for plane in planes.iter().take(buffers as usize) {
        let mut b = 0;
        while b < line_size {
            for f in 0..byte_offset {
                // HAVE_BIGENDIAN == 0 on the oracle platform.
                let order = (byte_offset - f - 1) as usize;
                o.push_str(&format!("{:02x}", plane[b as usize + order]));
            }
            if b + byte_offset < line_size {
                o.push(' ');
            }
            b += byte_offset;
        }
        o.push('\n');
    }
}

fn read_samples_from_audio_fifo(
    afifo: &mut AVAudioFifo,
    output: &mut Option<Vec<Vec<u8>>>,
    nb_samples: i32,
) -> i32 {
    let samples = nb_samples.min(av_audio_fifo_size(afifo));
    let tot_elements = if !av_sample_fmt_is_planar(afifo.sample_fmt()) {
        samples
    } else {
        afifo.channels() * samples
    };
    let buflen = (tot_elements as usize) * (afifo.sample_size() as usize);
    let nb_buffers = afifo.nb_buffers() as usize;
    // The C test frees the previous planes here; Rust drops them.
    *output = Some(vec![vec![0u8; buflen]; nb_buffers]);
    let out = output.as_mut().unwrap();
    let mut planes: Vec<&mut [u8]> = out.iter_mut().map(|v| &mut v[..]).collect();
    av_audio_fifo_read(afifo, &mut planes, nb_samples)
}

fn write_samples_to_audio_fifo(
    afifo: &mut AVAudioFifo,
    ts: &AudioTest,
    nb_samples: i32,
    offset: i32,
) -> i32 {
    if nb_samples > ts.nb_samples_pch - offset {
        return 0;
    }
    if offset >= ts.nb_samples_pch {
        return 0;
    }
    let offset_size = (offset as usize) * (afifo.sample_size() as usize);
    let planes: Vec<&[u8]> = ts.data_planes.iter().map(|p| &p[offset_size..]).collect();
    av_audio_fifo_write(afifo, &planes, nb_samples)
}

fn audio_fifo_dump() -> String {
    let mut o = String::new();
    for (t, ts) in audio_test_structs().iter().enumerate() {
        o.push_str(&format!("\nTEST: {}\n\n", t + 1));
        let mut afifo = av_audio_fifo_alloc(ts.format, ts.nb_ch, ts.nb_samples_pch).unwrap();

        let mut ret = write_samples_to_audio_fifo(&mut afifo, ts, ts.nb_samples_pch, 0);
        assert!(ret >= 0);
        o.push_str(&format!("written: {ret}\n"));
        ret = write_samples_to_audio_fifo(&mut afifo, ts, ts.nb_samples_pch, 0);
        assert!(ret >= 0);
        o.push_str(&format!("written: {ret}\n"));
        o.push_str(&format!(
            "remaining samples in audio_fifo: {}\n\n",
            av_audio_fifo_size(&afifo)
        ));

        let mut output_data: Option<Vec<Vec<u8>>> = None;
        ret = read_samples_from_audio_fifo(&mut afifo, &mut output_data, ts.nb_samples_pch);
        assert!(ret >= 0);
        o.push_str(&format!("read: {ret}\n"));
        print_audio_bytes(ts, output_data.as_ref().unwrap(), ret, &mut o);
        o.push_str(&format!(
            "remaining samples in audio_fifo: {}\n\n",
            av_audio_fifo_size(&afifo)
        ));

        let nb = av_audio_fifo_size(&afifo);
        let planes: Vec<&mut [u8]> = output_data
            .as_mut()
            .unwrap()
            .iter_mut()
            .map(|v| &mut v[..])
            .collect();
        let mut planes = planes;
        ret = av_audio_fifo_peek(&afifo, &mut planes, nb);
        assert!(ret >= 0);
        o.push_str("peek:\n");
        print_audio_bytes(ts, output_data.as_ref().unwrap(), ret, &mut o);
        o.push('\n');

        o.push_str("peek_at:\n");
        for i in 0..nb {
            let planes: Vec<&mut [u8]> = output_data
                .as_mut()
                .unwrap()
                .iter_mut()
                .map(|v| &mut v[..])
                .collect();
            let mut planes = planes;
            ret = av_audio_fifo_peek_at(&afifo, &mut planes, 1, i);
            assert!(ret >= 0);
            o.push_str(&format!("{i}:\n"));
            print_audio_bytes(ts, output_data.as_ref().unwrap(), ret, &mut o);
        }
        o.push('\n');

        let n = av_audio_fifo_size(&afifo);
        ret = av_audio_fifo_drain(&mut afifo, n);
        assert_eq!(ret, 0);
        assert_eq!(av_audio_fifo_size(&afifo), 0);
        let mut opt = Some(afifo);
        av_audio_fifo_free(&mut opt);
    }
    o
}

#[test]
fn audio_fifo_matches_upstream_test() {
    assert_same_text("audio_fifo", AUDIO_FIFO_ORACLE, &audio_fifo_dump());
}

// =========================================================================
// libavutil/container_fifo.c
// =========================================================================

const CONTAINER_FIFO_ORACLE: &str = include_str!("fixtures/container_fifo_dump_oracle.txt");

#[derive(Default)]
struct Counters {
    alloc: Cell<i32>,
    reset: Cell<i32>,
    free: Cell<i32>,
    xfer: Cell<i32>,
    refs: Cell<i32>,
}

struct Item {
    value: i32,
    tag: i32,
    counters: Rc<Counters>,
}

impl Drop for Item {
    fn drop(&mut self) {
        self.counters.free.set(self.counters.free.get() + 1);
    }
}

fn container_fifo_dump() -> String {
    let mut o = String::new();
    let counters = Rc::new(Counters::default());

    // ---- custom container ----
    {
        let c = counters.clone();
        let c2 = counters.clone();
        let c3 = counters.clone();
        let mut cf = AVContainerFifo::alloc(
            move || {
                c.alloc.set(c.alloc.get() + 1);
                Some(Item {
                    value: 0,
                    tag: 0xC0DE,
                    counters: c.clone(),
                })
            },
            move |it: &mut Item| {
                it.value = -1;
                c2.reset.set(c2.reset.get() + 1);
            },
            move |dst: &mut Item, src: &mut Item, flags| {
                c3.xfer.set(c3.xfer.get() + 1);
                if flags & AV_CONTAINER_FIFO_FLAG_REF != 0 {
                    c3.refs.set(c3.refs.get() + 1);
                    dst.value = src.value;
                    dst.tag = src.tag;
                    return 0;
                }
                dst.value = src.value;
                dst.tag = src.tag;
                src.value = 0;
                0
            },
            0,
        );

        let dump = |step: &str, cf: &AVContainerFifo<Item>, o: &mut String| {
            o.push_str(&format!(
                "{step} can_read={} alloc={} reset={} free={} xfer={} ref={}\n",
                cf.can_read(),
                counters.alloc.get(),
                counters.reset.get(),
                counters.free.get(),
                counters.xfer.get(),
                counters.refs.get()
            ));
        };

        o.push_str("cf=1\n");
        dump("init", &cf, &mut o);

        let mut src = Item {
            value: 1,
            tag: 0x1111,
            counters: counters.clone(),
        };
        let ret = cf.write(&mut src, 0);
        o.push_str(&format!("w1 ret={ret} src.value={}\n", src.value));
        dump("w1", &cf, &mut o);
        src.value = 2;
        src.tag = 0x2222;
        let ret = cf.write(&mut src, 0);
        o.push_str(&format!("w2 ret={ret} src.value={}\n", src.value));
        src.value = 3;
        src.tag = 0x3333;
        let ret = cf.write(&mut src, 0);
        o.push_str(&format!("w3 ret={ret} src.value={}\n", src.value));
        dump("w3", &cf, &mut o);

        for i in 0..4usize {
            match cf.peek(i) {
                Ok(p) => o.push_str(&format!(
                    "peek {i} ret=0 ptr=1 value={} tag={:x}\n",
                    p.value, p.tag
                )),
                Err(e) => o.push_str(&format!("peek {i} ret={e} ptr=0 value=-99 tag=0\n")),
            }
        }
        dump("peek", &cf, &mut o);

        let mut dst = Item {
            value: 0,
            tag: 0,
            counters: counters.clone(),
        };
        let ret = cf.read(&mut dst, 0);
        o.push_str(&format!(
            "r1 ret={ret} value={} tag={:x}\n",
            dst.value, dst.tag
        ));
        dump("r1", &cf, &mut o);

        src.value = 4;
        src.tag = 0x4444;
        let ret = cf.write(&mut src, AV_CONTAINER_FIFO_FLAG_REF);
        o.push_str(&format!("w4ref ret={ret} src.value={}\n", src.value));
        dump("w4ref", &cf, &mut o);

        let mut dst = Item {
            value: 0,
            tag: 0,
            counters: counters.clone(),
        };
        let ret = cf.read(&mut dst, AV_CONTAINER_FIFO_FLAG_REF);
        o.push_str(&format!(
            "r4ref ret={ret} value={} tag={:x}\n",
            dst.value, dst.tag
        ));
        dump("r4ref", &cf, &mut o);

        cf.drain(1);
        dump("drain1", &cf, &mut o);

        src.value = 5;
        src.tag = 0x5555;
        let ret = cf.write(&mut src, AV_CONTAINER_FIFO_FLAG_USER | 0x40);
        o.push_str(&format!("w5 ret={ret}\n"));
        let mut dst = Item {
            value: 0,
            tag: 0,
            counters: counters.clone(),
        };
        let ret = cf.read(&mut dst, 0);
        o.push_str(&format!(
            "r5 ret={ret} value={} tag={:x}\n",
            dst.value, dst.tag
        ));

        src.value = 6;
        src.tag = 0x6666;
        cf.write(&mut src, 0);
        dump("before_free", &cf, &mut o);
        drop(cf);
        o.push_str(&format!(
            "after_free cf=0 alloc={} reset={} free={} xfer={} ref={}\n",
            counters.alloc.get(),
            counters.reset.get(),
            counters.free.get(),
            counters.xfer.get(),
            counters.refs.get()
        ));
    }

    // ---- empty read ----
    {
        let c = counters.clone();
        let c2 = counters.clone();
        let c3 = counters.clone();
        let mut cf = AVContainerFifo::alloc(
            move || {
                c.alloc.set(c.alloc.get() + 1);
                Some(Item {
                    value: 0,
                    tag: 0,
                    counters: c.clone(),
                })
            },
            move |it: &mut Item| {
                it.value = -1;
                c2.reset.set(c2.reset.get() + 1);
            },
            move |dst: &mut Item, src: &mut Item, _flags| {
                c3.xfer.set(c3.xfer.get() + 1);
                dst.value = src.value;
                0
            },
            0,
        );
        let mut dst = Item {
            value: 0,
            tag: 0,
            counters: counters.clone(),
        };
        let ret = cf.read(&mut dst, 0);
        o.push_str(&format!(
            "empty read ret={ret} eq_eagain={}\n",
            (ret == -11) as i32
        ));
        drop(cf);
    }

    // ---- AVFrame specialization ----
    {
        let mut fifo = Some(av_container_fifo_alloc_avframe(0));
        o.push_str(&format!("frame fifo={}\n", fifo.is_some() as i32));
        let cf = fifo.as_mut().unwrap();
        let mut srcf = av_frame_alloc();
        srcf.format = AV_PIX_FMT_GRAY8;
        srcf.width = 320;
        srcf.height = 240;
        srcf.pts = 7;
        assert_eq!(av_frame_get_buffer(&mut srcf, 0), 0);
        cf.write(&mut srcf, 0);
        o.push_str(&format!(
            "after move write: can_read={} src.width={}\n",
            cf.can_read(),
            srcf.width
        ));
        {
            let p = cf.peek(0).unwrap();
            o.push_str(&format!(
                "peek frame width={} height={} pts={}\n",
                p.width, p.height, p.pts
            ));
        }
        let mut dstf = av_frame_alloc();
        cf.read(&mut dstf, 0);
        o.push_str(&format!(
            "read frame width={} height={} pts={} can_read={}\n",
            dstf.width,
            dstf.height,
            dstf.pts,
            cf.can_read()
        ));

        srcf.format = AV_PIX_FMT_GRAY8;
        srcf.width = 100;
        srcf.height = 50;
        srcf.pts = 9;
        assert_eq!(av_frame_get_buffer(&mut srcf, 0), 0);
        let wret = cf.write(&mut srcf, AV_CONTAINER_FIFO_FLAG_REF);
        o.push_str(&format!(
            "after ref write: ret={} src.width={} can_read={}\n",
            wret,
            srcf.width,
            cf.can_read()
        ));
        let mut dstf2 = av_frame_alloc();
        cf.read(&mut dstf2, AV_CONTAINER_FIFO_FLAG_REF);
        o.push_str(&format!(
            "ref read width={} height={} pts={} can_read={}\n",
            dstf2.width,
            dstf2.height,
            dstf2.pts,
            cf.can_read()
        ));
        av_container_fifo_free(&mut fifo);
        o.push_str(&format!("frame fifo freed={}\n", fifo.is_none() as i32));
    }

    o
}

#[test]
fn container_fifo_matches_c_dump() {
    assert_same_text(
        "container_fifo",
        CONTAINER_FIFO_ORACLE,
        &container_fifo_dump(),
    );
}

// =========================================================================
// libavutil/avsscanf.c
// =========================================================================

const AVSSCANF_ORACLE: &str = include_str!("fixtures/avsscanf_dump_oracle.txt");

fn esc(s: &str) -> String {
    let mut o = String::from("\"");
    for &b in s.as_bytes() {
        if b == b'\\' {
            o.push_str("\\\\");
        } else if (0x20..0x7f).contains(&b) {
            o.push(b as char);
        } else {
            o.push_str(&format!("\\x{b:02x}"));
        }
    }
    o.push('"');
    o
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|v| format!("{v:02x}")).collect()
}

struct Dump {
    o: String,
    n: i32,
}

impl Dump {
    fn begin(&mut self, fmt: &str, input: &str) {
        self.n += 1;
        self.o
            .push_str(&format!("{} fmt={} in={}", self.n, esc(fmt), esc(input)));
    }
    fn end(&mut self, r: i32) {
        self.o.push_str(&format!(" ret={r}\n"));
    }
}

macro_rules! ci {
    ($d:expr, $fmt:expr, $in:expr, $ty:ty, $variant:ident, $init:expr) => {{
        let mut v: $ty = $init;
        let r = av_sscanf($in, $fmt, &mut [SscanfDst::$variant(&mut v)]);
        $d.begin($fmt, $in);
        $d.o.push_str(&format!(" i={}", v as i64));
        $d.end(r);
    }};
}

macro_rules! cu {
    ($d:expr, $fmt:expr, $in:expr, $ty:ty, $variant:ident, $init:expr) => {{
        let mut v: $ty = $init;
        let r = av_sscanf($in, $fmt, &mut [SscanfDst::$variant(&mut v)]);
        $d.begin($fmt, $in);
        $d.o.push_str(&format!(" u={}", v as u64));
        $d.end(r);
    }};
}

macro_rules! cf {
    ($d:expr, $fmt:expr, $in:expr, $ty:ty, $variant:ident, $init:expr) => {{
        let mut v: $ty = $init;
        let r = av_sscanf($in, $fmt, &mut [SscanfDst::$variant(&mut v)]);
        $d.begin($fmt, $in);
        let bits = if std::mem::size_of::<$ty>() == 4 {
            format!("{:08x}", (v as f32).to_bits())
        } else {
            format!("{:016x}", (v as f64).to_bits())
        };
        $d.o.push_str(&format!(" f={bits}"));
        $d.end(r);
    }};
}

fn cs(d: &mut Dump, fmt: &str, input: &str) {
    let mut v = vec![b'Z'; 32];
    let r = av_sscanf(input, fmt, &mut [SscanfDst::Bytes(&mut v)]);
    d.begin(fmt, input);
    d.o.push_str(&format!(" s={}", hex(&v[..16])));
    d.end(r);
}

fn avsscanf_dump() -> String {
    let mut d = Dump {
        o: String::new(),
        n: 0,
    };

    // ---- integers ----
    ci!(d, "%d", "42", i32, I32, 0x12345678);
    ci!(d, "%d", "  -42abc", i32, I32, 0x12345678);
    ci!(d, "%d", "abc", i32, I32, 0x12345678);
    ci!(d, "%d", "", i32, I32, 0x12345678);
    ci!(d, "%d", "   ", i32, I32, 0x12345678);
    ci!(d, "%d", "+5", i32, I32, 0);
    ci!(d, "%d", "2147483648", i32, I32, 0);
    ci!(d, "%d", "-2147483649", i32, I32, 0);
    ci!(d, "%i", "0x1f", i32, I32, 0);
    ci!(d, "%i", "0755", i32, I32, 0);
    ci!(d, "%i", "42", i32, I32, 0);
    ci!(d, "%i", "0x", i32, I32, 0);
    ci!(d, "%i", "0xg", i32, I32, 0);
    ci!(d, "%i", "0", i32, I32, 0);
    ci!(d, "%x", "0xdeadBEEF", i32, I32, 0);
    cu!(d, "%x", "dead", u32, U32, 0);
    cu!(d, "%X", "AB", u32, U32, 0);
    cu!(d, "%o", "777", u32, U32, 0);
    cu!(d, "%u", "-1", u32, U32, 0);
    cu!(d, "%u", "4294967296", u32, U32, 0);
    cu!(d, "%llu", "-1", u64, U64, 0);
    ci!(d, "%hhd", "300", i8, I8, 0);
    ci!(d, "%hd", "70000", i16, I16, 0);
    ci!(d, "%lld", "9223372036854775807", i64, I64, 0);
    ci!(d, "%lld", "9223372036854775808", i64, I64, 0);
    ci!(d, "%lld", "-9223372036854775808", i64, I64, 0);
    ci!(d, "%lld", "-9223372036854775809", i64, I64, 0);
    ci!(d, "%d", "99999999999999999999999", i32, I32, 0);
    cu!(d, "%x", "ffffffffffffffff", u32, U32, 0);
    cu!(d, "%x", "10000000000000000", u32, U32, 0);
    ci!(d, "%3d", "1234", i32, I32, 0);
    {
        let (mut v, mut n) = (0i32, -1i32);
        let r = av_sscanf(
            "123",
            "%2d%n",
            &mut [SscanfDst::I32(&mut v), SscanfDst::I32(&mut n)],
        );
        d.begin("%2d%n", "123");
        d.o.push_str(&format!(" i={v} n={n}"));
        d.end(r);
    }
    {
        let (mut a, mut b) = (11i32, 22i32);
        let r = av_sscanf(
            "7 9",
            "%2$d %1$d",
            &mut [SscanfDst::I32(&mut a), SscanfDst::I32(&mut b)],
        );
        d.begin("%2$d %1$d", "7 9");
        d.o.push_str(&format!(" a={a} b={b}"));
        d.end(r);
    }
    {
        let (mut a, mut b) = (11i32, 22i32);
        let r = av_sscanf(
            "1 2",
            "%*d %d",
            &mut [SscanfDst::I32(&mut a), SscanfDst::I32(&mut b)],
        );
        d.begin("%*d %d", "1 2");
        d.o.push_str(&format!(" a={a} b={b}"));
        d.end(r);
    }
    {
        let (mut a, mut n) = (11i32, -1i32);
        let r = av_sscanf(
            "1234x",
            "%d%n",
            &mut [SscanfDst::I32(&mut a), SscanfDst::I32(&mut n)],
        );
        d.begin("%d%n", "1234x");
        d.o.push_str(&format!(" a={a} n={n}"));
        d.end(r);
    }
    {
        let mut n = -1i32;
        let r = av_sscanf("abc", "%n", &mut [SscanfDst::I32(&mut n)]);
        d.begin("%n", "abc");
        d.o.push_str(&format!(" n={n}"));
        d.end(r);
    }
    {
        let (mut a, mut b) = (0i64, 0i64);
        let (mut n1, mut n2) = (-1i32, -1i32);
        let r = av_sscanf(
            "12.345",
            "%lld%n.%lld%n",
            &mut [
                SscanfDst::I64(&mut a),
                SscanfDst::I32(&mut n1),
                SscanfDst::I64(&mut b),
                SscanfDst::I32(&mut n2),
            ],
        );
        d.begin("%lld%n.%lld%n", "12.345");
        d.o.push_str(&format!(" a={a} n1={n1} b={b} n2={n2}"));
        d.end(r);
    }
    {
        let (mut a, mut b, mut c, mut e) = (-1i32, -1i32, -1i32, -1i32);
        let r = av_sscanf(
            "01:02:03;12",
            "%d:%d:%d%*[:;]%d",
            &mut [
                SscanfDst::I32(&mut a),
                SscanfDst::I32(&mut b),
                SscanfDst::I32(&mut c),
                SscanfDst::I32(&mut e),
            ],
        );
        d.begin("%d:%d:%d%*[:;]%d", "01:02:03;12");
        d.o.push_str(&format!(" a={a} b={b} c={c} d={e}"));
        d.end(r);
    }
    {
        let (mut a, mut b) = (5i32, 6i32);
        let r = av_sscanf(
            "1,x",
            "%d,%d",
            &mut [SscanfDst::I32(&mut a), SscanfDst::I32(&mut b)],
        );
        d.begin("%d,%d", "1,x");
        d.o.push_str(&format!(" a={a} b={b}"));
        d.end(r);
    }
    {
        let mut p = 0usize;
        let r = av_sscanf("0x1234abcd", "%p", &mut [SscanfDst::Ptr(&mut p)]);
        d.begin("%p", "0x1234abcd");
        d.o.push_str(&format!(" p={p:x}"));
        d.end(r);
    }
    ci!(d, "%d%%", "5%", i32, I32, 0);
    ci!(d, "%Ld", "42", i32, I32, 1234);
    ci!(d, "abc%d", "abd12", i32, I32, 7);
    ci!(d, "%d", "  \t\n\x0b\x0c\r7", i32, I32, 0);

    // ---- chars / strings / scansets ----
    cs(&mut d, "%c", "abc");
    cs(&mut d, "%3c", "abcdef");
    cs(&mut d, "%c", "");
    cs(&mut d, "%3c", "ab");
    cs(&mut d, "%s", " hello world");
    cs(&mut d, "%5s", "abcdef");
    cs(&mut d, "%s", "   ");
    cs(&mut d, "%s", "");
    cs(&mut d, "%[a-z]", "abc123");
    cs(&mut d, "%[^0-9]", "abc123");
    cs(&mut d, "%[]]", "]abc");
    cs(&mut d, "%[^]]", "abc]x");
    cs(&mut d, "%[a-c-]", "a-cb-d");
    cs(&mut d, "%2[[-]", "[-12");
    {
        let mut v = -1i32;
        let r = av_sscanf(";42", "%*[;:]%d", &mut [SscanfDst::I32(&mut v)]);
        d.begin("%*[;:]%d", ";42");
        d.o.push_str(&format!(" i={v}"));
        d.end(r);
    }
    {
        let mut buf = vec![b'Z'; 32];
        let mut n = -1i32;
        let r = av_sscanf(
            "ABCDEFGH",
            "%7[A-Z]%n",
            &mut [SscanfDst::Bytes(&mut buf), SscanfDst::I32(&mut n)],
        );
        d.begin("%7[A-Z]%n", "ABCDEFGH");
        d.o.push_str(&format!(" s={} n={n}", hex(&buf[..12])));
        d.end(r);
    }
    {
        let mut buf = vec![b'Z'; 8];
        let r = av_sscanf("hello", "%ms", &mut [SscanfDst::Bytes(&mut buf)]);
        d.begin("%ms", "hello");
        d.o.push_str(&format!(" s={}", hex(&buf)));
        d.end(r);
    }

    // ---- floats ----
    cf!(d, "%f", "3.5", f32, F32, -1.0);
    cf!(d, "%lf", "3.5", f64, F64, -1.0);
    cf!(d, "%lf", "1e10", f64, F64, -1.0);
    cf!(d, "%lf", "-1.5e-3", f64, F64, -1.0);
    cf!(d, "%lf", "inf", f64, F64, -1.0);
    cf!(d, "%lf", "-infinity", f64, F64, -1.0);
    cf!(d, "%lf", "INF", f64, F64, -1.0);
    cf!(d, "%lf", "infinit", f64, F64, -1.0);
    cf!(d, "%lf", "nan", f64, F64, -1.0);
    cf!(d, "%lf", "nan(123)", f64, F64, -1.0);
    cf!(d, "%lf", "nan(x)", f64, F64, -1.0);
    cf!(d, "%lf", "nan()", f64, F64, -1.0);
    cf!(d, "%lf", "0x1.8p1", f64, F64, -1.0);
    cf!(d, "%lf", "0x1p-1074", f64, F64, -1.0);
    cf!(d, "%lf", "0x1p-1080", f64, F64, -1.0);
    cf!(d, "%lf", "0x1p1024", f64, F64, -1.0);
    cf!(d, "%lf", "0x", f64, F64, -1.0);
    cf!(d, "%lf", "1e-320", f64, F64, -1.0);
    cf!(d, "%lf", "1e309", f64, F64, -1.0);
    cf!(d, "%lf", "1.7976931348623157e308", f64, F64, -1.0);
    cf!(d, "%lf", "0.1", f64, F64, -1.0);
    cf!(d, "%lf", "123456789012345678901234567890", f64, F64, -1.0);
    cf!(d, "%lf", ".5", f64, F64, -1.0);
    cf!(d, "%lf", "5.", f64, F64, -1.0);
    cf!(d, "%lf", "1e", f64, F64, -1.0);
    cf!(d, "%lf", ".", f64, F64, -1.0);
    cf!(d, "%lf", "", f64, F64, -1.0);
    cf!(d, "%lf", "1e+", f64, F64, -1.0);
    cf!(d, "%lf", "-0", f64, F64, -1.0);
    cf!(
        d,
        "%lf",
        "0.0000000000000000000000000000000000000000000000000000000000000001",
        f64,
        F64,
        -1.0
    );
    cf!(d, "%lf", "9007199254740993", f64, F64, -1.0);
    cf!(d, "%lf", "9007199254740992.5", f64, F64, -1.0);
    cf!(
        d,
        "%lf",
        "1.00000000000000011102230246251565404236316680908203125",
        f64,
        F64,
        -1.0
    );
    cf!(d, "%la", "0x1.921fb54442d18p+1", f64, F64, -1.0);
    cf!(d, "%la", "0X1P3", f64, F64, -1.0);
    cf!(d, "%Lf", "2.5", f64, F64, -1.0);
    cf!(d, "%lf", "   7.25xyz", f64, F64, -1.0);
    {
        let (mut a, mut b) = (-1f64, -1f64);
        let r = av_sscanf(
            "1.5 2.5",
            "%lf %lf",
            &mut [SscanfDst::F64(&mut a), SscanfDst::F64(&mut b)],
        );
        d.begin("%lf %lf", "1.5 2.5");
        d.o.push_str(&format!(" a={:016x} b={:016x}", a.to_bits(), b.to_bits()));
        d.end(r);
    }
    {
        let (mut a, mut c) = (-1f64, vec![b'Q']);
        let r = av_sscanf(
            "3.25x",
            "%lf%c",
            &mut [SscanfDst::F64(&mut a), SscanfDst::Bytes(&mut c)],
        );
        d.begin("%lf%c", "3.25x");
        d.o.push_str(&format!(" a={:016x} c={:02x}", a.to_bits(), c[0]));
        d.end(r);
    }

    // ---- malformed / edge formats ----
    ci!(d, "%q", "1", i32, I32, 0);
    ci!(d, "%", "1", i32, I32, 0);
    {
        let mut buf = vec![b'Z'; 16];
        let r = av_sscanf("abc", "%[abc", &mut [SscanfDst::Bytes(&mut buf)]);
        d.begin("%[abc", "abc");
        d.o.push_str(&format!(" s={}", hex(&buf[..8])));
        d.end(r);
    }
    ci!(d, " %d", "  x", i32, I32, 0);
    ci!(d, "x%d", "x", i32, I32, 0);
    ci!(d, "x%d", "xy", i32, I32, 0);
    {
        let (mut v, mut n) = (-1i32, -1i32);
        let r = av_sscanf(
            "  7",
            "%d%n",
            &mut [SscanfDst::I32(&mut v), SscanfDst::I32(&mut n)],
        );
        d.begin("%d%n", "  7");
        d.o.push_str(&format!(" i={v} n={n}"));
        d.end(r);
    }

    // ---- deterministic differential fuzz (same LCG as the C dump) ----
    let mut fz = Fuzz::new();
    for t in 0..300usize {
        let s = gen_float(&mut fz, t);
        let mut v = -1.0f64;
        let r = av_sscanf(&s, "%lf", &mut [SscanfDst::F64(&mut v)]);
        d.o.push_str(&format!(
            "rndf {t} in={} r={r} f={:016x}\n",
            esc(&s),
            v.to_bits()
        ));
    }
    for t in 0..120usize {
        let s = gen_int(&mut fz, t);
        if t % 3 == 2 {
            let mut v = 0u64;
            let r = av_sscanf(&s, "%llo", &mut [SscanfDst::U64(&mut v)]);
            d.o.push_str(&format!(
                "rndi {t} fmt=\"%llo\" in={} r={r} u={v}\n",
                esc(&s)
            ));
        } else if t % 3 == 1 {
            let mut v = 0u64;
            let r = av_sscanf(&s, "%llx", &mut [SscanfDst::U64(&mut v)]);
            d.o.push_str(&format!(
                "rndi {t} fmt=\"%llx\" in={} r={r} u={v}\n",
                esc(&s)
            ));
        } else {
            let mut v = 0i64;
            let r = av_sscanf(&s, "%lld", &mut [SscanfDst::I64(&mut v)]);
            d.o.push_str(&format!(
                "rndi {t} fmt=\"%lld\" in={} r={r} i={v}\n",
                esc(&s)
            ));
        }
    }

    d.o
}

/// State of the LCG used by the C oracle dump (`0x0123456789abcdef` seed,
/// `z = z * 6364136223846793005 + 1442695040888963407`, take the high 32 bits).
struct Fuzz {
    z: u64,
}

impl Fuzz {
    fn new() -> Self {
        Self {
            z: 0x0123_4567_89ab_cdef,
        }
    }

    fn next(&mut self) -> u32 {
        self.z = self
            .z
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.z >> 32) as u32
    }
}

fn gen_float(f: &mut Fuzz, t: usize) -> String {
    const HEX_UPPER: &[u8] = b"0123456789abcdefABCDEF";
    const HEX_LOWER: &[u8] = b"0123456789abcdef";
    let mut s = String::new();
    if t & 1 != 0 {
        // hex float
        s.push('0');
        s.push('x');
        let nd = f.next() % 20;
        for _ in 0..nd {
            s.push(HEX_UPPER[(f.next() % 22) as usize] as char);
        }
        if f.next() & 1 != 0 {
            s.push('.');
            let nf = f.next() % 20;
            for _ in 0..nf {
                s.push(HEX_LOWER[(f.next() % 16) as usize] as char);
            }
        }
        if f.next() & 3 != 0 {
            s.push('p');
            if f.next() & 1 != 0 {
                s.push(if f.next() & 1 != 0 { '+' } else { '-' });
            }
            let ne = 1 + f.next() % 3;
            for _ in 0..ne {
                s.push((b'0' + (f.next() % 10) as u8) as char);
            }
        }
    } else {
        if f.next() & 1 != 0 {
            s.push('-');
        }
        let nd = f.next() % 30;
        for _ in 0..nd {
            s.push((b'0' + (f.next() % 10) as u8) as char);
        }
        if f.next() & 1 != 0 {
            s.push('.');
            let nf = f.next() % 30;
            for _ in 0..nf {
                s.push((b'0' + (f.next() % 10) as u8) as char);
            }
        }
        if f.next() & 3 != 0 {
            s.push(if f.next() & 1 != 0 { 'e' } else { 'E' });
            if f.next() & 1 != 0 {
                s.push(if f.next() & 1 != 0 { '+' } else { '-' });
            }
            let ne = 1 + f.next() % 3;
            for _ in 0..ne {
                s.push((b'0' + (f.next() % 10) as u8) as char);
            }
        }
    }
    if f.next() & 7 == 0 {
        s.push(b"xyz"[(f.next() % 3) as usize] as char);
    }
    s
}

fn gen_int(f: &mut Fuzz, t: usize) -> String {
    let mut s = String::new();
    if f.next() & 1 != 0 {
        s.push(' ');
    }
    if f.next() & 1 != 0 {
        s.push(if f.next() & 1 != 0 { '+' } else { '-' });
    }
    let nd = f.next() % 25;
    let dig: &[u8] = if t % 3 == 2 {
        b"01234567"
    } else if t % 3 == 1 {
        b"0123456789abcdefABCDEF"
    } else {
        b"0123456789"
    };
    let dl = dig.len() as u32;
    for _ in 0..nd {
        s.push(dig[(f.next() % dl) as usize] as char);
    }
    s
}

#[test]
fn avsscanf_matches_c_dump() {
    assert_same_text("avsscanf", AVSSCANF_ORACLE, &avsscanf_dump());
}

#[test]
fn av_sscanf_macro() {
    let (mut a, mut b, mut s) = (0i32, 0f64, String::new());
    let n = rustmpeg_util::av_sscanf!("12 3.5 hi", "%d %lf %s", &mut a, &mut b, &mut s);
    assert_eq!((n, a, b, s.as_str()), (3, 12, 3.5, "hi"));
    let n = rustmpeg_util::av_sscanf!("x", "%d", &mut a);
    assert_eq!(n, 0);
}
