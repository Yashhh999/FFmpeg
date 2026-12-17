//! Oracle differential test for [`rustmpeg_util::eval`] (`libavutil/eval.c`).
//!
//! The fixture `tests/fixtures/eval_oracle.txt` was generated with system
//! ffmpeg 9.1 (gyan build) from a 16-sample f64 signal at 8000 Hz:
//!
//! ```text
//! ffmpeg -f lavfi -i "aevalsrc=exprs='sin(2*PI*3*t)+0.25*cos(2*PI*17*t)':s=8000:d=0.002" -f f64le in.f64
//! ffmpeg -f f64le -ar 8000 -ac 1 -i in.f64 -af "aeval=exprs='EXPR'" -f f64le out.bin
//! ```
//!
//! Every expression is run through the `aeval` audio filter, so the output
//! doubles are compared bit-exactly. `aeval` supplies the variables
//! `ch n nb_in_channels nb_out_channels t s` and the user function `val(ch)`
//! exactly like the C filter; the harness recreates that call context.
//!
//! Error cases record the AVERROR code ffmpeg reports (EINVAL for syntax /
//! verify / recursion-guard failures, ENOMEM for the `make_eval_expr` depth
//! limit).
//!
//! NaN results are compared with `is_nan`; every other value is compared by
//! bit pattern.

use std::any::Any;

use rustmpeg_util::eval::{
    AVExpr, ExprFunc1, ExprFunc2, av_expr_count_func, av_expr_count_vars, av_expr_eval,
    av_expr_free, av_expr_parse, av_expr_parse_and_eval, av_strtod,
};

/// `aeval` variable names, in upstream order.
const CONST_NAMES: &[&str] = &["ch", "n", "nb_in_channels", "nb_out_channels", "t", "s"];

const SAMPLE_RATE: f64 = 8000.0;

/// Opaque context for the `val` user function, mirroring `EvalContext`.
struct ValCtx {
    channel_values: Vec<f64>,
    nb_in_channels: usize,
}

/// `val()` from libavfilter/aeval.c.
fn val(ctx: &mut (dyn Any + 'static), ch: f64) -> f64 {
    let ctx = ctx.downcast_mut::<ValCtx>().expect("opaque is ValCtx");
    // FFMIN((unsigned)(int)ch, nb_in_channels - 1)
    let idx = ((ch as i32) as u32).min(ctx.nb_in_channels as u32 - 1) as usize;
    ctx.channel_values[idx]
}

/// `aeval` per-sample variable values.
fn var_values(n: usize) -> [f64; 6] {
    [
        0.0,                    // ch
        n as f64,               // n
        1.0,                    // nb_in_channels
        1.0,                    // nb_out_channels
        n as f64 / SAMPLE_RATE, // t
        SAMPLE_RATE,            // s
    ]
}

fn parse_bits(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

fn load_fixture() -> (Vec<f64>, Vec<(String, Result<Vec<f64>, i32>)>) {
    let text = include_str!("fixtures/eval_oracle.txt");
    let mut input = Vec::new();
    let mut cases = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "input" => input = f[1].split(' ').map(parse_bits).collect(),
            "expr" => {
                let expr = f[1].to_string();
                let res = match f[2] {
                    "ok" => Ok(f[3].split(' ').map(parse_bits).collect()),
                    "err" => Err(f[3].parse::<i32>().unwrap()),
                    other => panic!("bad fixture status {other}"),
                };
                cases.push((expr, res));
            }
            other => panic!("bad fixture line kind {other}"),
        }
    }
    (input, cases)
}

#[test]
fn oracle_matrix() {
    let (input, cases) = load_fixture();
    assert_eq!(input.len(), 16);
    let funcs1: &[ExprFunc1] = &[val];

    let mut ok_cases = 0;
    let mut err_cases = 0;
    for (expr, expected) in &cases {
        let parsed = av_expr_parse(expr, CONST_NAMES, &["val"], funcs1, &[], &[]);
        match expected {
            Err(code) => {
                let got = parsed
                    .err()
                    .unwrap_or_else(|| panic!("expected parse error for {expr}"));
                assert_eq!(got, *code, "error code for expression {expr}");
                err_cases += 1;
            }
            Ok(want) => {
                let mut e = parsed.unwrap_or_else(|c| panic!("parse failed ({c}) for {expr}"));
                for (i, w) in want.iter().enumerate() {
                    let mut ctx = ValCtx {
                        channel_values: vec![input[i]],
                        nb_in_channels: 1,
                    };
                    let vars = var_values(i);
                    let got = av_expr_eval(&mut e, &vars, &mut ctx);
                    if w.is_nan() {
                        assert!(got.is_nan(), "sample {i} of {expr}: got {got}, want NaN");
                    } else {
                        assert_eq!(
                            got.to_bits(),
                            w.to_bits(),
                            "sample {i} of {expr}: got {got:?}, want {w:?}"
                        );
                    }
                }
                ok_cases += 1;
            }
        }
    }
    assert!(ok_cases >= 40, "only {ok_cases} successful cases");
    assert!(err_cases >= 15, "only {err_cases} error cases");
}

#[test]
fn count_vars_and_funcs() {
    let e = AVExpr::parse("a+b*a+max(a,c)", &["a", "b", "c"]).unwrap();

    let mut counter = [0u32; 3];
    assert_eq!(av_expr_count_vars(&e, &mut counter), 0);
    assert_eq!(counter, [3, 1, 1]);

    // `size` is the slice length: entries beyond it are not counted.
    let mut small = [0u32; 1];
    assert_eq!(av_expr_count_vars(&e, &mut small), 0);
    assert_eq!(small, [3]);
    // C returns EINVAL for a NULL/zero-sized counter array.
    assert_eq!(av_expr_count_vars(&e, &mut []), -22);

    fn double(_ctx: &mut (dyn Any + 'static), x: f64) -> f64 {
        x * 2.0
    }
    let e = av_expr_parse(
        "double(double(a))",
        &["a"],
        &["double"],
        &[double as ExprFunc1],
        &[],
        &[],
    )
    .unwrap();
    let mut counter = [0u32; 1];
    assert_eq!(av_expr_count_func(&e, &mut counter, 1), 0);
    // Literal upstream recursion rule: a matching node counts itself and does
    // not descend, so the inner `double` is not counted.
    assert_eq!(counter, [1]);
    let mut counter = [0u32; 1];
    assert_eq!(av_expr_count_func(&e, &mut counter, 0), 0);
    assert_eq!(counter, [1]);
    // arg outside 0..=2 is UB in C; the port returns EINVAL.
    assert_eq!(av_expr_count_func(&e, &mut counter, 3), -22);
}

#[test]
fn parse_error_codes() {
    assert_eq!(AVExpr::parse("1+", &[]).unwrap_err(), -22);
    assert_eq!(AVExpr::parse("(1+2", &[]).unwrap_err(), -22);
    assert_eq!(AVExpr::parse("1)", &[]).unwrap_err(), -22);
    assert_eq!(AVExpr::parse("foo(1)", &[]).unwrap_err(), -22);
    assert_eq!(AVExpr::parse("sin(1,2)", &[]).unwrap_err(), -22);
    assert_eq!(AVExpr::parse("max(1)", &[]).unwrap_err(), -22);
    assert_eq!(AVExpr::parse("max(1,2,3)", &[]).unwrap_err(), -22);
    assert_eq!(AVExpr::parse("1,2", &[]).unwrap_err(), -22);
    assert_eq!(AVExpr::parse("1%2", &[]).unwrap_err(), -22);
    assert_eq!(AVExpr::parse("1&&2", &[]).unwrap_err(), -22);
    assert_eq!(AVExpr::parse("1?2:3", &[]).unwrap_err(), -22);
    assert_eq!(AVExpr::parse("~1", &[]).unwrap_err(), -22);

    // Parser recursion guard (`stack_index`): 100 nested parens fail, 99 pass.
    let ok99 = format!("{}1{}", "(".repeat(99), ")".repeat(99));
    assert!(AVExpr::parse(&ok99, &[]).is_ok());
    let bad100 = format!("{}1{}", "(".repeat(100), ")".repeat(100));
    assert_eq!(AVExpr::parse(&bad100, &[]).unwrap_err(), -22);

    // Binary depth limit lives in make_eval_expr and maps to ENOMEM.
    let add100 = format!("1{}", "+1".repeat(100));
    assert!(AVExpr::parse(&add100, &[]).is_ok());
    let add101 = format!("1{}", "+1".repeat(101));
    assert_eq!(AVExpr::parse(&add101, &[]).unwrap_err(), -12);

    // Upstream ignores the return value of the 2nd/3rd argument parse, so a
    // missing optional 3rd argument of if() is accepted.
    let mut e = AVExpr::parse("if(1,2,)", &[]).unwrap();
    assert_eq!(e.eval(&[]), 2.0);
}

#[test]
fn state_persists_across_evaluations() {
    let mut e = AVExpr::parse("st(0, ld(0)+1);ld(0)", &[]).unwrap();
    assert_eq!(e.eval(&[]), 1.0);
    assert_eq!(e.eval(&[]), 2.0);
    assert_eq!(e.eval(&[]), 3.0);

    // random() is seeded from var[0] (zero-initialised) and keeps its state.
    let mut e = AVExpr::parse("random(0)", &[]).unwrap();
    let a = e.eval(&[]);
    let b = e.eval(&[]);
    assert_ne!(a.to_bits(), b.to_bits());
}

#[test]
fn strtod_postfixes() {
    let mut tail = 0;
    assert_eq!(av_strtod("1k", Some(&mut tail)), 1000.0);
    assert_eq!(tail, 2);
    assert_eq!(av_strtod("1Ki", Some(&mut tail)), 1024.0);
    assert_eq!(tail, 3);
    assert_eq!(av_strtod("1B", Some(&mut tail)), 8.0);
    assert_eq!(av_strtod("1KB", Some(&mut tail)), 8000.0);
    assert_eq!(av_strtod("1KiB", Some(&mut tail)), 8192.0);
    assert_eq!(av_strtod("1Mi", Some(&mut tail)), 1_048_576.0);
    assert_eq!(av_strtod("1E", Some(&mut tail)), 1e18);
    assert_eq!(tail, 2);
    assert_eq!(
        av_strtod("1Ei", Some(&mut tail)),
        1_152_921_504_606_846_976.0
    );
    assert_eq!(av_strtod("1e3", Some(&mut tail)), 1000.0);
    assert_eq!(av_strtod("0x10", Some(&mut tail)), 16.0);
    assert_eq!(tail, 4);
    // "0x" has no hex digits: strtoul converts the leading '0' only.
    assert_eq!(av_strtod("0x", Some(&mut tail)), 0.0);
    assert_eq!(tail, 1);
    // dB: 10^(x/20), and the sign is part of the value.
    assert_eq!(av_strtod("1dB", Some(&mut tail)), 10f64.powf(1.0 / 20.0));
    assert_eq!(av_strtod("-3dB", Some(&mut tail)), 10f64.powf(-3.0 / 20.0));
    // No conversion at all.
    assert_eq!(av_strtod("", Some(&mut tail)), 0.0);
    assert_eq!(tail, 0);
}

#[test]
fn parse_and_eval_nan_is_einval() {
    let mut opaque = ();
    assert_eq!(
        av_expr_parse_and_eval("1+2", &[], &[], &[], &[], &[], &[], &mut opaque),
        Ok(3.0)
    );
    // A NaN result is reported as AVERROR(EINVAL) (C also writes NAN to *d).
    assert_eq!(
        av_expr_parse_and_eval("0/0", &[], &[], &[], &[], &[], &[], &mut opaque),
        Err(-22)
    );
    assert_eq!(
        av_expr_parse_and_eval("nan", &[], &[], &[], &[], &[], &[], &mut opaque),
        Err(-22)
    );
    assert_eq!(
        av_expr_parse_and_eval("1+", &[], &[], &[], &[], &[], &[], &mut opaque),
        Err(-22)
    );
}

#[test]
fn time_is_wall_clock() {
    let mut e = AVExpr::parse("time(0)", &[]).unwrap();
    let v = e.eval(&[]);
    // Seconds since the epoch; just check it is a plausible wall clock.
    assert!(v.is_finite() && v > 1e9, "unexpected time() value {v}");
}

#[test]
fn user_func2() {
    fn sub(_ctx: &mut (dyn Any + 'static), a: f64, b: f64) -> f64 {
        a - b
    }
    let funcs2: &[ExprFunc2] = &[sub];
    let mut e = av_expr_parse("sub(7,2)", &[], &[], &[], &["sub"], funcs2).unwrap();
    assert_eq!(e.eval(&[]), 5.0);
    // Default verify rules: func2 needs exactly two arguments.
    assert_eq!(
        av_expr_parse("sub(7)", &[], &[], &[], &["sub"], funcs2).unwrap_err(),
        -22
    );
    assert_eq!(
        av_expr_parse("sub(7,2,1)", &[], &[], &[], &["sub"], funcs2).unwrap_err(),
        -22
    );
    let mut counter = [0u32; 1];
    assert_eq!(av_expr_count_func(&e, &mut counter, 2), 0);
    assert_eq!(counter, [1]);
}

#[test]
fn const_names_shadow_builtins_and_need_termination() {
    // Caller-provided names are matched before the builtin constants.
    let mut e = AVExpr::parse("PI", &["PI"]).unwrap();
    assert_eq!(e.eval(&[3.0]), 3.0);
    // strmatch requires the identifier to end: "n" does not match "nb".
    assert_eq!(AVExpr::parse("nb", &["n"]).unwrap_err(), -22);
    // Whitespace is stripped even inside identifiers.
    assert_eq!(AVExpr::parse("s in(0)", &[]).unwrap().eval(&[]), 0.0);
    // C works on a NUL-terminated string: bytes after an embedded NUL vanish.
    assert_eq!(AVExpr::parse("1\u{0}2", &[]).unwrap().eval(&[]), 1.0);
}

#[test]
fn free_consumes_expression() {
    let e = AVExpr::parse("1+1", &[]).unwrap();
    av_expr_free(e);
}
