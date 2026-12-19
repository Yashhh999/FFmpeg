//! `ffmpeg` CLI binary (fftools subset): option parsing with upstream
//! wording, banner handling, and a working WAV audio transcode pipeline
//! (demux → swresample format conversion → mux) covering `-c:a copy`
//! and PCM re-encode between s16/s32/flt/u8 formats.
//!
//! Exit codes mirror upstream main paths used by the oracle harness:
//! 0 success/help/version, 1 option/IO errors.

mod opts;
mod cmdutils;
mod ffmpeg_opt;
mod opt_common;
mod transcode;
mod mediatrans;
mod videotrans;
mod ffmpeg_enc;
mod ffmpeg_filter;
mod ffmpeg_demux;
mod ffmpeg_mux_init;
mod ffmpeg_mux;
mod ffmpeg;

pub use opts::{parse_commandline, ParseOutcome};

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(run(&argv));
}

/// `show_banner()` suppression: `-hide_banner` anywhere, or `-version`
/// (which prints the program information itself).
fn print_banner(args: &[String]) -> bool {
    !opts::locate_hide_banner(args) && !args.iter().any(|a| a == "-version")
}

/// Exit-code returning runner (testable).
pub fn run(args: &[String]) -> i32 {
    match parse_commandline(args) {
        ParseOutcome::ExitText(text, code) => {
            if print_banner(args) {
                eprint!("{}", opts::banner_text());
            }
            print!("{}", text);
            code
        }
        ParseOutcome::Error(msg, code) => {
            if print_banner(args) {
                eprint!("{}", opts::banner_text());
            }
            eprint!("{}", msg);
            code
        }
        ParseOutcome::Run(cmd) => {
            if !cmd.hide_banner {
                eprint!("{}", opts::banner_text());
            }
            if let Some(cpu) = &cmd.cpuflags {
                let mut flags: i32 = 0;
                let _ = rustmpeg_util::av_parse_cpu_caps(&mut flags, cpu);
                rustmpeg_util::av_force_cpu_flags(flags);
            }
            if let Some(c) = &cmd.cpucount {
                if let Ok(n) = c.parse::<i32>() {
                    rustmpeg_util::av_cpu_force_count(n);
                }
            }
            if cmd.inputs.is_empty() && cmd.outputs.is_empty() {
                eprint!(
                    "usage: ffmpeg [options] [[infile options] -i infile]... {{[outfile options] outfile}}...\n"
                );
                eprint!("{}", opts::help_text(None));
                return 1;
            }
            match transcode::run_transcode(&cmd) {
                Ok(code) => code,
                Err(msg) => {
                    eprintln!("{}", msg);
                    1
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_version_help_errors() {
        assert_eq!(run(&["-version".to_string()]), 0);
        assert_eq!(run(&["-h".to_string()]), 0);
        assert_eq!(run(&["-bogusoption123".to_string()]), 1);
        assert_eq!(run(&["-i".to_string()]), 1);
    }
}
