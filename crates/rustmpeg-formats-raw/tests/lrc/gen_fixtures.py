#!/usr/bin/env python3
"""Build the LRC fixtures used by tests/oracle_pp_bnk_mca_lrc.rs.

The demuxer fixtures are crafted from the C parsing logic
(libavformat/lrcdec.c); one is genuine ffmpeg 9.1 lrc muxer output. The muxer
goldens are real ffmpeg 9.1 output for the fixed packet/metadata sequences used
by the byte-exact test. Run from tests/lrc/ with ffmpeg/ffprobe 9.1 on PATH:

    python gen_fixtures.py

Outputs: <name>.lrc.hex + <name>.lrc.ffprobe.txt (demux), and
<name>.mux.lrc.hex (mux goldens).
"""
import pathlib
import subprocess

HERE = pathlib.Path(__file__).resolve().parent


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5", "-f", "lrc", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def hextext(data):
    return "\n".join(
        " ".join(f"{b:02x}" for b in data[i:i + 32])
        for i in range(0, len(data), 32)
    ) + "\n"


def ffmpeg(args):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args],
                       cwd=HERE, capture_output=True)
    if r.returncode != 0:
        raise SystemExit(r.stderr.decode("utf-8", "replace"))


def main():
    fixtures = {
        "basic": b"[ti:Test Song]\n[ar:Artist]\n[offset:+500]\n[00:01.00]first line\n[00:02.50][00:03.00]repeated\n[00:04.123]fraction\n[-00:05.00]negative\nplain line\n",
        "no_newline": b"[00:01.00]abc",
        "multi_ts": b"[00:01.00][00:02.00][00:03.50]chorus\n",
        "dup_events": b"[00:05.00]zz\n[00:05.00]zz\n[00:05.00]zz\n",
        "spaced_ts": b" [00:01.00]spaced\n\t[00:02.00]tab\n[00:03.00]ok\n",
        "offset_meta": b"[offset:-1500]\n[00:02.00]early\n[offset:250]\n[00:03.00]later\n[offset:abc]\n[ti:x]\n",
        "meta_dup": b"[ti:a]\n[al:alb]\n[ti:b]\n[foo:bar]\n[ar:art]\n",
        "leading_space_meta": b" [ti:x]\n  [ar:y]\n",
        # '[a]b:c]' ends without a newline so the tag value is exactly "c]"
        # (with a trailing newline ffprobe's text output would hide it).
        "bracket_lt_comma": b"[00:01.00]after\n[a]b:c]",
        "empty": b"",
        "hdr_only": b"[ti:x]",
        "crlf": b"[ti:T]\r\n[00:01.00]one\r\n[00:02.00]two\r\n",
        "ts_edge": b"[00:inf]a\n[00:nan]b\n[00:61.0]c\n[00:60.0]d\n[00:-1.0]e\n[00:10]f\n[00:10.5.5]g\n",
        "ts_wrap": b"[4294967295:01.00]x\n[4294967296:01.00]y\n",
        "bom": b"\xef\xbb\xbf[ti:B]\n[00:01.00]bom\n",
        "sort_same_pts": b"[00:02.00]b\n[00:01.00]a\n[00:02.00]c\n[00:01.00]d\n",
        "offset_only": b"[offset:5]",
        # Starts with '[' but matches no metadata item or timestamp: score 5.
        "probe5": b"[zzz]not a timestamp\n",
        # sscanf skips leading whitespace before the offset integer.
        "offset_spaces": b"[offset: 1500]\n[00:01.00]x\n",
        # Empty metadata value: kept by the demuxer, skipped by the muxer.
        "empty_title": b"[ti:]\n[00:01.00]x\n",
        # Lone '\r' is dropped by read_line; the whole file is one line.
        "cr_only": b"[ti:T]\r[00:01.00]x\r",
    }

    # Genuine ffmpeg 9.1 lrc muxer output, demuxed back as a fixture.
    src = HERE / "gen.srt"
    src.write_bytes(b"1\n00:00:01,000 --> 00:00:02,500\nhello world\n\n2\n00:00:03,250 --> 00:00:04,000\nsecond line\n")
    ffmpeg(["-i", src.name, "-f", "lrc", "muxed.lrc"])
    fixtures["muxed"] = (HERE / "muxed.lrc").read_bytes()
    src.unlink()
    (HERE / "muxed.lrc").unlink()

    for name, data in fixtures.items():
        (HERE / f"{name}.lrc.hex").write_text(hextext(data))
        path = HERE / f"{name}.lrc"
        path.write_bytes(data)
        ref = capture(path)
        (HERE / f"{name}.lrc.ffprobe.txt").write_text(ref, newline="\n")
        path.unlink()
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.lrc: {len(data)} bytes, ffprobe rc={rc}")

    # ------------------------------------------------------------------
    # Muxer goldens: real ffmpeg 9.1 output for fixed inputs.
    # ------------------------------------------------------------------
    srt = b"1\n00:00:01,000 --> 00:00:02,500\nhello world\n\n2\n00:00:03,250 --> 00:00:04,000\nsecond line\n"
    (HERE / "in.srt").write_bytes(srt)
    goldens = {
        "mux_basic": ["-i", "in.srt", "-f", "lrc"],
        "mux_bitexact": ["-i", "in.srt", "-fflags", "+bitexact", "-f", "lrc"],
        "mux_meta": ["-i", "in.srt", "-metadata", "ti=Title", "-metadata", "ar=Artist",
                     "-metadata", "custom=value", "-f", "lrc"],
        "mux_meta_bitexact": ["-i", "in.srt", "-fflags", "+bitexact",
                              "-metadata", "ti=Title", "-metadata", "encoder_version=EV",
                              "-f", "lrc"],
        "mux_multiline": ["-i", "in.srt", "-f", "lrc", "-precision", "4"],
    }
    for name, args in goldens.items():
        out = HERE / f"{name}.lrc"
        ffmpeg([*args, out.name])
        data = out.read_bytes()
        out.unlink()
        (HERE / f"{name}.mux.lrc.hex").write_text(hextext(data))
        print(f"{name}.lrc mux golden: {len(data)} bytes")

    # Two-line subtitle: the TEXT packet contains an embedded newline.
    (HERE / "in2.srt").write_bytes(
        b"1\n00:00:05,000 --> 00:00:06,000\nline one\nline two\n"
    )
    ffmpeg(["-i", "in2.srt", "-f", "lrc", "mux_multiline_text.lrc"])
    data = (HERE / "mux_multiline_text.lrc").read_bytes()
    (HERE / "mux_multiline_text.lrc").unlink()
    (HERE / "mux_multiline_text.mux.lrc.hex").write_text(hextext(data))
    r = subprocess.run(["ffprobe", "-hide_banner", "-show_packets", "-show_data", "in2.srt"],
                       cwd=HERE, capture_output=True)
    print("in2.srt packets:", r.stdout.decode("utf-8", "replace").replace("\r\n", "\n"))
    print(f"mux_multiline_text.lrc mux golden: {len(data)} bytes")

    (HERE / "in.srt").unlink()
    (HERE / "in2.srt").unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
