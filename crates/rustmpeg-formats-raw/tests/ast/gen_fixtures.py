#!/usr/bin/env python3
"""Build the AST fixtures used by tests/oracle_ast_aea_filmstrip.rs.

AST has a real FFmpeg 9.1 muxer (and a pcm_s16be_planar encoder), so the
"real" fixtures are genuine ffmpeg output; the crafted ones patch a valid
file to exercise the header error paths. Run from tests/ast/ with ffmpeg and
ffprobe 9.1 on PATH:

    python gen_fixtures.py

Every fixture is written as <name>.ast (binary, for ffprobe),
<name>.ast.hex (committed embedded input) and <name>.ast.ffprobe.txt
(committed oracle output).
"""
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def run(args):
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr.decode("utf-8", "replace"))
        raise SystemExit(f"command failed: {args}")


def ffmpeg_ast(name, rate, channels, seconds="0.05", freq=300, extra=()):
    out = HERE / f"{name}.ast"
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate={rate}:duration={seconds}",
         "-ac", str(channels), "-c:a", "pcm_s16be_planar", *extra, "-f", "ast", out.name])
    return bytearray(out.read_bytes())


def patch(data, off, new):
    data = bytearray(data)
    data[off:off + len(new)] = new
    return bytes(data)


def capture(path, force=None):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
    if force:
        args += ["-f", force]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    fixtures = {}
    fixtures["ast_mono_8k"] = (ffmpeg_ast("ast_mono_8k", 8000, 1), None)
    fixtures["ast_stereo_44k"] = (ffmpeg_ast("ast_stereo_44k", 44100, 2), None)
    fixtures["ast_4ch_48k"] = (ffmpeg_ast("ast_4ch_48k", 48000, 4), None)
    fixtures["ast_3ch_8k"] = (ffmpeg_ast("ast_3ch_8k", 8000, 3), None)
    # muxer loop options (milliseconds -> samples in the header)
    fixtures["ast_loop"] = (
        ffmpeg_ast("ast_loop", 44100, 2, extra=("-loopstart", "10", "-loopend", "20")),
        None,
    )

    base = fixtures["ast_stereo_44k"][0]
    # codec tag 0 -> ADPCM_AFC through ff_codec_get_id's first table entry
    fixtures["ast_tag0"] = (patch(base, 8, b"\x00\x00"), None)
    # depth != 16 -> INVALIDDATA after a successful probe
    fixtures["ast_depth8"] = (patch(base, 10, b"\x00\x08"), None)
    # channels 0 -> INVALIDDATA
    fixtures["ast_ch0"] = (patch(base, 12, b"\x00\x00"), "ast")
    # sample rate 0 -> INVALIDDATA
    fixtures["ast_rate0"] = (patch(base, 16, b"\x00\x00\x00\x00"), "ast")
    # sample rate above 8*48000 -> probe drops to MAX/8 but the header is fine
    fixtures["ast_rate_hi"] = (patch(base, 16, b"\x00\x0b\xb8\x01"), None)
    # header cut inside the first 8 bytes: tag/depth read as 0
    fixtures["ast_trunc"] = (bytes(base[:12]), "ast")
    fixtures["ast_empty"] = (b"", "ast")
    # first chunk type is not BLCK -> INVALIDDATA after skipping the payload
    first_chunk = 64
    fixtures["ast_unknown_chunk"] = (patch(base, first_chunk, b"JUNK"), None)
    # last packet cut short -> av_get_packet returns a CORRUPT packet
    fixtures["ast_short_packet"] = (bytes(base[:-100]), None)

    for name, (data, force) in fixtures.items():
        path = HERE / f"{name}.ast"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.ast.hex").write_text(hextext + "\n")
        ref = capture(path, force)
        (HERE / f"{name}.ast.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.ast: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
