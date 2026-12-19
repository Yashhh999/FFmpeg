#!/usr/bin/env python3
"""Generate mpjpeg muxer fixtures (libavformat/mpjpeg.c).

`mpjpeg_in.mjpg` is two raw MJPEG frames produced by the system MJPEG
encoder; `mpjpeg_out.mjpg` is the byte-exact `ffmpeg -f mjpeg -i in -c copy
-f mpjpeg` output the Rust muxer must reproduce. The ffprobe reference of the
input provides the packet boundaries (pos/size) used to feed the muxer.
"""
import os
import subprocess

OUT = os.path.dirname(os.path.abspath(__file__))


def run(*args):
    subprocess.run(args, cwd=OUT, check=True, capture_output=True)


run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=32x32:rate=1",
    "-frames:v", "2", "-c:v", "mjpeg", "-f", "mjpeg", "-y", "mpjpeg_in.mjpg")
run("ffmpeg", "-v", "error", "-f", "mjpeg", "-i", "mpjpeg_in.mjpg", "-c", "copy",
    "-f", "mpjpeg", "-y", "mpjpeg_out.mjpg")

r = subprocess.run(
    ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-show_packets",
     "-show_data_hash", "md5", "mpjpeg_in.mjpg"],
    cwd=OUT, capture_output=True, text=True)
ref = r.stdout + f"[rc={r.returncode}]\n[stderr]\n" + r.stderr
open(os.path.join(OUT, "mpjpeg_in.mjpg.ffprobe.txt"), "w", newline="\n").write(ref)

for name in ("mpjpeg_in.mjpg", "mpjpeg_out.mjpg"):
    data = open(os.path.join(OUT, name), "rb").read()
    open(os.path.join(OUT, name + ".hex"), "w").write(" ".join("%02x" % b for b in data) + "\n")
    print(name, len(data))
