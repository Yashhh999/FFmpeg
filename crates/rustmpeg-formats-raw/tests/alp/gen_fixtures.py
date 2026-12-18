#!/usr/bin/env python3
"""Generate the ALP fixtures used by tests/oracle_alp_sdns_pmp.rs.

Files are crafted from the header logic of libavformat/alp.c (FFmpeg 9.1):

    [0..4)   "ALP "
    [4..8)   header size after this field: 8 (.tun) or 12 (.pcm)
    [8..14)  "ADPCM" + NUL          (probe and header: strncmp(..., 6))
    [14]     unknown
    [15]     channel count
    [16..20) sample rate           (only when header size is 12)

Real .tun/.pcm files are produced by the system ffmpeg 9.1 with the
adpcm_ima_alp encoder; their remux (demux + mux with -c copy) is captured as
the byte-exact muxer reference and must equal the input file.

Run this from tests/alp/ with ffmpeg/ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def payload(n, seed=0x11):
    return bytes((seed + 3 * i) & 0xFF for i in range(n))


def alp(hsize=8, channels=1, rate=22050, body=b"", magic=b"ALP ",
        adpcm=b"ADPCM\x00", unk1=0):
    hdr = magic + struct.pack("<I", hsize) + adpcm + bytes([unk1, channels])
    if hsize == 12:
        hdr += struct.pack("<I", rate)
    return hdr + body


def ffmpeg_alp(out, rate, channels, ext):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                    "-i", f"sine=frequency=440:sample_rate={rate}:duration=0.1",
                    "-ac", str(channels), "-c:a", "adpcm_ima_alp", "-f", "alp",
                    "-y", out], check=True)


def make_real():
    out = {}
    tun = HERE / "alp_tun_real.alp"
    ffmpeg_alp(tun, 22050, 1, "alp")
    out["alp_tun_real"] = (tun.read_bytes(), "alp")
    pcm = HERE / "alp_pcm_stereo_real.pcm"
    ffmpeg_alp(pcm, 44100, 2, "pcm")
    out["alp_pcm_stereo_real"] = (pcm.read_bytes(), "pcm")
    for p in (tun, pcm):
        p.unlink()
    return out


CRAFTED = {
    "alp_tun_crafted": (alp(body=payload(5000)), "alp"),
    "alp_pcm_crafted": (alp(hsize=12, channels=2, rate=32000, body=payload(100)), "pcm"),
    "alp_rate_over": (alp(hsize=12, rate=48001, body=payload(10)), "alp"),
    "alp_ch0": (alp(channels=0, body=payload(10)), "alp"),
    "alp_ch3": (alp(channels=3, body=payload(10)), "alp"),
    "alp_bad_magic": (alp(magic=b"ALX ", body=payload(20)), "alp"),
    "alp_bad_hsize": (alp(hsize=10, body=payload(20)), "alp"),
    "alp_bad_adpcm": (alp(adpcm=b"ADPCX\x00", body=payload(20)), "alp"),
    "alp_short": (b"ALP \x08\x00\x00\x00AD", "alp"),
    # 13 bytes: the probe's strncmp reads the zero padding as the ADPCM NUL
    # terminator and scores 99; read_header needs six real bytes and fails.
    "alp_adpcm5": (b"ALP \x08\x00\x00\x00ADPCM", "alp"),
    "alp_hdr_only": (alp(), "alp"),
}

FORCED = {
    "alp_bad_magic", "alp_bad_hsize", "alp_bad_adpcm", "alp_short",
}


def capture(path, fmt, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
    if force:
        args += ["-f", fmt]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    out = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")

    packets, streams, formats = [], [], []
    cur = None
    pkt = []
    for line in out.splitlines():
        if line == "[STREAM]":
            cur = []
            streams.append(cur)
        elif line == "[/STREAM]":
            cur = None
        elif line == "[FORMAT]":
            cur = []
            formats.append(cur)
        elif line == "[/FORMAT]":
            cur = None
        elif line == "[PACKET]":
            pkt = []
        elif line == "[/PACKET]":
            packets.append(pkt)
            pkt = []
        elif cur is not None:
            cur.append(line)
        elif pkt or line.strip():
            pkt.append(line)
    text = ""
    for p in packets:
        text += "[PACKET]\n" + "\n".join(p) + "\n[/PACKET]\n"
    for s in streams:
        text += "[STREAM]\n" + "\n".join(s) + "\n[/STREAM]\n"
    for f in formats:
        text += "[FORMAT]\n" + "\n".join(f) + "\n[/FORMAT]\n"
    text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def remux(path, fmt, out_ext):
    out = HERE / (path.stem + ".remux." + out_ext)
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", fmt,
                        "-i", path.name, "-map", "0", "-c", "copy", "-f", "alp",
                        "-y", out.name], cwd=HERE, capture_output=True)
    data = out.read_bytes() if out.exists() else b""
    if r.returncode != 0:
        print(f"  remux stderr ({r.returncode}): "
              f"{r.stderr.decode('utf-8', 'replace').strip()}")
    out.unlink(missing_ok=True)
    return data, r.returncode


def payload_md5(path, fmt):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", fmt,
                        "-i", path.name, "-map", "0", "-c", "copy", "-f", "data", "-"],
                       cwd=HERE, capture_output=True)
    import hashlib
    return hashlib.md5(r.stdout).hexdigest(), len(r.stdout)


def main():
    fixtures = dict(CRAFTED)
    fixtures.update(make_real())
    for name, (data, fmt) in fixtures.items():
        path = HERE / f"{name}.{fmt}"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.{fmt}.hex").write_text(hextext + "\n")
        ref = capture(path, fmt, name in FORCED)
        (HERE / f"{name}.{fmt}.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        extra = ""
        if rc == "0":
            out_ext = "pcm" if fmt == "pcm" else "alp"
            remuxed, mrc = remux(path, "alp", out_ext)
            (HERE / f"{name}.remux.{out_ext}.hex").write_text(
                "\n".join(" ".join(f"{b:02x}" for b in remuxed[i:i + 32])
                          for i in range(0, len(remuxed), 32)) + "\n")
            md5, n = payload_md5(path, "alp")
            extra = (f", remux={len(remuxed)} bytes rc={mrc} identical={remuxed == data}"
                     f", payload_md5={md5} ({n} bytes)")
        print(f"{name}.{fmt}: {len(data)} bytes, force={name in FORCED}, ffprobe rc={rc}{extra}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
