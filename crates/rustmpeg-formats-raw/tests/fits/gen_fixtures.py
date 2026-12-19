#!/usr/bin/env python3
"""Craft the FITS fixtures used by tests/oracle_fits.rs.

Demux fixtures are built from the FITS header logic (libavformat/fitsdec.c +
libavcodec/fits.c); the mux references are produced by the system ffmpeg 9.1
FITS encoder/muxer (`-c:v fits`, `-f fits`) so the muxer port must reproduce
them byte for byte.

  <name>.fits.hex          input bytes (demux) / expected muxer output
  <name>.fits.ffprobe.txt   ffprobe 9.1 output for the demux fixtures
  <name>.pkt.hex           encoder packets fed to the muxer

Run this from tests/fits/ with ffmpeg/ffprobe 9.1 on PATH.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
BLOCK = 2880


def line(keyword, value=None, comment=""):
    s = keyword.ljust(8)
    if value is None:
        s += " " * 72
    else:
        s += "= " + str(value).rjust(20)
        s += comment
    return s[:80].ljust(80).encode("latin1")


def header(fields, simple=True, xtension=None):
    out = b""
    if xtension is not None:
        out += line("XTENSION", xtension)
    elif simple:
        out += line("SIMPLE", "T")
    for k, v in fields:
        if v is None:
            out += line(k)
        else:
            out += line(k, v)
    out += line("END")
    out += b" " * ((BLOCK - len(out) % BLOCK) % BLOCK)
    return out


def pad_data(data):
    return data + b"\x00" * ((BLOCK - len(data) % BLOCK) % BLOCK)


def hdu(fields, data, xtension=None):
    return header(fields, simple=xtension is None, xtension=xtension) + pad_data(data)


def image_fields(w, h, naxis=2, bitpix=8, extra=()):
    f = [("BITPIX", bitpix), ("NAXIS", naxis), ("NAXIS1", w), ("NAXIS2", h)]
    return f + list(extra)


gray = hdu(image_fields(8, 6), bytes(range(48)))
gray2_data = bytes((i * 3 + 1) & 0xFF for i in range(48))
gray2 = hdu(image_fields(8, 6), gray2_data, xtension="'IMAGE   '")
bintable = (header([("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", 4), ("NAXIS2", 3),
                    ("PCOUNT", 0), ("GCOUNT", 1)], xtension="'BINTABLE'")
            + pad_data(b"\x00" * 12))

DEMUX = {
    "fits_naxis0": hdu([("BITPIX", 8), ("NAXIS", 0)], b"") + gray2,
    "fits_ext_mix": gray + bintable + gray2,
    "fits_bad_bitpix": header([("BITPIX", 7), ("NAXIS", 2), ("NAXIS1", 8), ("NAXIS2", 6)]) + pad_data(bytes(48)),
    "fits_missing_bitpix": header([("NAXIS", 2), ("NAXIS1", 8), ("NAXIS2", 6)]) + pad_data(bytes(48)),
    "fits_no_end": (line("SIMPLE", "T") + line("BITPIX", 8) + line("NAXIS", 2)
                    + line("NAXIS1", 8) + line("NAXIS2", 6)).ljust(BLOCK, b" "),
    "fits_short_data": header(image_fields(8, 6)) + b"\x01\x02\x03",
    "fits_groups": hdu([("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", 2), ("NAXIS2", 3),
                        ("GROUPS", "T"), ("PCOUNT", 4), ("GCOUNT", 2)], bytes(14)) + gray2,
    "fits_pcount": hdu(image_fields(8, 6, extra=[("PCOUNT", 5), ("GCOUNT", 2),
                                                 ("BSCALE", 2.0), ("BZERO", -3.0)]),
                       bytes(106)) + gray2,
    "fits_bad_simple": header([("BITPIX", 8), ("NAXIS", 0)]) .replace(b"SIMPLE  =                    T",
                                                                     b"SIMPLE  =                    X") ,
    "fits_short_probe": b"SIMPLE",
    "fits_empty": b"",
    "fits_naxis_unknown": header([("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", 8), ("NAXIS2", 6),
                                  ("BOGUS", 1)]) + pad_data(bytes(48)),
    "fits_bscale_bad": header(image_fields(8, 6, extra=[("BSCALE", 0.0)])) + pad_data(bytes(48)),
}

# ---- system-ffmpeg mux references -----------------------------------------
W, H = 8, 6

def plane(w, h, seed):
    return bytes((x * 13 + y * 29 + seed) & 0xFF for y in range(h) for x in range(w))

def raw_gray():
    return bytes((x * 31 + y * 7 + 3) & 0xFF for y in range(H) for x in range(W))

def raw_gray16():
    return b"".join(struct.pack(">H", (x * 3000 + y * 700 + 5) & 0xFFFF)
                    for y in range(H) for x in range(W))

def raw_gbrp(alpha=False):
    return b"".join(plane(W, H, s) for s in ([11, 47, 83] + ([101] if alpha else [])))

def raw_gbrp16(alpha=False):
    out = b""
    for seed in ([11, 47, 83] + ([101] if alpha else [])):
        out += b"".join(struct.pack(">H", (x * 700 + y * 1300 + seed) & 0xFFFF)
                        for y in range(H) for x in range(W))
    return out

MUX = {
    "fits_mux_gray": ("gray", raw_gray(), 1),
    "fits_mux_gray16be": ("gray16be", raw_gray16(), 1),
    "fits_mux_gbrp": ("gbrp", raw_gbrp(), 1),
    "fits_mux_gbrap": ("gbrap", raw_gbrp(alpha=True), 1),
    "fits_mux_gbrp16be": ("gbrp16be", raw_gbrp16(), 1),
    "fits_mux_gbrap16be": ("gbrap16be", raw_gbrp16(alpha=True), 1),
    "fits_mux_gray_two": ("gray", raw_gray() + raw_gray(), 2),
}


def capture_fits(path):
    args = ["ffprobe", "-hide_banner", "-f", "fits", "-show_format",
            "-show_streams", "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def write_hex(path, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    path.write_text('\n'.join(lines) + ('\n' if lines else ''), newline='\n')


def run(args):
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    if r.returncode:
        raise SystemExit(f"{' '.join(args)}: {r.stderr.decode('utf-8', 'replace')}")
    return r


def main():
    # Demux fixtures (ffmpeg-produced image HDUs first).
    produced = {}
    for name, pix, nframes in [("fits_gray", "gray", 1), ("fits_gray16be", "gray16be", 1),
                               ("fits_gbrp", "gbrp", 1), ("fits_two_images", "gray", 2)]:
        if pix == "gray":
            raw = raw_gray() * nframes
        elif pix == "gray16be":
            raw = raw_gray16()
        else:
            raw = raw_gbrp()
        (HERE / "in.raw").write_bytes(raw)
        out = HERE / f"{name}.fits"
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
             "-pix_fmt", pix, "-s", f"{W}x{H}", "-i", "in.raw", "-c:v", "fits",
             "-f", "fits", out.name])
        produced[name] = out.read_bytes()
        out.unlink()
    (HERE / "in.raw").unlink()
    demux = dict(DEMUX)
    demux.update(produced)

    for name, data in demux.items():
        path = HERE / f"{name}.fits"
        path.write_bytes(data)
        write_hex(HERE / f"{name}.fits.hex", data)
        ref = capture_fits(path)
        (HERE / f"{name}.fits.ffprobe.txt").write_text(ref, newline='\n')
        print(f"{name}.fits: {len(data)} bytes")
        path.unlink()

    # Mux references from the system encoder/muxer.
    for name, (pix, raw, nframes) in MUX.items():
        (HERE / "in.raw").write_bytes(raw)
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
             "-pix_fmt", pix, "-s", f"{W}x{H}", "-i", "in.raw", "-frames:v", str(nframes),
             "-c:v", "fits", "-map", "0:v", "-f", "data", "out.pkt"])
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
             "-pix_fmt", pix, "-s", f"{W}x{H}", "-i", "in.raw", "-frames:v", str(nframes),
             "-c:v", "fits", "-f", "fits", "out.fits"])
        write_hex(HERE / f"{name}.pkt.hex", (HERE / "out.pkt").read_bytes())
        write_hex(HERE / f"{name}.fits.hex", (HERE / "out.fits").read_bytes())
        print(f"{name}: pkt {len((HERE / 'out.pkt').read_bytes())} bytes, "
              f"mux {len((HERE / 'out.fits').read_bytes())} bytes")
    for p in ("in.raw", "out.pkt", "out.fits"):
        (HERE / p).unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
