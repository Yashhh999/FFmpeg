#!/usr/bin/env python3
"""Craft the ICO fixtures used by tests/oracle_laf_ico.rs.

There is a system ICO muxer, so the mux fixtures are real ffmpeg 9.1 output:
`ico_mux_src.ico` is produced by the ffmpeg ICO muxer from a BMP encode and
`ico_mux_expected.ico` is `ffmpeg -i ico_mux_src.ico -c copy -f ico`, i.e.
exactly what the muxer must emit for the packets the demuxer produces.
Every other file is crafted from the header logic of libavformat/icodec.c:

    0   u16le reserved (0)
    2   u16le type (1)
    4   u16le image count
    6   per image: u8 width, u8 height, u8 palette count, u8 reserved,
        u16le planes, u16le bits, u32le size, u32le offset
    then for each image either a 40-byte BITMAPINFOHEADER payload or PNG.

Run this from tests/ico/ (ffmpeg/ffprobe 9.1 on PATH).
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def bmp(w, h, bpp, pixels, palette=b'', clr_used=0, bi_height=None):
    """BITMAPINFOHEADER + palette + pixel rows (the ICO payload)."""
    row = ((w * bpp + 31) // 32) * 4
    px = b''
    for y in range(h):
        line = pixels[y * row:(y + 1) * row]
        px += line + b'\x00' * (row - len(line))
    height = bi_height if bi_height is not None else h
    sizeimage = len(px)
    hdr = struct.pack('<IiiHHIIiiII', 40, w, height, 1, bpp, 0, sizeimage,
                      2835, 2835, clr_used, 0)
    return hdr + palette + px


def pixels24(w, h):
    out = bytearray()
    for y in range(h):
        for x in range(w):
            out += bytes([(x * 40 + y) & 0xFF, (x + y * 50) & 0xFF, 255])
        while len(out) % 4:
            out.append(0)
    return bytes(out)


def pixels8(w, h):
    out = bytearray()
    for y in range(h):
        for x in range(w):
            out.append((x + y) & 0xFF)
        while len(out) % 4:
            out.append(0)
    return bytes(out)


def pixels1(w, h):
    row = ((w + 31) // 32) * 4
    out = bytearray()
    for y in range(h):
        line = bytearray(row)
        for x in range(w):
            if (x + y) & 1:
                line[x // 8] |= 0x80 >> (x % 8)
        out += line
    return bytes(out)


def ico(images):
    n = len(images)
    hdr = struct.pack('<HHH', 0, 1, n)
    off = 6 + 16 * n
    entries = b''
    payload = b''
    for (w, h, bpp, pal, data) in images:
        entries += struct.pack('<BBBBHHII', w & 0xFF, h & 0xFF, pal, 0, 1, bpp,
                               len(data), off + len(payload))
        payload += data
    return hdr + entries + payload


def capture(path, extra=()):
    args = ["ffprobe", "-hide_banner", *extra, "-show_format", "-show_streams",
            "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    (HERE / (name + '.hex')).write_text('\n'.join(lines) + ('\n' if lines else ''),
                                       newline='\n')


def make_png():
    """A real 2x2 RGBA PNG produced by ffmpeg."""
    tmp = HERE / 'tmp_src.png'
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                    '-f', 'lavfi', '-i', 'color=red:size=2x2:d=1',
                    '-frames:v', '1', '-pix_fmt', 'rgba', str(tmp)],
                   cwd=HERE, check=True)
    data = tmp.read_bytes()
    tmp.unlink()
    return data


def main():
    png = make_png()
    b24 = bmp(2, 2, 24, pixels24(2, 2))
    palette8 = bytes(sum(([i, i, i, 0] for i in range(256)), []))
    b8 = bmp(4, 4, 8, pixels8(4, 4), palette=palette8, clr_used=0)
    b8_used = bmp(4, 4, 8, pixels8(4, 4), palette=palette8[:64], clr_used=16)
    b1 = bmp(4, 4, 1, pixels1(4, 4), palette=palette8[:8])
    b24_h0 = bmp(3, 3, 24, pixels24(3, 3), bi_height=0)

    FIXTURES = {
        # 24-bit BMP: BITMAPFILEHEADER is synthesised by the demuxer
        "ico_bmp24": ico([(2, 2, 24, 0, b24)]),
        # 8-bit palette with biClrUsed = 0 -> demuxer forces nb_pal = 256
        "ico_bmp8": ico([(4, 4, 8, 255, b8)]),
        # 8-bit palette with biClrUsed = 16
        "ico_bmp8_used": ico([(4, 4, 8, 16, b8_used)]),
        # 1-bit BMP
        "ico_bmp1": ico([(4, 4, 1, 2, b1)]),
        # PNG payload: passed through untouched
        "ico_png": ico([(2, 2, 32, 0, png)]),
        # two images: BMP first, PNG second (different stream indexes)
        "ico_multi": ico([(2, 2, 24, 0, b24), (2, 2, 32, 0, png)]),
        # biHeight = 0: the directory height wins
        "ico_bmp_h0": ico([(3, 3, 24, 0, b24_h0)]),
        # invalid image size
        "ico_bad_size": struct.pack('<HHH', 0, 1, 1)
                        + struct.pack('<BBBBHHII', 2, 2, 0, 0, 1, 24, 0, 22)
                        + b24,
        # unknown codec tag
        "ico_bad_codec": ico([(2, 2, 24, 0, b'\x00' * 40)]),
        # codec 40 but declared size < 40
        "ico_bmp_short": struct.pack('<HHH', 0, 1, 1)
                         + struct.pack('<BBBBHHII', 2, 2, 0, 0, 1, 24, 20, 22)
                         + b24[:20],
        # zero images
        "ico_nb0": struct.pack('<HHH', 0, 1, 0),
        # truncated payload (declared size larger than the file)
        "ico_trunc": struct.pack('<HHH', 0, 1, 1)
                     + struct.pack('<BBBBHHII', 2, 2, 0, 0, 1, 24, 200, 22)
                     + b24,
    }

    for name, data in FIXTURES.items():
        path = HERE / f"{name}.ico"
        path.write_bytes(data)
        write_hex(name + '.ico', data)
        ref = capture(path, extra=("-f", "ico"))
        (HERE / f"{name}.ico.ffprobe.txt").write_text(ref, newline='\n')
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.ico: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()

    # ---- mux fixtures: real ffmpeg output ----
    src = HERE / 'ico_mux_src.ico'
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                    '-f', 'lavfi', '-i', 'testsrc=size=4x3:rate=1:d=1',
                    '-frames:v', '1', '-c:v', 'bmp', '-f', 'ico', str(src)],
                   cwd=HERE, check=True)
    remux = HERE / 'ico_mux_expected.ico'
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                    '-i', str(src), '-c', 'copy', '-f', 'ico', str(remux)],
                   cwd=HERE, check=True)
    write_hex('ico_mux_src', src.read_bytes())
    write_hex('ico_mux_expected', remux.read_bytes())
    ref = capture(src)
    (HERE / 'ico_mux_src.ico.ffprobe.txt').write_text(ref, newline='\n')
    print(f"ico_mux_src.ico: {src.stat().st_size} bytes, "
          f"ico_mux_expected.ico: {remux.stat().st_size} bytes")
    src.unlink()
    remux.unlink()

    # PNG mux fixture (only if the system muxer accepts it)
    try:
        png_in = HERE / 'tmp_in.png'
        png_in.write_bytes(png)
        png_ico = HERE / 'tmp_png.ico'
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                        '-i', str(png_in), '-c:v', 'png', '-f', 'ico',
                        str(png_ico)], cwd=HERE, check=True)
        png_remux = HERE / 'tmp_png_remux.ico'
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                        '-i', str(png_ico), '-c', 'copy', '-f', 'ico',
                        str(png_remux)], cwd=HERE, check=True)
        write_hex('ico_png_mux_src', png_ico.read_bytes())
        write_hex('ico_png_mux_expected', png_remux.read_bytes())
        ref = capture(png_ico)
        (HERE / 'ico_png_mux_src.ico.ffprobe.txt').write_text(ref, newline='\n')
        print(f"ico_png_mux_src.ico: {png_ico.stat().st_size} bytes, "
              f"ico_png_mux_expected.ico: {png_remux.stat().st_size} bytes")
    finally:
        for p in (HERE / 'tmp_in.png', HERE / 'tmp_png.ico', HERE / 'tmp_png_remux.ico'):
            if p.exists():
                p.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
