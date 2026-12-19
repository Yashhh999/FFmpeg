#!/usr/bin/env python3
"""Assemble the ANM fixtures used by tests/oracle_ser_anm_rcwt.rs.

ANM has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/anm.c. Run this from tests/anm/ with ffprobe 9.1 on PATH
to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Layout: 128-byte header + 1152-byte palette extradata, then the 256-entry
page table (6 bytes each) at page_table_offset, then per-page record data at
page_table_offset + 256*6 + (page << 16):
    8-byte page header, u16le record sizes[nb_records], record payloads.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

MAX_PAGES = 256


def anm(width=8, height=4, fps=12, nb_frames=2, nb_records=2,
        pages=((0, (b"ABCD", b"EFGHIJ")),), page_table_offset=None,
        max_pages=MAX_PAGES, nb_pages=1, anim_tag=b"ANIM",
        byte24=0, byte28=0, byte29=1, byte31=1, has_last_delta=0,
        palette=None, truncate=0):
    hdr = bytearray()
    hdr += b"LPF "
    hdr += struct.pack("<H", max_pages)
    hdr += struct.pack("<H", nb_pages)
    hdr += struct.pack("<I", nb_records)
    hdr += struct.pack("<H", 64)  # max records per page
    hdr += struct.pack("<H", 0)   # page_table_offset, patched below
    hdr += anim_tag
    hdr += struct.pack("<HH", width, height)
    hdr += bytes([byte24, 0, has_last_delta, 0, byte28, byte29, 0, byte31])
    hdr += bytes(32)  # record types
    hdr += struct.pack("<I", nb_frames)
    hdr += struct.pack("<H", fps)
    hdr += bytes(58)
    if palette is None:
        palette = bytes((i * 7 + 3) & 0xFF for i in range(16 * 8 + 4 * 256))
    hdr += palette
    if page_table_offset is None:
        page_table_offset = len(hdr)
    struct.pack_into("<H", hdr, 14, page_table_offset)

    out = bytearray(hdr)
    if len(out) < page_table_offset:
        out += bytes(page_table_offset - len(out))

    # page table
    for i in range(MAX_PAGES):
        if i < len(pages):
            base, recs = pages[i]
            out += struct.pack("<HHH", base, len(recs), 0)
        else:
            out += struct.pack("<HHH", 0, 0, 0)

    # page payloads at page_table_offset + MAX_PAGES*6 + (page << 16)
    for i, (_, records) in enumerate(pages):
        target = page_table_offset + MAX_PAGES * 6 + (i << 16)
        if len(out) < target:
            out += bytes(target - len(out))
        page = bytearray()
        page += bytes(8)  # page header
        for r in records:
            page += struct.pack("<H", len(r))
        for r in records:
            page += r
        out += page

    if truncate:
        out = out[:-truncate]
    return bytes(out)


FIXTURES = {
    "anm_basic": (anm(), None),
    # page 0 holds record 0, page 1 records 1..2 (page << 16 addressing).
    "anm_multipage": (
        anm(nb_records=3, nb_frames=3,
            pages=((0, (b"AAAA",)), (1, (b"BBBBBB", b"CC")))),
        None,
    ),
    # fps 0 -> avpriv_set_pts_info rejects 1/0, time base stays 1/90000.
    "anm_fps0": (anm(fps=0), None),
    "anm_fps65535": (anm(fps=65535), None),
    "anm_badanim": (anm(anim_tag=b"ANIX"), "anm"),
    "anm_maxpages": (anm(max_pages=255), "anm"),
    # header byte 24 must be 0.
    "anm_byte24": (anm(byte24=1), "anm"),
    # page 0 has no records -> find_record(0) = AVERROR_INVALIDDATA.
    "anm_norec": (anm(pages=((0, ()),)), "anm"),
    # base_record 5: record 0 is not in any page -> AVERROR_INVALIDDATA.
    "anm_base5": (anm(pages=((5, (b"ABCD", b"EFGH")),)), "anm"),
    # declared second record is cut short -> corrupt packet.
    "anm_trunc": (anm(truncate=3), None),
    # nb_records 0 with has_last_delta wraps to UINT_MAX.
    "anm_lastdelta_wrap": (anm(nb_records=0, has_last_delta=1), None),
    "anm_empty": (b"", "anm"),
}


def capture(path, forced):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
    if forced:
        args += ["-f", forced]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, (data, forced) in FIXTURES.items():
        path = HERE / f"{name}.anm"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.anm.hex").write_text(hextext + "\n")
        ref = capture(path, forced)
        (HERE / f"{name}.anm.ffprobe.txt").write_text(ref, newline="\n")
        path.unlink()
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.anm: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
