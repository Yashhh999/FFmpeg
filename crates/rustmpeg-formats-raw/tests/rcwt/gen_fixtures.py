#!/usr/bin/env python3
"""Assemble the RCWT fixtures used by tests/oracle_ser_anm_rcwt.rs.

RCWT has both a demuxer and a muxer in FFmpeg 9.1. Run this from tests/rcwt/
with ffprobe/ffmpeg 9.1 on PATH to (re)write the committed inputs and
references:

    python gen_fixtures.py

For every fixture ffprobe can open, <name>.rcwt.ffprobe.txt is the exact
ffprobe output. For every fixture ffmpeg can remux, <name>.remux.rcwt.hex is
the hex of the muxer output of

    ffmpeg -i <name>.rcwt -map 0 -c copy -copyts -f rcwt <golden>

which is the byte-identical reference for RcwtMuxer fed the packets of
RcwtDemuxer.

File layout: 11-byte header "CC CC ED FF 00 60 00 01 00 00 00", then
clusters of u64le PTS (ms), u16le block count and count * 3 caption bytes.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

HDR = bytes([0xCC, 0xCC, 0xED, 0xFF, 0x00, 0x60, 0x00, 0x01, 0x00, 0x00, 0x00])

CC1 = (0xFC, 0x94, 0x20)   # cc_valid=1, cc_type=0 (field 1)
CC2 = (0xFC, 0x94, 0x21)
CC3 = (0xFD, 0x94, 0x22)   # cc_type=1 (field 2)
INVALID = (0xFA, 0x00, 0x00)  # cc_valid=0, cc_type=2 -> muxer drops it
PAD = (0xFA, 0x00, 0x00)


def cluster(pts, blocks):
    out = struct.pack("<Q", pts & 0xFFFFFFFFFFFFFFFF)
    out += struct.pack("<H", len(blocks))
    for b in blocks:
        out += bytes(b)
    return out


def rcwt(*clusters, hdr=HDR):
    out = bytearray(hdr)
    for pts, blocks in clusters:
        out += cluster(pts, blocks)
    return bytes(out)


FIXTURES = {
    "rcwt_basic": rcwt((0, [CC1, CC2]), (1000, [CC3]), (2000, [CC1])),
    # same PTS + same payload -> dropped by ff_subtitles_queue_finalize.
    "rcwt_dup": rcwt((0, [CC1]), (0, [CC1]), (1000, [CC2])),
    # same PTS, payload differs only after the first NUL -> strcmp drops it.
    "rcwt_nul_dup": rcwt((0, [CC1]),
                        (1000, [(0xFC, 0x00, 0x11)]),
                        (1000, [(0xFC, 0x00, 0x22)])),
    "rcwt_zeroblocks": rcwt((0, [CC1]), (500, []), (1000, [CC2])),
    # invalid triples are kept by the demuxer and dropped by the muxer.
    "rcwt_invalid": rcwt((0, [INVALID, CC1]), (1000, [PAD, CC2])),
    # last cluster is short: corrupt packet of 4 bytes.
    "rcwt_trunc": rcwt((0, [CC1, CC2]))[:-2],
    # cluster declares 2 blocks but no payload at all -> AVERROR_EOF.
    "rcwt_short_cluster": rcwt((0, [CC1, CC2]))[:11 + 9],
    # partial trailing cluster header: nb_blocks reads 0, loop ends.
    "rcwt_partial_header": rcwt((0, [CC1])) + bytes(5),
    # PTS -1 (not AV_NOPTS_VALUE) and a normal one.
    "rcwt_neg_pts": rcwt((0xFFFFFFFFFFFFFFFF, [CC1]), (5, [CC2])),
    # PTS == AV_NOPTS_VALUE: the muxer warns and writes nothing for it.
    "rcwt_nopts": rcwt((0x8000000000000000, [CC1]), (5, [CC2])),
    "rcwt_huge_pts": rcwt((0x4000000000000000, [CC1])),
    "rcwt_ver_bad": rcwt((0, [CC1]),
                        hdr=bytes([0xCC, 0xCC, 0xED, 0xFF, 0x00, 0x60, 0x00, 0x02, 0, 0, 0])),
    "rcwt_short_header": HDR[:8],
    "rcwt_hdr_only": HDR,
    "rcwt_empty": b"",
}


def capture_probe(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def capture_remux(path, golden):
    # The CLI rewrites packet timestamps before the muxer sees them (NOPTS ->
    # 0, and negative PTS shifted to avoid_negative_ts), so these goldens would
    # not reflect ff_rcwt_muxer's own behaviour. They stay demux-only.
    if path.stem in ("rcwt_nopts", "rcwt_neg_pts"):
        return None
    args = ["ffmpeg", "-hide_banner", "-v", "error", "-i", path.name,
            "-map", "0", "-c", "copy", "-copyts", "-f", "rcwt", "-y", str(golden)]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    if r.returncode != 0:
        return None
    return golden.read_bytes()


def to_hex(data):
    return "\n".join(
        " ".join(f"{b:02x}" for b in data[i:i + 32])
        for i in range(0, len(data), 32)
    ) + "\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.rcwt"
        path.write_bytes(data)
        (HERE / f"{name}.rcwt.hex").write_text(to_hex(data))
        ref = capture_probe(path)
        (HERE / f"{name}.rcwt.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]

        golden = HERE / f"{name}.remux.rcwt"
        remuxed = capture_remux(path, golden)
        if remuxed is None:
            (HERE / f"{name}.remux.rcwt.hex").unlink(missing_ok=True)
            mux = "no remux"
        else:
            (HERE / f"{name}.remux.rcwt.hex").write_text(to_hex(remuxed))
            mux = f"remux {len(remuxed)} bytes"
            golden.unlink()
        path.unlink()
        print(f"{name}.rcwt: {len(data)} bytes, ffprobe rc={rc}, {mux}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
