#!/usr/bin/env python3
"""Generate the PMP fixtures used by tests/oracle_alp_sdns_pmp.rs.

Files are crafted from the header logic of libavformat/pmpdec.c
(FFmpeg 9.1), little-endian:

    [0..4)   "pmpm"                     (probe: native u32 == "pmpm")
    [4..8)   version                   (probe: == 1)
    [8..12)  video codec: 0 MPEG-4, 1 H.264
    [12..16) index count
    [16..20) width
    [20..24) height
    [24..28) video time base numerator
    [28..32) video time base denominator
    [32..36) audio codec: 0 MP3, 1 AAC
    [36..38) stream count - 1
    [38..48) skipped
    [48..52) audio sample rate
    [52..56) audio channel count - 1
    [56..)   index: u32, bit 0 = keyframe, size = value >> 1

Packet blocks: u8 audio_packets, 8 skipped bytes, 1 + (streams-1) *
audio_packets u32 sizes, then the sub-packet payloads.

No PMP muxer exists in FFmpeg 9.1.

Run this from tests/pmp/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
FORCED = {"pmp_bad_magic", "pmp_version2"}


def payload(n, seed=0x22):
    return bytes((seed + 7 * i) & 0xFF for i in range(n))


def le16(v):
    return struct.pack("<H", v & 0xFFFF)


def le32(v):
    return struct.pack("<I", v & 0xFFFFFFFF)


def block(sizes, payloads, audio_packets=None):
    if audio_packets is None:
        audio_packets = max(len(payloads) - 1, 1)
    out = bytes([audio_packets]) + bytes(8)
    for s in sizes:
        out += le32(s)
    for p in payloads:
        out += p
    return out


def pmp(blocks, index_sizes=None, vcodec=0, acodec=0, index_cnt=None, w=320,
        h=240, tb=(1, 25), nstreams=2, srate=44100, channels=1,
        magic=b"pmpm", version=1, index_words=None, trailing=b""):
    if index_cnt is None:
        index_cnt = len(blocks)
    if index_words is None:
        if index_sizes is None:
            index_sizes = [len(b) for b in blocks]
        index_words = [(s << 1) | (1 if i % 2 == 0 else 0)
                       for i, s in enumerate(index_sizes)]
    hdr = magic + le32(version)
    hdr += le32(vcodec) + le32(index_cnt) + le32(w) + le32(h)
    hdr += le32(tb[0]) + le32(tb[1])
    hdr += le32(acodec) + le16(nstreams - 1) + bytes(10)
    hdr += le32(srate) + le32(channels - 1)
    for word in index_words:
        hdr += le32(word)
    return hdr + b"".join(blocks) + trailing


V1 = payload(40)
A1 = payload(20, 0x44)
A2 = payload(21, 0x66)

FIXTURES = {
    "pmp_mpeg4_mp3": pmp(
        [block([64, 32, 33], [payload(64), payload(32, 0x44), payload(33, 0x66)], 2)]),
    "pmp_3streams": pmp(
        [block([40, 20, 21], [payload(40), payload(20, 0x44), payload(21, 0x66)], 1)],
        nstreams=3),
    "pmp_unsupported_codecs": pmp(
        [block([30, 20], [payload(30), payload(20, 0x44)], 1)],
        vcodec=2, acodec=2),
    "pmp_zero_timebase": pmp(
        [block([30, 20], [payload(30), payload(20, 0x44)], 1)], tb=(1, 0)),
    "pmp_packet_too_small": pmp([], index_cnt=1, index_words=[(10 << 1) | 1]),
    "pmp_first_beyond": pmp([], index_cnt=1, index_words=[(1000 << 1) | 1]),
    "pmp_index_eof": pmp([], index_cnt=2, index_words=[(30 << 1) | 1]),
    "pmp_no_audio": pmp([block([30, 20], [payload(30), payload(20, 0x44)], 0)]),
    "pmp_bad_magic": pmp(
        [block([30, 20], [payload(30), payload(20, 0x44)], 1)], magic=b"pmpX"),
    "pmp_version2": pmp(
        [block([30, 20], [payload(30), payload(20, 0x44)], 1)], version=2),
    "pmp_trunc_payload": pmp(
        [block([10, 20, 30], [payload(10), payload(10, 0x44)], 1)]),
    "pmp_trailing_zero": pmp(
        [block([30, 20], [payload(30), payload(20, 0x44)], 1)], trailing=b"\x00"),
}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
    if force:
        args += ["-f", "pmp"]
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


def payload_md5(path, fmt):
    import hashlib
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", fmt,
                        "-i", path.name, "-map", "0", "-c", "copy", "-f", "data", "-"],
                       cwd=HERE, capture_output=True)
    return hashlib.md5(r.stdout).hexdigest(), len(r.stdout)


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.pmp"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.pmp.hex").write_text(hextext + "\n")
        ref = capture(path, name in FORCED)
        (HERE / f"{name}.pmp.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        npkt = ref.count("[PACKET]")
        extra = ""
        if rc == "0" and npkt:
            md5, n = payload_md5(path, "pmp")
            extra = f", payload_md5={md5} ({n} bytes)"
        print(f"{name}.pmp: {len(data)} bytes, force={name in FORCED}, "
              f"ffprobe rc={rc}, packets={npkt}{extra}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
