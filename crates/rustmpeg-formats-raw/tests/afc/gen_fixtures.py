#!/usr/bin/env python3
"""Assemble the AFC fixtures used by tests/oracle_ircam_afc_ads.rs.

AFC has no probe in libavformat/afc.c, so ffprobe is invoked with `-f afc`.
The 32-byte header is

    [0..4)   data end offset (data_end = value + 32)
    [4..8)   stream duration in samples
    [8..10)  sample rate
    [10..32) skipped

followed by ADPCM data. Packets are av_get_packet reads of at most 18*128
bytes, limited by data_end.

Run this from tests/afc/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def payload(n, seed=0x77):
    return bytes((seed + 5 * i) & 0xFF for i in range(n))


def craft(data_end, duration, rate, nbytes, seed=0x77):
    h = struct.pack(">IIH", data_end & 0xFFFFFFFF, duration & 0xFFFFFFFF,
                    rate & 0xFFFF)
    h += bytes(22)
    return h + payload(nbytes, seed)


FIXTURES = {
    # 3 packets: 2304, 2304, 392 then EOF
    "afc_basic": craft(5000, 1000, 44100, 5000),
    # exactly two full packets; EOF on the next call (tell == data_end)
    "afc_exact": craft(4608, 2000, 22050, 4608),
    # data_end past EOF: one short (CORRUPT) packet, then AVERROR_EOF
    "afc_past_eof": craft(10000, 3000, 48000, 1000),
    # data_end == header end: immediate EOF
    "afc_empty": craft(0, 0, 44100, 0),
    # sample rate 0: avpriv_set_pts_info keeps 0/1, packets still read
    "afc_rate0": craft(10, 10, 0, 10),
    # header only
    "afc_hdr_only": craft(100, 10, 44100, 0),
    # truncated header: zero fields, immediate EOF
    "afc_short": b"\x00\x00\x00",
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-f", "afc", "-show_format",
            "-show_streams", "-show_packets", "-show_data_hash", "md5",
            path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.afc"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.afc.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.afc.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.afc: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
