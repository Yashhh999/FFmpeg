#!/usr/bin/env python3
"""Assemble the QCP fixtures used by tests/oracle_qcp.rs.

Files are crafted from libavformat/qcp.c (FFmpeg 9.1) + RFC 3625:

    "RIFF" u32le riff_size "QLCM" "fmt " u32le fmt_size
    u8 major, u8 minor
    16-byte codec GUID
    u16le codec_version
    char codec_name[80]
    u16le bit_rate
    u16le packet_size        (0 = variable rate)
    u16le block_size
    u16le sample_rate
    u16le sample_size
    u32le nb_rates
    {u8 size, u8 mode}[nb_rates] + zero padding to 8 entries + 20 reserved
    ["vrat" u32le 8, u32le var_rate_flag, u32le size_in_packets]
    ["data" u32le data_size, payload ...]
    (chunks may repeat; odd positions are padded with one byte)

The demuxer reads one packet per mode byte: fixed `packet_size` when the
fmt chunk declares it, else `rates_per_mode[mode]` (a `vrat` chunk with a
nonzero flag clears packet_size). Rates are TOC-inclusive here (the mode
byte counts as part of the packet).

The ffprobe references are real ffprobe 9.1 output. There is no QCP muxer
in FFmpeg 9.1, so the fixtures are the oracle inputs.

Run this from tests/qcp/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess

HERE = pathlib.Path(__file__).resolve().parent

QCELP_13K = bytes([0x41]) + bytes([
    0x6D, 0x7F, 0x5E, 0x15, 0xB1, 0xD0, 0x11, 0xBA,
    0x91, 0x00, 0x80, 0x5F, 0xB4, 0xB9, 0x7E,
])
EVRC = bytes([0x8D, 0xD4, 0x89, 0xE6, 0x76, 0x90, 0xB5, 0x46,
              0x91, 0xEF, 0x73, 0x6A, 0x51, 0x00, 0xCE, 0xB4])
SMV = bytes([0x75, 0x2B, 0x7C, 0x8D, 0x97, 0xA7, 0x49, 0xED,
             0x98, 0x5E, 0xD5, 0x3C, 0x8C, 0xC7, 0x5F, 0x84])
FOURGV = bytes([0xCA, 0x29, 0xFD, 0x3C, 0x53, 0xF6, 0xF5, 0x4E,
                0x90, 0xE9, 0xF4, 0x23, 0x6D, 0x59, 0x9B, 0x61])

UNKNOWN_GUID = bytes(range(16))


def fmt_chunk(guid, bit_rate=12200, packet_size=35, block_size=35,
              sample_rate=8000, sample_size=16, rates=((34, 0), (10, 1)),
              major=1, minor=0):
    body = bytes([major, minor]) + guid
    body += struct.pack("<H", 0x0001)              # codec version
    body += b"QCELP 13K".ljust(80, b"\0")          # codec name
    body += struct.pack("<HHHH", bit_rate, packet_size, block_size, sample_rate)
    body += struct.pack("<H", sample_size)
    body += struct.pack("<I", len(rates))
    table = b"".join(bytes([size, mode]) for size, mode in rates)
    body += table.ljust(16, b"\0") + bytes(20)
    return b"fmt " + struct.pack("<I", len(body)) + body


def data_chunk(payload):
    return b"data" + struct.pack("<I", len(payload)) + payload


def vrat_chunk(flag, size_in_packets=0):
    return b"vrat" + struct.pack("<III", 8, flag, size_in_packets)


def riff(chunks):
    body = b"QLCM"
    for chunk in chunks:
        body += chunk
        if len(chunk) & 1:
            body += b"\0"  # RIFF padding
    return b"RIFF" + struct.pack("<I", len(body)) + body


def write_hex(name, data):
    (HERE / name).write_text(" ".join(f"{b:02x}" for b in data) + "\n")


def ffprobe_reference(name, data):
    file_name = name.replace(".hex", "")
    path = HERE / file_name
    path.write_bytes(data)
    cmd = ["ffprobe", "-hide_banner", "-show_packets", "-show_streams",
           "-show_format", file_name]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    text = r.stdout
    if r.stderr:
        text += "[stderr]\n" + r.stderr
    text += f"[rc={r.returncode}]\n"
    (HERE / (name.replace(".hex", ".ffprobe.txt"))).write_text(text)
    path.unlink()


def main():
    fixtures = {}

    # Fixed packet size: every packet is mode byte + 34 bytes.
    pkt = bytes([0x02]) + bytes(range(1, 35))
    fixtures["qcp_fixed.qcp.hex"] = riff([
        fmt_chunk(QCELP_13K, packet_size=35, rates=((34, 0),)),
        data_chunk(pkt * 3),
    ])

    # Variable rate through the rate-map-table (packet_size = 0 in fmt).
    v = bytes([0x00]) + bytes(range(10)) + bytes([0x01]) + bytes(range(20))
    fixtures["qcp_var.qcp.hex"] = riff([
        fmt_chunk(QCELP_13K, packet_size=0, rates=((10, 0), (20, 1))),
        data_chunk(v * 2),
    ])

    # vrat chunk with a nonzero flag clears a nonzero packet_size.
    fixtures["qcp_vrat.qcp.hex"] = riff([
        fmt_chunk(QCELP_13K, packet_size=35, rates=((10, 0), (20, 1))),
        vrat_chunk(1),
        data_chunk(bytes([0x00]) + bytes(range(10))),
    ])

    # vrat chunk with a zero flag keeps the fixed packet size.
    fixtures["qcp_vrat0.qcp.hex"] = riff([
        fmt_chunk(QCELP_13K, packet_size=35, rates=((10, 0),)),
        vrat_chunk(0),
        data_chunk(bytes([0x02]) + bytes(range(1, 35))),
    ])

    # Unknown mode in variable-rate mode: the byte is skipped (data_size--).
    fixtures["qcp_bad_mode.qcp.hex"] = riff([
        fmt_chunk(QCELP_13K, packet_size=0, rates=((10, 0),)),
        data_chunk(bytes([0x09, 0x00]) + bytes(range(10))),
    ])

    # Data chunk shorter than one packet: pkt_size = data_size - 1.
    fixtures["qcp_small_data.qcp.hex"] = riff([
        fmt_chunk(QCELP_13K, packet_size=35, rates=((34, 0),)),
        data_chunk(bytes([0x02, 0xAA, 0xBB])),
    ])

    # Odd payload => one padding byte before the next chunk tag.
    fixtures["qcp_padding.qcp.hex"] = riff([
        fmt_chunk(QCELP_13K, packet_size=0, rates=((10, 0),)),
        data_chunk(bytes([0x00]) + bytes(10) + bytes([0x00]) + bytes(9)),
        vrat_chunk(1),
        data_chunk(bytes([0x00]) + bytes(10)),
    ])

    # Other GUIDs map to their codec ids.
    fixtures["qcp_evrc.qcp.hex"] = riff([
        fmt_chunk(EVRC, sample_rate=8000, rates=((34, 0),)),
        data_chunk(bytes([0x00]) + bytes(33)),
    ])
    fixtures["qcp_smv.qcp.hex"] = riff([
        fmt_chunk(SMV, sample_rate=8000, rates=((34, 0),)),
        data_chunk(bytes([0x00]) + bytes(33)),
    ])
    fixtures["qcp_4gv.qcp.hex"] = riff([
        fmt_chunk(FOURGV, sample_rate=8000, rates=((34, 0),)),
        data_chunk(bytes([0x00]) + bytes(33)),
    ])

    # Error cases.
    fixtures["qcp_unknown_guid.qcp.hex"] = riff([
        fmt_chunk(UNKNOWN_GUID),
        data_chunk(bytes(35)),
    ])
    fixtures["qcp_trunc_fmt.qcp.hex"] = riff([
        b"fmt " + struct.pack("<I", 150) + bytes(40),
    ])
    fixtures["qcp_short_guid.qcp.hex"] = riff([
        b"fmt " + struct.pack("<I", 150) + bytes(10),
    ])
    fixtures["qcp_empty.qcp.hex"] = riff([])
    fixtures["qcp_probe_bad.qcp.hex"] = b"RIFF" + struct.pack("<I", 8) + b"WAVEfmt " + bytes(16)

    for name, data in fixtures.items():
        write_hex(name, data)
        ffprobe_reference(name, data)


if __name__ == "__main__":
    main()
