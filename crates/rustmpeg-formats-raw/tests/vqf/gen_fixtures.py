#!/usr/bin/env python3
"""Craft the VQF fixtures used by tests/oracle_misc_demuxers2.rs.

There is no VQF muxer in FFmpeg 9.1 and the FATE suite has no VQF sample, so
the files are built from the header logic of libavformat/vqf.c:

    "TWIN" + 8-byte version + u32be header size
    chunks: u32le tag + u32be length + payload
    "DATA" tag followed by the TwinVQ bitstream

The COMM chunk stores (channels-1, bitrate kb/s per channel, rate flag) as
big-endian u32. Run this from tests/vqf/ to (re)write the committed
*.vqf.hex inputs; the matching *.ffprobe.txt references are captured
separately with:

  ffprobe -f vqf -show_format -show_streams -show_packets <file>.vqf
"""
import struct


def rb32(v):
    return struct.pack('>I', v & 0xFFFFFFFF)


def chunk(tag, payload):
    return tag + rb32(len(payload)) + payload


def comm(channels, bitrate, rate_flag, extra=b''):
    # channels field is stored as (channels - 1)
    return rb32(channels - 1) + rb32(bitrate) + rb32(rate_flag) + extra


def header(chunks, hsize=None, version=b'97012000', magic=b'TWIN'):
    body = b''.join(chunks)
    if hsize is None:
        hsize = len(body) + 8  # room for the DATA tag+len
    return magic + version + rb32(hsize) + body


def payload(n, seed=0):
    return bytes(((seed + i) * 73 + 29) & 0xFF for i in range(n))


CASES = {}

# --- valid streams -------------------------------------------------------
CASES['vqf_stereo_44k'] = header([chunk(b'COMM', comm(2, 80, 44))]) + b'DATA' + payload(2000, 1)
# COMM longer than 12: the extra bytes are skipped, extradata is the first 12.
CASES['vqf_comm_extra'] = header([chunk(b'COMM', comm(1, 24, 22, b'\xde\xad\xbe\xef'))]) + b'DATA' + payload(300, 26)
CASES['vqf_mono_22k'] = header([chunk(b'COMM', comm(1, 24, 22))]) + b'DATA' + payload(1500, 2)
CASES['vqf_mono_11k'] = header([chunk(b'COMM', comm(1, 10, 11))]) + b'DATA' + payload(700, 3)
CASES['vqf_rate16'] = header([chunk(b'COMM', comm(1, 16, 16))]) + b'DATA' + payload(1400, 4)
CASES['vqf_rate8'] = header([chunk(b'COMM', comm(1, 8, 8))]) + b'DATA' + payload(600, 5)
CASES['vqf_rate32'] = header([chunk(b'COMM', comm(1, 32, 32))]) + b'DATA' + payload(800, 6)

# metadata chunks before COMM / DATA
meta = (
    chunk(b'NAME', b'My Song')
    + chunk(b'AUTH', b'Someone')
    + chunk(b'(c) ', b'2026')
    + chunk(b'GENR', b'Test')
    + chunk(b'DSIZ', rb32(123456))
)
CASES['vqf_metadata'] = header([meta, chunk(b'COMM', comm(2, 80, 44))]) + b'DATA' + payload(300, 7)

# reserved chunks are skipped
CASES['vqf_reserved'] = header([
    chunk(b'YEAR', b'1999'),
    chunk(b'ENCD', b'20260101'),
    chunk(b'EXTR', b'\x00' * 6),
    chunk(b'_YMH', b'x'),
    chunk(b'_NTT', b'y'),
    chunk(b'_ID3', b'z'),
    chunk(b'COMM', comm(1, 24, 22)),
]) + b'DATA' + payload(400, 8)

# metadata length longer than remaining header -> FFMIN truncation
CASES['vqf_meta_trunc'] = header([chunk(b'COMM', comm(1, 24, 22)), b'NAME' + rb32(100) + b'abcd'], hsize=32) + payload(200, 9)

# no DATA chunk, header_size exhausts
CASES['vqf_no_data'] = header([chunk(b'COMM', comm(1, 24, 22))], hsize=8) + payload(100, 10)

# header only, no payload
CASES['vqf_hdr_only'] = header([chunk(b'COMM', comm(1, 24, 22))]) + b'DATA'

# short payload: packet read fails with INVALIDDATA after a partial packet
CASES['vqf_packet_short'] = header([chunk(b'COMM', comm(1, 24, 22))]) + b'DATA' + payload(100, 11)

# exact one packet (frame_bit_len=1114 -> 141 bytes + 2)
CASES['vqf_one_packet'] = header([chunk(b'COMM', comm(1, 24, 22))]) + b'DATA' + payload(141, 12)

# --- invalid ------------------------------------------------------------
CASES['vqf_no_comm'] = header([chunk(b'NAME', b'x')]) + b'DATA' + payload(50, 13)
CASES['vqf_comm_short'] = header([chunk(b'COMM', rb32(0) + rb32(24))]) + b'DATA' + payload(50, 14)
CASES['vqf_comm_trunc'] = b'TWIN97012000' + rb32(20) + b'COMM' + rb32(12) + b'\x00\x01\x02'
CASES['vqf_channels0'] = header([chunk(b'COMM', comm(0, 24, 22))]) + b'DATA' + payload(50, 15)
CASES['vqf_channels3'] = header([chunk(b'COMM', comm(3, 24, 22))]) + b'DATA' + payload(50, 16)
CASES['vqf_rate_bad'] = header([chunk(b'COMM', comm(1, 24, 5))]) + b'DATA' + payload(50, 17)
CASES['vqf_rate47'] = header([chunk(b'COMM', comm(1, 24, 47))]) + b'DATA' + payload(50, 18)
CASES['vqf_bitrate_low'] = header([chunk(b'COMM', comm(1, 7, 22))]) + b'DATA' + payload(50, 19)
CASES['vqf_bitrate_high'] = header([chunk(b'COMM', comm(1, 49, 22))]) + b'DATA' + payload(50, 20)
CASES['vqf_mode_bad'] = header([chunk(b'COMM', comm(1, 32, 44))]) + b'DATA' + payload(50, 21)
CASES['vqf_neg_hsize'] = b'TWIN97012000' + rb32(0x80000000) + b'COMM' + rb32(12) + comm(1, 24, 22) + b'DATA'
CASES['vqf_big_len'] = b'TWIN97012000' + rb32(0x100) + b'NAME' + rb32(0x40000000) + payload(20, 22)
CASES['vqf_hsize_small'] = b'TWIN97012000' + rb32(4) + b'NAME' + rb32(1) + b'x' + b'DATA' + payload(50, 23)

# probe variants
CASES['vqf_probe_0522'] = b'TWIN00052200' + rb32(8) + b'DATA' + payload(30, 24)
CASES['vqf_probe_big'] = b'TWIN12345678' + rb32(0x01000008) + b'COMM' + rb32(12) + comm(1, 24, 22) + b'DATA' + payload(30, 25)


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    with open(name + '.vqf.hex', 'w', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    for name, data in CASES.items():
        write_hex(name, data)
