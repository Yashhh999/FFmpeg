#!/usr/bin/env python3
"""Craft the APM fixtures used by tests/oracle_apm_vpk_gdv.rs.

libavformat/apm.c holds both the demuxer and the muxer, so the *_remux hex
references are produced by the real FFmpeg 9.1 muxer:

    ffmpeg -f apm -i <input> -c copy <output>

Run from this directory with ffmpeg/ffprobe 9.1 on PATH to regenerate:

    python gen_fixtures.py

Header: u16le 0x2000, u16le channels, u32le rate, u32le bitrate,
u16le block_align, u16le bits (4), u32le 80, then 80 bytes extradata
("vs12" at 0, sizes at 4/8, 28-byte state at 20, "DATA" at 76), then data.
"""
import pathlib
import shutil
import struct
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent


def le16(v):
    return struct.pack('<H', v & 0xFFFF)


def le32(v):
    return struct.pack('<I', v & 0xFFFFFFFF)


def payload(n, seed=0):
    return bytes(((seed + i) * 53 + 7) & 0xFF for i in range(n))


def apm(channels=1, rate=22050, block_align=8, bits=4, data=b'',
        has_saved=0, magic=b'vs12', data_tag=b'DATA'):
    b = bytearray()
    b += le16(0x2000)
    b += le16(channels)
    b += le32(rate)
    b += le32(rate * channels * 2)          # bitrate (ignored)
    b += le16(block_align)
    b += le16(bits)
    b += le32(80)
    ext = bytearray(80)
    ext[0:4] = magic
    ext[4:8] = le32(0)                       # file size
    ext[8:12] = le32(len(data))              # data size
    ext[12:16] = le32(0xFFFFFFFF)            # unk1
    ext[16:20] = le32(0)                     # unk2
    ext[20:24] = le32(has_saved)
    ext[24:28] = le32(0x1111)                # predictor_r
    ext[28:32] = le32(2)                     # step_index_r
    ext[32:36] = le32(0x2222)                # saved_r
    ext[36:40] = le32(0x3333)                # predictor_l
    ext[40:44] = le32(5)                     # step_index_l
    ext[44:48] = le32(0x4444)                # saved_l
    for i in range(7):
        ext[48 + i * 4:52 + i * 4] = le32(0x100 + i)
    ext[76:80] = data_tag
    b += ext
    b += data
    return bytes(b)


CASES = {
    'apm_mono_basic': apm(channels=1, rate=22050, block_align=8,
                         data=payload(32, 1)),
    'apm_stereo_basic': apm(channels=2, rate=44100, block_align=16,
                           data=payload(64, 2)),
    'apm_partial': apm(channels=1, rate=22050, block_align=8,
                       data=payload(10, 10)),
    'apm_multi_packet': apm(channels=1, rate=22050, block_align=8,
                           data=payload(4100, 11)),
    # Header succeeds (time base stays 0/1) but the decoder rejects rate 0,
    # so ffprobe exits 1 in avformat_find_stream_info.
    'apm_rate0': apm(channels=1, rate=0, block_align=8, data=payload(16, 9)),
    # Saved samples are unsupported: AVERROR_PATCHWELCOME.
    'apm_saved': apm(channels=1, rate=22050, block_align=8,
                    data=payload(16, 3), has_saved=1),
    'apm_bad_magic': apm(channels=1, rate=22050, block_align=8,
                        data=payload(16, 4), magic=b'vs13'),
    'apm_bad_data_tag': apm(channels=1, rate=22050, block_align=8,
                           data=payload(16, 5), data_tag=b'DATB'),
    'apm_bits8': apm(channels=1, rate=22050, block_align=8,
                    data=payload(16, 6), bits=8),
    'apm_ch0': apm(channels=0, rate=22050, block_align=8, data=payload(16, 7)),
    'apm_ch3': apm(channels=3, rate=22050, block_align=8, data=payload(16, 8)),
    # 60 bytes: the 80-byte extradata read is short -> INVALIDDATA.
    'apm_trunc_extradata': apm(channels=1, rate=22050, block_align=8)[:60],
    'apm_empty': b'',
}

MUX_CASES = ['apm_mono_basic', 'apm_stereo_basic', 'apm_multi_packet']


def capture(path, fmt):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-f", fmt, path.name]
    r = subprocess.run(args, cwd=path.parent, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def write_hex(path, data):
    text = "\n".join(
        " ".join(f"{b:02x}" for b in data[i:i + 32])
        for i in range(0, len(data), 32)
    )
    path.write_text(text + ("\n" if text else ""), newline="\n")


def main():
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="apm_fix_"))
    try:
        for name, data in CASES.items():
            binpath = tmp / f"{name}.apm"
            binpath.write_bytes(data)
            write_hex(HERE / f"{name}.apm.hex", data)
            ref = capture(binpath, "apm")
            (HERE / f"{name}.ffprobe.txt").write_text(ref, newline="\n")
            rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
            print(f"{name}.apm: {len(data)} bytes, ffprobe rc={rc}")
        for name in MUX_CASES:
            src = tmp / f"{name}.apm"
            dst = tmp / f"{name}_remux.apm"
            args = ["ffmpeg", "-v", "error", "-y", "-f", "apm", "-i",
                    str(src), "-c", "copy", str(dst)]
            r = subprocess.run(args, capture_output=True)
            if r.returncode != 0:
                raise SystemExit(f"ffmpeg remux {name} failed: "
                                 f"{r.stderr.decode('utf-8', 'replace')}")
            write_hex(HERE / f"{name}_remux.apm.hex", dst.read_bytes())
            print(f"{name}_remux.apm: {dst.stat().st_size} bytes")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
