#!/usr/bin/env python3
"""Build the MCA fixtures used by tests/oracle_pp_bnk_mca_lrc.rs.

mca has no FFmpeg muxer, so every fixture is crafted from the C header logic
(libavformat/mca.c). Run from tests/mca/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py

Every fixture is written as <name>.mca.hex (committed embedded input) and
<name>.mca.ffprobe.txt (committed oracle output captured with
-show_format -show_streams -show_packets -show_data_hash md5 -f mca).
"""
import pathlib
import struct
import subprocess

HERE = pathlib.Path(__file__).resolve().parent


def mca_header(version, ch, block_size, nb_samples, rate, loop_start, loop_end,
               header_size, data_size, nb_metadata=0):
    return (b"MADP" + struct.pack("<H", version) + b"\0\0"
            + bytes([ch]) + b"\0"
            + struct.pack("<H", block_size)
            + struct.pack("<I", nb_samples)
            + struct.pack("<I", rate)
            + struct.pack("<I", loop_start)
            + struct.pack("<I", loop_end)
            + struct.pack("<I", header_size)
            + struct.pack("<I", data_size)
            + struct.pack("<I", 0)
            + struct.pack("<H", nb_metadata) + b"\0\0")


def make_v5(ch=1, block_size=8, nb_samples=42, rate=32000, loop=(0, 42), data=b"",
            header_size=0x100, nb_metadata=0, data_start=0x200,
            patch_data_start=None):
    h = mca_header(5, ch, block_size, nb_samples, rate, loop[0], loop[1],
                   header_size, len(data), nb_metadata)
    buf = bytearray(b"\0" * data_start)
    buf[:len(h)] = h
    data_offset = header_size - 0x30 * ch - 4
    ds = data_start if patch_data_start is None else patch_data_start
    buf[data_offset:data_offset + 4] = struct.pack("<I", ds)
    coef_offset = (header_size - 0x30 * ch) & 0xFFFFFFFF
    for c in range(ch):
        off = coef_offset + 0x30 * c
        buf[off:off + 32] = bytes(range(32))
    buf += data
    return bytes(buf)


def make_v3v4(version, ch=1, block_size=8, nb_samples=42, rate=32000, loop=(0, 42),
              data=b"", header_size=0x100):
    h = mca_header(version, ch, block_size, nb_samples, rate, loop[0], loop[1],
                   header_size, len(data))
    buf = bytearray(b"\0" * header_size)
    buf[:len(h)] = h
    # version <= 4: data_start = file_size - data_size -> data right after
    # the header when data_size is set correctly.
    ds = header_size
    coef_offset = ds - 0x30 * ch
    for c in range(ch):
        off = coef_offset + 0x30 * c
        buf[off:off + 32] = bytes(range(32))
    buf += data
    return bytes(buf)


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5", "-f", "mca", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    dsp = bytes((i * 13) & 0xFF for i in range(3 * 8))
    dsp2 = bytes((i * 7 + 3) & 0xFF for i in range(3 * 8 * 2))
    fixtures = {}
    fixtures["v5_basic"] = make_v5(data=dsp)
    fixtures["v3_basic"] = make_v3v4(3, data=dsp)
    fixtures["v4_basic"] = make_v3v4(4, data=dsp)
    fixtures["v5_stereo"] = make_v5(ch=2, data=dsp2, data_start=0x300)
    fixtures["v5_meta"] = make_v5(nb_metadata=1, data=dsp)
    # data_start field lies past EOF: recovered as file_size - data_offset.
    # Lay the payload out at exactly that recovered offset so packets remain
    # consistent (data_offset = 0x100 - 0x34 = 0xCC, file_size = 0x300).
    rec = bytearray(make_v5(data=b"", header_size=0x100,
                            patch_data_start=0xFFFFFFF0))
    rec += b"\0" * (0x300 - len(rec))
    payload_at = 0x300 - (0x100 - 0x34)
    rec[payload_at:payload_at + len(dsp)] = dsp
    rec[0x20:0x24] = struct.pack("<I", len(dsp))  # data_size
    fixtures["v5_recover"] = bytes(rec)
    # Last block truncated: av_get_packet keeps the short read, CORRUPT stays.
    fixtures["v5_partial_block"] = make_v5(data=dsp[:20])
    # Header only: block_count says 3 but no payload follows.
    fixtures["v5_no_data"] = make_v5(data=b"")
    # More payload than block_count * block_size: extra bytes are ignored.
    fixtures["v5_extra_data"] = make_v5(data=dsp + bytes(50))
    fixtures["v5_block0"] = make_v5(block_size=0, data=dsp)
    fixtures["v5_ch0"] = make_v5(ch=0, data=dsp)
    fixtures["v5_rate0"] = make_v5(rate=0, data=dsp)
    fixtures["v5_loop_bad"] = make_v5(loop=(10, 5), data=dsp)
    fixtures["v5_samples_small"] = make_v5(nb_samples=13, data=dsp)
    fixtures["v6_version"] = make_v5(data=dsp)
    fixtures["v6_version"] = fixtures["v6_version"][:4] + struct.pack("<H", 6) + fixtures["v6_version"][6:]
    # header_size smaller than 0x30*ch+4: patched into a valid file.
    hs = bytearray(make_v5(data=dsp))
    hs[0x1c:0x20] = struct.pack("<I", 0x20)
    fixtures["v5_hdr_small"] = bytes(hs)
    fixtures["v5_coef_bad"] = make_v5(nb_metadata=0xFFFF, data=dsp)
    # data_start + data_size > file_size and header_size + data_size too:
    # nothing can recover the offset (header_size 0x220 > 0x200 + payload).
    unrec = bytearray(make_v5(data=dsp, header_size=0x220,
                              patch_data_start=0xFFFFFFF0))
    fixtures["v5_unrecoverable"] = bytes(unrec)
    fixtures["empty"] = b""

    for name, data in fixtures.items():
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.mca.hex").write_text(hextext + "\n")
        binpath = HERE / f"{name}.mca"
        binpath.write_bytes(data)
        ref = capture(binpath)
        (HERE / f"{name}.mca.ffprobe.txt").write_text(ref, newline="\n")
        binpath.unlink()
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.mca: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
