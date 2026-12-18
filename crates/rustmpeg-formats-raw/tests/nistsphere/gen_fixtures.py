#!/usr/bin/env python3
"""Assemble the NIST Sphere fixtures used by tests/oracle_g723_xa_nist.rs.

There is no NIST Sphere muxer in FFmpeg 9.1, so every file is crafted from
the header logic of libavformat/nistspheredec.c:

    NIST_1A\\n
    <header size, 8 digits>\\n
    key type value\\n   (repeated)
    end_head\\n
    <zero padding up to header size>
    <pcm payload>

The demuxer rejects `avio_tell >= header_size` when it reads a line, so the
header size must be strictly larger than the bytes consumed by end_head; the
gap is skipped before the payload.
Run this from tests/nistsphere/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

MAGIC = b"NIST_1A\n"
SIZE_LEN = 9  # "%8d\n"


def sph(fields, payload=b"", pad=4, hsize=None, end=True, magic=MAGIC,
        write_padding=True):
    body = b"".join(fields) + (b"end_head\n" if end else b"")
    consumed = len(magic) + SIZE_LEN + len(body)
    if hsize is None:
        hsize = consumed + pad
    line = b"%8d\n" % hsize
    assert len(line) == SIZE_LEN
    padding = b"\x00" * max(0, hsize - consumed) if write_padding else b""
    return magic + line + body + padding + payload


def payload(n, seed=0x33):
    return bytes((seed + 11 * i) & 0xFF for i in range(n))


PCM16_MONO = [
    b"sample_rate -i 16000\n",
    b"channel_count -i 1\n",
    b"sample_n_bytes -i 2\n",
    b"sample_byte_format -s 01\n",
    b"sample_count -i 16000\n",
]

FIXTURES = {
    "nist_pcm16_mono": sph(PCM16_MONO, payload(3200)),
    "nist_pcm16_stereo_be": sph(
        [
            b"sample_rate -i 8000\n",
            b"channel_count -i 2\n",
            b"sample_n_bytes -i 2\n",
            b"sample_byte_format -s 10\n",
        ],
        payload(1600),
    ),
    "nist_s8": sph(
        [
            b"sample_rate -i 8000\n",
            b"channel_count -i 1\n",
            b"sample_n_bytes -i 1\n",
            b"sample_sig_bits -i 8\n",
        ],
        payload(1000),
    ),
    "nist_s24": sph(
        [
            b"sample_rate -i 48000\n",
            b"channel_count -i 2\n",
            b"sample_n_bytes -i 3\n",
            b"sample_sig_bits -i 24\n",
        ],
        payload(900),
    ),
    "nist_s32": sph(
        [
            b"sample_rate -i 44100\n",
            b"channel_count -i 1\n",
            b"sample_n_bytes -i 4\n",
            b"sample_sig_bits -i 32\n",
        ],
        payload(800),
    ),
    # sample_sig_bits overrides sample_n_bytes for the codec choice
    "nist_sigbits_override": sph(
        [
            b"sample_rate -i 44100\n",
            b"channel_count -i 2\n",
            b"sample_n_bytes -i 3\n",
            b"sample_sig_bits -i 16\n",
        ],
        payload(900),
    ),
    "nist_alaw": sph(
        [
            b"sample_rate -i 8000\n",
            b"channel_count -i 1\n",
            b"sample_coding -s alaw\n",
            b"sample_sig_bits -i 8\n",
        ],
        payload(700),
    ),
    "nist_mulaw_coding": sph(
        [
            b"sample_rate -i 8000\n",
            b"channel_count -i 1\n",
            b"sample_coding -s ulaw\n",
            b"sample_sig_bits -i 8\n",
        ],
        payload(700),
    ),
    "nist_mulaw_format": sph(
        [
            b"sample_rate -i 8000\n",
            b"channel_count -i 1\n",
            b"sample_byte_format -s mu-law\n",
            b"sample_sig_bits -i 8\n",
        ],
        payload(700),
    ),
    # metadata: unknown keys are kept (duplicate key appends without separator)
    "nist_meta": sph(
        [
            b"sample_rate -i 16000\n",
            b"channel_count -i 1\n",
            b"sample_n_bytes -i 2\n",
            b"comment -s hello\n",
            b"artist -s me\n",
            b"comment -s world\n",
            b"onlykey\n",
            b"k " + b"t " + b"v\n",
        ],
        payload(320),
    ),
    "nist_shorten": sph(
        [
            b"sample_rate -i 16000\n",
            b"channel_count -i 1\n",
            b"sample_n_bytes -i 2\n",
            b"sample_sig_bits -i 16\n",
            b"sample_coding -s pcm,embedded-shorten\n",
        ],
        payload(640),
    ),
    "nist_unsupported_coding": sph(
        [
            b"sample_rate -i 16000\n",
            b"channel_count -i 1\n",
            b"sample_n_bytes -i 2\n",
            b"sample_sig_bits -i 16\n",
            b"sample_coding -s adpcm\n",
        ],
        payload(640),
    ),
    # no end_head: the loop drains to EOF
    "nist_no_end": sph(PCM16_MONO, payload(320), end=False),
    # end_head read at exactly header_size -> INVALIDDATA
    "nist_hsize_exact": sph(PCM16_MONO, payload(320), pad=0),
    # header size reached before end_head
    "nist_hsize_small": sph(PCM16_MONO, payload(320), hsize=20),
    # header-only file: header opens, no payload
    "nist_hdr_only": sph(PCM16_MONO),
    # invalid header values
    "nist_ch0": sph(
        [b"sample_rate -i 8000\n", b"channel_count -i 0\n", b"sample_n_bytes -i 2\n"],
        payload(64),
    ),
    "nist_ch_big": sph(
        [b"sample_rate -i 8000\n", b"channel_count -i 40000\n", b"sample_n_bytes -i 2\n"],
        payload(64),
    ),
    "nist_nbytes_big": sph(
        [b"sample_rate -i 8000\n", b"channel_count -i 1\n", b"sample_n_bytes -i 5000\n"],
        payload(64),
    ),
    "nist_sigbits0": sph(
        [b"sample_rate -i 8000\n", b"channel_count -i 1\n", b"sample_sig_bits -i 0\n"],
        payload(64),
    ),
    "nist_patchwelcome": sph(
        [
            b"sample_rate -i 8000\n",
            b"channel_count -i 1\n",
            b"sample_n_bytes -i 2\n",
            b"sample_byte_format -s 10x\n",
        ],
        payload(64),
    ),
    "nist_byte_format_1": sph(
        [
            b"sample_rate -i 8000\n",
            b"channel_count -i 1\n",
            b"sample_n_bytes -i 2\n",
            b"sample_byte_format -s 1\n",
        ],
        payload(64),
    ),
    # rate 0: avpriv_set_pts_info is ignored, time_base stays 1/90000
    "nist_rate0": sph(
        [
            b"sample_rate -i 0\n",
            b"channel_count -i 1\n",
            b"sample_n_bytes -i 2\n",
            b"sample_sig_bits -i 16\n",
        ],
        payload(320),
    ),
    # short magic: probe fails, -f nistsphere still opens the header
    "nist_probe_short": b"NIST_1A",
    # a lone line and no end_head, header size larger than the file
    "nist_eof_mid": MAGIC + b"%8d\n" % 100 + b"sample_rate -i 8000\n",
    # no sample_n_bytes / sample_sig_bits: codec NONE, block_align 0,
    # ff_pcm_read_packet then fails with AVERROR(EINVAL)
    "nist_no_bits": sph(
        [b"sample_rate -i 8000\n", b"channel_count -i 1\n"], payload(64)
    ),
    # header size far beyond the file: avio_skip seeks past EOF, no packet
    "nist_hsize_huge": sph(
        PCM16_MONO, payload(64), hsize=99_999_999, write_padding=False
    ),
    # header size reached by the empty line read at EOF (the C eof_reached
    # flag is not set yet after the size line, so the loop body still runs)
    "nist_hsize_pre_loop": MAGIC + b"%8d\n" % 5,
}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
    if force:
        args += ["-f", "nistsphere"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        force = name in {"nist_probe_short"}
        path = HERE / f"{name}.sph"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.sph.hex").write_text(hextext + "\n")
        ref = capture(path, force)
        (HERE / f"{name}.sph.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.sph: {len(data)} bytes, force={force}, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
