#!/usr/bin/env python3
"""Assemble the IRCAM fixtures used by tests/oracle_ircam_afc_ads.rs.

Files are crafted from the header logic of libavformat/ircamdec.c
(1024-byte header: u32 magic, then sample rate as an IEEE-754 float,
channels and codec tag in the endianness selected by the magic):

    0x64A30100 0x64A30300 0x0002A364  -> big endian fields
    0x64A30200 0x64A30400 0x0001A364 0x0003A364 -> little endian fields

(tags from libavformat/ircam.c). Since FFmpeg has an IRCAM muxer, the script
also captures `ffmpeg -f ircam -i <file> -c copy -f ircam` for fixtures whose
codec is supported by the little-endian tag table; the Rust muxer must output
those bytes exactly.

Run this from tests/ircam/ with ffmpeg/ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

# ff_codec_ircam_le_tags / ff_codec_ircam_be_tags (ircam.c)
LE_TAGS = {
    "pcm_alaw": 0x10001,
    "pcm_f32le": 0x00004,
    "pcm_f64le": 0x00008,
    "pcm_mulaw": 0x20001,
    "pcm_s16le": 0x00002,
    "pcm_s24le": 0x00003,
    "pcm_s32le": 0x40004,
    "pcm_s8": 0x00001,
}
BE_TAGS = {
    "pcm_alaw": 0x10001,
    "pcm_f32be": 0x00004,
    "pcm_f64be": 0x00008,
    "pcm_mulaw": 0x20001,
    "pcm_s16be": 0x00002,
    "pcm_s24be": 0x00003,
    "pcm_s32be": 0x40004,
    "pcm_s8": 0x00001,
}


def payload(n, seed=0x33):
    return bytes((seed + 7 * i) & 0xFF for i in range(n))


def header(magic, rate, channels, tag, le, pad=1008):
    h = bytearray(struct.pack("<I", magic))
    if le:
        h += struct.pack("<f", float(rate))
        h += struct.pack("<I", channels)
        h += struct.pack("<I", tag)
    else:
        h += struct.pack(">f", float(rate))
        h += struct.pack(">I", channels)
        h += struct.pack(">I", tag)
    h += bytes(pad)
    return bytes(h)


def craft(magic, rate, channels, tag, le, nbytes, seed=0x33):
    return header(magic, rate, channels, tag, le) + payload(nbytes, seed)


FIXTURES = {
    # canonical little-endian header (the muxer's own output layout)
    "ircam_le_s16_mono": craft(0x0001A364, 44100, 1, LE_TAGS["pcm_s16le"], True, 5000),
    # alternate LE magic: the muxer normalizes it back to 0x0001A364
    "ircam_le_s16_stereo_alt": craft(0x64A30200, 48000, 2, LE_TAGS["pcm_s16le"], True, 4096),
    "ircam_le_f32": craft(0x64A30400, 32000, 2, LE_TAGS["pcm_f32le"], True, 4000),
    "ircam_le_alaw": craft(0x0003A364, 8000, 1, LE_TAGS["pcm_alaw"], True, 1000),
    "ircam_le_s24": craft(0x64A30200, 22050, 1, LE_TAGS["pcm_s24le"], True, 3000),
    # big-endian header variants
    "ircam_be_s16": craft(0x0002A364, 44100, 2, BE_TAGS["pcm_s16be"], False, 5000),
    "ircam_be_f64": craft(0x64A30300, 48000, 1, BE_TAGS["pcm_f64be"], False, 2000),
    "ircam_be_alaw": craft(0x64A30100, 8000, 1, BE_TAGS["pcm_alaw"], False, 777),
    # first probe alternative does not require the words at 4/8 (A || B && C && D)
    "ircam_probe_first_no_words": struct.pack("<I", 0x0002A364),
    # second probe alternative requires them
    "ircam_probe_second_no_words": struct.pack("<I", 0x64A30200),
    # unknown magic: read_header returns AVERROR_INVALIDDATA
    "ircam_bad_magic": craft(0x12345678, 44100, 1, LE_TAGS["pcm_s16le"], True, 64),
    "ircam_rate0": craft(0x0001A364, 0, 1, LE_TAGS["pcm_s16le"], True, 64),
    "ircam_chan0": craft(0x0001A364, 44100, 0, LE_TAGS["pcm_s16le"], True, 64),
    # nb_channels > FF_SANE_NB_CHANNELS -> AVERROR(ENOSYS)
    "ircam_chan513": craft(0x0001A364, 44100, 513, LE_TAGS["pcm_s16le"], True, 64),
    "ircam_unknown_tag": craft(0x0001A364, 44100, 1, 0x9999, True, 64),
    # valid header, no payload
    "ircam_hdr_only": craft(0x0001A364, 44100, 1, LE_TAGS["pcm_s16le"], True, 0),
    # truncated header: magic ok, everything else reads as zero -> rate 0
    "ircam_short": struct.pack("<I", 0x0001A364),
    # tag only in the other endianness table -> read_header ok, muxer rejects
    "ircam_be_s16_no_mux": craft(0x0002A364, 44100, 1, BE_TAGS["pcm_s16be"], False, 128),
}

REMUX = ["ircam_le_s16_mono", "ircam_le_s16_stereo_alt", "ircam_le_f32",
         "ircam_le_alaw", "ircam_le_s24"]


def capture_probe(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if force:
        args += ["-f", "ircam"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def capture_remux(path):
    out = path.with_suffix(".remux.sf")
    if out.exists():
        out.unlink()
    args = ["ffmpeg", "-hide_banner", "-v", "error", "-f", "ircam",
            "-i", path.name, "-c", "copy", "-f", "ircam", "-y", out.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "replace"))
    data = out.read_bytes()
    out.unlink()
    return data


def main():
    # Names whose probe cannot identify the file, so ffprobe is forced.
    forced = {"ircam_bad_magic", "ircam_probe_second_no_words"}
    for name, data in FIXTURES.items():
        force = name in forced
        path = HERE / f"{name}.sf"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.sf.hex").write_text(hextext + "\n")
        ref = capture_probe(path, force or name.startswith("ircam_probe_"))
        (HERE / f"{name}.sf.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        extra = ""
        if name in REMUX:
            remux = capture_remux(path)
            (HERE / f"{name}.remux.sf.hex").write_text("\n".join(
                " ".join(f"{b:02x}" for b in remux[i:i + 32])
                for i in range(0, len(remux), 32)) + "\n")
            extra = f", remux {len(remux)} bytes"
        print(f"{name}.sf: {len(data)} bytes, force={force}, ffprobe rc={rc}{extra}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
