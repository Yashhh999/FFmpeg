#!/usr/bin/env python3
"""Build the SMJPEG fixtures used by tests/oracle_misc_demuxers2.rs.

SMJPEG has both a demuxer and a muxer in FFmpeg 9.1, so the "real" fixtures
are genuine ffmpeg 9.1 output (audio-only, video-only and A/V) and the
byte-exact muxer test replays their stream parameters, metadata and packets.
The remaining cases are crafted from the header logic of
libavformat/smjpegdec.c:

    magic "\\x00\\x0aSMJPEG" + u32be version + u32be duration (ms)
    chunks: u32le type + payload
      _TXT u32be len + "key = value"
      _SND u32be len(>=8) + u16be rate + u8 bits + u8 channels + u32le tag
      _VID u32be len(>=12) + u32be nb_frames + u16be w + u16be h + u32le tag
      HEND
    packets: u32le type + payload
      sndD/vidD u32be pts + u32be size + data
      DONE

Run this from tests/smjpeg/ to (re)write the committed *.mjpg.hex inputs;
the matching *.ffprobe.txt references are captured separately with:

  ffprobe -f smjpeg -show_format -show_streams -show_packets <file>.mjpg
"""
import os
import struct
import subprocess
import tempfile


def rb32(v):
    return struct.pack('>I', v & 0xFFFFFFFF)


def rl32(v):
    return struct.pack('<I', v & 0xFFFFFFFF)


MAGIC = b'\x00\x0aSMJPEG'
TXT = b'_TXT'
SND = b'_SND'
VID = b'_VID'
HEND = b'HEND'
SNDD = b'sndD'
VIDD = b'vidD'
DONE = b'DONE'


def hdr(duration=0):
    return MAGIC + rb32(0) + rb32(duration)


def txt(s):
    return TXT + rb32(len(s)) + s


def snd(rate=8000, bits=16, channels=1, tag=b'NONE'):
    return SND + rb32(8) + struct.pack('>H', rate) + bytes([bits, channels]) + tag


def vid(nb_frames=0, width=32, height=24, tag=b'JFIF'):
    return VID + rb32(12) + rb32(nb_frames) + struct.pack('>HH', width, height) + tag


def sndd(pts, data):
    return SNDD + rb32(pts) + rb32(len(data)) + data


def vidd(pts, data):
    return VIDD + rb32(pts) + rb32(len(data)) + data


def payload(n, seed=0):
    return bytes(((seed + i) * 41 + 3) & 0xFF for i in range(n))


CASES = {}

# --- crafted headers -----------------------------------------------------
CASES['smjpeg_txt_meta'] = hdr() + txt(b'comment = hello') + HEND + DONE
CASES['smjpeg_txt_512'] = hdr() + txt(b'a' * 512) + HEND + DONE
CASES['smjpeg_txt_len0'] = hdr() + TXT + rb32(0) + HEND
CASES['smjpeg_txt_len513'] = hdr() + TXT + rb32(513) + b'a' * 513 + HEND
CASES['smjpeg_txt_trunc'] = hdr() + TXT + rb32(20) + b'abcde'
CASES['smjpeg_txt_nul'] = hdr() + txt(b'comment = ab\x00cd') + HEND
CASES['smjpeg_snd_hdr'] = hdr() + snd() + HEND + DONE
CASES['smjpeg_snd_apcm'] = hdr() + snd(tag=b'APCM') + HEND + DONE
CASES['smjpeg_snd_unknown_tag'] = hdr() + snd(tag=b'XXXX') + HEND + DONE
CASES['smjpeg_vid_hdr'] = hdr() + vid(nb_frames=7) + HEND + DONE
CASES['smjpeg_hend_only'] = hdr() + HEND
CASES['smjpeg_no_hend'] = hdr()
CASES['smjpeg_snd_dup'] = hdr() + snd() + snd(rate=44100) + HEND
CASES['smjpeg_vid_dup'] = hdr() + vid() + vid() + HEND
CASES['smjpeg_snd_short_hdr'] = hdr() + SND + rb32(4) + b'\x1f\x40\x10\x01'
CASES['smjpeg_vid_short_hdr'] = hdr() + VID + rb32(8) + b'\x00' * 8
CASES['smjpeg_unknown_header'] = hdr() + rl32(0x41424344) + rb32(0)
CASES['smjpeg_unknown_chunk'] = hdr() + snd() + HEND + rl32(0x41424344)
CASES['smjpeg_snd_no_stream'] = hdr() + HEND + sndd(0, payload(10, 1))
CASES['smjpeg_vid_no_stream'] = hdr() + HEND + vidd(0, payload(10, 2))
CASES['smjpeg_done_first'] = hdr() + HEND + DONE
CASES['smjpeg_pkt_size0'] = hdr() + snd() + HEND + sndd(5, b'') + DONE
CASES['smjpeg_pkt_huge'] = hdr() + snd() + HEND + SNDD + rb32(0) + rb32(0xFFFFFFFF)
CASES['smjpeg_pkt_short'] = hdr() + snd() + HEND + SNDD + rb32(0) + rb32(100) + payload(10, 3)
CASES['smjpeg_pkt_eof'] = hdr() + snd() + HEND
CASES['smjpeg_pkt_vid'] = hdr() + vid() + HEND + vidd(0, payload(20, 4)) + DONE


def ffmpeg_real(name, args, ext='.mjpg'):
    """Run the system ffmpeg 9.1 and embed its (real) muxer output."""
    tmp = tempfile.mkdtemp(prefix='smjpeg_fix_')
    out = os.path.join(tmp, name + ext)
    cmd = ['ffmpeg', '-hide_banner', '-v', 'error', '-y'] + args + [out]
    subprocess.run(cmd, check=True)
    with open(out, 'rb') as f:
        data = f.read()
    CASES[name] = data


if __name__ == '__main__':
    # Genuine FFmpeg 9.1 muxer output. The encoder metadata tag ("encoder =
    # Lavf...") is part of the file and is replayed by the muxer test.
    ffmpeg_real('real_audio', ['-f', 'lavfi', '-i',
                               'sine=frequency=440:sample_rate=8000:duration=0.3',
                               '-c:a', 'pcm_s16le', '-f', 'smjpeg'])
    ffmpeg_real('real_video', ['-f', 'lavfi', '-i',
                               'testsrc=size=32x24:rate=5:duration=0.6',
                               '-c:v', 'mjpeg', '-q:v', '5', '-f', 'smjpeg'])
    ffmpeg_real('real_av', ['-f', 'lavfi', '-i',
                            'testsrc=size=16x16:rate=5:duration=0.4',
                            '-f', 'lavfi', '-i',
                            'sine=frequency=220:sample_rate=8000:duration=0.4',
                            '-c:v', 'mjpeg', '-q:v', '8', '-c:a', 'pcm_s16le',
                            '-shortest', '-f', 'smjpeg'])

    for name, data in CASES.items():
        lines = []
        for i in range(0, len(data), 32):
            lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
        with open(name + '.mjpg.hex', 'w', newline='\n') as f:
            f.write('\n'.join(lines) + '\n')
