#!/usr/bin/env python3
"""Craft the WavArc (.wa) fixtures used by tests/oracle_wavarc.rs.

No WavArc sample exists in the FATE suite or on samples.ffmpeg.org, so the
files are built from the header logic of libavformat/wavarc.c. Run this from
tests/wavarc/ to (re)write the committed *.wa.hex inputs; the matching
*.ffprobe.txt references are captured separately with:

  ffprobe -show_format -show_streams -show_packets -show_data_hash md5 \\
          <file>.wa > <file>.ffprobe.txt

Layout after the probe-visible prefix:
  u8  filename_len (must be nonzero)
  ... filename bytes
  u8  0
  u32le codec tag id ('0CPY','1DIF','2SLP','3NLP','4ALP','5ELP')
  ---- 36-byte "data" block ----
  [0..16)  opaque prefix; [4..8) u32 used as: data_end = tell_after_id + 16 + value
  [16..20) 'RIFF'
  [20..24) RIFF size (unused by the demuxer)
  [24..28) 'WAVE'
  [28..32) 'fmt '
  [32..36) fmt chunk size (fmt_len, must be >= 12)
  ---- fmt body (fmt_len bytes), read into extradata+36 ----
  [36..38) wFormatTag
  [38..40) channels        <- demuxer reads
  [40..44) sample rate     <- demuxer reads
  [44..48) byte rate
  [48..50) block align
  [50..52) bits per sample (decoder)

then chunks: repeated (u32 id, u32 size, size bytes) until 'data', then the
u32 data size, then the payload. Packets are 1024-byte chunks of
[payload_start, data_end).
"""
import os
import struct

TAGS = [b'0CPY', b'1DIF', b'2SLP', b'3NLP', b'4ALP', b'5ELP']


def craft(tag=b'0CPY', channels=2, rate=48000, bits=16, payload=b'',
          filename=b'a', sep=0, fmt_len=16, fmt_body=None,
          riff=b'RIFF', wave=b'WAVE', fmt=b'fmt ', data_size_field=None,
          prefix16=None, junk_chunks=(), data_chunk=True,
          data_size_u32=None, filename_len_override=None, raw_tail=None):
    out = bytearray()
    flen = len(filename) if filename_len_override is None else filename_len_override
    out.append(flen & 0xFF)
    out += filename
    out.append(sep)
    out += tag

    # 16-byte opaque prefix
    pre = bytearray(prefix16) if prefix16 is not None else bytearray(16)
    assert len(pre) == 16

    if fmt_body is None:
        body = struct.pack('<HHIIHH', 1, channels, rate,
                           rate * max(channels, 1) * (bits // 8),
                           max(channels, 1) * (bits // 8), bits)
    else:
        body = fmt_body
    body = body[:fmt_len].ljust(fmt_len, b'\0')

    riff_hdr = riff + struct.pack('<I', 0) + wave + fmt + struct.pack('<I', fmt_len & 0xFFFFFFFF)
    assert len(pre + riff_hdr) == 36

    after_id = len(out)
    chunks = bytearray()
    for cid, cdata in junk_chunks:
        chunks += cid + struct.pack('<I', len(cdata)) + cdata
    if data_chunk:
        chunks += b'data' + struct.pack('<I', len(payload) if data_size_u32 is None else data_size_u32)
        chunks += payload
    if raw_tail is not None:
        chunks = bytearray(raw_tail)

    # data+4 (bytes 4..8 of the 36-byte block) is the value added to tell:
    # choose it so data_end == end of file unless overridden. Since
    # data_end = after_id + 16 + S and final = after_id + 36 + fmt_len + len(chunks):
    S = 20 + len(body) + len(chunks) if data_size_field is None else data_size_field
    struct.pack_into('<I', pre, 4, S & 0xFFFFFFFF)

    out += bytes(pre) + riff_hdr
    out += body
    out += chunks
    return bytes(out)


def make_all():
    fixtures = {}
    # Plain 0CPY stereo 48k, 2500-byte payload -> packets 1024,1024,452.
    fixtures['wa_0cpy_stereo_48k'] = craft(
        payload=bytes((i * 7 + 3) & 0xFF for i in range(2500)))
    # 0CPY mono 8k, payload exactly 2048 -> two full packets, then data_end.
    fixtures['wa_0cpy_mono_8k_exact'] = craft(
        channels=1, rate=8000, payload=bytes((i * 13) & 0xFF for i in range(2048)))
    # 8-bit samples in the fmt body (decoder picks U8P).
    fixtures['wa_0cpy_u8_mono'] = craft(
        channels=1, rate=8000, bits=8, payload=bytes((i * 17) & 0xFF for i in range(1500)))
    # The other codec variants.
    fixtures['wa_1dif_stereo_44k1'] = craft(
        tag=b'1DIF', channels=2, rate=44100,
        payload=bytes((i * 5 + 1) & 0xFF for i in range(1200)))
    fixtures['wa_2slp_mono_16k'] = craft(
        tag=b'2SLP', channels=1, rate=16000, payload=bytes((i * 3) & 0xFF for i in range(100)))
    fixtures['wa_5elp_stereo_22k'] = craft(
        tag=b'5ELP', channels=2, rate=22050, payload=bytes((i * 11 + 2) & 0xFF for i in range(300)))
    for t in TAGS:
        fixtures['wa_tag_' + t.decode()] = craft(tag=t, payload=b'\x66' * 10)

    # data_end past EOF: the stored size claims more than the file has, so the
    # packet is short (CORRUPT) and the next read hits real EOF.
    fixtures['wa_data_end_past_eof'] = craft(
        payload=b'\x5a' * 700, data_size_field=20 + 16 + 8 + 700 + 500)
    # data_end before the payload start -> read_packet returns EOF immediately.
    fixtures['wa_data_end_before_data'] = craft(payload=b'\x11' * 64, data_size_field=0)

    # Chunk walking.
    fixtures['wa_junk_chunk'] = craft(
        payload=b'\x77' * 2200, junk_chunks=[(b'JUNK', b'\xaa' * 13)])
    fixtures['wa_no_data_chunk'] = craft(payload=b'', data_chunk=False)
    # Junk chunk size runs past EOF: the AVIO short seek fails, eof_reached is
    # set and the loop stops with the trailing "abc" still unread -> one packet.
    fixtures['wa_chunk_past_eof'] = craft(
        data_chunk=False, raw_tail=b'JUNK' + struct.pack('<I', 1000) + b'abc')
    # The data chunk's declared size is ignored (data_end rules).
    fixtures['wa_data_size_mismatch'] = craft(payload=b'\x88' * 1300, data_size_u32=5)
    fixtures['wa_data_huge_declared'] = craft(payload=b'\x99' * 1100, data_size_u32=0xFFFFFFFF)
    # 40-byte filename: probe still passes (len + 6 < file size) and the header
    # skips it; packets start after the longer prefix.
    fixtures['wa_long_name'] = craft(filename=b'N' * 40, payload=b'\x55' * 10)

    # Header errors.
    fixtures['wa_empty_filename'] = craft(filename=b'', filename_len_override=0)
    fixtures['wa_nonzero_sep'] = craft(sep=7)
    fixtures['wa_bad_riff'] = craft(riff=b'RIFX')
    fixtures['wa_bad_wave'] = craft(wave=b'WAVX')
    fixtures['wa_bad_fmt'] = craft(fmt=b'fmtX')
    fixtures['wa_fmt_len_11'] = craft(fmt_len=11)
    # fmt_len 16 but the file ends after 8 fmt bytes -> ffio_read_size fails.
    fixtures['wa_truncated_fmt'] = craft(fmt_len=16)[:1 + 1 + 1 + 4 + 36 + 8]
    # filename_len claims more bytes than exist: the separator read returns 0
    # at EOF (passes), then the 36-byte block read fails.
    fixtures['wa_truncated_name'] = craft(filename_len_override=10)[:5]
    # Probe-only rejects (header parse also fails).
    fixtures['wa_probe_short'] = b'\x28\x00'
    fixtures['wa_probe_len0'] = b'\x00' + b'\x00' * 10

    # Header succeeds but the WavArc decoder rejects the stream, so ffprobe
    # exits 1; expectations live in the Rust test.
    fixtures['wa_fmt_len_12'] = craft(fmt_len=12, channels=1, rate=11025, payload=b'\x00' * 32)
    fixtures['wa_channels_3'] = craft(channels=3, rate=32000, payload=b'\x22' * 50)
    fixtures['wa_rate_0'] = craft(rate=0, payload=b'\x33' * 30)
    fixtures['wa_bad_id'] = craft(tag=b'ZZZZ', payload=b'\x44' * 40)
    return fixtures


if __name__ == '__main__':
    for name, data in make_all().items():
        lines = [' '.join(f'{b:02x}' for b in data[i:i + 32]) for i in range(0, len(data), 32)]
        with open(name + '.wa.hex', 'w', newline='\n') as fh:
            fh.write('\n'.join(lines) + '\n')
        print(name, len(data))
