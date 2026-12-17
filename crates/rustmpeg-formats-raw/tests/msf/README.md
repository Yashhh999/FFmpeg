# Sony MSF demuxer fixtures

`tests/oracle_misc_demuxers.rs` drives `MsfDemuxer` (port of
`libavformat/msf.c`, FFmpeg release/9.1) over these files and compares the
stream fields and raw packets against FFmpeg 9.1.

## Provenance

FFmpeg 9.1 has no MSF muxer/encoder, and the FATE suite has no MSF sample.
The inputs are therefore crafted from the header logic of `msf.c` by
`gen_fixtures.py`; the expectations are still the real oracle: each
`*.ffprobe.txt` is the output of ffprobe 9.1 on that exact file
(`ffprobe -show_format -show_streams -show_packets`, with `-f msf` when the
probe score is 0).

## Header layout (big endian, 64 bytes)

```text
[0..4)   "MSF\0"   (probe only checks 'M','S','F')
[4..8)   codec id
[8..12)  channels
[12..16) data size (only feeds the stream duration estimate)
[16..20) sample rate
[20..64) zero padding; packets start at 0x40
```

## Fixtures

| name | covers |
| --- | --- |
| `msf_pcm16be_stereo` | PCM S16BE, 2 ch, 44.1 kHz; last packet short -> CORRUPT |
| `msf_pcm16le_mono` | PCM S16LE, 1 ch, exact packet multiple |
| `msf_adpcm_psx` | ADPCM PSX, block_align 16*ch, duration from frame bytes |
| `msf_atrac3_c4` | ATRAC3 joint stereo (codec 4), 14-byte extradata |
| `msf_atrac3_c5` | ATRAC3 codec 5 (152-byte blocks) |
| `msf_atrac3_c6` | ATRAC3 codec 6 (192-byte blocks) |
| `msf_atrac3_ch32` | channels > UINT16_MAX/2048 -> INVALIDDATA |
| `msf_mp3` | MP3 stream, parser re-chunks (see limits) |
| `msf_mp3_lowrate` | MP3 at 22.05 kHz -> duration 576 |
| `msf_codec2` | unhandled codec -> AVERROR_PATCHWELCOME |
| `msf_unknown_codec` | codec 17 -> probe score 20, PATCHWELCOME |
| `msf_bad_channels` | channels 0 -> INVALIDDATA |
| `msf_bad_rate` | sample rate 0 -> INVALIDDATA |
| `msf_hdr_only` | header only; `AVStream.duration` = 50, no packets |
| `msf_truncated_header` | 6 bytes -> reads return 0 -> INVALIDDATA |
| `msf_packet_partial` | payload not a packet multiple -> CORRUPT |
| `msf_magic_bad` | "MSX" magic: probe 0, header still succeeds |

## Known limits

* Codec 7 sets `need_parsing = AVSTREAM_PARSE_FULL_RAW`. Parsing lives in the
  demux core, not in this crate, so ffprobe's packet list for MP3 is parser
  output. The test compares total payload bytes and the raw packet count
  instead of packet boundaries.
* `AVPacket` pts/dts/duration in ffprobe output are interpolated by
  `compute_pkt_fields()` (demux.c); the test asserts the demuxer leaves them
  at their defaults and only compares size/pos/CORRUPT.
* ffprobe's `K` flag and the stream `bit_rate` are added downstream.

## Regenerating

```text
cd crates/rustmpeg-formats-raw/tests/msf
python gen_fixtures.py    # rewrites *.msf.hex
# re-capture each *.ffprobe.txt with ffprobe 9.1 (command above)
```
