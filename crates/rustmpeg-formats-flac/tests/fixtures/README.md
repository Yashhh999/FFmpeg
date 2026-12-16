# FLAC mux/picture oracle fixtures

Generated with the reference build `ffmpeg version 9.1-full_build-www.gyan.dev`
(libavformat 63.16.100 / libavcodec 63.24.100 / libavutil 61.19.100) on
2026-12-16. All files are embedded by `tests/oracle_flac_header.rs` with
`include_bytes!`, so the tests need no ffmpeg at run time.

Inputs (`tone.wav` = 0.25 s 440 Hz mono s16 @ 44100, `cover16.png` /
`cover32.png` = 16x16 / 32x32 solid red/blue PNG):

```sh
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.25" -c:a pcm_s16le tone.wav
ffmpeg -f lavfi -i "color=c=red:s=16x16:d=1" -frames:v 1 cover16.png
ffmpeg -f lavfi -i "color=c=blue:s=32x32:d=1" -frames:v 1 cover32.png
```

Fixture matrix:

| file | generation |
|---|---|
| `oracle_bitexact.flac` | `ffmpeg -fflags +bitexact -i tone.wav -c:a flac -fflags +bitexact out` |
| `oracle_tags.flac` | `ffmpeg -i tone.wav -c:a flac -metadata title="Hello World" -metadata artist="Alice" -metadata album_artist="AA" -metadata track=7 -metadata comment="Nice" out` |
| `oracle_pad0.flac` | bitexact + `-metadata_header_padding 0` |
| `oracle_pad1234.flac` | bitexact + `-metadata_header_padding 1234` |
| `oracle_pic.flac` | `ffmpeg -i tone.wav -i cover16.png -map 0:a -map 1:v -c:v copy -disposition:v attached_pic -c:a flac out` |
| `oracle_pic_front.flac` | as `oracle_pic.flac` plus `-metadata:s:v comment="Cover (front)" -metadata:s:v title="Front cover"` |

`*.ffprobe.txt` are the verbatim `ffprobe -v error -show_streams` records of the
two picture files (the attached-picture stream is `index=1`).

Observed metadata layout (see the test dump helper):

* default: `STREAMINFO` -> `VORBIS_COMMENT` (`Lavf63.16.100` vendor,
  `encoder=Lavf63.16.100` tag added by fftools) -> `PADDING` 8192 (last);
* bit-exact: vendor `ffmpeg`, no tags, same 8192 padding;
* `-metadata_header_padding 0`: `VORBIS_COMMENT` is the last block;
* picture: `STREAMINFO` -> `PICTURE` -> `VORBIS_COMMENT` -> `PADDING`.
