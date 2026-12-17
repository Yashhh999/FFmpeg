# ID3v2 oracle fixtures

Generated with the reference build `ffmpeg version 9.1-full_build-www.gyan.dev`
(libavformat 63.16.100 / libavcodec 63.24.100 / libavutil 61.19.100) on
2026-12-17, plus hand-crafted tags built on top of the same MPEG audio stub.
`tests/oracle_id3v2.rs` reads them at run time, so the tests need no ffmpeg.

Each `<fixture>.mp3.ffprobe.txt` is the verbatim output of

```sh
ffprobe -v error \
  -show_entries format_tags \
  -show_entries stream=codec_name,width,height:stream_tags:stream_disposition=attached_pic \
  -show_entries chapter=id,start,end:chapter_tags \
  -of default <fixture>.mp3
```

i.e. exactly what the reference ID3v2 parser produced: format-level metadata
(after the `PRIV` merge the demuxer performs), attached-picture streams and
chapters. Audio-stream `TAG:encoder=` lines come from the Xing/LAME frame, not
from ID3v2, and are ignored by the test.

## Inputs

`tone.mp3` is 0.5 s of 440 Hz stereo s16 at 44100 Hz encoded with libmp3lame;
`cover.png` is a 16x16 solid red PNG; the crafted tags are prepended to a
0.05 s audio stub (`ffmpeg -f lavfi -i sine=... -c:a libmp3lame -id3v2_version 0`).

## Fixture matrix

### Written by the reference muxer

| fixture | generation |
|---|---|
| `ff_v24_all_bx.mp3` | `ffmpeg -i tone.mp3 -c copy -metadata title="Hello World" -metadata artist=Alice -metadata album="Album X" -metadata date=2004-05-06 -metadata comment="Nice track" -metadata track=7 -metadata genre=Rock -fflags +bitexact -id3v2_version 4 -write_id3v1 1` |
| `ff_v23_all.mp3` | same metadata, `-id3v2_version 3` (no bitexact, keeps a `TSSE` frame) |
| `ff_v23_utf16.mp3` | `-metadata title="Ünïcode 日本語" -metadata artist=Björk -metadata comment=héllo -fflags +bitexact -id3v2_version 3` (UTF-16+BOM frames) |
| `ff_v24_utf8.mp3` | same non-ASCII metadata, `-id3v2_version 4` (UTF-8 frames) |
| `ff_v24_pic.mp3` | `ffmpeg -i tone.mp3 -i cover.png -map 0:a -map 1:v -c copy -disposition:v attached_pic -metadata title="Pic Title" -fflags +bitexact -id3v2_version 4` |
| `ff_v23_pic.mp3` | as above with `-id3v2_version 3` |
| `ff_v24_chap.mp3` | `ffmpeg -i tone.mp3 -i chapters.txt -map 0:a -map_metadata 1 -c copy -fflags +bitexact -id3v2_version 4` (two 0.25 s chapters, writes `CTOC` + `CHAP`) |
| `ff_v24_lang.mp3` | `-metadata comment-eng=... -metadata comment-desc-ger=... -metadata lyrics-eng=... -id3v2_version 4` (`COMM`/`USLT` descriptors and languages) |
| `ff_v24_priv_txxx.mp3` | `-metadata id3v2_priv.foo=bar\x20baz -metadata id3v2_priv.owner2=plain -metadata custom_key="custom value"` (`PRIV` + `TXXX`) |
| `ff_v24_genre_num.mp3` | `-metadata genre="(17)" -metadata date=1999` (parser converts to `Rock`) |

### Hand-crafted tags (appended to the audio stub)

| fixture | contents |
|---|---|
| `c_v22_full.mp3` | ID3v2.2: `TT2 TP1 TAL TRK TCO TYE TDA TIM COM PIC TXX GEO`; PIC keeps a stray NUL after the 3-byte mime (exercises the C read order) |
| `c_v22_pic_ok.mp3` | ID3v2.2 with a well-formed `PIC` (mime `PNG`, type 3, desc `front`) and a `GEO` frame |
| `c_v22_compressed.mp3` | ID3v2.2 header compression flag `0x40`: whole tag skipped |
| `c_v23_unsync_global.mp3` | v2.3 global unsynchronisation (`0x80`) over frames containing `0xFF` |
| `c_v24_frame_unsync.mp3` | v2.4 frame-level unsynchronisation flag (`0x0002`) |
| `c_v24_footer.mp3` | v2.4 footer flag `0x10` with a `3DI` footer |
| `c_v24_ext.mp3` / `c_v23_ext.mp3` | extended headers (v2.4 size includes itself, v2.3 excludes itself) |
| `c_v24_ext_bad.mp3` | v2.4 extended header size 0 -> negative after `-4`, tag skipped |
| `c_v23_ext_long.mp3` | v2.3 extended header longer than the tag, tag skipped |
| `c_v24_compressed.mp3` | zlib-compressed frame with data-length indicator + following frame (see limits) |
| `c_v24_encrypted.mp3` | encrypted frame (flag `0x0004`) skipped, following frame parsed |
| `c_v24_datalen.mp3` | data-length indicator without compression |
| `c_v24_geob.mp3` | `GEOB` binary payload |
| `c_v24_priv.mp3` | `PRIV` with binary data needing `\xXX` escaping + empty-data `PRIV` |
| `c_v24_apic_edge.mp3` | unknown APIC mime (skipped), picture type 200 (clamped to 0), description rstripped |
| `c_v24_chap_big.mp3` | `CHAP` with a nested `TIT2` whose syncsafe size is > 127 |
| `c_v24_chap_plain_nested.mp3` | v2.4 `CHAP` whose nested frame uses a plain v2.3 size |
| `c_v24_plain_size.mp3` | v2.4 frame written with a plain (non-syncsafe) 300-byte size |
| `c_v24_broken_size.mp3` | v2.4 frame size field that does not match either boundary |
| `c_multi_tag.mp3` | three consecutive tags (v2.3 + v2.4 + v2.2) before the audio |
| `c_v24_empty_frame.mp3` | zero-length frame followed by a valid frame |
| `c_v24_encodings.mp3` | UTF-16BE, UTF-16 BOM BE, bogus BOM, truncated BOM, empty BOM, unknown encoding |
| `c_v24_surrogate.mp3` | UTF-16LE surrogate pair (U+1F600) |
| `c_v24_surrogate_bad.mp3` | lone high surrogate (GET_UTF16 error path) |
| `c_v24_utf16_empty_bom.mp3` | UTF-16 string starting with `00 00` |
| `c_v24_dup_text.mp3` | duplicate `TIT2` / `TXXX` keys (first wins, `AV_DICT_DONT_OVERWRITE`) |
| `c_v24_tcon_odd.mp3` | `TCON` `17abc` -> `Rock` (`sscanf %d`), empty `TXXX` key/value |
| `c_v24_tcon_over.mp3` | `TCON` `(999)`: out of genre range, kept verbatim |
| `c_v24_comm_lang.mp3` | `COMM`/`USLT` descriptor/lang key derivation (`comment-eng-und`, `comment-eng`, `lyrics-desc`, `comment`) |
| `c_v24_bad_version.mp3` | version byte 5: tag skipped but its length consumed |
| `c_v1_only.mp3` | audio stub + ID3v1 tag only (trailing-space trimming, track, genre) |

## Writer references (`ref/*.ref.mp3`)

Produced by remuxing the matching input with the reference muxer, e.g.

```sh
ffmpeg -i ff_v24_all_bx.mp3 -c copy -map 0 -fflags +bitexact \
       -id3v2_version 4 -write_id3v1 1 ref/v24_all_bx_v4.mp3.ref.mp3
```

and `-id3v2_version 3` for the `*_v3` refs, `-metadata_header_padding 100` for
`v24_pad100`. The test extracts the leading ID3v2 tag and the trailing 128-byte
ID3v1 tag from the reference file and requires our writer output to be
byte-identical. `-fflags +bitexact` makes `libavformat/mux.c` delete the
`encoder` metadata key (it would otherwise be overwritten with `Lavf...`), which
the test reproduces with `av_dict_set(&metadata, "encoder", NULL, 0)`.
