# FLAC parser oracle fixtures

Generated with system ffmpeg/ffprobe 9.1 (the reference build):

```sh
# stereo_44100.flac
ffmpeg -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.3 \
       -f lavfi -i sine=frequency=660:sample_rate=44100:duration=0.3 \
       -filter_complex "[0:a][1:a]amerge=inputs=2[a]" -map "[a]" -c:a flac stereo_44100.flac

# mono_22050.flac
ffmpeg -f lavfi -i sine=frequency=330:sample_rate=22050:duration=0.5 -c:a flac mono_22050.flac

# stereo_880_220.flac (second half of concat_clean)
ffmpeg -f lavfi -i sine=frequency=880:sample_rate=44100:duration=0.2 \
       -f lavfi -i sine=frequency=220:sample_rate=44100:duration=0.2 \
       -filter_complex "[0:a][1:a]amerge=inputs=2[a]" -map "[a]" -c:a flac stereo_880_220.flac

# concat_clean.flac = metadata+frames of stereo_44100, then the frame region
# (bytes after the metadata blocks) of stereo_880_220. Same sample rate /
# channels / bps, so the parser resynchronises cleanly across the frame
# number restart.
#
# concat.flac does the same with mono_22050 appended instead: a sample rate
# change. The C parser emits chunking-dependent, overlapping junk packets
# there, so it is only used as a never-panic robustness stream.
```

`*.ffprobe.txt` is the oracle packet list:

```sh
ffprobe -v error -show_entries packet=size,pos -of default=noprint_wrappers=1 FILE
```

Positions are absolute file offsets (the first packet starts right after the
metadata); the Rust test subtracts the first position to compare with the
parser running over the frame region only (which is what libavformat feeds
`av_parser_parse2`).
