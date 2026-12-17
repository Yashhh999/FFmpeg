# Resample oracle fixtures

Inputs and references for `tests/oracle_resample.rs`. All references are
produced by the system FFmpeg 9.1 (Gyan build) libswresample with the SIMD
kernels disabled (`-cpuflags 0`), so they are exactly the scalar C
`resample_template.c` / `audioconvert.c` / `rematrix.c` output that this
crate ports.

## Inputs (s16 mono unless noted)

```sh
ffmpeg -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.2 -f s16le in_44100_mono_s16.raw
ffmpeg -f lavfi -i sine=frequency=440:sample_rate=48000:duration=0.2 -f s16le in_48000_mono_s16.raw
ffmpeg -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.2  -f s16le in_8000_mono_s16.raw
ffmpeg -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.1234 -f s16le in_44100_odd_mono_s16.raw
ffmpeg -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.2 -af atrim=end_sample=17 -f s16le in_44100_17_s16.raw
ffmpeg -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.2 -af atrim=end_sample=33 -f s16le in_44100_33_s16.raw
ffmpeg -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.2 -af "pan=stereo|c0=c0|c1=0.5*c0" -f s16le in_stereo_44100_s16.raw
ffmpeg -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.2 -af "pan=5.1|c0=c0|c1=0.5*c0|c2=0.25*c0|c3=0.1*c0|c4=0.3*c0|c5=0.2*c0" -f s16le in_51_44100_s16.raw
ffmpeg -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.2 -af "pan=7.1|c0=c0|c1=0.5*c0|c2=0.25*c0|c3=0.1*c0|c4=0.3*c0|c5=0.2*c0|c6=0.15*c0|c7=0.05*c0" -f s16le in_71_44100_s16.raw
ffmpeg -f s16le -ar 44100 -ac 1 -i in_44100_mono_s16.raw -f f32le in_44100_mono_f32.raw
ffmpeg -f s16le -ar 44100 -ac 1 -i in_44100_mono_s16.raw -f s32le in_44100_mono_s32.raw
```

## References

General shape (the `in_*` file, channel count and `-af` options vary per
fixture; `outfmt` is the file extension):

```sh
ffmpeg -cpuflags 0 -f <infmt> -ar <rate> -ac <ch> -i in_xxx.raw -af "aresample=<opts>" -f <outfmt> <name>.<outfmt>
```

Examples:

```sh
ffmpeg -cpuflags 0 -f s16le -ar 44100 -ac 1 -i in_44100_mono_s16.raw -af "aresample=48000" -f f32le base_44k_to_48k.f32le
ffmpeg -cpuflags 0 -f f32le -ar 44100 -ac 1 -i in_44100_mono_f32.raw -af "aresample=48000" -f f32le f32in_44k_to_48k.f32le
ffmpeg -cpuflags 0 -f s16le -ar 48000 -ac 1 -i in_48000_mono_s16.raw -af "aresample=44100:dither_method=lipshitz" -f s16le dither_lip.s16le
ffmpeg -cpuflags 0 -f s16le -ar 44100 -ac 6 -i in_51_44100_s16.raw -af "aresample=48000:ochl=stereo" -f f32le down51_44k_to_48k_stereo.f32le
ffmpeg -cpuflags 0 -f f32le -ar 44100 -ac 1 -i down_48k_to_44k1.f32le -af "aresample=44100:dither_method=lipshitz" -f s16le dither_lip_samerate.s16le
```

`dither_lip_samerate.s16le` isolates the noise-shaping dither from the
resampler (same-rate FLT -> S16).
