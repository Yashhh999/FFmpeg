# ctx_filter_graph — filter pads/negotiation invariants

Inject into every Agent-Filter.

## Graph model (libavfilter)

- `FilterGraph { inputs, outputs, filters }`; `FilterLink { src, dst, srcpad,
  dstpad, format, time_base, sample_rate/channels or w/h+pix_fmt,
  frame_rate, channel_layout }`.
- Pads: `AVFilterPad { type: MEDIA_TYPE, name, get_frame, config_props,
  config_link, supported_formats/layouts/rates }`. Rust trait:
  `Filter` with `init`, `uninit`, `query_formats`, `config_input/output`,
  `activate` (command-style pull model).
- Negotiation (`avfilter_graph_config`): propagate formats; auto-insert
  `scale` (video) / `aresample` (audio) / `format` filters when links
  disagree, choosing lists by order + `pick_format` scoring. This auto-insert
  behavior is user-visible (log lines) — replicate rules, not just outcomes.

## Frame ownership & threading

- `activate()` pull model: filters request frames from srcpad, push to
  dstpad, return `AVERROR_EOF`/again codes exactly as C.
- Frame threading (`-filter_threads`): graph segments run on thread pool;
  zero-copy Arc buffers make this safe. Never clone frame data to "be safe".
- Audio: channel layout as u64 mask + AVChannelLayout semantics; sample
  formats (U8/S16/S32/S64/FLT/DBL + planar variants) conversion via
  swresample mirrors. Video: pix_fmt negotiation incl. hwaccel formats.

## AVOption parity

- Every filter exposes options with same names/types/ranges/defaults as
  upstream `AVOption` tables. `-vf scale=w=1280:h=720:flags=lanczos` parse
  errors must produce identical messages (fftools wraps them).
- Expression evaluator (`e`/`eval`): same grammar (functions: if, max, min,
  clip, lerp, random, st/tb/pts vars...). Port `avformat`/`avfilter` eval
  semantics from `libavutil/eval.c` — float parsing via Rust `f64::from_str`
  differs on hex/inf tokens; special-case to match C strtod.

## Rules

- Filter init args parsing (`avfilter_init_str`): `key=val:key=val` chains,
  escaping (`\\`, `\:`, `\'`), positional shorthand for first option.
  Escaping bugs break every CLI invocation — unit-test the parser hard.
- EOF propagation and `AVFILTER_FLAG_SLICE_THREADS` slicing must match:
  some filters process rows in slices (drawtext, blur) — outputs are
  order-independent, but `activate` return codes are observable in tests.
