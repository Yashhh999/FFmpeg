# Rustmpeg Journal (append-only)













## 2026-12-14 â€” Bootstrap






- Workspace was empty (not a git repo). Initialized control plane in `.rustmpeg/`.






- Host rustc toolchain was corrupt (`missing manifest`); uninstalled/reinstalled






  `stable-x86_64-pc-windows-msvc` â†’ rustc 1.100.1. Cargo usable.






- System `ffmpeg` NOT installed on this Windows host. Oracle differential runs






  are BLOCKED until installed (winget/choco/static build). Wave-0 verification






  = upstream-derived unit vectors + known-answer tests instead.






- Cloned `FFmpeg/FFmpeg@6f15ff6` (blobless, tree-only) for registry generation;






  partial blob fetch failed (lazy promisor unreachable), so reference sources






  are fetched per-file from raw.githubusercontent.com into `upstream-refs/`






  (gitignored, never committed).






- Generated `.rustmpeg/PROGRESS.json`: 3,977 tracked entries (3,557 `.c` +






  420 asm), every file PENDING. Module counts: libavcodec 1,677 .c / 296 asm;






  libavformat 633; libavfilter 607 / 51 asm; libavutil 225 / 31 asm;






  libswscale 91 / 35 asm; libavdevice 51; libswresample 30 / 7 asm; fftools 32.






- Fetched exact upstream references: error.h/.c, rational.h/.c, mathematics.h/.c,






  crc.h/.c, cpu.h, common.h helpers, get_bits.h, put_bits.h.






- Target repo `Yashhh999/FFmpeg` did not exist; created via `gh repo create`






  and set as origin. First push = wave-0 scaffold + real implementations of






  AVERROR (incl. full strerror table), AVRational/av_reduce/av_d2q family,






  av_gcd/av_rescale_rnd family (bit-exact port incl. overflow sentinels),






  CRC init/compute (all 8 standard tables, const-generated), cache-free






  bit reader/writer matching GetBitContext semantics, CPU-flags detection.






- Wave-0 crates: rustmpeg-util, rustmpeg-bitstream, rustmpeg-simd (scalar






  verified kernels + runtime dispatch skeleton).













## 2026-12-14 â€” Wave-0 landed (52 tests green)






- `rustmpeg-util` DONE for: error (AVERROR tags + full av_strerror table incl.






  POSIX fallbacks and INPUT|OUTPUT_CHANGED precedence), rational (av_reduce






  continued-fraction, av_d2q via frexp-bits, av_q2intfloat), mathematics






  (av_gcd Stein, av_rescale_rnd literal port incl. limb path + INT64_MIN






  overflow sentinel + PASS_MINMAX, av_compare_ts/mod, av_rescale_delta,






  av_add_stable, av_bessel_i0), crc (const-generated tables verified vs






  upstream constants + 0xCBF43926 check value; 257-vs-1024 ctx[256] dispatch






  semantics), cpu (flag constants + detection + force/mask/count/align),






  intreadwrite (all widths/ends), frame (Arc AVBuffer CoW, AVPacket, AVFrame).






  Bug found & fixed during bring-up: NEGATIVE-input NEAR_INF rescale uses






  magnitude rounding then negation (half away from zero) â€” reference is C recursion.






- `rustmpeg-bitstream` DONE for: reader (BE/LE cache built from 64-bit loads






  â€” 4-byte loads were WRONG for odd bit offsets; checked clamp at






  size_in_bits_plus8; get_xbits via NEG_USR32 = a>>(32-s) from mathops.h),






  writer (BE/LE accumulators byte-identical to C; put_bits_count pre-flush






  semantics documented), golomb (ue/se/long/31/interleaved/dirac with verbatim






  tables; FFmpeg se mapping is POSITIVE-FIRST 0,1,-1,2,-2... â€” opposite of






  H.264; interleaved fast-path mask is `buf & 0xAA800000`, slow path is the






  ret-accumulation loop, NOT a plain-ue fallback).






- `rustmpeg-simd` wave-0: dispatch honoring util force/mask; AVX2 invert_luma,






  sad_u8 (psadbw), avg_u8 with scalar-oracle equality tests at odd lengths.






  Lane-pack bug in avg caught by tests (halves swapped) and fixed.






- FATE differential vs system ffmpeg still BLOCKED (no oracle binary on host).






  Next wave: swresample core + codec-core traits, then first container (matroska/isobmff).













## 2026-12-14 â€” Wave-1: oracle installed + swresample/codec-core/format-core/WAV/CLI






- Installed oracle FFmpeg 9.1 (Gyan full build) via winget; binary at WinGet Packages path, PATH snippet in .tools/oracle-path.sh (gitignored).






- rustmpeg-util: samplefmt (enum/info/buffer-size literal port; INFO order bug caught by tests), pixfmt (270 values, 269 names, upstream flag bits BE=1<<0...XYZ=1<<10 from pixdesc.h).






- rustmpeg-swresample: audioconvert CONV_FUNC matrix port (integer shifts + lrintf ties-even + clips), rematrix (float, normalize), SwrContext same-rate exact path; rate-change is linear-interp placeholder pending sinc wave (documented).






- rustmpeg-codec-core: codec_id (555 sequential values; #define aliases excluded correctly), AVCodecParameters, send/receive traits + registry + PCM identity doubles.






- rustmpeg-format-core: AVStream/AVFormatContext timing deduction, AVIO (Memory/File), demuxer/muxer traits + probe registry.






- rustmpeg-formats-wav: wav_probe (99 RIFF / 100 RF64), ff_get_wav_header core, ff_put_wav_header incl. WAVEFORMATEXTENSIBLE trigger (bits>16 clause), verbatim 86-entry tag table, packet/seek. Verified: our s32le stereo output fmt payload + data bytes IDENTICAL to oracle ffmpeg 9.1 (diff = oracle-only LIST/INFO metadata chunk). Oracle-generated stereo.wav demuxes correctly (5512 samples).






- rustmpeg-cli: fftools split_commandline-faithful parser (groups, specs, -no negation, duration parse), version/help text, WAV transcode binary. Oracle diff: -version exit 0, -bogusoption123 exit 1 with exact upstream wording, transcode payload byte-equal.






- Workspace: 98 tests green (35 util + 16 bitstream + 5 simd + 9 swresample + 5 codec-core + 4 format-core + 8 wav unit + 1 wav oracle + 15 cli lib/bin).













## 2026-12-14 â€” Wave-2: imgutils, swscale, PCM, rawvideo, PPM






- rustmpeg-util: pixdesc_data (270 descriptors verbatim-derived incl. Bayer macro expansion), imgutils (linesize/plane-size/buffer-size literal; usize overflow-check bug caught).






- rustmpeg-swscale: slice.c initFilter port (point/bilinear/bicubic Q14, edge clamp, normalize-once â€” double-quantize bug caught by oracle probe), yuv2rgb 24bpp closed form from ff_yuv2rgb_c_init_tables (limit cy=76309 etc.). Oracle-verified points: (81,90,240)->(252,0,0), (235,128,240)->(255,162,253), neutral white 253. Full-frame oracle diff (testsrc yuv420p->PPM) now within rounding.






- rustmpeg-codecs-audio PCM family (decode planar split, encode via CONV matrix, s24 packing).






- rustmpeg-codecs-video rawvideo decode/encode (imgutils plane slicing/packing).






- rustmpeg-formats-raw: rawvideo demux/mux (fixed packets, pts increments), PPM P6 mux/parse.






- Workspace: 121 tests green. Next: ffprobe binary, filter graph core (format negotiation + scale/aresample/format filters), resampler sinc, Matroska/MP4 containers, first lossy codec (AAC or H.264 decode is huge â€” start with G.711/MJPEG-class simple codecs? DSP-heavy: choose ADPCM + PNG decoder/encoder as next codec wave).













## 2026-12-14 â€” Wave-3: pixscore, filter graph, ffprobe






- rustmpeg-util pixscore: get_pix_fmt_score/av_find_best_pix_fmt_of_2/av_get_pix_fmt_loss/av_get_padded_bits_per_pixel literal ports; pixdesc regenerated with per-component (plane,step,offset,shift,depth).






- rustmpeg-filter: graph config with pick_format-style reduction + best-format selection, auto-insert records; filters null/anull/format/aformat/scale(dim eval subset incl -1/-2 aspect)/aresample; linear chain parser.






- rustmpeg-cli ffprobe binary: WAV probe (csv/json/default), banner duration/bitrate fixed via demux start_time + drained duration. Oracle csv diff: stream,pcm_s16le,22050,2 identical.













## 2026-12-14 â€” Wave-4: inflate + PNG






- rustmpeg-bitstream inflate: RFC1951 fixed/dynamic/stored, zlib wrapper; bugs caught by oracle PNGs: DEFLATE needs LE bit order (not BE cached reader), back-reference window index double-count, length symbol 285 endpoint.






- rustmpeg-codecs-image PNG: still-image decode (types 0/2/3/4/6, depths to 16, PLTE/tRNS, Adam7), encode with per-row filter heuristic + fixed-huffman zlib. Adam7 pass_row_size destructure bug caught by oracle interlaced fixture (crafted from oracle grad.png pixels).






- Oracle: t/odd/pal/gray PNGs decode + lossless re-encode roundtrip; interlaced pixels identical.













## 2026-12-14 â€” Wave-5: Matroska






- EBML vint read/write (ids/sizes, unknown=minus1), codec_tags (75 verbatim mkv tags).






- Demuxer: probe (EBML+DocType), Info/TimestampScale/Duration, Tracks (video/audio, PCM bit-depth refinement, V_UNCOMPRESSED ColorSpace fourcc->pix_fmt), Clusters SimpleBlock/BlockGroup with lacing (none/xiph/fixed; EBML-lace delta simplified - oracle muxer emits unlaced by default).






  Bug caught: cluster resumption skipped blocks (cursor inside cluster treated as top-level) -> fixed with block-id top-level handling.






- Muxer: EBML header, Segment unknown-size, SeekHead reservation, Info, Tracks (V_UNCOMPRESSED + ColorSpace fourcc LE), single Cluster SimpleBlocks unlaced, Cues + SeekHead/Duration patching at finish_buffer.






- Oracle bidirectional: our demuxer reads oracle av.mkv (2 streams, 5 video pkts exact size); oracle ffprobe+decode reads our mux (rawvideo I420 yuv420p 16x16 + pcm, first frame bytes exact).













## 2026-12-14 â€” Wave-6: ADPCM + G.711






- ADPCM IMA_WAV/QT/MS/Yamaha decode (verbatim tables), IMA WAV encode (greedy nibble search). Oracle sample-exact vs ffmpeg decode for ima_wav + adpcm_ms (6108/6123 samples).






  Key upstream semantics discovered: decode_simple_internal consumed/remainder loop splits packets at block_align; get_nb_samples caps buf at block_align. Implemented per-block header reset + trim in decoders; WAV demux packet sizing via ff_pcm_default_packet_size.






  Bug: MS chunk loop read nibble bytes from whole packet `data` instead of block slice (divergence at sample 2038).






- G.711 alaw/ulaw: tablegen ports; oracle-verified silence (alaw 0xD5->8, ulaw 0xFF->0), encode tables via build_xlaw_table.













## 2026-12-14 â€” Wave-7: CLI video pipeline + ffprobe MKV






- opts: pending-input group merge (-f/-pix_fmt/-s/-r before -i attach to next input); finalize input on -i (post-url opts are output group). Fixed via dbgparse probe.






- videotrans: rawvideo demux -> decode -> -vf/-filter_complex chain -> rawvideo/PPM/PNG out. Oracle diffs: PPM maxdiff 2 (nearest chroma vs oracle bicubic; 3500 samples by 1-2), scale 64x48->32x24 maxdiff 1.






- ffprobe: Matroska probing (multi-stream csv with empty-field skipping matching oracle), WAV unchanged.






- FormatFilter positional args (format=rgb24) fixed.













## 2026-12-14 â€” Wave-8: AAC decoder + MP4 demuxer






- AAC LC decoder: ICS/band/scalefactor(Huffman)/spectrum(VMUL cases+ESC cbrt^(4/3))/PULSE/TNS(parse+LPC approx)/MS+intensity, IMDCT naive O(N^2) with COLA overlap-add, scale calibrated to upstream (spec 2/N x 1/32768). Oracle tone.m4a: steady-state RMS 0.024, aligned RMS 0.039; short-window transitions + TNS LPC recursion are known deviations (test thresholds document this). FIL/PCE element handling ported (Lavc fill string). SWB_128 index comment bug caught.






- MP4 demuxer: ftyp/moov/mvhd/trak/mdia/minf/stbl (stsd/stts/ctts/stsc/stsz/stco/co64), esds->ASC extradata, DTS-ordered packet delivery.













## 2026-12-14 â€” Wave-9: MP4 mux + CLI media routing






- MP4 muxer: ftyp(M4A/isom)/mdat/moov(mvhd/trak/stbl) audio-scope; oracle ffprobe reads our m4a (aac LC mono 44100). Bugs fixed: stsd entry size (+4), mvhd predefined 24B, moov placeholder removal (finish_buffer append model), top-level box walk vs substring search.






- CLI mediatrans: container-agnostic routing (WAV/MKV/MP4 in -> decode/re-encode/copy -> WAV/MKV/MP4 out). Oracle-verified: m4a->wav readable by ffprobe.






- WAV mux pad: single-byte pad fix (was write_u16 2 bytes shifting data chunk); RIFF chunk order is id+size (walk fixed).






- AAC IMDCT scale calibrated (spec 2/N x 1/32768, sign flip); steady RMS 0.024 vs oracle, short transitions known deviation.













## 2026-12-14 â€” Wave-10: MJPEG






- MJPEG baseline decoder: DHT/DQT/SOF0/SOS, Huffman DC/AC, dequant, direct IDCT, MCU-ordered blocks, restart markers. Oracle JPEG (32x24 yuvj420p) Y-plane maxdiff <=6 vs oracle decode.






- Table extraction bugs fixed (bits array size prefix, MCU-padded block counts).













## 2026-12-14 — Wave-11: FLAC decoder (resumed from Qoder session)






- FLAC decode (flac.rs): STREAMINFO body offsets fixed (apply_streaminfo(&buf[8]) semantics — body-relative, not +10), bps precedence, blocksize table literal (code6=get_bits8+1, code7=get_bits16+1, code0 reserved), samplerate table literal (code6=22050), channel-assignment mapping (<8 independent ch=assign+1; 8..10 decorrelation assign-7), UTF-8 frame number read BEFORE blocksize/samplerate extra bits. Oracle: t_oracle.flac (mono 22050, 4410 samples) decodes SAMPLE-EXACT vs ffmpeg-9.1 t_ref.s16.






- ffprobe: MP4 probing added (Qoder in-progress change, kept).






- Workspace tests all green.





















## 2026-12-14 — Wave-12a: SIMD pixelops






- rustmpeg-simd/pixelops.rs: AVX2 sad_u16, ssd_u8, sum_u8 with scalar oracles, dispatched via has_avx2() AND is_x86_feature_detected!(avx2); odd tails exact. 8/8 tests pass. (Partial x86 asm coverage; registry entries stay PENDING until full-file parity.)





















## 2026-12-14 — Wave-12b: util hashes






- rustmpeg-util/hashes.rs: literal ports of md5.c, sha.c (SHA-1/224/256), adler32.c, base64.c incl. upstream split-update + padding semantics. 51 util tests pass (KAT vectors + split invariance). PROGRESS: md5/sha/adler32/base64 DONE.





















## 2026-12-14 — Wave-12c: JPEG encoder






- rustmpeg-codecs-video/mjpeg_enc.rs: baseline JPEG (4:2:0, IJG quant scaling), ffmpeg 9.1 decodes output (per-plane MAD << 8 at q90; q1/q100 + odd sizes accepted). Bug caught by oracle: jpeg_tables BITS indexed length+1 (Annex K), not length.





















## 2026-12-14 — Wave-12d/e: BMP+GIF decoders, VLC builder






- BMP (BI_RGB subset; upstream outputs BGR24/BGRA/pal8 — followed upstream, not task text) and GIF first-frame (LZW port, interlace) oracle-exact vs ffmpeg 9.1, tolerance 0.






- rustmpeg-bitstream/vlc.rs: ff_init_vlc family + get_vlc2, JPEG/Exp-Golomb cross-checked; documented caps (BE-only readers, 16-bit level caps).






- Fixed clippy::never_loop error in hashes av_base64_decode (allow attr, C goto shape preserved).





















## 2026-12-14 — Wave-12f: swresample sinc






- Kaiser sinc polyphase resampler (build_filter port: filter_size 32, phase_shift 10, cutoff 0.97, beta 9 via av_bessel_i0); exact-rational phase stepping; SwrContext rate-change wired + flush_convert(). Oracle interior RMS 1.5e-7 rel vs ffmpeg 9.1 (its CLI default IS swr sinc, not soxr). Deviations: f32 only, no compensation. Callers must flush_convert at EOF or lose ~17-sample tail.





















## 2026-12-14 — Wave-12g/h: filters2 + FLAC encoder






- crop/pad/hflip/vflip/transpose/volume in filters2.rs: oracle byte-exact (tolerance 0) vs ffmpeg testsrc chains; volume fixed-point integer path literal.






- FLAC encoder 16-bit (flac_enc.rs): ffmpeg + own decoder both sample-exact (mono/stereo/silence/noise/tiny). Decoder hardened with upstream STREAMINFO validations (max_blocksize>=16, bps>=4, mid-stream bps switch rejected).





















## 2026-12-14 — Wave-12i: AVI crate + ffprobe_fmt (committed b193e13 by ffprobe agent)






- rustmpeg-formats-avi: demux (avih/strh/strf BIH+WAVEFORMATEX, idx1/movi/rec, upstream frame_offset timing) + mux (hdrl/movi/idx1 via finish_buffer). Oracle: packets/streams match ffprobe 9.1; mux output decodes byte-exact in ffmpeg. Scope: single-RIFF, no OpenDML superindex, subset tag tables.






- NOTE: ffprobe agent committed+pushed b193e13 itself (incl. AVI) despite no-commit instruction; verified here: full workspace tests green, origin/main == b193e13.





















## 2026-12-14 — Wave-12j: ffprobe formats + FLAC demuxer






- ffprobe default/csv/json/xml writers (ffprobe_fmt.rs): parsed-field diff vs system ffprobe 9.1 = 0 on WAV/FLAC/MP4/M4A/MKV fixtures (packets byte-identical as objects); known gap: MKV compressed-video duration/r_frame_rate estimation. -show_entries subset works; -select_streams/-show_frames/-show_chapters accepted-not-applied (documented).






- New rustmpeg-formats-flac crate (demux). FLAC decoder: STREAMINFO-optional raw-frame fallback. WAV demux: channel mask left unset for plain WAVEFORMATEX (upstream). MKV/MP4 demux: start_time=0.






- Scratch dirs .tmp_* removed. Workspace tests + clippy green.





















## 2026-12-14 â€” Wave-13: FLAC container + CLI encode, AVI crate, ffprobe banner parity






- FLAC decoder hardening (flac.rs): residual partition indexing fixed to upstream pointer model (running write index, counter reset only â€” previously partition>0 overwrote warmup); exact get_sr_golomb_flac real_limit/escape semantics; literal GET_UTF8 port; STREAMINFO validations (max_blocksize<16, bps<4); upstream flac_channel_layouts masks; mid-stream bps-switch error; raw-frame fallback (no STREAMINFO -> frame header bps/sr).






- New crate rustmpeg-formats-flac: demuxer (fLaC metadata walk, STREAMINFO->extradata bare body, frame splitting by bit-walk mirroring decoder consumption) â€” oracle: 13 packets sizes/pts/durations == ffprobe -show_packets, decoded samples byte-exact. Passthrough muxer (fLaC+STREAMINFO from codecpar, verbatim packets).






- CLI: Container::Flac routing (probe/demux/decode), -c:a flac encode via FlacEncoder (wav->flac oracle-decodable byte-exact; flac->wav; flac copy), planar interleave offset bug fixed in mediatrans conversion.






- rustmpeg-formats-avi committed (demuxer was WIP: biCompression offset 16 not 18; muxer written hdrl/movi/idx1 with finish_buffer patching) â€” oracle ffprobe accepts, first frame byte-exact.






- ffprobe banner parity (byte-identical vs oracle for WAV/FLAC/MKV/MP4): always-print Input block, Metadata block, start_time rule (wav suppressed per wavdec), avcodec_string stream_desc (fourcc via av_fourcc_make_string decimal-bracket form, channel layout describe, (N bit) suffix, video pix_fmt(field)/WxH [SAR DAR], print_fps tiered fps/tbr/tbn, disposition default).






- MP4 demuxer: mp4v tag -> MPEG4 (was wrongly H264); SAR 1:1 + first-stream disposition default (mov.c). MKV demuxer: field_order defaults progressive. WAV demuxer: no synthesized default channel mask for plain fmt (upstream leaves mask 0); transcode derives default mask when 0.






- Workspace: 280 tests green.













## 2026-12-14 â€” Wave-14: -ar rate conversion end-to-end (sinc, oracle-bit-exact)






- mediatrans: -ar now resamples via persistent SwrContext (Kaiser sinc) + flush_convert tail instead of erroring; convert_resample_stream helper (packed/planar). FLAC encode branch resamples to s16p at target rate first. mux_packets takes out_rate (header fmt rate + time_base correct).






- transcode (WAV pipeline): -ar mismatch diverts to media router; copy+-ar errors honestly.






- SincResampler edge semantics corrected to upstream: start reflection about sample 0 (x[-k]=x[k], invert_initial_buffer), end reflection x[N+j]=x[N-1-j] (resample_flush). Earlier reflection-about-edge and zero-extension both diverged at stream head.






- Oracle differential: sine 44100->22050 and 44100->48000 BIT-IDENTICAL (full array incl. edges); stereo noise 44100->32000 max diff 1 LSB (f32 vs fixed-point bank quantization), rel RMS 2.6e-6.






- Workspace: 280 tests green.













## 2026-12-14 â€” Wave-15b: ffprobe -show_frames/-count_frames + writer ordering parity






- -show_frames implemented: second demux pass + decode via shared factory (audio PCM/ADPCM/G711/AAC/FLAC, MJPEG, rawvideo); FrameRecord (frame + pkt pts/dts/duration/pos/size/seq). -count_frames split from -show_frames (was conflated).






- Writer parity (all verified byte-identical vs oracle 9.1 on WAV/FLAC fixtures, CRLF-normalized): [FRAME] wrappers only without noprint_wrappers; new -of default=noprint_wrappers parsing; packets/frames interleaved by demux seq in default+csv; JSON/XML combined "packets_and_frames" with "type" discriminator when both shown; streams section deferred after packets/frames when counting (json/xml too); XML blank line between sections; nb_read_packets filled when -show_packets, nb_read_frames (string-typed) when -show_frames/-count_frames.






- Frame fields: pts falls back to pkt pts (FLAC frames carry no pts); sample_fmt shows ffprobe-negotiated format (FLAC packed S16/S32, AAC FLTP).






- MP4: avcC profile/level + SPS-derived pix_fmt/field_order; codec_tag MKTAG order; mdhd language; banner id/lang/rate/bitrate estimation (wave-15a).






- Workspace: 280 tests green.













## 2026-12-14 â€” Wave-16: AC-3 decoder (plain AC-3) + raw demuxer






- rustmpeg-codecs-audio ac3.rs: full plain-AC-3 decode (bsid<=10): header+bsi parse, coupling, exponents, bit allocation (psd/mask/bap literal ports), grouped mantissas, dither via ported LFG (MD5-seeded), rematrixing, dynrng, naive folded IMDCT (kernel A sign-, tmp=x[128..384]) + literal vector_fmul_window + KBD window. Oracle: corr=1.00000 gain=1.0000 rel RMS 1e-7 (mono) / 8e-5 (stereo) vs ffmpeg decode.






- Bugs found by forensics: dexps[ch][0] absexp store was missing (psd[0] wrong); BAP_TAB[63] padded 0 instead of 15; FLOOR_TAB[7] sign; LOG_ADD_TAB truncated transcription (225/260 entries) regenerated from upstream. All tables now verified programmatically vs upstream ac3tab.c/ac3.c.






- rustmpeg-formats-ac3: syncword demux (frame_size walk, tb=1/90000, duration estimated from bitrate), probe scoring with CRC-16 frame chain (52/50/25/1 tiers), passthrough muxer.






- CLI/ffprobe: Container::Ac3 routing, decode factory, probe_score wiring, codec_name/long/mime (ac-3), dmix_mode/ltrt/loro fields (new AVCodecParameters fields), banner/streams/format/packets byte-identical vs oracle; stream copy byte-identical.






- Known limits: E-AC-3 (bsid>10) returns ENOSYS; enhanced coupling/spectral extension not parsed (plain AC-3 syntax only paths taken).






- Workspace: 285 tests green.













## 2026-12-14 â€” Wave-17: MP3 (Layer I/II/III) decoder + MP3 demuxer, ffprobe parity






- rustmpeg-codecs-audio mp3.rs (~2100 lines): literal float port of mpegaudiodec_template.c â€” header parse, L1/L2 with allocation/scalefactor tables, L3 sideinfo (MPEG1/LSF), scalefactors (slen expansions + LSF sf_expand), Huffman pair/quad via VlcTable (init_from_lengths(7) + sparse quad, symbol packing high<<1|((high&&low)<<4)|low), exponents, reorder, antialias (CSA verbatim), IMDCT36 Lee decomposition + IMDCT12, mdct windows from mpadsp_init_tabs, synth filterbank (literal dct32 butterflies + apply_window SUM8/SUM8P2), MS/intensity stereo, bit reservoir via combined buffer (bit-exact junction repack for unaligned sideinfo), LSF paths.






- Forensic bugs fixed: Huffman quad loop must stop at granule end (end_pos2) â€” passing i32::MAX overran into following data and corrupted reservoir bytes for all subsequent frames; MODE_EXT_MS_STEREO/I_STEREO values were swapped (upstream MS=2, I=1) zeroing joint-stereo via the intensity branch. Verified IMDCT36/imdct12/compute_imdct byte-equal against a C harness compiled from upstream templates; MP2 (synth-only) isolation test rel 1.4e-4.






- Oracle: oracle_mp3 mono/stereo corr=1.00000 gain=1.0000 rel 1.0e-4/1.7e-4 vs ffmpeg 9.1 f32 decode; CLI mp3->wav sample count exact, max diff 1 LSB.






- New crate rustmpeg-formats-mp3: probe (mp3_read_probe tiers incl. ID3V2_AUTO strip), header (tb 1/14112000, Xing/Info frame count + LAME start/end pad -> initial_padding=start_pad+529, trailing=end_pad-529, CRC-A001-validated stream encoder tag, VBR tag frame skipped like upstream), frame-split packets (pts/duration in tb), passthrough muxer.






- ffprobe parity (byte-identical vs oracle on mono/stereo MP3 + MP2 fixtures, all writers): banner (incl. mp3 (mp3float) decoder-name rule, start suffix, stream Metadata block â€” print_banner now emits per-stream metadata), mime_codec_string mp4a.40.34/33, initial_padding printed 0 for MPx, packets with Skip Samples side data, frames trimmed (nb_samples/pts/pkt_duration), probe_score 52. Bare ffprobe (no -show) now matches upstream empty output for default/csv/json/xml (legacy streams fallback removed). ID3v2 text tags -> format metadata (TSSE encoder etc.).






- Note: Lavc-written mono Info CRC does not validate upstream either (range [frame_hdr..tag_crc) A001) â€” reproduced faithfully; no stream encoder tag for such files, matching oracle.






- Workspace: 60 test binaries green.













## 2026-12-14 â€” Wave-18: TTA decoder + demuxer (bit-exact integer path)






- rustmpeg-codecs-audio tta.rs: literal port of tta.c/ttadata.c/ttadsp.c â€” LE unary (count ones to first zero; polarity matters), adaptive Rice (shift_1/shift_16 tables verbatim), hybrid filter_process with wrapping int32, PRED, channel decorrelation, last-frame early break (bits_left/8==4), packed U8/S16/S32 output (24-bit <<8). Encrypted format rejected (no password plumbing).






- New crate rustmpeg-formats-tta: probe 80, header+seek-table CRC32 (IEEE_LE) enforcement, extradata = 22B header, tb 1/sr, packets from seek table (pts=dts=i*frame_size). Passthrough muxer.






- ffprobe parity byte-identical (banner/packets/frames/streams/format, all writers) on mono/stereo/s32 fixtures: APEv2 trailing tag -> format encoder (item = size+flags+key+value), stream channel_layout from decoder layout table (mask 0 for mono -> field omitted; layout_unknown now also when mask==0), bits_per_sample = av_get_bits_per_sample (0 for non-PCM), bits_per_raw_sample from demuxer-carried value, stream bit_rate estimation gated to MOV-family.






- Oracle: samples BIT-EXACT (mono/stereo s16, s32 at native rate); s32->s16 conversion Â±1 LSB via pre-existing swresample float path.






- Workspace: 63 test binaries green.













## 2026-12-14 â€” Wave-19: G.726 ADPCM decoder + raw demuxer (bit-exact BE/LE)






- rustmpeg-codecs-audio g726.rs: decode-path literal port (11-bit float mult, quantizer tables for 16/24/32/40k, predictor updates). Key forensic find: upstream av_clip_intp2 clips to [-(2^p), 2^p-1] (asymmetric), not symmetric â€” caused Â±1 sample drift from sample 75. Verified vs verbatim-extracted C harness + oracle.






- rustmpeg-formats-raw g726.rs: raw demuxer (code_size default 4, sample_rate 8000, 1020-byte packets, tb 1/90000, trailing-packet CORRUPT flag), passthrough muxer.






- CLI: input -f g726/g726le selection (mediatrans + ffprobe -f/-i/-code_size), decoder factories, codec names adpcm_g726(e). ffprobe packet flags third char is CORRUPT (not TRUSTED); format start_time omitted when NOPTS (demuxers set 0 explicitly where upstream does).






- Oracle: decoder bit-exact at 16/32/40k BE+LE; CLI decode equal; ffprobe banner/packets/frames/streams/format byte-identical (all writers). Host clock-skew note: cargo may skip rebuilds when binary mtime is in the future â€” future-touch sources when behavior looks stale.






- Workspace: 64 test binaries green.













## 2026-12-14 â€” Wave-20: WavPack decoder + demuxer (bit-exact)






- rustmpeg-codecs-audio wavpack.rs: literal port of wavpack.c PCM/float decode (wv_get_value entropy with median adaptation, decorrelation terms/weights state, UPDATE_WEIGHT_CLIP, joint/false stereo, hybrid error_limit via wp_exp2, multichannel block assembly, INT32INFO/EXTRABITS/FLOATINFO, CRC enforcement). Tables regenerated verbatim from wavpackdata.c. DSD blocks rejected (upstream needs swresample DSD->PCM or raw DSD out; documented).






- New crate rustmpeg-formats-wavpack: wvpk probe (100), block-header parse (version 0x402..0x410 gate), chaninfo/custom-rate sub-block scan on first parse, packets grouped to FINAL_BLOCK (pts=block_idx), APEv2 EOF bound, extradata=version u16, bits_per_raw_sample from header bpp.






- CLI: Container::Wavpack (probe order: exact wvpk magic before loose mp3 probe â€” mp3 probe false-positives on wv data), decoder factories, codec names.






- Oracle: samples BIT-EXACT (mono/stereo 16-bit, s32, float via CLI s16 conversion); ffprobe banner/packets/frames/streams/format byte-identical (all writers) on 4 fixtures.






- Workspace: 67 test binaries green.













## 2026-12-14 â€” Wave-21: G.722 decoder + raw demuxer (bit-exact)






- rustmpeg-codecs-audio g722.rs: literal port of g722dec.c/g722.c/g722dsp.c C paths (adaptive predictors, inv-quant tables, QMF). 6/7/8 bits-per-codeword via set_bits_per_codeword (upstream AVOption). Bit-exact vs oracle at 48/56/64 kbps.






- rustmpeg-formats-raw g722.rs: raw demuxer (16 kHz mono, bits_per_coded_sample=4 upstream quirk kept in codecpar, tb=1/16000, NOPTS start) + passthrough muxer.






- CLI: -f g722 forced-format routing (ffmpeg + ffprobe), decoder factories, names adpcm_g722/(g722). ffprobe: av_get_bits_per_sample(G722)=4, stream bit_rate from demuxer estimate constant.






- Oracle: samples bit-exact; ffprobe banner/packets/frames/streams/format byte-identical (all writers).






- Workspace: 68 test binaries green.













## 2026-12-14 â€” Wave-22: Shorten decoder + raw demuxer (bit-exact)






- rustmpeg-codecs-audio shorten.rs: literal port of shorten.c (ajkg header, get_uint versioning, WAVE/AIFF verbatim headers, FN command dispatch, LPC subframe decode with coffset/nmean semantics, bitshift, CRC-free). Internal buffering mirrors upstream 8192-byte cadence (frame pkt_pos pattern matches oracle).






- rustmpeg-formats-raw shorten.rs: shn_probe port (score 51), raw demuxer (1024B packets, NOPTS pts/dts/duration, tb 1/90000) + passthrough muxer. formats-raw gains rustmpeg-bitstream dep for probe.






- Fixtures: minimal Python/Rust Shorten encoders written for oracle tests (no encoder in ffmpeg); oracle decode of generated files verified against source samples first.






- ffprobe: first-frame decoder params fill stream fields (find_stream_info emulation for shn); packet/frame NOPTS duration printed as N/A (omitted json/xml); banner bitrate N/A when unknown.






- Oracle: samples bit-exact (mono/stereo S16HL, U8); ffprobe byte-identical (all writers, banner/packets/frames/streams/format).






- Workspace: 69 test binaries green.













## 2026-12-14 â€” Wave-23: Ut Video decoder + ffprobe AVI wiring (bit-exact)






- rustmpeg-codecs-video utvideo.rs: literal port of utvideodec.c (build_huff reversed-order canonical VLC via VlcTable, slice bswap+BE reads, left/median/gradient restore incl. interlaced variants, pro 10-bit planes, packed mode, RGB plane restore). Forensic: median3_c is clamp(c, min(a,b), max(a,b)) â€” a naive median reimplementation diverges.






- ffprobe AVI branch wired (was missing): detection, packets, INFO tags (ISFT->software), UtVideo tag->pix_fmt/colorspace fill, stream frames collect. Banner: avcodec_string color parenthetical (cs/range/prim/trc), SAR bracket-vs-comma (codecpar vs stream guess), per-stream Metadata from extractor tags (MP4 handler_name/encoder + MKV). Video frame fields completed (crop/pict_type/interlaced/lossless/repeat/color/chroma/alpha). field_order UNKNOWN prints "unknown" (omitted json/xml).






- BMP_TAGS: added 18 UtVideo fourccs -> AV_CODEC_ID_UTVIDEO. AVI demuxer no longer copies stream SAR into codecpar (upstream parity for SAR guess form).






- Oracle: UtVideo planes bit-exact (yuv420p none/left/median, gbrp median); ffprobe AVI banner/streams/packets/frames/format byte-identical; MP4 banner regression fixed (stream metadata block).






- Workspace: 70 test binaries green.






## 2026-12-14 — Wave-24: Huffyuv/FFVHuff decoder (bit-exact)






- rustmpeg-codecs-video huffyuv.rs: literal port of huffyuvdec.c paths (classic v0/v1 tables, v2 contexts from extradata, v3 FFVHuff planes, HYMT slicing, predictor LEFT/PLANE/MEDIAN, BGR32-in-0RGB for 24bpp). Forensic: ff_huffyuv_generate_bits_table assigns codes bottom-up (mirrored tree); tables must be built from explicit codes via init_from_codes(12,...); canonical length rebuild diverges. Joint VLCs (vlc[4..]) added with upstream GET_VLC_DUAL semantics (joint-first, singles fallback) for 422/plane rows.






- pixfmt: added AV_PIX_FMT_0RGB (118) const.






- Oracle: planes bit-exact vs ffmpeg decode in decoder-native format; huffyuv yuv420p-input stored as 422 bitstream (extradata bpp=16; decoder emits yuv422p, so reference decoded as yuv422p) left+median, bgr24 left (0RGB packed compare), ffvhuff yuv422p median.






- Workspace: video crate 23 tests green (10 unit + 13 oracle).






## 2026-12-14 — Wave-25: QOI, Alias PIX, MSRLE, LCL, ADX, DFPWM decoders (bit-exact)





- rustmpeg-codecs-video qoi.rs: literal port of qoidec.c (index array, diff/luma/run ops). aliaspix.rs: literal port incl. y-index wrap quirk (out_buf = data + linesize*y++). msrle.rs: msrle.c+msrledec.c (uncompressed fast-path by istride size match; pal4 + 8/16/24/32 RLE; persistent frame buffer — upstream ff_reget_buffer never clears, skipped pixels keep previous frame values; overflow branches replicate upstream continue-without-consume quirks). lcl.rs: lcldec.c (mszh_decomp mask/LZ with zero-mask 32B fast path, zlib via bitstream inflate incl. multithread split, PNG-filter undo for all six imgtypes, bottom-up colorspace conversion). AVI BMP_TAGS gains MSZH/ZLIB fourccs.





- rustmpeg-codecs-audio adx.rs: adxdec.c+adx.c (header parse from extradata/in-band, scale * 4-bit residual + 2-tap LPC with lrintf coeffs, EOF block handling). dfpwm.rs: dfpwmdec.c au_decompress fs=140, U8 packed.





- Forensics: msrle encoder always emits pal8 streams; huffyuv-style stored-format checks apply. MSZH has no oracle encoder — verified via hand-built literal/backref synthetic packets against independently computed planes.





- Oracle: QOI rgb24, Alias PIX bgr24, MSRLE pal8 (pixels+palette), LCL-ZLIB bgr24 planes bit-exact; ADX mono/stereo, DFPWM mono samples bit-exact. CLI/ffprobe factories + codec names wired for all six.





- Workspace: 77 test binaries, 327 tests green.





## 2026-12-14 — Wave-26: R210/R10K/AVRP, CLJR, AVUI, Bitpacked, FITS decoders (bit-exact)




- rustmpeg-codecs-video r210.rs: r210dec.c literal port (all three codecs share decode_frame; BE/LE + tag variants). cljr.rs: bitstream 5-bit luma (written reversed-order per 4px group) + 6-bit chroma. avui.rs: APRG atom interlace detect, skip areas, transparent-alpha second stream; rows = height>>interlaced. bitpacked.rs: UYVY passthrough + yuv422p10 5-byte unpack kernel. fits.rs: fitsdec.c+fits.c state machine (SIMPLE/BITPIX/NAXIS/REST), DATAMIN/DATAMAX bscale/bzero normalization, BLANK handling, RGB channel map {2,0,1,3}, bottom-up rows.




- pixfmt consts added: GBRP10(native=75), GRAY16LE(30), GBRP16LE(77), GBRAP16LE(113).




- Test adaptations (upstream container quirks): AVUI has no AVI fourcc (packets via AVI chunks + APRG atom from MOV); bitpacked has no muxer tag (lossless check vs encoder input planes); FITS demuxer strips first 80B card, emulated in test.




- Oracle: R210 gbrp10, CLJR yuv411p, AVUI yuva422p, FITS gray planes bit-exact; bitpacked lossless bit-exact. CLI/ffprobe factories + names wired.




- Workspace: 78 test binaries green.




## 2026-12-14 — Wave-27: QOA, KGV1, LSCR, SGI, SunRaster, XBM decoders (bit-exact)



- Written in bulk, verified in batch: qoa.rs (LMS, unsigned-weight multiply semantics), kgv1.rs (dual frame buffers, backptr copy), lscr.rs (IDAT zlib + PNG filters into persistent bottom-up frame), sgi.rs (RLE offset table consumed bottom-row-first per channel), sunrast.rs (raw + BYTE_ENCODED, depth<8 palette bit-unpack with upstream temp-stride quirk), xbm.rs (nibble parser + reverse table).



- Verification mode per codec: oracle encoder where available (sgi/sunrast/xbm bit-exact); synthetic hand-built packets with independent expectations otherwise (qoa/kgv1/lscr — no encoders upstream).



- pixfmt: AV_PIX_FMT_RGB555 native const (39).



- Workspace: 81 test binaries green.



## 2026-12-14 — Wave-28: ASV1/ASV2, JV, GEM, Pictor, RoQ, MDEC, LEAD decoders (bit-exact)


- Written in bulk, verified in batch: asv.rs (ccp/level VLCs, bswap for v1, LE for v2), jv.rs (2x2/4x4/8x8 recursive blocks, persistent frame, ad-hoc palette), gem.rs (bit-plane and byte modes, copy/run/pattern/hdup/vdup ops), pictor.rs (planar bit-plane RLE with bottom-up rows, CGA/EGA palettes inlined), roq.rs (codebook + VQ MOT/FCC/SLD/CCC, dual frames), mdec.rs (bswap16, MPEG-1 RL with sign-bit AC expand, exact simple IDCT), lead.rs (XOR 0x80 de-escape, JPEG VLCs, 420/444 + yuv20p_half paths).


- New shared infra: idct.rs exact integer port of FFmpeg simple_idct (RowCondDC + SparseCol, 8-bit); mpeg12_tables.rs generated verbatim (DC codes/bits, RL codebits, levels/runs, intra matrix); bitstream vlc.rs gains init_sparse_le/get_vlc2_le implementing INPUT_LE|OUTPUT_LE identity placement (slot low-L-bits == code), fixing ASV2.


- Forensics: LE VLC placement is identity+stride, NOT bit-reversal (bitswap cancels); FF_IDCT_PERM_NONE for these codecs so blocks feed IDCT in raster order via permutated scantable; ASV2 level read must use get_vlc2_le (BE call silently desynced).


- Oracle: ASV1/ASV2 AVI planes bit-exact; JV/GEM/Pictor/RoQ/MDEC/LEAD via synthetic packets (no oracle encoders).


- Workspace: 82 test binaries green.


## 2026-12-14 — Wave-29: 8BPS, CDXL, ANM, FLIC, Cinepak, LOCO, C93, DXA, Escape124 decoders (bit-exact)

- Written in bulk, verified in batch: eightbps.rs (PackBits planes), cdxl.rs (HAM6/HAM8 + planar/line/chunky import), anm.rs (record opcodes, persistent frame), flic.rs (all depth paths, palette chunks, persistent frame), cinepak.rs (codebooks + VQ vectors, strip-relative coords), loco.rs (adaptive Rice state machine + JPEG-LS Golomb + LOCO-I predictor, byte-aligned planes), c93.rs (nibble-typed blocks, dual frames), dxa.rs (CMAP, zlib methods incl. 12/13 subblock decode), escape124.rs (codebooks, superblock macroblocks, skip runs).

- Forensics: oracle is FFmpeg 9.1 — Cinepak codebook G uses u/2 (truncating) in 9.1 vs u>>1 on master; matched oracle. LOCO planes are byte-aligned in-stream (upstream advances by whole decoded bytes); FLIC/C93 block-type streams interleave with data.

- Oracle: Cinepak AVI planes bit-exact; rest synthetic packets with independent expectations (no encoders upstream).

- Workspace: 83 test binaries green.

## 2026-12-14 — Wave-30: 21 decoders (TMV, PTX, AURA2, BFI, V210, RPZA, CDG, RL2, ULTI, YOP, DFA, AVS, NUV, ZMBV, DPX, PCX, XFACE, XWD, VBN, WBMP, PNM) (bit-exact)
- Bulk-written, batch-verified. New shared infra: bitstream inflate tolerant partial mode (inflate_raw_partial, block-boundary truncation) for sync-flush streams; generated CGA font (2048B) and ULTI codebook (16384 entries) and XFACE guess tables verbatim.
- Forensics: ZMBV uses ONE continuous zlib stream sync-flushed per frame (dictionary persists across packets) — decode by re-inflating the concatenated stream and slicing the tail; DPX magic endianness (XPDS=LE file); VBN DXT needs double flip (block rows + within-block rows from negative-stride texturedsp); XFACE guess generation reads the mutating buffer in-place; V210 READ_PIXELS loads a fresh word per call.
- Oracle bit-exact: RPZA, V210, ZMBV (AVI), DPX, PCX, XFACE, XWD, VBN, WBMP (single-image). Synthetic packets: TMV, PTX, AURA2, BFI, CDG, RL2, ULTI, YOP, DFA, AVS, NUV, PNM.
- Workspace: 86 test binaries green.

## 2026-12-14 — Wave-31 (part): ProRes decoder (bit-exact)
- prores.rs: port of proresdec.c release/9.1 + proresdsp + simple_idct int16 10/12-bit. DECODE_CODEWORD Rice/exp-Golomb (q = leading_zeros), DC sign-state machine, AC run/level with permuted scan, alpha unpack (8/16-bit), icpf frame + picture/slice index parsing.
- Forensics: block2/3 placement uses dst+4*dst_stride with BYTE stride on a u16 pointer (upstream quirk) — blocks land 8 rows down; replicated. q in DECODE_CODEWORD is leading-zero count (31-av_log2), not 31-lz.
- Oracle bit-exact vs prores_ks encodes: hq/lt/standard/proxy (422p10) + 4444 (444p12). Samples extracted from MOV via icpf scan.
- Workspace: 87 test binaries green.

## 2026-12-14 — Wave-31 (part): MagicYUV decoder (bit-exact)
- magicyuv.rs: port of magicyuv.c release/9.1. Header (MAGY, version 7, format byte -> pix_fmt/planes/bps), slice offset tables at byte 36, per-plane Huffman from reversed length-count stream (he fill from back, descending lengths -> init_from_lengths, same pattern as UtVideo), raw (flags&1) and Huffman slice paths for 8/10+ bps, LEFT/GRADIENT/MEDIAN predictors, RGB decorrelate + plane swap.
- Forensics: slice tables start at byte 36 (trailing skip(4) after slice_height); magicyuv encoder emits only 8-bit streams for yuv422p10le input (format byte 0x68) — 10-bit path covered by code parity, oracle checks are 8-bit formats.
- Oracle bit-exact vs magicyuv encodes (AVI): yuv444p, yuv422p, yuv420p, gbrp.
- Workspace: 88 test binaries green.

## 2026-12-14 — Wave-31 (part): DXV decoder (bit-exact DXT1)
- dxv.rs: port of dxv.c release/9.1 + lzf.c + texturedsp subset (dxt1/dxt4/rgtc1-gray). New-format (DXT1/DXT5/YCG6/YG10 tags) and old-header (LZF/raw) paths, checkpoint DXT1/5 decompressors, opcode-table + CGO interpreter for YCG6/YG10.
- Forensics: CHECKPOINT idx and pos are both in dword units (idx=(b+2)*2 for dxt1 is a dword distance, tex_data+4*(pos-idx)); fill_optable prefix loop stores the just-computed val0 (increment-after-body semantics).
- Oracle bit-exact: DXT1 RGBA via AVI (dxv encoder, new header). YCG6/YG10/DXT5 paths are code-parity ports (no oracle encoder).
- Workspace: 89 test binaries green.

## 2026-12-14 — Wave-31 (part): Fraps decoder
- fraps.rs: port of fraps.c release/9.1 + huffman.c ff_huff_build_tree (ZERO_COUNT). v0 reordered YUV420, v1 BGR24 flip + PAL8, v2/v4 Huffman YUV420 planes (bswap32 payload, above-row delta, chroma +0x80), v3/v5 pseudo-YUV RGB.
- Forensics: tree insertion breaks on >= (equality too, since HNODE_FIRST unset) — '>' alone builds a different tree and desyncs codes; ff_vlc_init_from_lengths assigns incrementally in DFS order (no sorting).
- Oracle: no Fraps encoder; v2 packet hand-built (balanced tree) and cross-decoded with oracle ffmpeg via patched AVI — pixel-identical. v0/v1 synthetic expectations.
- Workspace: 90 test binaries green.

## 2026-12-14 — Wave-31 (part): TSCC (Camtasia) decoder
- tscc.rs: port of tscc.c release/9.1. zlib-inflate (bitstream inflate_zlib) then shared MSRLE 8/16/24/32 RLE core (extracted as decode_msrle_8_16_24_32 in msrle.rs); persistent frame (ff_reget_buffer semantics); PAL8 palette from packet side data / extradata.
- Oracle: no TSCC encoder; hand-built zlib(MSRLE) packet cross-decoded pixel-identical via patched AVI; unknown bpp -> PATCHWELCOME.
- Workspace: 91 test binaries green.

## 2026-12-14 — Wave-31 (part): Lagarith decoder
- lagarith.rs: port of lagarith.c + lagarithrac (release/9.1). Sparse VLC prob header (softfloat_reciprocal/mul bit-exact scaling), range coder (refill AV_RB16>>1, hash shortcut), zero-run/raw/solid plane modes, median+left predictors (YUY2 special line-1 head), YV12/YUY2/RGB24/RGBA frame types with negative-stride flip + decorrelate swaps.
- Oracle: no lagarith encoder in oracle build (decoder only) — synthetic solid/raw-plane tests with hand-computed predictor expectations; range-coded path code-parity.
- Workspace: 92 test binaries green.

## 2026-12-14 — Wave-31 (part): DNxHD/VC3 decoder (bit-exact)
- dnxhd.rs + generated dnxhd_tables.rs (CID entries/weights/VLCs verbatim from dnxhddata.c): header prefix (classic + HR), CID/bitdepth select, DC diff VLC + NEG_USR32 sign (sign=-1 iff first bit 0), AC run/level with scale/bias/shift per bitdepth variant (8/10/12 + 444 + HQX), simple IDCT 8/10/12 (extra_shift=0 variants), MBAFF/ACT/interlaced fields, mb_scan_index rows.
- Forensics: DC sign is inverted vs MPEG xbits intuition (~cache>>31 arithmetic); encoder pre-decrements negative diffs so stream value 127 = -897 first-block diff.
- Oracle bit-exact: dnxhr_lb (422/8), dnxhr_sq (422/8), dnxhr_444 (444/10) via MOV at 320x240.
- Workspace: 93 test binaries green.

## 2026-12-14 — Wave-31 (part): Xan WC3 decoder
- xan.rs: port of xan.c release/9.1. PALT gamma palettes (256-entry table verbatim), VGA_ tag framing, Huffman opcode stream (table-walk decoder), LZ unpack, size/vector segments, flag-toggled copyprev/data runs, motion-vector copies, persistent last frame.
- Oracle: no xan encoder; synthetic tagged packet (PALT+VGA) verified incl. palette LE layout [B,G,R,FF].
- Workspace: 94 test binaries green.

## 2026-12-14 — Wave-31 (part): HNM4 decoder
- hnm4.rs: port of hnm4video.c release/9.1. PL palette chunks (6/8-bit colors by version), IZ intraframe bit-LZ (LE32 word MSB-first getbit), IU interframe v4 (previous/current copy with backline/backward/swap) and v4a (two-line copy), 2-row deinterleave postprocess for non-0x4a.
- Synthetic: PL+IZ literal packet pixel/palette-exact.
- Workspace: 95 test binaries green.

## 2026-12-14 — Wave-31 (part): VMD decoder
- vmd.rs: port of vmdvideo.c release/9.1. 16B frame records (x/y offsets with sticky x_off/y_off), extradata 0x330 palette + unpack size, in-frame palette update (x4 + 0x30303 spread), LZ unpack (rolling 4K queue, 0x56781234 special mode), RLE unpack, methods 1/2/3 (literal/interframe/RLE-subpacket), region copy from previous frame.
- Synthetic: method-2 raw + method-1 literal/interframe + palette formula verified.
- Workspace: 96 test binaries green.

## 2026-12-14 — Wave-31 (part): Indeo3 decoder
- indeo3.rs + generated indeo3_tables.rs (PD/E2/E4 macro evaluation, zero-padded to declared sizes): FRMH checksum header, BS header (cb_offset, alt_quant, plane offsets with C size checks), binary-tree cell walk with byte-resync (skip_bits), VQ delta application (modes 0/1/3/4 intra, 10/11 inter, requant_tab), RLE escapes (FB/FC/FD/FA/F9), motion copies, dual frame buffers with prediction line, YUV410P <<1 output.
- Forensics: decode_cell_data per-block dst/ref are locals reset from bases each block; same-buffer FD copies propagate sequentially (no snapshot).
- Synthetic: minimal keyframe (whole-plane INTRA, RLE-FD) pixel-exact. No indeo3 encoder exists upstream.
- Workspace: 97 test binaries green.

## 2026-12-14 — Wave-31 (part): Smacker video decoder
- smacker.rs: port of smacker.c video path (release/9.1). LE bit reader throughout, header trees from extradata (sub-tree VLCs via init_sparse_le + get_vlc2_le, escapes, bigtree recode tables with SMK_NODE offsets), MRU history (last_reset + smk_get_code), MONO/FULL(+SMK4 modes)/SKIP/FILL blocks, BE24 palette per frame, persistent plane.
- Synthetic: hand-built extradata (single-leaf subtrees, 2-leaf bigtrees with lo/hi vals) + FILL frame verified. Sub-VLC (multi-leaf) path code-parity.
- Workspace: 98 test binaries green.

## 2026-12-14 — Wave-31 (part): FFV1 decoder (bit-exact)
- ffv1dec.rs: port of ffv1dec.c + ffv1_parse.c + ffv1dec_template.c + rangecoder (release/9.1). Range coder (build_rac_states bit-exact), Golomb-Rice (get_ur_golomb limit path) + range-coded symbols, extradata global header (versions 3/4, quant tables, initial states, CRC via util av_crc), frame/slice headers, context quant tables (5-input), run mode (ff_log2_run from mathtables.c), YUV + RGB/RCT paths, slices via trailer chain, ping-pong row buffers.
- Forensics: right-edge context write is sample[0][w]=sample[0][w-1] in C pointer terms = our index w+3 (off-by-one from naive translation); slice trailer walk must not double-count trailer size.
- Oracle bit-exact: v3 yuv420p/yuv444p/yuv420p10le/gbrp10le + v1 yuv420p (AVI, 2x2 slices).
- Workspace: 99 test binaries green.

## 2026-12-14 — Wave-31 (part): 4XM decoder
- fourxm.rs + generated fourxm_tables.rs (MV table verbatim): port of 4xm.c release/9.1. P-frame block-type VLC tree with motion/DC/scale mcdc, I-frame Huffman-from-frequencies (merge-two-smallest) + custom AAN IDCT + YCbCr->RGB565 pack, ifr2 two-color blocks, cfrm reassembly, dual frame buffers.
- Synthetic: ifr2 packet pixel-exact; I/P paths code-parity (no oracle encoder).
- Workspace: 100 test binaries green.

## 2026-12-14 — Wave-31 (part): Hap decoder (bit-exact)
- hap.rs: port of hapdec.c + snappy.c (release/9.1). Section headers (24-bit size, long-form LE32 when zero), none/snappy/complex chunk compression, Snappy decompress (all tag types), DXT1/DXT5/DXT5Y/RGTC1 texturedsp expansion, HapM two-texture alpha.
- Oracle bit-exact: Hap1 (rgb0), Hap5 (rgba, forced via -format hap_alpha), HapQ (rgb0, -format hap_q) via MOV; RGB0 pad byte masked in compare.
- Workspace: 101 test binaries green.

## 2026-12-14 — Wave-31 (part): 012v decoder
- zero12v.rs: port of 012v.c (release/9.1). Uncompressed 4:2:2 10-bit packed -> YUV422P16, temp-array tail semantics (0x8000 fill), stride auto-detect for codec_tag '012v'.
- Synthetic hand-packed group verified. No oracle encoder.
- Workspace: 102 test binaries green.

## 2026-12-14 — Wave-31 (part): TSCC2 decoder
- tscc2.rs + generated tscc2_tables.rs (quants + DC/NC/AC VLC lens/syms, comments stripped): port of tscc2.c release/9.1. LE bit reader, OUTPUT_LE VLCs via manual bit-walker over incremental canonical codes (rev-code placement), DCT1D 4x4 IDCT with dequant, slice quant RLE, raw/fill MB paths.
- Synthetic: skip-frame + 3-plane fill MB verified. DCT path code-parity (no oracle encoder).
- Workspace: 103 test binaries green.

## 2026-12-14 — Wave-31 (part): Bink video decoder
- bink.rs + generated bink_tables.rs (scan/trees/patterns/quants/seeds): port of bink.c + binkdsp.c (release/9.1). Bundle Huffman (read_tree merge/symbols, LE static trees), read_runs/motion/block_types/patterns/colors(with col_high trees)/dcs, read_dct_coeffs tree-walk, read_residue bit-plane, Bink IDCT (A1..A4, munge row), scale_block, both version 'b' (fixed bundles + calc quant) and >'b' (per-row bundles) paths, alpha plane, plane swap for >=h.
- Synthetic: version-k fill planes incl. >=i 32-bit skip + plane swap order verified. No oracle encoder.
- Workspace: 104 test binaries green.

## 2026-12-14 — Wave-31 (part): Indeo5 decoder
- indeo5.rs + generated indeo5_tables.rs (quants/scans/rvmap from indeo5data.h + ivi.c): port of indeo5.c + ivi.c + ivi_dsp.c (release/9.1). GOP/pic/band headers, MB info with MV inheritance+scaling, coded-block RVLC decode with dequant, slant/row/col transforms + DC transforms, full/halfpel MC (delta/no-delta/avg), empty tiles, recompose53 wavelet output, buffer switching.
- Synthetic: bad-start-code + NULL-frame header paths verified (no oracle encoder; full-frame decode is code-parity).
- Workspace: 105 test binaries green.

## wave-32 (2026-12-14) - Indeo4 decoder
- Ported indeo4.c + shared ivi.c/ivi_dsp.c paths (pic/band headers, Haar+slant transforms, B-frame buffer queue, Haar recompose).
- Fixed IVI VLC placement: OUTPUT_LE codes must be bit-reversed before init_sparse_le (also fixed latent Indeo5 bug).
- Wiring: BMP_TAGS IV31/IV41/IV50, ffprobe codec names indeo2/3/4/5, mediatrans Avi container routing.
- Oracle: synthetic INTRA packet (gen2.py, ESC DC delta) decoded by FFmpeg 9.1 and Rust decoder pixel-identical (solid 112). Workspace tests green.

## wave-32 cont - Indeo2 decoder
- Ported indeo2.c: delta-table plane decode (intra/inter), canonical depth-aligned VLC with OUTPUT_LE reversal.
- Oracle cross-check: synthetic packet (run codes, solid planes) pixel-identical vs FFmpeg 9.1 indeo2 decoder.

## wave-32 cont - FlashSV decoder
- Ported flashsv.c (v1 + v2 color-depth-0/hybrid blocks, palette, diff blocks; zlibprime_curr returns PATCHWELCOME like upstream).
- Oracle: FFmpeg 9.1 flashsv-encoded red frame pixel-identical.

## wave-32 cont - batch decoders
- Added targa_y216, y41p, avrn, sgirle, bethsoftvid decoders. y41p verified against oracle-encoded packet.

## wave-32 cont - batch 2 decoders
- Added aasc, wnv1, zerocodec, mmvideo. Synthetic packet tests cover raw/intra/inter paths.

## wave-32 cont - Interplay video
- Ported interplayvideo.c: 8bpp opcodes 0x0-0xF, formats 0x06/0x11 (0x10 returns INVALIDDATA), frame history copy_from.

## wave-32 cont - ClearVideo
- Ported clearvideo.c + clearvideodata.h generated tables: DC/AC blocks, clv_dct, MV tile recursion, intra/inter frames.

## wave-33 - Text subtitle decoders
- Added ASS/SubRip/MicroDVD/MPL2/JacoSub/SubViewer/RealText/WebVTT/SAMI decoders (ASS text output in AVFrame plane 0) + htmlmarkup helper port.

## wave-34 - batch34 decoders
- Added bintext/xbin/idf, screenpresso, pgx, hdr, mss1 (+mss12 models). Synthetic verified; pgx/hdr flat paths.

## wave-35 - Targa + XPM
- Targa decoder (raw/RLE/palette/flips) oracle-verified; XPM decoder with generated color table.

## wave-36 - VMNC + TDSC
- VMNC (RFB chunks raw/hextile/cursor) and TDSC (zlib TDSF raw/JPEG tiles, DTSM cursor) decoders. Synthetic verified.

## wave-37 - DDS
- DDS decoder: uncompressed masks, PAL8 (incl 4bpp), DXT1; postproc alpha-exp/normal/ycocg/swap-alpha. Synthetic verified.

## wave-38 - GSM
- GSM 06.10 decoder (plain+MS framing), generated tables. Sample-exact vs libgsm oracle decode.

## wave-39 - aptX
- aptX/aptX-HD decoder (QMF tree, adaptive prediction, dither LFSR, parity sync). Sample-exact vs oracle.

## wave-39 cont - SBC
- SBC/msSBC decoder (CRC-8 EBU, bit allocation, joint stereo, synthesis filter). Sample-exact vs oracle.

## wave-40 - yuv4/pdv/dsd/cng
- Added YUV4, PDV, DSD (4 variants), comfort-noise decoders. Synthetic verified.

## wave-41 - XSub
- XSub bitmap subtitle decoder (timecode header, palette, interlaced RLE). Synthetic verified.

## wave-41 cont - MovText
- 3GPP timed-text decoder (tx3g extradata, styl/hlit/hclr/twrp boxes to ASS). Oracle packet verified.

## wave-42 - DVDSub
- DVD subtitle decoder (control seqs, 2/8-bit RLE, palette guess). Synthetic verified.

## wave-42 cont - PGS
- HDMV PGS decoder (palette/object/presentation/display segments, RLE). Synthetic verified.

## wave-43 - text/cc subtitles
- Raw text family (text/vplayer/stl/pjs/subviewer1) + CEA-608 closed captions (buffered pop-on/paint-on/roll-up/text modes).

## wave-44 - DVBSUB
- DVB subtitle decoder (page/region/CLUT/object/display segments, 2/4/8-bit RLE). Synthetic verified.

## wave-45 - MSP2 + VMix
- MSP2 mono RLE and vMix (Golomb DC/AC + IDCT, YUV422P) decoders. Synthetic verified.

## wave-46 - MxPEG
- MxPEG decoder via MJPEG passthrough for complete frames (MXM partial updates noted as MJPEG-bitmask dependency).

## wave-46 cont - Nellymoser (partial)
- Nellymoser decoder implemented (bands/dequant/bit-alloc/window overlap); IMDCT kernel differs from av_tx rotations - RMS-verified only, marked BLOCKED for exactness.

## wave-47 - G728
- G.728 LD-CELP decoder (hybrid windows, Levinson-Durbin LPC, codebook excitation). Synthetic verified.

## wave-48 - RA144
- RealAudio 1.0 decoder (LPC reflection interpolation, adaptive+fixed codebooks). Sample-exact vs oracle.

## wave-49 - TwinVQ (VQF)
- Full TwinVQ decoder (twinvqdec.c bitstream + shared twinvq.c core): all 9 modes
  (8-44 kHz), SHORT/MEDIUM/LONG+PPC frames, bark/codebook/LSP envelopes, stereo
  butterflies. Tables generated from release/9.1 twinvq_data.h + metasound LSP
  tables (gen_twinvq.py). IMDCT: direct f64 half-IMDCT (av_tx naive_inv layout
  [rev(y[0..N/2]), -y[N..3N/2)] x scale=-sqrt(norm/bsize)/2^15) - matches oracle
  to <1e-5 maxerr on synthetic VQF SHORT/MEDIUM/LONG/stereo fixtures.
  Key traps found: vector_fmul_window dst pairing is (k, wsize-1-k); memcpy in
  imdct_and_window does NOT advance out2 (stride = bsize); dec_lpc_spectrum_inv
  must use only n_lsp entries of the LSP buffer.

## wave-50 - 8SVX + InterplayACM
- 8SVX fib/exp: oracle-exact via synthetic IFF/8SVX fixtures (mono+stereo; stereo needs CHAN chunk >=6). First packet buffered whole; 2048-byte chunks.
- Interplay ACM: LE bitstream block decode with juggle_block + bit-carry. No oracle
  container path (MVE demuxer gone from FFmpeg); verified vs independent Python model.

## wave-50 (cont) - EVRC
- EVRC SO3 decoder (CELP, postfilter on): oracle maxerr 1.6e-6 on synthetic QCP
  RATE_FULL frames. acb_excitation writes into pitch buffer in-place (incl. the
  length+10 tail samples) - decoupling it into a scratch vec breaks history reads.

## wave-50 (cont) - G.729
- G.729/G.729D fixed-point decoder incl. postfilter+AGC: sample-exact vs oracle
  (480/480 samples) via raw-g729 synthetic packets. Key traps: FRAC_BITS=14 in
  lsp.c lsp2poly; ff_acelp_interpolate is IN-PLACE (reads see earlier writes);
  postfilter is passed pitch_delay_int[0] for both subframes.

## wave-50 (cont) - QCELP
- QCELP decoder (float): oracle maxerr 9.3e-6 on synthetic QCP RATE_FULL frames.
  Bitmap unpacking via generated tables (field ids); erasure/I_F_Q path included.

## wave-50 (cont) - SIPR
- SIPR decoder all modes (5k0/6k5/8k5/16k). RM oracle fixture blocked on
  subpacket-sync construction; synthetic smoke tests pass. lsp2polyf offset
  indexing (qa=buf+1) is a trap - C qa[i-2] maps to buf[i-1].

## wave-50 (cont) - SP5X/AMV
- SP5X/AMV decoder (recode to JPEG + MJPEG core). Oracle-verified: oracle SP5X
  decode == oracle recoded-MJPEG decode; crate matches within maxd 2 (MJPEG
  float IDCT vs integer islow debt - affects plain MJPEG too).

## wave-50 (cont) - Escape130
- Escape130 decoder: oracle-exact YUV420P (AVI 'E130' tag fixtures).

## wave-50 (cont) - MotionPixels
- MotionPixels decoder: oracle-exact RGB555. Trap: helper's YuvPixel p is
  carried across rows in C (uninitialized local semantics); vpt[y] only
  written in the gradient branch.

## wave-50 (cont) - XXAN
- Xxan/WC4 decoder: oracle-exact type0 frame (AVI 'XXAN' fixture).

## wave-50 (cont) - ATRAC1
- ATRAC1 decoder (BFU unpack/dequant, band IMDCT + QMF synthesis): oracle
  maxerr 5.8e-11. Bands use one flat buffer (C struct spill semantics);
  fmul_window wj index is win[len+j] (win pre-advanced by len).

## wave-50 (cont) - AMR-NB
- AMR-NB decoder incl DTX/CN state machine: RMS matches oracle to 5 digits
  (libopencore 12.2k tone fixture), maxerr 4.6e-3 (float reassociation).
  Traps: ff_amr_bit_reorder bit numbering (data[pos>>3]>>(pos&7), LSB-first
  per byte); pitch interpolation is in-place; ff_exp10 is 10^x not e^x.

## wave-50 (cont) - G.723.1 decoder
- g723_1.c + g723_1dec.c ported (crates/rustmpeg-codecs-audio/src/g723_1.rs,
  g723_tables.rs). Oracle (Gyan 9.1) differs from ALL fetched FFmpeg sources
  (GitHub master + release/9.1 identical) in >=5 micro-details, each found by
  black-box probing vs oracle output:
  1. Unpack reads LSB-first (get_bits_le semantics), not BE get_bits.
  2. lsp2lpc negcos loop shifts >>15 (Q15), not >>16 — fetched recurrence is
     unstable/garbage with >>16 because MULL2 expects Q15 inputs.
  3. negcos rounding sat_dadd32(1<<14,...) (not 1<<15).
  4. ACB excitation doubled: generator uses ff_g723_1_dot_product (doubling)
     inside, combine = 2*FCB + ACB.
  5. Formant postfilter stage-2 uses plain (undoubled) dot products and
     (auto0>>1) in the reflection update.
- Result: maxerr 4 LSB over 34 oracle frames (0.012% FS); frame0 SF0/SF1
  exact. A few rounding spots remain unidentified — test asserts <=4.
- comp_interp_index was initially defined but never called (ppf autocorr read
  stale audio) — wired in before ppf loop.
- libavformat/g723_1.c demuxer still PENDING.

## wave-51 - QOA + DV Audio
- QOA decoder (qoadec.c): LMS predictor, BE slices. Oracle-exact vs
  hand-crafted packets (qoaf container: 'qoaf'+BE32 duration header).
- DV Audio (dvaudiodec.c + dvaudio.h): shuffle table, 12->16 expansion.
  Oracle-exact NTSC16/PAL16/NTSC12 via hand-crafted AVI (tag 0x0215/0x0216,
  chunk id must be 00wb for stream 0).

## wave-51 (cont) - AMR-WB
- amrwbdec.c ported (amrwb.rs + amrwb_tables.rs): ISF voicing, algebraic
  tracks, pitch sharpening/enhancer, HB noise via AVLFG, DTX/CN state
  machine. Oracle (libvo_amrwbenc 23.85k tone via raw .awb): maxerr 5.8e-6.
- Traps: pitch interpolation in-place; ff_amrwb_lsp2lpc qa[-1] buf trick;
  3GP reference has priming trimmed (use raw .awb for alignment).

## wave-51 (cont) - DST
- dstdec.c ported (dst.rs): arithmetic decoder (ac_get), Golomb-coded
  filter/prob tables, predictor + status shift. MODEL-verified vs Python
  encoder implementing the identical ac state machine (convention: e=1 is
  the LOWER subinterval). No DST encoder/container in oracle to cross-check.

## wave-51 (cont) - TAK
- takdec.c + tak.c + takdsp.c ported (tak.rs): LE bitreader, xcode
  segments, Levinson LPC synthesis loop, decorrelation modes 0-7.
- Oracle-exact on hand-crafted .tak files (tBaK + STREAMINFO metadata,
  CRC24 BE): mono silence, last-frame raw path, stereo dmode0, LPC
  subframe with zero predictors.
- C bug noted: residues memcpy in synthesis loop over-reads past the
  544-entry array (values overwritten before use) — clamped in Rust.

## waves 49-51 summary (session checkpoint)
- wave-49: TwinVQ (commit e93b56f, earlier session segment)
- wave-50: 8SVX, InterplayACM, EVRC, G.729/D, QCELP, SIPR, SP5X/AMV,
  Escape130, MotionPixels, XXAN, ATRAC1, AMR-NB, G.723.1 (maxerr 4 LSB;
  oracle differs from fetched sources in 5 micro-details, all derived)
- wave-51: QOA, DV Audio, AMR-WB (maxerr 5.8e-6), DST (model-verified)
- Parked (code in tree, unregistered, tests ignored, IN_PROGRESS):
  * JPEG-LS (jpegls.rs): rows 0-1 exact; run-mode bit consumption
    (ff_log2_run) unresolved offline.
  * SpeedHQ (speedhq.rs): macroblock row 0 exact; ~2-bit desync at
    macroblock row 1 (DC/RL consumption).
  * H.261 (h261.rs): GOB1-2 + most of GOB3 exact; 1-bit drift in
    escape-heavy block at GOB3 MB33.
  * Nellymoser (earlier): RMS-ok, IMDCT layout mismatch (BLOCKED).
- Next up when resuming: E-AC-3 (extend ac3.rs; fixture ready at
  .tools/probe/tone.eac3.mp4, 192k mono tone, frames 768B), then
  ATRAC3+, APE, iLBC, Vorbis, WMA2, DTS, JPEG2000, H.263/MPEG4.
- Oracle is Gyan FFmpeg 9.1; fetched GitHub release/9.1 sources differ
  from the binary in several codecs (proven: G.723.1 LE unpack etc.).
  Trust oracle probes over fetched source when they conflict.

## wave-51b — E-AC-3 (2026-12-15)
- [DONE] libavcodec/eac3dec.c → ac3.rs: ff_eac3_parse_header syntax flags (exp LUT via EAC3_FRM_EXPSTR, AHT determination, SNR strategy, transient skip, SPX atten codes, block-start skip), SPX strategy/coords/apply (copy sections, RMS, notch, noise blend via seeded LFG), AHT coefficient decode (VQ/GAQ remaps, idct6 COEFF_0/1/2), hebap tab, dependent-frame + substreamid rejection, reduced-rate path.
- Tables: ac3_tables.rs EAC3_* blocks (from release/9.1 eac3_data.c; hebap4 upstream lists 31/32 rows — last row zero-filled per C semantics, padded in generator).
- Oracle: crates/rustmpeg-codecs-audio/tests/oracle_eac3.rs — 16x768B frames from tone.eac3.mp4 vs oracle f32 decode; maxerr 1.2e-7 after 256-sample priming offset (block 0 zero-delay). AC-3 regression tests still pass.
- Registered AV_CODEC_ID_EAC3 in ffprobe_main.rs + mediatrans.rs; Ac3Decoder::new_eac3().

## wave-52 — iLBC (2026-12-15)
- [DONE] libavcodec/ilbcdec.c → ilbcdec.rs (+ ilbc_tables.rs from release/9.1 ilbcdata.h): unpack_frame (20/30ms), LSF dequant/stability, lsf2poly chain, state_construct (MA+AR circular conv), codebook (plain/interpolated/filtered branches), PLC loss path, xcorr lag, HP output filter. Enhancer unused upstream (s->enhancer==0).
- Oracle: 50x38B libilbc frames vs native decode — sample-exact (maxerr 0).
- Key traps found by probing: ilbc_gain[] = {gain5,gain4,gain3} (stage order reversed vs intuition); filter_arfq12 reads separate in/out buffers and C computes coef0*in - (unsigned)sum so wrapping matters for saturated values; get_lsp_poly truncates high/low to int16_t; codebook MA reads mem[memIndTest+4-j] so headroom history isn't zero.
- Registered AV_CODEC_ID_ILBC in ffprobe_main.rs + mediatrans.rs.
- Fixture note: oracle has NO ape/atrac3plus encoders; libilbc works (mode from block_align or packet size).

## wave-53 � MPEG-TS (2026-12-15)
- [DONE] libavformat/mpegts.c + mpegtsenc.c -> new crate rustmpeg-formats-mpegts (demux 75KB, mux 52KB, audio_frames ADTS/AC-3, crc32). Qoder's in-flight work; verified on resume: 14 unit + 7 oracle tests pass (ffprobe packet match for h264/aac, h264/ac3, mpeg2/mp2; ffmpeg remux of our TS).
- Registering: workspace member added; lock released.


## wave-54a - APE (2026-12-15)
- [DONE] libavcodec/apedec.c -> apedec.rs: range coder, 3990 entropy decode, 3950 predictor (mono/stereo), adaptive filter incl. 3990 order-16. Oracle: tests/oracle_ape.rs 4 synthetic frames (20/100/200/400 samples, mono 16-bit v3990 fset1 fracbits11) vs ffmpeg 9.1: 720 samples, 0 mismatches. Two traps fixed: scalarproduct_and_madd_int16 multiplies delay by OLD coeff then updates coeff with madd; predictor_decode_mono_3950 keeps previous currentA in buf[YDELAYA] for adaptcoeffs (don't overwrite before update).
- Fixture packets generated by .tools/my/ape_gen8.py mirroring FFmpeg APE range encoder; demuxer libavformat/ape.c still PENDING.


## wave-54b - libavfilter batch (2026-12-15)
- [DONE] libavfilter/vf_negate.c, vf_colorlevels.c, af_biquads.c (highpass/lowpass), af_afade.c -> filters3.rs (+ filters.rs dispatch). 17 new oracle tests; byte-exact video and s16 audio, f32 biquad/afade max abs err 0 vs ffmpeg 9.1.


## wave-54c - H.263 (2026-12-15)
- [DONE] libavcodec/h263dec.c, ituh263dec.c, h263.c, h263data.c, h263dsp.c -> h263.rs/h263_impl.rs/h263_tables.rs. Full H.263/H.263+ decoder (I/P/B, PB-frames, 16x16+8x8 MV, AIC-capable headers, GOB resync, loop filter, half-pel MC with edge emulation, reference picture management).
- Oracle: tests/oracle_h263.rs - 3-frame QCIF (I+2P with MC) vs ffmpeg 9.1: all frames pixel-exact (maxdiff 0).
- Bugs found and fixed while integrating: (1) VLC fill was LSB-aligned; FFmpeg big-endian reader needs MSB-aligned build_table; (2) RL last-marker run must keep the +192 until the (run-1)&63 redo, not be masked; (3) INTER_LEVEL entries 59..63 were rotated; (4) next_pic must become the decoded picture (reference was cloned before decode); (5) pix_op8 used the edge-buffer stride for the destination plane; (6) ff_update_block_index missing (block_index never advanced); (7) mid_pred returned A instead of the median.
- Deliberate limits documented in h263.rs: no error concealment (partial frame output on slice error), OBMC flag parsed but not applied, only AV_CODEC_ID_H263/H263P.


## wave-54d - FLV (2026-12-15)
- [DONE] libavformat/flvdec.c + flvenc.c + flv.h -> new crate rustmpeg-formats-flv (tags.rs, amf.rs, demux.rs, mux.rs). Demux covers FLV1/VP6/H264/HEVC/VVC/AV1/VP9, AAC/MP3/ADPCM/PCM/Nelly/Speex/mu-law/A-law, AMF0 onMetaData, prev-tag resync, extradata/cts/keyframes. Mux covers single-track legacy FLV with post-patched metadata. Oracle: 2 fixtures vs ffprobe packets/streams; mux output roundtrips and decodes with ffmpeg 9.1 (23 tests).


## wave-54e - DTS core (2026-12-15)
- [DONE] libavcodec/dca.c, dcadata.c, dca_sample_rate_tab.c, dcahuff.c, dcadct.c, dcaadpcm.c, dcadsp.c, synth_filter.c -> dca.rs + dca_tables.rs (369KB core tables).
- [IN_PROGRESS] dca_core.c + dcadec.c: core substream decode fully working (oracle PASS); XCH/XXCH/X96, EXSS, XLL, LBR, fixed-point output path not ported.
- Oracle: tests/oracle_dca.rs - stereo 48k 10 frames maxerr 4.47e-8 (rel RMS 1.25e-7); 5.1(side) 48k 2 frames maxerr 2.98e-8 (rel RMS 9.94e-8). FLTP float output matching upstream default (WAV channel order).
- Notes: upstream 9.1 names dca_data.c as dcadata.c and dca_sample_rate_tab.h; native dca encoder (experimental) used for fixtures.


## wave-54f - Vorbis (2026-12-15)
- [DONE] libavcodec/vorbisdec.c + vorbis.c + vorbis_data.c -> vorbis.rs + vorbis_tables.rs. Full decode: headers, codebooks, floors 0/1, residues 0/1/2, coupling, IMDCT overlap-add, block switching, FLTP. Local LSB-first multi-level VLC.
- Oracle: mono/stereo 44.1k maxerr 4.5e-8, 22.05k block-switch maxerr 2.4e-7 (f32 rounding vs av_tx FFT). Traps: vector_fmul_window descending factor uses win[2*len-1-k]; floor_ptr is the max-blocksize plane; maximum_class==-1 means no class data; ff_inverse[d]=ceil(2^32/d).


## wave-54g - H.261 (2026-12-15)
- [DONE] libavcodec/h261dec.c + h261data.c -> h261.rs (self-contained: headers, GOB structure, MBA/MTYPE/MV/CBP/TCOEFF, intra DC + RL, MC+IDCT, skipped-MB fill). Oracle: QCIF gradient pixel-exact (maxdiff 0).
- Fixes: RL run must be table_run+1 (rl.c); the old per-coefficient i+=1 masked it except for the first coefficient (which overwrote DC). Row-wise IDCT gather for last MB row. Test un-ignored.


## wave-54h - WMA1/WMA2 (2026-12-15)
- [DONE] libavcodec/wmadec.c + wma.c + wma_common.c + wma_freqs.c -> wma.rs + wma_tables.rs. Extradata flags2, exponent bands (hardcoded + critical-freq fallback), noise coding, coef/exp VLC, LSP->curve, full IMDCT, window/overlap-add, bit reservoir, EOF flush.
- Oracle: wmav2 44.1k mono 3.7e-8; wmav2 16k stereo distinct L/R 3.0e-7; wmav1 44.1k mono 3.7e-8 (rel RMS ~1.1e-7, priming 2*frame_len dropped). Traps: exponent fill for non-multiple-of-4 bands; VLC codes must be sorted before prefix grouping; full IMDCT layout; frame_out carries half a frame of overlap.


## wave-54i - JPEG 2000 (2026-12-15)
- [DONE] libavcodec/jpeg2000dec.c, jpeg2000.c, jpeg2000dwt.c, jpeg2000dsp.c, mqcdec.c -> jpeg2000.rs (+ 35 fixtures). Full Part 1 decoder: JP2 boxes + raw codestream, all main markers, multi-tile, packet headers/tag trees/MQ, EBCOT (VSC/RESET/TERMALL/BYPASS/SEGSYM), 5/3 + 9/7 float/int DWT, RCT/ICT, DC shift, subsampling; GRAY8/RGB24/YUV420P/422P/440P/444P.
- Oracle: 17 tests - lossless byte-exact; lossy 9/7 float/int maxdiff 0; RLCP/RPCL/PCRL/CPRL byte-exact; negative tests (HTJ2K/16-bit rejected; truncated/garbage never panic).
- Traps: tag-tree first call for layno>0 still consumes bits; bandno parity offset; upstream length is uint16_t; DWT line-buffer base offset; 9/7 float uses f32 constants on decode but double on encode.


## wave-54j - MPEG-PS (2026-12-15)
- [DONE] libavformat/mpeg.c -> rustmpeg-formats-mpegps (demux.rs, elementary.rs, parsers.rs). MPEG-1/2 PS + VOB: pack/system headers, PSM, PES (MPEG-1/2, unbounded video, 33-bit PTS/DTS), DVD private streams (NAV, AC-3, LPCM, MLP, DTS), Sofdec/IMKH, 2048 padding, stream discovery + codecpar probing, AVSTREAM_PARSE_FULL packetization.
- Oracle: 10 tests vs ffprobe 9.1 - raw packets exact, parsed per-stream match, payloads byte-equal to -c copy and decode cleanly. Remaining: seek/index, VobSub demuxer, H264/HEVC PS parsers (documented).
- Traps: ff_combine_frame must not truncate and must reset pc->index; AC-3 sync uses u8[1..8] of the 8-byte window; MPEG-1 repeat_pict/has_b_frames.

## wave-54k - APE demuxer (2026-12-15)
- [DONE] libavformat/ape.c -> new crate rustmpeg-formats-ape (demux.rs, ape_tag.rs, bytes.rs). Modern v3.98-3.99 + legacy v3.80-3.97 headers, seektable frame table with skip alignment, packets [nblocks][skip][data] (matches the APE decoder's contract byte-for-byte), APE tag read path, leading junk/ID3v2 via junklength, seektable seek, duration.
- Oracle: 20 tests - 34 fixtures (21 real files from .tools/probe/w52 + 13 hand-built) match embedded ffprobe 9.1 output exactly (stream params, extradata, all packets, tags). Binary tag fields skipped; no APE muxer.


## wave-55a - SpeedHQ (2026-12-16)
- [DONE] libavcodec/speedhqdec.c + speedhq.c -> speedhq.rs. SHQ0/2/4 byte-exact at 64x48 for 420/422/444; alpha/border/interlaced paths implemented but untested (encoder limits). 7 tests (3 oracle + 4 error-path).
- Fixes vs parked state: escape index desync (no extra i+=1; RL run includes +1), FFALIGN(width,16) plane stride, exact slice validation, real fixtures (old shq_ref.hex was 1024 zero bytes and the test was ignored). LE VLC conventions: DC = OUTPUT_LE only; RL/alpha = VLC_INIT_LE.


## wave-55b - ALAC (2026-12-16)
- [DONE] libavcodec/alac.c + alacenc.c + alac_data.c + alacdsp.c -> alac.rs. Decoder: elements SCE/CPE/LFE/END, adaptive rice with zero runs, adaptive FIR (type-15 double pass), interlace, extra bits, 16/20/24/32-bit, 1-8ch, s16p/s32p. Encoder: verbatim/fixed/LPC (levels 0-2) with ported Levinson-Durbin, cookie generation.
- Oracle: 8 tests - 5 decoder fixtures sample-exact; encoder roundtrips exactly and is byte-identical to ffmpeg 9.1 alac encoder for 16-bit stereo (all levels), 24-bit stereo/mono.


## wave-55c - libavfilter batch 2 (2026-12-16)
- [DONE] vf_eq.c, vf_hue.c, vf_hqdn3d.c, af_atempo.c -> filters4.rs (+ filters.rs dispatch). 17 oracle tests.
- eq/hue/hqdn3d byte-exact (incl. 10-bit + temporal history); atempo WSOLA f32 max abs err 0, s16 exact. Trap: yae_clear must run after fragment realloc in atempo.


## wave-55d - Ogg demuxer (2026-12-16)
- [DONE] libavformat/ogg/demuxer.c + demuxer/{vorbis,opus,flac,theora}.c, libavcodec/vorbis_parser.c + xiph.c, vorbis comment reader -> new crate rustmpeg-formats-ogg (demux.rs, codecs.rs, vorbis.rs, vorbiscomment.rs, opus.rs, flac.rs, theora.rs). Page/CRC parser, packet assembly across pages, chained streams, granule->PTS, duration probe; Vorbis/Opus/FLAC/Theora mapping + extradata.
- Oracle: 11 fixtures vs embedded ffprobe 9.1 records (streams + extradata bytes + every packet) - 11 tests. Not ported: seek/timestamp, skeleton, speex/ogm/dirac/vp8, Ogg muxer.


## wave-55e - TIFF (2026-12-16)
- [DONE] libavcodec/tiff.c + tiff_common.c -> tiff.rs. Classic TIFF IFD walk (SubIFD retry), raw/PackBits/LZW/Deflate, multi-strip, planar, YCbCr, predictors 2/3, palette, WhiteIsZero, CMYK, Bayer, gray12, YA, RGB48/RGBA64, float RGB. Rejected (documented): DNG, CCITT fax, JPEG strips, LZMA, tiled non-DNG, metadata.
- Oracle: 9 tests, 45 fixtures byte-exact vs the native decoder. Traps: LZW end_code must not be cleared on the_end; width grows at slot >= top_slot-1; palette words are 0xFFRRGGBB; pal8 rawvideo = indices then palette.


## wave-55f - JPEG-LS (2026-12-16)
- [DONE] libavcodec/jpegls.c + jpeglsdec.c -> jpegls.rs. Full 8-bit gray/RGB JPEG-LS: run + regular mode, ILV=0 multi-SOS and ILV=1, LSE type 1, near-lossless, point transform, restart intervals.
- Oracle: 23 embedded cases + never-panic test, exact vs ffmpeg 9.1 (plus a 150-case randomized stress batch during development).
- Root causes of the parked drift: wrong ff_log2_run table; LSE marker parsed as 0xCC instead of 0xF8 with shifted fields; FF 00 unescaped as 8-bit instead of the JPEG-LS 15-bit stuffed code; 32-bit cache window too narrow for the Golomb fast path; only the first SOS decoded; ad-hoc restart arithmetic.


## wave-55g - AC-3 encoder (2026-12-16)
- [DONE] libavcodec/ac3enc.c + ac3enc_template.c (float) + ac3enc_float.c + ac3dsp.c encoder helpers -> ac3enc.rs (Ac3Encoder, Encoder trait): KBD MDCT, coupling strategy/phase/coordinates, rematrixing, exponent strategy/encoding, masking + CBR SNR search, mantissa quant, BSI/audio blocks/CRC1+CRC2, 44.1k frame adjustment.
- Oracle: 7 tests - roundtrip via our AC-3 decoder gain 1.0 rel RMS 4e-5..2e-3, CRC property, golden hash; system ffmpeg 9.1 decodes all fixtures at unity gain. 48/44.1/32k, mono..5.1, 32-640kbps. Limits: AC-3 only, no dynrange/delta bit alloc, long blocks only.
- Traps: 9.1 av_clip_uintp2 saturates negatives; 44.1k 834/836 frame alternation; ceil((n+256)/1536) delay frames.


## wave-55h - ATRAC3+ (2026-12-16)
- [DONE] libavcodec/atrac3plus.c + atrac3plusdec.c + atrac3plusdsp.c -> atrac3plus.rs + atrac3plus_tables.rs. Channel units, word lengths, scale factors, code tables, spectrum, gain control, GHA tones, power compensation, IMDCT, IPQF, joint stereo, multichannel maps, FLTP.
- Oracle: 5 tests - stereo 44.1k 9.3e-9, mono 1.9e-9, rich prefix 7.5e-8; offline ~3600 frames of 7 real samples worst 1.8e-7. Limits: no AL lossless residual, no channel-unit extension, GHA amplitude mode 0 (upstream rejects).
- Caveat: one GHA tone frame (0111019293.aa3 pkt 870) hits Too many tones in this port and a from-source reference while the Gyan binary decodes it; tables identical - likely upstream build/UB-dependent behaviour.


## wave-56a - libavfilter batch 3 (2026-12-16)
- [DONE] vf_unsharp.c, vf_gblur.c, af_compand.c, af_aecho.c -> filters5.rs (+ filters.rs dispatch). 17 oracle tests.
- unsharp/gblur byte-exact (8-16 bit; gblur fixtures use -cpuflags 0 because the x86 SIMD path diverges from C at row starts - we follow C); compand max abs err 0, aecho f32 max abs err 0 / s16 exact.


## wave-56b - Ogg muxer (2026-12-16)
- [DONE] libavformat/ogg/muxer.c + muxer/{vorbis,opus,flac,theora}.c + vorbis/comment/writer.c -> rustmpeg-formats-ogg/src/mux.rs + vorbiscomment.rs. Page writer with CRC, granule-ordered queue, serials, EOS, Theora granule packing, Opus pre-skip.
- Oracle: 19 tests total (12 unit + 3 mux oracle + 4 demux oracle). Our remux is BYTE-IDENTICAL (MD5) to ffmpeg 9.1 ogg muxer for all 11 fixtures incl. multi-stream and chained.


## wave-56c - ADPCM + G.722 encoders (2026-12-16)
- [DONE] libavcodec/adpcmenc.c -> adpcm.rs (IMA WAV/QT/SSI/ALP/APM/WS/AMV, MS, Yamaha, ARGO; block_size option, cross-frame state) and libavcodec/g722enc.c -> g722.rs (QMF + 6/2-bit sub-band ADPCM, 64 kbps).
- Oracle: 17 + 4 tests - encoder packets byte-identical to ffmpeg 9.1 for IMA WAV/QT/MS/Yamaha mono+stereo and G.722 320/321-sample frames; SHA-256 hashes for the other ADPCM variants; multi-frame continuity; decode roundtrips.
- Not ported: ADPCM_SWF, trellis search (documented).


## wave-56d - Nellymoser un-blocked (2026-12-16)
- [DONE] libavcodec/nellymoserdec.c + nellymoser.c -> nellymoser.rs. Root causes: (1) AVLFG was a single LCG - upstream is an MD5-seeded 24/55 lagged Fibonacci; (2) ff_nelly_get_sample_bits lost C's short/i16 truncation and double exp2/SQRT1_2/sine-window math; (3) the IMDCT was not av_tx. Now the exact av_tx FLOAT MDCT (gen_exp, split-radix revtab, 64-pt SR FFT, pre/post rotation) is ported and bit-exact vs the C path.
- Oracle: maxerr 2.24e-8, RMS 0.08199853 vs 0.08199852 (residual = oracle AVX2 FMA codelets; -cpuflags 0 agrees bit-exactly).


## wave-56e - WMA Pro (2026-12-16)
- [DONE] libavcodec/wmaprodec.c -> wmapro.rs + wmapro_tables.rs. Full WMA Pro 1-8ch decoder: header/extradata, sfb layout + resample matrix, bit reservoir across packets, tiling, coupling/rotation matrices, scale factors, vec/run-level VLC, IMDCT, overlap-add, trim, FLTP.
- Oracle: real FATE samples (downloaded from fate-suite.ffmpeg.org; no local sample existed) - 2ch maxerr 9.3e-9, 5.1 3.0e-8; offline full samples 5.96e-8 / 5.22e-8.
- Traps: decode callback returns consumed bytes (many frames per packet); save_bits advances in both branches; put_bits_count != num_saved_bits; run-level wrap mask; scale-factor pointer before swap; first frame dropped; av_float2int unsigned on vec1 escape.


## wave-56f - OpenEXR (2026-12-16)
- [DONE] libavcodec/exr.c + exrdsp.c + half2float.c + float2half.c -> exr.rs. Full EXR decoder: header attrs, scanline + tiled blocks, offset-table recreation, NONE/RLE/ZIPS/ZIP/PIZ/PXR24/B44/B44A/DWAA/DWAB, HALF/FLOAT/UINT -> GBRP/GBRAP/GRAY/YA F16/F32 + RGB48/RGBA64/GRAY16/YA16, display-window crop.
- Oracle: 6 tests / 24 embedded images byte-exact; extra dev-time checks vs real OpenEXR images (PIZ/PXR24/tiled/multipart/lineOrder) byte-exact except 17/790k DWA half samples at 1 ulp (native float16 rounding vs portable table).


## wave-56g - MPEG-1/2 video (2026-12-16)
- [DONE] libavcodec/mpeg12dec.c + mpeg12.c -> mpeg12.rs (mpeg12_tables.rs extended with MPEG-2 RL/MB/MV tables). MPEG-1/2 I/P/B, 4:2:0/4:2:2/4:4:4, frame + field pictures, frame/field/16x8/dual-prime MC, interlaced DCT, alternate scan, intra VLC, non-linear qscale, parser packetizer.
- Oracle: 12 tests, every frame pixel-exact (maxdiff 0). Extras: 37-byte/4096-byte feeding, never-panic, flush; older TS/PS fixtures exact offline. Not ported: error concealment, CC/AFD/stereo3d side data, gray/lowres/skip_frame, IPU (documented).


## wave-56h - MPEG-4 Part 2 (2026-12-16)
- [DONE] libavcodec/mpeg4videodec.c + mpeg4video.c -> mpeg4.rs (+ mpeg4_tables.rs from mpeg4data.h). VOL/VOP/GOP/user data, I/P/B/S MB parse incl. 4MV and direct mode, DC/AC prediction, block decode with 3 escapes, MPEG-4/H.263/MPEG-2 dequant, half-pel MC, B reorder, video packets, partitions A/B/C.
- Oracle: 4 tests pixel-exact (maxdiff 0): simple, B-frames, mpeg_quant+4MV+B, video packets; offline matrix exact too. Declined: GMC, interlaced, qpel, studio, non-rect, scalability, RVLC, packed B, concealment. Known limit: one data-partitioned >64x48 case has a single-coefficient deviation.
- Traps: MB_TYPE_BIDIR_MV is FORWARD|BACKWARD; SLICE_END reconstructs once; get_xbits is the MPEG signed code; DC VLC built from only the first 10 of 13 codes.



## wave-57a - AIFF / AIFF-C demuxer + muxer (2026-12-16)
- [DONE] libavformat/aiff.c + aiffdec.c + aiffenc.c -> rustmpeg-formats-aiff (aiff.rs, demux.rs, mux.rs). FORM/AIFF/AIFF-C, FVER, COMM (80-bit extended sample rate), SSND, NAME/AUTH/(c) /ANNO metadata, wave extradata, CHAN native/bitmap layouts, APCM, APPL/stoc VADPCMCODES, PCM/float/A-law/mu-law/ADPCM/GSM/QDM/QCELP tags, ff_pcm_read_seek block alignment, mux trailer fixups.
- Oracle: 6 ffmpeg 9.1 fixtures (mono16, stereo16le sowt AIFC, stereo24 multipacket, 5.1 with CHAN, 4 metadata chunks, odd s8 padding) - demux packet sizes/durations/PTS + metadata + seek parity, and remux output BYTE-IDENTICAL to ffmpeg 9.1 for all 6. Plus 10 unit tests (probe, header, tags, CHAN, mux layout).
- Documented limits: ID3v2 chunk parsing skipped (no APIC/chapter extraction); mux write_id3v2/APIC not implemented (default off); format metadata exposed on stream 0 metadata (AVFormatContext has no format dict). CLI wiring deferred (crate-level oracle tests, like recent format waves).


## wave-57b - Apple CAF demuxer + muxer (2026-12-16)
- [DONE] libavformat/caf.c + cafdec.c + cafenc.c -> rustmpeg-formats-caf (caf.rs, demux.rs, mux.rs). desc/chan/data/pakt/info/free/kuki (ALAC old+new cookie, FLAC dfLa, Opus synthetic OpusHead, raw extradata), lpcm -> PCM codec mapping through ff_get_pcm_codec_id with (flags^2)|4, variable packet table index, AV_PKT_DATA_SKIP_SAMPLES for priming/remainder, read_seek (constant-size and indexed), muxer desc/chan/kuki/info/pakt/data with codec_flags + samples_per_packet and trailer data-size patch.
- Oracle: 6 ffmpeg 9.1 fixtures (pcm_s16be mono, pcm_s24le stereo, pcm_f32be mono, 5.1 with chan chunk, pcm_s8 mono, title metadata in info chunk) - stream/packet/metadata parity and remux BYTE-IDENTICAL to ffmpeg 9.1 for all 6. Plus 9 unit tests (incl. variable packet table + info metadata + probe).
- Documented limits: AAC kuki esds parse not ported (stored as raw extradata); chan custom descriptions skipped; info metadata exposed on stream 0 metadata; CLI wiring deferred.

## wave-57c - Sun AU / SoX demuxer + muxer (2026-12-16)
- [DONE] libavformat/au.c -> rustmpeg-formats-au. .snd and .SoX: probe (all five header words nonzero), unknown size 0xFFFFFFFF, annotation -> stream 0 metadata, full codec-tag map incl. G722/G726LE, literal ff_pcm_read_seek port, av_get_audio_frame_duration2 packet durations, SoX fixed-header/comment semantics, mux trailer patches.
- Oracle: 7 unit + 12 ffmpeg 9.1 fixtures (s16be/s24be/f32be/mulaw/alaw+meta/multipacket seek/G722 + four SoX): codecpar, timing, metadata, packet fields, EOF, seek parity, remux BYTE-IDENTICAL all 12.
- Traps: read_annotation must run after new_stream (upstream writes format metadata); SoX header_size = 28 + comment_size but the magic makes the physical header 32 bytes; packet duration comes from av_get_audio_frame_duration2 (G722 200 B -> 400 samples); data_offset = avio_tell() after read_header.


## wave-57c - ATRAC3 decoder (2026-12-16)
- [DONE] libavcodec/atrac3.c + atrac.c -> atrac3.rs. RIFF/WAV + RealMedia extradata (RM descrambling), SINGLE/JOINT_STEREO 1-8ch, VLC/LUT sound units, tonal components, gain control/compensation, QMF, IMDCT/overlap-add, joint-stereo matrixing, 1024 samples/ch/frame FLTP.
- Oracle: 8 tests on official FATE WAVs (js066 block_align 192, s105 304, s132 384): maxerr <= 1.2e-7 vs ffmpeg 9.1 f32 (direct f64 IMDCT vs C float FFT), RMS exact to 7 digits; garbage/truncated/unknown-extradata rejection.
- Traps: ff_atrac_iqmf writes 2*nIn and aliases input/output; FATE WAVs end mid-frame (drop trailing partial packet); av_tx FULL_IMDCT 256 is a 512-output half-transform placement, not a naive 512-point IMDCT; INTERPOLATE uses a double 0.125; RM unaligned descrambling is upstream OOB (only the aligned AVPacket case reproduced).


## wave-57c - Creative Voice (VOC) demuxer + muxer (2026-12-16)
- [DONE] libavformat/voc.c + vocdec.c + vocenc.c + voc_packet.c -> rustmpeg-formats-voc. Blocks 1/2/3/4/5/6/7/8/9, block-8 rate divisor, block-9 new-style header, continuation spanning with 2048-byte packets, index/seek, muxer codec-tag re-derivation.
- Oracle: 10 unit + 11 tests over 10 fixtures (u8/s16 mono+stereo, a-law, block-8 stereo, ADPCM SBPRO_4, misc/zero-size/new-style): probe/codecpar/timing/packets/EOF/seek; remux BYTE-IDENTICAL for 6 encoder fixtures and exact ffmpeg remux bytes for the 4 transforming cases.
- Traps: block-8 codec byte ignored; block-1 resets channels to 1; zero length = rest of file; an index entry is appended even on the EOF read but NOPTS entries are rejected (ADPCM ends with one entry); avio_r8 returns 0 at EOF; muxer tag is always re-derived from codec id.


## wave-57c - Yamaha SMAF (MMF) demuxer + muxer (2026-12-16)
- [DONE] libavformat/mmf.c -> rustmpeg-formats-mmf. MMMD probe, chunk skip (CNTI/OPDA/AspI), MTR/MTSQ/ATR/Atsq/Awa, varlength sizes, rate codes, mono/stereo, 4096-byte packetization, muxer header/track + strict-2 stereo + bitexact branch.
- Oracle: 12 unit + 8 tests over 8 fixtures (8/11.025/44.1 kHz, mono/stereo, multipacket/tail, AspI, bitexact): codecpar/timing/packets/EOF; all remux BYTE-IDENTICAL.
- Traps: ATR size = file_end-atrpos (spans Atsq+Awa+audio); bit_rate = rate*4 with no channel factor; Atsq reserves 16 bytes but overwrites <=12; MMMD size counts from offset 8; non-bitexact output embeds VN:Lavf63.16.100.


## wave-57c - MLP / TrueHD decoder (2026-12-16)
- [DONE] libavcodec/mlpdec.c + mlpdsp.c + mlp.c + mlp_parse.c -> mlp.rs. Major sync MLP=0xF8726FBB / TrueHD=0xF8726FBA, group1/2 rates, channel arrangements 1-8 (5.1/7.1), TrueHD chanmaps/modifiers/extension, restart+checksum, FIR/IIR adaptive filters, Huffman codebooks 0-2, primitive matrices, 0x31ea/0x31eb noise, parity, EOS trim, downmix, S16/S32 output.
- Oracle: 7 tests (MLP mono16/stereo24/5.1, TrueHD 5.1/5.1-downmix/FATE atmos 7.1) - ALL max error 0; offline full streams bit-exact (128/805 frames, all six rates 44.1-192 kHz).
- Traps: sync words are MLP=BB/TrueHD=BA; IIR keeps 4 of 8 state entries; filter history from MAX_BLOCKSIZE-blocksize; 0x31ea seed_shr7 truncates u16; rematrix uses matrix index column; negative lsb shifts need wrapping; substream loop re-reads max_decoded_substream (downmix shrinks it); restart checksum reads one byte past span; av_crc tables byte-swapped; peak_bitrate int overflow; nonrestart bit must differ from is_major_sync_unit.


## wave-57c - Sony Wave64 (W64) demuxer + muxer (2026-12-16)
- [DONE] libavformat/w64.c -> rustmpeg-formats-w64 (GUIDs from w64.c, header/packet/seek logic from wavdec.c, mux from wavenc.c/riffenc.c, PCM helpers from pcm.c/riffdec.c).
- Oracle: 11 unit + 10 fixtures (mono16, stereo16 multipacket, s24/s32 extensible, f32/f64/mulaw/alaw fact, u8 padding, long multipacket): probe/codecpar/timing/packets/EOF/seek; all 10 remux BYTE-IDENTICAL.
- Traps: data chunk size includes alignment padding (pad demuxed as audio); RIFF size field = whole file size; chunk sizes include the 24-byte GUID header; tag1+8bit resolves PCM_U8 via unsigned fallback; tag1 s24/s32 mux extensible while tag3 f64 stays plain; data_ofs 0 is the no-data sentinel; summarylist is demux-only.


## wave-57c - filter batch 6: fade, drawbox, vignette, colorbalance (2026-12-16)
- [DONE] libavfilter/vf_fade.c + vf_drawbox.c + vf_vignette.c + vf_colorbalance.c -> filters6.rs (plus an av_expr evaluator subset). Full option tables, expressions, 8/10-bit and packed/planar paths.
- Oracle: 36 byte-exact tests (ffmpeg 9.1, -cpuflags 0): fade frame/time/both/alpha/rgb/yuv444; drawbox defaults/fill/expr/invert/clip/replace; vignette default/backward/eval/nodither/aspect; colorbalance all/pl/extremes/10-bit.
- Traps: vignette dither is an LCG (dither*1664525+1013904223), one step per sample, not AVLFG; angle rounds through av_clipf f32 before f64 cos; fade alpha only touches the alpha plane; YUV black=16 and chroma constant 8421367; drawbox alpha truncates (red@0.5 -> 127), t=fill is INT_MAX; expressions are evaluated 6 times with re-parsing.


## wave-57c - Theora/VP3 decoder un-blocked (2026-12-16)
- [DONE] libavcodec/vp3.c + vp3dsp.c -> vp3.rs (+ vp3_tables.rs). Theora headers, frame header, quant/coded-fragment lists, tokens, DC/AC prediction, dequant, IDCT, MC (whole/half-pel, FOURMV, chroma averaging), loop filter, golden/last refs, 4:2:0/2:2/4:4 8-bit.
- Oracle: 10 tests, six clips PIXEL-EXACT (maxdiff 0): basic 64x48, motion 96x80, crop 100x70, noise 128x96 yuv444, 4:2:2 160x120, 4:4:4 80x64; plus headers path and malformed never-panic.
- Root causes: MC source base double-added data_offset; keyframe fragment lists were emptied each frame but C caches them (num_kf_coded_fragment + separate kf/non-kf lists); output was vertically mirrored (negative-stride writes are already top-down); golden captured before render instead of after; MV VLC symbols u8-wrapped vs int -31; RSHIFT is rounded; int16 wrapping (not saturation) in IDCT/qmat.


## wave-57d - HuffYUV/FFVHuff + Ut Video encoders (2026-12-16)
- [DONE] libavcodec/huffyuvenc.c + huffyuvencdsp.c + lossless_videoencdsp.c -> huffyuv.rs; libavcodec/utvideoenc.c -> utvideo.rs.
- Oracle: 13 + 10 fixtures BYTE-IDENTICAL to ffmpeg 9.1 (predictors left/median/plane/none, context mode, interlace, slices, many widths, rgb24/bgra/gray/gbrp/gbrap/yuv 4:2:0/2:2/4:4/10-bit); decode roundtrips exact for 8-bit.
- Traps: bswap 32-bit word layout after MSB-first write, 31 padding bits after size, ceil(bits/32) truncation; ff_huff_gen_len_table uses strict > tie-break with INT64_MAX+min1v reinsertion; context tables from pre-halving stats; sub_left_prediction switches scalar/diff_int16 at 32 samples; Ut Video pads slices to 32 bits, slices offsets cumulative, luma boundaries even-masked (4:2:0), RGB bottom-up; GBRAP alpha flag must come from av_pix_fmt_flags.


## wave-57d - GXF (SMPTE 360M) demuxer + muxer (2026-12-16)
- [DONE] libavformat/gxf.c + gxfenc.c -> rustmpeg-formats-gxf. Leader/map/media/EOS packets, material/track headers, codec track descriptions, map field/line tables, field-ordered 16-bit media sizes, time bases, FLT index, timecode, seek; muxer with MAT_SIZE, stale-UMF patch replay, EOS.
- Oracle: 26 unit + 8 tests over 7 fixtures (NTSC/PAL mpeg2, mjpeg, mpeg1, pcm, A/V, timecode): probe/codecpar/timing/packets/EOF/seek; all 7 remux BYTE-IDENTICAL + 10s 720x480 dev file byte-identical (map rewrite).
- Traps: MAT_SIZE=avio_size()/1024 is 0 below 256KiB (AVIO buffering); UMF payload fields replay previous call's stale values; gxf_parse_mpeg_frame i<size-4 + buf[i+1]; tag loops consume length at EOF; PCM field_info trim + pad returned as packet data; gxf_seek timestamp-start_time overflow with NOPTS; all map packets identical after trailer patch.


## wave-57d - aptX/aptX HD, G.723.1 and DSD encoders (2026-12-16)
- [DONE] libavcodec/aptxenc.c -> aptx.rs; g723_1enc.c -> g723_1.rs; dsdenc.c -> dsd.rs.
- Oracle: 8 + 5 + 4 tests, ALL BYTE-IDENTICAL to ffmpeg 9.1: aptX s16/s32 stereo, aptX HD s16 (incl. partial frame)/s32, G.723.1 1/4/5 frames plus 12 differential C-reference inputs, DSD MSBF equals input halves.
- Limits: 5.3k G.723.1 not implemented upstream (PATCHWELCOME reproduced); 9.1 registers only dsd_msbf encoder; DSD libavcodec/dsd.c (dsd2pcm) remains PENDING (raw passthrough only).
- Traps: encoder dither tables are not the invert-factor copies in aptx_tables; G.723.1 has two FIR/IIR memory pairs and av_clipl_int32(temp*2) needs an i64 product; partial frames zero-extended; out-of-range pitch lags zero-filled.


## wave-57d - Ogg VP8 mapping demux + mux (2026-12-16)
- [DONE] libavformat/ogg/demuxer/vp8.c + ogg/muxer/vp8.c -> rustmpeg-formats-ogg/src/vp8.rs (+ codecs/demux/mux dispatch). OVP80 ident (26B) + comment headers, keyframe tag, granule->pts with invcnt/dist, page-completion pos, VP8 granule packing, keyframe page flush.
- Oracle: 5 libvpx fixtures (10/25 fps, two resolutions, metadata, 20 frames/2 keyframes): probe/codecpar/time_base/packets match ffprobe; keyframe seek; corrupt never panics; all 5 remux BYTE-IDENTICAL with -fflags +bitexact.
- Traps: pos is sync_pos (shared per page); granule is page end, invisible frames subtract 1; granule 0 wraps u64 -> NOPTS; muxer reads AVStream SAR not codecpar; VP8 is the only mapping that bypasses ogg_init extradata; comment prefix 0x4f VP80 02 20.


## wave-57d - audio filter batch 7: adelay, apad, areverse, atrim, asetrate (2026-12-16)
- [DONE] af_adelay.c, af_apad.c, af_asetrate.c -> filters7.rs. [PARTIAL] f_reverse.c and trim.c: audio areverse/atrim ported and oracle-verified; video reverse/trim still pending.
- Oracle: 41 byte-exact cases (ffmpeg 9.1 -cpuflags 0, asetnsamples framing, ashowinfo frame sizes/pts): adelay per-channel/all/suffixes/fractional ms + 4 sample formats; apad pad/whole/packet sizes/zero cases; areverse order+pts juggling; atrim start/end/duration/pts/samples/positional/partial frames; asetrate tb-vs-rescale branches.
- Traps: adelay reduces by min delay, pads in 2048 chunks from status pts, EOF tail adds offset twice, U8 silence 0x80; apad pad_dur overrides pad_len, packet_size=0 ends immediately, padded frames keep pts without duration; areverse assigns pts/durations from original-order arrays; atrim increments nb_samples twice on post-end drop; asetrate only switches tb when tb==1/in_rate, else av_rescale NEAR_INF (NOPTS -> NOPTS+1).


## wave-57d - VC-1 / WMV3 decoder (2026-12-16)
- [DONE] libavcodec/vc1dec.c + vc1.c + vc1_block.c + vc1_mc.c + vc1_pred.c + vc1dsp.c + vc1data.c + msmpeg4_vc1_data.c -> vc1.rs + vc1_tables.rs (Simple/Main progressive 8-bit 4:2:0).
- Oracle: SMM0015 (WMV3 Main 720x576 I+P) PIXEL-EXACT maxdiff 0 (2 embedded AUs; full 25-frame sample also 0 offline); garbage never panics. SCOPE: Advanced profile rejected with PATCHWELCOME (overlap not exact yet); B/interlaced/x8 intra/sprites/non-4:2:0/fasttx=0 rejected; loop filter ported but not exercised (vc1_loopfilter.c stays PENDING).
- Traps: put_signed_pixels_clamped ignores dest and maps block+128; emulated_edge_mc gets already-advanced source; block ring wraps at mb_width+2; num_samefield counts valid predictors; non-AC intra writes predicted AC into ac_val; NORM6 2x3 only when height%3==0 && width%3!=0; subpel edge source advanced by mspel*(1+linesize).


## wave-58 - subtitle formats B: MicroDVD, JACOsub, SAMI, SCC (2026-12-16)
- [DONE] microdvddec/enc.c, jacosubdec/enc.c, samidec.c, sccdec/enc.c -> rustmpeg-formats-subs (new crate).
- Oracle: 13 tests over 12 fixtures: probe/codecpar/time_base/packets exact vs ffprobe 9.1; 10/10 remux BYTE-IDENTICAL (MicroDVD 4, JACOsub 3, SCC 3); SAMI demux-only (no muxer upstream).
- Traps: MicroDVD fps line {1}{1}23.976 -> tb 125/2997, DEFAULT extradata, duplicates collapse; JACOsub two-pass timing honors directive order; SAMI FFTextReader BOM/UTF-16 + empty-but-non-NULL extradata prints as newline hexdump; SCC 12-byte prefix assumes 11-char timecode, 9420/942c split, muxer inside state can attach a later packet to an earlier timecode; none of these demuxers sets start_time.


## wave-58 - subtitle formats A: SRT, WebVTT, ASS/SSA (2026-12-16)
- [DONE] srtdec/srtenc.c, webvttdec/webvttenc.c, assdec/assenc.c, subtitles.c -> rustmpeg-formats-subs/{srt,webvtt,ass}.rs. Shared FFTextReader + subtitle queue live in srt.rs.
- Oracle: 16 tests over 17 fixtures: probe/codecpar/extradata/time_base/start_time/pos/side-data/packets exact vs ffprobe 9.1; 11/11 remux BYTE-IDENTICAL (SRT 6 incl. UTF-16LE/BE+BOM, WebVTT 3, ASS/SSA 2).
- Traps: SRT numeric-looking payload line cached and dropped unless text follows (last event keeps it); duration fill happens after sorting so an inverted cue gets +2000ms; position side data is x1,y1,x2,y2; WebVTT pos is after the consumed chunk and probe needs a delimiter after WEBVTT; ASS extradata includes the post-Format trailer, muxer splits there and re-emits on trailer; zero-duration Dialogue lines become header lines; ASS hours print unpadded.


## wave-58 - small video encoders: v210, y41p, targa (2026-12-16)
- [DONE] v210enc.c, y41penc.c, targaenc.c -> codecs-video/{v210,y41p,targa}.rs
- Oracle: 14 tests / 16 cases, every packet BYTE-IDENTICAL to ffmpeg 9.1 (v210 tail write quirk; y41p byte order; targa RLE whole-picture budget + raw fallback). No extradata in any.
- Traps: v210 first tail WRITE_PIXELS value discarded and w==width-2 writes only luma word; targa RLE reuses the same count var for the header and x += count (do not shadow); Sunrast RLE GET_VALUE reads ptr[len-1] past row end (image half pending commit).


## wave-57d - VP8 decoder (2026-12-16)
- [DONE] vp8.c + vp8data.c + vp8dsp.c -> vp8.rs + vp8_tables.rs. All 9 libvpx fixtures PIXEL-EXACT (maxdiff 0, every plane/frame), incl. the alpha-looking fixture.
- Root cause of the last fixture: VP8_PRED4X4_MODE was [2,0,1,9]; designated-initializer memory order is [2,1,0,9]. The swapped VERT/HOR entries seeded the wrong I4x4 mode context after 16x16 intra MBs.
- Traps: packed table rows flattened across array boundaries (VP8_COEFF_BAND_INDEXES, VP8_MBFIRSTIDX, VP8_PRED4X4_MODE); range-coder end is soft; top_nnz resets per frame; MC dst offsets plane-relative; loop filter post-process swaps top border; VP8-specific h264pred variants.


## wave-59 - R210/R10K/AVRP encoders (2026-12-16)
- [DONE] libavcodec/r210enc.c -> r210.rs R210Encoder (R210/R10K/AVRP). GBRP10 -> packed 10-bit words; R210 big-endian with FFALIGN(w,64) padding, R10K big-endian (r<<22|g<<12|b<<2) no alignment, AVRP little-endian R10K packing.
- Oracle: 4/4 BYTE-IDENTICAL (r210 64x48, r210 50x32 padded, r10k 64x48, avrp 64x48) plus KEY/pts/dts/time_base and reject tests.
- Trap: test receive order must pop the queued packet before expecting EAGAIN. ffmpeg's data muxer refuses these codecs; use -f rawvideo to capture the packet payload.


## wave-58 - small image encoders: sunrast, xbm, xface (2026-12-16)
- [DONE] sunrastenc.c, xbmenc.c, xfaceenc.c -> codecs-image/{sunrast,xbm,xface}.rs
- Oracle: 12 tests / 14 cases, every packet BYTE-IDENTICAL to ffmpeg 9.1 (sunrast RLE length patch + GET_VALUE past row end; XBM nibble bit-reversal + 84-byte readline wrap; XFace 48x48 MONOWHITE only, pristine-copy generate_face). No extradata in any.


## wave-59 - XWD encoder (2026-12-16)
- [DONE] libavcodec/xwdenc.c -> xwd.rs XwdEncoder. 21 formats, 27 oracle cases byte-identical (+ odd sizes).
- Traps: pixdepth is av_get_bits_per_pixel (555 -> 15, rgb4_byte -> 4), NOT bytes*8; systematic palette is b+(g<<8)+(r<<16)+(0xFF<<24) in wrapping u32 (BGR4_BYTE overflows); window name is 11 bytes with NUL; palette only written when ncolors != 0.


## wave-59 - bitstream filter crate (2026-12-16)
- [DONE] 8 BSFs in crates/rustmpeg-bsf: null, noise, chomp, dump_extra, mjpeg2jpeg, h264_mp4toannexb, hevc_mp4toannexb, aac_adtstoasc. 24 oracle tests byte-identical against ffmpeg 9.1.

## wave-59 - Ogg Speex mapping (2026-12-16)
- [DONE] oggparse-speex.c demux + oggenc speex header builder -> formats-ogg/src/speex.rs. 6 oracle tests; remux byte-identical for 5 fixtures.
- Traps: header size check is 68 not 80; negative start pts from granule; EOS-page final packet trimming; -fflags +bitexact required; CLI timestamp shift models -ic->start_time.


## wave-59 - filter batches 8+9 (2026-12-16)
- [DONE] boxblur, lut/lutrgb, maskedmerge, smartblur (filters8.rs) + rotate, perspective, curves, blend (filters9.rs). 24 + 32 byte-exact oracle cases with -cpuflags 0.
- Traps: ROUNDED_DIV is sign-aware; av_expr has no ternary/comparison infix; blend/curves auto-insert scale for unsupported formats (always check pix_fmts before trusting an oracle); lrint is round-half-even; C left-associativity of (x-x0)*1./scale is a division.


## wave-59 - image encoders: TIFF/PCX/SGI/GIF (2026-12-16)
- [DONE] tiffenc.c, pcxenc.c, sgienc.c, gif.c (lzwenc.c). 23 + 26 oracle tests.
- TIFF Deflate is valid zlib but not byte-identical: the oracle build links zlib-ng; raw/PackBits/LZW are exact.
- Traps: -f image2pipe for TIFF/PCX (data muxer refuses); -compression_algo not -compression; -sar does not reach the encoder (setsar does); GRAY8A is YA8; Software tag Lavc by default, dropped with -bitexact; SGI 16-bit always BE and -rle 0 for raw; gif muxer rewrites delays/loop/trailer, encoder packets only.


## wave-59 - WMA Lossless decoder (2026-12-16)
- [DONE] wmalosslessdec.c + lossless_audiodsp.c -> codecs-audio/src/wmalossless.rs. 4 FATE samples bit-exact (max error 0), 9 tests.
- Traps: init_get_bits uses an exact bit size and C overreads stale bytes up to size+8 (own ReservoirBits port); save_bits re-inits and skips frame_offset after appends; bit reservoir may be non-byte-aligned; 16-bit CDLMS aliases int32 lms_prevvalues as int16; unsigned wrapping everywhere; frames produced on an error call are dropped by the CLI.


## wave-59 - WavPack/TTA muxers + DSF demuxer (2026-12-16)
- [DONE] wvenc.c, ttaenc.c, dsfdec.c. WV/TTA remux byte-identical; DSF packets match ffprobe 9.1.
- Traps: TTA seek-table CRC after the table and header CRC spans trailer nb_samples; WV patch at absolute offset 12 with per-packet first-block sample sum; DSF block_align includes channels and pts is per-channel byte position.


## wave-59 - AAC ADTS demuxer + muxer (2026-12-16)
- [DONE] aacdec.c, adtsenc.c -> new crate rustmpeg-formats-aac. 14 oracle tests; remux byte-identical for 7 fixtures.
- Traps: packets INCLUDE the ADTS header; time_base is 1/28224000; pos is the parser frame_offset; duration is bitrate-estimated; the parser needs 8 bytes so a trailing 7-byte fragment is dropped and a single-packet stream has N/A timing; frame_length math must be i32.

## wave-58 - RPZA encoder (2026-12-16)
- [DONE] rpzaenc.c -> rpza.rs RpzaEncoder. 11 oracle fixtures byte-identical.
- Traps: skip check disabled on the first frame (prev_frame data unallocated); calc_lsq_max_fit_error has upstream `max_err += err`; match_color compares B,G,R against an R,G,B palette; FOUR COLOR only reachable with -sixteen_color_thresh tuning.

## wave-57c - subtitle encoders (2026-12-16)
- [DONE] assenc.c, srtenc.c, webvttenc.c, movtextenc.c, dvdsubenc.c, xsubenc.c, ass_split.c -> subtitle_enc.rs. 16/16 isolated oracle tests.
- Traps: SRT numeric payload line cached/dropped; duration fill after sorting; WebVTT pos after consumed chunk; ASS extradata includes the post-Format trailer.

## wave-59 - H.264 baseline, WMV1/2 + MS-MPEG4 decoders (2026-12-16)
- [DONE] msmpeg4dec.c (v2/v3/WMV1 pixel-exact; v1 unverified), wmv2dec.c (7 fixtures exact), h264_cavlc.c. [PARTIAL] h264dec.c/h264_slice.c/h264_loopfilter.c stay PENDING: baseline CAVLC exact except inter-MB deblocking maxdiff 2; CABAC/B-slices/PAFF/8x8-inter/4:2:2+ not implemented.
- WMV traps: WMV2 has its own IDCT; no-round xy2 adds 1; AVI extradata is strf[40:]; V3 DC scaling depends on workaround_bugs autodetect.
- H.264 traps: scan8 is 8x8-group interleaved; left_block_options entries are expressions; `if (mb_skip_run--)` post-decrements at 0; ref_cache rows duplicate [a,a,b,b]; get_ue_golomb_31 skips lz+1 then reads lz; h_loop_filter_luma filters a vertical edge; chroma MC width depends on partition.

## wave-60 - BMP encoder (2026-12-16)
- [DONE] bmpenc.c -> codecs-image/src/bmp.rs BmpEncoder. 27 oracle tests / 24 fixtures byte-identical.
- Traps: (4 - n_bytes_per_row) & 3 underflows usize in Rust; rgb555 is BI_RGB while rgb565/rgb444 are BI_BITFIELDS; palette alpha dropped (biClrUsed stays 0); monoblack only; lavfi rounds odd sizes to even (use rawvideo for odd fixtures).

## wave-60 - IVF demux/mux + KMV decoder (2026-12-16)
- [DONE] ivfdec.c/ivfenc.c -> new crate rustmpeg-formats-ivf (4 oracle tests, remux byte-identical for vp8/vp9/av1). [DONE] kmvc.c -> kmvc.rs (FATE LOGO1.AVI, 315/315 frames pixel-exact, 20 committed).
- IVF traps: time base is den-then-num; frame count placeholder 0xFFFFFFFF patched at offset 24; read_header never validates the magic; KEY flags are parser-derived.
- KMV traps: BLK clamps the linear index; block errors ignored; palette-change 127 marker peeked then clamped -511 seek.

## wave-60 - filter batch 10: copy/aspect/avgblur/chromakey/colorkey (2026-12-16)
- [DONE] vf_copy.c, vf_aspect.c, vf_avgblur.c, vf_chromakey.c, vf_colorkey.c -> filters10.rs. 40 byte-exact oracle tests with -cpuflags 0.
- Traps: chromakey is thread-count dependent (fixtures need -filter_threads 1) and keeps stale 3x3 neighbours at borders; chromahold uses floor shifts; avgblur clamps with chroma dims for every plane; float widths (f32 promote) and lrint ties-to-even matter; setdar=4:3 is dar=4:max=3 due to alias-offset positional parsing.

## wave-60 - VP9 bitstream filters (2026-12-16)
- [DONE] vp9_metadata.c, vp9_superframe.c, vp9_superframe_split.c, vp9_raw_reorder.c (+ cbs_vp9 local port) -> rustmpeg-bsf. 12 oracle tests / 17 fixtures, all packet fields byte-identical.
- Traps: the IVF muxer auto-inserts vp9_superframe; libvpx emits nested superframes; vp9_raw_reorder rejects packets ending 0xc0; framecrc/ffprobe hide true BSF packet properties (use -debug_ts + -f data).

## wave-60 - Speex decoder, YUV4MPEG, H.264 inter deblock fix (2026-12-16)
- [DONE] speexdec.c -> codecs-audio/src/speex.rs (14 fixtures bit-exact in f32 and s16, max error 0). [DONE] yuv4mpegdec.c/yuv4mpegenc.c -> formats-raw (28 fixtures, remux byte-identical). [DONE] h264_loopfilter.c: TC0_TABLE first column 1 -> -1; h264 oracle 10/10 exact.
- Speex traps: multicomb discards the first interp_pitch return; stereo multi-frame expansion overlaps the next frame's decode offset.
- Y4M traps: C tag matched by prefix in table order; chroma_location only overwritten when specified; sscanf/strtol partial-update quirks; pts is position-derived; header limits 127/79.
- H.264 deblock: the C skips edges with tc_orig == -1 (bS == 0), so a wrong tc0[0] only shows on inter edges.

## wave-61 - Alias PIX encoder (2026-12-16)
- [DONE] aliaspixenc.c -> codecs-image/src/aliaspix.rs. 9 byte-identical fixtures + reject/validate tests (18).
- Traps: header has no magic (be16 w, be16 h, be32 offset, be16 bits); count byte is always a run (0x80 is a run of 128); bgr24/gray8 only, no palette trailer; rows re-scanned independently, runs capped 255.

## wave-61 - filter batch 11: convolution/colormatrix/deband/bilateral/chromashift (2026-12-16)
- [DONE] vf_convolution.c (+ prewitt/sobel/roberts/kirsch/scharr), vf_colormatrix.c, vf_deband.c, vf_bilateral.c, vf_chromashift.c (+ rgbashift) -> filters11.rs. 65 byte-exact oracle tests with -cpuflags 0 -filter_threads 1.
- Traps: ff_filter_opt_parse shorthand is one-shot and keys may start with digits; UYVY422 row sizes need av_image_fill_linesizes; convolve sscanf failure keeps the previous entry; colormatrix writes one past odd luma planes in C; rgbashift wrap-alpha uses x for the vertical shift; deband indexes the random field with luma width for chroma.

## wave-61 - FLAC picture parser + muxer header (2026-12-16)
- [DONE] flac_picture.c -> formats-flac/src/picture.rs; flacenc_header.c (+ flacenc.c muxer logic) -> formats-flac/src/mux.rs. 12 oracle tests, 6 whole-file byte-identical remuxes.
- Traps: vendor is Lavf unless bitexact ("ffmpeg"); block last-flag depends on padding == 0; picture length check relies on unsigned wrap; av_dict_set moves replaced entries to the end.

## wave-61 - MSS2 decoder (2026-12-16)
- [DONE] mss2.c/mss2dsp.c -> codecs-video/src/mss2.rs. 4 FATE samples pixel-exact; 21 arithmetic-coded frames of msscreencodec exact. WMV9 rectangles rejected (needs the VC-1 I-frame decoder + loop filter).
- Traps: RGB output bottom-up (negative stride); repeat-- post-decrement; COMPARE macro substitutes field names so the second call mixes left/top; RGB555 writes are native uint16 stores.

## wave-61 - Ogg mappings 2: OGM/Skeleton/Dirac (2026-12-16)
- [DONE] ogg/demuxer/{ogm,skeleton,dirac}.c + libavcodec/dirac.c -> formats-ogg/{ogm,skeleton,dirac}.rs. 6 oracle tests, ffprobe packet equality for 6 crafted fixtures.
- Traps: OGM \001text runs the audio branch; old OGM magic compares 36 bytes over magicsize 35; duration bytes read in reverse; Dirac header at +13 and granule signed only for new Dirac; Skeleton fisbone must precede the target data and nb_header=0.

## wave-61 - Mimic decoder (2026-12-16)
- [DONE] mimic.c -> codecs-video/src/mimic.rs. FATE mimic2 sample: 76/76 frames MD5-exact; 20-frame byte-exact prefix embedded.
- Traps: payload 32-bit byte-swapped; chroma vblocks CEIL but hblocks FLOOR; flip_swap only on the emitted frame; luma change bit inverted vs chroma; this ffmpeg build repeats frame 0 for multi-frame rawvideo file output (use framemd5/select).

## wave-62 - H.261 encoder (2026-12-16)
- [DONE] h261enc.c (+ H.261 half of ituh263enc.c) -> codecs-video/src/h261/enc.rs. 10 elementary streams byte-identical (QCIF/CIF, rc and fixed q, gop 1/12).
- Traps: the oracle uses SIMD FDCT (ff_fdct_sse2) and quantizer (psubusw with -bias[0]) - scalar emulation required for byte identity; simple_idct expects natural order (un-permute the encoder block); p_mv_table persists across frames while motion_val is zeroed; chroma MC uses truncating motion/4.

## wave-62 - APAC decoder (2026-12-16)
- [DONE] apac.c -> codecs-audio/src/apac.rs. No FATE sample: crafted containers decoded by the real ffmpeg APAC decoder, 8 cases sample-exact (max error 0) + packet-split independence (16 tests).
- Traps: double get_code() after a block-length code; per-channel round-robin bit/block length; have_code/cur_ch resume across packets; bitstream_size can go negative in C.

## wave-62 - filter batch 12: colorchannelmixer/colorcontrast/colorcorrect/colorize/colortemperature (2026-12-16)
- [DONE] 5 filters -> filters12.rs. 51 byte-exact oracle tests with -cpuflags 0 -filter_threads 1.
- Traps: GBRAP has no ALPHA pixdesc flag yet the C selects the alpha slice by format name; colorize mix=0 replaces luma; rgb2yuv constants are doubles; colorcontrast default scale is inf but unused; colorcorrect analyze overwrites manual spots.

## wave-62 - DCA core + ProRes metadata BSFs (2026-12-16)
- [DONE] dca_core.c, prores_metadata.c -> rustmpeg-bsf. 7 oracle tests, all packets byte-identical.
- Traps: checked bytestream2 reads (sync-only packet truncates to 1 byte); only BE core sync recognized; ProRes option is colorspace; framecrc uses Adler-32; raw DTS parser merges core+EXSS.

## wave-62 - ANSI/ARBC/Argo decoders (2026-12-16)
- [DONE] ansi.c, arbc.c, argo.c -> codecs-video/{ansi,arbc,argo}.rs. 14 tests; ANSI FATE samples MD5-exact per frame, ARBC/Argo crafted-oracle byte-exact.
- Traps: TTY chars_per_frame scaled by time base (1764), SAUCE stripped; ANSI mode codes need two args and mode 17 is 960 high; ARBC zero segments consume with no frame and FFMIN of a negative delta increases prev_pixels; Argo PAL8 chunk clears but emits nothing; rawvideo extraction needs -fps_mode passthrough.

## wave-62 - AVUI/bitpacked/MSRLE encoders (2026-12-16)
- [DONE] avuienc.c, bitpacked_enc.c, msrleenc.c -> codecs-video. 19 oracle tests, all packets byte-identical.
- Traps: AVUI init condition is width!=720 || (h!=486 && h!=576); interlaced AVUI uses bottom-field-first and leaves the last 4 bytes untouched; bitpacked packet size uses bits_per_coded_sample; MSRLE write_yskip rewinds the buffer and KEY comes from got_keyframe.

## wave-62 - PNM/PAM/QOI/LJPEG encoders (2026-12-17)
- [DONE] pnmenc.c, pamenc.c, qoienc.c, ljpegenc.c -> codecs-image. 70 oracle tests, 56 fixtures byte-identical.
- Traps: JPEG APP0 length includes its own 2 bytes (SAR at 14..17); -aspect sets DAR so 64x48 gives SAR 3/4; YA8 is 56; PFM is bottom-up R,G,B=planes 2,0,1 native-endian; PHM uses the truncating half table; pred is a real option (record it in fixtures); testsrc2 rounds odd sizes (crop from rgb24).

## wave-63 - AGM decoder (2026-12-17)
- [DONE] agm.c -> codecs-video/src/agm.rs. No FATE sample: crafted AGM AVI decoded by ffmpeg 9.1 (with -cpuflags 0, since the SIMD IDCT is not C-exact for AGM levels) - 6 fixtures pixel-exact + never-panic (10 tests).
- Traps: unclamped IDCT needs int16 intermediates between passes and u32 wrapping; map=0 blocks with mv.x < -32 stay unwritten in C; skip counts persist across block rows.

## wave-63 - DPX + JPEG-LS encoders (2026-12-17)
- [DONE] dpxenc.c, jpeglsenc.c -> codecs-image. 65 oracle tests, 55 fixture packets byte-identical.
- Traps: DPX 10-bit RGB48 packing differs from GBRP10; JPEG-LS last line buffer is not cleared between lines and Rc[j] carries the previous row.

## wave-63 - A64 multicolor encoder (2026-12-17)
- [DONE] a64multienc.c + elbg.c -> codecs-video/src/a64multi_enc.rs. 11 fixtures byte-identical (a64multi/a64multi5, lifetimes 1/2/4/8, odd/crop/tiny sizes).
- Traps: GRAY8 is the only encoder input (pal8 is negotiated away); the 32-byte multicolor header lives in extradata (updated per packet), not the payload; the frame that triggers a batch emission is dropped; ELBG state persists across packets.

## wave-63 - SOL + raw GSM demuxers (2026-12-17)
- [DONE] sol.c, gsmdec.c -> formats-raw. 8 oracle tests vs ffprobe 9.1 (the agent died after finishing; verified independently).
- Traps: SOL sets no timestamps (demux.c interpolates pts/duration); GSM time base is hard-coded 1/50 regardless of the sample_rate option.

## wave-63 - filter batch 13: colorlevels/deblock/dedot/deflicker/dejudder (2026-12-17)
- [DONE] 5 filters -> filters13.rs. 28 byte-exact oracle tests (the agent died after finishing; verified independently).

## wave-63 - MS Video 1 decoder + encoder (2026-12-17)
- [DONE] msvideo1.c, msvideo1enc.c -> codecs-video. 23 oracle tests (encoder byte-identical, decoder pixel-exact). The agent died after finishing; verified independently.

## wave-62 - ALS + ATRAC9 decoders (2026-12-17)
- [DONE] alsdec.c -> als.rs (8 FATE samples sample-exact incl. 512 ch, BGMC, float), atrac9dec.c -> atrac9.rs (real .at9 + 58 synthetic cases bit-exact vs the C transform path).
- Note: the native AAC encoder WIP is parked unregistered (aacenc*.rs kept untracked) until it is resumed; it was blocking these verifications.

## wave-63 - BSF batch 3a: setts/showinfo/side_data/remove_extradata/movsub/imxdump (2026-12-17)
- [DONE] 6 BSFs -> rustmpeg-bsf. oracle_bsf3: 11 tests, every packet byte-identical. The agent died mid-verification; I fixed two test asserts (showinfo log newline is part of the C format string and is trimmed in the fixture; imx out.meta already records the post-filter size).
- Traps: showinfo passes the packet through untouched; imx is MPEG-2 only and bytestream_put_be24 truncates the size; stream-level coded side data (displaymatrix) cannot be modeled (no coded_side_data in AVCodecParameters).

## wave-63 - filter batch 14: despill/elbg/entropy/epx/fillborders (2026-12-17)
- [DONE] 5 filters -> filters14.rs. 25 byte-exact oracle tests with -cpuflags 0 -filter_threads 1.
- Traps: epx pointer rotation is not a swap; elbg writes the missing 4th byte for 3-component formats; despill has duplicate green/blue option names (CONST vs float); entropy GBRP labels are B,R,G; fillborders reflect needs strictly > 2x border; PAL8 rawvideo frames include the palette.

## wave-63 - WebP decoder + parser (2026-12-17)
- [DONE] webp.c, webp_parser.c -> codecs-image/src/webp.rs. 26 oracle tests, all stills and animations pixel-exact; truncation/byte-flip fuzz clean.
- Adds a codecs-image -> codecs-video dependency (the VP8 chunk delegates to the registered VP8 decoder, as C calls ff_vp8_decode_frame).
- Traps: webp.c defines BITSTREAM_READER_LE (every read LE, including get_bits1); Huffman codes are MSB-first over an LSB-first stream; alpha filter method 0 skips inverse prediction entirely; animation blending uses 32-bit wrapping multiplies; lossless output is ARGB memory order.

## wave-63 - BSF batch 3b: pcm_rechunk/filter_units/mpeg4_unpack_bframes/eia608 pair (2026-12-17)
- [DONE] 5 BSFs -> rustmpeg-bsf (oracle_bsf4: 11 tests / 21 fixtures, all packet fields byte-identical).
- Fixes in the finishing pass: pcm_rechunk int64 min_samples + receive-loop sentinel; filter_units stored nal_length_size, 16-bit avcC SPS/PPS lengths, get_nalsize bounds, slice-header offset after the NAL header byte, resync clamp, passthrough extradata.

## wave-63 - WavArc demuxer (2026-12-17)
- [DONE] wavarc.c -> formats-raw/src/wavarc.rs. No real sample; 34 crafted files vs ffprobe 9.1, all packet fields and payload MD5 match.
- Traps: data chunk size is never honored (data_end from the block header), avio_r8 returns 0 at EOF so the separator check can pass on truncation, short seek past EOF leaves sticky eof, fmt_len u32->int overflow rejection.

## wave-64 - MSCC/SRGC decoder + MSS1 completion (2026-12-17)
- [DONE] mscc.c -> codecs-video/src/mscc.rs. 5 crafted AVI cases byte-identical vs ffmpeg 9.1. MSS1 FATE sample now 20/20 frames exact (mss1.rs subset completed: real inter path, mask plane, bottom-up PAL8).
- Traps: mscc is Mandsoft Screen Capture, not MSS1; header start = data[2]^data[0]; packet < 3 emits no frame; RLE buffer/palette persist across frames.

## wave-64 - Mobiclip decoder (2026-12-17)
- [DONE] mobiclip.c -> codecs-video/src/mobiclip.rs. FATE sample (320x240, I+P rect partitions) every frame pixel-exact.
- Traps: GET_VLC partial entry at max_depth 1 does a negative skip that wraps in C; the reference ring keeps old pixels for intra prediction; 0i32.saturating_sub(1) != max(x-1,0).

## wave-64 - filter batch 15: floodfill/gradfun/histeq/hqdn3d/hysteresis (2026-12-17)
- [DONE] vf_floodfill.c, vf_gradfun.c (substituted for vf_gate.c, which does not exist in 9.1), vf_histeq.c, vf_hqdn3d.c, vf_hysteresis.c -> filters15.rs. 21 byte-exact oracle tests.
- Traps: histeq RGB math wraps as u32 and writes one byte past the pixel for packed formats; hqdn3d AVOption order differs from the strength[] header order; floodfill s defaults are 0 (negative picks the seed); gradfun dc aliases the first blur row; hysteresis zeroes and grows processed planes.

## wave-64 - Pixlet decoder (2026-12-17)
- [DONE] pixlet.c -> codecs-image/src/pixlet.rs. FATE pixlet_rgb sample pixel-exact (framecrc matches the official ref).
- Traps: levels stored before band geometry; memcpy(low,dest,size) is hsize i16 samples; read_low_coeffs is cumulative; filter-extension loop is order-sensitive; frame buffers are 32-aligned.

## wave-64 - misc demuxers: MSF/PVF/RSO/SoX/SIFF (2026-12-17)
- [DONE] msf.c, pvfdec.c, rso.c+rsodec.c+rsoenc.c, soxdec.c+soxenc.c, siff.c -> formats-raw. 15 oracle tests / 89 fixtures vs ffprobe 9.1; RSO and SoX muxers byte-exact.
- Traps: avio_read(buf,0) at sticky EOF returns AVERROR_EOF; av_get_packet leaves CORRUPT on short reads (PCM clears it); PVF bps 8 is S8; MSF never validates its magic; SoX probe reads the channel word at offset 24.

## wave-64 - VP9 decoder (partial) (2026-12-17)
- [PARTIAL] vp9.c -> codecs-video/src/vp9.rs + vp9_tables.rs. Keyframes/intra-only pixel-exact (incl. odd size, lossless, multi-tile, superframes); inter frames diverge at block level after frame 2. DSP 688/688 verified against C. Registered PENDING.
- Traps: 4x4 VERT_LEFT/HOR_UP indices transposed; DCT/ADST registration swapped vs enum names; loop-filter mask must be cleared per SB per frame; prob_ctx copy-back at frame end; fill_mv writes through td.b.

## wave-64 - native AAC encoder (2026-12-17)
- [DONE] aacenc.c, aaccoder.c, aacenc_tns.c, aacenc_is.c, aacencdsp.c, aacenctab.c, aacpsy.c -> codecs-audio/src/aacenc*.rs. 5 fixtures BYTE-IDENTICAL (136 packets, mono/stereo, 8k/44.1k/48k, 64k/128k, 0.3s/2s).
- Traps: the oracle binary runs AVX2+FMA MDCT/FFT, so the Rust MDCT emulates the exact AVX2 op order; qXXXX shuffle names are reversed (q2323 = 0xBB); vperm2f128 half-zeroing uses imm bit 3/7; mask_pmmppmmp is [POS,NEG,NEG,POS,POS,NEG,NEG,POS].
- Also fixed the AAC decoder: ms_used bitmask applied per band, SWB_OFFSET_128 duplicated leading entry removed.
- Limits: twoloop/fast coder, ABR rate control, PCE, >2 channels, non-LC profiles rejected with C error codes.

## wave-65 - AIC decoder (2026-12-17)
- [DONE] aic.c -> codecs-video/src/aic.rs. 481x241 57/57 frames pixel-exact; 1440x1080 interlaced prefix exact.
- Traps: int16 truncation between IDCT passes and a non-equivalent DC-only fast path; force_chroma = !interlaced; last MB row shifted up; use -apply_cropping 0 for clean-aperture containers.

## wave-65 - VAG/OMA/AA3 demuxers (2026-12-17)
- [DONE] vag.c, omadec.c + oma.c -> formats-raw. 41 fixtures vs ffprobe 9.1 (incl. a real Sony OMA sample). aa3.c does not exist upstream (handled by OMA).
- Traps: VAG marker is MKTAG VAGp read LE and the seek past EOF reads 0; OMA short EA3 returns -1 not INVALIDDATA, WMA tags ENOSYS; AAL leaves dts unset; av_get_packet short => CORRUPT but zero read => EOF. Encrypted OMA rejected (no DES in the workspace).

## wave-65 - VP9 inter frames fixed (2026-12-17)
- [DONE] vp9.c: all 11 oracle tests pixel-exact (g5 5/5, g10 50/50, scenecut 50/50, frame-parallel 25/25, keyframes, odd size, lossless).
- Root causes: inter compressed header probability updates were never parsed; no counts/adapt_probs; wrong inter above/left mode context seeding (NEARESTMV); fill_mv wrote to td.b while decode_mode used a local copy; NEWMV passed the real sb instead of -1; chroma MC doubled the MV for 4:2:0; chroma intra_pred_data backup row not >> ss_v; above_mv_ctx reset every frame.

## wave-66 - filter batch 16: lenscorrection/limiter/maskedclamp/maskedminmax/median (2026-12-17)
- [DONE] 5 filters -> filters16.rs. 9 oracle tests / 73 fixtures byte-exact (a 4-bug mutation check failed 5 tests, then reverted).
- Traps: lenscorrection default fill is (16,128,128) for YUV and R maps to plane 2 for gbrp; av_parse_color truncates alpha; median check_params mutates the shared radius across planes; limiter planes=0 makes min>max legal.

## wave-66 - image parsers: PNM/QOI/XBM/XWD + ParseContext (2026-12-17)
- [DONE] pnm_parser.c, qoi_parser.c, xbm_parser.c, xwd_parser.c -> codecs-image. 28 oracle tests / 21 streams, chunk-size sweep 1..65536.
- Traps: QOI scans naively (magic inside payload splits); XBM can have a negative next; XWD wraps the size sum in u32 and needs an EOF flush; PNM YUV420P height hack and drops invalid buffered data at EOF; resync keeps the junk prefix.

## wave-66 - ID3v2 reader/writer (2026-12-17)
- [DONE] id3v2/reader.c + writer.c (id3v2.c + id3v2enc.c) -> formats-mp3. 42 parse fixtures vs ffprobe 9.1, writer byte-identical for 11 reference tags + ID3v1 trailers.
- Traps: av_dict_set swap-remove changes written frame order; v2.3 date split does not round-trip; TCON uses sscanf semantics; UTF-16 maxread accounting; v2.4 plain-vs-syncsafe heuristic can drop frames; zlib-compressed frames skipped (documented).

## wave-66 - MP2 encoder + MACE + IMC (2026-12-17)
- [DONE] mpegaudioenc.c -> mp2enc.rs (7/7 byte-identical), mace.c -> mace.rs (4/4 sample-exact), imc.c -> imc.rs (full FATE sample bit-exact f32).
- Traps: ff_vector_fmul_window_c advances win/src by len and writes the second half reversed; MP2 padding is a fractional accumulator with a padded final frame; mixed f32/f64 C expressions; MACE wraps in i16.

## wave-66 - CAVS decoder (2026-12-17)
- [DONE] cavsdec.c/cavs.c/cavsdata.c/cavs_parser.c/cavsdsp.c -> codecs-video/src/cavs.rs + cavs_tables.rs. FATE sample 170/170 frames pixel-exact (I/P/B, B-direct, B-symmetric, DPB reorder).
- Traps: table generators must evaluate enums/macros; luma_scan[1]=8 is set in init; mv[7]/mv[19] init to un_mv; prediction uses un-deblocked borders saved before filtering; DPB swap order; set_mvs relies on C fallthrough.

## wave-67 - Dirac/VC-2 decoder (2026-12-17)
- [DONE] diracdec.c + dirac_arith/vlc/dwt/dsp/tab -> codecs-video/src/dirac.rs + dirac_tables.rs. 8 oracle tests; every frame pixel-exact (FATE main profile 30/30, VC-2 low-delay 30/30, VC-2 420/422/444 8/10/12-bit).
- Traps: C macro precedence with unsigned shifts; arith byte base is the subband slice; IDWT top padding; av_clip_uintp2 final mask; Golomb flush LUT byte; int16 truncation in DWT/MV/DC/dequant. Note the x86 SIMD build differs from its own C by up to 12 - we follow the C.

## wave-67 - VB decoder (2026-12-17)
- [DONE] vb.c -> codecs-video/src/vb.rs. FATE SIFF/INTRO_B.VB: 100/100 frames bit-exact (index + palette).
- Traps: the stream copy means framedata consumption does not advance the outer reader; size errors return -1; GMC may produce a negative i offset; frame/prev swap leaks on truncation.

## wave-67 - HEVC decoder (partial) (2026-12-17)
- [PARTIAL] hevc/hevcdec.c -> codecs-video/src/hevc.rs + hevc_tables.rs. I and P slices 8-bit 4:2:0 pixel-exact (64x48 P, 66x50 P with WPP/crop, 320x192 intra); B slices, tiles, 10-bit, 4:2:2/4:4:4 rejected. 320x192 P deblocking can differ by a few levels. Registered PENDING.
- Traps: min_tb_addr_zs border offset; SET_SAO suppresses CABAC reads; MODE_INTER = 0; conformance-window offsets are in chroma units; qp_y_tab +1 allocation with unextended stride; TR_4 vs TR_4x4_LUMA kernels.

## wave-67 - VAG family demuxers: SVAG/XVAG/KVAG (2026-12-17)
- [DONE] svag.c, xvag.c, kvag.c (demuxer) -> formats-raw. 7 oracle tests; 37 fixtures vs ffprobe 9.1 (KVAG includes 2 real FATE samples).
- Traps: XVAG endianness flip heuristic misfires at 0x10000 and a marker EOF leaves a phantom 2-byte packet; KVAG magic is never re-validated and duration wraps in u32; SVAG align is unsigned.

## wave-67 - filter batch 17: midequalizer/mix+tmix/monochrome/neighbor/noise (2026-12-17)
- [DONE] 5 filters -> filters17.rs. 9 oracle tests / 84 fixtures byte-exact.
- Traps: monochrome clears chroma only after the full luma pass; noise is per-component LFG seeded seed+comp*31415 and gray8 is not accepted; neighbor edge tables are asymmetric and deflate/inflate ignore coordinates; mix is byte-wise on packed rgb24; tmix uses a wrapping uint16 running sum.

## wave-67 - full av_expr port (2026-12-17)
- [DONE] libavutil/eval.c -> rustmpeg-util/src/eval.rs. 149 oracle cases (122 bit-exact, 27 error-code-exact).
- Traps: the release/9.1 branch differs from the installed 9.1 tag on unary sign for random/randomi/while/taylor/root (port follows the oracle); QP2LAMBDA is 118 (the bsf local expr uses 32); whitespace is stripped globally; 1E is the exa postfix while 1e3 is an exponent; parser stack overflow is EINVAL but chain depth is ENOMEM.

## wave-67 - h264_metadata BSF (2026-12-17)
- [DONE] h264_metadata.c -> rustmpeg-bsf + local h264_cbs.rs. 25 oracle cases byte-identical (packets and extradata).
- Traps: byte_alignment returns the modulo; SEI written twice (size from pass 1); (uint16_t)rint rounds-to-even then wraps; -f h264 for payload capture (data muxer refuses), NUT for par_out.

## wave-69 - QDM2 decoder (2026-12-17)
- [DONE] qdm2.c + qdm2_tablegen.c -> codecs-audio/src/qdm2.rs + qdm2_tables.rs. FATE subpacket12 sample: 8/8 frames sample-exact (max error 0).
- Traps: LE reader + VLC_INIT_LE cancel into MSB-first codes (local two-level LE VLC needed); C bugs preserved; FFT tone ring uses a snapshot of fft_tone_end; mixed float/double promotion; the FATE pcm reference is stale.

## wave-69 - BMV video + Intel H.263 decoders (2026-12-17)
- [DONE] bmvvideo.c -> bmvvideo.rs (FATE sample prefix exact), intelh263dec.c -> intelh263dec.rs (real i263.avi prefix exact; no FATE sample exists).
- Traps: BMV chunks arrive as [type][payload] after an audio packet; -fps_mode passthrough is required for oracle refs; Intel dummy frames are detected by the real packet size; a debug_assert in the H.263 RL-VLC path aborted on fuzz input (now C release behaviour).

## wave-69 - HEVC B slices + deblock fix (2026-12-17)
- B slices (L0/L1 lists, temporal MVP, bi-pred avg/weighted, combined/scaled merge) all pixel-exact; 320x192 P deblock now exact; B-pyramid and odd-size B exact. 10 oracle tests.
- Root cause of the deblock mismatch: boundary strength is computed in three places (transform tree, skip CU, rqt_root_cbf == 0). Also fixed dependent-slice inheritance, CABAC init, scaling-list parser.
- Still PENDING: 10-bit (PATCHWELCOME), tiles, PCM, interlace, 4:2:2/4:4:4, multilayer, multi-slice edge residuals.

## wave-69 - NUT demuxer + muxer (2026-12-17)
- [DONE] nutdec.c/nutenc.c/nut.c -> new crate rustmpeg-formats-nut. 21 oracle tests; 4 remux fixtures BYTE-IDENTICAL (av, audio, long, 3-stream multi).
- Traps: the N frame-code placeholder iterates twice; header run state persists across runs (header_idx inherited); ID_STRING has an explicit NUL; put_packet resets the dyn buffer; field widths uint8/uint16/int16; back_ptr is >>4 approximate; index max_pts is put_tt-encoded; ff_wrap_timestamp 64-bit UB masks on x86.

## wave-69 - Bonk + RA288 + Siren decoders (2026-12-17)
- [DONE] bonk.c, ra288.c, siren.c -> codecs-audio. RA288 72/72 frames bit-exact, MSN Siren 204/204 bit-exact, Bonk crafted-oracle exact.
- Traps: ra288/bonk are LE bitstream readers; ATTEN is a C double literal (round once); MDCT 320 uses mdct_pfa_5xM_inv with a scatter sub-FFT map; Bonk resets its buffer on every error; Siren init tables need exact C bit patterns (libm).

## wave-69 - extract_extradata BSF (2026-12-17)
- [DONE] extract_extradata.c -> rustmpeg-bsf. 18 oracle cases byte-identical (packets + NEW_EXTRADATA + par_out), 27 unit tests.
- Traps: the RBSP scan is 2-byte-step so a trailing zero of the next start code may stay in extradata; extradata uses fixed 4-byte start codes while the filtered stream uses the zero-byte rule; length-prefixed input fails (is_nalff=0); empty packets pass through; all-extradata packets yield a zero-size packet + side data.

## wave-69 - filter batch 18: normalize/ocr/pad/overlay/premultiply (2026-12-17)
- [DONE] 5 filters -> filters18.rs. 7 oracle tests / 46 outputs byte-exact.
- Traps: av_clip_uintp2 arithmetic shift; overlay jmax/imax are lengths; AVAlphaMode PREMULTIPLIED=1 STRAIGHT=2; rawvideo gray is full range; pad aspect with unknown SAR -> EINVAL; normalize white folds 256 back to 255.

## wave-70 - full swresample scalar port (2026-12-17)
- [DONE] resample/swresample/rematrix/audioconvert/dither/resample_dsp -> rustmpeg-swresample. 41 fixtures ALL SAMPLE-EXACT vs ffmpeg -cpuflags 0 (rates, filter sizes, phase shift, linear interp, cutoff, exact rational, formats, 5.1/7.1, dither families, odd lengths).
- Traps: swri_realloc_audio doubles the count (dither LCG length), mix levels are float AVOptions promoted to double, C_30DB is the default, phase_count_compensation uses integer division, the 17-sample input produces zero output.
- Limits: scalar kernels only; soxr engine not ported.

## wave-70 - HEVC 10/12-bit (2026-12-17)
- Bit-depth-generic pipeline: 10-bit P/B/weighted/odd/multi-CTB and 12-bit P/B all pixel-exact; 16 oracle tests. 9-bit still PATCHWELCOME.
- Traps: MC applies >>(BIT_DEPTH-8) to the horizontal intermediate before vertical filtering (final >>6 fixed; uni rounding 1<<(13-bd); bi offset (off<<(bd-8))+1); AV_PIX_FMT_YUV420P12LE is not exported (local 123); QP can go negative at high depth; transform-skip shift 0 at 10-bit 32x32.

## wave-71 - full MP4/MOV muxer (2026-12-17)
- [DONE] movenc.c -> formats-mp4/src/mux.rs. 16 fixtures BYTE-IDENTICAL (mp4/mov/ipod, video/audio/A-V/5.1/PCM/Opus/FLAC, metadata, faststart, fragmented single-track).
- Traps: the installed oracle differs from the vendored movenc.c in esds ES_ID, tkhd alt-group and tkhd flags (oracle wins); mdat size is patched from the payload; muxer input is post-edit-list with SKIP_SAMPLES; interleaving compares real time; the movie timescale comes from av_gcd_q of the input time bases.
- Limits: fragmented multi-track not byte-identical; no chapters/hint tracks/CENC/mdta/sidx/ISML.

## wave-71 - filter batch 19: random/repeatfields/shear/shuffleframes/shuffleplanes (2026-12-17)
- [DONE] 5 filters -> filters19.rs. 8 oracle tests / 40 fixtures byte-exact.
- Traps: -fps_mode passthrough is required for reordered/NOPTS frames; shuffleplanes=0|2|1 is invalid upstream too; map3 defaults to 3; gray is full range in the rawvideo pipeline; shuffleframes counts separators but tokenizes.

## wave-71 - H.264 CABAC + B slices (2026-12-17)
- CABAC entropy coding, B slices (direct temporal/spatial, weighted bi), High-profile inter 8x8DCT. 19 oracle tests pixel-exact; residuals: temporal-direct chroma (2 frames) and one multi-ref B stream. Registered PENDING.
- Traps: luma-DC CBF context truncates left_cbp to u8 (0x100 -> 0); 8x8 blocks in 4:2:0 have no CBF bin; write_back_motion_list MVD offset by scan8[0]; inter 8x8 IDCT needs luma_origin(); QPEL full buffer destination 0; ref2frm[ref+2] signed; bi-pred scratchpad layout; CABAC uses the transposed zigzag.

## wave-71 - full AVOption + AVFrame (2026-12-17)
- [DONE] opt.c -> util/src/opt.rs, frame.c -> util/src/frame.rs. 258/258 option groups from real ffmpeg help text match byte-for-byte; 108 lib tests.
- Traps: av_opt_get refuses offset 0 (av_opt_get_int does not); llrint ties-to-even; rational fast path stores unreduced pairs; flags have their own range; VIDEO_RATE missing from read_number; opt_list filters any-bit vs defaults all-bit; array freed before the size_min check; av_frame_ref on an empty frame is EINVAL.

## wave-71 - swscale scalar core (2026-12-17)
- [DONE] hscale.c, hscale_fast_bilinear.c, swscale_unscaled.c, utils.c (initFilter) -> rustmpeg-swscale. 19 fixtures BYTE-EXACT (YUV<->RGB, full-chroma, gray, rgb24toyv12, 16-bit input, bilinear scales).
- [PARTIAL] input.c/output.c/vscale.c/rgb2rgb.c: multi-tap vertical output differs +-1 on ~1-2% of samples; many template paths unported. Documented, left PENDING.
- Traps: initFilter reads filter2[i*filter2Size] without +j; normalized rows can sum to 16385/4097; SWS_SCALE_AREA == SWS_BICUBIC; RGB32 mask naming is inverted and the shift is logical; only horizontal chroma subsampling is forced for RGB output; gray is full range.

## wave-72 - filter batch 20: spp/stereo3d/swapuv/telecine/thumbnail (2026-12-18)
- [DONE] vf_spp.c, vf_stereo3d.c, vf_swapuv.c, vf_telecine.c, vf_thumbnail.c -> filters20.rs. 7 oracle tests byte-exact. vf_subtitles.c skipped (libass-only frame work, no deterministic pixel path).
- Traps: av_frame_clone aliasing matters (out == oleft == oright as the same object); spp's exact DCT pair is jpeg fdct + simple idct int16 with unsigned wrapping; rawvideo fixtures silently convert unsupported formats (nv12); -fps_mode passthrough required.

## wave-72 - full AAC decoder (SBR + PS + TNS) (2026-12-18)
- [DONE] aacdec_float.c, aacdec_tab.c, aacsbr.c, aacsbr_common.c, aacps.c, aacps_common.c, aacps_float.c, aacpsdata.c, aacpsdsp_float.c -> codecs-audio. 23 fixtures (LC mono..8ch PCE, 12 rate indices, HE-AAC, HE-AACv2 PS, ADTS/ASC) every frame bit-exact, first 16 frames max error 0.
- Traps: the vendored tree is post-9.1 master (it holds a frame for SBR; release outputs each AU immediately - ported release behavior); memset of s_indexmapped[1] clears 7 ROWS; vector_fmul_window advances the window by len; VMUL4S sign from the raw cache MSB; GET_GAIN is powf(scale,-gain); ff_tns_max_bands_128 is not a long-window copy.
- Limits: 960-sample frames and USAC/LPD PATCHWELCOME; Main prediction and LTP not bit-exact; fixed-point path not ported.

## wave-72 - AV1 decoder (2026-12-18)
- [DONE] av1dec.c, av1_parse.c, cbs_av1.c(+syntax template) -> codecs-video/src/av1.rs + av1_tables.rs. 4 fixtures (key, inter, odd, 10-bit) every frame pixel-exact; more verified in dev.
- Traps: coeff CDFs reset only when primary_ref_frame == NONE; single-ref CDF order is p1..p6; cdef sec_strength 3 -> 4; dav1d zeroes loop-filter levels when both luma base levels are 0; MI arrays are superblock-padded.
- Limits: 4:2:2/4:4:4/mono/12-bit, intra block copy, qmats, film grain PATCHWELCOME; lossless not bit-exact yet; one 128x96 stream has residuals.

## wave-72 - DTS core decoder (2026-12-18)
- [DONE] dca_core.c + dcadec.c + dca_parser.c -> codecs-audio/src/dca.rs. 9 fixture tests ALL SAMPLE-EXACT (FATE core 5.1 float+fixed, x96/xch/xxch/xbr core_only, encoder matrix, downmix, bit-flip variants, LE/14-bit).
- Traps: float exactness needs the exact av_tx MDCT codelet; subband_samples points after the ADPCM history; ff_combine_frame writes at index, not append; the DTS demuxer trims 2 frames without -flags2 skip_manual; av_fast_mallocz only zeroes on realloc.
- Limits: EXSS/XLL/LBR not decoded; XCH/XXCH/X96 extensions ignored (core_only semantics).

## wave-73 - native Vorbis encoder (2026-12-18)
- [DONE] vorbisenc.c -> codecs-audio/src/vorbisenc.rs + tables. 8 stereo fixtures (48k/44.1k/8k, q -1/3/5/8/10) - all headers and audio packets byte-identical.
- Traps: the Ogg muxer rewrites the comment header (extradata from Matroska CodecPrivate); -q:a -1 uses the default quality 8; the final frame is padded with discard side data; the 1024-sample delay adds a flush packet.
- Limits: 2 channels only (like the C encoder), long-block/floor1 only.

## wave-73 - filter batch 21: tinterlace/interlace/untile/w3fdif/xbr/yaepblur (2026-12-18)
- [DONE] vf_tinterlace.c, vf_untile.c, vf_w3fdif.c, vf_xbr.c, vf_yaepblur.c -> filters21.rs. 7 oracle tests / 53 fixtures byte-exact.
- Traps: tinterlace drops the first frame and never drains the last; frame_count_out is 0-based inside filter_frame; pad fill depends on color_range; signed byte offsets for mref/pref; 0RGB32 is bgr0 on x86 and xbr keeps the 4th byte; untile keeps the input linesize; w3fdif drains two extra field outputs; yaepblur reuses uncleared SAT buffers and truncates without clipping.

## wave-73 - HEVC multi-slice/tiles/transform-skip/9-bit (2026-12-18)
- [DONE] hevc/*.c -> hevc.rs: 23/23 oracle tests pixel-exact (8/9/10/12-bit I/P/B, WPP, tiles, dependent slices, multiple slices, tskip, SAO edge restore, per-CTB RPL deblocking).
- Root causes: missing per-CTB rpl_tab (cross-slice bS + temporal MVP + same_rpl shortcut); SAO edge restore at slice/tile borders; Pps::log2_max_transform_skip_block_size defaulted to 0 via derive(Default) instead of 2 (CABAC desync); end_of_tiles_x seeding; boundary flag constants.
- Remaining: 4:2:2/4:4:4, separate planes, PCM, interlace, constrained intra, 11/14/16-bit PATCHWELCOME; persistent rice not ported.

## wave-74 - H.264 residual fixes + High10 (2026-12-18)
- [DONE] h264dec/h264_slice/h264_cabac -> h264.rs: 22/22 oracle tests pixel-exact (8-bit 4:2:0 full CAVLC/CABAC I/P/B/High8x8, temporal direct, multi-ref B 320x192, 10-bit High10 via a 16-bit pipeline). 9/12/14-bit accepted by the generic path (no fixture); mono/4:2:2/4:4:4 PATCHWELCOME.
- Fixes: fill_colmap indexes ref_count/ref_poc by LIST not field parity; B_8x8 stores ref_cache for every non-direct sub-block (-1 unused); hv_lowpass starts at src-2*rows; bi-pred averages exactly the partition; slice context presets PART_NOT_AVAILABLE; weighted luma width by partition.
- Remaining: PAFF/MBAFF, FMO/ASO, data partitioning, separate planes, 4:2:2/4:4:4/mono, SEI side data.

## wave-74 - image codecs batch: brenderpix/vble/yuv4enc/fitsenc (2026-12-18)
- [DONE] 4 image codecs -> codecs-image. 8 oracle tests: brenderpix 12/12 images exact, vble 2/2 frames exact, yuv4 4/4 and fits 5/5 encoder cases byte-identical.
- Traps: PAL8 rawvideo is indices + palette and palette words are native-endian; VBLE is a LE bitstream with a u8-truncating median predictor; FITS writes pixel data only (the muxer owns the 2880-byte header).

## wave-74 - filter batch 22: atadenoise/bbox/bitplanenoise/blackframe/yadif (2026-12-18)
- [DONE] 5 filters -> filters22.rs. 6 oracle tests byte-identical (metadata detectors compared against oracle log lines).
- Traps: yadif CHECK calls are pairwise nested and row-relative indices are negative (use absolute base indices); atadenoise lrintf is ties-to-even and expf takes a narrowed double; bitplanenoise last-row check uses -linesize; blackframe pblack is unsigned math.

## wave-74 - SBC + ADX encoders (2026-12-18)
- [DONE] sbcenc.c, adxenc.c -> codecs-audio. 13 fixtures byte-identical (SBC 10 incl. mSBC/delay/q2, ADX 4); round-trips through our decoders verified.
- Traps: SBC trailing path writes x[-7]; mSBC table toggle is persistent; joint-stereo bitfield written with subbands bits but read with subbands-1; bitpool wraps as u8. ADX: prev state carried between passes, put_sbits of clipped rounded division, header only on the first data frame.

## wave-74 - misc demuxers 4: VQF/WSD/SMJPEG (2026-12-18)
- [DONE] vqf.c, wsddec.c, smjpeg.c+smjpegdec.c+smjpegenc.c -> formats-raw. 78 crafted/real fixtures vs ffprobe 9.1; SMJPEG muxer replay byte-identical.
- Traps: WSD streams get time base 1/90000 and a channel mask 0 is EINVAL (count kept); WSD huge offsets truncate into a negative error; VQF carries bits across packets; ffio_read_size short reads are INVALIDDATA not EOF; SMJPEG flattens TXT chunks into key = value; the SMJPEG video header writes nb_frames = 0.

## wave-74 - ASF demuxer + muxer (2026-12-18)
- [DONE] asf.c/asf_tags.c/asfdec_f.c/asfenc.c -> new crate rustmpeg-formats-asf. 14 oracle tests; 9 fixtures + 2 asf_stream variants BYTE-IDENTICAL remux.
- Traps: payload timestamps are ms + preroll (3100); asfdec sets only dts (compute_pkt_fields fills pts); av_dict_set swap-remove rotates metadata order; the muxer rewrites the header at trailer (patch_header) while asf_stream patches inline; guess_pkt_duration must run before asfenc.
- Limits: asfcrypt DRM unsupported (no DES/RC4), WM/Picture not surfaced, no parser layer.

## wave-74 - MXF demuxer (2026-12-18)
- [DONE] mxfdec.c + mxf.c -> new crate rustmpeg-formats-mxf. 10 samples; 25/25 streams and 77/77 packets match ffprobe 9.1 (+nofillin+noparse, incl. payload MD5).
- Traps: ffprobe post-processes dts/duration/KEY unless +nofillin+noparse; clip-wrapped seek can land mid-KLV (byte suffix invariant); C mixes signed/unsigned index clamps; backward partition parsing inserts in the middle.
- Limits: no parser layer, no mastering-display side data, metadata on the demuxer struct, MCA channel map approximated, no AES key path.

## wave-75 - BSF batch 4: AV1 frame merge/split/metadata, E-AC-3/TrueHD core, MPEG-2/Opus metadata, DV error marker (2026-12-18)
- [DONE] 8 BSFs (+ AV1 CBS, AC-3 header, MLP parse helpers) -> rustmpeg-bsf. 9 oracle tests / 26 cases byte-identical (payloads, timestamps, flags, par_out extradata where applicable).
- Traps: avpriv_find_start_code returns after the identifier (cbs does start--); the CLI rewrites NOPTS so use showinfo for split pts; av1_frame_merge double-buffer role swap and `!idx` on usize; truehd hdr persists without a major sync.

## wave-75 - filter batch 23: cropdetect/fieldhint/freezedetect/greyedge/il (2026-12-18)
- [DONE] vf_cropdetect.c, vf_fieldhint.c, vf_freezedetect.c, vf_colorconstancy.c, vf_il.c -> filters23.rs. 7 oracle tests (46 fixtures) exact.
- Traps: greyedge INDEX_DST == INDEX_NORM aliasing; freezedetect updates its reference from the LOCAL frozen; fieldhint counter asymmetry and EOF drain; cropdetect negative crop arithmetic; duration bare numbers are seconds while the default is microseconds.

## wave-75 - MXF muxer (2026-12-18)
- [DONE] mxfenc.c -> formats-mxf/src/mxfenc.rs. 15 remuxes BYTE-IDENTICAL (OP1a/OPAtom, mpeg2, A/V, DV, j2k, 300-frame, ffv1, prores, dnxhd, metadata variants).
- Traps: header is lazy (written on the first packet); patch_header records writes at earlier offsets; CLI drops creation_time/company/product metadata; primer size shifts everything; AV_RB32(key+13) OOB read ported as the observable value.
- Limit: non-default mxf_audio_edit_rate needs pcm_rechunk (tags asserted, bytes differ).

## wave-75 - swscale exactness continuation (2026-12-18)
- 52 fixtures now BYTE-EXACT (33 added): multi-tap vertical, same-size RGB<->YUV, packed YUV/NV12 input, alpha YUVA, high-depth/BE, 16-bit intermediates.
- Root cause of the +-1: C ROUNDED_DIV is sign-aware; the port used (a+b/2)/b. Also fixed 16-bit row byte lengths, 16-bit range conversion, 8->19-bit hscale selection, YUVA alpha.
- Remaining: same-size bit-depth/planarize conversions (swscale_unscaled), packed YUV output, 16-bit packed RGB input.

## wave-76 - filter batch 24: maskedthreshold/phase/pseudocolor/selectivecolor/weave (2026-12-18)
- [DONE] 5 filters -> filters24.rs. 5 oracle tests byte-exact (80 output streams).
- Traps: phase mode reassignment lives in the analysis else branch and its int accumulator wraps; pseudocolor positional shorthand starts at c0; weave vs doubleweave differ in prev-frame lifetime; Windows case-insensitive fixture names.

## wave-76 - misc formats 5: FWSE/SDX/TMV (2026-12-18)
- [DONE] fwse.c, sdxdec.c, tmv.c -> formats-raw. 38 crafted fixtures vs ffprobe 9.1 (8 tests).
- Traps: FWSE start_offset may be negative (backward seek); SDX never sets pts info (1/90000) and does not validate rate; TMV probe needs audio >= 41 bytes and computes video bit_rate in u32.

## wave-77 - MPEG-1/2 encoder (2026-12-18)
- [DONE] mpeg12enc.c -> mpeg12enc.rs. 10 fixtures BYTE-IDENTICAL (MPEG-1/2, q5/500k, bf 0/2, g1/g12, 4:2:2, P-only), 8 prefix-identical with the exact divergence offset (oracle SIMD simple IDCT vs the C reference we follow).
- Traps: encode_block goto next_coef, ff_inverse[q<<1], permuted quant matrix, psignw keeps zeros, MPEG-1 (v-1)|1, MPEG-2 always writes per-row slice headers.

## wave-77 - video codecs batch: MVC1/2, QPEG, SMC, VQA (2026-12-18)
- [DONE] mvcdec.c, qpeg.c, smc.c, vqavideo.c -> codecs-video. 12 oracle tests; embedded prefixes exact, full FATE samples verified in dev (80/80, 60/60, 120/120, 100/100, 38/38, 11/11).
- Traps: SMC per-frame local color indices; MVC BottomUp flips only MVC2; QPEG dest-stride row copy; VQA chunk parity skip and VQA3 cross-frame state.

## wave-77 - filter batch 25: threshold/super2xsai/xmedian+tmedian/vfrdet/ssim (2026-12-18)
- [DONE] 5 filters -> filters25.rs. 6 oracle tests byte-exact / log-exact.
- Traps: super2xsai re-seeds its color matrix every output row; vfrdet counts the first delta as CFR; SSIM uninit dB uses the summed SSIM vs nb_frames; PowerShell wraps long stderr lines (use cmd /c redirection).

## wave-77 - image codecs batch 3: WBMP/HDR/EXR/VBN encoders (2026-12-18)
- [DONE] wbmpenc.c, hdrenc.c, exrenc.c, vbnenc.c, texturedspenc.c -> codecs-image. 10 tests: WBMP 6/6, HDR 6/6, VBN 8/8 byte-identical; EXR NONE/RLE 10/10 byte-identical, ZIP image-identical only (fixed-Huffman zlib).
- Traps: EXR raw fallback stores untransformed data; VBN DXT blocks start at the last row with negative stride; WBMP putv signed underflow; DXT float->int emulates cvttss2si.

## wave-78 - BSF batch 5: hevc_metadata/PGS/HAPQA/Media100/mjpegadump/packetsync (2026-12-18)
- [DONE] h265_metadata.c (+ local h265_cbs.rs), pgs_frame_merge.c, hapqa_extract.c, media100_to_mjpegb.c, mjpega_dump_header.c, packetsync.c -> rustmpeg-bsf. 6 oracle tests + 5 packetsync unit tests, all byte-identical.
- Traps: HEVC CBS canonicalises extradata (par_out != par_in on noop); NUT refuses NOPTS; AUD bytes 46 01 10; .sup is big-endian; level_auto guesses once per context.

## wave-78 - filter batch 26: scroll/vibrance/guided/edgedetect/morpho (2026-12-18)
- [DONE] 5 filters -> filters26.rs. 5 oracle tests byte-exact.
- Traps: vibrance gbrp map is R->2 G->0 B->1; edgedetect DIRECTION_45UP compares the anti-diagonal; morpho LUT indexes are chord lengths and min_out_place b is base+d.

## wave-78 - util core batch: mem/avstring/parseutils/timecode (2026-12-18)
- [DONE] mem.c, avstring.c, parseutils.c, timecode.c -> rustmpeg-util. 19 CLI-derived oracle tests + units.
- Traps: NTSC timecode adjust mixes unsigned/int; av_utf8_decode top==0 underflows; av_memcpy_backptr overlaps; %Y does not skip whitespace and %J caps at 4 digits; strtok skips delimiter runs.

## wave-79 - misc formats 6: XMD/DFA/Westwood AUD/THP (2026-12-18)
- [DONE] xmd.c, dfa.c, westwood_aud.c + westwood_audenc.c, thp.c -> formats-raw. 53 fixtures vs ffprobe 9.1; Westwood AUD muxer byte-identical.
- Traps: DFA probe reads offset 16 and its sticky EOF flag matters; XMD never validates the magic; THP fps is an f32 bit pattern with an inverted time base; WSAUD empty IMA packets reset pos.

## wave-79 - audio codecs batch: TrueSpeech/DSS SP/BMV audio/Westwood SND1 (2026-12-18)
- [DONE] truespeech.c, dss_sp.c, bmvaudio.c, ws-snd1.c -> codecs-audio. 8 oracle tests, all sample-exact (max error 0).
- Traps: the pinned TrueSpeech source is newer than the 9.1 oracle (port follows 9.1); DSS_SP_FORMULA casts to int before >> 15; mixed signed/unsigned arithmetic wrapped explicitly.

## wave-80 - misc formats 7: BFI/BMV/YOP (2026-12-18)
- [DONE] bfi.c, bmv.c, yop.c -> formats-raw. 28 crafted fixtures vs ffprobe 9.1 (7 tests).
- Traps: BFI chunk magic is IVAS (C compares MKTAG(SAVI) BE); BMV has no probe and sends audio before video; YOP delivers video one call late with the odd-frame marker; ffio_read_size short reads are INVALIDDATA in 9.1.

## wave-80 - filter batch 27: swaprect/pixelize/cas/chromanr/amplify (2026-12-18)
- [DONE] 5 filters -> filters27.rs. 6 oracle tests byte-exact.
- Traps: cas adds two extrema (mn+mn2) instead of min/max; pixelize reduces block_w[0]; amplify drops the tail at EOF and blends from the middle frame; chromanr chooses its variant from float thresholds but compares ints; swaprect preserves the overlapping memcpy order.

## wave-80 - image codecs batch 4: PSD/QuickDraw/TXD/VQC (2026-12-18)
- [DONE] psd.c, qdrw.c, txd.c, vqcdec.c -> codecs-image. 9 tests; 36 samples/frames pixel-exact vs ffmpeg 9.1.
- Traps: PSD is channel-major and its bitmap pixel_size is 0; QuickDraw RGB555 is a native u16 write and decode_rle wraps; TXD takes demuxed texture packets; VQC needs AVI dimensions.

## wave-81 - audio codecs batch 2: OSQ/RALF/SC-4 (2026-12-18)
- [DONE] osq.c, ralf.c, misc4.c -> codecs-audio. 6 oracle tests, all sample-exact (max error 0) on FATE/archive samples.
- Traps: OSQ history registers are fixed buffer offsets and it is a LE bitstream; RALF pairs 8192-byte packets with the next packet; misc4's truncated tail is uninitialized in C (zero-filled here, prefix compared).

## wave-82 - video codecs batch 2: CYUV/AURA, FRWU, VCR1, Tiertex SEQ (2026-12-18)
- [DONE] cyuv.c, frwu.c, vcr1.c, tiertexseqv.c -> codecs-video. 16 oracle tests; prefixes byte-exact, full samples exact in dev.
- Traps: CYUV raw branch resets stream_ptr and writes bottom-up; AURA shifts table pointers; Tiertex is an LE bitstream with persistent frame/palette; VCR1's size check bounds all indexing.

## wave-82 - BSF batch 6: dovi_split/vvc_mp4toannexb/vvc_metadata/lcevc_metadata (2026-12-18)
- [DONE] dovi_split.c, vvc_mp4toannexb.c, h266_metadata.c, lcevc_metadata.c -> rustmpeg-bsf (+ h266_cbs.rs, lcevc_cbs.rs). 2 oracle tests / 16 cases byte-identical, par_out extradata compared.
- Traps: RBSP extraction keeps a trailing zero of the next start code; VVC zero-byte rule type 12..18 vs LCEVC first unit only; VVC NAL type is in byte 1; AUD pic_type B=2 beats P=1; the MPEG-TS muxer rewrites VVC payloads.

## wave-83 - filter batch 28: lut2/tlut2/tpad/huesaturation/pp7/vectorscope (2026-12-18)
- [DONE] 5 filters -> filters28.rs. 8 oracle tests byte-exact.
- Traps: lut2 LUT store reproduces x86 cvttsd2si truncation; vectorscope flips output planes to negative linesize (explicit row reversal needed); flags have no min/max enforcement; pp7 aliases int16 block/temp.

## wave-83 - image codecs batch 5: YLC/RASC/SGA/PNG parser (2026-12-18)
- [DONE] ylc.c, rasc.c, sga.c, png_parser.c -> codecs-image. 9 oracle tests; YLC 100 frames MD5-identical, RASC/SGA byte-identical, PNG parser packet sizes exact.
- Traps: rawvideo -vsync duplicates frames (use -fps_mode passthrough); RASC needs strict adler32 rejection; PNG parser uses a uint32 -1 sentinel; SGA calls av_clip(a,0,-1).

## wave-84 - misc formats 8: 4XM/MTV/BRSTM/NC (2026-12-18)
- [DONE] 4xm.c, mtv.c, brstm.c, ncdec.c -> formats-raw. 27 fixtures vs ffprobe 9.1 (probe scores, stream fields, packets, payload hexdumps).
- Traps: BRSTM read32 is endian-aware; MTV uses data_offset = 512; 4XM header scan needs chunk padding and its video payload includes the chunk tag; BRSTM ADPCM coefficients are re-read at pos+toffset.

## wave-84 - audio codecs batch 3: PAF/CIN/VMD audio (2026-12-18)
- [DONE] pafaudio.c, dsicinaudio.c, vmdaudio.c -> codecs-audio. 7 tests, every packet byte-exact on FATE samples + a stereo KAT.
- Traps: VMD chunk_size adds a boolean (channels, not 2*channels); DSICIN's first packet emits a seed sample plus size-2 deltas; PAF ignores trailing bytes but consumes the packet.

## wave-85 - filter batch 29: field/separatefields/dblur/tile/lumakey (2026-12-18)
- [DONE] vf_field.c, vf_separatefields.c, vf_dblur.c, vf_tile.c, vf_lumakey.c -> filters29.rs. 7 oracle tests byte-exact.
- Traps: field/separatefields only move plane pointers and double linesizes; the angle is computed in double before narrowing; tile needs the draw matrix/range rules; lrintf keeps the low 32 bits.

## wave-85 - misc formats 9: AST/AEA/Filmstrip (2026-12-18)
- [DONE] astdec/astenc/ast.c, aeadec/aeaenc, filmstripdec/filmstripenc -> formats-raw. 43 fixtures vs ffprobe 9.1; all three muxers byte-identical.
- Traps: tag 0 maps to ADPCM_AFC; AST probe is integer math; chunk size is per-channel with unsigned wrap; AEA probe compares words 212 bytes apart; Filmstrip's failed seek on short files parses from offset 0.

## wave-86 - video codecs batch 3: GDV/IDCIN/CSCD/PAF (2026-12-18)
- [DONE] gdv.c, idcinvideo.c, cscd.c, pafvideo.c -> codecs-video. 14 oracle tests; prefixes exact, full FATE samples exact in dev.
- Traps: GDV preamble doubles as LZ history; IDCIN is LSB-first with a prev-symbol Huffman tree; CSCD stores bottom-up and wraps deltas; PAF case 7 reuses state from 5/6.

## wave-86 - audio codecs batch 4: DPCM/S302M/VIMA (2026-12-18)
- [DONE] dpcm.c, s302m.c, vima.c -> codecs-audio. 12 oracle tests, all sample-exact.
- Traps: C truncations preserved (SDX2 wrap, Gremlin unclipped, SOL mono double update); VIMA hint is int8_t; S302M tiny packets rejected instead of dividing by zero.

## wave-86 - filter batch 30: fieldorder/framestep/lagfun/maskfun/removegrain (2026-12-18)
- [DONE] 5 filters -> filters30.rs. 9 oracle tests (85 cases) byte-exact.
- Traps: framestep keeps indices 0,2,4 (counter checked before forwarding); fieldorder iterates every plane and the bff in-place pass aliases; maskfun default sum=10 yields the pre-filled frame; removegrain skip flags are global across planes.

## wave-87 - misc formats 10: MGSTS/MUSX/TXD/MTAF (2026-12-18)
- [DONE] mgsts.c, musx.c, txd.c, mtaf.c -> formats-raw. 41 crafted fixtures vs ffprobe 9.1 (8 tests).
- Traps: MGSTS reads its codec tag BE against an LE table (case-insensitive fallback is byte-order sensitive); MUSX probe is RB32 vs MKBETAG but the version is LE; TXD relies on switch fallthrough; MTAF block_align = 0x110*channels/2.

## wave-87 - filter batch 31: extractplanes/alphaextract/blackdetect/kerndeint/delogo/tiltandshift (2026-12-18)
- [DONE] vf_extractplanes.c, vf_blackdetect.c, vf_kerndeint.c, vf_delogo.c, vf_tiltandshift.c -> filters31.rs. 10 oracle tests byte-exact.
- Traps: delogo border rows come from logo_y1/y2; the CLI passes a shared frame (out-of-place path); blackdetect needs a literal av_ts_make_time_string2; kerndeint aligns width to 16; ya8 planes=a reads past the pixel.

## wave-87 - image codecs batch 6: PhotoCD/IFF/QTRLE dec+enc (2026-12-18)
- [DONE] photocd.c, iff.c, qtrle.c, qtrleenc.c -> codecs-image. 9 oracle tests; all samples pixel-exact, QTRLE encoder byte-identical.
- Traps: PhotoCD interp_lowres writes two lines per step; IFF LUT32 is MSB-first group encoding; QTRLE keeps a persistent reference frame (copy-on-write).
- Note: rustmpeg-util pixfmt descriptor table is stale for high enum values (RGB0 119 vs 166, RGB444 52 vs 55) - iff.rs avoided it.

## wave-88 - pixfmt descriptor table audit (2026-12-18)
- Fixed the only real mismatches in rustmpeg-util pixfmt.rs: missing opencl (179, HWACCEL) and rgbf16le flags (RGB|FLOAT = 544). The earlier RGB0/RGB444 claim was wrong (release/9.1 has RGB0=119, RGB444LE=52).
- New oracle_pixfmt test: 270-row upstream fixture round-trips name<->id, flags and exported constants. Limit: comma-separated aliases are not matched by av_pix_fmt_from_name.

## wave-88 - misc formats 11: G.723.1/XA/NIST Sphere (2026-12-18)
- [DONE] g723_1.c, xa.c, nistspheredec.c -> formats-raw. 51 fixtures vs ffprobe 9.1 (7 tests).
- Traps: G.723.1 packet pos resets to -1; NIST rejects avio_tell >= header_size even on end_head and sticky EOF processes an extra empty line; XA counts full blocks for short packets and clips the bit rate.

## wave-88 - filter batch 32: siti/mpdecimate/shufflepixels/estdif/histogram+thistogram (2026-12-18)
- [DONE] 5 filters -> filters32.rs. 10 oracle tests byte-exact (112 fixtures).
- Traps: Rust !tff is bitwise NOT (use tff == 0); pick_format has_alpha is nb_components%2==0; C prints nan for %f of NaN; thistogram aliased clones need ,copy for a stable oracle.

## wave-89 - filter batch 33: geq/fps/decimate/backgroundkey/setparams (2026-12-18)
- [DONE] vf_geq.c, vf_fps.c, vf_decimate.c, vf_backgroundkey.c, vf_setparams.c (+setrange/setfield) -> filters33.rs. 14 oracle tests byte-exact.
- Traps: geq alpha default is 0 (init runs before config_props); geq double->u8 is cvttsd2si then low byte; fps frames_out lags; decimate drops frame 0 of the first cycle; backgroundkey compares in float.

## wave-90 - image parsers batch 7: GIF/BMP/DPX/HDR (2026-12-18)
- [DONE] gif_parser.c, bmp_parser.c, dpx_parser.c, hdr_parser.c -> codecs-image. 20 oracle tests, 12 chunk sizes per fixture; packets partition the input exactly.
- Traps: DPX LE magic is XPDS in the file and its early return skips the state reset (negative next clamped); BMP needs 8 bytes of state; GIF memcmp reads past the end; packet splits genuinely depend on chunk size.

## wave-89 - audio codecs batch 5: FastAudio/RKA/QDMC (2026-12-18)
- [DONE] fastaudio.c, rka.c, qdmc.c -> codecs-audio. 6 oracle tests; whole-file sample-exact (max error 0) for all three.
- Traps: VLC offset -1 shifts every symbol; QDMC is an LE bitstream with VLC_INIT_LE; the FFT plane base is needed in both re/im indices; use wrapping arithmetic where C wraps.

## wave-90 - filter batch 34: blockdetect/blurdetect/scdet/readvitc/photosensitivity (2026-12-18)
- [DONE] vf_blockdetect.c, vf_blurdetect.c, vf_scdet.c, vf_readvitc.c, vf_photosensitivity.c -> filters34.rs. 51 oracle tests exact.
- Traps: blockdetect keeps its gradient buffer across frames; blurdetect mixes float/double accumulators; readvitc thresholds are truncated double*255; photosensitivity ring modulus is the frames option.

## wave-91 - video codecs batch 4: EACMV/TrueMotion2RT/EATGV/EATGQ (2026-12-18)
- [DONE] eacmv.c, truemotion2rt.c, eatgv.c, eatgq.c (+eaidct) -> codecs-video. 5 oracle tests; embedded prefixes pixel-exact.
- Traps: EATGV/EATGQ are LE bitstream readers; the EA IDCT has its own constants and a transposed column pass with block[0] += 4; EATGQ mixes unchecked header accessors with checked block reads.

## wave-91 - audio codecs batch 6: PCM Blu-ray (+PAMF), PCM DVD, S302M encoder (2026-12-18)
- [DONE] pcm-bluray.c, pcm-dvd.c, s302menc.c -> codecs-audio. 20 oracle tests, all byte-exact.
- Traps: av_channel_layout_default picks the first table entry per count (3 -> 2.1, 5 -> 5.0(back)); Blu-ray pads even channels and reorders LFE last; DVD packets can end mid-block; S302M VUCF framing is stateful.

## wave-91 - misc formats 12: WADY/DCSTR/SDS (2026-12-18)
- [DONE] wady.c, dcstr.c, sdsdec.c -> formats-raw. 27 crafted fixtures vs ffprobe 9.1 (3 tests), payload md5-checked.
- Traps: WADY read_header validates nothing; DCSTR marker at 213 and block_align = align*channels; SDS has an avio_feof latch (file ending on a packet boundary is INVALIDDATA) and unsigned wrapping in byte2_read.

## wave-91 - BSF batch 7: lcevc_merge (2026-12-18)
- [DONE] lcevc_merge.c -> rustmpeg-bsf. 8 oracle cases / 22 packets byte-identical (via a C harness - the CLI cannot build a dual-input bsf chain).
- Traps: av_rescale_q(NOPTS) returns NOPTS+1; packetsync extrapolation can clear the last enhancement packet; get_nalsize wraps as unsigned.
- Not delivered: dovi_rpu, dts2pts, trace_headers (each needs multi-thousand-line CBS/RPU dependencies).

## wave-91 - filter batch 35: owdenoise/showpalette/tmidequalizer/colordetect/addroi (2026-12-18)
- [DONE] vf_owdenoise.c, vf_showpalette.c, vf_tmidequalizer.c, vf_colordetect.c, vf_addroi.c -> filters35.rs. 31 oracle tests exact.
- Traps: showpalette outputs RGB32 (bgra on LE) and changes dimensions; tmidequalizer divides by hsize not the pixel count; colordetect threshold*255 via lrintf; addroi side data is byte-packed with per-entry strides; detelecine 9.1 is not oracle-stable.

## wave-92 - image codecs batch 8: XL/FIC/RSCC/Dxtory (2026-12-18)
- [DONE] xl.c, fic.c, rscc.c, dxtory.c -> codecs-image. 12 oracle tests; all embedded frames pixel-exact vs ffmpeg 9.1.
- Traps: FIC re-emits the post-cursor frame for skips but regets from the pre-cursor frame; RSCC AVI side data forces palette alpha; Dxtory v1 odd-margin loop overwrites the row start.

## wave-92 - misc formats 13: AVR/EPAF/BIT (2026-12-18)
- [DONE] avr.c, epafdec.c, bit.c (demux+mux) -> formats-raw. 8 oracle tests; 37 fixtures vs ffprobe 9.1; BIT muxer byte-identical.
- Traps: AVR probe scores supported channels lower than unsupported; bps=12 mixes 16-bit packet sizing with a 12-bit align; EPAF read_header never checks the magic and the probe magic selects endianness; BIT size counts bits AND words, zero-size frames are empty packets.

## wave-91 - filter batch 36: pixdesctest/showinfo/signalstats/readeia608/dctdnoiz (2026-12-18)
- [DONE] vf_pixdesctest.c, vf_showinfo.c, vf_signalstats.c, vf_readeia608.c, vf_dctdnoiz.c -> filters36.rs. 29 oracle tests exact.
- Traps: dctdnoiz sigma_th is an int parameter and its IDCT add-path associates as (old+a)+b; signalstats hue is atan2f(u-128, v-128) as int16; showinfo checksums include padding; readeia608 truncates its float window.

## wave-93 - DAUD/iLBC/DERF formats + image parsers 9 + PCM/DFPWM encoders (2026-12-18)
- [DONE] dauddec/daudenc, ilbc, derf -> formats-raw (mux replays byte-identical).
- [DONE] mjpeg_parser, jpeg2000_parser, jpegxs_parser, mjpegenc_huffman -> codecs-image (19 tests, packet-exact).
- [DONE] pcm-blurayenc, pcm-dvdenc, dfpwmenc -> codecs-audio (17 tests, byte-exact).
- Traps: daud 5.1(side) 0x60F and sticky EOF; ilbc short frame dropped; MJPEG parser must skip entropy data; JPEG2000 parser can return a negative next; JXS PIH reports even dims; upstream Huffman qsort is unstable.

## wave-93 - video codecs batch 5: v210x/m101/CLJR enc/SMC enc (2026-12-18)
- [DONE] v210x.c, m101.c, cljrenc.c, smcenc.c -> codecs-video. 16 oracle tests; decoders pixel-exact, encoders byte-identical.
- Traps: M101 10-bit writes need the destination row base; AVI strf extradata starts after the 40-byte header; v210x demuxer pads width to a multiple of 48; SMC gop decision uses frame_num % gop_size.

## wave-94 - filter batch 37 finished: nlmeans/framerate/bwdif/qp/ccrepack (2026-12-18)
- [DONE] vf_nlmeans.c, vf_framerate.c, vf_bwdif.c, vf_qp.c, vf_ccrepack.c -> filters37.rs. 22 oracle tests byte-exact.
- The bwdif failures were a missing early-out: FILTER1 writes the plain temporal average when the max temporal diff is 0; yadif's FILTER has no such early-out.

## wave-94 - util batch 2: dict/log/channel_layout/bprint (2026-12-18)
- [DONE] dict.c (opt.rs), log.c (log.rs), channel_layout.c (frame.rs), bprint.c (bprint.rs). 19 oracle tests; whole util crate 203 passed.
- Traps: AVBPrint automatic capacity is 1004 (1024-20); masked_description needs strictly increasing ids; retype returns 1 for lossy success; av_dict_copy collapses duplicates unless MULTIKEY; the workspace ffmpeg.exe shadows the oracle on PATH.

## wave-94 - misc formats 15: IRCAM/AFC/ADS (2026-12-18)
- [DONE] ircam.c+ircamdec.c+ircamenc.c, afc.c, ads.c -> formats-raw. 10 oracle tests; 36 fixtures vs ffprobe 9.1; IRCAM mux byte-identical.
- Traps: IRCAM probe precedence A || B && C && D; the muxer only accepts the LE tag table; AFC data_end = rb32+32 and short reads are CORRUPT; ADS reads SSbd inside its 12-byte skip and divides before multiplying for duration; lrintf on Windows is 32-bit long.

## wave-95 - video codecs batch 6: DSICIN/CLLC/EATQI/TrueMotion1 (2026-12-18)
- [DONE] dsicinvideo.c, cllc.c, eatqi.c, truemotion1.c -> codecs-video. 10 oracle tests; all embedded prefixes pixel-exact.
- Traps: DSICIN RLE pointer overrun tracked with isize; CLLC payload is 16-bit byte-swapped and its ARGB predictor skips alpha-0; EATQI uses the EA IDCT with 32-bit word byte-swap; TrueMotion1 carries its canvas across packets (copy-on-write) and regenerates predictors only on table changes.

## wave-95 - audio codecs batch 8: MPC7/MPC8/WaveSynth (2026-12-18)
- [DONE] mpc.c, mpc7.c, mpc8.c, ffwavesynth.c -> codecs-audio. 9 oracle tests; 456/456 frames sample-exact for both Musepack versions and both WaveSynth fixtures.
- Traps: MPA apply_window is offset-relative; MPC7 subtracts the 4-byte header from its bit budget; MPC8 is fragment-based (zero-byte consumption is normal); FATE .pcm refs for Musepack are stale.

## wave-96 - misc formats 16: VC-1 test, FLIC, MM (2026-12-18)
- [DONE] vc1test.c + vc1testenc.c, flic.c, mm.c -> formats-raw. 4 oracle test groups; 45 fixtures vs ffprobe 9.1; the vc1test muxer is byte-identical.
- Traps: FLIC captures pkt->pos once before the chunk scan; VC-1 extradata is a raw sequence header; MM chunk length includes the preamble; TFTD bit_rate uses the video rate (0).

## wave-96 - image batch 10 + video batch 7 (2026-12-18)
- [DONE] mwsc.c, cpia.c, wcmv.c, mvha.c -> codecs-image (+ inflate_safe: the shared one-shot inflate can loop forever on truncated input - bounded port used).
- [DONE] fmvc.c, eamad.c, hq_hqa.c -> codecs-video (pixel-exact on FATE). [PENDING] imm6.c: wrapper ported and tested, but the FATE sample is H.264 High 10 that the crate decoder does not yet reproduce.
- Traps: MVHA tag is RB32 compared to LE MKTAG; FMVC XOR steps 32-bit words; HQ slice offsets are post-tag; EAMAD uses int16 quant reinterpretation.

## wave-96 - filter batch 38: hqx/fspp/idet/pullup/palettegen (2026-12-18)
- [DONE] vf_hqx.c, vf_fspp.c, vf_idet.c, vf_pullup.c, vf_palettegen.c -> filters38.rs. 25 oracle tests byte-exact.
- Traps: hqx pattern bits are compressed (DROP4) and quadrant bases are uint32; FIX truncates rather than rounds; pullup get_frame must advance first inside the loop; palettegen qsort comparator yields ascending order and the transparency slot is pal[-1].

## wave-97 - filter batch 39: hsvkey/hsvhold/vaguedenoiser/deshake/ciescope (2026-12-18)
- [DONE] vf_hsvkey.c, vf_vaguedenoiser.c, vf_deshake.c (+transform.c), vf_ciescope.c -> filters39.rs. 26 oracle tests byte-exact.
- Traps: hsvkey hue is recomputed in double then narrowed and blend compares > FLT_MIN; deshake's transform is stateful with integer division for center_x but width/2.0 for the pivot; ciescope's tongue outline leaves alpha 0 so the background overwrites it.

## wave-97 - H.264 High10 stream fix + multi-slice (2026-12-18)
- [DONE] imm6.c now fully covered; H.264 multi-slice streams pixel-exact (8-bit CABAC/CAVLC, High10, slice-max-size, 4 slices).
- Root causes: neighbor_transform_size was only computed in the inter branch of fill_decode_caches (C computes it for every MB, desyncing CABAC context 399+n); pred8x8l DC_128 wrote 128 instead of 1<<(bd-1).
- Remaining H.264 limits: mono/4:2:2/4:4:4, PAFF/MBAFF, FMO/ASO, data partitioning, SEI side data.

## wave-98 - filter batch 40: alphamerge/displace/freezeframes/framepack/removelogo (2026-12-18)
- [DONE] vf_alphamerge.c, vf_displace.c, vf_freezeframes.c, vf_framepack.c, vf_removelogo.c -> filters40.rs. 38 oracle tests byte-exact.
- Traps: freezeframes queues source frames while dropping (not lockstep); framepack columns writes averaged chroma twice and frameseq doubles the time base; removelogo blurs in place; displace blank values depend on RGB vs YUV.

## wave-98 - misc formats 17: RSD/RedSpark/Boa demuxers + OMA muxer (2026-12-18)
- [DONE] rsd.c, redspark.c, boadec.c, omaenc.c -> formats-raw. 9 oracle tests; 52 fixtures vs ffprobe 9.1; OMA muxer byte-identical.
- Traps: RedSpark probe encryption is identity for plaintext, and its duration is u32 before widening; Boa probe accepts 0 channels then the header returns ENOSYS; RSD reads the data offset only for specific versions; sticky EOF adapters required.

## wave-99 - filter batch 41: limitdiff/mergeplanes/varblur/identity+msad/corr (2026-12-18)
- [DONE] vf_limitdiff.c, vf_mergeplanes.c, vf_varblur.c, vf_identity.c, vf_corr.c -> filters41.rs. 40 oracle tests byte-exact.
- Traps: -filter_threads does not apply to -filter_complex (use -filter_complex_threads 1 for float sums); auto-inserted scale between differing input formats; limitdiff uses the input linesize; varblur SAT is row-1-indexed and wraps unsigned.

## wave-100 - misc formats 18: WVE/3DO STR/CDXL (2026-12-18)
- [DONE] wvedec.c, 3dostr.c, cdxl.c -> formats-raw. 27 fixtures vs ffprobe 9.1 (3 tests); no muxers exist upstream for these.
- Traps: 3DO chunk tag is SNDS and ctrl_size is unsigned; CDXL audio_size is uint16 (truncates) and its probe mixes endianness; WVE validates almost nothing beyond its probe.

## wave-101 - audio codecs batch 9: PCM DVD-A/HCOM/RoQ DPCM (2026-12-18)
- [DONE] pcm-dvda.c, hcom.c, roqaudioenc.c -> codecs-audio. 13 tests; PCM DVD-A 16024/16024 exact, HCOM exact both modes, RoQ encoder packets byte-identical.
- Traps: DVD-A header_size is 3 + private length and group 2 precedes group 1; HCOM dict entries are unsigned; the RoQ chunk preamble IS the encoder packet header.

## wave-102 - filter batch 42: exposure/multiply/remap/psnr/colormap (2026-12-18)
- [DONE] vf_exposure.c, vf_multiply.c, vf_remap.c, vf_psnr.c, vf_colormap.c -> filters42.rs. 33 oracle tests exact.
- Traps: multiply planes-copy reads the FACTOR input; psnr metadata narrows to float and its printed min/max are swapped; remap addresses map rows in samples; colormap alpha is untouched on non-writable input.

## wave-102 - video codecs batch 8: NotchLC/TrueMotion2/SVQ1/HQX (2026-12-18)
- [DONE] notchlc.c, truemotion2.c, svq1dec.c, hqx.c -> codecs-video. 8 oracle tests; every FATE frame MD5-exact.
- Traps: NotchLC is an LE bitstream with LZ4 history wrap (and the pinned source differs from release/9.1); TrueMotion2's `int ct` shifts arithmetically; SVQ1 rewinds Y but not Yo; HQX CBP is a pre-expanded table with duplicated-nibble symbols.

## wave-103 - image codecs batch 11: IMM4/IMM5/MidiVid/Cintel RAW (2026-12-18)
- [DONE] imm4.c, imm5.c, midivid.c, cri.c -> codecs-image. 14 oracle tests; all fixtures pixel-exact.
- Traps: IMM4 byte-swaps the packet then reads BE; IMM5's SPS/PPS sit at fixed offsets before the payload; MidiVid's skip mask is LSB-first but consumed bottom-up; CRI is an LE bitstream.

## wave-103 - misc formats 19: APC/NSP/SVS (2026-12-18)
- [DONE] apc.c, nspdec.c, svs.c -> formats-raw. 17 fixtures vs ffprobe 9.1 (4 tests); no muxers exist upstream for these.
- Traps: NSP probe reads DS16 at the IFF size slot and its chunk tags are BE with LE sizes while audio starts right after the header; SVS uses AV_ROUND_INF for pitch->rate; APC keeps CORRUPT on a short tail.

## wave-104 - filter batch 43: stack/vif/xpsnr/vmafmotion/fsync (2026-12-18)
- [DONE] vf_stack.c, vf_vif.c, vf_xpsnr.c, vf_vmafmotion.c, vf_fsync.c -> filters43.rs. 44 oracle tests exact.
- Traps: xstack h%d in the vertical half adds width (upstream bug); xpsnr discards highds when w_act <= 12; fsync drops the buffered frame when the map ends; vmafmotion's C denominator overflows int.

## wave-104 - misc formats 20: MVI/JV/Smush (2026-12-18)
- [DONE] mvi.c, jvdec.c, smush.c -> formats-raw. 39 crafted fixtures vs ffprobe 9.1 (7 tests).
- Traps: MVI's audio accumulator wraps in uint64; JV's banner is at offset 4 and video packets have pos=-1; Smush mixes BE chunk tags with LE SANM fields.

## wave-105 - video batch 9 + audio batch 10 (2026-12-18)
- [DONE] imx.c, prosumer.c, cdtoons.c, mv30.c -> codecs-video (9 tests; every frame exact, MV30 on a real sample).
- [DONE] ra144enc.c, lpc.c, lsp.c -> codecs-audio (8 tests; RA-144 packets byte-identical, LPC/LSP bit-exact vs compiled C).
- Traps: ProSumer discard default is 95 and bytestream2 clamps; MV30 IDCT is unsigned-wrapping; evaluate_lls receives the previous model pointer and factor/covar alias one matrix.

## wave-106 - image codecs batch 12: fax/jfdctint/MagicYUV enc/ProRes enc (2026-12-18)
- [DONE] faxcompr.c, jfdctint.c, magicyuvenc.c, proresenc_anatoliy.c -> codecs-image. 25 tests; fax pixel-exact, both encoders byte-identical.
- Traps: put_bits is unmasked in release C, AV_QSORT is FFmpeg's own quicksort, 444 chroma block order differs from luma, fdctdsp picks islow_10 for ProRes.

## wave-107 - filter batch 44: grayworld/find_rect/cover_rect/paletteuse/latticepal (2026-12-18)
- [DONE] vf_grayworld.c, vf_find_rect.c, vf_cover_rect.c, vf_paletteuse.c, vf_latticepal.c -> filters44.rs. 40 oracle tests byte-exact.
- Traps: cover_rect blur taps are fixed offsets (ox-1/oy-1/ox+w/oy+h); palette Oklab K is (1<<16)-1; AV_QSORT is the UCRT qsort (unstable order observable); latticepal reuses arrays as cursors; paletteuse last_out is post-dither.

## wave-108 - misc formats 21: ALP/SDNS/PMP (2026-12-18)
- [DONE] alp.c (demux+mux), sdns.c, pmpdec.c -> formats-raw. 6 oracle tests; 39 fixtures vs ffprobe 9.1; ALP mux byte-identical.
- Traps: ALP adpcm compare includes the NUL and header_size excludes the first 8 bytes; SDNS probe is unsigned while the demuxer casts to int; PMP read_header validates nothing.

## wave-109 - misc formats 22: AMR/QCP/TAK (2026-12-18)
- [DONE] amr.c (demux+mux), qcp.c, takdec.c -> formats-raw. 7 oracle tests; 45 fixtures vs ffprobe 9.1; AMR mux byte-identical.
- Traps: avio_read_partial returns AVERROR_EOF while avio_read returns 0; TAK needs a sticky-EOF wrapper and its streaminfo is LE bit-packed with CRC-24 seeded 0xCE04B7; QCP swallows a byte on odd positions and wraps unsigned sizes.

## wave-110 - audio codecs batch 11: CNG enc/WavArc dec/ADTS header+parser (2026-12-18)
- [DONE] cngenc.c, wavarc.c, adts_header.c, adts_parser.c -> codecs-audio. 14 tests; CNG packets byte-identical, WavArc sample-exact, ADTS headers field-exact.
- Traps: WavArc LPC sum>>4 is an arithmetic shift before the cast; a decode step may consume 0 while emitting a frame; 0CPY S16 is big-endian; the ADTS rate table has 16 entries and size*8*rate wraps unsigned.

## wave-110 - video codecs batch 10: DV + RTV1 + SheerVideo (2026-12-18)
- [DONE] dvdec.c/dv.c/dv_profile.c/dvdata.c (DV SD 4:1:1/4:2:0/4:2:2 pixel-exact) and rtv1.c. [PARTIAL] sheervideo.c: only YbYr is implemented and exact - left PENDING.
- Traps: dv_init_static folds the sign bit into the VLC; y_ptr uses (mb_y*linesize + mb_x) << 3; edge chroma writes into padding; RTV1 keeps the previous block state; Sheer chroma +128 wraps.

## wave-111 - image codecs batch 13: MSS4/HAP enc/LZW enc (2026-12-18)
- [DONE] mss4.c, hapenc.c, lzwenc.c -> codecs-image. MSS4 all 17 FATE frames asserted, HAP 10 packets and LZW TIFF/GIF streams byte-identical.
- The agent also wrote a second RTV1 port into the image crate; it duplicated the committed video-crate one, so I removed it before committing.
- Traps: MSS4 rounding differs per pass and state persists across packets; snappy's hash mask is a byte offset and kMaxHashTableBits is 15.

## wave-111 - misc formats 23: ACM/EA cdata/FRM/QOA (2026-12-18)
- [DONE] acm.c, eacdata.c, frmdec.c, qoadec.c -> formats-raw. 28 fixtures vs ffprobe 9.1 (4 oracle tests + 13 units).
- Traps: ACM extradata includes the BE magic at offset 0 while its fields are LE; QOA's global header is 8 bytes and read_header seeks back 4; QOA frame size < 8 is EINVAL; FRM emits exactly one packet.

## wave-112 - audio codecs batch 12: Nellymoser enc + WMA enc (2026-12-19)
- [DONE] nellymoserenc.c, wmaenc.c -> codecs-audio. 8 tests; both encoders BYTE-IDENTICAL to ffmpeg 9.1 (oracle needs -cpuflags 0).
- Traps: release/9.1 wmaenc differs from master (in-place window, no AudioFrameQueue); WMACoef is float; the CLI drops the priming WMA packet; forward MDCT map is SCATTER.

## wave-113 - misc formats 24: HCOM/OSQ/LVF demuxers + CRC muxer (2026-12-19)
- [DONE] hcom.c, osq.c, lvfdec.c, crcenc.c -> formats-raw. 29 fixtures vs ffprobe 9.1; CRC muxer byte-identical.
- Traps: OSQ extradata is file bytes 8..56; LVF hardcodes the audio stream index to 1 (audio-only always INVALIDDATA) and captures pos at entry; HCOM probe needs 132 bytes; CRC is Adler-32 seeded 1 written only in the trailer.

## wave-114 - filter batch 45: zoompan/tonemap/sab/signature/datascope (2026-12-19)
- [DONE] vf_zoompan.c, vf_tonemap.c, vf_sab.c, vf_signature.c, vf_datascope.c -> filters45.rs. 45 oracle tests byte-exact.
- Traps: zoompan swaps out_time/time in its enum index order; tonemap MIX expands without parentheses and mixes float/double; signature never resets midcoarse and its Holk scan cannot see offset 0; datascope color2 fills one colour but writes the text reversed.

## wave-117 - util batch 3: SHA-512/Murmur3/RIPEMD/hash registry (2026-12-19)
- [DONE] sha512.c, murmur3.c, ripemd.c, hash.c -> rustmpeg-util. 10 oracle tests (ffmpeg -f hash for all 15 hashes + KATs).
- Traps: SHA-512 padding is a 16-byte length field; RIPEMD-320 CONFIG_SMALL swaps differ from the unrolled order; murmur3 state_pos can be 16 after an exactly-filled block; final_hex truncates but NUL-terminates.

## wave-117 - codec descriptors + profiles (2026-12-19)
- [DONE] codec_desc.c, profiles.c -> rustmpeg-codec-core. 546/546 descriptors match ffmpeg -codecs; 23 profile tables.
- Trap: the pinned 9.1.git tree differs from release/9.1 in 3 descriptor entries (avs/cavs long names, pcm_pamf) - ported release/9.1.

## wave-117 - swscale continuation 2 (2026-12-19)
- 79 fixtures now BYTE-EXACT (27 added): planar bit-depth conversions (full DITHER_COPY), NV12/NV21 both ways, yuv422p<->packed YUV, 16-bit packed RGB input, gray8/gray16.
- Traps: DITHER_COPY tail loops differ from the main loop; dither table index is src_depth-dst_depth and row i&7; upstream packed-YUV output is not slice-safe (references use -filter_threads 1).
- Still not ported: packed YUV output via the general graph, NV24/NV42, P010/P016, palette, Bayer, planar-RGB/RGB16 wrappers, bswap_16bpc/32bpc.

## wave-118 - audio codecs batch 13: MS-GSM/celp_math/kbdwin (2026-12-19)
- [DONE] msgsmdec.c, celp_math.c, kbdwin.c -> codecs-audio. 5 oracle tests; MS-GSM sample-exact (mode 0 + mode 8), celp_math and kbdwin bit-exact vs compiled C.
- Bug found: rustmpeg-util av_bessel_i0 evaluates q2 with 6 coefficients instead of 8 (wrong for x > 15). kbdwin carries a correct local port; the util bug is being fixed separately.

## wave-118b - fix av_bessel_i0 in rustmpeg-util (2026-12-19)
- The Q2 polynomial (8 coefficients) was evaluated with size 6, so I0(x) was wrong for x > 15.
- Fixed to size 8 and tightened the unit test against the series value I0(20) = 43558282.55955353 (relative error < 1e-9).

## wave-119 - AVIO core: avio.c + aviobuf.c (2026-12-19)
- [DONE] avio.c -> format-core/src/url.rs (protocol registry, ffurl_*, avio_open/check/close, file+mem protocols). [PARTIAL] aviobuf.c -> aviobuf.rs (buffered IO, dyn buf, readers/writers, limit/seekback/checksum) - PENDING for the remaining helpers (str16, leb/varlen, probe rewind, CRC helpers, AVBPrint line readers).
- Traps preserved: sticky EOF cleared once by avio_feof with an EAGAIN-only retry; read returns progress even on error; ffio_read_size maps short/EOF to INVALIDDATA; get_str keeps the NUL when maxlen was hit; backward seek on a forward-only stream is EPIPE; branch-3 protocol reseek does not bump seek_count.
- 38 oracle tests pass.

## wave-119b - CLI encoder + filter wiring (2026-12-19)
- [DONE] fftools/ffmpeg_enc.c and fftools/ffmpeg_filter.c -> rustmpeg-cli (ffmpeg_enc.rs, ffmpeg_filter.rs; videotrans.rs drives them).
- The video CLI path now runs demux -> decode -> filter_thread -> fg_output_frame -> frame_encode -> flush_encoder, which fixes PNG output from yuv420p input (format/scale negotiation).
- Oracle: 8/8 CLI tests vs system ffmpeg 9.1 (rawvideo round trips byte-identical, PPM byte-identical, PNG decoded-pixel identical, WAV payloads identical, scale geometry).
- Not ported: hwaccel, subtitle output, filter commands, trimming, multi-input/output graphs. The filter graph model is a single linear chain.

## wave-120 - misc formats 25: PP-BNK/MCA/LRC (2026-12-19)
- [DONE] pp_bnk.c, mca.c, lrc.c+lrcdec.c+lrcenc.c -> formats-raw. 57 fixtures vs ffprobe 9.1; LRC muxer byte-identical for 6 goldens.
- Traps: PP-BNK truncation is only detected at the next header (skip is a seek) and its duration wraps; MCA coefficient offset and bound check use different expressions; LRC read_line embeds the EOF NUL and read_ts scans the original pointer after validating the skipped one.

## wave-120b - trace_headers BSF (2026-12-19)
- [DONE] trace_headers.c -> rustmpeg-bsf. H.264 (full), HEVC (parameter sets/AUD/filler) and MPEG-2 (full) log lines match the C oracle exactly.
- Traps: trace_read_log re-reads consumed bits (golomb shows the whole code); pad rule is 61-name_len but bits_len+2 when name+bits > 60; SEI uses a sub-reader with absolute positions.
- Limits: AV1/VVC untraced; HEVC PPS/slices/SEI untraced.

## wave-121 - image codecs batch 14: SCPR/RW2/DXV enc (2026-12-19)
- [DONE] scpr.c (105/105 frames exact), rw2dec.c (15 crafted files byte-exact), dxvenc.c (packets byte-identical) -> codecs-image. [PARTIAL] scpr3.c ported with no v3 sample available - left PENDING.
- Traps: SCPR builds output from current_frame before the swap and returns a vertically flipped frame; RW2 magic is IIU\0 and its 2x2 order is TL,BL,TR,BR; DXV probes its hash at hash+1.

## wave-122 - full MPEG-TS muxer (2026-12-19)
- [DONE] mpegtsenc.c -> formats-mpegts/src/mux.rs. 26 FULL-FILE byte-identical muxes + section-level PMT matrix (29 tests).
- Traps: the CLI interleaves by DTS before the muxer (ties: stream index); parser latency reorders demux output; max_delay defaults to 700000us; section CRC is appended; AC-3 parse starts after crc1; System-B switches the PMT stream type to 0x06.
- Limits: single service, no LATM, PCE copy rejected.

## wave-122b - filter batch 46: fieldmatch/colorspace/lut3d/waveform/xfade (2026-12-19)
- [DONE] vf_fieldmatch.c, vf_colorspace.c, vf_lut3d.c, vf_waveform.c, vf_xfade.c -> filters46.rs. 64 oracle tests exact.
- Traps: ff_matrix_mul_3x3 operand order; .cube vs .dat LUT nesting; waveform mirrored negative linesize; xfade progress runs 1->0 with the second input PTS shifted; fieldmatch reuses its 3-frame window.

## wave-123 - misc formats 26: CDG/aptX(+HD)/SDR2 (2026-12-19)
- [DONE] cdg.c, aptxdec.c, sdr2.c -> formats-raw. 24 fixtures vs ffprobe 9.1 (5 tests); aptX remuxes byte-identical.
- Traps: CDG assigns the key flag (clearing CORRUPT on a short first packet); stream time base must be initialised to 1/90000 explicitly; SDR2 has no EOF check (INVALIDDATA at EOF) and reads fps/dims at 20/24/28.

## wave-124 - video codecs batch 11: VP5/VP6/VP6F + MJPEG-B (2026-12-19)
- [DONE] vp5.c, vp56.c, vp56data.c, vpx_rac.c, vp5dsp.c, vp6.c, vp6dsp.c, mjpegbdec.c -> codecs-video. 13 oracle tests; EVERY frame pixel-exact (VP5 247, VP6 302, VP6F 174, EA VP6 181, MJPEG-B 10).
- Traps: VP5/VP6 are flipped bottom-up (flip = -1); RSHIFT rounds; interlaced luma uses the pre-doubling stride; VP6 VLC symbols are val+16; MJPEG-B scan data is unescaped and uses per-component block placement.
- Limit: VP6A alpha decode not delivered.

## wave-125 - filter batch 47: feedback/codecview/mestimate/minterpolate/format (2026-12-19)
- [DONE] vf_feedback.c, vf_codecview.c, vf_mestimate.c, vf_minterpolate.c, vf_format.c -> filters47.rs. 23 oracle tests byte-exact (all 9 ME methods, minterpolate modes, format negotiation).
- Traps: feedback pastes chroma with (y+dy)>>vsub; codecview double-writes rectangle corners; mestimate delays one frame and clusters MVs to a fixed point.

## wave-125b - misc formats 27: ADP/DFPWM/RL2 (2026-12-19)
- [DONE] adp.c, dfpwmdec.c, rl2.c -> formats-raw. 14 fixtures vs ffprobe 9.1 (7 tests).
- Traps: ADP probe is a strict 32-byte repetition heuristic with no magic and its short tail stays CORRUPT; DFPWM has no probe; RL2 timestamps come from index entries with ff_add_index_entry overwrite semantics.

## wave-126 - image codecs batch 15: jpegapp BSF/FlashSV enc/FDCT/JPEG XL parser (2026-12-19)
- [DONE] bsf/jpegapp.c, flashsvenc.c, jfdctfst.c, jpegxl_parse.c -> codecs-image. 17 oracle tests.
- Traps: APP0 replaced only for exact FF E0 after SOI; FlashSV copy_region_enc swaps dx/dy meanings and recomputes I_frame; FDCT stores truncate to int16 and wrap; JPEG XL is an LE bitstream with int->unsigned comparison quirks.

## wave-128 - util batch 4: buffer/Blowfish/Camellia/DES (2026-12-19)
- [DONE] buffer.c, blowfish.c, camellia.c, des.c -> rustmpeg-util. 18 oracle tests (upstream vectors + OpenSSL differential).
- Traps: pool opaque getter returns the buffer opaque; pool_free waits for outstanding buffers; Blowfish F() needs wrapping_add; upstream DES tests use overlapping buffers.

## wave-129 - audio parsers batch 14: SBC/GSM/ADX/G.723.1 + ParseContext (2026-12-19)
- [DONE] sbc_parser.c, gsm_parser.c, adx_parser.c, g723_1_parser.c -> codecs-audio (8 oracle tests; 3 sample-exact, G.723.1 packet-exact). [PARTIAL] parser.c: ParseContext/ff_combine_frame core delivered in parse_context.rs; the registry stays PENDING until the full parser API is ported.
- Traps: SBC buffers a frame ending exactly at the buffer end and re-emits it with consumed 0; ADX finds its header via a masked rolling state64; MS-GSM uses block_align with duration 320.

## wave-130 - util batch 5: LFG/TEA/XTEA/Twofish (2026-12-19)
- [DONE] lfg.c, tea.c, xtea.c, twofish.c -> rustmpeg-util. 18 tests vs real upstream test binaries/harnesses.
- Traps: LFG seeding rewrites only part of its MD5 buffer each round; TEA decrypt starts at delta*(rounds/2) and CBC updates the IV before writing; Twofish h nesting is q1[q0[q0[y]^l]^L0].

## wave-131 - filter batch 48: convolve/deconvolve/xcorrelate/fftfilt/fftdnoiz + av_tx FFT core (2026-12-19)
- [DONE] vf_convolve.c, vf_fftfilt.c, vf_fftdnoiz.c -> filters48.rs. 25 oracle tests byte-exact; the scalar float FFT/RDFT core is bit-exact against compiled release/9.1 libavutil tx.
- Traps: convolve FFT length 1 << av_log2(2n-1); xcorrelate normalizes per plane and overwrites in place; fftfilt RDFT length is strictly greater than the width; fftdnoiz duplicates the first frame for prev and flushes at EOF.

## wave-132 - bitstream: vlc.c full API, bitstream.c, rangecoder.c (2026-12-19)
- [DONE] bitstream.c, rangecoder.c -> rustmpeg-bitstream; vlc.c extended to the literal 9.1 build_table engine with every VLC_INIT flag, sparse/static builders and VlcInitState. 9 oracle tests (random codebooks vs prefix-tree walk, wrapped/LE views, range-coder goldens).
- Traps: sparse init must process longer codes first while from_lengths must not sort; an LE PutBitContext needs reversed canonical codes; the decoder needs ff_build_rac_states.

## wave-133 - MP4 crate: mov_chan.c, isom.c, mov_esds.c (2026-12-19)
- [DONE] 3 modules -> rustmpeg-formats-mp4. 5 oracle tests: 4 real MOV channel layouts read/rebuilt byte-identically, language roundtrip, 3 CAF chan payloads byte-identical, esds for AAC/MP3/MPEG-4.
- Traps: the flat union layout map needs its terminating zero entry; layout-list pointer identity requires static lists; mdhd duplicate names return the first match.

## wave-134 - dovi_rpu BSF + RPU parse/generate (2026-12-19)
- [DONE] bsf/dovi_rpu.c, dovi_rpu.c, dovi_rpudec.c, dovi_rpuenc.c -> rustmpeg-bsf/src/dovi_rpu.rs. 19 oracle cases byte-identical (HEVC + AV1 T.35, all ext levels, reuse modes, strip), 20 lib tests.
- Traps: the real parse/generate lives in dovi_rpudec/dovi_rpuenc.c; error paths differ in whether they unref cfg; unsigned wrap; the writer's SE form is 2*i-1 xor.
- Still PENDING: dovi_isom.c, dovi_meta.c.

## wave-135 - util batch 6: AES/CAST5/RC4/float_dsp (2026-12-19)
- [DONE] aes.c, cast5.c, rc4.c, float_dsp.c -> rustmpeg-util. 21 oracle tests vs compiled upstream code and upstream vectors.
- Traps: AES-256 key expansion spills into the next round-key slot and the final iteration writes dead scratch; CAST5 generates round keys twice from the same mutated scratch; RC4 state persists across calls.

## wave-136 - image batch 16: LCL enc/PNG common/JPEG tables/CBS JPEG (2026-12-19)
- [DONE] lclenc.c, png.c, jpegtables.c, jpegquanttables.c, cbs_jpeg.c -> codecs-image. 13 oracle tests; CBS JPEG trace matches trace_headers line for line.
- Traps: FFmpeg MJPEG defaults to optimized Huffman (use -huffman default) and uses the MPEG-1 intra matrix for DQT; the Rust LCL decoder rejects compression byte 0 though C accepts it.

## wave-137 - swscale continuation 3 (2026-12-19)
- 143 fixtures now BYTE-EXACT (64 added): bswap, planar RGB wrappers, rgbToRgb kernels, NV24, P010/P016, palette, yvu9, Bayer.
- Traps: later wrapper assignments override earlier ones; slice-dependent wrappers (yvu9/Bayer) require -filter_threads 1 references; bayer_template has two independent #if selectors; bswap_16bpc ignores srcSliceY and subsamples every plane; fillPlane16's alpha arg is a flag.

## wave-138 - codec framework: avcodec.c + options.c (2026-12-19)
- [DONE] avcodec.c, options.c -> rustmpeg-codec-core (avcodec.rs, options.rs). The full AVCodecContext option table (398 entries) matches `ffmpeg -h full` byte-exactly (463 rendered lines), and the send/receive state machine is unit-tested.
- Traps: b/ab alias bit_rate and defaults apply in table order (audio 128000, video 200000); av_opt_get returns Some("") for unset strings; flush is a no-op for encoders without the FLUSH capability.

## wave-139 - CLI: ffmpeg_demux.c + ffmpeg_mux_init.c (2026-12-19)
- [DONE] both files -> rustmpeg-cli (ffmpeg_demux.rs, ffmpeg_mux_init.rs). 6 new end-to-end oracle tests byte-identical vs ffmpeg 9.1 (-map, -ss in/out, -t, metadata); 31 new unit tests.
- Traps: cargo prepends target/debug to PATH so oracle helpers must skip our own binary; pending option groups migrate to the group terminated by -i (fixing -ss before -i); demuxer seek outcome recorded for the trim window.

## wave-140 - dovi_isom.c (2026-12-19)
- [DONE] dovi_isom.c -> formats-mp4. 4 oracle tests; dvcC/dvvC box payloads byte-identical to ffmpeg -strict unofficial remuxes, non-canonical inputs normalised like C.
- Traps: the fourcc is profile-dependent and chosen by the caller; the 24-byte box payload is not the 9-byte record; parse reads 5 bytes but put writes 24.

## wave-141 - misc formats 29: APM/VPK/GDV (2026-12-19)
- [DONE] apm.c (demux+mux), vpk.c, gdv.c -> formats-raw. 7 oracle tests / 33 fixtures vs ffprobe 9.1; APM muxer byte-identical.
- Traps: VPK probe magic is byte-swapped (real files rely on the extension) and its duration wraps; GDV's size table lookup stops one entry early; GDV keeps CORRUPT on short reads but returns 0.

## wave-142 - video codecs batch 12: G2M/CineForm HD + ZMBV/PDV encoders (2026-12-19)
- [DONE] g2meet.c (+elsdec), cfhd.c (+data/dsp), zmbvenc.c, pdvenc.c -> codecs-video. 12 oracle tests: G2M all FATE frames exact, CFHD all frames exact (422 10-bit, 444 12-bit, odd), encoders round-trip.
- Traps: G2M AC symbols are val+16 with EOB 16*256; Rust ! on u8 is bitwise; CFHD free_buffers must keep band dims; MONOBLACK is bit-packed.
- Limits: CFHD 3D wavelet returns PATCHWELCOME; encoder deflate is not zlib-identical (pixel-compared); PDV has no container tag (indirect oracle).

## wave-143 - aviobuf.c completed (2026-12-19)
- [DONE] aviobuf.c -> format-core/src/aviobuf.rs. 60 oracle tests. Ported the remaining helpers: str16 get/put, varlen, LEB read/write, write_lines, copy_url_options, CRC updates, AVBPrint readers, rewind_with_probe_data, realloc_buf, read_indirect, all avio_w{l,b}N and print_string_array.
- Traps kept: get_str16 counts before the maxlen check and does not skip the remainder; GET_UTF16 accepts bad surrogates; read_leb stops at 8 bytes; write_leb(0) is one zero byte; av_crc is LSB-first (04C11DB7 = 0xE7E67603 for 123456789, A001 = 0xBB3D).

## wave-144 - image codecs batch 17: RLE/HAP common/MQ coder (2026-12-19)
- [DONE] rle.c, hap.c, mqc.c, mqcenc.c -> codecs-image. 10 oracle tests: TGA RLE payload byte-identical + 400 C differential vectors, real HAP packets, MQ tables/40 streams byte-identical to upstream C.
- Traps: C !memcmp means equal; ff_mqc_initenc reads bp[-1]; MQ round-trip is not a valid oracle; ff_mqc_flush_to undercounts dst_len on a trailing 0xff.

## wave-145 - util batch 7: intmath/tree/uuid/display (2026-12-19)
- [DONE] intmath.c, tree.c, uuid.c, display.c -> rustmpeg-util. 9 oracle tests (upstream test programs compiled against release/9.1, exact doubles).
- Traps: av_tree_insert's return is not a success flag and `next` receives the removed node; ff_log2_16bit_c over-reads for v > 0xFFFF; uuid parsing uses C-string semantics.

## wave-146 - dts2pts BSF (2026-12-19)
- [DONE] bsf/dts2pts.c -> rustmpeg-bsf/src/dts2pts.rs (+ h264_cbs PPS/slice-header and h265_cbs POC extensions). 11 oracle cases / 600 packets: every payload and reconstructed PTS byte-identical.
- Traps: framecrc prints DTS then PTS; the CLI synthesizes DTS and rewrites PTS (expected PTS comes from the filter log); a POC miss keeps the input PTS; highest_poc updates before queueing; FIFO sizes 64/32.

## wave-146b - encode/decode cores (2026-12-19)
- [DONE] decode.c, encode.c -> rustmpeg-codec-core (decode.rs, encode.rs). 29 oracle tests; FLAC decoder/encoder cross-checks green.
- Traps: EAGAIN doubles as the discard_samples signal; last_pkt_props is property-only; the drain path signals flush once per attempt; encoder flush needs AV_CODEC_CAP_ENCODER_FLUSH.
- Limits: identity BSFs, no frame threading/hwaccel, no coded side data, av_assert0 sites return AVERROR_BUG.

## wave-147 - video batch 13: APV decoder + HDR Vivid/H.261 filter/framerate/startcode (2026-12-19)
- [DONE] apv_decode/apv_entropy/cbs_apv/apv_dsp (APV decoder), dynamic_hdr_vivid.c, h261.c, mpeg12framerate.c, startcode.c -> codecs-video. 11 oracle tests: APV every frame pixel-exact, the helpers match compiled upstream C.
- Traps: APV packets start at aPv1 (length prefix); the VLC LUT needs an 8 MiB thread stack; the quant matrix is applied transposed; H.261 filter dest is 2 lines in.

## wave-148 - image codecs batch 18: EXIF/CGA data/CRI parser/RW2 parser (2026-12-19)
- [DONE] exif.c, cga_data.c, cri_parser.c, rw2_parser.c -> codecs-image. 11 oracle tests: EXIF dump matches pinned upstream C byte-for-byte, parsers match cri_pipe/rw2_pipe.
- Traps: IFD offset stored in int; bytestream2_seek clamps; EXIF keeps 64-bit slots and truncates only when printing; parse_ifd_list returns the next-IFD offset.

## wave-149 - filter batch 49: null/bm3d/gainmap/ssim360/v360 (2026-12-19)
- [DONE] vf_bm3d.c, vf_gainmap.c, vf_ssim360.c -> filters49.rs (26 oracle tests byte-exact; bm3d group-DCT final mode is the only non-exact path). [PARTIAL] vf_v360.c: full option table and kernels, but only equirectangular/flat projections - left PENDING.
- Traps: bm3d loop clamps inside for steps; gainmap av_clipf maps NaN low and quantizes at 2^22; ssim360 averages NaN chroma into All; v360 M_PI products are computed in double then narrowed.

## wave-150 - util batch 8: spherical/mastering_display_metadata/downmix_info/film_grain_params (2026-12-19)
- [DONE] 4 entries -> rustmpeg-util. 14 oracle tests against the unmodified upstream test programs; 930-case tile-bounds sweep.
- Traps: tile-bounds math wraps (u64 can hit SIZE_MAX); film-grain best selection uses strict < on width OR height so aspect can grow; AV1 needs exact subsampling while H.274 accepts lower; unknown types skip checks.

## wave-151 - filter batch 50: reverse/trim/loop/select/drawgraph (2026-12-19)
- [DONE] f_reverse.c, trim.c, f_loop.c, f_select.c, f_drawgraph.c -> filters50.rs (video halves; the audio halves were already in filters7). 6 oracle tests byte-exact.
- Traps: loop does not consume input while draining its cache; reverse emits LIFO with arrival-order pts; select's scene score divides in double before clipping; drawgraph's bar condition relies on C precedence.

## wave-152 - FLAC DSP + parser (2026-12-19)
- [DONE] flacdsp.c, flacencdsp.c, flac_parser.c -> codecs-audio. 9 DSP oracle tests + 2 parser tests (3 fixtures x 19 chunk sizes match ffprobe).
- The decoder now uses the DSP for LPC synthesis, wasted-bit restore and decorrelation; a real bug was fixed (the wasted-bits unary count was inverted - visible on 24-bit streams).
- Traps: SUINT is unsigned; the decoder LPC coefficient order is reversed vs the encoder template; callers must re-feed bytes when the parser index is 0.

## wave-153/154 - queued batches verified after the FLAC work settled (2026-12-19)
- [DONE] aac_parser.c, amr_parser.c, dvaudio_parser.c, mlp_parser.c -> codecs-audio (8 tests; AAC/MLP packet splits exact, decoded output identical; AMR-WB split exact with a bounded sample error from the existing decoder).
- [DONE] serdec.c, anm.c, rcwtdec.c, rcwtenc.c -> formats-raw (9 tests; 39 fixtures vs ffprobe 9.1; RCWT mux byte-identical for 8 remuxes).
- Traps: aac_sync reads only the last 7 bytes of its 64-bit state; MLP checksum gets header_size-2; SER invalid fps keeps 1/90000; ANM FFMAX(...,0) wraps unsigned; RCWT cluster PTS -1 is not NOPTS.

## wave-155 - image codecs batch 19: FlashSV2 enc/ProRes parser/ProRes RAW parser/MJPEG VLC (2026-12-19)
- [DONE] flashsv2enc.c, prores_parser.c, prores_raw_parser.c, mjpegdec_common.c -> codecs-image. 8 oracle tests: FlashSV2 level-0 packets byte-identical (34 frames), ProRes parsers 962 differential cases byte-identical, MJPEG VLC 2344 table entries byte-identical.
- Traps: FlashSV2 block pointers are absolute; level-0 primed output is a headerless stored block with an Adler-32 over key+new data; ProRes RAW parser only sets poutbuf on success.

## wave-156 - audio codecs batch 16: FTR Voice/G.729 parser/Misc4 parser (2026-12-19)
- [DONE] ftr.c, g729_parser.c, misc4_parser.c -> codecs-audio. 14 oracle tests; FTR bit-exact, both parsers packet-exact and sample-exact.
- Traps: FTR payload obfuscation is an involution gated by an ADTS header bit; g729 keeps block_size 0 for >2 channels and flushes a short tail; misc4 segmentation depends on chunking (per-call local index).

## wave-157 - misc formats 30: ADX/PVA/MXG (2026-12-19)
- [DONE] adxdec.c (+ADX mux), pva.c, mxg.c -> formats-raw. 7 oracle tests / 36 fixtures vs ffprobe 9.1; ADX mux byte-identical.
- Traps: ADX keeps CORRUPT on short reads and its muxer patches offset 12 only when the size fits u32; PVA maps every error including EOF to INVALIDDATA; MXG checks the latched EOF flag and its APP13 can truncate the next video packet.

## wave-158 - video codecs batch 14: FLV/MSA1/RV10+RV20/AVS2 table/CAVS AEC init (2026-12-19)
- [DONE] flvdec.c, mss3.c, rv10.c, avs2.c, cavs_aec.c -> codecs-video. 11 oracle tests; FLV/RV10/RV20/MSA1 pixel-exact.
- Fixed a real H.263 bug: the AC escape at level -128 skipped 6 bits. Traps: MSS3 relies on u32 wrapping; next_pic aliases cur_pic; RV builds its frame context at open time.

## wave-159 - filter batch 51: metadata/sidedata/setpts/settb/perms (2026-12-19)
- [DONE] f_metadata.c, f_sidedata.c, setpts.c, settb.c, f_perms.c -> filters51.rs (video halves). 18 oracle tests exact.
- Traps: D2TS must emulate cvttsd2si (INT64_MIN out of range); %g picks %e/%f from the rounded exponent; setpts double-rounds literally; metadata iteration continues from the av_dict_get first entry.

## wave-160 - misc formats 31: LAF/ICO demux+mux/DSICIN (2026-12-19)
- [DONE] lafdec.c, icodec.c, icoenc.c, dsicin.c -> formats-raw. 8 oracle tests; ICO mux byte-identical for BMP and PNG.
- Traps: ICO BMP fields are file-relative (bit count at packet offset 28); ICO mux is not idempotent (AND mask + doubled height); LAF pos is captured at packet entry; DSICIN audio duration uses the declared size on short reads.

## wave-161 - filter batch 52: split/interleave/concat/bench/cue (2026-12-19)
- [DONE] split.c, f_interleave.c, avf_concat.c, f_bench.c, f_cue.c -> filters52.rs. 16 oracle tests byte-exact.
- Traps: interleave holds the last frame until an EOF is acknowledged with pts ties to the lowest index; concat extrapolates the mean duration and logs delta_ts; bench stores its clock in an AVDictionary; cue status never exceeds 4.

## wave-162 - core batch 2: packet.c, parser.c, bsf.c (2026-12-19)
- [DONE] 3 files -> rustmpeg-codec-core. 21 oracle tests (ADTS parser vs ffmpeg packet list at 5 chunkings; null/chomp/pcm_rechunk through AVBSFContext and AVBSFList).
- Traps: AVPacket::default() is the zeroed struct; side-data add caps at 44 and remove swaps in the last; bsf EOF semantics (NULL sets EOF, then EINVAL then EAGAIN); av_rescale_q rounds half away from zero.

## wave-163 - filter batch 53: asetnsamples/dcshift/extrastereo/haas/stereowiden (2026-12-19)
- [DONE] af_asetnsamples.c, af_dcshift.c, af_extrastereo.c, af_haas.c, af_stereowiden.c -> filters53.rs. 14 oracle tests byte-exact.
- Traps: asetnsamples depends on framework take/skip semantics; dcshift clips an int64 (double truncates first); haas writes mid before reading taps; stereowiden lrintf is ties-to-even.

## wave-164 - misc formats 32: PDV/PDV enc/MSP/IV8 (2026-12-19)
- [DONE] pdvdec.c, pdvenc.c, mspdec.c, iv8.c -> formats-raw. 5 oracle tests; 32 fixtures vs ffprobe 9.1; PDV mux byte-identical.
- Traps: PDV table entries are offset<<2|flags and its fps is raw float bits; MSP needs its checksum pre-check locally; IV8 pts wraps u32 into int and it has no EOF path.

## wave-165 - audio codecs batch 17: Cook/On2AVC/Dolby E (2026-12-19)
- [DONE] cook.c, on2avc.c, dolby_e.c (+ shared av_tx subset tx.rs) -> codecs-audio. 7 oracle tests: Cook all 238 frames, On2AVC all 1358 subframes, Dolby E all 256x6ch - SAMPLE-EXACT (max error 0) vs ffmpeg -cpuflags 0.
- Traps: av_tx_fn is (s,out,in,stride) and wtf_end writes into src; On2AVC codebook symbols sign-extend and its escape test is inclusive; partial C initializers pad to the declared dimension; Dolby E tables must stay unsigned.

## wave-166 - filter batch 54: audio filters (aderivative/integral, adynamicsmooth, compensationdelay, crystalizer, earwax) (2026-12-19)
- [DONE] af_aderivative.c, af_adynamicsmooth.c, af_compensationdelay.c, af_crystalizer.c, af_earwax.c -> filters54.rs. 16 oracle tests byte-exact.
- Traps: crystalizer's prev uses the unclipped value; earwax accumulates in i32 then >>7 before clipping; adynamicsmooth uses the literal sample rate; aderivative/aintegral share one file.

## wave-167 - image codecs batch 20: HTJ2K / JPEG 2000 encoder / MJPEG common (2026-12-19)
- [DONE] jpeg2000htdec.c, j2kenc.c, mjpegenc_common.c -> codecs-image. 20 oracle tests: HTJ2K FATE sample pixel-exact, J2K encoder byte-identical in 11 configs, MJPEG headers byte-identical in 7 configs.
- Traps: zbp is overwritten before cleanup; the forward DWT copies back with the mod offset; init_band uses original component bounds; the MQ pass rate excludes flushed bytes; MJPEG's default Huffman strategy is optimal.
- prores_raw skipped (no sample and no encoder).

## wave-168 - filter batch 55: tremolo/adenorm/aphaser/apulsator/volumedetect (2026-12-19)
- [DONE] af_tremolo.c, af_adenorm.c, af_aphaser.c, af_apulsator.c, af_volumedetect.c -> filters55.rs. 12 oracle tests byte-exact.
- Traps: the planar aphaser resets its delay/modulation positions per channel from the context (packed carries them); vibrato was rejected (uninitialized delay line - not oracle-stable); volumedetect's histogram has 0x10001 entries but sums 0x10000.

## wave-169 - video batch 15: AV1 levels, dctref, FAAN DCT/IDCT (2026-12-19)
- [DONE] av1_levels.c, dctref.c, faandct.c, faanidct.c -> codecs-video. 6 oracle tests vs compiled upstream C harnesses.
- Traps: FAAN code is float but its constants are double - compute in f64 and round back; lrintf is ties-to-even and truncates on i16 store; dctref needs cvttsd2si-style truncation, not saturating casts; av1_levels compares int with uint32.

## wave-170 - misc formats 33: DXA/C93/FITS demux+mux (2026-12-19)
- [DONE] dxa.c, c93.c, fitsdec.c, fitsenc.c (+libavcodec/fits.c header parser) -> formats-raw. 8 oracle tests; 37 demux fixtures vs ffprobe 9.1 and 7/7 FITS mux references BYTE-IDENTICAL.
- Traps: DXA av_reduce swaps den/num and flags 0xC0 halve height; C93 block indexes are 2048-byte units and its VOC payload size already lost the header; FITS pads to 2880 only after pcount scaling and a short data read is a CORRUPT packet.

## wave-171 - util batch 9: AES-CTR/ambient viewing env/HDR10+/HDR Vivid metadata (2026-12-19)
- [DONE] aes_ctr.c, ambient_viewing_environment.c, hdr_dynamic_metadata.c, hdr_dynamic_vivid_metadata.c -> rustmpeg-util. 14 oracle tests, T.35 payloads byte-exact.
- Traps: AES-CTR increments only the low counter half (while increment_iv touches the top), so in-place decrypt needs a fresh context; AVHDRPlusPercentile's leading u8 in a 4-aligned array shifts naive cursors by 3 bytes; HDR denominator types differ (int64 vs int32 wrapping).

## wave-172 - image batch 21: VC-2 DWT, PNG DSP, FLV enc header, DVB sub enc (2026-12-19)
- [DONE] vc2enc_dwt.c, pngdsp.c, flvenc.c, dvbsubenc.c -> codecs-image. 8 oracle tests vs compiled upstream C (184 DWT, 500 PNG DSP, 3024 FLV header, 15 DVB sub cases).
- Traps: VC-2 DWT scratch is offset and reads rows before it while computing on wrapped u32 bit patterns; PAETH indexes before the rows; FLV temporal reference masks after int64 math; DVB sub segment lengths are patched afterwards.

## wave-173 - core batch 3: mpeg4audio/sample_rates/hashtable/utils/codec_par (2026-12-19)
- [DONE] 5 entries -> rustmpeg-codec-core. 33 oracle tests (ASC parsing incl. HE-AAC/USAC/ALS, Robin Hood table vs BTreeMap over 4000 ops, start-code differential, alignment, SEI layouts, a real ADTS->ASC roundtrip).
- Traps: sampling_index stays 15 after an explicit rate; ps is -1 only for odd channel counts; hashtable set pre-increments and displaces while get/delete stop at a PSL gap; find_start_code returns after the window; H.264 alignment is +2 height / min 32 width.

## wave-174 - filter batch 56: aemphasis/atilt/acontrast/stereotools/silencedetect (2026-12-19)
- [DONE] af_aemphasis.c, af_atilt.c, af_acontrast.c, af_stereotools.c, af_silencedetect.c -> filters56.rs. 12 oracle tests (52 cases) byte-exact.
- Traps: aemphasis default: shares the RIAA case; atilt keeps its state in the input sample type; stereotools evenes its delay and writes before reading; silencedetect's uninit flush reports open silence at frame_end.

## wave-175 - misc formats 34: ISS/SGA/PGS SUP demux+mux (2026-12-19)
- [DONE] iss.c, sga.c, supdec.c, supenc.c -> formats-raw. 37 fixtures vs ffprobe 9.1 and 11 SUP remux references BYTE-IDENTICAL.
- Traps: SGA drains its 2048-byte chunk before the next (padding hides packets) and pos is the entry position; ISS tokens are space-terminated and a clean EOF surfaces as INVALIDDATA; SUP maps stored DTS 0 to NOPTS and splits multi-segment packets on mux.

## wave-176 - video batch 16: H.264/H.265 level guessing, A53 captions, IJG IDCT (2026-12-19)
- [DONE] h264_levels.c, h265_profile_level.c, atsc_a53.c, jrevdct.c -> codecs-video. 5 oracle tests vs compiled upstream C (4924 + 4648 + 163 + 201 cases).
- Traps: level guessing compares int products against uint32 fields (wrapping); jrevdct pass 2 loads coefficients naturally (pass 1 permuted) and its 4x4 uses a plain shift.

## wave-177 - format-core: demux.c, mux.c, format.c, utils.c (2026-12-19)
- [DONE] 4 core libavformat files -> rustmpeg-format-core. 49 oracle tests (compute_pkt_fields, interleaving, probe scoring/ties/ID3, URL split, frame filenames, NTP, 2 CLI oracles).
- Traps: duration truncates to i32 before av_mul_q; presentation_delayed is sticky; probe ties null the winner and rounds start at RETRY; url_split hostname math is pointer-relative after auth; interleave chunks stay contiguous with stream-index tie-breaks.
- Note: the pre-existing context::flags AUTOGENPTS/BITEXACT values differ from release/9.1 (the new modules define their own correct constants).

## wave-177b - fix AVFMT_FLAG constants (2026-12-19)
- context.rs had AUTOGENPTS = 0x0080 (that is CUSTOM_IO) and BITEXACT = 0x0200 (that is FLUSH_PACKETS; BITEXACT is 0x0400).
- The whole AVFMT_FLAG_* set now matches release/9.1 avformat.h (GENPTS..AUTO_BSF), AUTOGENPTS is a documented alias of GENPTS.
- All format-core and dependent format/codec muxer suites stay green.

## wave-178 - MPEG-TS demuxer completed (2026-12-19)
- [DONE] mpegts.c/mpegts.h -> formats-mpegts/src/demux/ (mod, sections, pes, parser). 17 oracle tests vs ffprobe 9.1 (7 fixtures incl. M2TS and raw PCR) + 36 unit tests; the pre-existing mux suite stays byte-identical.
- Traps: M2TS pkt pos includes the TP_extra header; DVHS skip once per call; only the first split frame keeps the PES pos; AC-3 44.1k uses the exact frame table + av_add_stable; crc_valid = !av_crc with invalid sections delivered as 2 after 10 failures; section callbacks see the full 4096-byte buffer; mpegtsraw starts after the 8 KiB probe.
- Limits: no AVStreamGroup/Dolby Vision coded side data (dovi_config exposed), timed-ID3 metadata not applied, timestamp seek not available in the harness.

## wave-179 - filter batch 57: deesser/virtualbass/agate/aexciter/crossfeed (2026-12-19)
- [DONE] af_deesser.c, af_virtualbass.c, af_agate.c, af_aexciter.c, af_crossfeed.c -> filters57.rs. 8 oracle tests byte-exact.
- Traps: crossfeed uses ff_exp10 (exp2(M_LOG2_10*x)) not pow(10,x), and block mode saves state after the first half-block only; agate's level_sc has no effect (only sidechaingate).
- Rejects (documented): flanger/chorus/asoftclip/asupercut read uninitialized heap state in C.

## wave-180 - util batch 10: audio_fifo/avsscanf/container_fifo/csp (2026-12-19)
- [DONE] 4 entries -> rustmpeg-util. 5 oracle tests against the actual release/9.1 libavutil built in scratch (105 sscanf pairs + 420 fuzz strings, every csp table entry and TRC/EOTF at 17 inputs as %a bit patterns).
- Traps: the sscanf digit table's EOF entry is 255 so EOF compares >= 16; %n stores without counting; negative %d uses (y^neg)-neg in u64; -fno-signed-zeros makes zero results +0.0; audio_fifo sample_size is per-plane; container_fifo empty read is EINVAL; AVR(-0.03) truncates toward zero.

## wave-181 - misc formats 35: MODS/RKA/id RoQ demux+mux (2026-12-19)
- [DONE] mods.c, rka.c, idroqdec.c, idroqenc.c -> formats-raw. 9 oracle tests; 42 fixtures vs ffprobe 9.1 (with compute_pkt_fields replayed) and the RoQ muxer byte-identical.
- Traps: MODS pos is at the size prefix and it depends on cur_dts from demux.c; RKA needs sticky EOF; RoQ pos differs per packet kind, streams are lazy and its EOF is INVALIDDATA; -copyinkf -r 30 are required for remux.

## wave-182 - swscale continuation 4 + Ogg continuous oracle (2026-12-19)
- swscale: 235 fixtures now BYTE-EXACT (143 kept + 92 new): packed YUV422/YA8/VYU444/NV output, NV21/NV24/NV42/P010/P016 input, X2RGB10 conversions in both directions, 15/16/12-bit RGB outputs with ordered dither, the remaining rgbToRgb wrapper kernels and ALT32 pointer adjustments.
- Traps: an unexported pixel-format constant in a match arm became a catch-all binding (add it to fmt.rs and match fmt::X); AV_PIX_FMT_NE is called native-first so isNotNe is true for the BE variants on LE; native_u16 takes a byte offset; direct dither converters are group-unrolled with tails advancing by 4/2/1; SWS_FULL_CHR_H_INT is silently cleared when the destination lacks a full writer.
- Remaining swscale limits: planar RGB output, packed-RGB alpha to alpha, 16-bit packed RGB input is LE-only, direct YUV->8/4-bit and 48-bit RGB converters, odd-width packed outputs.
- Ogg: added a continuous oracle (demux matrix vs ffprobe for vorbis/opus/flac/theora/vp8/speex, all six remuxes BYTE-IDENTICAL, plus a literal port of tests/ogg_pages.c validation).

## wave-183 - format-core: seek.c, options.c, protocols.c (+url.c) (2026-12-19)
- [DONE] 4 entries -> rustmpeg-format-core. 37 oracle tests; the AVFormatContext option help is byte-identical to ffmpeg -h full and 19 disposition names round-trip through the CLI.
- Traps: AVIndexEntry bitfields are signed (sign-extended like GCC); ff_gen_search early returns ignore BACKWARD; flush uses NOPTS or RELATIVE_TS_BASE; avformat_seek_file retries with flipped BACKWARD.
- Note: context::disposition diverges from upstream (TIMED_THUMBNAILS 0x1000 vs 0x800, MULTIPLE vs MULTILAYER) - the new options.rs uses the upstream values and documents it.

## wave-183b - fix disposition constants (2026-12-19)
- context.rs had TIMED_THUMBNAILS = 0x1000 (upstream 0x0800) and MULTIPLE (upstream MULTILAYER). Now upstream-exact with MULTIPLE kept as an alias.
- format-core and mpegts suites stay green.

## wave-184 - BSF batch 8: AHX->MP2, H.264 redundant PPS, EVC frame merge, APV metadata (2026-12-19)
- [DONE] ahx_to_mp2.c, h264_redundant_pps.c, evc_frame_merge.c, apv_metadata.c (+ evc_ps/evc_parse, cbs_apv) -> rustmpeg-bsf. 11 cases BYTE-IDENTICAL (payloads, sizes, timestamps, flags, MP4 par_out).
- Traps: put_bytes_at_ptr already skips (don't skip again); make_unit_writable clones the PPS so input/output contexts diverge; the fragment parses fully before fixups; APV's two-pass write sizes from the OLD payloads; EVC unrefs the input after an AU.

## wave-185 - IAMF container family (2026-12-19)
- [DONE] libavformat/iamf.c, iamf_parse.c, iamf_reader.c, iamf_writer.c, iamfdec.c, iamfenc.c + libavutil/iamf.c -> formats-mp4. 15 oracle tests; muxer output byte-identical (pcm stereo buffered+streaming, 5.1, FLAC, scalable 2-layer, trailer rewrite, iacb box).
- Traps: the CLI needs explicit -stream_group definitions, -streamid for multi-stream groups, -t as an OUTPUT option, and 5.1(side) spelling; AAC codec configs read but never write; C reads uninitialized ret on some branches.

## wave-186 - CLI: ffmpeg_mux.c + ffmpeg.c + ffmpeg_opt.c + cmdutils.c + opt_common.c (2026-12-19)
- [DONE] 5 fftools entries -> rustmpeg-cli. cli_mux_oracle 5/5, cli_opt_oracle 22/22 (byte-identical -h, exact listing headers, progress/benchmark keys, group-flag errors), plus the earlier demux/filter/enc oracles.
- Traps: OPT_EXIT consumes the next argv unconditionally; -i/-dec are separators; -c canonicalizes to codec then folds to c; -h installs a help log callback so the exit line goes to stdout regardless of log level; -limit_filesize defaults to UINT64_MAX.

## wave-187 - video batch 17: ProRes RAW + math/reverse/h2645 tables (2026-12-19)
- [DONE] prores_raw.c, mathtables.c, reverse.c, h2645data.c -> codecs-video. 6 oracle tests; ProRes RAW 7/7 frames pixel-exact (generated prrf packets).
- Traps: ProRes RAW is Bayer (row step linesize<<1 in u16), component order 2,1,3,0, frame tag MKBETAG(prrf); ff_sqrt_tab is an approximation and ff_square_tab is symmetric around 255.5.

## wave-188 - util batch 11: detection_bbox/dovi_meta/encryption_info/executor (2026-12-19)
- [DONE] 4 entries -> rustmpeg-util. 14 oracle tests against upstream libavutil tests plus a C layout dump.
- Traps: DOVI internal header offset is 48 (tail padding) and mapping size is 5144; the executor is LIFO on equal priority and must not drain when nested; encryption init-info get_side_data returns NULL for count=0; bbox boxes start at 280.

## wave-189 - filter batch 58: acrusher/asubboost/alimiter/mcompand/drmeter (2026-12-19)
- [DONE] af_acrusher.c, af_asubboost.c, af_alimiter.c, af_mcompand.c, af_drmeter.c -> filters58.rs. 8 oracle tests byte-exact.
- Traps: mcompand shares Crossover.pos across channels while previous[] is per channel, so partial last frames depend on framing; asubboost keeps the previous layout on a channels parse error; drmeter exposes its %g log lines.

## wave-190 - misc formats 36: HNM/IMX/GENH demuxers + MPJPEG muxer (2026-12-19)
- [DONE] hnm.c, imx.c, genh.c, mpjpeg.c -> formats-raw. 46 fixtures vs ffprobe 9.1; MPJPEG muxer byte-identical.
- Traps: HNM wraps chunk sizes as u32 and keeps sticky EOF; IMX packet pos is the read_packet entry snapshot; GENH start_offset can be negative and short reads are EIO; MPJPEG terminates every packet (incl. the last) with the boundary.

## wave-191 - audio batch 18: MetaSound + WMA Voice decoders (2026-12-19)
- [DONE] metasound.c, wmavoice.c (+ sinewin/acelp_filters/acelp_vectors/celp_filters helpers) -> codecs-audio. 4 tests: MetaSound 628 frames / 643k samples exact, WMA Voice 276 frames / 132k samples exact.
- Traps: MetaSound is an LE bitstream whose first two decode calls return the whole buffer size, and its bark_hist memset only clears 3 floats; WMA Voice's sframe cache is a bit count with a PutBitContext that persists across packets, and the last 7-sample frame needs an empty packet after EOF.
- Limit: WMA Voice APF postfilter is close but not bit-exact (PFA 63/65 codelets replaced by direct DCT-I/DST-I) - the oracle clears the APF bit and documents it. Also fixed tx.rs ff_tx_mdct_gen_exp for negative MDCT scales.

## wave-192 - format-core batch 3: metadata/replaygain/urldecode/avlanguage (2026-12-19)
- [DONE] 4 entries -> rustmpeg-format-core. 7 oracle tests against compiled release/9.1 C; avlanguage verified 2085/2085 (695 keys x 3 codespaces).
- Traps: the ISO 639-1 table is UNSORTED so C bsearch misses zh/zu and deprecated codes - the port reproduces the inclusive-bounds probe sequence (glibc differs for exactly one key, yi); replaygain strtol quirks ('08' is octal 0, only 5 fractional digits); urldecode keeps '%4' literal and can embed NUL.

## wave-193 - MP4 crate: isom_tags.c + movenchint.c (2026-12-19)
- [DONE] both -> rustmpeg-formats-mp4. 6 oracle tests: 12 real files resolve their stsd fourcc correctly; 6 hint samples rebuilt byte-identically.
- Traps: MKTAG is little-endian while file fourccs are big-endian and duplicate tags make table order semantic; hint constructor sample numbers are 1-based; ts_diff is a signed reinterpretation; AVPacket::default() is not the C default.

## wave-194 - util batch 12: fifo/file/file_open/fixed_dsp (2026-12-19)
- [DONE] 4 entries -> rustmpeg-util. 12 oracle tests (upstream fifo/file tests, a fixed_dsp C harness, file_open observables).
- Traps: fifo grow2's wrapped ring and offset_w branch; fixed_dsp advances win by len and fixed_sqrt(0,30) is 32767; O_RDONLY|O_CREAT needs a reopen dance and ACCMODE 3 is EINVAL.

## wave-195 - WebM chunk + DASH manifest (2026-12-19)
- [DONE] webm_chunk.c, webmdashenc.c -> formats-matroska. 10 oracle tests; 3/3 DASH manifest XMLs byte-identical, chunk/cluster/block layout records exact for 639 packets.
- Traps: DASH mode caches one audio packet and splits clusters inside a chunk; the chunk URL uses chunk_index - 1; get_duration's atof makes DURATION=00:00:12.003 parse as 0; the mixed adaptation set only checks the first stream's type.
- Limit: chunk bytes are not byte-identical (the inner muxer is the crate's MatroskaMuxer).

## wave-196 - misc formats 37: HCA/AIX/KTX demux+mux (2026-12-19)
- [DONE] hca.c, aixdec.c, ktxdec.c, ktxenc.c -> formats-raw. 72 fixtures vs ffprobe 9.1; KTX mux 9/9 byte-identical.
- Traps: HCA duration wraps u32 and probe masks 0x7f7f7f7f; AIX consumes size+8 and ignores extradata read errors; KTX validates image_size exactly and pads kv entries to 4 bytes.

## wave-197 - MPEG-PS muxer + raw MPEG video demuxer (2026-12-19)
- [DONE] mpegenc.c, mpegvideodec.c -> formats-mpegps. 5 MPEG-PS muxers BYTE-IDENTICAL (mpeg/vob/svcd/dvd/ac3-vob), raw m2v packet list matches ffprobe.
- Real parser bugs fixed while comparing payload bytes: ff_combine_frame END_NOT_FOUND appended at the buffer end instead of pc->index, the padding-byte memcpy was missing, and header_count=-2 was wrongly applied to valid MPEG-audio headers.

## wave-198 - audio batch 19: ACELP pitch delay / MLZ / TAK parser (2026-12-19)
- [DONE] acelp_pitch_delay.c, mlz.c, tak_parser.c -> codecs-audio. 9 tests: TAK parser sample-exact on 4 streams, ACELP 370 golden lines and MLZ 521 cases bit-exact vs compiled C.
- Traps: MLZ switch break does not exit the loop and decode_string bounds by remaining size; ACELP sqrtf stays float; TAK needed is computed once and EOF needs repeated empty calls.

## wave-199 - BSF batch 9: trim, sink, source (2026-12-19)
- [DONE] the last three PENDING bsf entries -> rustmpeg-bsf: trim (PASS), sink/source (MODEL - graph endpoints with no CLI oracle, unit-tested state machines).
- trim: 23 CLI cases (228 output packets) byte-identical - payload, pts/dts/duration, flags and side data (h264/mpegts, pcm/wav, aac with priming).
- Traps: AV_PKT_DATA_SKIP_SAMPLES is 11 (not 9); source status returns the positive AVERROR(EOF)=1 sentinel; the start bound anchors on the first packet seen while the end bound anchors on the first exported one; av_adler32 starts at 0.
- The bitstream-filter crate is now complete for every registered bsf entry.

## wave-200 - util batch 13: float2half/float_scalarproduct/framepool/gain_map (2026-12-19)
- [DONE] 4 entries -> rustmpeg-util. 6 oracle tests against C harnesses linked with the real libavutil.a.
- Traps: float2half truncates (sNaN collapses to inf); frame pool uninit sets type to VIDEO; gain-map headroom parses unsigned while min/max are signed, and reserved bits only matter for writer_version 0.
